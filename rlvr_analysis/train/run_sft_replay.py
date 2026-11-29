"""Maximum-Likelihood SFT Replay on archived RL rollout batches (D_t).

Implements Sheng et al. (arXiv:2611.33102) MLE replay:
- Standard next-token cross-entropy on completion tokens ONLY (prompt masked with -100).
- Trains on ALL archived rollouts (both right and wrong, unless `filter_positive_only=true`).
- Supports `last_batch` (Day-4 unconditional K&K follow-up & Post 2/3 θ_MLE_last) and
  `chrono` (chronological step-by-step replay for Post 2 θ_MLE_chrono).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, cast

import hydra
from omegaconf import DictConfig, OmegaConf


def load_rollout_records(
    rollout_dir: Path,
    mode: str = "last_batch",
    start_step: int | None = None,
    end_step: int | None = None,
    filter_positive_only: bool = False,
) -> list[dict]:
    """Load archived training rollouts from compressed or uncompressed JSONL files."""
    files = sorted(list(rollout_dir.glob("*.jsonl.gz")) + list(rollout_dir.glob("*.jsonl")))
    if not files:
        raise FileNotFoundError(f"No rollout JSONL files found in {rollout_dir}")

    if mode == "last_batch" and start_step is None and end_step is None:
        selected = [files[-1]]
    else:
        selected = []
        for path in files:
            digits = "".join(ch for ch in path.stem if ch.isdigit())
            step = int(digits) if digits else 0
            if start_step is not None and step < start_step:
                continue
            if end_step is not None and step > end_step:
                continue
            selected.append(path)

    records: list[dict] = []
    for path in selected:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                score = float(rec.get("score", rec.get("reward", 0.0)))
                if filter_positive_only and score <= 0.0:
                    continue
                prompt = rec.get("input", rec.get("prompt", ""))
                completion = rec.get("output", rec.get("completion", ""))
                if prompt and completion:
                    records.append(
                        {"prompt": str(prompt), "completion": str(completion), "score": score}
                    )
    return records


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    import torch  # ty: ignore[import-not-found]
    from peft import PeftModel  # ty: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # ty: ignore[import-not-found]

    src_dir = Path(cfg.runs_root) / str(cfg.algo.source_run) / "rollouts_train"
    records = load_rollout_records(
        rollout_dir=src_dir,
        mode=str(cfg.algo.mode),
        start_step=cfg.algo.start_step,
        end_step=cfg.algo.end_step,
        filter_positive_only=bool(cfg.algo.filter_positive_only),
    )
    print(f"[sft_replay] Loaded {len(records)} rollouts from {src_dir} (mode={cfg.algo.mode})")

    run_dir = Path(cfg.runs_root) / str(cfg.exp_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_resolved.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.hf_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        cfg.model.hf_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    base.gradient_checkpointing_enable()

    # Load exact deterministic Step-0 A_0 adapter so Post 2 cos(a_final, a_0) is directly comparable!
    init_adapter = Path(cfg.lora.init_adapter_dir)
    model = PeftModel.from_pretrained(base, str(init_adapter), is_trainable=True)
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg.algo.lr),
        betas=(float(cfg.algo.adam_beta1), float(cfg.algo.adam_beta2)),
        weight_decay=float(cfg.algo.weight_decay),
    )

    wandb_run = None
    if bool(cfg.logging.use_wandb):
        import wandb

        wandb_run = wandb.init(
            project=str(cfg.logging.wandb_project),
            entity=cfg.logging.wandb_entity,
            group=str(cfg.exp_group),
            name=str(cfg.exp_name),
            tags=[str(t) for t in cfg.logging.tags] + ["sft_replay"],
            config=cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
        )

    batch_size = int(cfg.algo.batch_size)
    micro_bs = int(cfg.algo.micro_batch_size)
    accum_steps = max(1, batch_size // micro_bs)
    max_len = int(cfg.algo.max_seq_len)

    global_step = 0
    for epoch in range(int(cfg.algo.epochs)):
        optimizer.zero_grad()
        running_loss = 0.0
        for idx in range(0, len(records), micro_bs):
            chunk = records[idx : idx + micro_bs]
            input_ids_list, labels_list = [], []
            for rec in chunk:
                p_ids = tokenizer.encode(rec["prompt"], add_special_tokens=False)
                c_ids = [
                    *tokenizer.encode(rec["completion"], add_special_tokens=False),
                    tokenizer.eos_token_id,
                ]
                full = (p_ids + c_ids)[:max_len]
                labels = ([-100] * len(p_ids) + c_ids)[:max_len]
                input_ids_list.append(torch.tensor(full, dtype=torch.long))
                labels_list.append(torch.tensor(labels, dtype=torch.long))

            max_t = max(t.size(0) for t in input_ids_list)
            pad_id = tokenizer.pad_token_id
            input_ids = torch.full((len(chunk), max_t), pad_id, dtype=torch.long, device="cuda")
            attn_mask = torch.zeros((len(chunk), max_t), dtype=torch.long, device="cuda")
            labels_t = torch.full((len(chunk), max_t), -100, dtype=torch.long, device="cuda")
            for b, (inp, lab) in enumerate(zip(input_ids_list, labels_list, strict=True)):
                input_ids[b, : inp.size(0)] = inp
                attn_mask[b, : inp.size(0)] = 1
                labels_t[b, : lab.size(0)] = lab

            loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels_t).loss
            (loss / accum_steps).backward()
            running_loss += float(loss.detach().cpu())

            if ((idx // micro_bs) + 1) % accum_steps == 0 or (idx + micro_bs) >= len(records):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.algo.grad_clip))
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                avg_loss = running_loss / accum_steps
                running_loss = 0.0
                if wandb_run is not None:
                    wandb_run.log({"sft/loss": avg_loss, "sft/epoch": epoch}, step=global_step)

    out_ckpt = run_dir / "checkpoints" / "final"
    out_ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_ckpt, safe_serialization=True)
    (run_dir / "DONE").write_text("ok\n")
    if wandb_run is not None:
        wandb_run.finish()
    print(f"[sft_replay] Saved replay adapter -> {out_ckpt}")


if __name__ == "__main__":
    main()
