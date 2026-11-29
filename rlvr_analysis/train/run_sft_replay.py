"""Maximum-Likelihood SFT Replay on archived RL rollout batches (D_t).

Implements Sheng et al. (arXiv:2611.33102) MLE replay:
- Standard next-token cross-entropy on completion tokens ONLY (prompt masked with -100).
- Trains on ALL archived rollouts (both right and wrong, unless `filter_positive_only=true`).
- Modes:
  * `last_window` (default): last `window_steps` batches (e.g. D_485..500 = 4,096 unfiltered
    rollouts on K&K; D_185..200 = 4,096 rollouts on MATH), matching Sheng et al. sample scale.
  * `last_batch`: single final rollout batch D_T (256 rollouts).
  * `chrono`: strict chronological replay (D_1 .. D_T) with 1 optimizer update per RL batch and
    intermediate milestone adapter + `lora_stats.jsonl` saves so θ_RL(t) vs. θ_MLE(t) can be
    compared step-for-step.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import re
import shutil
from pathlib import Path
from typing import Any, cast

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from rlvr_analysis.train.telemetry import append_lora_stats_if_missing

_STRIPPED_CHATML_RE = re.compile(
    r"^system\n(?P<sys>.*?)\nuser\n(?P<usr>.*)\nassistant\s*$",
    flags=re.DOTALL,
)


def strip_chatml_special_tokens(text: str) -> str:
    """Simulate `tokenizer.decode(..., skip_special_tokens=True)` on Qwen3 ChatML prompts."""
    return text.replace("<|im_start|>", "").replace("<|im_end|>", "").replace("<|endoftext|>", "")


def build_prompt_lookup(train_parquet_path: Path | None) -> dict[str, str]:
    """Map stripped prompt strings back to exact `prompt_text` from the training Parquet."""
    if train_parquet_path is None or not train_parquet_path.exists():
        return {}
    df = pd.read_parquet(train_parquet_path, columns=["prompt_text"])
    lookup: dict[str, str] = {}
    for p_txt in df["prompt_text"].tolist():
        raw = str(p_txt)
        lookup[strip_chatml_special_tokens(raw).strip()] = raw
    return lookup


def restore_prompt_special_tokens(
    raw_prompt: str,
    template: str = "qwen_math",
    lookup: dict[str, str] | None = None,
) -> str:
    """Restore `<|im_start|>` / `<|im_end|>` stripped by `verl` `rollout_data_dir` dumps."""
    if "<|im_start|>" in raw_prompt:
        return raw_prompt
    if lookup:
        key = strip_chatml_special_tokens(raw_prompt).strip()
        if key in lookup:
            return lookup[key]
    if template == "qwen_math":
        m = _STRIPPED_CHATML_RE.match(raw_prompt.strip())
        if m:
            return (
                f"<|im_start|>system\n{m.group('sys')}<|im_end|>\n"
                f"<|im_start|>user\n{m.group('usr')}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
    return raw_prompt


def _clean_completion_trailing_eos(text: str) -> str:
    out = text
    changed = True
    while changed:
        changed = False
        for suffix in ("<|im_end|>", "<|endoftext|>"):
            if out.endswith(suffix):
                out = out[: -len(suffix)]
                changed = True
    return out


def _resolve_completion_eos_id(tokenizer: Any, template: str) -> int:
    if template == "qwen_math" and hasattr(tokenizer, "convert_tokens_to_ids"):
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != unk_id:
            return im_end_id
    return int(tokenizer.eos_token_id)


def _parse_file_step(path: Path, fallback: int = 0) -> int:
    stem = path.name.replace(".jsonl.gz", "").replace(".jsonl", "")
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else fallback


def load_rollout_steps(
    rollout_dir: Path,
    mode: str = "last_batch",
    start_step: int | None = None,
    end_step: int | None = None,
    filter_positive_only: bool = False,
    window_steps: int = 16,
    template: str = "qwen_math",
    prompt_lookup: dict[str, str] | None = None,
) -> list[tuple[int, list[dict]]]:
    """Load archived training rollouts grouped chronologically as `[(rl_step, records), ...]`."""
    files = sorted(
        list(rollout_dir.glob("*.jsonl.gz")) + list(rollout_dir.glob("*.jsonl")),
        key=lambda p: (_parse_file_step(p), p.name),
    )
    if not files:
        raise FileNotFoundError(f"No rollout JSONL files found in {rollout_dir}")

    if start_step is None and end_step is None:
        if mode == "last_batch":
            selected = [files[-1]]
        elif mode == "last_window":
            w = max(1, int(window_steps))
            selected = files[-w:]
        elif mode == "chrono":
            selected = files
        else:
            raise ValueError(
                f"Unsupported sft_replay mode '{mode}'. Expected 'last_window', 'last_batch', or 'chrono'."
            )
    else:
        selected = []
        for idx, path in enumerate(files, 1):
            step = _parse_file_step(path, fallback=idx)
            if start_step is not None and step < int(start_step):
                continue
            if end_step is not None and step > int(end_step):
                continue
            selected.append(path)

    step_batches: list[tuple[int, list[dict]]] = []
    for idx, path in enumerate(selected, 1):
        step = _parse_file_step(path, fallback=idx)
        batch_records: list[dict] = []
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "step" in rec:
                    with contextlib.suppress(TypeError, ValueError):
                        step = int(rec["step"])
                score = float(rec.get("score", rec.get("reward", 0.0)))
                if filter_positive_only and score <= 0.0:
                    continue
                prompt = rec.get("input", rec.get("prompt", ""))
                completion = rec.get("output", rec.get("completion", ""))
                if prompt and completion:
                    restored_prompt = restore_prompt_special_tokens(
                        str(prompt),
                        template=template,
                        lookup=prompt_lookup,
                    )
                    batch_records.append(
                        {
                            "prompt": restored_prompt,
                            "completion": _clean_completion_trailing_eos(str(completion)),
                            "score": score,
                        }
                    )
        if batch_records:
            step_batches.append((step, batch_records))

    return step_batches


def load_rollout_records(
    rollout_dir: Path,
    mode: str = "last_batch",
    start_step: int | None = None,
    end_step: int | None = None,
    filter_positive_only: bool = False,
    window_steps: int = 16,
    template: str = "qwen_math",
    prompt_lookup: dict[str, str] | None = None,
) -> list[dict]:
    """Load archived training rollouts as a flat list of `{prompt, completion, score}` dicts."""
    step_batches = load_rollout_steps(
        rollout_dir=rollout_dir,
        mode=mode,
        start_step=start_step,
        end_step=end_step,
        filter_positive_only=filter_positive_only,
        window_steps=window_steps,
        template=template,
        prompt_lookup=prompt_lookup,
    )
    return [rec for _, batch in step_batches for rec in batch]


def _forward_microbatch_loss(
    model,
    chunk: list[dict],
    tokenizer,
    max_len: int,
    completion_eos_id: int,
):
    import torch

    input_ids_list, labels_list = [], []
    for rec in chunk:
        p_ids = tokenizer.encode(rec["prompt"], add_special_tokens=False)
        c_ids = [
            *tokenizer.encode(
                _clean_completion_trailing_eos(rec["completion"]), add_special_tokens=False
            ),
            completion_eos_id,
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

    return model(input_ids=input_ids, attention_mask=attn_mask, labels=labels_t).loss


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mode = str(cfg.algo.mode)
    window_steps = int(cfg.algo.get("window_steps", 16))
    template = str(cfg.task.get("template", "qwen_math"))
    train_file_cfg = cfg.task.get("train_file")
    prompt_lookup = build_prompt_lookup(
        Path(str(train_file_cfg)) if train_file_cfg is not None else None
    )
    src_dir = Path(cfg.runs_root) / str(cfg.algo.source_run) / "rollouts_train"
    step_batches = load_rollout_steps(
        rollout_dir=src_dir,
        mode=mode,
        start_step=cfg.algo.start_step,
        end_step=cfg.algo.end_step,
        filter_positive_only=bool(cfg.algo.filter_positive_only),
        window_steps=window_steps,
        template=template,
        prompt_lookup=prompt_lookup,
    )
    total_rollouts = sum(len(b) for _, b in step_batches)
    print(
        f"[sft_replay] Loaded {total_rollouts} rollouts across {len(step_batches)} step file(s) "
        f"from {src_dir} (mode={mode})"
    )

    run_dir = Path(cfg.runs_root) / str(cfg.exp_name)
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_resolved.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))

    # Copy deterministic Step-0 A_0 into checkpoints/step_0 so lora_stats.jsonl matches RL runs
    init_adapter = Path(cfg.lora.init_adapter_dir)
    step0_dst = ckpt_dir / "step_0"
    if not step0_dst.exists():
        shutil.copytree(init_adapter, step0_dst)
    lora_stats_path = run_dir / "lora_stats.jsonl"

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.hf_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    completion_eos_id = _resolve_completion_eos_id(tokenizer, template)

    base = AutoModelForCausalLM.from_pretrained(
        cfg.model.hf_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    base.gradient_checkpointing_enable()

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
            tags=[*[str(t) for t in cfg.logging.tags], "sft_replay", f"mode_{mode}"],
            config=cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
        )

    micro_bs = int(cfg.algo.micro_batch_size)
    max_len = int(cfg.algo.max_seq_len)
    milestones = {int(s) for s in cfg.task.get("milestone_steps", [])}
    metrics_rows: list[dict] = []
    global_step = 0

    if mode == "chrono":
        # Strict 1 optimizer update per RL rollout batch so θ_MLE(t) aligns 1-to-1 with θ_RL(t)
        for rl_step, batch_records in step_batches:
            optimizer.zero_grad()
            n_micro = max(1, (len(batch_records) + micro_bs - 1) // micro_bs)
            running_loss = 0.0
            for idx in range(0, len(batch_records), micro_bs):
                chunk = batch_records[idx : idx + micro_bs]
                loss = _forward_microbatch_loss(model, chunk, tokenizer, max_len, completion_eos_id)
                (loss / n_micro).backward()
                running_loss += float(loss.detach().cpu())

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.algo.grad_clip))
            )
            optimizer.step()
            optimizer.zero_grad()
            global_step = int(rl_step)
            avg_loss = running_loss / n_micro
            row = {
                "step": global_step,
                "n_rollouts": len(batch_records),
                "sft_loss": round(avg_loss, 6),
                "grad_norm": round(grad_norm, 6),
            }
            metrics_rows.append(row)
            if wandb_run is not None:
                wandb_run.log({"sft/loss": avg_loss, "sft/grad_norm": grad_norm}, step=global_step)

            if global_step in milestones:
                ms_ckpt = ckpt_dir / f"step_{global_step}"
                ms_ckpt.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(ms_ckpt, safe_serialization=True)
                append_lora_stats_if_missing(lora_stats_path, step0_dst, ms_ckpt, step=global_step)
    else:
        records = [rec for _, batch in step_batches for rec in batch]
        batch_size = int(cfg.algo.batch_size)
        for epoch in range(int(cfg.algo.epochs)):
            for b_start in range(0, len(records), batch_size):
                macro_batch = records[b_start : b_start + batch_size]
                n_micro = max(1, (len(macro_batch) + micro_bs - 1) // micro_bs)
                optimizer.zero_grad()
                running_loss = 0.0
                for idx in range(0, len(macro_batch), micro_bs):
                    chunk = macro_batch[idx : idx + micro_bs]
                    loss = _forward_microbatch_loss(
                        model, chunk, tokenizer, max_len, completion_eos_id
                    )
                    (loss / n_micro).backward()
                    running_loss += float(loss.detach().cpu())

                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.algo.grad_clip))
                )
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                avg_loss = running_loss / n_micro
                metrics_rows.append(
                    {
                        "step": global_step,
                        "epoch": epoch,
                        "n_rollouts": len(macro_batch),
                        "sft_loss": round(avg_loss, 6),
                        "grad_norm": round(grad_norm, 6),
                    }
                )
                if wandb_run is not None:
                    wandb_run.log(
                        {"sft/loss": avg_loss, "sft/epoch": epoch, "sft/grad_norm": grad_norm},
                        step=global_step,
                    )

    out_ckpt = ckpt_dir / "final"
    out_ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_ckpt, safe_serialization=True)
    append_lora_stats_if_missing(lora_stats_path, step0_dst, out_ckpt, step=max(1, global_step))

    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as fh:
        for r in metrics_rows:
            fh.write(json.dumps(r) + "\n")

    (run_dir / "DONE").write_text("ok\n")
    if wandb_run is not None:
        wandb_run.finish()
    print(f"[sft_replay] Saved replay adapter -> {out_ckpt}")


if __name__ == "__main__":
    main()
