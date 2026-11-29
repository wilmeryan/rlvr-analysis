"""Maximum-Likelihood SFT Replay on archived RL rollout batches (D_t).

Implements Sheng et al. (arXiv:2611.33102) MLE replay:
- Standard next-token cross-entropy on completion tokens ONLY (prompt masked with -100).
- Trains on ALL archived rollouts (both right and wrong, unless `filter_positive_only=true`).
- Modes (`ReplayMode` enum):
  * `last_window` (default): last `window_steps` batches (4,096 unfiltered rollouts).
  * `last_batch`: single final rollout batch D_T (256 rollouts).
  * `chrono`: strict chronological replay (D_1 .. D_T) with 1 update per RL batch + milestone saves.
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

from rlvr_analysis.config import (
    CONFIGS_DIR,
    ENDOFTEXT_TOKEN,
    IM_END_TOKEN,
    IM_START_TOKEN,
    EnvSettings,
    PromptTemplate,
    ReplayMode,
    WorkspacePaths,
    get_logger,
)
from rlvr_analysis.train.telemetry import append_lora_stats_if_missing

logger = get_logger(__name__)

_STRIPPED_CHATML_RE = re.compile(
    r"^system\n(?P<sys>.*?)\nuser\n(?P<usr>.*)\nassistant\s*$",
    flags=re.DOTALL,
)


def strip_chatml_special_tokens(text: str) -> str:
    """Simulate `tokenizer.decode(..., skip_special_tokens=True)` on Qwen3 ChatML prompts."""
    return text.replace(IM_START_TOKEN, "").replace(IM_END_TOKEN, "").replace(ENDOFTEXT_TOKEN, "")


def build_prompt_lookup(train_parquet_path: Path | None) -> dict[str, str]:
    """Map stripped prompt strings back to exact `prompt_text` from the training Parquet."""
    if train_parquet_path is None or not train_parquet_path.exists():
        return {}
    df = pd.read_parquet(train_parquet_path, columns=["prompt_text"])
    return {strip_chatml_special_tokens(str(p)).strip(): str(p) for p in df["prompt_text"].tolist()}


def restore_prompt_special_tokens(
    raw_prompt: str,
    template: PromptTemplate | str = PromptTemplate.QWEN_MATH,
    lookup: dict[str, str] | None = None,
) -> str:
    """Restore `<|im_start|>` / `<|im_end|>` stripped by `verl` `rollout_data_dir` dumps."""
    tpl = PromptTemplate(template)
    if IM_START_TOKEN in raw_prompt:
        return raw_prompt
    if lookup:
        key = strip_chatml_special_tokens(raw_prompt).strip()
        if key in lookup:
            return lookup[key]
    if tpl is PromptTemplate.QWEN_MATH:
        m = _STRIPPED_CHATML_RE.match(raw_prompt.strip())
        if m:
            return (
                f"{IM_START_TOKEN}system\n{m.group('sys')}{IM_END_TOKEN}\n"
                f"{IM_START_TOKEN}user\n{m.group('usr')}{IM_END_TOKEN}\n"
                f"{IM_START_TOKEN}assistant\n"
            )
    return raw_prompt


def _clean_completion_trailing_eos(text: str) -> str:
    out = text
    changed = True
    while changed:
        changed = False
        for suffix in (IM_END_TOKEN, ENDOFTEXT_TOKEN):
            if out.endswith(suffix):
                out = out[: -len(suffix)]
                changed = True
    return out


def _resolve_completion_eos_id(tokenizer: Any, template: PromptTemplate | str) -> int:
    if PromptTemplate(template) is PromptTemplate.QWEN_MATH and hasattr(
        tokenizer, "convert_tokens_to_ids"
    ):
        im_end_id = tokenizer.convert_tokens_to_ids(IM_END_TOKEN)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != unk_id:
            return im_end_id
    return int(tokenizer.eos_token_id)


def load_rollout_steps(
    rollout_dir: Path,
    mode: ReplayMode | str = ReplayMode.LAST_BATCH,
    start_step: int | None = None,
    end_step: int | None = None,
    filter_positive_only: bool = False,
    window_steps: int = 16,
    template: PromptTemplate | str = PromptTemplate.QWEN_MATH,
    prompt_lookup: dict[str, str] | None = None,
) -> list[tuple[int, list[dict]]]:
    """Load archived training rollouts grouped chronologically as `[(rl_step, records), ...]`."""
    replay_mode = ReplayMode(mode)
    tpl = PromptTemplate(template)

    def _file_step(path: Path, fallback: int = 0) -> int:
        stem = path.name.replace(".jsonl.gz", "").replace(".jsonl", "")
        digits = "".join(ch for ch in stem if ch.isdigit())
        return int(digits) if digits else fallback

    files = sorted(
        list(rollout_dir.glob("*.jsonl.gz")) + list(rollout_dir.glob("*.jsonl")),
        key=lambda p: (_file_step(p), p.name),
    )
    if not files:
        raise FileNotFoundError(f"No rollout JSONL files found in {rollout_dir}")

    if start_step is None and end_step is None:
        if replay_mode is ReplayMode.LAST_BATCH:
            selected = [files[-1]]
        elif replay_mode is ReplayMode.LAST_WINDOW:
            selected = files[-max(1, int(window_steps)) :]
        else:
            selected = files
    else:
        selected = [
            path
            for idx, path in enumerate(files, 1)
            if (start_step is None or _file_step(path, idx) >= int(start_step))
            and (end_step is None or _file_step(path, idx) <= int(end_step))
        ]

    step_batches: list[tuple[int, list[dict]]] = []
    for idx, path in enumerate(selected, 1):
        step = _file_step(path, fallback=idx)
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
                    batch_records.append(
                        {
                            "prompt": restore_prompt_special_tokens(
                                str(prompt), template=tpl, lookup=prompt_lookup
                            ),
                            "completion": _clean_completion_trailing_eos(str(completion)),
                            "score": score,
                        }
                    )
        if batch_records:
            step_batches.append((step, batch_records))

    return step_batches


def load_rollout_records(
    rollout_dir: Path,
    mode: ReplayMode | str = ReplayMode.LAST_BATCH,
    start_step: int | None = None,
    end_step: int | None = None,
    filter_positive_only: bool = False,
    window_steps: int = 16,
    template: PromptTemplate | str = PromptTemplate.QWEN_MATH,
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


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    settings = EnvSettings()
    settings.apply_runtime_env(create_cache_dirs=True)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ws = WorkspacePaths.from_config(cfg)
    replay_mode = ReplayMode(cfg.algo.mode)
    tpl = PromptTemplate(cfg.task.get("template", PromptTemplate.QWEN_MATH))
    window_steps = int(cfg.algo.get("window_steps", 16))
    train_file_cfg = cfg.task.get("train_file")
    prompt_lookup = build_prompt_lookup(
        Path(str(train_file_cfg)) if train_file_cfg is not None else None
    )

    src_rollouts_dir = ws.run(str(cfg.algo.source_run)).rollouts_train_dir
    step_batches = load_rollout_steps(
        rollout_dir=src_rollouts_dir,
        mode=replay_mode,
        start_step=cfg.algo.start_step,
        end_step=cfg.algo.end_step,
        filter_positive_only=bool(cfg.algo.filter_positive_only),
        window_steps=window_steps,
        template=tpl,
        prompt_lookup=prompt_lookup,
    )
    total_rollouts = sum(len(b) for _, b in step_batches)
    logger.info(
        "Loaded %d rollouts across %d step file(s) from %s (mode=%s)",
        total_rollouts,
        len(step_batches),
        src_rollouts_dir,
        replay_mode,
    )

    paths = ws.run(str(cfg.exp_name))
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.config_resolved_file.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")

    init_adapter = Path(str(cfg.lora.init_adapter_dir))
    if not paths.step0_dir.exists():
        shutil.copytree(init_adapter, paths.step0_dir)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.hf_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    completion_eos_id = _resolve_completion_eos_id(tokenizer, tpl)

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
            project=settings.resolve_wandb_project(cfg.logging.get("wandb_project")),
            entity=settings.resolve_wandb_entity(cfg.logging.get("wandb_entity")),
            group=str(cfg.exp_group),
            name=str(cfg.exp_name),
            tags=[*[str(t) for t in cfg.logging.tags], "sft_replay", f"mode_{replay_mode}"],
            config=cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
        )

    micro_bs = int(cfg.algo.micro_batch_size)
    max_len = int(cfg.algo.max_seq_len)
    grad_clip = float(cfg.algo.grad_clip)
    milestones = {int(s) for s in cfg.task.get("milestone_steps", [])}
    metrics_rows: list[dict[str, Any]] = []

    def _microbatch_loss(chunk: list[dict]) -> Any:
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
        input_ids = torch.full(
            (len(chunk), max_t), tokenizer.pad_token_id, dtype=torch.long, device="cuda"
        )
        attn_mask = torch.zeros((len(chunk), max_t), dtype=torch.long, device="cuda")
        labels_t = torch.full((len(chunk), max_t), -100, dtype=torch.long, device="cuda")
        for b, (inp, lab) in enumerate(zip(input_ids_list, labels_list, strict=True)):
            input_ids[b, : inp.size(0)] = inp
            attn_mask[b, : inp.size(0)] = 1
            labels_t[b, : lab.size(0)] = lab
        return model(input_ids=input_ids, attention_mask=attn_mask, labels=labels_t).loss

    def _run_macro_step(batch_records: list[dict], step_num: int, epoch: int | None = None) -> None:
        optimizer.zero_grad()
        n_micro = max(1, (len(batch_records) + micro_bs - 1) // micro_bs)
        running_loss = 0.0
        for idx in range(0, len(batch_records), micro_bs):
            loss = _microbatch_loss(batch_records[idx : idx + micro_bs])
            (loss / n_micro).backward()
            running_loss += float(loss.detach().cpu())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
        optimizer.step()
        optimizer.zero_grad()
        avg_loss = running_loss / n_micro

        row: dict[str, Any] = {
            "step": step_num,
            "n_rollouts": len(batch_records),
            "sft_loss": round(avg_loss, 6),
            "grad_norm": round(grad_norm, 6),
        }
        wb_payload: dict[str, float | int] = {"sft/loss": avg_loss, "sft/grad_norm": grad_norm}
        if epoch is not None:
            row["epoch"] = epoch
            wb_payload["sft/epoch"] = epoch
        metrics_rows.append(row)
        if wandb_run is not None:
            wandb_run.log(wb_payload, step=step_num)

    global_step = 0
    if replay_mode is ReplayMode.CHRONO:
        for rl_step, batch_records in step_batches:
            global_step = int(rl_step)
            _run_macro_step(batch_records, step_num=global_step)
            if global_step in milestones:
                ms_ckpt = paths.step_ckpt_dir(global_step)
                ms_ckpt.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(ms_ckpt, safe_serialization=True)
                append_lora_stats_if_missing(
                    paths.lora_stats_file, paths.step0_dir, ms_ckpt, step=global_step
                )
    else:
        records = [rec for _, batch in step_batches for rec in batch]
        batch_size = int(cfg.algo.batch_size)
        for epoch in range(int(cfg.algo.epochs)):
            for b_start in range(0, len(records), batch_size):
                global_step += 1
                _run_macro_step(
                    records[b_start : b_start + batch_size], step_num=global_step, epoch=epoch
                )

    paths.final_ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(paths.final_ckpt_dir, safe_serialization=True)
    append_lora_stats_if_missing(
        paths.lora_stats_file, paths.step0_dir, paths.final_ckpt_dir, step=max(1, global_step)
    )

    with paths.metrics_file.open("w", encoding="utf-8") as fh:
        for r in metrics_rows:
            fh.write(json.dumps(r) + "\n")

    paths.done_file.write_text("ok\n", encoding="utf-8")
    if wandb_run is not None:
        wandb_run.finish()
    logger.info("Saved replay adapter -> %s", paths.final_ckpt_dir)


if __name__ == "__main__":
    main()
