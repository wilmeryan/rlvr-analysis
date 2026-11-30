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

import re
import shutil
from pathlib import Path
from typing import Any, cast

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from rlvr_analysis.config import EnvSettings, WorkspacePaths, get_logger, optional_path
from rlvr_analysis.constants import (
    CONFIGS_DIR,
    DONE_MARKER_TEXT,
    ENDOFTEXT_TOKEN,
    HYDRA_CONFIG_NAME,
    IM_END_TOKEN,
    IM_START_TOKEN,
    PROMPT_TEXT_COLUMN,
    SFT_IGNORE_LABEL_ID,
    TEXT_ENCODING,
    WANDB_SFT_EPOCH_KEY,
    WANDB_SFT_GRAD_NORM_KEY,
    WANDB_SFT_LOSS_KEY,
    WANDB_TAG_SFT_REPLAY,
    ChatRole,
    PromptTemplate,
    ReplayMode,
    StopReason,
)
from rlvr_analysis.data.templates import render_chatml_prompt
from rlvr_analysis.io_utils import iter_jsonl, list_rollout_files, rollout_file_step, write_jsonl
from rlvr_analysis.schemas import (
    ReplayRecord,
    RolloutKey,
    SftStepMetrics,
    rollout_completion,
    rollout_prompt,
    rollout_score,
    rollout_step,
)
from rlvr_analysis.train.telemetry import append_lora_stats_if_missing

logger = get_logger(__name__)

_STRIPPED_CHATML_RE = re.compile(
    rf"^{ChatRole.SYSTEM}\n(?P<sys>.*?)\n{ChatRole.USER}\n(?P<usr>.*)\n{ChatRole.ASSISTANT}\s*$",
    flags=re.DOTALL,
)
_GPU_DEVICE = "cuda"
_CPU_DEVICE = "cpu"
# Re-tokenizing decoded text (`skip_special_tokens=True`) can lose 1-4 tokens from BPE re-merging
# or stripped special tokens; treat completions within this margin of max_response_tokens as cut off.
_TRUNCATION_TOKEN_MARGIN = 4


def strip_chatml_special_tokens(text: str) -> str:
    """Simulate `tokenizer.decode(..., skip_special_tokens=True)` on Qwen3 ChatML prompts."""
    return text.replace(IM_START_TOKEN, "").replace(IM_END_TOKEN, "").replace(ENDOFTEXT_TOKEN, "")


def build_prompt_lookup(train_parquet_path: Path | None) -> dict[str, str]:
    """Map stripped prompt strings back to exact `prompt_text` from the training Parquet."""
    if train_parquet_path is None or not train_parquet_path.exists():
        return {}
    df = pd.read_parquet(train_parquet_path, columns=[PROMPT_TEXT_COLUMN])
    return {
        strip_chatml_special_tokens(str(p)).strip(): str(p) for p in df[PROMPT_TEXT_COLUMN].tolist()
    }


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
            return render_chatml_prompt(system=m.group("sys"), user=m.group("usr"))
    return raw_prompt


def _split_completion_trailing_eos(text: str) -> tuple[str, str | None]:
    """Strip trailing EOS/turn-end tokens and return `(clean_text, innermost_stop_token)`."""
    out = text
    stripped_tokens: list[str] = []
    changed = True
    while changed:
        changed = False
        for suffix in (IM_END_TOKEN, ENDOFTEXT_TOKEN):
            if out.endswith(suffix):
                out = out[: -len(suffix)]
                stripped_tokens.append(suffix)
                changed = True
    # The last token popped is the innermost one immediately following the completion text.
    return out, (stripped_tokens[-1] if stripped_tokens else None)


def _clean_completion_trailing_eos(text: str) -> str:
    return _split_completion_trailing_eos(text)[0]


def _resolve_completion_eos_id(tokenizer: Any, template: PromptTemplate | str) -> int:
    """Return the model tokenizer's default EOS token ID when a rollout dump omits stop tokens.

    Always uses `tokenizer.eos_token_id` as the fallback (not `<|im_end|>` on Base models): in
    `Qwen3-*-Base`, `eos_token_id` is `<|endoftext|>`, whereas Chat/Instruct tokenizers already
    set `eos_token_id` to `<|im_end|>`. If a dumped rollout explicitly ended with `<|im_end|>`,
    `_resolve_record_eos_id` preserves that stop token instead of relabeling it.
    """
    PromptTemplate(template)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no eos_token_id; cannot construct SFT completion targets.")
    return int(tokenizer.eos_token_id)


def _resolve_record_eos_id(rec: ReplayRecord, tokenizer: Any, default_eos_id: int) -> int:
    """Preserve an explicit trailing stop token (`<|im_end|>` vs `<|endoftext|>`).

    Note: default `verl` `rollout_data_dir` dumps decode with `skip_special_tokens=True` and omit
    stop tokens, in which case `rec.trailing_eos` is `None` and this falls back to `default_eos_id`
    (`tokenizer.eos_token_id`). When dumps retain special tokens, the actual stop token is kept.
    """
    if rec.trailing_eos is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
        tid = tokenizer.convert_tokens_to_ids(rec.trailing_eos)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if isinstance(tid, int) and tid >= 0 and tid != unk_id:
            return tid
    return default_eos_id


def is_truncated_rollout(
    rec: ReplayRecord,
    completion_len: int,
    max_response_tokens: int | None = None,
    *,
    margin: int = _TRUNCATION_TOKEN_MARGIN,
) -> bool:
    """True when an RL rollout hit the length cap without emitting a stop token."""
    if rec.stop_reason is not None:
        return rec.stop_reason.strip().lower() == StopReason.LENGTH.value
    if rec.trailing_eos is not None:
        return False
    if max_response_tokens is None or max_response_tokens <= 0:
        return False
    effective_len = max(completion_len, rec.completion_len or 0)
    effective_margin = max(0, margin) if max_response_tokens >= 64 else 0
    return effective_len >= max(1, max_response_tokens - effective_margin)


def build_sft_token_example(
    prompt_ids: list[int],
    completion_ids: list[int],
    eos_id: int | None,
    max_len: int,
    *,
    append_eos: bool = True,
) -> tuple[list[int], list[int]]:
    """Build `(input_ids, labels)` for MLE replay: loss on completion (+ optional EOS), prompt masked."""
    target_ids = (
        [*completion_ids, eos_id] if (append_eos and eos_id is not None) else list(completion_ids)
    )
    input_ids = (prompt_ids + target_ids)[:max_len]
    labels = ([SFT_IGNORE_LABEL_ID] * len(prompt_ids) + target_ids)[:max_len]
    return input_ids, labels


def load_rollout_steps(
    rollout_dir: Path,
    mode: ReplayMode | str = ReplayMode.LAST_BATCH,
    start_step: int | None = None,
    end_step: int | None = None,
    filter_positive_only: bool = False,
    window_steps: int = 16,
    template: PromptTemplate | str = PromptTemplate.QWEN_MATH,
    prompt_lookup: dict[str, str] | None = None,
) -> list[tuple[int, list[ReplayRecord]]]:
    """Load archived training rollouts grouped chronologically as `[(rl_step, records), ...]`."""
    replay_mode = ReplayMode(mode)
    tpl = PromptTemplate(template)

    files = list_rollout_files(rollout_dir)
    if not files:
        raise FileNotFoundError(f"No rollout JSONL files found in {rollout_dir}")

    def _file_step(path: Path, fallback: int) -> int:
        step = rollout_file_step(path)
        return step if step is not None else fallback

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

    step_batches: list[tuple[int, list[ReplayRecord]]] = []
    for idx, path in enumerate(selected, 1):
        step = _file_step(path, fallback=idx)
        batch_records: list[ReplayRecord] = []
        for rec in iter_jsonl(path):
            rec_step = rollout_step(rec)
            if rec_step is not None:
                step = rec_step
            score = rollout_score(rec)
            if filter_positive_only and score <= 0.0:
                continue
            prompt = rollout_prompt(rec)
            completion = rollout_completion(rec)
            if prompt and completion:
                clean_completion, trailing_eos = _split_completion_trailing_eos(completion)
                raw_stop = rec.get(RolloutKey.STOP_REASON) or rec.get(RolloutKey.FINISH_REASON)
                stop_reason = str(raw_stop).strip() if raw_stop is not None else None
                raw_len = rec.get(RolloutKey.COMPLETION_LEN)
                logged_len = int(raw_len) if raw_len is not None else None
                batch_records.append(
                    ReplayRecord(
                        prompt=restore_prompt_special_tokens(
                            prompt, template=tpl, lookup=prompt_lookup
                        ),
                        completion=clean_completion,
                        score=score,
                        stop_reason=stop_reason or None,
                        trailing_eos=trailing_eos,
                        completion_len=logged_len,
                    )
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
) -> list[ReplayRecord]:
    """Load archived training rollouts as a flat list of `ReplayRecord`s."""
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


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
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
    prompt_lookup = build_prompt_lookup(optional_path(cfg.task.get("train_file")))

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
    # SFT replay always trains from scratch; clear stale markers/stats on re-runs into the same dir.
    paths.lora_stats_file.unlink(missing_ok=True)
    paths.done_file.unlink(missing_ok=True)
    paths.config_resolved_file.write_text(
        OmegaConf.to_yaml(cfg, resolve=True), encoding=TEXT_ENCODING
    )

    init_adapter = Path(str(cfg.lora.init_adapter_dir))
    if not paths.step0_dir.exists():
        shutil.copytree(init_adapter, paths.step0_dir)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.hf_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    completion_eos_id = _resolve_completion_eos_id(tokenizer, tpl)

    device = _GPU_DEVICE if torch.cuda.is_available() else _CPU_DEVICE
    if device == _CPU_DEVICE:
        logger.warning("CUDA unavailable; running SFT replay on CPU (smoke / unit tests only).")
    base = AutoModelForCausalLM.from_pretrained(
        cfg.model.hf_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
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

        wandb_project, wandb_entity = settings.resolve_wandb_target(cfg.logging)
        wandb_run = wandb.init(
            project=wandb_project,
            entity=wandb_entity,
            group=str(cfg.exp_group),
            name=str(cfg.exp_name),
            tags=[
                *[str(t) for t in cfg.logging.tags],
                WANDB_TAG_SFT_REPLAY,
                f"mode_{replay_mode}",
            ],
            config=cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
        )

    micro_bs = int(cfg.algo.micro_batch_size)
    max_len = int(cfg.algo.max_seq_len)
    max_resp_tokens = int(cfg.model.max_response_tokens)
    grad_clip = float(cfg.algo.grad_clip)
    milestones = {int(s) for s in cfg.task.get("milestone_steps", [])}
    metrics_rows: list[SftStepMetrics] = []

    def _microbatch_loss(chunk: list[ReplayRecord]) -> Any:
        input_ids_list, labels_list = [], []
        for rec in chunk:
            clean_comp, inline_eos = _split_completion_trailing_eos(rec.completion)
            eff_rec = (
                rec
                if rec.trailing_eos is not None or inline_eos is None
                else rec.model_copy(update={"completion": clean_comp, "trailing_eos": inline_eos})
            )
            comp_ids = tokenizer.encode(clean_comp, add_special_tokens=False)
            truncated = is_truncated_rollout(eff_rec, len(comp_ids), max_resp_tokens)
            eos_id = _resolve_record_eos_id(eff_rec, tokenizer, default_eos_id=completion_eos_id)
            full, labels = build_sft_token_example(
                prompt_ids=tokenizer.encode(eff_rec.prompt, add_special_tokens=False),
                completion_ids=comp_ids,
                eos_id=eos_id,
                max_len=max_len,
                append_eos=not truncated,
            )
            input_ids_list.append(torch.tensor(full, dtype=torch.long))
            labels_list.append(torch.tensor(labels, dtype=torch.long))

        max_t = max(t.size(0) for t in input_ids_list)
        input_ids = torch.full(
            (len(chunk), max_t), tokenizer.pad_token_id, dtype=torch.long, device=device
        )
        attn_mask = torch.zeros((len(chunk), max_t), dtype=torch.long, device=device)
        labels_t = torch.full(
            (len(chunk), max_t), SFT_IGNORE_LABEL_ID, dtype=torch.long, device=device
        )
        for b, (inp, lab) in enumerate(zip(input_ids_list, labels_list, strict=True)):
            input_ids[b, : inp.size(0)] = inp
            attn_mask[b, : inp.size(0)] = 1
            labels_t[b, : lab.size(0)] = lab
        return model(input_ids=input_ids, attention_mask=attn_mask, labels=labels_t).loss

    def _run_macro_step(
        batch_records: list[ReplayRecord], step_num: int, epoch: int | None = None
    ) -> None:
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

        wb_payload: dict[str, float | int] = {
            WANDB_SFT_LOSS_KEY: avg_loss,
            WANDB_SFT_GRAD_NORM_KEY: grad_norm,
        }
        optional: dict[str, int] = {}
        if epoch is not None:
            optional["epoch"] = epoch
            wb_payload[WANDB_SFT_EPOCH_KEY] = epoch
        metrics_rows.append(
            SftStepMetrics(
                step=step_num,
                n_rollouts=len(batch_records),
                sft_loss=avg_loss,
                grad_norm=grad_norm,
                **optional,
            )
        )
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

    write_jsonl(paths.metrics_file, metrics_rows)

    if wandb_run is not None:
        wandb_run.finish()
    paths.done_file.write_text(DONE_MARKER_TEXT, encoding=TEXT_ENCODING)
    logger.info("Saved replay adapter -> %s", paths.final_ckpt_dir)


if __name__ == "__main__":
    main()
