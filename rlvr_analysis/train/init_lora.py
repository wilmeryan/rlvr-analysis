"""Initialize and save deterministic Step-0 A_0 PEFT LoRA adapters before RL starts.

Why this is mandatory:
1. Post 2 (`cos(a_final, a_0)`) requires exact Step-0 `A_0` weights (irrecoverable after step 1).
2. Post 3 (cross-seed ΔW Gram matrices) requires identical `A_0` across RL rollout seeds.
3. Explicitly excludes `lm_head` so `W_U` stays frozen for Post 2 logit-lens readouts.

Supported `lora.init_mode` modes:
- `kaiming` (default, `B_0 = 0`): PEFT Kaiming-uniform `A_0`, optionally scaled by `lora.a0_scale`.
- `pglora` (`B_0 = 0`): Step-0 Dr. GRPO policy-gradient SVD `A_0`, setting `A_0` rows to the
  top-`r` right singular vectors of a single Step-0 Dr. GRPO batch gradient `∇_W L_GRPO` scaled to
  matched row norm `a0_scale * sqrt(1/3)` (base weights untouched).
- `geora` (`arXiv:2601.09361v4`, Eqs. 1–8): data-free `W_0`-masking SVD (`W_Geo = W * (M_Spec | M_Euc)`
  at sparsity `rho=0.2`), setting `A_0 = Sigma^{1/2} V^T`, `B_0 = U Sigma^{1/2}`, and saving the frozen
  residual base model `W_res = W - (alpha/r) B_0 A_0` to `lora.geora_base_model_dir`.
"""

from __future__ import annotations

import gc
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

from rlvr_analysis.config import AdapterPaths, EnvSettings, get_logger, optional_path
from rlvr_analysis.constants import (
    CONFIGS_DIR,
    FORBIDDEN_LORA_TARGETS,
    HYDRA_CONFIG_NAME,
    PEFT_DEFAULT_ADAPTER,
    SFT_IGNORE_LABEL_ID,
    LoraInitMode,
    PromptTemplate,
    TaskName,
)
from rlvr_analysis.data.templates import stop_policy_for_template
from rlvr_analysis.data.verifiers import verify_completion
from rlvr_analysis.eval.sampling import build_sampling_params, resolve_stop_token_ids
from rlvr_analysis.io_utils import iter_jsonl, read_json, write_json, write_jsonl
from rlvr_analysis.schemas import (
    AdapterConfig,
    InitAdapterMeta,
    load_dataset_rows,
    rollout_completion,
    rollout_prompt,
    rollout_score,
)
from rlvr_analysis.train.run_sft_replay import (
    build_sft_token_example,
    restore_prompt_special_tokens,
)
from rlvr_analysis.train.telemetry import _layer_and_module

logger = get_logger(__name__)

_KAIMING_ROW_NORM = math.sqrt(1.0 / 3.0)
_ADV_EPS = 1e-8
_SVD_EXACT_DIM_MAX = 128
_SVD_LOWRANK_Q = 64
_SVD_LOWRANK_NITER = 8
_PG_MICRO_BATCH_SIZE = 2


def validate_lora_targets(target_modules: list[str]) -> None:
    """Enforce that lm_head/embed_tokens are never adapted so unembedding coordinates stay fixed."""
    forbidden_found = FORBIDDEN_LORA_TARGETS.intersection(target_modules)
    if forbidden_found:
        raise ValueError(
            f"target_modules must exclude {sorted(FORBIDDEN_LORA_TARGETS)}; got {target_modules}"
        )


def generate_step0_pg_rollouts(cfg: DictConfig, out_jsonl: Path) -> Path:
    """Sample and grade one Step-0 rollout batch (`prompts_per_step * group_size`) with vLLM."""
    from vllm import LLM

    task = TaskName(cfg.task.name)
    tpl = PromptTemplate(cfg.task.template)
    train_path = Path(str(cfg.task.train_file))
    rows = load_dataset_rows(train_path)
    n_prompts = min(int(cfg.algo.prompts_per_step), len(rows))
    group_size = int(cfg.algo.group_size)
    seed = int(cfg.get("seed", 1))

    import numpy as np

    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(rows), size=n_prompts, replace=False)
    selected = [rows[int(i)] for i in chosen_idx]
    prompts = [r.prompt_text for r in selected]

    max_resp = int(cfg.model.max_response_tokens)
    llm = LLM(
        model=str(cfg.model.hf_path),
        dtype=str(cfg.model.dtype),
        enable_lora=False,
        gpu_memory_utilization=0.80,
        max_model_len=int(cfg.model.max_prompt_tokens) + max_resp,
    )
    try:
        tokenizer = llm.get_tokenizer()
        stop_ids = resolve_stop_token_ids(tokenizer, stop_policy_for_template(tpl))
        sp = build_sampling_params(
            tokenizer,
            tpl,
            n=group_size,
            temperature=float(cfg.algo.temperature),
            top_p=float(cfg.algo.top_p),
            max_tokens=max_resp,
            seed=seed,
            stop_token_ids=stop_ids,
        )
        outputs = llm.generate(prompts, sp)
    finally:
        del llm
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    records: list[dict[str, Any]] = []
    for row, out in zip(selected, outputs, strict=True):
        for cand in out.outputs:
            res = verify_completion(task.value, cand.text, row.reward_model.ground_truth)
            records.append(
                {
                    "prompt_id": row.extra_info.prompt_id,
                    "prompt": row.prompt_text,
                    "completion": cand.text,
                    "score": float(res.score),
                    "parse_ok": bool(res.parse_ok),
                    "stop_reason": str(cand.finish_reason),
                }
            )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_jsonl, records)
    logger.info("Saved %d Step-0 PG rollouts -> %s", len(records), out_jsonl)
    return out_jsonl


def compute_step0_pg_svd_rows(
    *,
    hf_model_path: str,
    rollouts_path: Path,
    target_modules: list[str],
    rank: int,
    a0_scale: float,
    loss_scale_factor: int,
    max_seq_len: int,
    template: PromptTemplate | str = PromptTemplate.QWEN_MATH,
    init_seed: int = 42,
) -> dict[tuple[int, str], Any]:
    """Compute `(layer, module) -> [rank, d_in]` top-`r` right singular vectors of `∇_W L_DrGRPO`."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    grouped: dict[str, list[tuple[str, float, bool]]] = defaultdict(list)
    for rec in iter_jsonl(rollouts_path):
        prompt = restore_prompt_special_tokens(rollout_prompt(rec), template=template)
        comp = rollout_completion(rec)
        stop_reason = str(rec.get("stop_reason") or rec.get("finish_reason") or "stop")
        if prompt and comp:
            grouped[prompt].append((comp, rollout_score(rec), stop_reason == "length"))

    active_examples: list[tuple[str, str, float, bool]] = []
    n_total = 0
    for prompt, items in grouped.items():
        n_total += len(items)
        if len(items) < 2:
            continue
        mean_r = sum(sc for _, sc, _ in items) / len(items)
        for comp, sc, is_trunc in items:
            adv = sc - mean_r
            if abs(adv) > _ADV_EPS:
                active_examples.append((prompt, comp, adv, is_trunc))

    if not active_examples or n_total == 0:
        raise ValueError(
            f"Step-0 rollouts in {rollouts_path} produced 0 non-zero-advantage examples "
            f"(n_total={n_total}); cannot compute policy-gradient SVD initialization."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(hf_model_path)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_id or 0))

    model = AutoModelForCausalLM.from_pretrained(
        hf_model_path,
        torch_dtype=dtype,
        device_map=device.type,
    )
    model.train()
    for param in model.parameters():
        param.requires_grad_(False)
    if device.type == "cuda":
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_set = set(target_modules)
    tracked: dict[tuple[int, str], Any] = {}
    for name, mod in model.named_modules():
        layer, leaf = _layer_and_module(name)
        if layer >= 0 and leaf in target_set and hasattr(mod, "weight"):
            mod.weight.requires_grad_(True)
            tracked[(layer, leaf)] = mod.weight

    if not tracked:
        raise ValueError(f"No target modules {target_modules} matched in {hf_model_path}.")

    logger.info(
        "Accumulating Step-0 Dr. GRPO gradients over %d/%d active rollouts across %d modules...",
        len(active_examples),
        n_total,
        len(tracked),
    )

    denom = float(n_total) * float(loss_scale_factor)
    for start in range(0, len(active_examples), _PG_MICRO_BATCH_SIZE):
        chunk = active_examples[start : start + _PG_MICRO_BATCH_SIZE]
        seqs: list[tuple[list[int], list[int], float]] = []
        for prompt, comp, adv, is_trunc in chunk:
            p_ids = tokenizer.encode(prompt, add_special_tokens=False)
            c_ids = tokenizer.encode(comp, add_special_tokens=False)
            append_eos = (not is_trunc) and (not c_ids or c_ids[-1] != eos_id)
            inp, lbl = build_sft_token_example(
                prompt_ids=p_ids,
                completion_ids=c_ids,
                eos_id=eos_id,
                max_len=max_seq_len,
                append_eos=append_eos,
            )
            if any(x != SFT_IGNORE_LABEL_ID for x in lbl[1:]):
                seqs.append((inp, lbl, adv))
        if not seqs:
            continue

        max_l = max(len(inp) for inp, _, _ in seqs)
        input_ids = torch.tensor(
            [inp + [pad_id] * (max_l - len(inp)) for inp, _, _ in seqs],
            dtype=torch.long,
            device=device,
        )
        attn_mask = torch.tensor(
            [[1] * len(inp) + [0] * (max_l - len(inp)) for inp, _, _ in seqs],
            dtype=torch.long,
            device=device,
        )
        labels = torch.tensor(
            [lbl + [SFT_IGNORE_LABEL_ID] * (max_l - len(lbl)) for _, lbl, _ in seqs],
            dtype=torch.long,
            device=device,
        )
        adv_t = torch.tensor([adv for _, _, adv in seqs], dtype=torch.float32, device=device)

        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        per_tok_nll = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=SFT_IGNORE_LABEL_ID,
            reduction="none",
        ).view(shift_labels.size())
        seq_nll_sum = per_tok_nll.sum(dim=1)
        mb_loss = torch.sum((adv_t / denom) * seq_nll_sum)
        mb_loss.backward()

    torch.manual_seed(int(init_seed))
    row_norm = float(a0_scale) * _KAIMING_ROW_NORM
    svd_rows: dict[tuple[int, str], Any] = {}

    with torch.no_grad():
        for key, weight in sorted(tracked.items()):
            grad = weight.grad
            if grad is None:
                raise RuntimeError(f"Module {key} received None gradient during Step-0 PG pass.")
            g_f32 = grad.detach().float()
            min_dim = min(g_f32.shape)
            if rank > min_dim:
                raise ValueError(f"Requested rank={rank} exceeds module {key} min_dim={min_dim}.")

            if min_dim <= _SVD_EXACT_DIM_MAX:
                _, _, vh = torch.linalg.svd(g_f32, full_matrices=False)
                v_top = vh[:rank].contiguous()
            else:
                q = min(max(rank + 16, _SVD_LOWRANK_Q), min_dim)
                u_gt, _, _ = torch.svd_lowrank(g_f32.transpose(0, 1), q=q, niter=_SVD_LOWRANK_NITER)
                v_top = u_gt[:, :rank].transpose(0, 1).contiguous()

            v_top = v_top / v_top.norm(dim=1, keepdim=True).clamp_min(1e-12)
            # Deterministic ±1 row orientation: largest-magnitude coordinate non-negative.
            max_idx = v_top.abs().argmax(dim=1, keepdim=True)
            signs = torch.where(v_top.gather(1, max_idx) < 0.0, -1.0, 1.0)
            v_oriented = (signs * row_norm) * v_top
            svd_rows[key] = v_oriented.cpu()

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return svd_rows


def _exact_abs_quantile(tensor: Any, q: float) -> Any:
    """Exact quantile of `|tensor|` using `kthvalue` (avoids `torch.quantile`'s 2^24 size cap)."""
    import torch

    flat = tensor.abs().reshape(-1)
    k = max(1, min(int(flat.numel()), math.ceil(q * flat.numel())))
    return torch.kthvalue(flat, k).values


def compute_geora_init(
    *,
    hf_model_path: str,
    target_modules: list[str],
    rank: int,
    alpha: int,
    rho: float,
    residual_base_out_dir: Path,
) -> dict[tuple[int, str], tuple[Any, Any]]:
    """Compute exact GeoRA (`arXiv:2601.09361v4`, Eqs. 1–8) `(A_Geo, B_Geo)` and save `W_res`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not (0.0 < rho < 1.0):
        raise ValueError(f"GeoRA sparsity ratio rho must be in (0, 1), got {rho}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    # Adapters are serialized in bfloat16; quantize (A_Geo, B_Geo) before subtracting from W
    # so W_res + (alpha / r) B_Geo A_Geo == W holds without BF16 rounding drift.
    adapter_dtype = torch.bfloat16

    logger.info(
        "Computing GeoRA init (r=%d, alpha=%d, rho=%.3f) from %s -> residual base %s",
        rank,
        alpha,
        rho,
        hf_model_path,
        residual_base_out_dir,
    )
    tokenizer = AutoTokenizer.from_pretrained(hf_model_path)
    model = AutoModelForCausalLM.from_pretrained(hf_model_path, torch_dtype=load_dtype)

    target_set = set(target_modules)
    scale = float(alpha) / float(rank)
    geora_factors: dict[tuple[int, str], tuple[Any, Any]] = {}

    with torch.no_grad():
        for name, mod in model.named_modules():
            layer, leaf = _layer_and_module(name)
            if not (layer >= 0 and leaf in target_set and hasattr(mod, "weight")):
                continue
            orig_dtype = mod.weight.dtype
            w_f32 = mod.weight.detach().to(device=device, dtype=torch.float32)
            min_dim = min(int(w_f32.shape[0]), int(w_f32.shape[1]))
            if rank > min_dim:
                raise ValueError(f"Requested rank={rank} exceeds {name} min_dim={min_dim}.")

            # Eq. (6): spectral prior M_Spec on bottom rho-fraction of |W_hat_r|
            u, s, vh = torch.linalg.svd(w_f32, full_matrices=False)
            w_hat_r = (u[:, :rank] * s[:rank]) @ vh[:rank, :]
            tau_spec = _exact_abs_quantile(w_hat_r, rho)
            m_spec = w_hat_r.abs() <= tau_spec

            # Eq. (7): Euclidean prior M_Euc on bottom rho-fraction of |W|
            tau_euc = _exact_abs_quantile(w_f32, rho)
            m_euc = w_f32.abs() <= tau_euc

            # Eq. (8): union geometry-constrained matrix W_Geo
            w_geo = torch.where(m_spec | m_euc, w_f32, torch.zeros_like(w_f32))

            # Eqs. (1)-(3): top-r SVD of W_Geo -> symmetric A_Geo, B_Geo
            u_g, s_g, vh_g = torch.linalg.svd(w_geo, full_matrices=False)
            sqrt_s = s_g[:rank].clamp_min(0.0).sqrt()
            a_geo = (sqrt_s.unsqueeze(1) * vh_g[:rank, :]).to(dtype=adapter_dtype)
            b_geo = (u_g[:, :rank] * sqrt_s.unsqueeze(0)).to(dtype=adapter_dtype)

            # Eq. (4): function-preserving frozen residual W_res = W - (alpha / r) B_Geo A_Geo
            delta_w = scale * (b_geo.float() @ a_geo.float())
            w_res = (w_f32 - delta_w).to(device="cpu", dtype=orig_dtype)
            mod.weight.data.copy_(w_res)

            geora_factors[(layer, leaf)] = (a_geo.cpu(), b_geo.cpu())

    if not geora_factors:
        raise ValueError(f"No target modules {target_modules} matched in {hf_model_path}.")

    residual_base_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(residual_base_out_dir, safe_serialization=True)
    tokenizer.save_pretrained(residual_base_out_dir)
    logger.info(
        "Saved GeoRA residual base checkpoint (%d adapted layers) -> %s",
        len(geora_factors),
        residual_base_out_dir,
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return geora_factors


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    EnvSettings().apply_runtime_env(create_cache_dirs=True)
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    target_modules = list(cfg.lora.target_modules)
    validate_lora_targets(target_modules)

    init_mode = LoraInitMode(cfg.lora.get("init_mode", LoraInitMode.KAIMING))
    a0_scale = float(cfg.lora.get("a0_scale", 1.0))
    if a0_scale <= 0.0:
        raise ValueError(f"lora.a0_scale must be positive; got {a0_scale}")

    out_dir = Path(str(cfg.lora.init_adapter_dir))
    adapter = AdapterPaths(root=out_dir)
    geora_base_opt = optional_path(cfg.lora.get("geora_base_model_dir"))
    geora_ready = init_mode is not LoraInitMode.GEORA or (
        geora_base_opt is not None and (geora_base_opt / "config.json").is_file()
    )
    if adapter.has_weights() and geora_ready:
        logger.info("Step-0 adapter already exists at %s; skipping overwrite.", out_dir)
        return

    pg_rows: dict[tuple[int, str], Any] | None = None
    geora_factors: dict[tuple[int, str], tuple[Any, Any]] | None = None
    geora_rho: float | None = None
    geora_base_dir: Path | None = None

    if init_mode is LoraInitMode.PGLORA:
        rollouts_opt = optional_path(cfg.lora.get("pg_rollouts_file"))
        if rollouts_opt is None:
            rollouts_opt = out_dir.parent / f"step0_pg_rollouts_{cfg.task.name}_s{cfg.seed}.jsonl"
        if not rollouts_opt.exists():
            generate_step0_pg_rollouts(cfg, rollouts_opt)
        max_seq = int(cfg.model.max_prompt_tokens) + int(cfg.model.max_response_tokens)
        pg_rows = compute_step0_pg_svd_rows(
            hf_model_path=str(cfg.model.hf_path),
            rollouts_path=rollouts_opt,
            target_modules=target_modules,
            rank=int(cfg.lora.rank),
            a0_scale=a0_scale,
            loss_scale_factor=int(cfg.algo.loss_scale_factor),
            max_seq_len=max_seq,
            template=str(cfg.task.template),
            init_seed=int(cfg.lora.init_seed),
        )
    elif init_mode is LoraInitMode.GEORA:
        geora_rho = float(cfg.lora.get("geora_rho", 0.2))
        geora_base_dir = optional_path(cfg.lora.get("geora_base_model_dir"))
        if geora_base_dir is None:
            raise ValueError(
                "lora.init_mode=geora requires setting lora.geora_base_model_dir for W_res."
            )
        geora_factors = compute_geora_init(
            hf_model_path=str(cfg.model.hf_path),
            target_modules=target_modules,
            rank=int(cfg.lora.rank),
            alpha=int(cfg.lora.alpha),
            rho=geora_rho,
            residual_base_out_dir=geora_base_dir,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(cfg.lora.init_seed))

    logger.info(
        "Initializing %s LoRA r=%s, alpha=%s, seed=%s, mode=%s, a0_scale=%s",
        cfg.model.hf_path,
        cfg.lora.rank,
        cfg.lora.alpha,
        cfg.lora.init_seed,
        init_mode.value,
        a0_scale,
    )
    model_cfg = AutoConfig.from_pretrained(cfg.model.hf_path)
    with torch.device("meta"):
        base_model = AutoModelForCausalLM.from_config(model_cfg)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg.lora.rank),
        lora_alpha=int(cfg.lora.alpha),
        lora_dropout=float(cfg.lora.dropout),
        target_modules=target_modules,
        bias="none",
    )
    peft_model = get_peft_model(base_model, lora_cfg)

    for name, module in peft_model.named_modules():
        if hasattr(module, "lora_A") and PEFT_DEFAULT_ADAPTER in module.lora_A:
            module.lora_A[PEFT_DEFAULT_ADAPTER].to_empty(device="cpu")
            module.lora_B[PEFT_DEFAULT_ADAPTER].to_empty(device="cpu")
            module.reset_lora_parameters(PEFT_DEFAULT_ADAPTER, init_lora_weights=True)
            if geora_factors is not None:
                key = _layer_and_module(name)
                if key not in geora_factors:
                    raise KeyError(f"Missing GeoRA (A, B) factor for module '{name}' ({key}).")
                a_geo, b_geo = geora_factors[key]
                module.lora_A[PEFT_DEFAULT_ADAPTER].weight.data.copy_(a_geo)
                module.lora_B[PEFT_DEFAULT_ADAPTER].weight.data.copy_(b_geo)
            elif pg_rows is not None:
                key = _layer_and_module(name)
                if key not in pg_rows:
                    raise KeyError(f"Missing Step-0 PG-SVD row for module '{name}' ({key}).")
                module.lora_A[PEFT_DEFAULT_ADAPTER].weight.data.copy_(pg_rows[key])
                module.lora_B[PEFT_DEFAULT_ADAPTER].weight.data.zero_()
            elif a0_scale != 1.0:
                module.lora_A[PEFT_DEFAULT_ADAPTER].weight.data.mul_(a0_scale)
            module.lora_A[PEFT_DEFAULT_ADAPTER].to(dtype=torch.bfloat16)
            module.lora_B[PEFT_DEFAULT_ADAPTER].to(dtype=torch.bfloat16)

    peft_model.save_pretrained(out_dir, safe_serialization=True)

    saved_cfg = AdapterConfig.model_validate(read_json(adapter.config_file))
    assert saved_cfg.r == int(cfg.lora.rank), saved_cfg
    assert saved_cfg.lora_alpha == int(cfg.lora.alpha), saved_cfg
    validate_lora_targets(saved_cfg.target_modules)

    extra_meta: dict[str, Any] = {}
    if init_mode is not LoraInitMode.KAIMING:
        extra_meta["init_mode"] = init_mode.value
    if a0_scale != 1.0:
        extra_meta["a0_scale"] = a0_scale
    if geora_rho is not None:
        extra_meta["geora_rho"] = geora_rho
    if geora_base_dir is not None:
        extra_meta["geora_base_model_dir"] = str(geora_base_dir)

    meta = InitAdapterMeta(
        model=str(cfg.model.hf_path),
        rank=int(cfg.lora.rank),
        alpha=int(cfg.lora.alpha),
        init_seed=int(cfg.lora.init_seed),
        target_modules=target_modules,
        **extra_meta,
    )
    write_json(adapter.init_meta_file, meta.to_row())
    logger.info("Saved verified Step-0 A_0 adapter -> %s", out_dir)


if __name__ == "__main__":
    main()
