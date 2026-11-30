"""Initialize and save deterministic Step-0 A_0 PEFT LoRA adapters before RL starts.

Why this is mandatory:
1. Post 2 (`cos(a_final, a_0)`) requires exact Step-0 `A_0` weights (irrecoverable after step 1).
2. Post 3 (cross-seed ΔW Gram matrices) requires identical `A_0` across RL rollout seeds.
3. Explicitly excludes `lm_head` so `W_U` stays frozen for Post 2 logit-lens readouts.
"""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from rlvr_analysis.config import AdapterPaths, EnvSettings, get_logger
from rlvr_analysis.constants import (
    CONFIGS_DIR,
    FORBIDDEN_LORA_TARGETS,
    HYDRA_CONFIG_NAME,
    PEFT_DEFAULT_ADAPTER,
)
from rlvr_analysis.io_utils import read_json, write_json
from rlvr_analysis.schemas import AdapterConfig, InitAdapterMeta

logger = get_logger(__name__)


def validate_lora_targets(target_modules: list[str]) -> None:
    """Enforce that lm_head/embed_tokens are never adapted so unembedding coordinates stay fixed."""
    forbidden_found = FORBIDDEN_LORA_TARGETS.intersection(target_modules)
    if forbidden_found:
        raise ValueError(
            f"target_modules must exclude {sorted(FORBIDDEN_LORA_TARGETS)}; got {target_modules}"
        )


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name=HYDRA_CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    EnvSettings().apply_runtime_env(create_cache_dirs=True)
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    target_modules = list(cfg.lora.target_modules)
    validate_lora_targets(target_modules)

    out_dir = Path(str(cfg.lora.init_adapter_dir))
    adapter = AdapterPaths(root=out_dir)
    if adapter.has_weights():
        logger.info("Step-0 adapter already exists at %s; skipping overwrite.", out_dir)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(cfg.lora.init_seed))

    logger.info(
        "Initializing %s LoRA r=%s, alpha=%s, seed=%s",
        cfg.model.hf_path,
        cfg.lora.rank,
        cfg.lora.alpha,
        cfg.lora.init_seed,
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

    for _name, module in peft_model.named_modules():
        if hasattr(module, "lora_A") and PEFT_DEFAULT_ADAPTER in module.lora_A:
            module.lora_A[PEFT_DEFAULT_ADAPTER].to_empty(device="cpu")
            module.lora_B[PEFT_DEFAULT_ADAPTER].to_empty(device="cpu")
            module.reset_lora_parameters(PEFT_DEFAULT_ADAPTER, init_lora_weights=True)
            module.lora_A[PEFT_DEFAULT_ADAPTER].to(dtype=torch.bfloat16)
            module.lora_B[PEFT_DEFAULT_ADAPTER].to(dtype=torch.bfloat16)

    peft_model.save_pretrained(out_dir, safe_serialization=True)

    saved_cfg = AdapterConfig.model_validate(read_json(adapter.config_file))
    assert saved_cfg.r == int(cfg.lora.rank), saved_cfg
    assert saved_cfg.lora_alpha == int(cfg.lora.alpha), saved_cfg
    validate_lora_targets(saved_cfg.target_modules)

    meta = InitAdapterMeta(
        model=str(cfg.model.hf_path),
        rank=int(cfg.lora.rank),
        alpha=int(cfg.lora.alpha),
        init_seed=int(cfg.lora.init_seed),
        target_modules=target_modules,
    )
    write_json(adapter.init_meta_file, meta.to_row())
    logger.info("Saved verified Step-0 A_0 adapter -> %s", out_dir)


if __name__ == "__main__":
    main()
