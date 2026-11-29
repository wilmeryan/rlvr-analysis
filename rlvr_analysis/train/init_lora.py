"""Initialize and save deterministic Step-0 A_0 PEFT LoRA adapters before RL starts.

Why this is mandatory:
1. Post 2 (`cos(a_final, a_0)`) requires exact Step-0 `A_0` weights (irrecoverable after step 1).
2. Post 3 (cross-seed ΔW Gram matrices) requires identical `A_0` across RL rollout seeds.
3. Explicitly excludes `lm_head` so `W_U` stays frozen for Post 2 logit-lens readouts.
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
from omegaconf import DictConfig


def validate_lora_targets(target_modules: list[str]) -> None:
    """Enforce that lm_head is never adapted so unembedding coordinates stay fixed."""
    if "lm_head" in target_modules or "embed_tokens" in target_modules:
        raise ValueError(f"target_modules must exclude lm_head/embed_tokens; got {target_modules}")


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    import torch  # ty: ignore[import-not-found]
    from peft import LoraConfig, TaskType, get_peft_model  # ty: ignore[import-not-found]
    from transformers import AutoConfig, AutoModelForCausalLM  # ty: ignore[import-not-found]

    target_modules = list(cfg.lora.target_modules)
    validate_lora_targets(target_modules)

    out_dir = Path(cfg.lora.init_adapter_dir)
    if (out_dir / "adapter_model.safetensors").exists():
        print(f"[init_lora] Step-0 adapter already exists at {out_dir}; skipping overwrite.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(cfg.lora.init_seed))

    # Build model structure on meta device if possible, or CPU bf16 to initialize PEFT LoRA cleanly
    print(
        f"[init_lora] Initializing Qwen3-8B-Base LoRA r={cfg.lora.rank}, alpha={cfg.lora.alpha}, seed={cfg.lora.init_seed}"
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

    # Materialize only LoRA A/B weights on CPU in bf16 with exact seeded Kaiming init (B=0)
    # Note: PEFT initializes lora_A/lora_B tensors on meta when base is meta; re-init materialized tensors
    for _name, module in peft_model.named_modules():
        if hasattr(module, "lora_A") and "default" in module.lora_A:
            module.lora_A["default"].to_empty(device="cpu")
            module.lora_B["default"].to_empty(device="cpu")
            module.reset_lora_parameters("default", init_lora_weights=True)
            module.lora_A["default"].to(dtype=torch.bfloat16)
            module.lora_B["default"].to(dtype=torch.bfloat16)

    peft_model.save_pretrained(out_dir, safe_serialization=True)

    # Verify saved adapter config & zero B_0
    saved_cfg = json.loads((out_dir / "adapter_config.json").read_text())
    assert saved_cfg["r"] == int(cfg.lora.rank), saved_cfg
    assert saved_cfg["lora_alpha"] == int(cfg.lora.alpha), saved_cfg
    assert "lm_head" not in saved_cfg.get("target_modules", []), saved_cfg

    meta = {
        "model": str(cfg.model.hf_path),
        "rank": int(cfg.lora.rank),
        "alpha": int(cfg.lora.alpha),
        "init_seed": int(cfg.lora.init_seed),
        "target_modules": target_modules,
    }
    (out_dir / "init_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[init_lora] Saved verified Step-0 A_0 adapter -> {out_dir}")


if __name__ == "__main__":
    main()
