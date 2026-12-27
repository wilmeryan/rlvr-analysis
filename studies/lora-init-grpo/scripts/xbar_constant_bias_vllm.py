#!/usr/bin/env python3
"""Is the x_bar part of dA really a bias? (rank-1 K&K Step 200, kk_val_200, eval-only)

Split B dA x = B dA_perp x + s B (dA xh)(xh . x), with xh = x_bar / |x_bar| and s = alpha / r.
The first term (plus B A0 x) is served as a normal LoRA adapter. The second is added by a forward
hook, either as is ("lin") or with xh . x replaced by its mean value |x_bar| ("const", a true bias).

  hook_linear        lin everywhere; must reproduce the full adapter (~88%) or the hook is wrong
  const_all          const everywhere: the test
  none               second term dropped (71.2% in Pass C)
  const_down         const on down_proj, lin elsewhere
  const_notdown      lin on down_proj, const elsewhere
  bias_only          const everywhere and no adapter at all

Reading fixed before running: the x_bar part behaves as a bias if const_all is within 3 pp of
hook_linear. Results are void if hook_linear is more than 5 pp from 88.4%.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # keep the model in-process so hooks are reachable

import torch
from dotenv import load_dotenv
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fable_pass_c_vllm import (
    BASE_MODEL,
    LORA_KEY_RE,
    STREAM_REP,
    fetch_checkpoint_dir,
    log,
    run_one_eval,
    save_and_upload,
    write_synthetic_adapter,
)

from rlvr_analysis.constants import PromptTemplate, TaskName
from rlvr_analysis.data.templates import stop_policy_for_template
from rlvr_analysis.eval.sampling import resolve_stop_token_ids
from rlvr_analysis.schemas import load_dataset_rows

RUN, STEP = "post1_kk_r1_s1", 200
# (name, down_proj mode, other-module mode, use adapter, n draws)
ARMS = [
    ("hook_linear", "lin", "lin", True, 4),
    ("const_all", "const", "const", True, 4),
    ("none", "off", "off", True, 2),
    ("const_down", "const", "lin", True, 2),
    ("const_notdown", "lin", "const", True, 2),
    ("bias_only", "const", "const", False, 2),
]
# vLLM fuses some projections; outputs are concatenated in this order.
FUSED = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "o_proj": ["o_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "down_proj": ["down_proj"],
}
MOD_RE = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(qkv_proj|o_proj|gate_up_proj|down_proj)$")

Split = dict[tuple[int, str], dict[str, torch.Tensor]]


def split_adapter(
    src: Path, step0: Path, xbar: dict[str, torch.Tensor], dst: Path
) -> tuple[Path, Split]:
    """Write A = A0 + dA_perp; return per-module write vectors w = s B (dA xh), xh and |x_bar|."""
    cfg = json.loads((src / "adapter_config.json").read_text())
    s = cfg["lora_alpha"] / cfg["r"]
    t = {k: v.float() for k, v in load_file(str(src / "adapter_model.safetensors")).items()}
    z = {k: v.float() for k, v in load_file(str(step0 / "adapter_model.safetensors")).items()}
    out, parts = {}, {}
    for k, v in t.items():
        m = LORA_KEY_RE.search(k)
        if m is None:
            raise ValueError(k)
        if m.group(3) == "B":
            out[k] = v.clone()
            continue
        layer, proj = int(m.group(1)), m.group(2)
        xb = xbar[f"L{layer}.{STREAM_REP[proj]}"].float()
        xh = xb / xb.norm()
        coef = (v - z[k]) @ xh  # (r,)
        out[k] = v - torch.outer(coef, xh)
        parts[(layer, proj)] = {
            "w": s * (t[k.replace("lora_A", "lora_B")] @ coef),
            "xh": xh,
            "norm": xb.norm(),
        }
    if len(parts) != 252:
        raise ValueError(f"expected 252 modules, got {len(parts)}")
    return write_synthetic_adapter(dst, src / "adapter_config.json", out), parts


STATE: dict[str, Any] = {"down": "off", "other": "off", "calls": 0}


def make_hook(w: torch.Tensor, xh: torch.Tensor, norm: float, key: str):
    def hook(_mod: Any, args: tuple[Any, ...], output: Any) -> Any:
        mode = STATE[key]
        if mode == "off":
            return None
        STATE["calls"] += 1
        y = output[0] if isinstance(output, tuple) else output
        if mode == "const":
            add = w * norm
        else:
            add = (args[0].float() @ xh).unsqueeze(-1) * w
        y = (y.float() + add).to(y.dtype)
        return (y, *output[1:]) if isinstance(output, tuple) else y

    return hook


def install(model: Any, parts: Split) -> int:
    n = 0
    for name, mod in model.named_modules():
        m = MOD_RE.search(name)
        if m is None:
            continue
        layer, fused = int(m.group(1)), m.group(2)
        ps = [parts[(layer, p)] for p in FUSED[fused]]
        dev = next(mod.parameters()).device
        w = torch.cat([p["w"] for p in ps]).to(dev)
        key = "down" if fused == "down_proj" else "other"
        mod.register_forward_hook(make_hook(w, ps[0]["xh"].to(dev), float(ps[0]["norm"]), key))
        n += 1
    return n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tensors", default="artifacts/fable_pass_c_tensors.pt")
    p.add_argument("--out", default="artifacts/xbar_constant_bias_vllm.json")
    p.add_argument("--rollout-dir", default="artifacts/xbar_constant_bias_rollouts")
    p.add_argument("--upload", action="store_true")
    args = p.parse_args()
    load_dotenv()
    out_path = Path(args.out)
    results: dict[str, Any] = (
        json.loads(out_path.read_text())
        if out_path.is_file()
        else {"meta": {"base_model": BASE_MODEL, "run": RUN, "step": STEP, "reading": __doc__}, "evals": {}}
    )
    xbar = torch.load(args.tensors, map_location="cpu", weights_only=True)["xbar_all36"]
    cache = Path("/tmp/xcb_ckpts")
    src, s0 = fetch_checkpoint_dir(RUN, STEP, cache), fetch_checkpoint_dir(RUN, 0, cache)
    adapter, parts = split_adapter(src, s0, xbar, Path("/tmp/xcb_perp"))

    from transformers import AutoTokenizer
    from vllm import LLM

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    stop_ids = resolve_stop_token_ids(tok, stop_policy_for_template(PromptTemplate.QWEN_MATH))
    kk_val = load_dataset_rows(Path("data/processed/kk_val_200.parquet"))
    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=32,
        max_model_len=2560,
        gpu_memory_utilization=0.85,
        enforce_eager=True,  # CUDA graphs would bypass the Python hooks
        enable_prefix_caching=False,  # cached prefixes would leak KV states between arms
        trust_remote_code=False,
    )
    installed = llm.apply_model(lambda m: install(m, parts))
    log(f"hooks installed: {installed}")
    if installed != [144]:
        raise RuntimeError(f"expected 144 hooks (36 layers x 4 fused modules), got {installed}")

    t0 = time.time()
    for i, (name, down, other, use_adapter, n) in enumerate(ARMS, 1):
        if name in results["evals"]:
            continue
        STATE.update(down=down, other=other, calls=0)
        results["evals"][name] = run_one_eval(
            llm, tok, stop_ids, kk_val, TaskName.KK, adapter if use_adapter else None, i, name, n, 2048,
            Path(args.rollout_dir),
        )
        results["evals"][name]["hook_calls"] = STATE["calls"]
        log(f"{name}: hook calls {STATE['calls']}")
        if (STATE["calls"] > 0) != (down != "off" or other != "off"):
            raise RuntimeError("hooks did not run as expected")
        save_and_upload(out_path, results, args.upload)
    log(f"=== DONE in {time.time() - t0:.0f}s ===")


if __name__ == "__main__":
    main()
