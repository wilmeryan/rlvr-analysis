#!/usr/bin/env bash
# Bootstrap a Vast.ai 1x/2x H100-80GB container (recommended base image: official verl + vLLM CUDA image).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
  # Never let blank optional entries in .env hide GPUs or shadow Vast's CONTAINER_ID.
  [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && unset CUDA_VISIBLE_DEVICES
  [[ -z "${VAST_INSTANCE_ID:-}" ]] && unset VAST_INSTANCE_ID
fi

# Route all heavy caches onto Vast.ai's large /workspace mount if available
if [[ -d /workspace ]]; then
  CACHE_ROOT="${CACHE_ROOT:-/workspace/.cache}"
else
  CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache}"
fi
mkdir -p "$CACHE_ROOT"/{huggingface,torch,vllm,wandb,ray}

export HF_HOME="$CACHE_ROOT/huggingface"
export TORCH_HOME="$CACHE_ROOT/torch"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm"
export WANDB_DIR="$CACHE_ROOT/wandb"
export RAY_TMPDIR="$CACHE_ROOT/ray"

# Persist cache env vars into ~/.bashrc for interactive & tmux shells
if ! grep -q "rlvr-analysis cache exports" "$HOME/.bashrc" 2>/dev/null; then
  cat >> "$HOME/.bashrc" <<EOF

# rlvr-analysis cache exports
export HF_HOME="$HF_HOME"
export TORCH_HOME="$TORCH_HOME"
export VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT"
export WANDB_DIR="$WANDB_DIR"
export RAY_TMPDIR="$RAY_TMPDIR"
EOF
fi

echo "=== GPU & Disk Health ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  # Newer Vast.ai hosts (e.g. NVIDIA driver 580+/610+) can fail with CUDA Error 803 when
  # container ld.so.conf.d points to older /usr/local/cuda-*/compat/libcuda.so ahead of host libcuda.
  if grep -rl "/compat" /etc/ld.so.conf.d/ >/dev/null 2>&1 && [[ -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 ]]; then
    if ! python3 -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
      echo "  [FIX] Removing stale cuda-compat ldconfig entries shadowing host libcuda..."
      rm -f /etc/ld.so.conf.d/*compat*.conf 2>/dev/null || true
      sed -i '/\/compat/d' /etc/ld.so.conf.d/*.conf 2>/dev/null || true
      ldconfig || true
    fi
  fi
else
  echo "WARNING: nvidia-smi not found (CPU-only machine?)."
fi

AVAIL_GB=$(df -BG "${CACHE_ROOT}" | awk 'NR==2 {gsub("G","",$4); print $4}')
echo "Available disk at ${CACHE_ROOT}: ${AVAIL_GB} GB"
if [[ "${AVAIL_GB}" -lt 120 ]]; then
  echo "WARNING: <120 GB free disk. Recommend >=150 GB on Vast.ai for Qwen3-8B-Base + checkpoints."
fi

echo "=== Installing rlvr-analysis (editable) ==="
python3 -m pip install --no-build-isolation -e ".[dev]"

# Base `verlai/verl:vllm011.latest` containers bundle torch/vllm/peft/transformers without `verl` itself.
# Install a vllm-0.11-compatible verl (--no-deps so we never overwrite container torch/vllm).
VERL_PIP_SPEC="${VERL_PIP_SPEC:-verl==0.7.1}"
if python3 -c "import importlib.util as u; raise SystemExit(0 if (u.find_spec('vllm') and not u.find_spec('verl')) else 1)" 2>/dev/null; then
  echo "=== Installing ${VERL_PIP_SPEC} (--no-deps, preserving container vLLM/PyTorch) ==="
  python3 -m pip install --no-deps "${VERL_PIP_SPEC}"
fi

# verl 0.7.1's vLLM fallback `MaxLoRARanks = Literal[1, 8, ...]` rejects r=1 on vLLM 0.11.0,
# whose LoRAConfig validator requires max_lora_rank in (8, 16, 32, 64, ...). Clamping the
# vLLM buffer cap to >= 8 keeps the actual trained/served PEFT adapter strictly r=1.
python3 - <<'PY'
import importlib.util
from pathlib import Path
if importlib.util.find_spec("verl") and importlib.util.find_spec("vllm"):
    import verl
    utils_path = Path(verl.__file__).parent / "workers/rollout/vllm_rollout/utils.py"
    if utils_path.exists():
        txt = utils_path.read_text(encoding="utf-8")
        old = "MaxLoRARanks = Literal[1, 8, 16, 32, 64, 128, 256, 320, 512]"
        new = "MaxLoRARanks = Literal[8, 16, 32, 64, 128, 256, 320, 512]"
        if old in txt:
            utils_path.write_text(txt.replace(old, new, 1), encoding="utf-8")
            print(f"  [FIX] Patched verl vLLM MaxLoRARanks fallback (>=8) in {utils_path}")
PY

echo "=== Verifying Core Runtime Imports ==="
python3 - <<'PY'
import importlib
for pkg in ["hydra", "omegaconf", "math_verify", "wandb", "huggingface_hub", "pydantic_settings"]:
    importlib.import_module(pkg)
    print(f"  [OK] {pkg}")
missing_gpu = []
for gpu_pkg in ["torch", "transformers", "peft", "vllm", "verl"]:
    try:
        m = importlib.import_module(gpu_pkg)
        print(f"  [OK] {gpu_pkg} ({getattr(m, '__version__', 'installed')})")
    except ImportError:
        missing_gpu.append(gpu_pkg)
        print(f"  [MISSING] {gpu_pkg} (expected inside official verl + vLLM Vast.ai Docker image)")
if missing_gpu:
    print(f"  [HINT] If running inside a verl/vLLM base image, install missing packages without overwriting torch/vllm, e.g.:")
    print(f"         python3 -m pip install --no-deps {' '.join(missing_gpu)}")
PY

echo "=== Non-Interactive Auth (W&B + HF Hub) ==="
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  wandb login --relogin "$WANDB_API_KEY" >/dev/null
  echo "  [OK] W&B logged in (project=${WANDB_PROJECT:-rlvr-analysis})"
else
  echo "  [WARN] WANDB_API_KEY not set in .env"
fi

if [[ -n "${HF_TOKEN:-}" ]]; then
  huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential >/dev/null 2>&1 || true
  echo "  [OK] HF Hub token configured (backup repo=${HF_BACKUP_REPO:-unset})"
else
  echo "  [WARN] HF_TOKEN not set in .env"
fi

echo "Setup complete."
