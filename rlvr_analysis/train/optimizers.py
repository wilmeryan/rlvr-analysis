"""Custom LoRA RLVR optimizers (`AdamWPathDecayLoraA` and `AdamWSpectralCapLoraB`).

1. `AdamWPathDecayLoraA`: progress-gated exponential decay on `lora_A` rows (`full` or `a0_only`).
2. `AdamWSpectralCapLoraB`: exact `B`-only spectral trust region enforcing
   `sigma_1((alpha / r) * B @ A) <= tau * sigma_1(W_0)` via fast O(r^2 (d_out + d_in)) QR-SVD
   without touching `A` or warping the learned direction of `Delta_W`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from rlvr_analysis.config import get_logger
from rlvr_analysis.constants import CANONICAL_LORA_MODULE_ORDER, TEXT_ENCODING, LoraADecayMode

logger = get_logger(__name__)

_DEFAULT_MAX_LORA_RANK = 64
_DEFAULT_MIN_LORA_IN_DIM = 256
_NORM_EPS = 1e-8


def is_lora_a_param(
    param: torch.Tensor,
    *,
    max_rank: int = _DEFAULT_MAX_LORA_RANK,
    min_in_dim: int = _DEFAULT_MIN_LORA_IN_DIM,
) -> bool:
    """Identify an unsharded 2D `lora_A` weight tensor `(r, d_in)` from unnamed parameters."""
    return (
        param.requires_grad
        and param.ndim == 2
        and 1 <= int(param.shape[0]) <= max_rank
        and int(param.shape[1]) >= min_in_dim
        and int(param.shape[0]) < int(param.shape[1])
    )


def is_lora_b_param(
    param: torch.Tensor,
    *,
    max_rank: int = _DEFAULT_MAX_LORA_RANK,
    min_out_dim: int = _DEFAULT_MIN_LORA_IN_DIM,
) -> bool:
    """Identify an unsharded 2D `lora_B` weight tensor `(d_out, r)` from unnamed parameters."""
    return (
        param.requires_grad
        and param.ndim == 2
        and 1 <= int(param.shape[1]) <= max_rank
        and int(param.shape[0]) >= min_out_dim
        and int(param.shape[1]) < int(param.shape[0])
    )


def compute_lora_spectral_norm(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float,
) -> float:
    """Compute exact `sigma_1(scale * B @ A)` in O(r^2 (d_out + d_in)) via reduced QR + r x r SVD."""
    if scale == 0.0:
        return 0.0
    a_f = lora_a.detach().float()
    b_f = lora_b.detach().float()
    rank = int(a_f.shape[0])
    if rank == 1:
        return abs(scale) * float(b_f.norm().item()) * float(a_f.norm().item())
    _, r_b = torch.linalg.qr(b_f, mode="r")
    _, r_a = torch.linalg.qr(a_f.T, mode="r")
    core = r_b @ r_a.T
    return abs(scale) * float(torch.linalg.matrix_norm(core, ord=2).item())


def _pair_lora_ab_params(
    param_groups: list[dict[str, Any]],
    *,
    max_rank: int = _DEFAULT_MAX_LORA_RANK,
    min_dim: int = _DEFAULT_MIN_LORA_IN_DIM,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pair consecutive `(lora_A, lora_B)` trainable 2D tensors in PEFT parameter registration order."""
    candidates = [
        p
        for group in param_groups
        for p in group["params"]
        if is_lora_a_param(p, max_rank=max_rank, min_in_dim=min_dim)
        or is_lora_b_param(p, max_rank=max_rank, min_out_dim=min_dim)
    ]
    if not candidates or len(candidates) % 2 != 0:
        shapes = [tuple(p.shape) for g in param_groups for p in g["params"][:8]]
        raise RuntimeError(
            f"AdamWSpectralCapLoraB expected an even nonzero list of 2D (lora_A, lora_B) tensors, "
            f"matched {len(candidates)} (first param shapes={shapes}). Ensure FSDP keeps unflattened "
            "LoRA params (`use_orig_params=True`)."
        )
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx in range(0, len(candidates), 2):
        p_a, p_b = candidates[idx], candidates[idx + 1]
        if not (
            is_lora_a_param(p_a, max_rank=max_rank, min_in_dim=min_dim)
            and is_lora_b_param(p_b, max_rank=max_rank, min_out_dim=min_dim)
            and int(p_a.shape[0]) == int(p_b.shape[1])
        ):
            raise RuntimeError(
                f"AdamWSpectralCapLoraB expected consecutive (lora_A, lora_B) pair at index {idx // 2}, "
                f"got shapes {tuple(p_a.shape)} and {tuple(p_b.shape)}."
            )
        pairs.append((p_a, p_b))
    return pairs


def _load_w0_sigma1_caps(
    w0_sigma1_path: str | Path,
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
    rel_sigma1_cap: float,
) -> list[float]:
    """Load per-layer `tau * sigma_1(W_0)` caps and strictly verify every `(d_out, d_in)` shape."""
    path = Path(w0_sigma1_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"AdamWSpectralCapLoraB w0_sigma1_path not found: {path}. "
            "Generate or pull `artifacts/qwen3_8b_base_sigma1.json` first."
        )
    payload = json.loads(path.read_text(encoding=TEXT_ENCODING))
    per_layer = payload.get("per_layer")
    if not isinstance(per_layer, dict) or not per_layer:
        raise ValueError(f"Invalid w0_sigma1 JSON at {path}: missing non-empty 'per_layer' dict.")

    ordered_modules = [m for m in CANONICAL_LORA_MODULE_ORDER if m in per_layer]
    extra_modules = sorted(set(per_layer.keys()) - set(ordered_modules))
    ordered_modules.extend(extra_modules)

    layer_indices = sorted(
        {int(layer_key) for mod_dict in per_layer.values() for layer_key in mod_dict}
    )
    expected_entries: list[tuple[str, float, tuple[int, int]]] = []
    for layer_idx in layer_indices:
        layer_key = str(layer_idx)
        for mod in ordered_modules:
            entry = per_layer[mod].get(layer_key)
            if entry is None:
                continue
            shape = tuple(int(dim) for dim in entry["shape"])
            if len(shape) != 2:
                raise ValueError(f"Expected 2D shape for L{layer_idx}.{mod}, got {shape}")
            expected_entries.append(
                (f"L{layer_idx}.{mod}", float(entry["sigma1"]), (shape[0], shape[1]))
            )

    if len(expected_entries) != len(pairs):
        raise RuntimeError(
            f"AdamWSpectralCapLoraB pair count mismatch: optimizer found {len(pairs)} (A, B) pairs "
            f"but {path} defines {len(expected_entries)} weight matrices."
        )

    caps: list[float] = []
    for idx, ((p_a, p_b), (label, sigma1_w0, expected_shape)) in enumerate(
        zip(pairs, expected_entries, strict=True)
    ):
        actual_shape = (int(p_b.shape[0]), int(p_a.shape[1]))
        if actual_shape != expected_shape:
            raise RuntimeError(
                f"AdamWSpectralCapLoraB shape mismatch at pair {idx} ({label}): "
                f"LoRA B@A has shape {actual_shape}, but {path} expects {expected_shape}."
            )
        if sigma1_w0 <= 0.0:
            raise ValueError(f"Non-positive W_0 sigma_1 for {label}: {sigma1_w0}")
        caps.append(rel_sigma1_cap * sigma1_w0)
    return caps


class AdamWPathDecayLoraA(torch.optim.AdamW):
    """`torch.optim.AdamW` with progress-gated exponential decay applied only to `lora_A` rows."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        *,
        lora_a_target_rel_norm: float = 1.0,
        lora_a_decay_mode: LoraADecayMode | str = LoraADecayMode.FULL,
        max_lora_rank: int = _DEFAULT_MAX_LORA_RANK,
        min_lora_in_dim: int = _DEFAULT_MIN_LORA_IN_DIM,
        require_lora_a: bool = True,
        **kwargs: Any,
    ) -> None:
        if lora_a_target_rel_norm <= 0.0:
            raise ValueError(
                f"lora_a_target_rel_norm must be positive, got {lora_a_target_rel_norm}"
            )
        self._decay_mode = LoraADecayMode(lora_a_decay_mode)
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            **kwargs,
        )
        self._target_rel_norm = float(lora_a_target_rel_norm)
        self._lora_a_params: list[torch.Tensor] = [
            p
            for group in self.param_groups
            for p in group["params"]
            if is_lora_a_param(p, max_rank=max_lora_rank, min_in_dim=min_lora_in_dim)
        ]
        if require_lora_a and not self._lora_a_params:
            shapes = [tuple(p.shape) for g in self.param_groups for p in g["params"][:6]]
            raise RuntimeError(
                "AdamWPathDecayLoraA matched 0 2D lora_A parameters! "
                f"First param shapes={shapes}. Ensure FSDP keeps unflattened LoRA params "
                "(e.g. `use_orig_params=True` or `strategy=fsdp2`)."
            )
        logger.info(
            "AdamWPathDecayLoraA initialized: matched %d lora_A tensors "
            "(target_rel_norm=%.3f, decay_mode=%s).",
            len(self._lora_a_params),
            self._target_rel_norm,
            self._decay_mode.value,
        )

    @property
    def num_lora_a_params(self) -> int:
        return len(self._lora_a_params)

    @property
    def decay_mode(self) -> LoraADecayMode:
        return self._decay_mode

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        snapshots: list[tuple[torch.Tensor, torch.Tensor]] = []
        for p in self._lora_a_params:
            if p.grad is None:
                continue
            snapshots.append((p, p.detach().clone()))

        loss = super().step(closure)

        for p, a_prev in snapshots:
            st = self.state[p]
            if "lora_a_kappa" not in st:
                row_norm0 = a_prev.float().norm(dim=1, keepdim=True).clamp_min(_NORM_EPS)
                st["lora_a_kappa"] = 1.0 / (self._target_rel_norm * row_norm0)
                if self._decay_mode is LoraADecayMode.A0_ONLY:
                    st["lora_a_init"] = a_prev.float().clone()
                    st["lora_a_alpha"] = torch.ones_like(row_norm0)

            delta = (p.detach() - a_prev).float()
            delta_norm = delta.norm(dim=1, keepdim=True)
            kappa = st["lora_a_kappa"].to(device=delta.device, dtype=torch.float32)
            x = kappa * delta_norm
            decay = torch.exp(-x)

            if self._decay_mode is LoraADecayMode.A0_ONLY:
                # Exact telescoping identity: a_t = alpha_t * a_0 + sum_{k<=t} delta_k
                # (zero decay on learned Delta_A; only Step-0 random scaffolding a_0 melts).
                alpha_prev = st["lora_a_alpha"].to(device=delta.device, dtype=torch.float32)
                delta_alpha = alpha_prev * (-torch.expm1(-x))
                a_init = st["lora_a_init"].to(device=delta.device, dtype=torch.float32)
                a_new = p.detach().float() - delta_alpha * a_init
                st["lora_a_alpha"] = alpha_prev * decay
            else:
                # Exact zero-order-hold integral of da/ds = -kappa * a + u: strictly bounds ||a|| <= 1/kappa
                # for any step size (eliminates discrete-time overshoot when x is large).
                step_scale = torch.where(
                    x > 1e-6, -torch.expm1(-x) / x.clamp_min(1e-6), 1.0 - 0.5 * x
                )
                a_new = decay * a_prev.float() + step_scale * delta

            p.copy_(a_new.to(dtype=p.dtype))

        return loss


class AdamWSpectralCapLoraB(torch.optim.AdamW):
    """`torch.optim.AdamW` with a `B`-only spectral trust region on `Delta_W = (alpha / r) B A`.

    After each AdamW update, computes exact `sigma_1((alpha / r) B @ A)` via reduced QR + `r x r`
    SVD. Whenever `sigma_1 > cap`, scales *only* `lora_B` (and optionally its first moment `exp_avg`)
    by `gamma = cap / sigma_1`, preserving the exact learned direction of `Delta_W` and leaving `A`
    completely untouched. Pure no-op whenever `sigma_1 <= cap`.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        *,
        lora_alpha: float = 32.0,
        rel_sigma1_cap: float | None = None,
        w0_sigma1_path: str | None = None,
        abs_sigma1_cap: float | None = None,
        damp_exp_avg: bool = True,
        max_lora_rank: int = _DEFAULT_MAX_LORA_RANK,
        min_lora_dim: int = _DEFAULT_MIN_LORA_IN_DIM,
        log_every: int = 10,
        **kwargs: Any,
    ) -> None:
        if lora_alpha <= 0.0:
            raise ValueError(f"lora_alpha must be positive, got {lora_alpha}")
        if (rel_sigma1_cap is not None) == (abs_sigma1_cap is not None):
            raise ValueError(
                "AdamWSpectralCapLoraB requires setting exactly one of "
                "`rel_sigma1_cap` (with `w0_sigma1_path`) or `abs_sigma1_cap`."
            )
        if rel_sigma1_cap is not None:
            if float(rel_sigma1_cap) <= 0.0:
                raise ValueError(f"rel_sigma1_cap must be positive, got {rel_sigma1_cap}")
            if not w0_sigma1_path:
                raise ValueError("rel_sigma1_cap requires a valid `w0_sigma1_path` JSON file.")
        elif abs_sigma1_cap is not None and float(abs_sigma1_cap) <= 0.0:
            raise ValueError(f"abs_sigma1_cap must be positive, got {abs_sigma1_cap}")

        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            **kwargs,
        )
        self._lora_alpha = float(lora_alpha)
        self._damp_exp_avg = bool(damp_exp_avg)
        self._log_every = max(1, int(log_every))
        self._step_count = 0
        self._ever_capped = False

        pairs = _pair_lora_ab_params(
            self.param_groups,
            max_rank=max_lora_rank,
            min_dim=min_lora_dim,
        )
        if rel_sigma1_cap is not None:
            rel_val = float(rel_sigma1_cap)
            caps = _load_w0_sigma1_caps(
                w0_sigma1_path=str(w0_sigma1_path),
                pairs=pairs,
                rel_sigma1_cap=rel_val,
            )
            mode_desc = f"rel={rel_val:.4f} * sigma1(W_0) ({w0_sigma1_path})"
        else:
            assert abs_sigma1_cap is not None
            cap_val = float(abs_sigma1_cap)
            caps = [cap_val] * len(pairs)
            mode_desc = f"abs={cap_val:.4f}"

        self._lora_pairs: list[tuple[torch.Tensor, torch.Tensor, float]] = [
            (p_a, p_b, cap) for (p_a, p_b), cap in zip(pairs, caps, strict=True)
        ]
        self.last_cap_stats: dict[str, float | int] = {
            "step": 0,
            "capped_count": 0,
            "total_pairs": len(self._lora_pairs),
            "max_ratio_before": 0.0,
            "min_gamma": 1.0,
        }
        logger.info(
            "AdamWSpectralCapLoraB initialized: matched %d (lora_A, lora_B) pairs "
            "(lora_alpha=%.1f, cap=%s, min_cap=%.4f, max_cap=%.4f, damp_exp_avg=%s).",
            len(self._lora_pairs),
            self._lora_alpha,
            mode_desc,
            min(caps),
            max(caps),
            self._damp_exp_avg,
        )

    @property
    def num_lora_pairs(self) -> int:
        return len(self._lora_pairs)

    @property
    def spectral_caps(self) -> list[float]:
        return [cap for _, _, cap in self._lora_pairs]

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = super().step(closure)
        self._step_count += 1

        capped_count = 0
        max_ratio = 0.0
        min_gamma = 1.0

        for p_a, p_b, cap in self._lora_pairs:
            scale = self._lora_alpha / float(p_a.shape[0])
            s1 = compute_lora_spectral_norm(p_a, p_b, scale)
            ratio = s1 / cap
            if ratio > max_ratio:
                max_ratio = ratio
            if s1 > cap:
                gamma = cap / max(s1, _NORM_EPS)
                p_b.mul_(gamma)
                if self._damp_exp_avg:
                    st_b = self.state.get(p_b)
                    if st_b is not None and "exp_avg" in st_b:
                        st_b["exp_avg"].mul_(gamma)
                capped_count += 1
                if gamma < min_gamma:
                    min_gamma = gamma

        self.last_cap_stats = {
            "step": self._step_count,
            "capped_count": capped_count,
            "total_pairs": len(self._lora_pairs),
            "max_ratio_before": max_ratio,
            "min_gamma": min_gamma,
        }
        first_activation = capped_count > 0 and not self._ever_capped
        if first_activation:
            self._ever_capped = True
        if first_activation or (self._step_count % self._log_every == 0):
            logger.info(
                "AdamWSpectralCapLoraB step=%d: capped=%d/%d max_sigma1_ratio=%.3f min_gamma=%.4f",
                self._step_count,
                capped_count,
                len(self._lora_pairs),
                max_ratio,
                min_gamma,
            )

        return loss


class AdamWReverseLoraPlus(torch.optim.AdamW):
    """Analytic Reverse-`LoRA+` optimizer for gradient-aligned `1.0x PG-LoRA`.

    Under aligned `1.0x` Step-0 initialization (`A_0` from Step-0 PG-SVD), forward-pass `A_0 x`
    loses Kaiming's `sqrt(r / d_model)` random-projection suppression (~12x on Qwen3-8B r=32).
    Two analytic `lora_B` scaling modes are supported:
      - `adamw_fullft` (default): `lr_B = lr_A * sqrt(r * d_in) / d_model`, where `d_model = min(d_in)`.
        Matches Full-FT AdamW's `||Delta_W||_F ~ sqrt(d_out * d_in)` balance identically across all
        7 Transformer projections (`sqrt(d_out)` cancels across GQA `k/v`, square `q/o`, wide
        `gate/up`, and tall `down_proj`) while cancelling the `sqrt(d_model / r)` alignment gain.
      - `sgd_din`: `lr_B = lr_A * sqrt(r / d_in)` (SGD-derived rule; under AdamW this under-drives
        `down_proj` by `d_in / d_model = 3x` relative to `up_proj`).
    Pure native AdamW step with zero per-step overhead.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        *,
        b_lr_mult: float = 1.0,
        shape_mode: str = "adamw_fullft",
        max_lora_rank: int = _DEFAULT_MAX_LORA_RANK,
        min_lora_dim: int = _DEFAULT_MIN_LORA_IN_DIM,
        **kwargs: Any,
    ) -> None:
        if float(b_lr_mult) <= 0.0:
            raise ValueError(f"b_lr_mult must be positive, got {b_lr_mult}")
        if shape_mode not in {"adamw_fullft", "sgd_din"}:
            raise ValueError(
                f"Unsupported shape_mode={shape_mode!r}; expected 'adamw_fullft' or 'sgd_din'."
            )
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            **kwargs,
        )
        pairs = _pair_lora_ab_params(
            self.param_groups,
            max_rank=max_lora_rank,
            min_dim=min_lora_dim,
        )
        d_model = min(int(p_a.shape[1]) for p_a, _ in pairs)
        b_ratio_by_id: dict[int, tuple[int, int, float]] = {}
        for p_a, p_b in pairs:
            rank = int(p_a.shape[0])
            d_in = int(p_a.shape[1])
            if shape_mode == "adamw_fullft":
                scale = float(b_lr_mult) * math.sqrt(float(rank * d_in)) / float(d_model)
            else:
                scale = float(b_lr_mult) * math.sqrt(float(rank) / float(d_in))
            b_ratio_by_id[id(p_b)] = (rank, d_in, scale)

        rebuilt_groups: list[dict[str, Any]] = []
        bucket_summary: dict[tuple[int, int], tuple[int, float]] = {}
        for group in self.param_groups:
            base_lr = float(group["lr"])
            base_meta = {k: v for k, v in group.items() if k != "params"}
            other_params: list[torch.Tensor] = []
            b_buckets: dict[tuple[int, int, float], list[torch.Tensor]] = {}
            for p in group["params"]:
                info = b_ratio_by_id.get(id(p))
                if info is None:
                    other_params.append(p)
                else:
                    b_buckets.setdefault(info, []).append(p)
            if other_params:
                rebuilt_groups.append({**base_meta, "params": other_params, "lr": base_lr})
            for (rank, d_in, scale), b_params in sorted(b_buckets.items()):
                lr_b = base_lr * scale
                rebuilt_groups.append({**base_meta, "params": b_params, "lr": lr_b})
                prev_cnt, _ = bucket_summary.get((rank, d_in), (0, lr_b))
                bucket_summary[(rank, d_in)] = (prev_cnt + len(b_params), lr_b)

        self.param_groups = rebuilt_groups
        self.num_lora_pairs = len(pairs)
        self.shape_mode = shape_mode
        self.d_model = d_model
        self.b_lr_buckets = bucket_summary
        bucket_desc = ", ".join(
            f"(r={r}, d_in={d}): {cnt} params @ lr_B={lr_b:.2e}"
            for (r, d), (cnt, lr_b) in sorted(bucket_summary.items())
        )
        logger.info(
            "AdamWReverseLoraPlus initialized: matched %d (lora_A, lora_B) pairs "
            "(mode=%s, d_model=%d, lr_A=%.2e, b_lr_mult=%.2f, buckets=[%s]).",
            len(pairs),
            shape_mode,
            d_model,
            float(lr),
            float(b_lr_mult),
            bucket_desc,
        )
