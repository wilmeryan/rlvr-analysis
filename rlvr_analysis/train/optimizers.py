"""Path-length-gated `lora_A` scaffolding decay optimizer for LoRA RLVR.

Supports two row-wise decay modes on every `lora_A` matrix (leaving `lora_B` untouched), driven
strictly by cumulative AdamW step length `||delta_{i,t}||_2 / (c_rel * ||a_{i,0}||_2)`:
  - `full`: exact zero-order-hold decay on the full row `a_i` (strictly bounds `||a_i|| <= c_rel ||a_{i,0}||`).
  - `a0_only`: decays *only* the Step-0 random scaffolding `a_{i,0}` (`a_{i,t} = alpha_{i,t} a_{i,0} + Delta_a_{i,t}`),
    leaving all learned `Delta_a` updates completely un-decayed and unbiased.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from rlvr_analysis.config import get_logger
from rlvr_analysis.constants import LoraADecayMode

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
