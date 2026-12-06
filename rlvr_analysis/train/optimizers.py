"""Parameter-free path-length-gated `lora_A` scaffolding decay optimizer for LoRA RLVR.

For every row `a_i` of every `lora_A` matrix (leaving `lora_B` untouched):

    a_{i, t+1} = exp(-||delta_{i,t}||_2 / (c_rel * ||a_{i,0}||_2)) * a_{i,t} + delta_{i,t}

where `delta_{i,t}` is the AdamW parameter update on step `t` and `c_rel = 1.0` by default
(zero extra hyperparameters):
  - Zero decay on quiet / zero-advantage steps (`delta = 0 => exp(0) = 1`).
  - Dissolves Step-0 random `A_0` scaffolding strictly as a function of cumulative learned path
    length (invariant to LR and total step budget) while staying full-scale early (`st0-50`) to
    prevent AdamW `r=32` channel pile-up.
  - Strictly bounds `||a_i||_2 <= c_rel * ||a_{i,0}||_2`, preventing quadratic `B * dA` runaway.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from rlvr_analysis.config import get_logger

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
        max_lora_rank: int = _DEFAULT_MAX_LORA_RANK,
        min_lora_in_dim: int = _DEFAULT_MIN_LORA_IN_DIM,
        require_lora_a: bool = True,
        **kwargs: Any,
    ) -> None:
        if lora_a_target_rel_norm <= 0.0:
            raise ValueError(
                f"lora_a_target_rel_norm must be positive, got {lora_a_target_rel_norm}"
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
            "AdamWPathDecayLoraA initialized: matched %d lora_A tensors (target_rel_norm=%.3f).",
            len(self._lora_a_params),
            self._target_rel_norm,
        )

    @property
    def num_lora_a_params(self) -> int:
        return len(self._lora_a_params)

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
            delta = (p.detach() - a_prev).float()
            delta_norm = delta.norm(dim=1, keepdim=True)
            kappa = st["lora_a_kappa"].to(device=delta.device, dtype=torch.float32)
            x = kappa * delta_norm
            decay = torch.exp(-x)
            # Exact zero-order-hold integral of da/ds = -kappa * a + u: strictly bounds ||a|| <= 1/kappa
            # for any step size (eliminates discrete-time overshoot when x is large).
            step_scale = torch.where(x > 1e-6, -torch.expm1(-x) / x.clamp_min(1e-6), 1.0 - 0.5 * x)
            a_new = decay * a_prev.float() + step_scale * delta
            p.copy_(a_new.to(dtype=p.dtype))

        return loss
