"""Causal unit ablation and scaled steering with KL guardrails."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from .adapter import InterventionFn, ModelAdapter
from .basis import Basis, NeuronBasis, SAEBasis
from .corpus import TokenBatch
from .metrics import eval_nll_and_kl
from .sites import Site


def compute_unit_scales(acts: torch.Tensor, *, quantile: float = 1.0) -> torch.Tensor:
    """Compute per-unit activation scale (max or quantile of |act|) for normalized steering."""
    a = acts.detach().float().abs()
    if quantile >= 1.0:
        return a.max(dim=0).values.clamp(min=1e-6)
    return torch.quantile(a, quantile, dim=0).clamp(min=1e-6)


def ablate_units(
    site: Site,
    unit_indices: Sequence[int],
    *,
    value: float = 0.0,
) -> tuple[Site, InterventionFn]:
    """Clamp selected neuron/unit indices at `site` (typically `mlp_act`) to `value`."""
    idxs = list(unit_indices)

    def fn(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[..., idxs] = value
        return out

    return site, fn


def steer_units(
    site: Site,
    basis: Basis,
    unit_deltas: Mapping[int, float],
) -> tuple[Site, InterventionFn]:
    """Add `delta` to specific units of a `NeuronBasis` or `SAEBasis`.

    For `NeuronBasis`, adds `delta` directly to `mlp_act[..., u]`.
    For `SAEBasis`, adds `sum_u delta_u * W_dec[u]` to the site activation (error-preserving
    SAE steering, leaving the SAE reconstruction residual intact).
    """
    if isinstance(basis, NeuronBasis):
        target = site.with_kind("mlp_act")
        items = list(unit_deltas.items())

        def neuron_fn(x: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            for u, d in items:
                out[..., u] = out[..., u] + d
            return out

        return target, neuron_fn

    if isinstance(basis, SAEBasis):
        dirs = basis.directions()  # (F, D)
        vec = torch.zeros(basis.d_in, dtype=torch.float32)
        for u, d in unit_deltas.items():
            vec = vec + float(d) * dirs[u]

        def sae_fn(x: torch.Tensor) -> torch.Tensor:
            return x + vec.to(device=x.device, dtype=x.dtype)

        return site, sae_fn

    raise TypeError(f"Unsupported basis type for steering: {type(basis).__name__}")


@torch.no_grad()
def screen_unit_steering(
    adapter: ModelAdapter,
    batch: TokenBatch,
    site: Site,
    basis: Basis,
    unit_ids: Sequence[int],
    alphas: Sequence[float],
    *,
    scales: torch.Tensor | None = None,
    kl_limit: float | None = None,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Sweep steering strengths `alphas` (in multiples of `scales[u]`) over candidate units."""
    base = eval_nll_and_kl(adapter, batch, batch_size=batch_size)
    base_nll = base["nll"]
    results: list[dict[str, Any]] = []

    for u in unit_ids:
        sc = float(scales[u].item()) if scales is not None else 1.0
        for alpha in alphas:
            delta = float(alpha) * sc
            hook_site, hook_fn = steer_units(site, basis, {int(u): delta})
            ev = eval_nll_and_kl(
                adapter,
                batch,
                interventions={hook_site: hook_fn},
                compute_kl=True,
                batch_size=batch_size,
            )
            kl = float(ev.get("kl", 0.0))
            results.append({
                "unit_id": int(u),
                "alpha": float(alpha),
                "scale": round(sc, 4),
                "delta": round(delta, 4),
                "nll": ev["nll"],
                "delta_nll": round(ev["nll"] - base_nll, 4),
                "kl": kl,
                "within_kl_limit": (kl <= kl_limit) if kl_limit is not None else True,
            })
    return results
