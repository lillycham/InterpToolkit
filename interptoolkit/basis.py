"""Unified Basis abstraction for native MLP neurons and SAE features."""
from __future__ import annotations

from typing import Callable, Literal, Protocol, runtime_checkable

import torch

from .sae import BaseSAE
from .sites import Site

BasisKind = Literal["neuron", "sae"]


@runtime_checkable
class Basis(Protocol):
    """A basis (native neuron or SAE dictionary) over a model activation site."""

    name: str
    kind: BasisKind
    d_in: int
    n_features: int
    l0: int | None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Map site activations (..., D_site) to basis coefficients (..., n_features)."""

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct output space (..., d_in) from basis coefficients (..., n_features)."""

    def directions(self) -> torch.Tensor:
        """Return (n_features, d_in) float32 output directions in residual space."""

    def make_intervention(self, site: Site) -> tuple[Site, Callable[[torch.Tensor], torch.Tensor]]:
        """Return (hook_site, transform_fn) to splice this basis into a forward pass."""


def _topk_abs_mask(act: torch.Tensor, k: int) -> torch.Tensor:
    if k >= act.shape[-1]:
        return act
    _, idxs = torch.topk(act.abs(), k, dim=-1)
    out = torch.zeros_like(act)
    out.scatter_(-1, idxs, act.gather(-1, idxs))
    return out


class NeuronBasis:
    """Native MLP neuron basis with optional matched-L0 top-k or keep-fraction masking.

    Expects `mlp_act` (pre-down_proj activations) as input to `encode`, and reconstructs
    `mlp_out` via `z @ W_down_T`.
    """

    kind: BasisKind = "neuron"

    def __init__(
        self,
        w_down_t: torch.Tensor,
        *,
        top_k: int | None = None,
        keep_frac: float | None = None,
        name: str | None = None,
    ) -> None:
        if top_k is not None and keep_frac is not None:
            raise ValueError("Specify at most one of top_k or keep_frac")
        self._w_down_t = w_down_t.detach().float().cpu()  # (H, D)
        self.n_features = int(self._w_down_t.shape[0])
        self.d_in = int(self._w_down_t.shape[1])

        if keep_frac is not None:
            if keep_frac >= 1.0:
                self.l0 = None
            else:
                self.l0 = max(1, int(round(self.n_features * keep_frac)))
        else:
            self.l0 = top_k

        if name is not None:
            self.name = name
        elif self.l0 is not None:
            self.name = f"native_topk{self.l0}"
        else:
            self.name = "native_full"

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if self.l0 is None or self.l0 >= self.n_features:
            return xf
        return _topk_abs_mask(xf, self.l0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        w = self._w_down_t.to(device=z.device, dtype=torch.float32)
        return z.float() @ w

    def directions(self) -> torch.Tensor:
        return self._w_down_t

    def make_intervention(self, site: Site) -> tuple[Site, Callable[[torch.Tensor], torch.Tensor]]:
        """Mask `mlp_act` in place so downstream `down_proj` computes the exact top-k output."""
        target = site.with_kind("mlp_act")
        k = self.l0

        def fn(act: torch.Tensor) -> torch.Tensor:
            if k is None or k >= act.shape[-1]:
                return act
            return _topk_abs_mask(act, k)

        return target, fn


class SAEBasis:
    """Sparse Autoencoder basis over any activation site (e.g. `mlp_out` or `resid`)."""

    kind: BasisKind = "sae"

    def __init__(self, sae: BaseSAE, *, name: str | None = None) -> None:
        self.sae = sae.eval()
        self.d_in = sae.d_in
        self.n_features = sae.d_sae
        self.l0 = sae.k
        self.name = name or f"sae_{sae.sae_type.lower()}_{sae.d_sae}" + (f"_k{sae.k}" if sae.k else "")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        dev = next(self.sae.parameters(), next(self.sae.buffers(), torch.tensor(0))).device
        return self.sae.encode(x.to(dev)).to(x.device)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        dev = next(self.sae.parameters(), next(self.sae.buffers(), torch.tensor(0))).device
        return self.sae.decode(z.to(dev)).to(z.device)

    def directions(self) -> torch.Tensor:
        return self.sae.decoder_directions().cpu()

    def make_intervention(self, site: Site) -> tuple[Site, Callable[[torch.Tensor], torch.Tensor]]:
        def fn(x: torch.Tensor) -> torch.Tensor:
            dev = next(self.sae.parameters(), next(self.sae.buffers(), torch.tensor(0))).device
            x_hat, _ = self.sae(x.to(dev).float())
            return x_hat.to(device=x.device, dtype=x.dtype)

        return site, fn
