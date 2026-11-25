"""ModelAdapter protocol and reusable PyTorch hook-based base adapter."""
from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator, Literal, Mapping, Protocol, Sequence, runtime_checkable

import torch
import torch.nn as nn

from .sites import Site, SiteKind, hooks

HookPoint = tuple[nn.Module, Literal["pre", "post"]]
InterventionFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class TapBuffer:
    """Holds captured tensors from a single forward pass, keyed by Site.

    If a site has `loop=None` on a looped model, `values[site]` stores a list
    of tensors (one per pass); `latest(site)` returns the last pass tensor.
    """

    values: dict[Site, list[torch.Tensor]] = field(default_factory=dict)

    def clear(self) -> None:
        for v in self.values.values():
            v.clear()

    def record(self, site: Site, tensor: torch.Tensor) -> None:
        self.values.setdefault(site, []).append(tensor)

    def latest(self, site: Site) -> torch.Tensor:
        items = self.values.get(site)
        if not items:
            raise KeyError(f"No activation captured for site {site.label}")
        return items[-1]

    def all_passes(self, site: Site) -> list[torch.Tensor]:
        return list(self.values.get(site, ()))


@runtime_checkable
class ModelAdapter(Protocol):
    """Uniform interface for tapping and intervening on any transformer model."""

    name: str
    n_layers: int
    n_loops: int
    d_model: int
    d_mlp: int
    vocab_size: int
    pad_token_id: int | None
    device: torch.device

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run a forward pass and return next-token logits of shape (B, T, V)."""

    def decode_token(self, token_id: int) -> str:
        """Human-readable representation of a token ID."""

    def unembed(self, v: torch.Tensor) -> torch.Tensor:
        """Project vector(s) (..., d_model) through final norm + unembedding to (..., V)."""

    def mlp_down_weight(self, layer: int) -> torch.Tensor:
        """Return native MLP output directions W_down.T of shape (d_mlp, d_model) on CPU float32."""

    def tap(
        self,
        sites: Sequence[Site],
        *,
        detach_cpu: bool = True,
        dtype: torch.dtype | None = torch.float32,
    ) -> AbstractContextManager[TapBuffer]:
        """Context manager that records tensors at `sites` during forward passes."""

    def intervene(
        self,
        interventions: Mapping[Site, InterventionFn],
    ) -> AbstractContextManager[None]:
        """Context manager that transforms activations at `sites` during forward passes."""


class PyTorchModuleAdapter:
    """Reusable base adapter for PyTorch models with standard layer/MLP modules.

    Subclasses implement `site_hook_point(kind, layer)`, `forward_logits`, `unembed`,
    `mlp_down_weight`, and `decode_token`. Loop counting and hook lifecycle are handled here.
    """

    name: str
    n_layers: int
    n_loops: int = 1
    d_model: int
    d_mlp: int
    vocab_size: int
    pad_token_id: int | None = None
    device: torch.device

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    def site_hook_point(self, kind: SiteKind, layer: int) -> HookPoint:
        raise NotImplementedError

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decode_token(self, token_id: int) -> str:
        return f"<{token_id}>"

    def unembed(self, v: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def mlp_down_weight(self, layer: int) -> torch.Tensor:
        raise NotImplementedError

    def _unpack_tensor(self, obj) -> torch.Tensor:
        return obj[0] if isinstance(obj, tuple) else obj

    def _repack_tensor(self, orig, new_tensor: torch.Tensor):
        if isinstance(orig, tuple):
            return (new_tensor, *orig[1:])
        return new_tensor

    @contextmanager
    def tap(
        self,
        sites: Sequence[Site],
        *,
        detach_cpu: bool = True,
        dtype: torch.dtype | None = torch.float32,
    ) -> Iterator[TapBuffer]:
        buf = TapBuffer(values={s: [] for s in sites})
        grouped: dict[tuple[SiteKind, int], list[Site]] = {}
        for s in sites:
            grouped.setdefault((s.kind, s.layer), []).append(s)

        pass_counts: dict[tuple[SiteKind, int], int] = {k: 0 for k in grouped}

        def _reset_counts(_mod, _args):
            for k in pass_counts:
                pass_counts[k] = 0
            buf.clear()

        def _make_pre(key: tuple[SiteKind, int], key_sites: list[Site]):
            def pre_hook(_mod, args):
                p = pass_counts[key]
                pass_counts[key] = p + 1
                x = self._unpack_tensor(args)
                for s in key_sites:
                    if s.matches_pass(p):
                        t = x.detach()
                        if dtype is not None:
                            t = t.to(dtype)
                        if detach_cpu:
                            t = t.cpu()
                        buf.record(s, t)
            return pre_hook

        def _make_post(key: tuple[SiteKind, int], key_sites: list[Site]):
            def post_hook(_mod, _args, output):
                p = pass_counts[key]
                pass_counts[key] = p + 1
                x = self._unpack_tensor(output)
                for s in key_sites:
                    if s.matches_pass(p):
                        t = x.detach()
                        if dtype is not None:
                            t = t.to(dtype)
                        if detach_cpu:
                            t = t.cpu()
                        buf.record(s, t)
            return post_hook

        with hooks() as add:
            add(self.model.register_forward_pre_hook(_reset_counts))
            for key, key_sites in grouped.items():
                mod, mode = self.site_hook_point(*key)
                if mode == "pre":
                    add(mod.register_forward_pre_hook(_make_pre(key, key_sites)))
                else:
                    add(mod.register_forward_hook(_make_post(key, key_sites)))
            yield buf

    @contextmanager
    def intervene(
        self,
        interventions: Mapping[Site, InterventionFn],
    ) -> Iterator[None]:
        grouped: dict[tuple[SiteKind, int], list[tuple[Site, InterventionFn]]] = {}
        for s, fn in interventions.items():
            grouped.setdefault((s.kind, s.layer), []).append((s, fn))

        pass_counts: dict[tuple[SiteKind, int], int] = {k: 0 for k in grouped}

        def _reset_counts(_mod, _args):
            for k in pass_counts:
                pass_counts[k] = 0

        def _make_pre(key: tuple[SiteKind, int], items: list[tuple[Site, InterventionFn]]):
            def pre_hook(_mod, args):
                p = pass_counts[key]
                pass_counts[key] = p + 1
                x = self._unpack_tensor(args)
                modified = False
                for s, fn in items:
                    if s.matches_pass(p):
                        x = fn(x)
                        modified = True
                if modified:
                    return self._repack_tensor(args, x)
                return None
            return pre_hook

        def _make_post(key: tuple[SiteKind, int], items: list[tuple[Site, InterventionFn]]):
            def post_hook(_mod, _args, output):
                p = pass_counts[key]
                pass_counts[key] = p + 1
                x = self._unpack_tensor(output)
                modified = False
                for s, fn in items:
                    if s.matches_pass(p):
                        x = fn(x)
                        modified = True
                if modified:
                    return self._repack_tensor(output, x)
                return None
            return post_hook

        with hooks() as add:
            add(self.model.register_forward_pre_hook(_reset_counts))
            for key, items in grouped.items():
                mod, mode = self.site_hook_point(*key)
                if mode == "pre":
                    add(mod.register_forward_pre_hook(_make_pre(key, items)))
                else:
                    add(mod.register_forward_hook(_make_post(key, items)))
            yield
