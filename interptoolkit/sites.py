"""Sites, hook lifecycle management, and loop counters."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Literal

SiteKind = Literal["resid", "mlp_in", "mlp_act", "mlp_out", "attn_out"]
VALID_SITE_KINDS: frozenset[str] = frozenset({"resid", "mlp_in", "mlp_act", "mlp_out", "attn_out"})


@dataclass(frozen=True)
class Site:
    """An activation or intervention site in a transformer, with optional loop index.

    For unlooped models, `loop` is None (or 0). For looped models, `loop=None`
    matches every pass of `layer`, while an explicit integer `loop` matches only
    that 0-based pass.
    """

    kind: SiteKind
    layer: int
    loop: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_SITE_KINDS:
            raise ValueError(f"Unknown site kind {self.kind!r}; expected one of {sorted(VALID_SITE_KINDS)}")
        if self.layer < 0:
            raise ValueError(f"Site layer must be non-negative, got {self.layer}")
        if self.loop is not None and self.loop < 0:
            raise ValueError(f"Site loop must be non-negative or None, got {self.loop}")

    @property
    def label(self) -> str:
        if self.loop is not None:
            return f"L{self.layer}.lp{self.loop}.{self.kind}"
        return f"L{self.layer}.{self.kind}"

    def matches_pass(self, pass_idx: int) -> bool:
        return self.loop is None or self.loop == pass_idx

    def with_kind(self, kind: SiteKind) -> "Site":
        return Site(kind=kind, layer=self.layer, loop=self.loop)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "layer": self.layer, "loop": self.loop, "label": self.label}

    @classmethod
    def from_dict(cls, d: dict) -> "Site":
        return cls(kind=d["kind"], layer=int(d["layer"]), loop=d.get("loop"))


@contextmanager
def hooks() -> Iterator:
    """Collect PyTorch hook handles and remove them all on exit, even after errors."""
    handles = []
    try:
        yield handles.append
    finally:
        for h in handles:
            h.remove()
