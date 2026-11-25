"""Batched token corpora and memory-light activation collection."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from .adapter import ModelAdapter
from .sites import Site


@dataclass
class TokenBatch:
    """Padded batch of token IDs with validity mask and optional per-token boolean flags."""

    input_ids: torch.Tensor                         # (B, T) long
    mask: torch.Tensor                              # (B, T) bool
    domains: list[str] | None = None                # length B
    token_flags: dict[str, torch.Tensor] = field(default_factory=dict)  # name -> (B, T) bool

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])

    def slice(self, start: int, end: int) -> "TokenBatch":
        return TokenBatch(
            input_ids=self.input_ids[start:end],
            mask=self.mask[start:end],
            domains=self.domains[start:end] if self.domains is not None else None,
            token_flags={k: v[start:end] for k, v in self.token_flags.items()},
        )


def pad_sequences(
    seqs: Sequence[Sequence[int] | torch.Tensor],
    pad_id: int = 0,
    *,
    max_len: int | None = None,
    domains: list[str] | None = None,
    seq_flags: dict[str, Sequence[bool]] | None = None,
) -> TokenBatch:
    """Pad variable-length token ID sequences into a TokenBatch."""
    tensors = [
        (s.long() if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.long))
        for s in seqs
    ]
    if max_len is not None:
        tensors = [t[:max_len] for t in tensors]
    if not tensors:
        raise ValueError("Cannot pad an empty sequence list")

    B = len(tensors)
    T = max(len(t) for t in tensors)
    x = torch.full((B, T), pad_id, dtype=torch.long)
    m = torch.zeros((B, T), dtype=torch.bool)
    for i, t in enumerate(tensors):
        L = len(t)
        x[i, :L] = t
        m[i, :L] = True

    token_flags: dict[str, torch.Tensor] = {}
    if seq_flags:
        for name, vals in seq_flags.items():
            f = torch.zeros((B, T), dtype=torch.bool)
            for i, flag in enumerate(vals):
                if flag:
                    f[i, : len(tensors[i])] = True
            token_flags[name] = f

    return TokenBatch(input_ids=x, mask=m, domains=domains, token_flags=token_flags)


@dataclass
class CollectedSiteData:
    """Flattened valid next-token-prediction positions across a corpus."""

    sites: dict[Site, torch.Tensor]                 # Site -> (N_tok, D) float32 CPU
    tok_prev: np.ndarray                            # (N_tok,) int64
    tok_curr: np.ndarray                            # (N_tok,) int64
    tok_next: np.ndarray                            # (N_tok,) int64
    seq_idx: np.ndarray                             # (N_tok,) int64
    pos_idx: np.ndarray                             # (N_tok,) int64
    raw_seqs: list[list[int]]
    token_flags: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_tokens(self) -> int:
        return int(len(self.tok_curr))

    def snippet(self, flat_idx: int, radius: int = 5) -> tuple[list[int], int]:
        """Return (token_ids_window, focus_offset) around a flattened token index."""
        si = int(self.seq_idx[flat_idx])
        pi = int(self.pos_idx[flat_idx])
        seq = self.raw_seqs[si]
        lo = max(0, pi - radius)
        hi = min(len(seq), pi + radius + 1)
        return seq[lo:hi], pi - lo


@torch.no_grad()
def collect_activations(
    adapter: ModelAdapter,
    batch: TokenBatch,
    sites: Sequence[Site],
    *,
    batch_size: int = 16,
    dtype: torch.dtype = torch.float32,
) -> CollectedSiteData:
    """Run `adapter` over `batch` and collect flattened activations at `sites`.

    Collects prediction positions where both position `t` and `t+1` are valid (masked True),
    preserving `tok_prev`, `tok_curr`, `tok_next`, sequence/position indices, and flags.
    """
    site_chunks: dict[Site, list[torch.Tensor]] = {s: [] for s in sites}
    tok_prev_l: list[torch.Tensor] = []
    tok_curr_l: list[torch.Tensor] = []
    tok_next_l: list[torch.Tensor] = []
    seq_idx_l: list[torch.Tensor] = []
    pos_idx_l: list[torch.Tensor] = []
    flag_chunks: dict[str, list[torch.Tensor]] = {k: [] for k in batch.token_flags}

    raw_seqs: list[list[int]] = []
    for i in range(batch.batch_size):
        L = int(batch.mask[i].sum().item())
        raw_seqs.append(batch.input_ids[i, :L].tolist())

    with adapter.tap(sites, detach_cpu=True, dtype=dtype) as buf:
        for bi in range(0, batch.batch_size, batch_size):
            sub = batch.slice(bi, bi + batch_size)
            x = sub.input_ids.to(adapter.device)
            m = sub.mask
            m_pred = m[:, :-1] & m[:, 1:]  # (b, T-1)
            if not m_pred.any():
                continue

            adapter.forward_logits(x)

            b_sz, t_pred = m_pred.shape
            prev_x = torch.cat([torch.zeros_like(sub.input_ids[:, :1]), sub.input_ids[:, :-2]], dim=1)
            tok_prev_l.append(prev_x[m_pred].cpu())
            tok_curr_l.append(sub.input_ids[:, :-1][m_pred].cpu())
            tok_next_l.append(sub.input_ids[:, 1:][m_pred].cpu())

            s_grid = torch.arange(bi, bi + b_sz).unsqueeze(1).expand(b_sz, t_pred)
            p_grid = torch.arange(t_pred).unsqueeze(0).expand(b_sz, t_pred)
            seq_idx_l.append(s_grid[m_pred].cpu())
            pos_idx_l.append(p_grid[m_pred].cpu())

            for fk, fv in sub.token_flags.items():
                flag_chunks[fk].append(fv[:, :-1][m_pred].cpu())

            for s in sites:
                act = buf.latest(s)  # (b, T, D)
                site_chunks[s].append(act[:, :-1][m_pred].cpu())

    return CollectedSiteData(
        sites={s: torch.cat(chunks, dim=0) for s, chunks in site_chunks.items()},
        tok_prev=torch.cat(tok_prev_l, dim=0).numpy(),
        tok_curr=torch.cat(tok_curr_l, dim=0).numpy(),
        tok_next=torch.cat(tok_next_l, dim=0).numpy(),
        seq_idx=torch.cat(seq_idx_l, dim=0).numpy(),
        pos_idx=torch.cat(pos_idx_l, dim=0).numpy(),
        raw_seqs=raw_seqs,
        token_flags={k: torch.cat(v, dim=0).numpy() for k, v in flag_chunks.items()},
    )
