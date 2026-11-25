"""Thin adapter for `looped-transformers` LoopedLM models (unlooped and looped)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from ..adapter import HookPoint, PyTorchModuleAdapter
from ..sites import SiteKind


class LoopedLMAdapter(PyTorchModuleAdapter):
    """Wraps a `LoopedLM` checkpoint from `~/devel/looped-transformers`.

    Layer indexing spans `prelude + core_blocks + coda` (the distinct blocks).
    For looped models, each core block runs `num_loops` times per forward pass,
    addressed via `Site(kind, layer, loop=t)`.
    """

    def __init__(self, model, tokenizer, *, num_loops: int | None = None, name: str = "looped-lm") -> None:
        super().__init__(model)
        self.tokenizer = tokenizer
        self.name = name
        self.device = next(model.parameters()).device
        cfg = model.cfg
        self.num_loops = num_loops if num_loops is not None else int(getattr(cfg, "num_loops", 1))
        self.n_loops = 1 if cfg.model_type == "unlooped" else self.num_loops

        blocks = list(model.prelude)
        if cfg.model_type == "unlooped":
            blocks += list(model.unlooped_core)
        else:
            blocks += list(model.core_step.blocks)
        blocks += list(model.coda)
        self._blocks = blocks

        self.n_layers = len(self._blocks)
        self.pad_token_id = None
        w0 = self.mlp_down_weight(0)
        self.d_mlp, self.d_model = int(w0.shape[0]), int(w0.shape[1])
        self.vocab_size = int(model.lm_head.weight.shape[0])

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        tokenizer_path: str | Path,
        *,
        repo_root: str | Path = "/Users/lcham/devel/looped-transformers",
        device: str | torch.device = "cpu",
        num_loops: int | None = None,
        name: str | None = None,
    ) -> "LoopedLMAdapter":
        root = str(Path(repo_root).expanduser())
        if root not in sys.path:
            sys.path.insert(0, root)
        from src.lm.eval import load_ckpt  # type: ignore[import-not-found]
        from tokenizers import Tokenizer

        cp = Path(ckpt_path).expanduser()
        model, _ = load_ckpt(cp, torch.device(device))
        model.eval()
        tok = Tokenizer.from_file(str(Path(tokenizer_path).expanduser()))
        return cls(model, tok, num_loops=num_loops, name=name or cp.parent.name)

    def site_hook_point(self, kind: SiteKind, layer: int) -> HookPoint:
        blk = self._blocks[layer]
        if kind == "resid":
            return (blk, "post")
        if kind == "mlp_in":
            return (blk.mlp, "pre")
        if kind == "mlp_act":
            return (blk.mlp.w_down, "pre")
        if kind == "mlp_out":
            return (blk.mlp.w_down, "post")
        if kind == "attn_out":
            return (blk.attn, "post")
        raise ValueError(f"Unsupported site kind {kind!r}")

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids, num_loops=self.num_loops)
        return out[0] if isinstance(out, tuple) else out

    def decode_token(self, token_id: int) -> str:
        tok = self.tokenizer.id_to_token(int(token_id))
        return tok if tok is not None else f"<{token_id}>"

    def unembed(self, v: torch.Tensor) -> torch.Tensor:
        norm = getattr(self.model, "final_norm", None) or getattr(self.model, "norm", None)
        x = v.to(self.device)
        if norm is not None:
            x = norm(x)
        return self.model.lm_head(x)

    def mlp_down_weight(self, layer: int) -> torch.Tensor:
        return self._blocks[layer].mlp.w_down.weight.detach().float().cpu().T
