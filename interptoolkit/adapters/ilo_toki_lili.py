"""Thin adapter for `ilo-toki-lili` TokiLlama models (both unlooped and looped)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from ..adapter import HookPoint, PyTorchModuleAdapter
from ..sites import SiteKind


class TokiLlamaAdapter(PyTorchModuleAdapter):
    """Wraps a `TokiLlama` model and `TokiPonaTokenizer` from `~/devel/ilo-toki-lili`."""

    def __init__(self, model, tokenizer, *, name: str = "toki-llama") -> None:
        super().__init__(model)
        self.tokenizer = tokenizer
        self.name = name
        self.device = next(model.parameters()).device
        self.n_layers = int(model.cfg.num_unique_layers)
        self.n_loops = int(model.cfg.num_loops)
        self.pad_token_id = int(model.cfg.pad_token_id)
        w0 = self.mlp_down_weight(0)
        self.d_mlp, self.d_model = int(w0.shape[0]), int(w0.shape[1])
        self.vocab_size = int(model.lm_head.weight.shape[0])

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: str | Path,
        *,
        repo_root: str | Path = "/Users/lcham/devel/ilo-toki-lili",
        device: str | torch.device = "cpu",
        name: str | None = None,
    ) -> "TokiLlamaAdapter":
        root = str(Path(repo_root).expanduser())
        if root not in sys.path:
            sys.path.insert(0, root)
        from arch import TokiLlama  # type: ignore[import-not-found]
        from tokenizer import TokiPonaTokenizer  # type: ignore[import-not-found]

        ckpt_path = Path(ckpt_dir).expanduser()
        model = TokiLlama.from_pretrained(ckpt_path, map_location=str(device))
        model.eval()
        tok = TokiPonaTokenizer()
        return cls(model, tok, name=name or ckpt_path.name)

    def site_hook_point(self, kind: SiteKind, layer: int) -> HookPoint:
        blk = self.model.layers[layer]
        if kind == "resid":
            return (blk, "post")
        if kind == "mlp_in":
            return (blk.mlp, "pre")
        if kind == "mlp_act":
            return (blk.mlp.down_proj, "pre")
        if kind == "mlp_out":
            return (blk.mlp.down_proj, "post")
        if kind == "attn_out":
            return (blk.attn, "post")
        raise ValueError(f"Unsupported site kind {kind!r}")

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids)
        return out[0] if isinstance(out, tuple) else out

    def decode_token(self, token_id: int) -> str:
        return self.tokenizer.id2tok.get(int(token_id), f"<{token_id}>")

    def unembed(self, v: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(self.model.norm(v.to(self.device)))

    def mlp_down_weight(self, layer: int) -> torch.Tensor:
        return self.model.layers[layer].mlp.down_proj.weight.detach().float().cpu().T
