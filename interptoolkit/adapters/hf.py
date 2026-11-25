"""Hugging Face `AutoModelForCausalLM` adapter (Llama/Qwen/GPT-2/Gemma families)."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..adapter import HookPoint, PyTorchModuleAdapter
from ..sites import SiteKind


class HFAdapter(PyTorchModuleAdapter):
    """Adapter for standard Hugging Face causal language models."""

    def __init__(self, model: nn.Module, tokenizer, *, name: str = "hf-model") -> None:
        super().__init__(model)
        self.tokenizer = tokenizer
        self.name = name
        self.device = next(model.parameters()).device
        self.n_loops = 1
        self.pad_token_id = getattr(tokenizer, "pad_token_id", None)

        # Detect architecture family (Llama/Qwen/Gemma vs GPT-2)
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            self._family = "llama"
            self._layers = model.model.layers
            self._final_norm = model.model.norm
            self._lm_head = model.lm_head
        elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            self._family = "gpt2"
            self._layers = model.transformer.h
            self._final_norm = model.transformer.ln_f
            self._lm_head = model.lm_head
        else:
            raise ValueError(f"Unsupported HF model layout: {type(model).__name__}")

        self.n_layers = len(self._layers)
        w0 = self.mlp_down_weight(0)
        self.d_mlp, self.d_model = int(w0.shape[0]), int(w0.shape[1])
        self.vocab_size = int(self._lm_head.weight.shape[0])

    def site_hook_point(self, kind: SiteKind, layer: int) -> HookPoint:
        blk = self._layers[layer]
        if self._family == "llama":
            if kind == "resid":
                return (blk, "post")
            if kind == "mlp_in":
                return (blk.mlp, "pre")
            if kind == "mlp_act":
                return (blk.mlp.down_proj, "pre")
            if kind == "mlp_out":
                return (blk.mlp.down_proj, "post")
            if kind == "attn_out":
                return (blk.self_attn, "post")
        else:  # gpt2
            if kind == "resid":
                return (blk, "post")
            if kind == "mlp_in":
                return (blk.mlp, "pre")
            if kind == "mlp_act":
                return (blk.mlp.c_proj, "pre")
            if kind == "mlp_out":
                return (blk.mlp.c_proj, "post")
            if kind == "attn_out":
                return (blk.attn, "post")
        raise ValueError(f"Unsupported site kind {kind!r}")

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, use_cache=False)
        return out.logits

    def decode_token(self, token_id: int) -> str:
        return self.tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)

    def unembed(self, v: torch.Tensor) -> torch.Tensor:
        return self._lm_head(self._final_norm(v.to(self.device)))

    def mlp_down_weight(self, layer: int) -> torch.Tensor:
        blk = self._layers[layer]
        if self._family == "llama":
            return blk.mlp.down_proj.weight.detach().float().cpu().T  # (H, D)
        # GPT-2 Conv1D weight is already (H, D)
        w = blk.mlp.c_proj.weight.detach().float().cpu()
        return w if w.shape[0] >= w.shape[1] else w.T
