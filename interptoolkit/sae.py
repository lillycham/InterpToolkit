"""Sparse Autoencoder definitions, trainer, and unified multi-format loader.

Supports:
  - InterpToolkit / ilo-toki-lili TopKSAE (.pt)
  - tiny-lm TopK SAE (.pt)
  - SAELens (sae_weights.safetensors + cfg.json)
  - Gemma Scope JumpReLU (params.npz)
  - EleutherAI sparsify (sae.safetensors)
  - Qwen-Scope (.pt with W_enc/W_dec/b_enc/b_dec)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseSAE(nn.Module):
    d_in: int
    d_sae: int
    k: int | None
    sae_type: str

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input activations (..., d_in) -> sparse features (..., d_sae)."""
        raise NotImplementedError

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode sparse features (..., d_sae) -> reconstructed activations (..., d_in)."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z

    def decoder_directions(self) -> torch.Tensor:
        """Return (d_sae, d_in) float32 decoder vectors."""
        raise NotImplementedError

    def encoder_rows(self, idx: torch.Tensor) -> torch.Tensor:
        """Return effective encoder rows (..., d_in) for given feature indices."""
        raise NotImplementedError


class TopKSAE(BaseSAE):
    """Trainable TopK Sparse Autoencoder with pre-encoder centering and unit-norm decoder."""

    def __init__(self, d_in: int, d_sae: int, k: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k = min(k, d_sae)
        self.sae_type = "TopK"
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Parameter(torch.empty(d_in, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.empty(d_sae, d_in))
        nn.init.kaiming_uniform_(self.W_enc, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.T)
            self.normalize_decoder()

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=-1, keepdim=True).clamp(min=1e-6))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        pre = F.relu((xf - self.b_pre) @ self.W_enc + self.b_enc)
        vals, idxs = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idxs, vals)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z.float() @ self.W_dec + self.b_pre

    def decoder_directions(self) -> torch.Tensor:
        return self.W_dec.detach().float()

    def encoder_rows(self, idx: torch.Tensor) -> torch.Tensor:
        return self.W_enc.detach().float().T[idx]

    def save(self, path: str | Path, extra_config: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cfg = {"d_in": self.d_in, "d_sae": self.d_sae, "k": self.k, "sae_type": self.sae_type}
        if extra_config:
            cfg.update(extra_config)
        torch.save({"config": cfg, "weights": self.state_dict()}, p)


class GenericSAE(BaseSAE):
    """Inference-ready SAE wrapper supporting ReLU, TopK, JumpReLU, and tiny-lm formats."""

    def __init__(
        self,
        W_enc: torch.Tensor,          # (d_in, d_sae)
        b_enc: torch.Tensor,          # (d_sae,)
        W_dec: torch.Tensor,          # (d_sae, d_in)
        b_dec: torch.Tensor,          # (d_in,)
        *,
        activation: str = "relu",
        apply_b_dec_to_input: bool = True,
        threshold: torch.Tensor | None = None,
        top_k: int | None = None,
        input_scale: float = 1.0,
        sae_type: str | None = None,
    ) -> None:
        super().__init__()
        self.d_in, self.d_sae = int(W_enc.shape[0]), int(W_enc.shape[1])
        self.activation = activation
        self.apply_b_dec_to_input = apply_b_dec_to_input
        self.k = min(top_k, self.d_sae) if top_k is not None else None
        self.input_scale = float(input_scale)
        self.sae_type = sae_type or {"topk": "TopK", "jumprelu": "JumpReLU", "relu": "ReLU"}.get(
            activation, activation
        )
        self.register_buffer("W_enc", W_enc.float())
        self.register_buffer("b_enc", b_enc.float())
        self.register_buffer("W_dec", W_dec.float())
        self.register_buffer("b_dec", b_dec.float())
        if threshold is not None:
            self.register_buffer("threshold", threshold.float())
        else:
            self.threshold = None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float() * self.input_scale
        x_in = (xf - self.b_dec) if self.apply_b_dec_to_input else xf
        pre = x_in @ self.W_enc + self.b_enc
        if self.activation == "jumprelu" and self.threshold is not None:
            acts = torch.where(pre > self.threshold, F.relu(pre), torch.zeros_like(pre))
        else:
            acts = F.relu(pre)
        if self.activation == "topk" and self.k is not None:
            vals, idxs = torch.topk(acts, self.k, dim=-1)
            z = torch.zeros_like(acts)
            z.scatter_(-1, idxs, vals)
            return z
        return acts

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        out = z.float() @ self.W_dec + self.b_dec
        if self.input_scale != 1.0:
            out = out / self.input_scale
        return out

    def decoder_directions(self) -> torch.Tensor:
        return self.W_dec.detach().float()

    def encoder_rows(self, idx: torch.Tensor) -> torch.Tensor:
        return self.W_enc.detach().float().T[idx] * self.input_scale


def train_topk_sae(
    x_train: torch.Tensor,
    x_val: torch.Tensor | None = None,
    *,
    d_sae: int,
    k: int,
    steps: int = 1200,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
    device: str | torch.device = "cpu",
    min_fires: int = 1,
) -> tuple[TopKSAE, dict[str, Any]]:
    """Train a TopKSAE on collected activations (N, d_in) and return (sae, stats)."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    x_tr = x_train.float().to(dev)
    d_in = int(x_tr.shape[1])
    sae = TopKSAE(d_in=d_in, d_sae=d_sae, k=k).to(dev)
    with torch.no_grad():
        sae.b_pre.copy_(x_tr.mean(dim=0))

    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n_train = int(x_tr.shape[0])
    rng = np.random.default_rng(seed)
    bs = min(batch_size, n_train)

    last_loss = 0.0
    for _ in range(steps):
        idx = torch.from_numpy(rng.integers(0, n_train, size=bs)).to(dev)
        xb = x_tr[idx]
        x_hat, _ = sae(xb)
        loss = (x_hat - xb).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalize_decoder()
        last_loss = float(loss.item())

    sae.eval()
    eval_x = x_val.float().to(dev) if x_val is not None else x_tr
    with torch.no_grad():
        xh, z = sae(eval_x)
        var = (eval_x - eval_x.mean(dim=0)).pow(2).sum().clamp(min=1e-12)
        mse = float((xh - eval_x).pow(2).mean().item())
        r2 = float(1.0 - (xh - eval_x).pow(2).sum().item() / var.item())
        fires = (z > 1e-6).sum(dim=0)
        n_alive = int((fires >= min_fires).sum().item())
        mean_l0 = float((z > 1e-6).float().sum(dim=-1).mean().item())

    stats = {
        "d_in": d_in,
        "d_sae": d_sae,
        "k": sae.k,
        "steps": steps,
        "train_mse": round(last_loss, 6),
        "val_mse": round(mse, 6),
        "r2": round(r2, 4),
        "n_alive": n_alive,
        "dead_frac": round(1.0 - n_alive / d_sae, 4),
        "mean_l0": round(mean_l0, 2),
    }
    return sae.cpu(), stats


def _sae_from_weights(weights: dict[str, torch.Tensor], cfg: dict[str, Any], top_k: int | None = None) -> BaseSAE:
    # InterpToolkit TopKSAE checkpoint
    if "b_pre" in weights and "W_enc" in weights and "W_dec" in weights:
        d_in, d_sae = weights["W_enc"].shape
        k = int(cfg.get("k", top_k or 32))
        sae = TopKSAE(int(d_in), int(d_sae), k)
        sae.load_state_dict(weights)
        return sae.eval()

    # tiny-lm .pt format
    if "enc.weight" in weights and "dec.weight" in weights:
        W_enc = weights["enc.weight"].T.contiguous()
        b_enc = weights["enc.bias"]
        W_dec = weights["dec.weight"].T.contiguous()
        b_dec = weights["dec.bias"]
        scale = float(weights["scale"].item()) if "scale" in weights else 1.0
        k = int(cfg.get("k", top_k or 32))
        return GenericSAE(
            W_enc,
            b_enc,
            W_dec,
            b_dec,
            activation="topk",
            apply_b_dec_to_input=True,
            top_k=k,
            input_scale=scale,
            sae_type="TopK",
        ).eval()

    # EleutherAI sparsify format
    if "encoder.weight" in weights:
        W_enc = weights["encoder.weight"].T.contiguous()
        b_enc = weights["encoder.bias"]
        W_dec = weights["W_dec"]
        b_dec = weights["b_dec"]
        k = int(cfg.get("k", cfg.get("top_k", top_k or 32)))
        return GenericSAE(
            W_enc,
            b_enc,
            W_dec,
            b_dec,
            activation="topk",
            apply_b_dec_to_input=True,
            top_k=k,
            sae_type="TopK",
        ).eval()

    # SAELens / Gemma Scope / Qwen-Scope format
    if "W_enc" in weights and "W_dec" in weights:
        W_enc = weights["W_enc"]
        W_dec = weights["W_dec"]
        # Qwen-Scope stores W_enc as (F, d) and W_dec as (d, F); detect via b_enc/b_dec shapes
        b_enc = weights.get("b_enc")
        b_dec = weights.get("b_dec")
        if b_enc is not None and W_enc.shape[0] == b_enc.shape[0] and W_enc.shape[1] != b_enc.shape[0]:
            W_enc = W_enc.T.contiguous()
        if b_dec is not None and W_dec.shape[0] == b_dec.shape[0] and W_dec.shape[1] != b_dec.shape[0]:
            W_dec = W_dec.T.contiguous()
        if b_enc is None:
            b_enc = torch.zeros(W_enc.shape[1])
        if b_dec is None:
            b_dec = torch.zeros(W_enc.shape[0])

        threshold = weights.get("threshold")
        if threshold is None and "log_threshold" in weights:
            threshold = torch.exp(weights["log_threshold"].float())

        act_str = str(cfg.get("activation_fn_str", cfg.get("activation_fn", ""))).lower()
        arch = str(cfg.get("architecture", "")).lower()
        if threshold is not None or "jumprelu" in act_str or "jumprelu" in arch:
            activation = "jumprelu"
            k = top_k
            apply_b_dec = bool(cfg.get("apply_b_dec_to_input", False))
        elif "topk" in act_str or "topk" in arch or top_k is not None:
            activation = "topk"
            act_kwargs = cfg.get("activation_fn_kwargs", {}) or {}
            k = int(act_kwargs.get("k", cfg.get("k", top_k or 32)))
            apply_b_dec = bool(cfg.get("apply_b_dec_to_input", True))
        else:
            activation = "relu"
            k = None
            apply_b_dec = bool(cfg.get("apply_b_dec_to_input", True))

        return GenericSAE(
            W_enc,
            b_enc,
            W_dec,
            b_dec,
            activation=activation,
            apply_b_dec_to_input=apply_b_dec,
            threshold=threshold,
            top_k=k,
        ).eval()

    raise ValueError(f"Unrecognized SAE weight keys: {sorted(weights.keys())}")


def load_sae(path: str | Path, *, top_k: int | None = None) -> BaseSAE:
    """Load an SAE from a local file (.pt, .safetensors, .npz) or directory."""
    p = Path(path)
    if p.is_dir():
        for fname in ("sae_weights.safetensors", "sae.safetensors", "params.npz", "sae.pt"):
            cand = p / fname
            if cand.exists():
                p = cand
                break
        else:
            raise FileNotFoundError(f"No recognized SAE checkpoint in directory {p}")

    cfg_path = p.with_name("cfg.json")
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        weights = load_file(str(p), device="cpu")
        return _sae_from_weights(weights, cfg, top_k=top_k)

    if p.suffix == ".npz":
        data = np.load(p)
        weights = {k: torch.from_numpy(data[k]) for k in data.files}
        return _sae_from_weights(weights, cfg, top_k=top_k)

    if p.suffix in (".pt", ".pth", ".bin"):
        saved = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(saved, dict) and "weights" in saved and "config" in saved:
            return _sae_from_weights(saved["weights"], saved["config"], top_k=top_k)
        if isinstance(saved, dict):
            return _sae_from_weights(saved, cfg, top_k=top_k)

    raise ValueError(f"Unsupported SAE file format: {p}")
