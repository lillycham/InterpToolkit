"""Fast CPU tests for adapters, looped sites, bases, SAE training/loading, metrics, and interventions."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from interptoolkit import (
    NeuronBasis,
    PyTorchModuleAdapter,
    SAEBasis,
    Site,
    TopKSAE,
    ablate_units,
    basis_overlap,
    collect_activations,
    compute_unit_scales,
    eval_basis_units,
    eval_faithfulness,
    eval_nll_and_kl,
    load_sae,
    pad_sequences,
    screen_unit_steering,
    steer_units,
    temporal_loop_overlap,
    train_topk_sae,
)


class TinyMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.up_proj(x)))


class TinyBlock(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = TinyMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyLoopedLM(nn.Module):
    def __init__(self, vocab: int = 32, d_model: int = 16, d_mlp: int = 32, n_layers: int = 2, n_loops: int = 2) -> None:
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.d_mlp = d_mlp
        self.n_layers = n_layers
        self.n_loops = n_loops
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([TinyBlock(d_model, d_mlp) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for _ in range(self.n_loops):
            for blk in self.layers:
                h = blk(h)
        return self.lm_head(self.norm(h))


class TinyAdapter(PyTorchModuleAdapter):
    def __init__(self, model: TinyLoopedLM) -> None:
        super().__init__(model)
        self.name = "tiny-looped"
        self.n_layers = model.n_layers
        self.n_loops = model.n_loops
        self.d_model = model.d_model
        self.d_mlp = model.d_mlp
        self.vocab_size = model.vocab
        self.pad_token_id = 0
        self.device = torch.device("cpu")

    def site_hook_point(self, kind, layer: int):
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
        raise ValueError(kind)

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)

    def decode_token(self, token_id: int) -> str:
        return f"t{token_id}"

    def unembed(self, v: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(self.model.norm(v))

    def mlp_down_weight(self, layer: int) -> torch.Tensor:
        return self.model.layers[layer].mlp.down_proj.weight.detach().float().cpu().T


def _make_fixture():
    torch.manual_seed(0)
    model = TinyLoopedLM(vocab=32, d_model=16, d_mlp=32, n_layers=2, n_loops=2).eval()
    adapter = TinyAdapter(model)
    rng = torch.Generator().manual_seed(1)
    seqs = [torch.randint(1, 32, (14,), generator=rng) for _ in range(20)]
    flags = {"is_code": [i % 2 == 0 for i in range(len(seqs))]}
    batch = pad_sequences(seqs, pad_id=0, seq_flags=flags)
    return adapter, batch


def test_loop_aware_tap_and_temporal_overlap():
    adapter, batch = _make_fixture()
    s0 = Site("mlp_act", 1, loop=0)
    s1 = Site("mlp_act", 1, loop=1)
    data = collect_activations(adapter, batch, [s0, s1], batch_size=8)
    assert data.sites[s0].shape == (data.n_tokens, 32)
    assert data.sites[s1].shape == (data.n_tokens, 32)
    assert not torch.allclose(data.sites[s0], data.sites[s1])

    ov = temporal_loop_overlap([data.sites[s0], data.sites[s1]], top_frac=0.1)
    assert "lp0->lp1" in ov
    assert 0.0 <= ov["lp0->lp1"]["jaccard"] <= 1.0


def test_neuron_vs_sae_unified_pipeline(tmp_path):
    adapter, batch = _make_fixture()
    s_in = Site("mlp_in", 1, loop=1)
    s_act = Site("mlp_act", 1, loop=1)
    s_out = Site("mlp_out", 1, loop=1)

    data = collect_activations(adapter, batch, [s_in, s_act, s_out], batch_size=10)
    w_down_t = adapter.mlp_down_weight(1)

    # 1. Native full vs top-k neuron basis
    nat_full = NeuronBasis(w_down_t)
    nat_k8 = NeuronBasis(w_down_t, top_k=8)
    base_nll = eval_nll_and_kl(adapter, batch)["nll"]

    f_full = eval_faithfulness(
        adapter, batch, s_out, nat_full,
        baseline_nll=base_nll, basis_input=data.sites[s_act], recon_target=data.sites[s_out],
    )
    assert abs(f_full["delta_nll"]) < 1e-4
    assert f_full["r2"] > 0.999

    f_k8 = eval_faithfulness(
        adapter, batch, s_out, nat_k8,
        baseline_nll=base_nll, basis_input=data.sites[s_act], recon_target=data.sites[s_out], compute_kl=True,
    )
    assert "kl" in f_k8 and f_k8["kl"] >= 0.0

    # 2. Train TopKSAE, save & reload via unified loader, and evaluate identically
    sae, stats = train_topk_sae(data.sites[s_out], data.sites[s_out], d_sae=32, k=8, steps=150, batch_size=64)
    assert stats["r2"] > 0.5
    ckpt = tmp_path / "sae.pt"
    sae.save(ckpt)
    reloaded = load_sae(ckpt)
    assert isinstance(reloaded, TopKSAE)

    sae_basis = SAEBasis(reloaded)
    f_sae = eval_faithfulness(
        adapter, batch, s_out, sae_basis,
        baseline_nll=base_nll, basis_input=data.sites[s_out], recon_target=data.sites[s_out], compute_kl=True,
    )
    assert f_sae["basis_kind"] == "sae"
    assert f_sae["r2"] > 0.5

    # 3. Basis overlap
    ov = basis_overlap(sae_basis.directions(), nat_k8.directions())
    assert 0.0 <= ov["a_to_b_med"] <= 1.0
    assert len(ov["nearest_b_idx"]) == 32

    # 4. Per-unit interpretability battery runs identically on both bases
    m_a = data.tok_prev % 2 == 0
    m_b = ~m_a
    for basis, x_in, paired in [
        (nat_k8, data.sites[s_act], sae_basis.directions()),
        (sae_basis, data.sites[s_out], nat_k8.directions()),
    ]:
        acts = basis.encode(x_in)
        summary, units = eval_basis_units(
            acts, basis.directions(), adapter, data,
            h_in=data.sites[s_in],
            paired_dirs=paired,
            contrastive_masks={"even_vs_odd": (m_a, m_b)},
            bimodal_flag="is_code",
            min_fires=5,
            top_k_contexts=10,
            card_contexts=3,
        )
        assert summary["n_alive"] == len(units)
        assert len(units) > 0
        u0 = units[0]
        assert "max_z" in u0 and "intra_cos" in u0 and "nearest_other_cos" in u0
        assert "cohen_d_even_vs_odd" in u0 and len(u0["top_contexts"]) > 0


def test_ablation_and_steering():
    adapter, batch = _make_fixture()
    s_act = Site("mlp_act", 1, loop=1)
    s_out = Site("mlp_out", 1, loop=1)
    data = collect_activations(adapter, batch, [s_act, s_out], batch_size=10)

    scales = compute_unit_scales(data.sites[s_act])
    assert scales.shape == (32,)

    ab_site, ab_fn = ablate_units(s_act, [0, 1, 2])
    res_ab = eval_nll_and_kl(adapter, batch, interventions={ab_site: ab_fn}, compute_kl=True)
    assert res_ab["kl"] >= 0.0

    nat_b = NeuronBasis(adapter.mlp_down_weight(1))
    st_site, st_fn = steer_units(s_out, nat_b, {0: 1.5})
    assert st_site == s_act
    res_st = eval_nll_and_kl(adapter, batch, interventions={st_site: st_fn}, compute_kl=True)
    assert res_st["kl"] > 0.0

    screen = screen_unit_steering(adapter, batch, s_out, nat_b, [0, 1], [-1.0, 1.0], scales=scales, kl_limit=5.0)
    assert len(screen) == 4
    assert all("within_kl_limit" in row for row in screen)
