"""Example study: matched-L0 Native Neurons vs TopK SAEs on ilo-toki-lili checkpoints.

Logs full frontier curves, basis-overlap stats, and per-unit cards into the local
InterpToolkit run store (~/.local/share/interptoolkit/runs by default) so they can
be browsed immediately with `python -m interptoolkit ui`.

Usage:
    nix develop -c python examples/toki_pona_sae_vs_neurons.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from interptoolkit import (
    NeuronBasis,
    Run,
    SAEBasis,
    Site,
    basis_overlap,
    collect_activations,
    eval_basis_units,
    eval_faithfulness,
    eval_nll_and_kl,
    pad_sequences,
    train_topk_sae,
)
from interptoolkit.adapters import TokiLlamaAdapter


def load_split_seqs(splits_path: Path, key: str, n_seqs: int, max_len: int = 128) -> list[torch.Tensor]:
    d = torch.load(splits_path, map_location="cpu", weights_only=False)
    data = d[key]
    seqs: list[torch.Tensor] = []
    if isinstance(data, torch.Tensor):
        if data.ndim == 2:
            for i in range(min(n_seqs, data.shape[0])):
                seqs.append(data[i, :max_len].long())
        else:
            for i in range(0, min(len(data) - max_len, n_seqs * max_len), max_len):
                seqs.append(data[i : i + max_len].long())
    elif isinstance(data, list):
        for s in data[:n_seqs]:
            t = torch.tensor(s, dtype=torch.long) if not isinstance(s, torch.Tensor) else s.long()
            if len(t) >= 8:
                seqs.append(t[:max_len])
    return seqs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/Users/lcham/devel/ilo-toki-lili")
    parser.add_argument("--study", default="toki-pona-sae-vs-neurons")
    parser.add_argument("--arms", default="l4x3-da,u12-std")
    parser.add_argument("--l0", default="10,20,50")
    parser.add_argument("--sae-steps", type=int, default=800)
    parser.add_argument("--runs-dir", default=None)
    args = parser.parse_args()

    torch.set_num_threads(4)
    repo = Path(args.repo).expanduser()
    da_dir = repo / "checkpoints" / "depth-ablation"
    splits_path = repo / "data" / "depth_ablation_splits_v192_s42.pt"
    l0_list = [int(x) for x in args.l0.split(",")]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    train_seqs = load_split_seqs(splits_path, "train", n_seqs=300, max_len=128)
    val_seqs = load_split_seqs(splits_path, "val_all", n_seqs=96, max_len=128)

    for arm in arms:
        adapter = TokiLlamaAdapter.from_checkpoint(da_dir / arm, repo_root=repo, device="cpu", name=arm)
        tr_batch = pad_sequences(train_seqs, pad_id=adapter.pad_token_id or 0)
        va_batch = pad_sequences(val_seqs, pad_id=adapter.pad_token_id or 0)

        last_layer = adapter.n_layers - 1
        last_loop = adapter.n_loops - 1
        s_in = Site("mlp_in", last_layer, last_loop)
        s_act = Site("mlp_act", last_layer, last_loop)
        s_out = Site("mlp_out", last_layer, last_loop)

        tr_data = collect_activations(adapter, tr_batch, [s_out])
        va_data = collect_activations(adapter, va_batch, [s_in, s_act, s_out])
        base_nll = eval_nll_and_kl(adapter, va_batch)["nll"]
        w_down_t = adapter.mlp_down_weight(last_layer)

        # Build post-li vs post-e grammatical slot contrastive masks
        li_id = adapter.tokenizer.tok2id["li"]
        e_id = adapter.tokenizer.tok2id["e"]
        post_li = va_data.tok_prev == li_id
        post_e = va_data.tok_prev == e_id
        shared = [
            w
            for w in (set(va_data.tok_curr[post_li].tolist()) & set(va_data.tok_curr[post_e].tolist()))
            if (post_li & (va_data.tok_curr == w)).sum() >= 5 and (post_e & (va_data.tok_curr == w)).sum() >= 5
        ]
        sw = np.isin(va_data.tok_curr, shared)
        contrast = {"li_vs_e": (post_li & sw, post_e & sw)} if shared else None

        nat_frontier, sae_frontier = [], []
        nat_l20_basis = None
        sae_l20_basis = None

        for k in l0_list:
            nat_b = NeuronBasis(w_down_t, top_k=k)
            nat_f = eval_faithfulness(
                adapter, va_batch, s_out, nat_b,
                baseline_nll=base_nll,
                basis_input=va_data.sites[s_act],
                recon_target=va_data.sites[s_out],
            )
            nat_frontier.append(nat_f)

            sae, sae_stats = train_topk_sae(
                tr_data.sites[s_out], va_data.sites[s_out], d_sae=adapter.d_mlp, k=k, steps=args.sae_steps
            )
            sae_b = SAEBasis(sae, name=f"sae_topk_{adapter.d_mlp}_k{k}")
            sae_f = eval_faithfulness(
                adapter, va_batch, s_out, sae_b,
                baseline_nll=base_nll,
                basis_input=va_data.sites[s_out],
                recon_target=va_data.sites[s_out],
            )
            sae_frontier.append(sae_f)

            if k == 20 or (20 not in l0_list and k == l0_list[0]):
                nat_l20_basis = nat_b
                sae_l20_basis = sae_b

            print(
                f"[{arm}] L0={k:2d} | Native dNLL={nat_f['delta_nll']:+.4f} R2={nat_f['r2']:.3f} "
                f"| SAE dNLL={sae_f['delta_nll']:+.4f} R2={sae_f['r2']:.3f} (alive={sae_stats['n_alive']})",
                flush=True,
            )

        assert nat_l20_basis is not None and sae_l20_basis is not None
        nat_acts = nat_l20_basis.encode(va_data.sites[s_act])
        sae_acts = sae_l20_basis.encode(va_data.sites[s_out])

        ov = basis_overlap(
            sae_l20_basis.directions(),
            nat_l20_basis.directions(),
            alive_a=(sae_acts > 1e-6).sum(dim=0) >= 20,
        )

        nat_sum, nat_units = eval_basis_units(
            nat_acts, nat_l20_basis.directions(), adapter, va_data,
            h_in=va_data.sites[s_in],
            paired_dirs=sae_l20_basis.directions(),
            contrastive_masks=contrast,
        )
        sae_sum, sae_units = eval_basis_units(
            sae_acts, sae_l20_basis.directions(), adapter, va_data,
            h_in=va_data.sites[s_in],
            paired_dirs=nat_l20_basis.directions(),
            contrastive_masks=contrast,
        )

        with Run(
            study=args.study,
            name=f"{arm}-native",
            model=arm,
            architecture=f"{adapter.n_layers}Lx{adapter.n_loops}",
            site=s_out.label,
            basis=nat_l20_basis.name,
            basis_kind="neuron",
            l0=nat_l20_basis.l0,
            tags=["toki-pona", "depth-ablation"],
            runs_dir=args.runs_dir,
        ) as r_nat:
            r_nat.log_summary({
                "base_nll": base_nll,
                "delta_nll": next(f["delta_nll"] for f in nat_frontier if f["l0"] == nat_l20_basis.l0),
                "r2": next(f["r2"] for f in nat_frontier if f["l0"] == nat_l20_basis.l0),
                **nat_sum,
            })
            r_nat.log_curve("faithfulness_frontier", nat_frontier)
            r_nat.log_units(nat_units, directions=nat_l20_basis.directions(), layer=last_layer)

        with Run(
            study=args.study,
            name=f"{arm}-sae-{adapter.d_mlp}",
            model=arm,
            architecture=f"{adapter.n_layers}Lx{adapter.n_loops}",
            site=s_out.label,
            basis=sae_l20_basis.name,
            basis_kind="sae",
            l0=sae_l20_basis.l0,
            tags=["toki-pona", "depth-ablation"],
            runs_dir=args.runs_dir,
        ) as r_sae:
            r_sae.log_summary({
                "base_nll": base_nll,
                "delta_nll": next(f["delta_nll"] for f in sae_frontier if f["l0"] == sae_l20_basis.l0),
                "r2": next(f["r2"] for f in sae_frontier if f["l0"] == sae_l20_basis.l0),
                "overlap_med": ov["a_to_b_med"],
                "overlap_null_med": ov["random_null_med"],
                **sae_sum,
            })
            r_sae.log_curve("faithfulness_frontier", sae_frontier)
            r_sae.log_units(sae_units, directions=sae_l20_basis.directions(), layer=last_layer)


if __name__ == "__main__":
    main()
