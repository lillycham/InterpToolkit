"""Basis-agnostic interpretability metrics for both SAE features and native neurons."""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .adapter import InterventionFn, ModelAdapter
from .basis import Basis
from .corpus import CollectedSiteData, TokenBatch
from .sites import Site


@torch.no_grad()
def eval_nll_and_kl(
    adapter: ModelAdapter,
    batch: TokenBatch,
    *,
    interventions: Mapping[Site, InterventionFn] | None = None,
    compute_kl: bool = False,
    batch_size: int = 16,
) -> dict[str, float]:
    """Evaluate next-token NLL (and optionally mean KL vs untouched model) over `batch`."""
    nll_sum = 0.0
    kl_sum = 0.0
    n_tok = 0

    for bi in range(0, batch.batch_size, batch_size):
        sub = batch.slice(bi, bi + batch_size)
        x = sub.input_ids.to(adapter.device)
        m_tgt = (sub.mask[:, :-1] & sub.mask[:, 1:]).to(adapter.device)
        if not m_tgt.any():
            continue

        base_logp = None
        if compute_kl:
            base_lg = adapter.forward_logits(x)[:, :-1, :].float()
            base_logp = F.log_softmax(base_lg, dim=-1)

        ctx = adapter.intervene(interventions) if interventions else nullcontext()
        with ctx:
            lg = adapter.forward_logits(x)[:, :-1, :].float()

        tgt = x[:, 1:]
        nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none").view_as(tgt)
        nll_sum += float(nll[m_tgt].sum().item())
        n_tok += int(m_tgt.sum().item())

        if compute_kl and base_logp is not None:
            int_logp = F.log_softmax(lg, dim=-1)
            kl = (base_logp.exp() * (base_logp - int_logp)).sum(dim=-1)
            kl_sum += float(kl[m_tgt].sum().item())

    out = {"nll": round(nll_sum / max(n_tok, 1), 4), "n_tokens": n_tok}
    if compute_kl:
        out["kl"] = round(kl_sum / max(n_tok, 1), 5)
    return out


@torch.no_grad()
def eval_faithfulness(
    adapter: ModelAdapter,
    batch: TokenBatch,
    site: Site,
    basis: Basis,
    *,
    baseline_nll: float | None = None,
    basis_input: torch.Tensor | None = None,
    recon_target: torch.Tensor | None = None,
    compute_kl: bool = False,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Measure end-to-end ΔNLL (optional KL) and reconstruction R² / FVE for a Basis at `site`."""
    if baseline_nll is None:
        baseline_nll = eval_nll_and_kl(adapter, batch, batch_size=batch_size)["nll"]

    hook_site, hook_fn = basis.make_intervention(site)
    res = eval_nll_and_kl(
        adapter,
        batch,
        interventions={hook_site: hook_fn},
        compute_kl=compute_kl,
        batch_size=batch_size,
    )
    out: dict[str, Any] = {
        "basis": basis.name,
        "basis_kind": basis.kind,
        "l0": basis.l0,
        "n_features": basis.n_features,
        "nll": res["nll"],
        "base_nll": baseline_nll,
        "delta_nll": round(res["nll"] - baseline_nll, 4),
    }
    if compute_kl and "kl" in res:
        out["kl"] = res["kl"]

    if basis_input is not None and recon_target is not None:
        z = basis.encode(basis_input)
        x_hat = basis.decode(z)
        tgt = recon_target.float().to(x_hat.device)
        var = (tgt - tgt.mean(dim=0)).pow(2).sum().clamp(min=1e-12)
        r2 = float(1.0 - (x_hat - tgt).pow(2).sum().item() / var.item())
        mean_l0 = float((z.abs() > 1e-6).float().sum(dim=-1).mean().item())
        out["r2"] = round(r2, 4)
        out["mean_l0"] = round(mean_l0, 2)
    return out


@torch.no_grad()
def basis_overlap(
    dirs_a: torch.Tensor,
    dirs_b: torch.Tensor,
    *,
    alive_a: torch.Tensor | None = None,
    alive_b: torch.Tensor | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute max |cos| alignment between two sets of directions (e.g. SAE W_dec vs W_down.T)."""
    A_full = F.normalize(dirs_a.detach().float(), dim=-1)
    B_full = F.normalize(dirs_b.detach().float(), dim=-1)
    A = A_full[alive_a] if alive_a is not None else A_full
    B = B_full[alive_b] if alive_b is not None else B_full

    if A.shape[0] == 0 or B.shape[0] == 0:
        return {"n_a": int(A.shape[0]), "n_b": int(B.shape[0])}

    sim = (A @ B.T).abs()
    a_to_b_vals, a_to_b_idx = sim.max(dim=1)
    b_to_a_vals, _ = sim.max(dim=0)

    rng = torch.Generator().manual_seed(seed)
    R = F.normalize(torch.randn(A.shape, generator=rng), dim=-1)
    null_max = (R @ B.T).abs().max(dim=1).values

    return {
        "n_a": int(A.shape[0]),
        "n_b": int(B.shape[0]),
        "a_to_b_med": round(float(a_to_b_vals.median().item()), 3),
        "a_to_b_p90": round(float(torch.quantile(a_to_b_vals, 0.90).item()), 3),
        "a_frac_gt_0.5": round(float((a_to_b_vals > 0.5).float().mean().item()), 3),
        "a_frac_gt_0.7": round(float((a_to_b_vals > 0.7).float().mean().item()), 3),
        "a_frac_gt_0.85": round(float((a_to_b_vals > 0.85).float().mean().item()), 3),
        "b_to_a_med": round(float(b_to_a_vals.median().item()), 3),
        "b_frac_gt_0.7": round(float((b_to_a_vals > 0.7).float().mean().item()), 3),
        "random_null_med": round(float(null_max.median().item()), 3),
        "nearest_b_idx": a_to_b_idx.tolist(),
        "nearest_b_cos": [round(float(v), 4) for v in a_to_b_vals.tolist()],
    }


@torch.no_grad()
def temporal_loop_overlap(
    pass_acts: Sequence[torch.Tensor],
    *,
    top_frac: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Measure top-p% Jaccard overlap and cosine similarity across loop steps of a shared layer."""
    n_loops = len(pass_acts)
    if n_loops < 2:
        return {}

    H = int(pass_acts[0].shape[-1])
    k = max(1, int(round(H * top_frac)))
    masks = []
    for act in pass_acts:
        _, idx = torch.topk(act.abs(), k, dim=-1)
        mk = torch.zeros_like(act, dtype=torch.bool)
        mk.scatter_(-1, idx, True)
        masks.append(mk)

    out: dict[str, dict[str, float]] = {}
    for a in range(n_loops):
        for b in range(a + 1, n_loops):
            inter = (masks[a] & masks[b]).float().sum(dim=-1)
            union = (masks[a] | masks[b]).float().sum(dim=-1).clamp(min=1.0)
            jacc = float((inter / union).mean().item())
            cos_v = float(F.cosine_similarity(pass_acts[a], pass_acts[b], dim=-1).mean().item())
            out[f"lp{a}->lp{b}"] = {"jaccard": round(jacc, 4), "act_cos": round(cos_v, 4)}
    return out


def _greedy_modes(U: np.ndarray, thresh: float = 0.55) -> tuple[int, float]:
    """Greedy cosine clustering on unit-norm rows U (M, D). Returns (n_modes, dominant_mode_frac)."""
    M = U.shape[0]
    centers: list[np.ndarray] = []
    counts: list[int] = []
    for i in range(M):
        v = U[i]
        best_c, best_sim = -1, -1.0
        for ci, c in enumerate(centers):
            s = float(np.dot(v, c))
            if s > best_sim:
                best_sim, best_c = s, ci
        if best_sim >= thresh:
            n = counts[best_c]
            nc = centers[best_c] * n + v
            centers[best_c] = nc / max(float(np.linalg.norm(nc)), 1e-8)
            counts[best_c] = n + 1
        else:
            centers.append(v.copy())
            counts.append(1)
    return len(centers), max(counts) / max(M, 1)


def _shannon_eff(ids: Sequence[int]) -> float:
    cnt = Counter(ids)
    tot = len(ids)
    if tot == 0:
        return 0.0
    p = np.array([v / tot for v in cnt.values()], dtype=np.float64)
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


@torch.no_grad()
def eval_basis_units(
    acts: torch.Tensor,
    dirs: torch.Tensor,
    adapter: ModelAdapter,
    collected: CollectedSiteData,
    *,
    h_in: torch.Tensor | None = None,
    paired_dirs: torch.Tensor | None = None,
    contrastive_masks: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    bimodal_flag: str | None = None,
    min_fires: int = 20,
    top_k_contexts: int = 25,
    card_contexts: int = 5,
    mode_thresh: float = 0.55,
    snippet_radius: int = 4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute per-unit and aggregate interpretability metrics for any Basis (SAE or Neuron).

    Returns `(summary, unit_records)` where `unit_records` contains one rich dict per alive unit
    (unembed top tokens, purity, polysemanticity, contrastive Cohen's d, paired-basis alignment,
    and top firing context snippets) suitable for the UI Unit Explorer.
    """
    acts_f = acts.detach().float().cpu()
    dirs_f = dirs.detach().float().cpu()
    n_tok, n_feat = acts_f.shape

    fire_counts = (acts_f.abs() > 1e-6).sum(dim=0)
    alive_idx = torch.where(fire_counts >= min_fires)[0]
    n_alive = int(len(alive_idx))

    if n_alive == 0:
        return {"n_total": n_feat, "n_alive": 0}, []

    A_alive = acts_f[:, alive_idx]
    W_alive = dirs_f[alive_idx]

    # Direct unembed legibility
    lg_out = adapter.unembed(W_alive.to(adapter.device)).float().cpu()
    std = lg_out.std(dim=-1).clamp(min=1e-6)
    max_z = (lg_out.max(dim=-1).values - lg_out.mean(dim=-1)) / std

    # Optional paired-basis nearest neighbor
    paired_idx = None
    paired_cos = None
    if paired_dirs is not None and paired_dirs.shape[0] > 0:
        D_a = F.normalize(W_alive, dim=-1)
        D_b = F.normalize(paired_dirs.detach().float().cpu(), dim=-1)
        sim = (D_a @ D_b.T).abs()
        p_vals, p_ids = sim.max(dim=1)
        paired_cos = p_vals.numpy()
        paired_idx = p_ids.numpy()

    # Optional contrastive Cohen's d
    contrast_d: dict[str, np.ndarray] = {}
    if contrastive_masks:
        for cname, (ma, mb) in contrastive_masks.items():
            ta = torch.from_numpy(np.asarray(ma, dtype=bool))
            tb = torch.from_numpy(np.asarray(mb, dtype=bool))
            if ta.sum() >= 2 and tb.sum() >= 2:
                mu_a = A_alive[ta].mean(dim=0)
                mu_b = A_alive[tb].mean(dim=0)
                sd = torch.sqrt(0.5 * (A_alive[ta].var(dim=0) + A_alive[tb].var(dim=0))).clamp(min=1e-4)
                contrast_d[cname] = ((mu_a - mu_b) / sd).numpy()

    # Pre-normalize h_in if provided for polysemanticity
    H_norm: np.ndarray | None = None
    if h_in is not None:
        H_norm = F.normalize(h_in.detach().float().cpu(), dim=-1).numpy()

    bflag_arr = collected.token_flags.get(bimodal_flag) if bimodal_flag else None

    k_ctx = min(top_k_contexts, n_tok)
    top_vals, top_pos = torch.topk(A_alive.T, k=k_ctx, dim=-1)
    top_vals_np = top_vals.numpy()
    top_pos_np = top_pos.numpy()

    tok_prev = collected.tok_prev
    tok_curr = collected.tok_curr
    tok_next = collected.tok_next

    def dec(tid: int) -> str:
        return adapter.decode_token(int(tid)).replace("\n", "\\n")

    unit_records: list[dict[str, Any]] = []
    curr_purs = np.zeros(n_alive, dtype=np.float64)
    next_purs = np.zeros(n_alive, dtype=np.float64)
    eff_currs = np.zeros(n_alive, dtype=np.float64)
    eff_nexts = np.zeros(n_alive, dtype=np.float64)
    intra_coss = np.zeros(n_alive, dtype=np.float64) if H_norm is not None else None
    sv1_fracs = np.zeros(n_alive, dtype=np.float64) if H_norm is not None else None
    n_modes_arr = np.zeros(n_alive, dtype=np.float64) if H_norm is not None else None
    dom_fracs = np.zeros(n_alive, dtype=np.float64) if H_norm is not None else None
    bimodal_hits = 0

    for fi in range(n_alive):
        uid = int(alive_idx[fi].item())
        ps = top_pos_np[fi]
        vs = top_vals_np[fi]

        c_ids = [int(tok_curr[p]) for p in ps]
        n_ids = [int(tok_next[p]) for p in ps]
        cp = Counter(c_ids).most_common(1)[0][1] / len(ps)
        np_ = Counter(n_ids).most_common(1)[0][1] / len(ps)
        ec = _shannon_eff(c_ids)
        en = _shannon_eff(n_ids)
        curr_purs[fi] = cp
        next_purs[fi] = np_
        eff_currs[fi] = ec
        eff_nexts[fi] = en

        hi_v, hi_i = torch.topk(lg_out[fi], min(5, lg_out.shape[1]))
        out_top5 = [{"tok": dec(int(i)), "logit": round(float(v), 2)} for v, i in zip(hi_v, hi_i)]

        snippets = []
        for rank in range(min(card_contexts, len(ps))):
            p = int(ps[rank])
            win_ids, focus = collected.snippet(p, radius=snippet_radius)
            snippets.append({
                "act": round(float(vs[rank]), 3),
                "prev": dec(int(tok_prev[p])),
                "curr": dec(int(tok_curr[p])),
                "next": dec(int(tok_next[p])),
                "tokens": [dec(t) for t in win_ids],
                "focus": focus,
            })

        rec: dict[str, Any] = {
            "unit_id": uid,
            "fire_count": int(fire_counts[uid].item()),
            "fire_rate": round(float(fire_counts[uid].item()) / max(n_tok, 1), 5),
            "max_act": round(float(vs[0]), 4),
            "max_z": round(float(max_z[fi].item()), 3),
            "curr_purity": round(float(cp), 3),
            "next_purity": round(float(np_), 3),
            "eff_curr_toks": round(float(ec), 2),
            "eff_next_toks": round(float(en), 2),
            "out_top5": out_top5,
            "top_contexts": snippets,
        }

        if H_norm is not None and intra_coss is not None and sv1_fracs is not None and n_modes_arr is not None and dom_fracs is not None:
            U = H_norm[ps]
            gram = U @ U.T
            m_ctx = U.shape[0]
            intra = float((gram.sum() - np.trace(gram)) / max(m_ctx * (m_ctx - 1), 1))
            svals = np.linalg.svd(U, compute_uv=False)
            sv1 = float((svals[0] ** 2) / max(float((svals ** 2).sum()), 1e-12))
            nm, df = _greedy_modes(U, thresh=mode_thresh)
            intra_coss[fi] = intra
            sv1_fracs[fi] = sv1
            n_modes_arr[fi] = nm
            dom_fracs[fi] = df
            rec["intra_cos"] = round(intra, 4)
            rec["sv1_frac"] = round(sv1, 4)
            rec["n_modes"] = int(nm)
            rec["dom_mode_frac"] = round(float(df), 3)

        if bflag_arr is not None:
            frac_true = float(bflag_arr[ps].mean())
            is_mix = 0.2 <= frac_true <= 0.8
            if is_mix:
                bimodal_hits += 1
            rec["flag_frac"] = round(frac_true, 3)
            rec["bimodal_mix"] = is_mix

        if paired_idx is not None and paired_cos is not None:
            rec["nearest_other_id"] = int(paired_idx[fi])
            rec["nearest_other_cos"] = round(float(paired_cos[fi]), 4)

        for cname, dvals in contrast_d.items():
            rec[f"cohen_d_{cname}"] = round(float(dvals[fi]), 3)

        unit_records.append(rec)

    summary: dict[str, Any] = {
        "n_total": int(n_feat),
        "n_alive": n_alive,
        "alive_frac": round(n_alive / max(n_feat, 1), 4),
        "max_z_med": round(float(max_z.median().item()), 3),
        "max_z_p90": round(float(torch.quantile(max_z, 0.90).item()), 3),
        "curr_pur_med": round(float(np.median(curr_purs)), 3),
        "curr_pur_gt50_pct": round(float((curr_purs >= 0.5).mean() * 100.0), 1),
        "next_pur_med": round(float(np.median(next_purs)), 3),
        "next_pur_gt50_pct": round(float((next_purs >= 0.5).mean() * 100.0), 1),
        "eff_curr_toks_med": round(float(np.median(eff_currs)), 2),
        "eff_next_toks_med": round(float(np.median(eff_nexts)), 2),
    }

    if intra_coss is not None and sv1_fracs is not None and n_modes_arr is not None and dom_fracs is not None:
        summary["intra_cos_med"] = round(float(np.median(intra_coss)), 4)
        summary["sv1_frac_med"] = round(float(np.median(sv1_fracs)), 4)
        summary["n_modes_med"] = round(float(np.median(n_modes_arr)), 2)
        summary["dom_mode_frac_med"] = round(float(np.median(dom_fracs)), 3)

    if bflag_arr is not None:
        summary["bimodal_mix_pct"] = round(100.0 * bimodal_hits / max(n_alive, 1), 2)

    for cname, dvals in contrast_d.items():
        abs_d = np.abs(dvals)
        summary[f"{cname}_d_gt08"] = int((abs_d > 0.8).sum())
        summary[f"{cname}_d_gt12"] = int((abs_d > 1.2).sum())
        summary[f"{cname}_max_d"] = round(float(abs_d.max()), 3)

    return summary, unit_records
