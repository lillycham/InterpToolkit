"""Feature Sky integration: locate viewer assets, export 3-D star layouts, and overlay live labels.

Works for both SAE features (`SAEBasis`) and native MLP neurons (`NeuronBasis`),
as well as loop steps of looped transformers. Uses `umap-learn` when installed
(chained across layers, matching `feature-sky/export/layout.py`) and falls back
to a fast 3-D SVD/PCA projection otherwise.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .store import Run, RunStore


def default_feature_sky_web() -> Path | None:
    """Resolve the `feature-sky/web` directory from env (set by Nix flake) or local fallback."""
    env = os.environ.get("INTERPTOOLKIT_FEATURE_SKY_WEB")
    if env:
        p = Path(env).expanduser()
        if (p / "index.html").exists():
            return p
    fallback = Path.home() / "devel" / "feature-sky" / "web"
    if (fallback / "index.html").exists():
        return fallback
    return None


def _normalise_3d(pos: np.ndarray) -> np.ndarray:
    """Centre and scale so 95% of stars sit within radius 1 (matching feature-sky)."""
    pos = pos - np.median(pos, axis=0)
    scale = float(np.percentile(np.linalg.norm(pos, axis=1), 95))
    return pos / max(scale, 1e-8)


def _pca_3d(dirs: np.ndarray) -> np.ndarray:
    x = dirs - dirs.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    k = min(3, vt.shape[0])
    proj = x @ vt[:k].T
    if k < 3:
        proj = np.pad(proj, ((0, 0), (0, 3 - k)))
    return proj.astype(np.float32)


def _embed_3d(
    dirs: np.ndarray,
    *,
    layer_idx: int,
    slot: int,
    prev_dirs: np.ndarray | None,
    prev_raw: np.ndarray | None,
    use_umap: bool,
) -> np.ndarray:
    if use_umap and dirs.shape[0] >= 8:
        try:
            import umap  # type: ignore[import-not-found]

            if prev_dirs is None or prev_dirs.shape[1] != dirs.shape[1]:
                init: Any = "spectral"
            else:
                nearest = (dirs @ prev_dirs.T).argmax(1)
                init = prev_raw[nearest] + np.random.default_rng(layer_idx).normal(0, 0.05, (len(dirs), 3))
            reducer = umap.UMAP(
                n_components=3,
                n_neighbors=min(15, max(2, dirs.shape[0] - 1)),
                min_dist=0.15,
                metric="cosine",
                init=init,
                random_state=layer_idx,
                n_epochs=300 if slot else 500,
            )
            return np.asarray(reducer.fit_transform(dirs), dtype=np.float32)
        except ImportError:
            pass
    return _pca_3d(dirs)


def _format_unit_examples(unit_records: Sequence[dict[str, Any]], n_total: int, max_examples: int = 4):
    """Convert InterpToolkit unit records into feature-sky's (rate, peak, examples) arrays."""
    rate = [0.0] * n_total
    peak = [0.0] * n_total
    examples: list[list[list[Any]]] = [[] for _ in range(n_total)]

    for rec in unit_records:
        uid = int(rec["unit_id"])
        if not (0 <= uid < n_total):
            continue
        rate[uid] = round(float(rec.get("fire_rate", 0.0)), 6)
        peak[uid] = round(float(rec.get("max_act", 0.0)), 3)
        ex_list = []
        for c in (rec.get("top_contexts") or [])[:max_examples]:
            toks = c.get("tokens") or []
            focus = int(c.get("focus", 0))
            left = "".join(toks[:focus])[-60:]
            tok = toks[focus] if 0 <= focus < len(toks) else str(c.get("curr", ""))
            right = "".join(toks[focus + 1:])[:30]
            ex_list.append([round(float(c.get("act", 0.0)), 2), left, tok, right])
        examples[uid] = ex_list
    return rate, peak, examples


def _mutual_cosine_threads(unit_dirs_list: Sequence[np.ndarray], *, min_cos: float = 0.5) -> list[list[list[Any]]]:
    """Compute mutual nearest-neighbor cosine threads between adjacent layer planes."""
    if len(unit_dirs_list) < 2:
        return []
    threads: list[list[list[Any]]] = []
    for l in range(len(unit_dirs_list) - 1):
        a = unit_dirs_list[l]
        b = unit_dirs_list[l + 1]
        if a.shape[1] != b.shape[1]:
            threads.append([])
            continue
        sim = a @ b.T  # (Ma, Mb)
        a_to_b = sim.argmax(axis=1)
        b_to_a = sim.argmax(axis=0)
        rows: list[list[Any]] = []
        for i, j in enumerate(a_to_b.tolist()):
            if b_to_a[j] == i:
                c = float(sim[i, j])
                if c >= min_cos:
                    rc = round(c, 4)
                    rows.append([i, j, rc, rc])
        threads.append(rows)
    return threads


def export_sky_layout(
    run_or_dir: Run | str | Path,
    layers: Sequence[dict[str, Any]],
    *,
    model_name: str = "",
    sae_summary: str = "",
    use_umap: bool = True,
    max_examples: int = 4,
    out_dir_override: Path | None = None,
) -> Path:
    """Export Feature Sky `layout.json`, `features_L*.json`, `threads.json`, and `traces.json`.

    Each item in `layers` should contain:
      - `layer`: int (layer or loop index)
      - `directions`: torch.Tensor or np.ndarray of shape (N_features, d_model)
      - optional `units`: list[dict] from `eval_basis_units` (populates rates, peaks, and contexts)
      - optional `labels`: dict[str, str]
      - optional `source_run`: `{"study": ..., "run_id": ...}` (used for per-layer live label overlay)
    """
    if isinstance(run_or_dir, Run):
        run_dir = run_or_dir.dir
        model_name = model_name or run_or_dir.meta.get("model", run_or_dir.name)
        sae_summary = sae_summary or f"{run_or_dir.meta.get('basis', '')} ({run_or_dir.meta.get('basis_kind', '')})"
    else:
        run_dir = Path(run_or_dir).expanduser()

    out_dir = out_dir_override if out_dir_override is not None else (run_dir / "artifacts" / "sky")
    out_dir.mkdir(parents=True, exist_ok=True)

    layer_indices: list[int] = []
    layers_out: list[dict[str, Any]] = []
    unit_dirs_list: list[np.ndarray] = []
    prev_dirs: np.ndarray | None = None
    prev_raw: np.ndarray | None = None

    for slot, spec in enumerate(layers):
        l_idx = int(spec["layer"])
        layer_indices.append(l_idx)
        raw_dirs = spec["directions"]
        if isinstance(raw_dirs, torch.Tensor):
            d = raw_dirs.detach().float().cpu().numpy()
        else:
            d = np.asarray(raw_dirs, dtype=np.float32)
        norms = np.linalg.norm(d, axis=1, keepdims=True)
        unit_dirs = d / np.maximum(norms, 1e-12)
        unit_dirs_list.append(unit_dirs)

        raw = _embed_3d(
            unit_dirs,
            layer_idx=l_idx,
            slot=slot,
            prev_dirs=prev_dirs,
            prev_raw=prev_raw,
            use_umap=use_umap,
        )
        prev_dirs, prev_raw = unit_dirs, raw
        pos = _normalise_3d(raw)

        n_feat = int(unit_dirs.shape[0])
        if "units" in spec and spec["units"] is not None:
            rate, peak, feat_examples = _format_unit_examples(spec["units"], n_feat, max_examples=max_examples)
        else:
            rate = [float(x) for x in spec.get("rate", [0.0] * n_feat)]
            peak = [float(x) for x in spec.get("peak", [0.0] * n_feat)]
            feat_examples = [[] for _ in range(n_feat)]

        labels = {str(k): str(v) for k, v in (spec.get("labels") or {}).items()}
        entry: dict[str, Any] = {
            "layer": l_idx,
            "pos": [round(float(v), 4) for v in pos.ravel()],
            "rate": rate,
            "peak": peak,
            "labels": labels,
        }
        if spec.get("source_run"):
            entry["source_run"] = spec["source_run"]
        layers_out.append(entry)
        (out_dir / f"features_L{l_idx}.json").write_text(
            json.dumps(feat_examples, ensure_ascii=False, separators=(",", ":"))
        )

    layout_path = out_dir / "layout.json"
    layout_path.write_text(
        json.dumps(
            {
                "model": model_name or "model",
                "sae_summary": sae_summary or f"{len(layer_indices)} layer(s)",
                "layer_indices": layer_indices,
                "layers": layers_out,
            },
            separators=(",", ":"),
        )
    )

    # Feature Sky expects top-level JSON arrays for traces.json and threads.json
    if not (out_dir / "traces.json").exists():
        (out_dir / "traces.json").write_text("[]")
    threads = _mutual_cosine_threads(unit_dirs_list)
    (out_dir / "threads.json").write_text(json.dumps(threads, separators=(",", ":")))

    if isinstance(run_or_dir, Run) and out_dir_override is None:
        run_or_dir.store.index_run_dir(run_or_dir.dir)

    return out_dir


def _load_run_directions(store: RunStore, study: str, run_id: str) -> tuple[np.ndarray, int]:
    rdir = store.run_dir(study, run_id)
    dpath = rdir / "artifacts" / "directions.npz"
    if not dpath.exists():
        raise FileNotFoundError(
            f"Run {study}/{run_id} has no artifacts/directions.npz. "
            "Pass directions=basis.directions() to run.log_units() to enable on-demand Feature Sky."
        )
    data = np.load(dpath)
    dirs = data["directions"].astype(np.float32)
    if "layer" in data.files:
        layer = int(data["layer"])
    else:
        meta = json.loads((rdir / "meta.json").read_text())
        m = re.match(r"^L(\d+)", str(meta.get("site", "")))
        layer = int(m.group(1)) if m else 0
    return dirs, layer


def build_run_sky(store: RunStore, study: str, run_id: str, *, use_umap: bool = True) -> Path:
    """Build and cache `artifacts/sky/` on demand from a run's `directions.npz` and `units.jsonl`."""
    run = store.get_run(study, run_id)
    meta = run["meta"]
    dirs, layer = _load_run_directions(store, study, run_id)
    units = store.get_units(study, run_id)
    rdir = store.run_dir(study, run_id)
    out = export_sky_layout(
        rdir,
        [{"layer": layer, "directions": dirs, "units": units, "source_run": {"study": study, "run_id": run_id}}],
        model_name=meta.get("model") or meta.get("name", run_id),
        sae_summary=f"{meta.get('basis', '')} ({meta.get('basis_kind', '')})",
        use_umap=use_umap,
    )
    store.index_run_dir(rdir)
    return out


def build_multi_run_sky(
    store: RunStore,
    run_refs: Sequence[tuple[str, str]],
    *,
    use_umap: bool = True,
) -> tuple[str, Path]:
    """Assemble multiple runs (each with `directions.npz`) into one multi-layer Feature Sky galaxy."""
    if not run_refs:
        raise ValueError("Need at least one run to build a multi-run Feature Sky")

    key_str = "|".join(f"{s}/{r}" for s, r in run_refs)
    view_id = hashlib.sha1(key_str.encode("utf-8")).hexdigest()[:12]
    out_dir = store.root / "_sky_views" / view_id

    specs: list[dict[str, Any]] = []
    models: set[str] = set()
    used_layers: set[int] = set()

    for idx, (study, run_id) in enumerate(run_refs):
        run = store.get_run(study, run_id)
        meta = run["meta"]
        models.add(meta.get("model") or meta.get("name", run_id))
        dirs, layer = _load_run_directions(store, study, run_id)
        # Ensure unique layer indices across planes so features_L{l}.json never collides
        while layer in used_layers:
            layer = max(used_layers) + 1
        used_layers.add(layer)
        units = store.get_units(study, run_id)
        specs.append({
            "layer": layer,
            "directions": dirs,
            "units": units,
            "source_run": {"study": study, "run_id": run_id},
        })

    model_label = next(iter(models)) if len(models) == 1 else f"{len(run_refs)} runs"
    summary = f"{len(specs)}× multi-run galaxy"
    export_sky_layout(
        out_dir,
        specs,
        model_name=model_label,
        sae_summary=summary,
        use_umap=use_umap,
        out_dir_override=out_dir,
    )
    return view_id, out_dir


def merge_sky_layout_labels(
    layout: dict[str, Any],
    live_labels: dict[str, dict[str, Any]] | None = None,
    *,
    store: RunStore | None = None,
    interptoolkit_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Overlay live `RunStore` labels onto a Feature Sky `layout.json` dict."""
    merged = dict(layout)
    if interptoolkit_meta:
        merged["interptoolkit"] = interptoolkit_meta

    new_layers = []
    for layer_obj in layout.get("layers", []):
        lo = dict(layer_obj)
        lbls = dict(lo.get("labels") or {})

        src = lo.get("source_run")
        layer_live = live_labels
        if store is not None and isinstance(src, dict) and src.get("study") and src.get("run_id"):
            layer_live = store.get_labels(str(src["study"]), str(src["run_id"]))

        if layer_live:
            for uid, entry in layer_live.items():
                if isinstance(entry, dict) and entry.get("label"):
                    lbls[str(uid)] = str(entry["label"])

        lo["labels"] = lbls
        new_layers.append(lo)
    merged["layers"] = new_layers
    return merged
