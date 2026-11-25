"""Local file-based experiment run store with an auto-synced SQLite index.

Default location: `~/.local/share/interptoolkit/runs` (respecting `$XDG_DATA_HOME`
and overridable via `$INTERPTOOLKIT_RUNS` or an explicit `runs_dir` argument).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


def default_runs_dir() -> Path:
    """Resolve the default local runs directory."""
    env = os.environ.get("INTERPTOOLKIT_RUNS")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "interptoolkit" / "runs"


def _slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip()).strip("-")
    return s or "run"


def _git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        return out or None
    except Exception:
        return None


VALID_LABEL_STATUSES: frozenset[str] = frozenset(
    {"auto", "hypothesis", "verified", "polysemantic", "noise"}
)


class RunStore:
    """Reads, indexes, and queries local experiment runs stored on disk."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root).expanduser() if root is not None else default_runs_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "index.sqlite"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    study TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    model TEXT NOT NULL,
                    architecture TEXT NOT NULL,
                    site TEXT NOT NULL,
                    basis TEXT NOT NULL,
                    basis_kind TEXT NOT NULL,
                    l0 INTEGER,
                    tags_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    has_curves INTEGER NOT NULL DEFAULT 0,
                    has_matrices INTEGER NOT NULL DEFAULT 0,
                    has_sky INTEGER NOT NULL DEFAULT 0,
                    has_directions INTEGER NOT NULL DEFAULT 0,
                    n_units INTEGER NOT NULL DEFAULT 0,
                    n_labeled INTEGER NOT NULL DEFAULT 0,
                    mtime REAL NOT NULL DEFAULT 0,
                    PRIMARY KEY (study, run_id)
                )
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(runs)").fetchall()}
            if "n_labeled" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN n_labeled INTEGER NOT NULL DEFAULT 0")
            if "has_sky" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN has_sky INTEGER NOT NULL DEFAULT 0")
            if "has_directions" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN has_directions INTEGER NOT NULL DEFAULT 0")

    def run_dir(self, study: str, run_id: str) -> Path:
        return self.root / _slug(study) / _slug(run_id)

    def _index_one(self, conn: sqlite3.Connection, rdir: Path) -> bool:
        meta_path = rdir / "meta.json"
        if not meta_path.exists():
            return False
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            return False

        summary_path = rdir / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        curves_path = rdir / "curves.json"
        matrices_path = rdir / "matrices.json"
        units_path = rdir / "units.jsonl"
        labels_path = rdir / "labels.json"
        sky_layout_path = rdir / "artifacts" / "sky" / "layout.json"
        dirs_path = rdir / "artifacts" / "directions.npz"

        n_units = 0
        if units_path.exists():
            with units_path.open("rb") as f:
                n_units = sum(1 for _ in f)

        n_labeled = 0
        if labels_path.exists():
            try:
                labels_obj = json.loads(labels_path.read_text())
                if isinstance(labels_obj, dict):
                    n_labeled = sum(1 for v in labels_obj.values() if isinstance(v, dict) and v.get("label"))
            except Exception:
                n_labeled = 0

        mtime = max(
            p.stat().st_mtime
            for p in (meta_path, summary_path, curves_path, matrices_path, units_path, labels_path, sky_layout_path, dirs_path)
            if p.exists()
        )

        study = str(meta.get("study", rdir.parent.name))
        run_id = str(meta.get("run_id", rdir.name))
        conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                study, run_id, name, created_at, model, architecture, site,
                basis, basis_kind, l0, tags_json, summary_json,
                has_curves, has_matrices, has_sky, has_directions, n_units, n_labeled, mtime
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                study,
                run_id,
                str(meta.get("name", run_id)),
                str(meta.get("created_at", "")),
                str(meta.get("model", "")),
                str(meta.get("architecture", "")),
                str(meta.get("site", "")),
                str(meta.get("basis", "")),
                str(meta.get("basis_kind", "")),
                meta.get("l0"),
                json.dumps(meta.get("tags", [])),
                json.dumps(summary),
                int(curves_path.exists()),
                int(matrices_path.exists()),
                int(sky_layout_path.exists()),
                int(dirs_path.exists()),
                n_units,
                n_labeled,
                mtime,
            ),
        )
        return True

    def sync(self) -> int:
        """Scan `self.root` and rebuild/refresh the SQLite index from disk."""
        indexed = 0
        seen: set[tuple[str, str]] = set()
        with self._connect() as conn:
            for meta_path in sorted(self.root.glob("*/*/meta.json")):
                rdir = meta_path.parent
                if self._index_one(conn, rdir):
                    meta = json.loads(meta_path.read_text())
                    seen.add((str(meta.get("study", rdir.parent.name)), str(meta.get("run_id", rdir.name))))
                    indexed += 1
            # Prune deleted runs
            rows = conn.execute("SELECT study, run_id FROM runs").fetchall()
            for r in rows:
                if (r["study"], r["run_id"]) not in seen:
                    conn.execute("DELETE FROM runs WHERE study = ? AND run_id = ?", (r["study"], r["run_id"]))
        return indexed

    def index_run_dir(self, rdir: Path) -> None:
        with self._connect() as conn:
            self._index_one(conn, rdir)

    def list_studies(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT study, COUNT(*) AS n_runs, MAX(created_at) AS latest
                FROM runs
                GROUP BY study
                ORDER BY latest DESC, study ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def list_runs(
        self,
        *,
        study: str | None = None,
        basis_kind: str | None = None,
        model: str | None = None,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if study:
            clauses.append("study = ?")
            params.append(study)
        if basis_kind:
            clauses.append("basis_kind = ?")
            params.append(basis_kind)
        if model:
            clauses.append("model = ?")
            params.append(model)
        if q:
            clauses.append("(name LIKE ? OR model LIKE ? OR basis LIKE ? OR site LIKE ? OR tags_json LIKE ?)")
            like = f"%{q}%"
            params.extend([like, like, like, like, like])

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM runs {where} ORDER BY created_at DESC, study ASC, run_id ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        out = []
        for r in rows:
            d = dict(r)
            d["tags"] = json.loads(d.pop("tags_json"))
            d["summary"] = json.loads(d.pop("summary_json"))
            d["has_curves"] = bool(d["has_curves"])
            d["has_matrices"] = bool(d["has_matrices"])
            d["has_sky"] = bool(d["has_sky"])
            d["has_directions"] = bool(d["has_directions"])
            out.append(d)
        return out

    def get_labels(self, study: str, run_id: str) -> dict[str, dict[str, Any]]:
        """Read per-unit labels from `labels.json` for a run."""
        labels_path = self.run_dir(study, run_id) / "labels.json"
        if not labels_path.exists():
            return {}
        data = json.loads(labels_path.read_text())
        return data if isinstance(data, dict) else {}

    def set_unit_labels(
        self,
        study: str,
        run_id: str,
        updates: Sequence[dict[str, Any]],
        *,
        default_source: str = "human",
    ) -> dict[str, dict[str, Any]]:
        """Create or update labels for one or more units in `labels.json`.

        Each item in `updates` should have `unit_id` and `label`, and may include
        `notes`, `status` (one of auto/hypothesis/verified/polysemantic/noise),
        `tags` (list[str]), and `source`. Passing an empty `label` deletes the entry.
        """
        rdir = self.run_dir(study, run_id)
        if not (rdir / "meta.json").exists():
            raise FileNotFoundError(f"Run not found: {study}/{run_id}")

        labels = self.get_labels(study, run_id)
        now = datetime.now(timezone.utc).isoformat()

        for item in updates:
            uid = str(int(item["unit_id"]))
            label_text = str(item.get("label", "")).strip()
            if not label_text:
                labels.pop(uid, None)
                continue
            status = str(item.get("status", "auto" if default_source != "human" else "verified")).strip().lower()
            if status not in VALID_LABEL_STATUSES:
                raise ValueError(f"Invalid label status {status!r}; expected one of {sorted(VALID_LABEL_STATUSES)}")
            raw_tags = item.get("tags", [])
            if isinstance(raw_tags, str):
                tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
            else:
                tags = [str(t).strip() for t in raw_tags if str(t).strip()]
            labels[uid] = {
                "unit_id": int(uid),
                "label": label_text,
                "notes": str(item.get("notes", "")).strip(),
                "status": status,
                "tags": tags,
                "source": str(item.get("source") or default_source),
                "updated_at": now,
            }

        labels_path = rdir / "labels.json"
        tmp_path = rdir / "labels.json.tmp"
        tmp_path.write_text(json.dumps(labels, indent=2, sort_keys=True))
        tmp_path.replace(labels_path)
        self.index_run_dir(rdir)
        return labels

    def export_feature_sky_labels(
        self,
        study: str,
        run_id: str,
        *,
        out_path: str | Path | None = None,
    ) -> dict[str, str]:
        """Export labels as a flat `{unit_id: label}` mapping compatible with feature-sky."""
        labels = self.get_labels(study, run_id)
        flat = {
            str(uid): str(entry["label"])
            for uid, entry in sorted(labels.items(), key=lambda kv: int(kv[0]))
            if isinstance(entry, dict) and entry.get("label")
        }
        if out_path is not None:
            p = Path(out_path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(flat, indent=2))
        return flat

    def get_run(self, study: str, run_id: str) -> dict[str, Any]:
        rdir = self.run_dir(study, run_id)
        meta_path = rdir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Run not found: {study}/{run_id}")
        meta = json.loads(meta_path.read_text())
        summary = json.loads((rdir / "summary.json").read_text()) if (rdir / "summary.json").exists() else {}
        curves = json.loads((rdir / "curves.json").read_text()) if (rdir / "curves.json").exists() else {}
        matrices = json.loads((rdir / "matrices.json").read_text()) if (rdir / "matrices.json").exists() else {}
        labels = self.get_labels(study, run_id)
        units_path = rdir / "units.jsonl"
        n_units = sum(1 for _ in units_path.open("rb")) if units_path.exists() else 0
        return {
            "meta": meta,
            "summary": summary,
            "curves": curves,
            "matrices": matrices,
            "n_units": n_units,
            "n_labeled": len(labels),
            "has_sky": (rdir / "artifacts" / "sky" / "layout.json").exists(),
            "has_directions": (rdir / "artifacts" / "directions.npz").exists(),
        }

    def get_units(
        self,
        study: str,
        run_id: str,
        *,
        sort_by: str | None = None,
        descending: bool = True,
        limit: int | None = None,
        q: str | None = None,
        labeled: bool | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        units_path = self.run_dir(study, run_id) / "units.jsonl"
        if not units_path.exists():
            return []
        labels = self.get_labels(study, run_id)
        units: list[dict[str, Any]] = []
        ql = q.lower() if q else None
        status_l = status.lower() if status else None

        with units_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                lbl = labels.get(str(rec.get("unit_id", "")))
                if lbl:
                    rec["label"] = lbl.get("label", "")
                    rec["label_status"] = lbl.get("status", "")
                    rec["label_notes"] = lbl.get("notes", "")
                    rec["label_tags"] = lbl.get("tags", [])
                    rec["label_source"] = lbl.get("source", "")
                    rec["label_updated_at"] = lbl.get("updated_at", "")
                else:
                    rec["label"] = ""
                    rec["label_status"] = "unlabeled"
                    rec["label_notes"] = ""
                    rec["label_tags"] = []
                    rec["label_source"] = ""

                is_labeled = bool(rec["label"])
                if labeled is True and not is_labeled:
                    continue
                if labeled is False and is_labeled:
                    continue
                if status_l and rec["label_status"].lower() != status_l:
                    continue

                if ql:
                    hay = (
                        f"#{rec.get('unit_id', '')} {rec['label']} {rec['label_notes']} "
                        + " ".join(rec["label_tags"])
                        + " "
                        + " ".join(t.get("tok", "") for t in rec.get("out_top5", []))
                        + " "
                        + " ".join(c.get("curr", "") + " " + c.get("next", "") for c in rec.get("top_contexts", []))
                    ).lower()
                    if ql not in hay:
                        continue
                units.append(rec)

        if sort_by:
            def _key(u: dict[str, Any]):
                v = u.get(sort_by)
                if isinstance(v, (int, float)):
                    return (0, float(v))
                return (1, 0.0)
            units.sort(key=_key, reverse=descending)

        if limit is not None and limit > 0:
            units = units[:limit]
        return units

    def get_unit(self, study: str, run_id: str, unit_id: int) -> dict[str, Any]:
        """Return a single unit record (with merged label) by unit_id."""
        for u in self.get_units(study, run_id):
            if int(u.get("unit_id", -1)) == int(unit_id):
                return u
        raise KeyError(f"Unit #{unit_id} not found in {study}/{run_id}")

    def diff_runs(self, ref_a: tuple[str, str], ref_b: tuple[str, str]) -> dict[str, Any]:
        run_a = self.get_run(*ref_a)
        run_b = self.get_run(*ref_b)
        sa, sb = run_a["summary"], run_b["summary"]

        keys = sorted(set(sa.keys()) | set(sb.keys()))
        deltas = []
        for k in keys:
            va, vb = sa.get(k), sb.get(k)
            if isinstance(va, (int, float)) or isinstance(vb, (int, float)):
                delta = round(float(vb) - float(va), 4) if (isinstance(va, (int, float)) and isinstance(vb, (int, float))) else None
                deltas.append({"metric": k, "a": va, "b": vb, "delta": delta})

        ua = self.get_units(*ref_a)
        ub = self.get_units(*ref_b)
        dist_metrics = ("max_z", "curr_purity", "next_purity", "intra_cos", "sv1_frac", "eff_curr_toks")
        distributions: dict[str, dict[str, list[float]]] = {}
        for m in dist_metrics:
            vals_a = [float(u[m]) for u in ua if isinstance(u.get(m), (int, float))]
            vals_b = [float(u[m]) for u in ub if isinstance(u.get(m), (int, float))]
            if vals_a or vals_b:
                distributions[m] = {"a": vals_a, "b": vals_b}

        return {
            "a": {"meta": run_a["meta"], "n_units": run_a["n_units"]},
            "b": {"meta": run_b["meta"], "n_units": run_b["n_units"]},
            "deltas": deltas,
            "distributions": distributions,
        }


class Run:
    """Context manager for logging one interpretability experiment run to disk."""

    def __init__(
        self,
        study: str,
        name: str,
        *,
        run_id: str | None = None,
        model: str = "",
        architecture: str = "",
        site: str = "",
        basis: str = "",
        basis_kind: str = "",
        l0: int | None = None,
        tags: Sequence[str] = (),
        notes: str = "",
        config: dict[str, Any] | None = None,
        runs_dir: str | Path | None = None,
    ) -> None:
        self.store = RunStore(runs_dir)
        self.study = _slug(study)
        self.name = name
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = _slug(run_id) if run_id else f"{ts}-{_slug(name)}"
        self.dir = self.store.run_dir(self.study, self.run_id)
        self.dir.mkdir(parents=True, exist_ok=True)

        self.meta: dict[str, Any] = {
            "study": self.study,
            "run_id": self.run_id,
            "name": self.name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "architecture": architecture,
            "site": site,
            "basis": basis,
            "basis_kind": basis_kind,
            "l0": l0,
            "tags": list(tags),
            "notes": notes,
            "config": config or {},
            "git_commit": _git_commit(),
        }
        self._summary: dict[str, Any] = {}
        self._curves: dict[str, list[dict[str, Any]]] = {}
        self._matrices: dict[str, dict[str, Any]] = {}
        self._units_written = False
        self._flush_meta()

    def _flush_meta(self) -> None:
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))

    def log_summary(self, metrics: dict[str, Any]) -> None:
        self._summary.update(metrics)
        (self.dir / "summary.json").write_text(json.dumps(self._summary, indent=2))

    def log_curve(self, name: str, points: Sequence[dict[str, Any]]) -> None:
        self._curves[name] = list(points)
        (self.dir / "curves.json").write_text(json.dumps(self._curves, indent=2))

    def log_matrix(
        self,
        name: str,
        rows: Sequence[str],
        cols: Sequence[str],
        values: Sequence[Sequence[float]],
    ) -> None:
        self._matrices[name] = {
            "rows": list(rows),
            "cols": list(cols),
            "values": [list(r) for r in values],
        }
        (self.dir / "matrices.json").write_text(json.dumps(self._matrices, indent=2))

    def log_directions(self, directions: Any, *, layer: int | None = None) -> Path:
        """Save unit-normalized basis directions (float16) to `artifacts/directions.npz`."""
        import numpy as np

        if hasattr(directions, "detach"):
            arr = directions.detach().float().cpu().numpy()
        else:
            arr = np.asarray(directions, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        unit = (arr / np.maximum(norms, 1e-12)).astype(np.float16)

        if layer is None:
            m = re.match(r"^L(\d+)", str(self.meta.get("site", "")))
            layer = int(m.group(1)) if m else 0

        art_dir = self.dir / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        path = art_dir / "directions.npz"
        np.savez_compressed(path, directions=unit, layer=np.int64(layer))
        return path

    def log_units(
        self,
        unit_records: Sequence[dict[str, Any]],
        *,
        directions: Any | None = None,
        layer: int | None = None,
    ) -> None:
        units_path = self.dir / "units.jsonl"
        with units_path.open("w", encoding="utf-8") as f:
            for rec in unit_records:
                f.write(json.dumps(rec) + "\n")
        self._units_written = True
        if directions is not None:
            self.log_directions(directions, layer=layer)

    def save_json_artifact(self, filename: str, data: Any) -> Path:
        art_dir = self.dir / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        path = art_dir / filename
        path.write_text(json.dumps(data, indent=2))
        return path

    def finish(self) -> None:
        self._flush_meta()
        if self._summary:
            (self.dir / "summary.json").write_text(json.dumps(self._summary, indent=2))
        if self._curves:
            (self.dir / "curves.json").write_text(json.dumps(self._curves, indent=2))
        if self._matrices:
            (self.dir / "matrices.json").write_text(json.dumps(self._matrices, indent=2))
        self.store.index_run_dir(self.dir)

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish()
