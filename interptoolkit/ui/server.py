"""Stdlib HTTP server for the InterpToolkit experiment viewer."""
from __future__ import annotations

import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..sky import build_multi_run_sky, build_run_sky, default_feature_sky_web, merge_sky_layout_labels
from ..store import RunStore

PAGE_PATH = Path(__file__).with_name("page.html")


def make_handler(store: RunStore, *, sky_web_dir: Path | None = None):
    resolved_sky_web = sky_web_dir if sky_web_dir is not None else default_feature_sky_web()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status=status)

        def _send_html(self, html: bytes) -> None:
            self._send_bytes(html, "text/html; charset=utf-8", status=HTTPStatus.OK)

        def _serve_sky_assets(self, sky_dir: Path, sub: list[str], *, live_labels=None, back_url: str = "/") -> bool:
            if not sub or sub == ["index.html"]:
                self._send_html((resolved_sky_web / "index.html").read_bytes())
                return True

            if sub == ["main.js"]:
                self._send_bytes((resolved_sky_web / "main.js").read_bytes(), "application/javascript; charset=utf-8")
                return True

            if len(sub) == 2 and sub[0] == "data":
                fname = sub[1]
                if "/" in fname or "\\" in fname or ".." in fname:
                    self._send_json({"error": "Invalid filename"}, status=400)
                    return True
                fpath = sky_dir / fname
                if fname == "layout.json" and fpath.exists():
                    layout = json.loads(fpath.read_text())
                    merged = merge_sky_layout_labels(
                        layout,
                        live_labels,
                        store=store,
                        interptoolkit_meta={"back_url": back_url, "label_endpoint": "labels"},
                    )
                    self._send_json(merged)
                    return True
                if fpath.exists() and fpath.is_file():
                    self._send_bytes(fpath.read_bytes(), "application/json; charset=utf-8")
                    return True
                if fname in ("traces.json", "threads.json"):
                    self._send_json([])
                    return True
            return False

        def _handle_sky(self, path: str) -> bool:
            if not (path.startswith("/sky/") or path.startswith("/sky-multi/")):
                return False
            if resolved_sky_web is None or not (resolved_sky_web / "index.html").exists():
                self._send_json({"error": "Feature Sky web assets not configured"}, status=404)
                return True

            if path.startswith("/sky-multi/"):
                rest = path[len("/sky-multi/"):]
                parts = [urllib.parse.unquote(p) for p in rest.split("/") if p]
                if not parts:
                    self._send_json({"error": "Expected /sky-multi/<view_id>/"}, status=400)
                    return True
                view_id = parts[0]
                if len(parts) == 1 and not path.endswith("/"):
                    self.send_response(HTTPStatus.FOUND)
                    self.send_header("Location", path + "/")
                    self.end_headers()
                    return True
                sky_dir = store.root / "_sky_views" / view_id
                if self._serve_sky_assets(sky_dir, parts[1:], back_url="/"):
                    return True
                self._send_json({"error": f"Not found: {path}"}, status=404)
                return True

            rest = path[len("/sky/"):]
            parts = [urllib.parse.unquote(p) for p in rest.split("/") if p]
            if len(parts) < 2:
                self._send_json({"error": "Expected /sky/<study>/<run_id>/"}, status=400)
                return True

            study, run_id = parts[0], parts[1]
            if len(parts) == 2 and not path.endswith("/"):
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", path + "/")
                self.end_headers()
                return True

            sky_dir = store.run_dir(study, run_id) / "artifacts" / "sky"
            if self._serve_sky_assets(sky_dir, parts[2:], live_labels=store.get_labels(study, run_id), back_url="/"):
                return True

            self._send_json({"error": f"Not found: {path}"}, status=404)
            return True

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if self._handle_sky(path):
                    return

                if path == "/" or path == "/index.html":
                    self._send_html(PAGE_PATH.read_bytes())
                    return

                if path == "/api/info":
                    self._send_json({
                        "runs_dir": str(store.root),
                        "has_feature_sky": resolved_sky_web is not None,
                    })
                    return

                if path == "/api/sync":
                    n = store.sync()
                    self._send_json({"indexed": n})
                    return

                if path == "/api/studies":
                    if qs.get("sync", ["0"])[0] == "1":
                        store.sync()
                    self._send_json({"studies": store.list_studies()})
                    return

                if path == "/api/runs":
                    if qs.get("sync", ["0"])[0] == "1":
                        store.sync()
                    runs = store.list_runs(
                        study=qs.get("study", [None])[0] or None,
                        basis_kind=qs.get("basis_kind", [None])[0] or None,
                        model=qs.get("model", [None])[0] or None,
                        q=qs.get("q", [None])[0] or None,
                    )
                    self._send_json({"runs": runs})
                    return

                if path == "/api/diff":
                    a = qs.get("a", [""])[0]
                    b = qs.get("b", [""])[0]
                    if "/" not in a or "/" not in b:
                        self._send_json({"error": "Expected a=study/run_id&b=study/run_id"}, status=400)
                        return
                    sa, ra = a.split("/", 1)
                    sb, rb = b.split("/", 1)
                    self._send_json(store.diff_runs((sa, ra), (sb, rb)))
                    return

                if path.startswith("/api/run/"):
                    rest = path[len("/api/run/"):]
                    parts = [urllib.parse.unquote(p) for p in rest.split("/") if p]
                    if len(parts) == 2:
                        self._send_json(store.get_run(parts[0], parts[1]))
                        return
                    if len(parts) == 3 and parts[2] == "units":
                        limit_str = qs.get("limit", [None])[0]
                        labeled_param = qs.get("labeled", [None])[0]
                        labeled = None
                        if labeled_param == "1":
                            labeled = True
                        elif labeled_param == "0":
                            labeled = False
                        units = store.get_units(
                            parts[0],
                            parts[1],
                            sort_by=qs.get("sort", [None])[0] or None,
                            descending=qs.get("desc", ["1"])[0] != "0",
                            limit=int(limit_str) if limit_str else None,
                            q=qs.get("q", [None])[0] or None,
                            labeled=labeled,
                            status=qs.get("status", [None])[0] or None,
                        )
                        self._send_json({"units": units})
                        return
                    if len(parts) == 3 and parts[2] == "labels.feature-sky.json":
                        self._send_json(store.export_feature_sky_labels(parts[0], parts[1]))
                        return

                self._send_json({"error": f"Not found: {path}"}, status=404)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))

                if path.startswith("/api/run/"):
                    rest = path[len("/api/run/"):]
                    parts = [urllib.parse.unquote(p) for p in rest.split("/") if p]
                    if len(parts) == 3 and parts[2] == "labels":
                        updates = body["labels"] if isinstance(body.get("labels"), list) else [body]
                        source = str(body.get("source", "human"))
                        labels = store.set_unit_labels(parts[0], parts[1], updates, default_source=source)
                        self._send_json({"n_labeled": len(labels), "labels": labels})
                        return
                    if len(parts) == 4 and parts[2] == "sky" and parts[3] == "build":
                        use_umap = bool(body.get("use_umap", True))
                        build_run_sky(store, parts[0], parts[1], use_umap=use_umap)
                        layout = json.loads((store.run_dir(parts[0], parts[1]) / "artifacts" / "sky" / "layout.json").read_text())
                        layer = layout["layer_indices"][0] if layout.get("layer_indices") else 0
                        self._send_json({"url": f"/sky/{parts[0]}/{parts[1]}/", "layer": layer})
                        return

                if path == "/api/sky/multi":
                    refs = []
                    for item in body.get("runs", []):
                        if isinstance(item, str) and "/" in item:
                            s, r = item.split("/", 1)
                            refs.append((s, r))
                    use_umap = bool(body.get("use_umap", True))
                    view_id, _ = build_multi_run_sky(store, refs, use_umap=use_umap)
                    self._send_json({"view_id": view_id, "url": f"/sky-multi/{view_id}/"})
                    return

                if path.startswith("/sky/"):
                    rest = path[len("/sky/"):]
                    parts = [urllib.parse.unquote(p) for p in rest.split("/") if p]
                    if len(parts) == 3 and parts[2] == "labels":
                        updates = body["labels"] if isinstance(body.get("labels"), list) else [body]
                        source = str(body.get("source", "human"))
                        labels = store.set_unit_labels(parts[0], parts[1], updates, default_source=source)
                        self._send_json({"n_labeled": len(labels), "labels": labels})
                        return

                if path.startswith("/sky-multi/"):
                    rest = path[len("/sky-multi/"):]
                    parts = [urllib.parse.unquote(p) for p in rest.split("/") if p]
                    if len(parts) == 2 and parts[1] == "labels":
                        layout_path = store.root / "_sky_views" / parts[0] / "layout.json"
                        layout = json.loads(layout_path.read_text())
                        layer_num = int(body.get("layer", 0))
                        target_src = None
                        for lo in layout.get("layers", []):
                            if int(lo.get("layer", -1)) == layer_num and lo.get("source_run"):
                                target_src = lo["source_run"]
                                break
                        if not target_src:
                            self._send_json({"error": f"No source run for layer {layer_num}"}, status=400)
                            return
                        updates = body["labels"] if isinstance(body.get("labels"), list) else [body]
                        source = str(body.get("source", "human"))
                        labels = store.set_unit_labels(target_src["study"], target_src["run_id"], updates, default_source=source)
                        self._send_json({"n_labeled": len(labels), "labels": labels})
                        return

                self._send_json({"error": f"Not found: {path}"}, status=404)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return Handler


def serve(
    runs_dir: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8780,
    sky_web_dir: str | Path | None = None,
) -> None:
    """Start the local InterpToolkit UI server."""
    store = RunStore(runs_dir)
    n = store.sync()
    sky_dir = Path(sky_web_dir).expanduser() if sky_web_dir is not None else default_feature_sky_web()
    server = ThreadingHTTPServer((host, port), make_handler(store, sky_web_dir=sky_dir))
    sky_msg = f", feature-sky: {sky_dir}" if sky_dir else ""
    print(f"InterpToolkit UI: http://{host}:{port}  (runs: {store.root}, {n} indexed{sky_msg})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        server.server_close()
