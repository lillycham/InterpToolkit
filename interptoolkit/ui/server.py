"""Stdlib HTTP server for the InterpToolkit experiment viewer."""
from __future__ import annotations

import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..store import RunStore

PAGE_PATH = Path(__file__).with_name("page.html")


def make_handler(store: RunStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path == "/" or path == "/index.html":
                    self._send_html(PAGE_PATH.read_bytes())
                    return

                if path == "/api/info":
                    self._send_json({"runs_dir": str(store.root)})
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

                self._send_json({"error": f"Not found: {path}"}, status=404)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return Handler


def serve(runs_dir: str | Path | None = None, *, host: str = "127.0.0.1", port: int = 8780) -> None:
    """Start the local InterpToolkit UI server."""
    store = RunStore(runs_dir)
    n = store.sync()
    server = ThreadingHTTPServer((host, port), make_handler(store))
    print(f"InterpToolkit UI: http://{host}:{port}  (runs: {store.root}, {n} indexed)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        server.server_close()
