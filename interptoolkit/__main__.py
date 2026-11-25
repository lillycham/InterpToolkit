"""CLI entrypoint for InterpToolkit (`python -m interptoolkit ...`)."""
from __future__ import annotations

import argparse
import json
import sys

from .mcp import serve_mcp
from .store import RunStore, default_runs_dir
from .ui.server import serve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="interptoolkit", description="SAE & neuron basis interpretability toolkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ui = sub.add_parser("ui", help="Launch the local experiment & unit viewer UI")
    p_ui.add_argument("--runs", default=None, help=f"Runs directory (default: {default_runs_dir()})")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=8780, help="Bind port (default: 8780)")
    p_ui.add_argument("--sky-web", default=None, help="Path to feature-sky web/ directory (default: from flake input)")

    p_mcp = sub.add_parser("mcp", help="Run the stdio MCP server for agent-assisted interp & labeling")
    p_mcp.add_argument("--runs", default=None, help=f"Runs directory (default: {default_runs_dir()})")

    p_ls = sub.add_parser("runs", help="List indexed experiment runs")
    p_ls.add_argument("--runs", default=None, help=f"Runs directory (default: {default_runs_dir()})")
    p_ls.add_argument("--study", default=None, help="Filter by study")
    p_ls.add_argument("--json", action="store_true", help="Output raw JSON")

    p_sync = sub.add_parser("sync", help="Rebuild the SQLite index from run directories on disk")
    p_sync.add_argument("--runs", default=None, help=f"Runs directory (default: {default_runs_dir()})")

    args = parser.parse_args(argv)

    if args.cmd == "ui":
        serve(args.runs, host=args.host, port=args.port, sky_web_dir=args.sky_web)
        return 0

    if args.cmd == "mcp":
        serve_mcp(args.runs)
        return 0

    store = RunStore(args.runs)
    if args.cmd == "sync":
        n = store.sync()
        print(f"Indexed {n} run(s) in {store.root}")
        return 0

    if args.cmd == "runs":
        store.sync()
        runs = store.list_runs(study=args.study)
        if args.json:
            print(json.dumps(runs, indent=2))
            return 0
        if not runs:
            print(f"No runs in {store.root}")
            return 0
        for r in runs:
            s = r["summary"]
            print(
                f"{r['study']}/{r['run_id']}  "
                f"model={r['model']}  site={r['site']}  basis={r['basis']}({r['basis_kind']})  "
                f"units={r['n_units']}  dNLL={s.get('delta_nll', '-')}  R2={s.get('r2', '-')}"
            )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
