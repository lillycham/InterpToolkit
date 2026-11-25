"""Zero-dependency stdio MCP server exposing RunStore browsing and unit labeling.

Run with:
    python -m interptoolkit mcp [--runs PATH]

Speaks Model Context Protocol (JSON-RPC 2.0 over newline-delimited stdio) so coding
and research agents can browse studies, inspect SAE features and native neurons,
compare runs, and write labels directly into each run's `labels.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from .store import VALID_LABEL_STATUSES, RunStore

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "interptoolkit", "version": "0.1.0"}


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "list_studies",
        "description": "List all interpretability studies in the local run store with run counts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sync": {"type": "boolean", "description": "Rescan disk before listing (default true).", "default": True},
            },
        },
    },
    {
        "name": "list_runs",
        "description": "List experiment runs, optionally filtered by study, basis kind ('neuron' or 'sae'), model, or search text.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "study": {"type": "string"},
                "basis_kind": {"type": "string", "enum": ["neuron", "sae"]},
                "model": {"type": "string"},
                "q": {"type": "string"},
                "sync": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "get_run",
        "description": "Get full metadata, summary metrics, curves, matrices, and unit/label counts for one run.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "study": {"type": "string"},
                "run_id": {"type": "string"},
            },
            "required": ["study", "run_id"],
        },
    },
    {
        "name": "diff_runs",
        "description": "Compare summary metrics and unit distributions between two runs (e.g. SAE vs native neurons or looped vs unlooped).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "study_a": {"type": "string"},
                "run_id_a": {"type": "string"},
                "study_b": {"type": "string"},
                "run_id_b": {"type": "string"},
                "include_distributions": {"type": "boolean", "default": False},
            },
            "required": ["study_a", "run_id_a", "study_b", "run_id_b"],
        },
    },
    {
        "name": "query_units",
        "description": "Query, filter, and sort alive SAE features or native neurons in a run. Use compact=true to scan many units cheaply before calling get_unit_card.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "study": {"type": "string"},
                "run_id": {"type": "string"},
                "sort_by": {"type": "string", "description": "Numeric field to sort by (e.g. max_z, curr_purity, intra_cos, n_modes, nearest_other_cos, cohen_d_li_vs_e).", "default": "max_z"},
                "descending": {"type": "boolean", "default": True},
                "limit": {"type": "integer", "default": 25},
                "q": {"type": "string", "description": "Substring search across unit_id, label, notes, tags, unembed tokens, and firing tokens."},
                "labeled": {"type": "boolean", "description": "If true, only labeled units; if false, only unlabeled units."},
                "status": {"type": "string", "description": "Filter by label status (unlabeled, auto, hypothesis, verified, polysemantic, noise)."},
                "compact": {"type": "boolean", "description": "Omit full token context arrays to keep responses small (default true).", "default": True},
            },
            "required": ["study", "run_id"],
        },
    },
    {
        "name": "get_unit_card",
        "description": "Fetch the full card for one SAE feature or native neuron: unembed top tokens, activating context snippets, polysemanticity metrics, paired-basis neighbor, and current label.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "study": {"type": "string"},
                "run_id": {"type": "string"},
                "unit_id": {"type": "integer"},
            },
            "required": ["study", "run_id", "unit_id"],
        },
    },
    {
        "name": "set_unit_labels",
        "description": "Write or update human-readable labels, notes, statuses, and tags for one or more units in a run's labels.json. Pass an empty label string to remove a label.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "study": {"type": "string"},
                "run_id": {"type": "string"},
                "source": {"type": "string", "description": "Annotator identifier (default 'agent').", "default": "agent"},
                "labels": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "unit_id": {"type": "integer"},
                            "label": {"type": "string"},
                            "notes": {"type": "string"},
                            "status": {"type": "string", "enum": sorted(VALID_LABEL_STATUSES)},
                            "tags": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["unit_id", "label"],
                    },
                },
            },
            "required": ["study", "run_id", "labels"],
        },
    },
    {
        "name": "export_feature_sky_labels",
        "description": "Export a run's labels in feature-sky's flat {unit_id: label} JSON format, optionally writing to out_path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "study": {"type": "string"},
                "run_id": {"type": "string"},
                "out_path": {"type": "string"},
            },
            "required": ["study", "run_id"],
        },
    },
]


class MCPServer:
    """Handles MCP JSON-RPC 2.0 requests against a `RunStore`."""

    def __init__(self, store: RunStore) -> None:
        self.store = store
        self.store.sync()

    def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "list_studies":
            if args.get("sync", True):
                self.store.sync()
            return {"runs_dir": str(self.store.root), "studies": self.store.list_studies()}

        if name == "list_runs":
            if args.get("sync", False):
                self.store.sync()
            return {
                "runs": self.store.list_runs(
                    study=args.get("study"),
                    basis_kind=args.get("basis_kind"),
                    model=args.get("model"),
                    q=args.get("q"),
                )
            }

        if name == "get_run":
            return self.store.get_run(args["study"], args["run_id"])

        if name == "diff_runs":
            diff = self.store.diff_runs(
                (args["study_a"], args["run_id_a"]),
                (args["study_b"], args["run_id_b"]),
            )
            if not args.get("include_distributions", False):
                diff = {k: v for k, v in diff.items() if k != "distributions"}
            return diff

        if name == "query_units":
            units = self.store.get_units(
                args["study"],
                args["run_id"],
                sort_by=args.get("sort_by", "max_z"),
                descending=bool(args.get("descending", True)),
                limit=int(args.get("limit", 25)),
                q=args.get("q"),
                labeled=args.get("labeled"),
                status=args.get("status"),
            )
            if args.get("compact", True):
                compact = []
                for u in units:
                    row = {k: v for k, v in u.items() if k != "top_contexts"}
                    row["out_top5"] = [t["tok"] for t in u.get("out_top5", [])]
                    row["sample_fires"] = [
                        f"{c['prev']}|{c['curr']}->{c['next']}"
                        for c in u.get("top_contexts", [])[:3]
                    ]
                    compact.append(row)
                units = compact
            return {"count": len(units), "units": units}

        if name == "get_unit_card":
            run = self.store.get_run(args["study"], args["run_id"])
            unit = self.store.get_unit(args["study"], args["run_id"], int(args["unit_id"]))
            return {"meta": run["meta"], "unit": unit}

        if name == "set_unit_labels":
            updated = self.store.set_unit_labels(
                args["study"],
                args["run_id"],
                args["labels"],
                default_source=str(args.get("source", "agent")),
            )
            return {
                "study": args["study"],
                "run_id": args["run_id"],
                "n_labeled": len(updated),
                "updated_ids": [int(x["unit_id"]) for x in args["labels"]],
            }

        if name == "export_feature_sky_labels":
            flat = self.store.export_feature_sky_labels(
                args["study"],
                args["run_id"],
                out_path=args.get("out_path"),
            )
            return {"count": len(flat), "out_path": args.get("out_path"), "labels": flat}

        raise KeyError(f"Unknown tool: {name}")

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications have no id and expect no response
        if msg_id is None:
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOL_DEFINITIONS}
            elif method == "tools/call":
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                try:
                    payload = self.call_tool(tool_name, tool_args)
                    result = {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "isError": False,
                    }
                except Exception as exc:
                    result = {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32603, "message": str(exc)},
            }

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for line in inp:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out.write(json.dumps(resp) + "\n")
                out.flush()
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                out.write(json.dumps(resp) + "\n")
                out.flush()


def serve_mcp(runs_dir: str | Path | None = None) -> None:
    """Start the InterpToolkit stdio MCP server."""
    MCPServer(RunStore(runs_dir)).serve_stdio()
