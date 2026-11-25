"""Tests for the local RunStore, Run logger, diffing, and HTTP UI API."""
from __future__ import annotations

import io
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from interptoolkit.mcp import MCPServer
from interptoolkit.store import Run, RunStore
from interptoolkit.ui.server import make_handler


def test_run_store_roundtrip_and_diff(tmp_path):
    runs_dir = tmp_path / "runs"

    with Run(
        study="demo-study",
        name="arm-native",
        run_id="r1",
        model="l4x3-da",
        site="L3.lp2.mlp_out",
        basis="native_topk20",
        basis_kind="neuron",
        l0=20,
        tags=["toki-pona"],
        runs_dir=runs_dir,
    ) as r1:
        r1.log_summary({"base_nll": 2.1, "delta_nll": 0.04, "r2": 0.88, "max_z_med": 4.2})
        r1.log_curve("faithfulness_frontier", [{"l0": 10, "delta_nll": 0.12, "r2": 0.78}, {"l0": 20, "delta_nll": 0.04, "r2": 0.88}])
        r1.log_matrix("temporal_overlap", ["L0", "L1"], ["lp0->lp1"], [[0.35], [0.42]])
        r1.log_units([
            {"unit_id": 7, "fire_count": 40, "fire_rate": 0.04, "max_act": 2.5, "max_z": 5.1, "curr_purity": 0.8, "next_purity": 0.6, "out_top5": [{"tok": "pona", "logit": 3.2}], "top_contexts": []},
            {"unit_id": 12, "fire_count": 25, "fire_rate": 0.025, "max_act": 1.9, "max_z": 3.4, "curr_purity": 0.5, "next_purity": 0.4, "out_top5": [{"tok": "mi", "logit": 2.1}], "top_contexts": []},
        ])

    with Run(
        study="demo-study",
        name="arm-sae",
        run_id="r2",
        model="l4x3-da",
        site="L3.lp2.mlp_out",
        basis="sae_topk_1024_k20",
        basis_kind="sae",
        l0=20,
        runs_dir=runs_dir,
    ) as r2:
        r2.log_summary({"base_nll": 2.1, "delta_nll": 0.03, "r2": 0.91, "max_z_med": 4.8})
        r2.log_units([
            {"unit_id": 3, "fire_count": 50, "fire_rate": 0.05, "max_act": 3.1, "max_z": 6.0, "curr_purity": 0.9, "next_purity": 0.7, "out_top5": [{"tok": "li", "logit": 4.1}], "top_contexts": []},
        ])

    store = RunStore(runs_dir)
    assert store.sync() == 2
    studies = store.list_studies()
    assert len(studies) == 1 and studies[0]["n_runs"] == 2

    sae_runs = store.list_runs(basis_kind="sae")
    assert len(sae_runs) == 1 and sae_runs[0]["run_id"] == "r2"

    units = store.get_units("demo-study", "r1", q="pona")
    assert len(units) == 1 and units[0]["unit_id"] == 7

    diff = store.diff_runs(("demo-study", "r1"), ("demo-study", "r2"))
    d_map = {d["metric"]: d["delta"] for d in diff["deltas"]}
    assert d_map["r2"] == 0.03

    # Verify HTTP server endpoints
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "InterpToolkit" in html

        runs_resp = json.loads(urllib.request.urlopen(f"{base}/api/runs").read())
        assert len(runs_resp["runs"]) == 2

        u_resp = json.loads(urllib.request.urlopen(f"{base}/api/run/demo-study/r1/units?sort=max_z").read())
        assert u_resp["units"][0]["unit_id"] == 7

        diff_resp = json.loads(urllib.request.urlopen(f"{base}/api/diff?a=demo-study/r1&b=demo-study/r2").read())
        assert diff_resp["a"]["meta"]["run_id"] == "r1"

        # Inline label save via HTTP POST + feature-sky export
        req = urllib.request.Request(
            f"{base}/api/run/demo-study/r1/labels",
            data=json.dumps({
                "unit_id": 7,
                "label": "positive adjective 'pona'",
                "status": "verified",
                "tags": ["toki-pona", "lexical"],
                "notes": "Fires cleanly on pona.",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        post_resp = json.loads(urllib.request.urlopen(req).read())
        assert post_resp["n_labeled"] == 1

        fsky = json.loads(urllib.request.urlopen(f"{base}/api/run/demo-study/r1/labels.feature-sky.json").read())
        assert fsky == {"7": "positive adjective 'pona'"}

        labeled_u = json.loads(urllib.request.urlopen(f"{base}/api/run/demo-study/r1/units?labeled=1").read())
        assert len(labeled_u["units"]) == 1 and labeled_u["units"][0]["label"] == "positive adjective 'pona'"
    finally:
        server.shutdown()
        server.server_close()


def test_mcp_server_stdio_and_labeling(tmp_path):
    runs_dir = tmp_path / "runs"
    with Run(study="mcp-study", name="sae-run", run_id="r1", model="m", basis="sae", basis_kind="sae", runs_dir=runs_dir) as r:
        r.log_summary({"r2": 0.9})
        r.log_units([
            {"unit_id": 10, "fire_count": 30, "fire_rate": 0.03, "max_act": 2.0, "max_z": 5.5, "curr_purity": 0.85, "next_purity": 0.4, "out_top5": [{"tok": "def", "logit": 4.0}], "top_contexts": [{"act": 2.0, "prev": "\n", "curr": "def", "next": "f", "tokens": ["def", "f"], "focus": 0}]},
            {"unit_id": 11, "fire_count": 20, "fire_rate": 0.02, "max_act": 1.4, "max_z": 2.1, "curr_purity": 0.3, "next_purity": 0.2, "out_top5": [{"tok": "x", "logit": 1.2}], "top_contexts": []},
        ])

    srv = MCPServer(RunStore(runs_dir))
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "query_units", "arguments": {"study": "mcp-study", "run_id": "r1", "labeled": False}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_unit_card", "arguments": {"study": "mcp-study", "run_id": "r1", "unit_id": 10}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "set_unit_labels", "arguments": {"study": "mcp-study", "run_id": "r1", "labels": [{"unit_id": 10, "label": "Python function def", "status": "auto", "tags": ["code"]}]}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "export_feature_sky_labels", "arguments": {"study": "mcp-study", "run_id": "r1", "out_path": str(tmp_path / "fsky.json")}}},
    ]
    inp = io.StringIO("\n".join(json.dumps(m) for m in messages) + "\n")
    out = io.StringIO()
    srv.serve_stdio(stdin=inp, stdout=out)

    responses = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert len(responses) == 6  # notification produces no response
    assert responses[0]["result"]["serverInfo"]["name"] == "interptoolkit"
    assert len(responses[1]["result"]["tools"]) >= 7

    q_payload = json.loads(responses[2]["result"]["content"][0]["text"])
    assert q_payload["count"] == 2 and q_payload["units"][0]["unit_id"] == 10

    card_payload = json.loads(responses[3]["result"]["content"][0]["text"])
    assert card_payload["unit"]["unit_id"] == 10 and len(card_payload["unit"]["top_contexts"]) == 1

    set_payload = json.loads(responses[4]["result"]["content"][0]["text"])
    assert set_payload["n_labeled"] == 1

    exp_payload = json.loads(responses[5]["result"]["content"][0]["text"])
    assert exp_payload["labels"] == {"10": "Python function def"}
    assert json.loads((tmp_path / "fsky.json").read_text()) == {"10": "Python function def"}
