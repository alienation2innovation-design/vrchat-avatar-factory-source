from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _load_compile_module():
    path = REPO_ROOT / "factory" / "workflow" / "compile.py"
    spec = importlib.util.spec_from_file_location(
        "w1_gate_registry_compile", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


W = _load_compile_module()

EXPECTED_REGISTRIES = {
    "factory.motion.gates.GATE_LIBRARY",
    "factory.motion.rigweights.BY_NAME",
    "factory.avatar.depgraph.DOMAIN_GATES",
    "factory.avatar.limbadapters.adapters",
    "factory.qa.zyvrax_gates.GATES",
}


@pytest.fixture(scope="module")
def live_report():
    return W.compile_workflow(REPO_ROOT, "region-item-workflow")


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True,
                   capture_output=True)
    (tmp_path / "contracts" / "pipeline").mkdir(parents=True)
    (tmp_path / "blender_scripts").mkdir()
    return tmp_path


def _write_graph(repo, node):
    (repo / "contracts" / "pipeline" / "p.json").write_text(json.dumps({
        "schema": W.GRAPH_SCHEMA,
        "pipeline_id": "test-pipeline",
        "nodes": [node],
    }), encoding="utf-8")
    (repo / "blender_scripts" / "probe.py").write_text("x = 1\n",
                                                        encoding="utf-8")
    (repo / "blender_scripts" / "driver.py").write_text("import probe\n",
                                                         encoding="utf-8")
    (repo / "builds" / "out").mkdir(parents=True, exist_ok=True)
    (repo / "builds" / "out" / "gate-stage.json").write_text(
        '{"node_id": "gate_stage"}\n', encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True,
                   capture_output=True)


def _gate_proof(report):
    stage = report["stages"][0]
    for row in stage["proofs"]:
        if row["proof"] in ("gates_registered", W.UNREGISTERED_GATE):
            return row
    raise AssertionError(stage["proofs"])


def test_gate_registry_census_lists_known_registries(live_report):
    census = live_report["gate_registry_census"]
    rows = {row["registry"]: row["count"] for row in census["registries"]}
    assert EXPECTED_REGISTRIES <= set(rows), rows
    assert census["registry_count"] >= len(EXPECTED_REGISTRIES)
    assert rows["factory.motion.gates.GATE_LIBRARY"] > 0
    assert rows["factory.motion.rigweights.BY_NAME"] >= 3
    assert rows["factory.avatar.depgraph.DOMAIN_GATES"] > 0
    assert rows["factory.avatar.limbadapters.adapters"] > 0


def test_stage_with_no_unweighted_vertices_passes_proof_4(repo):
    _write_graph(repo, {
        "node_id": "gate_stage",
        "stage": "gate proof",
        "entrypoint": "blender_scripts/probe.py",
        "domain_gates": ["no_unweighted_vertices"],
        "produces": "measurement",
        "produces_paths": ["builds/out/gate-stage.json"],
        "owned_blender_data": "none. This stage opens no .blend",
    })
    report = W.compile_workflow(repo)
    proof = _gate_proof(report)
    assert proof["ok"] is True, proof
    assert proof["proof"] == "gates_registered"
    assert proof["resolved_by"]["no_unweighted_vertices"] == \
        "factory.motion.rigweights.BY_NAME"
    assert "factory.motion.rigweights.BY_NAME" in proof["why"]


def test_gate_registered_nowhere_still_fails_and_lists_registries(repo):
    gate = "this_gate_is_registered_nowhere"
    _write_graph(repo, {
        "node_id": "gate_stage",
        "stage": "gate proof",
        "entrypoint": "blender_scripts/probe.py",
        "domain_gates": [gate],
        "produces": "measurement",
        "produces_paths": ["builds/out/gate-stage.json"],
        "owned_blender_data": "none. This stage opens no .blend",
    })
    report = W.compile_workflow(repo)
    proof = _gate_proof(report)
    assert proof["ok"] is False, proof
    assert proof["proof"] == W.UNREGISTERED_GATE
    assert proof["gates"] == [gate]
    assert EXPECTED_REGISTRIES <= set(proof["searched_registries"])
    assert "any searched registry" in proof["why"]
