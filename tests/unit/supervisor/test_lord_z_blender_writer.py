"""The Lord Z source importer is an OWNED writer, or it does not run.

Four facts, each its own test: the importer's public entrypoint asserts
the inherited transaction before it opens a snapshot; the closed
dispatcher registers it statically under a literal key; the module
vouches for the blend it saves (`write_stage_report` beside
`save_as_mainfile`) and the writer ratchet lists it ACCEPTED; and a
second `import-sources` run refuses at the canonical capacity-1 lease
before any subprocess is spawned.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af"),
          str(REPO_ROOT / "tests" / "unit" / "avatar")):
    if p not in sys.path:
        sys.path.insert(0, p)

import lord_z_components as CLI  # noqa: E402
from blender_scripts.authoring.lord_z import (common, component_runner,  # noqa: E402
                                              import_sources, source_board)
from factory.supervisor import census as CENSUS  # noqa: E402
from factory.supervisor import lease as L  # noqa: E402
import test_candidate_provenance as PROV  # noqa: E402

NESTED = "blender_scripts/authoring/lord_z/"
IMPORTER = NESTED + "import_sources.py"


def _job(tmp_path):
    return {"schema": common.JOB_SCHEMA, "avatar_id": "lord-z",
            "lineage_id": "lord-z-full-rebuild-v1", "action": "import-sources",
            "component": "source", "receipt": str(tmp_path / "receipt.json"),
            "staging": str(tmp_path / "stage"),
            "package_staging": str(tmp_path / "stage" / "package"),
            "foundation_sha256": "0" * 64, "scale_factor": 1.0,
            "snapshots": [{"role": "full_body", "source_id": "x/model.glb",
                           "path": str(tmp_path / "absent.glb"),
                           "sha256": "1" * 64, "bytes": 1}]}


# --- 1: the entrypoint fails closed with no owner --------------------------------

def test_the_importer_refuses_without_an_inherited_transaction(monkeypatch,
                                                              tmp_path):
    """The snapshot in this job does not exist. A LeaseError, not a
    JobError about the missing file, proves the transaction check comes
    before anything is opened."""
    monkeypatch.delenv(L.TRANSACTION_ENV, raising=False)
    with pytest.raises(L.LeaseError, match="not launched inside a"):
        import_sources.run(_job(tmp_path))
    assert not (tmp_path / "receipt.json").exists()


def test_run_author_refuses_without_an_inherited_transaction(monkeypatch,
                                                            tmp_path):
    monkeypatch.delenv(L.TRANSACTION_ENV, raising=False)
    context = common.AuthoringContext(
        avatar_id="lord-z", lineage_id="lord-z-full-rebuild-v1",
        component_id="torso-back-pelvis", source_records=(),
        foundation_sha256="0" * 64, input_candidate_sha256=None,
        output_dir=tmp_path)
    with pytest.raises(L.LeaseError, match="not launched inside a"):
        component_runner.run_author("torso-back-pelvis", context, None)


def test_run_author_inside_a_transaction_refuses_an_unregistered_component(
        monkeypatch, tmp_path):
    """Nothing is authored yet; a component with no module is refused
    by name, never defaulted to a no-op."""
    monkeypatch.setenv(L.TRANSACTION_ENV, "lb_qa:test")
    context = common.AuthoringContext(
        avatar_id="lord-z", lineage_id="lord-z-full-rebuild-v1",
        component_id="torso-back-pelvis", source_records=(),
        foundation_sha256="0" * 64, input_candidate_sha256=None,
        output_dir=tmp_path)
    with pytest.raises(common.JobError, match="torso-back-pelvis"):
        component_runner.run_author("torso-back-pelvis", context, None)


# --- 2: registered statically, under a literal key -------------------------------

def test_the_dispatcher_registers_the_importer_and_covers_it():
    report = CENSUS.delegated_dispatch(REPO_ROOT)
    assert report["problems"] == [], report["problems"]
    registry = {(r["action"], r["component"]): (r["module"], r["callable"])
                for r in report["registry"]}
    assert registry[("import-sources", "source")] == (IMPORTER, "run")
    assert IMPORTER in report["covered"]
    assert report["uncovered"] == []


def test_the_board_helper_drives_no_operator_so_it_needs_no_registration():
    text = (REPO_ROOT / NESTED / "source_board.py").read_text(encoding="utf-8")
    assert CENSUS._nested_is_writer(text) is False
    assert "bpy.ops" not in text
    assert source_board.RESOLUTION >= 1024


# --- 3: it vouches for what it saves, and the ratchet knows it -----------------

def test_the_importer_is_an_accepted_blend_writer():
    text = (REPO_ROOT / IMPORTER).read_text(encoding="utf-8")
    assert "save_as_mainfile(" in text
    assert PROV.classify_writer(text) == PROV.ACCEPTED
    assert PROV.BLEND_WRITER_CENSUS[IMPORTER] == PROV.ACCEPTED
    measured = PROV.blend_writer_census()
    assert measured[IMPORTER] == PROV.ACCEPTED


def test_the_importer_never_exports_or_retopologises():
    text = (REPO_ROOT / IMPORTER).read_text(encoding="utf-8")
    for forbidden in ("export_scene.", "export_mesh.", "libraries.write(",
                      "ops.mesh.", "ops.sculpt", "ops.object.modifier",
                      "modifiers.new(", "ops.object.parent_set",
                      "armature_add", "ARMATURE_AUTO", "bmesh"):
        assert forbidden not in text, forbidden


# --- 4: a second run refuses at the canonical lease, before Popen ---------------

_HOLDER = """
import sys
sys.path.insert(0, sys.argv[1])
from factory.supervisor.lease import WriterLease
with WriterLease(sys.argv[2], holder="test:sanctioned-writer"):
    print("HELD", flush=True)
    sys.stdin.readline()          # hold until the parent lets go
print("RELEASED", flush=True)
"""


def test_a_second_import_refuses_at_the_lease_before_any_subprocess(
        monkeypatch, tmp_path, capsys):
    """The canonical lease is held by a SEPARATE PROCESS, as the
    sanctioned writer would hold it -- in-process the lease is
    re-entrant by design, so only another process can refuse. The CLI's
    launch goes through the REAL `lb_qa.run_stage` and must refuse at
    the lease; a Popen of anything but git would mean it did not."""
    real_popen = subprocess.Popen
    script = tmp_path / "holder.py"
    script.write_text(_HOLDER, encoding="utf-8")
    holder = real_popen([sys.executable, str(script), str(REPO_ROOT),
                         str(REPO_ROOT)], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "HELD"

    def no_popen(*a, **k):
        command = list(a[0]) if a else list(k.get("args") or [])
        if command[:1] == ["git"]:            # the lease resolves its root
            return real_popen(*a, **k)
        raise AssertionError(
            f"subprocess.Popen reached while the lease was held: {command[:3]}")
    monkeypatch.setattr(subprocess, "Popen", no_popen)
    from factory.supervisor import attest
    monkeypatch.setattr(attest, "spawn_blender", no_popen)
    from factory.components import sourceimport as SI

    class Found:
        def __init__(self, source_id, path):
            self.source_id = source_id
            self.absolute_path = path

        def materialize_snapshot(self, root, **_kw):
            from factory.components.sourcecensus import SourceSnapshot
            import hashlib
            data = self.absolute_path.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            target = Path(root) / sha / self.absolute_path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            return SourceSnapshot(self.source_id, target, sha, len(data),
                                  {"mtime_ns": 0, "size": len(data)}, "COPIED")

    files = {}
    for role, pkg, member in CLI.FOUNDATION_SOURCES:
        path = tmp_path / pkg / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(role.encode())
        files[(pkg, member)] = path

    def resolve(census, root, pkg, member, *, purpose):
        return Found(f"{pkg}/{member}", files[(pkg, member)])

    class Foundation:
        sha256 = "0" * 64
        document = {"scale": {"scale_factor": 1.0}}

    import hashlib
    monkeypatch.setattr(SI, "REQUIRED_SOURCES", {
        f"{pkg}/{member}": hashlib.sha256(role.encode()).hexdigest()
        for role, pkg, member in CLI.FOUNDATION_SOURCES})
    monkeypatch.setattr(CLI.SC, "resolve_input", resolve)
    monkeypatch.setattr(CLI.SC, "load_census",
                        lambda p: type("C", (), {"source": str(p),
                                                 "packages": {}})())
    monkeypatch.setattr(CLI.C, "load_foundation", lambda root: Foundation())
    monkeypatch.setattr(CLI, "REPO_ROOT", tmp_path)
    # the builder stamps the project package's work into the job
    from tests.unit.chronicle.conftest import write_read_only_package
    write_read_only_package(tmp_path, ["import-sources"])
    # The lesson-authority gates come BEFORE the lease (772ab3e3, 83f3a4c7)
    # and have their own tests (tests/unit/chronicle/
    # test_authority_boundaries.py). Grant them here so this test still
    # reaches -- and proves -- the lease refusal it exists for.
    granted = {"iteration_id": "test", "lesson_set_digest": ""}
    monkeypatch.setattr(CLI, "_writer_gate",
                        lambda *a, **k: (dict(granted), None))
    monkeypatch.setattr(CLI, "require_writer_iteration",
                        lambda *a, **k: dict(granted))
    from tools import lb_qa
    monkeypatch.setattr(lb_qa, "require_lord_z_authority",
                        lambda *a, **k: None)

    try:
        rc = CLI.main([
            "import-sources", "--census", str(tmp_path / "census.json"),
            "--evidence-root", str(tmp_path),
            "--staging", str(tmp_path / "incoming" / "r1"),
            "--receipt", str(tmp_path / "evidence" / "source-receipt.json"),
            "--pin-out", str(tmp_path / "pin.json")])
    finally:
        holder.stdin.write("\n")
        holder.stdin.close()
        assert holder.stdout.readline().strip() == "RELEASED"
        holder.wait(timeout=60)
    out = capsys.readouterr().out
    assert rc == 1
    assert "already held" in out
    assert not (tmp_path / "pin.json").exists()
    assert not (tmp_path / "evidence" / "source-receipt.json").exists()
