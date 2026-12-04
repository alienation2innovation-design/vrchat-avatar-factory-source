"""`tools.af.lord_z_components import-sources`: the host half.

Blender is stubbed; the CLI path is real. The job the stage receives
names only census-resolved snapshot paths bound to their exact digests,
the run is refused before launch when its namespace is not fresh, a
failed or unattested stage publishes nothing, and a PASS publishes an
immutable package under the source namespace and writes a pin that
`verify-source-pin` re-derives from the bytes.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af"),
          str(REPO_ROOT / "tests" / "unit" / "components")):
    if p not in sys.path:
        sys.path.insert(0, p)

import lord_z_components as CLI  # noqa: E402
from factory.components import sourcecensus as SC  # noqa: E402
from factory.components.sourcecensus import (MemberRule, PackageSpec,  # noqa: E402
                                         SourceDisposition, SourceUse)
from factory.components import catalog, sourceimport as SI, store  # noqa: E402
from factory.components.contracts import load_foundation  # noqa: E402
from lordz_synthetic import write_contract_tree  # noqa: E402

STAGE = "lord_z_component_stage"
PACKAGE_NS = "builds/_components/lord-z/lord-z-full-rebuild-v1/source/"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _specs():
    app = SourceDisposition.APPEARANCE_SOURCE
    donor = SourceDisposition.PRODUCTION_OR_TECHNIQUE_DONOR
    return (
        PackageSpec("meshy-full-body", "vault/body", app, True, "body", (
            MemberRule("model.glb", app, True, (SourceUse.GEOMETRY,), "b"),)),
        PackageSpec("meshy-hand4a-right", "vault/hand", app, True, "hand", (
            MemberRule("model.glb", app, True, (SourceUse.GEOMETRY,), "h"),)),
        PackageSpec("p1-ladder-v4-p-8k", "vault/p8k", donor, True, "p8k", (
            MemberRule("*/candidate.blend", donor, True, (SourceUse.GEOMETRY,),
                       "p"),)),
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    write_contract_tree(tmp_path)
    # the builder stamps the project package's work into the job; the gates
    # themselves are granted below (they have their own tests)
    from tests.unit.chronicle.conftest import write_read_only_package
    write_read_only_package(tmp_path, ["import-sources"])
    for rel, body in (("vault/body/model.glb", b"GLB-BODY"),
                      ("vault/hand/model.glb", b"GLB-HAND"),
                      ("vault/p8k/left/candidate.blend", b"BLEND-L"),
                      ("vault/p8k/right/candidate.blend", b"BLEND-R")):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(body)
    census_doc = SC.build_census(tmp_path, specs=_specs(), mandatory=())
    census_path = tmp_path / "contracts" / "source" / "census.json"
    census_path.parent.mkdir(parents=True, exist_ok=True)
    SC.write_census(census_doc, census_path)
    anchors = {sid: _sha(tmp_path / "vault" / rel) for sid, rel in (
        ("meshy-full-body/model.glb", "body/model.glb"),
        ("meshy-hand4a-right/model.glb", "hand/model.glb"),
        ("p1-ladder-v4-p-8k/left/candidate.blend", "p8k/left/candidate.blend"),
        ("p1-ladder-v4-p-8k/right/candidate.blend", "p8k/right/candidate.blend"))}
    monkeypatch.setattr(SI, "REQUIRED_SOURCES", anchors)
    monkeypatch.setattr(CLI, "REPO_ROOT", tmp_path)
    return tmp_path


class FakeStage:
    """Stands in for `lb_qa.run_stage`: proves what it was handed and
    produces what the real importer produces."""

    def __init__(self, *, ok=True, attested="PASS", receipt_digest=None,
                 fail_receipt=False):
        self.ok = ok
        self.attested = attested
        self.receipt_digest = receipt_digest
        self.fail_receipt = fail_receipt
        self.calls = []

    def __call__(self, stage, passthrough, *, timeout):
        self.calls.append((stage, list(passthrough), timeout))
        assert stage == STAGE
        assert passthrough[0] == "--job" and len(passthrough) == 2
        job = json.loads(Path(passthrough[1]).read_text("utf-8"))
        # every snapshot the job names is a digest-addressed copy, live now
        for row in job["snapshots"]:
            path = Path(row["path"])
            assert path.is_absolute() and path.is_file()
            assert path.parent.name == row["sha256"]
            assert _sha(path) == row["sha256"]
        if not self.ok:
            return {"ok": False, "returncode": 17, "run_id": "fake",
                    "transaction_attestation": "FAIL", "stage": stage}
        package = Path(job["package_staging"])
        package.mkdir(parents=True, exist_ok=True)
        (package / "source-scene.blend").write_bytes(b"BLEND:source-scene")
        (package / "source-scene.json").write_text(json.dumps({
            "stage": "lord_z import_sources",
            "output": {"path": str(package / "source-scene.blend"),
                       "sha256": _sha(package / "source-scene.blend"),
                       "bytes": 18}}), encoding="utf-8")
        (package / "inventory.json").write_text("{}", encoding="utf-8")
        (package / "coverage.json").write_text("{}", encoding="utf-8")
        (package / "review").mkdir()
        (package / "review" / "body-front-clay.png").write_bytes(b"PNG")
        (package / "review" / "body-front-textured.png").write_bytes(b"PNG2")
        if not self.fail_receipt:
            rows = [{"source_id": s["source_id"], "role": s["role"],
                     "sha256": self.receipt_digest or s["sha256"],
                     "bytes": s["bytes"]} for s in job["snapshots"]]
            Path(job["receipt"]).parent.mkdir(parents=True, exist_ok=True)
            Path(job["receipt"]).write_text(json.dumps({
                "schema": SI.RECEIPT_SCHEMA, "snapshots": rows,
                "foundation_sha256": job["foundation_sha256"],
                "scale_factor": job["scale_factor"],
                "wrote_blend": True, "mutated_sources": False,
                "members": ["source-scene.blend"]}), encoding="utf-8")
        return {"ok": True, "returncode": 0, "run_id": "fake-run",
                "transaction_attestation": self.attested,
                "lease_held_across_subprocess": True, "stage": stage,
                "command": ["blender", "--background"]}


def _argv(repo, run="r1"):
    return ["import-sources",
            "--census", repo / "contracts/source/census.json",
            "--evidence-root", repo,
            # short on purpose: a 64-hex snapshot name under tmp_path's own
            # long prefix crosses Windows MAX_PATH; production stays under it
            "--staging", repo / f"incoming/{run}",
            "--receipt", repo / f"builds/_avatar/lord-z/source-import/{run}/source-receipt.json",
            "--pin-out", repo / "contracts/components/lord-z/source-import.json"]


def _run(repo, capsys, stage, run="r1"):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(CLI, "_run_stage", stage)
        # the lesson-iteration gate has its own tests
        # (tests/unit/chronicle/test_iteration_protocol.py)
        mp.setattr(CLI, "_writer_gate",
                   lambda *a, **k: ({"iteration_id": "test", "lesson_set_digest": ""},
                                    None))
        rc = CLI.main([str(a) for a in _argv(repo, run)])
    out = capsys.readouterr().out
    return rc, json.loads(out)


# --- the job --------------------------------------------------------------------

def test_the_job_binds_only_census_resolved_snapshots_at_exact_digests(repo):
    census = SC.load_census(repo / "contracts/source/census.json")
    foundation = load_foundation(repo)
    staging = repo / "stage"
    job, snapshots = CLI.build_source_job(census, repo, staging,
                                          repo / "receipt.json", foundation)
    assert job["schema"] == CLI.JOB_SCHEMA
    assert (job["action"], job["component"]) == ("import-sources", "source")
    assert job["avatar_id"] == "lord-z"
    assert job["foundation_sha256"] == foundation.sha256
    assert job["scale_factor"] == foundation.document["scale"]["scale_factor"]
    assert job["package_staging"] == str(staging / "package")
    bound = {row["source_id"]: row["sha256"] for row in job["snapshots"]}
    assert bound == SI.REQUIRED_SOURCES
    assert {row["role"] for row in job["snapshots"]} == {
        "full_body", "hand4a_right", "p8k_left", "p8k_right"}
    for row in job["snapshots"]:
        path = Path(row["path"])
        assert path.is_absolute() and path.is_relative_to(staging / "snapshots")
        assert path.parent.name == row["sha256"] and _sha(path) == row["sha256"]
    assert len(snapshots) == 4


# --- the run --------------------------------------------------------------------

def test_a_passing_stage_publishes_the_package_and_writes_a_verifiable_pin(
        repo, capsys):
    stage = FakeStage()
    rc, doc = _run(repo, capsys, stage)
    assert rc == 0, doc
    assert doc["result"] == "IMPORTED"
    assert len(stage.calls) == 1
    pin_path = repo / "contracts/components/lord-z/source-import.json"
    pin = json.loads(pin_path.read_text("utf-8"))
    assert pin["schema"] == SI.PIN_SCHEMA
    assert pin["package_path"].startswith(PACKAGE_NS)
    package = repo / Path(*pin["package_path"].split("/"))
    assert package.is_dir() and package.name == pin["package_digest"]
    assert pin["candidate_id"].startswith("lord-z-source-i000-")
    # the receipt in the package is the evidence receipt, byte for byte
    receipt = repo / "builds/_avatar/lord-z/source-import/r1/source-receipt.json"
    assert (package / "source-receipt.json").read_bytes() == receipt.read_bytes()
    assert pin["receipt_sha256"] == _sha(receipt)
    assert pin["foundation_sha256"] == load_foundation(repo).sha256
    assert {r["source_id"]: r["sha256"] for r in pin["sources"]} == SI.REQUIRED_SOURCES
    assert pin_path.read_bytes().count(b"\r") == 0
    # the manifest was written last and every member rehashes
    manifest = store.rehash_package(package)
    assert manifest["component_id"] == "source"
    assert "source-scene.blend" in manifest["members"]
    assert "review/body-front-clay.png" in manifest["members"]
    # the staging namespace is gone: renamed once, never copied
    assert not (repo / "incoming/r1/package").exists()
    # the launch record binds the leases and the stage result
    launch = json.loads(receipt.with_name("source-receipt.json.launch.json").read_text("utf-8"))
    assert launch["run_stage"]["transaction_attestation"] == "PASS"
    assert len(launch["leases"]) == 4
    # and the pin verifies from the bytes alone
    report = SI.verify_pin(pin_path, repo_root=repo)
    assert report["package_digest"] == pin["package_digest"]
    capsys.readouterr()
    assert CLI.main(["verify-source-pin", "--pin", str(pin_path)]) == 0


def test_a_failed_stage_publishes_nothing_and_writes_no_pin(repo, capsys):
    rc, doc = _run(repo, capsys, FakeStage(ok=False))
    assert rc == 1 and doc["result"] == "FAILED"
    assert not (repo / "contracts/components/lord-z/source-import.json").exists()
    assert not (repo / Path(*PACKAGE_NS.split("/"))).exists()


def test_an_unattested_stage_publishes_nothing(repo, capsys):
    rc, doc = _run(repo, capsys, FakeStage(attested="UNPROVEN"))
    assert rc == 1 and "attestation" in doc["why"]
    assert not (repo / "contracts/components/lord-z/source-import.json").exists()
    assert not (repo / Path(*PACKAGE_NS.split("/"))).exists()


def test_a_receipt_binding_other_digests_is_refused(repo, capsys):
    rc, doc = _run(repo, capsys, FakeStage(receipt_digest="f" * 64))
    assert rc == 1 and "digest" in doc["why"]
    assert not (repo / "contracts/components/lord-z/source-import.json").exists()


def test_a_stage_that_writes_no_receipt_is_a_failure(repo, capsys):
    rc, doc = _run(repo, capsys, FakeStage(fail_receipt=True))
    assert rc == 1 and "receipt" in doc["why"]


def test_an_existing_pin_refuses_before_any_launch(repo, capsys):
    pin = repo / "contracts/components/lord-z/source-import.json"
    pin.write_text("{}", encoding="utf-8")
    stage = FakeStage()
    rc, doc = _run(repo, capsys, stage)
    assert rc == 1 and doc["result"] == "REFUSED"
    assert stage.calls == []
    assert pin.read_text(encoding="utf-8") == "{}"


def test_an_existing_receipt_or_staging_refuses_before_any_launch(repo, capsys):
    receipt = repo / "builds/_avatar/lord-z/source-import/r1/source-receipt.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("{}", encoding="utf-8")
    stage = FakeStage()
    rc, doc = _run(repo, capsys, stage)
    assert rc == 1 and doc["result"] == "REFUSED" and stage.calls == []
    receipt.unlink()
    staging = repo / "incoming/r1"
    staging.mkdir(parents=True)
    rc, doc = _run(repo, capsys, stage)
    assert rc == 1 and doc["result"] == "REFUSED" and stage.calls == []


def test_a_second_run_into_a_fresh_namespace_refuses_to_replace_the_pin(
        repo, capsys):
    rc, _ = _run(repo, capsys, FakeStage(), run="r1")
    assert rc == 0
    stage = FakeStage()
    rc, doc = _run(repo, capsys, stage, run="r2")
    assert rc == 1 and doc["result"] == "REFUSED" and stage.calls == []


# --- the anchors ----------------------------------------------------------------

def test_the_required_sources_are_the_census_anchors():
    """No monkeypatch here: the production constant equals the four
    mandatory members' digests, so the pin can only bind those."""
    anchors = {f"{m.package_id}/{m.path}": m.sha256
               for m in SC.MANDATORY_MEMBERS
               if f"{m.package_id}/{m.path}" in SI.REQUIRED_SOURCES}
    assert anchors == SI.REQUIRED_SOURCES
    assert len(SI.REQUIRED_SOURCES) == 4
    assert SI.REQUIRED_SOURCES == {
        f"{pkg}/{member}": SI.REQUIRED_SOURCES[f"{pkg}/{member}"]
        for _, pkg, member in CLI.FOUNDATION_SOURCES}


def test_source_is_a_reserved_store_namespace_not_a_component():
    assert store.SOURCE_COMPONENT_ID == "source"
    assert "source" not in catalog.COMPONENT_IDS
    with pytest.raises(store.StoreError):
        store.candidate_id_for("sources", 0, {})
    assert store.candidate_id_for("source", 0, {"a": 1}).startswith(
        "lord-z-source-i000-")
