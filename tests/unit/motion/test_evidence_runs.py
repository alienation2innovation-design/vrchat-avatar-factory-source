"""Evidence run hygiene (Gary, 2026-09-29): "Preserve evidence in fresh run
directories. Reports must reference exact hashes and distinguish
historical measurements from reruns; overwritten master evidence cannot
silently support old claims."

`tools/lb_motion measure` used to rerun INTO the directory an earlier
certificate had been issued from. Each fixture here is a way that would
have gone unnoticed.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from factory.avatar import certify as certify_mod  # noqa: E402
from factory.avatar import ledger as ledger_mod  # noqa: E402
from factory.motion import certificate as cert_mod  # noqa: E402
from factory.motion import runs as runs_mod  # noqa: E402
from factory.motion import store as store_mod  # noqa: E402

LINEAGE = "test-lineage"
SHA = "a" * 64
GEN = ledger_mod.generation_id(SHA)
MANIFEST = {"avatar": {"id": LINEAGE}}


def _sweep(name, generation=GEN, value=1.0):
    return {"sweep": name, "generation": generation, "report_sha256": "r" * 64,
            "facts": {"arms": {"probe": value}}, "samples": [],
            "sample_count": 0}


def _write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _make_run(base, run_id=None, value=1.0, ok=True, sha=SHA, generation=GEN):
    run_dir = runs_mod.create_run(base, run_id)
    _write(run_dir / "arm_sweep_summary.json",
           _sweep("arm.summary", generation, value))
    _write(run_dir / "facts.json", {"generation": generation})
    _write(run_dir / "_attest" / "run_sweeps.child-attestation.json",
           {"source_sha256": sha})
    closed = runs_mod.finalize_run(
        base, run_dir, run_dir.name, REPO, sha, "candidate", LINEAGE,
        "master", ok)
    return run_dir, closed


def _tree(run_dir):
    return {p.relative_to(run_dir).as_posix(): p.read_bytes()
            for p in sorted(run_dir.rglob("*")) if p.is_file()}


@pytest.fixture
def base(tmp_path):
    return certify_mod.motion_evidence_dir(tmp_path, LINEAGE, "master")


# ------------------------------------------------------------ the run

def test_a_run_manifest_lists_every_file_by_sha256_and_binds_blend_and_code(base):
    run_dir, closed = _make_run(base, "R1")
    manifest = json.loads((run_dir / runs_mod.MANIFEST_NAME)
                          .read_text(encoding="utf-8"))
    assert manifest["run_id"] == "R1" and manifest["blend_sha256"] == SHA
    assert set(manifest["files"]) == {
        "arm_sweep_summary.json", "facts.json",
        "_attest/run_sweeps.child-attestation.json"}
    for rel, sha in manifest["files"].items():
        assert runs_mod.sha256_file(run_dir / rel) == sha
    assert manifest["code_sha256"]["tools/lb_motion.py"]
    assert closed["manifest_sha256"] == runs_mod.sha256_file(
        run_dir / runs_mod.MANIFEST_NAME)
    assert runs_mod.verify_run(run_dir) == []


def test_an_existing_run_directory_is_refused_never_written_into(base):
    run_dir, _ = _make_run(base, "R1")
    before = _tree(run_dir)
    with pytest.raises(SystemExit, match="already exists"):
        runs_mod.create_run(base, "R1")
    assert _tree(run_dir) == before


def test_default_run_ids_never_collide():
    assert len({runs_mod.new_run_id() for _ in range(50)}) == 50


@pytest.mark.parametrize("bad", ["..", "a/b", "a\\b"])
def test_unusable_run_ids_are_refused(base, bad):
    with pytest.raises(SystemExit):
        runs_mod.create_run(base, bad)


# ------------------------------------------- rerun does not destroy A

def test_a_rerun_makes_a_new_run_and_leaves_the_earlier_files_byte_identical(base):
    run_a, closed_a = _make_run(base, "A", value=1.0)
    snapshot = _tree(run_a)
    run_b, closed_b = _make_run(base, "B", value=2.0)
    assert run_a != run_b and _tree(run_a) == snapshot
    assert runs_mod.verify_run(run_a, closed_a["manifest_sha256"]) == []
    pointer = json.loads((base / runs_mod.POINTER_NAME).read_text(encoding="utf-8"))
    assert pointer["run_id"] == "B"
    assert [r["run_id"] for r in runs_mod.history(base)] == ["A", "B"]
    assert runs_mod.history(base)[0]["manifest_sha256"] == closed_a["manifest_sha256"]
    assert not any(p.suffix == ".json" for p in base.iterdir() if p.is_file()
                   and p.name not in (runs_mod.POINTER_NAME,))


def test_a_failed_rerun_is_recorded_but_does_not_displace_the_current_run(base):
    _make_run(base, "A")
    _make_run(base, "B", ok=False)
    pointer = json.loads((base / runs_mod.POINTER_NAME).read_text(encoding="utf-8"))
    assert pointer["run_id"] == "A"
    assert [(r["run_id"], r["ok"]) for r in runs_mod.history(base)] == [
        ("A", True), ("B", False)]


# ---------------------------------------------------------- tampering

@pytest.mark.record_not_live
@pytest.mark.parametrize("mutate,expect", [
    (lambda d: _write(d / "arm_sweep_summary.json", _sweep("arm.summary", value=99.0)),
     "changed after the run was closed"),
    (lambda d: _write(d / "extra.json", _sweep("arm.extra")),
     "not in its manifest"),
    (lambda d: (d / "facts.json").unlink(), "listed and missing"),
])
def test_a_run_edited_after_it_closed_is_rejected_not_read(tmp_path, base, mutate, expect):
    run_dir, _ = _make_run(base, "A")
    mutate(run_dir)
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found["dirs"] == []
    assert expect in found["rejected"][0]["why"]
    assert "failed verification" in found["rejected"][0]["why"]


@pytest.mark.record_not_live
def test_a_pointer_to_a_different_manifest_is_rejected(tmp_path, base):
    run_dir, _ = _make_run(base, "A")
    pointer = base / runs_mod.POINTER_NAME
    doc = json.loads(pointer.read_text(encoding="utf-8"))
    doc["manifest_sha256"] = "0" * 64
    pointer.write_text(json.dumps(doc), encoding="utf-8")
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found["dirs"] == [] and "pointer recorded" in found["rejected"][0]["why"] \
        or "recorded" in found["rejected"][0]["why"]


@pytest.mark.record_not_live
def test_a_pointer_at_a_missing_run_is_rejected(tmp_path, base):
    _make_run(base, "A")
    import shutil
    shutil.rmtree(base / "runs" / "A")
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found["dirs"] == [] and "absent" in found["rejected"][0]["why"]


@pytest.mark.record_not_live
def test_a_run_for_another_blend_is_rejected_by_the_per_record_subject_checks(tmp_path, base):
    _make_run(base, "A", sha="b" * 64)
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found["dirs"] == [] and "another blend" in found["rejected"][0]["why"]


# -------------------------------------------------- what certify reads

def test_evidence_sources_reads_the_current_run_and_names_it(tmp_path, base):
    run_a, closed_a = _make_run(base, "A")
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found["dirs"] == [run_a] and found["rejected"] == []
    row = found["runs"]["runs"][0]
    assert (row["kind"], row["run_id"], row["manifest_sha256"]) == (
        runs_mod.VERSIONED, "A", closed_a["manifest_sha256"])
    assert found["runs"]["all_versioned"] and not found["runs"]["legacy_unversioned"]
    names = {r["sweep"] for r in certify_mod.load_sweeps(tmp_path, LINEAGE, found["dirs"])}
    assert names == {"arm.summary"}


def test_a_legacy_flat_directory_is_still_read_and_marked_legacy_unversioned(tmp_path, base):
    _write(base / "arm_sweep_summary.json", _sweep("arm.summary"))
    _write(base / "facts.json", {"generation": GEN})
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found["dirs"] == [base]
    assert found["runs"]["legacy_unversioned"] == [base.as_posix()]
    assert found["runs"]["all_versioned"] is False


def test_loose_files_beside_a_pointer_are_legacy_and_the_run_wins(tmp_path, base):
    _write(base / "arm_sweep_summary.json", _sweep("arm.summary", value=5.0))
    _write(base / "facts.json", {"generation": GEN})
    run_a, _ = _make_run(base, "A", value=1.0)
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found["dirs"] == [base, run_a]
    assert found["runs"]["legacy_unversioned"] == [base.as_posix()]
    facts = certify_mod.load_facts(tmp_path, LINEAGE, found["dirs"])
    assert facts["arms"]["probe"] == 1.0                    # the run, not the loose file


# ----------------------------------- a certificate keeps naming run A

def test_a_certificate_issued_from_run_a_still_names_run_a_after_run_b_exists(tmp_path, base):
    run_a, closed_a = _make_run(base, "A", value=1.0)
    found_a = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    anatomy_motion = __import__("factory.motion.contracts", fromlist=["x"]).load_pair(REPO, "lord-z")
    certificate = cert_mod.issue(
        *anatomy_motion, {}, GEN, source_sha256=SHA, repo_root=REPO,
        evidence_runs=found_a["runs"], artifact="master")
    certificate["lineage_id"] = LINEAGE
    store_mod.write(tmp_path, certificate)
    a_files = _tree(run_a)

    run_b, closed_b = _make_run(base, "B", value=2.0)       # the rerun
    found_b = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found_b["runs"]["runs"][0]["run_id"] == "B"

    stored = store_mod.current(tmp_path, LINEAGE, "master", GEN)
    named = stored["evidence_runs"]["runs"][0]
    assert named["run_id"] == "A"
    assert named["manifest_sha256"] == closed_a["manifest_sha256"] != closed_b["manifest_sha256"]
    assert _tree(run_a) == a_files
    assert runs_mod.verify_run(run_a, named["manifest_sha256"]) == []
    summary = cert_mod.summarise(stored)
    assert summary["evidence_runs"]["runs"][0]["run_id"] == "A"
    assert any("run A manifest" in line for line in cert_mod.human(stored))


def test_certify_motion_records_the_run_that_supplied_its_facts(tmp_path, monkeypatch):
    from factory.avatar import parity as parity_mod
    manifest = certify_mod.load_manifest(REPO, "lord-z")
    candidate = tmp_path / "candidate.blend"
    candidate.write_bytes(b"RUN-EVIDENCE-CANDIDATE")
    sha = parity_mod.sha256_file(candidate)
    monkeypatch.setattr(
        certify_mod, "motion_evidence_dir",
        lambda repo_root, avatar_id, artifact="master": (
            tmp_path / "builds" / "_avatar" / avatar_id / "motion" / "evidence" / artifact))
    named = certify_mod.candidate_evidence_dir(tmp_path, "lord-z", sha)
    run_dir = runs_mod.create_run(named, "RUN-1")
    generation = ledger_mod.generation_id(sha)
    _write(run_dir / "arm_rest.json", _sweep("arm.rest", generation))
    closed = runs_mod.finalize_run(named, run_dir, "RUN-1", REPO, sha,
                                   "candidate", "lord-z", "master", True)
    certificate = certify_mod.certify_motion(
        REPO, manifest, "master", write=False, candidate=candidate)
    runs = certificate["evidence_runs"]
    assert runs["runs"][0]["run_id"] == "RUN-1"
    assert runs["runs"][0]["manifest_sha256"] == closed["manifest_sha256"]
    assert runs["all_versioned"] is True and runs["legacy_unversioned"] == []
    assert "arm.rest" not in certificate["sweeps"]["missing"]


# ------------------------------------------------- the lb_motion driver

def test_lb_motion_measure_writes_a_fresh_run_each_time_and_never_overwrites(tmp_path, monkeypatch):
    import lb_motion
    root = tmp_path / "repo"
    (root / "builds").mkdir(parents=True)
    blend = tmp_path / "cand.blend"
    blend.write_bytes(b"BLEND-BYTES")
    sha = lb_motion.sha256_file(blend)
    calls = []

    monkeypatch.setattr(lb_motion.manifest_mod, "load",
                        lambda path, repo: {"avatar": {"id": "lin"}})
    monkeypatch.setattr(lb_motion.manifest_mod, "manifest_path",
                        lambda repo, avatar: Path(repo) / "manifests" / f"{avatar}.json")
    monkeypatch.setattr(lb_motion, "resolve_master", lambda *a, **k: {
        "blend": blend, "sha256": sha, "generation": "g-master", "link": {}})
    monkeypatch.setattr(lb_motion, "locate_blender",
                        lambda: types.SimpleNamespace(exe=Path("blender.exe")))
    monkeypatch.setattr(lb_motion, "sweep_identity", lambda *a, **k: {
        "anatomy_avatar": "lin", "manifest_path": "m.json"})
    monkeypatch.setattr(lb_motion, "collect_controls", lambda out: {"written": None})

    class _Lease:
        def __init__(self, *a, **k): pass
        def acquire(self): return self
        def release(self): pass
        def __enter__(self): return self.acquire()
        def __exit__(self, *a): self.release(); return False
    monkeypatch.setattr(lb_motion, "WriterLease", _Lease)

    def fake_spawn(**kw):
        out = Path(kw["args"][kw["args"].index("--out") + 1])
        calls.append(out)
        (out / "eye_sweep.json").write_text(
            json.dumps({"sweep": "eye.rest_and_limits", "n": len(calls)}), encoding="utf-8")
        (kw["out_dir"]).mkdir(parents=True, exist_ok=True)
        ran = types.SimpleNamespace(returncode=0, stdout_text='<<<LBMOTION>>>{"a": 1}<<<END>>>')
        return ran, {"command": ["blender"]}, kw["out_dir"] / "child.json"
    monkeypatch.setattr(lb_motion.attest, "spawn_blender", fake_spawn)
    monkeypatch.setattr(lb_motion.attest, "verify_paths", lambda *a: {
        "transaction_attestation": "OK", "transaction_owner": "x",
        "lease_held_across_subprocess": True})

    first = lb_motion.measure(root, "lin", "master", run_id="RA")
    first_files = _tree(Path(first["evidence_dir"]))
    second = lb_motion.measure(root, "lin", "master", run_id="RB")

    assert first["ok"] and second["ok"]
    assert first["evidence_dir"] != second["evidence_dir"]
    assert Path(first["evidence_dir"]).name == "RA" and Path(first["evidence_dir"]).parent.name == "runs"
    assert _tree(Path(first["evidence_dir"])) == first_files      # RA untouched by RB
    base = Path(first["evidence_base"])
    assert json.loads((base / runs_mod.POINTER_NAME).read_text(encoding="utf-8"))["run_id"] == "RB"
    assert [r["run_id"] for r in runs_mod.history(base)] == ["RA", "RB"]
    assert first["run_manifest_sha256"] == runs_mod.history(base)[0]["manifest_sha256"]
    assert runs_mod.verify_run(Path(first["evidence_dir"]), first["run_manifest_sha256"]) == []
    with pytest.raises(SystemExit, match="already exists"):
        lb_motion.measure(root, "lin", "master", run_id="RA")
    assert _tree(Path(first["evidence_dir"])) == first_files


def test_a_lease_refused_measure_leaves_no_run_directory(tmp_path, monkeypatch):
    """A retry loop waiting for the Blender lease created one EMPTY run directory per refused
    attempt (25 on arm-v4). A refused attempt produced no evidence and must leave none."""
    import lb_motion
    from factory.supervisor import lease as lease_mod
    root = tmp_path / "repo"
    (root / "builds").mkdir(parents=True)
    blend = tmp_path / "cand.blend"
    blend.write_bytes(b"BLEND-BYTES")
    sha = lb_motion.sha256_file(blend)
    monkeypatch.setattr(lb_motion.manifest_mod, "load", lambda path, repo: {"avatar": {"id": "lin"}})
    monkeypatch.setattr(lb_motion.manifest_mod, "manifest_path",
                        lambda repo, avatar: Path(repo) / "manifests" / f"{avatar}.json")
    monkeypatch.setattr(lb_motion, "resolve_master", lambda *a, **k: {
        "blend": blend, "sha256": sha, "generation": "g-master", "link": {}})
    monkeypatch.setattr(lb_motion, "locate_blender", lambda: types.SimpleNamespace(exe=Path("blender.exe")))
    monkeypatch.setattr(lb_motion, "sweep_identity", lambda *a, **k: {
        "anatomy_avatar": "lin", "manifest_path": "m.json"})

    class Refuses:
        def __init__(self, *a, **k): pass
        def acquire(self): raise lease_mod.LeaseError("the blender writer lease is already held")
        def release(self): raise AssertionError("released a lease it never held")
    monkeypatch.setattr(lb_motion, "WriterLease", Refuses)

    with pytest.raises(lease_mod.LeaseError):
        lb_motion.measure(root, "lin", "master", run_id="RX")
    with pytest.raises(lease_mod.LeaseError):
        lb_motion.measure(root, "lin", "master", run_id="RY")
    runs = list((root / "builds").rglob("runs/*"))
    assert runs == [], runs
