"""The handmap adoption receipt: eight paths, each ACCEPTED by name or not.

The eight untracked handmap files in the Task 0 intake are prior-session
work. They enter the tree only through a receipt that names each
accepted path with the full hash the intake recorded, an explicit
decision, review and test evidence -- and `verify-handmap-adoption`
rehashes every accepted path and proves the set is dependency-closed by
parsing imports. Omission is never acceptance; a dependency that is
untracked at intake and not accepted refuses.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.components import handmap_adoption as HA  # noqa: E402
from factory.components import mission as M  # noqa: E402

EIGHT = (
    "factory/handmap/chirality.py",
    "factory/handmap/landmark_record.py",
    "factory/handmap/ringchain.py",
    "tests/unit/handmap/conftest.py",
    "tests/unit/handmap/synthetic_hand5.py",
    "tests/unit/handmap/test_chirality.py",
    "tests/unit/handmap/test_landmark_record.py",
    "tests/unit/handmap/test_ringchain.py",
)

SOURCES = {
    "factory/handmap/chirality.py": "import numpy as np\n\ndef sign():\n    return -1\n",
    "factory/handmap/landmark_record.py": "import numpy as np\nfrom factory.handmap import contracts\n",
    "factory/handmap/ringchain.py": "import math\nfrom factory.handmap import HandMapError\n",
    "tests/unit/handmap/conftest.py": "import pytest\n",
    "tests/unit/handmap/synthetic_hand5.py": "import hashlib\n",
    "tests/unit/handmap/test_chirality.py": "from factory.handmap import chirality as ch\n\ndef test_sign():\n    assert ch.sign() == -1\n",
    "tests/unit/handmap/test_landmark_record.py": (
        "from factory.handmap import landmark_record as lr\n"
        "import synthetic_hand5 as sh\nfrom conftest import produce_for\n"),
    "tests/unit/handmap/test_ringchain.py": "from factory.handmap import ringchain as rc\n",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def repo(tmp_path):
    """A tree whose intake binds the eight paths at their live hashes,
    plus one stray untracked path and a tracked package init."""
    for rel, body in SOURCES.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    (tmp_path / "factory/handmap/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "factory/handmap/contracts.py").write_text("", encoding="utf-8")
    (tmp_path / "stray.py").write_text("x = 1\n", encoding="utf-8")
    untracked = [{"path": rel, "sha256": _sha((tmp_path / rel).read_bytes())}
                 for rel in list(SOURCES) + ["stray.py"]]
    record = {"schema": M.INTAKE_RECORD_SCHEMA, "repo_root": str(tmp_path),
              "branch": "m1", "git_sha": "f" * 40, "untracked": untracked}
    rec_path = tmp_path / "builds/_lead/lord-z-intake/t/intake.json"
    rec_path.parent.mkdir(parents=True)
    rec_path.write_bytes(json.dumps(record).encode("utf-8"))
    sel = tmp_path / "runtime/lord-z/active-intake.json"
    sel.parent.mkdir(parents=True)
    sel.write_text(json.dumps({
        "schema": M.INTAKE_SELECTION_SCHEMA,
        "intake_record_path": "builds/_lead/lord-z-intake/t/intake.json",
        "intake_record_sha256": _sha(rec_path.read_bytes())}), encoding="utf-8")
    return tmp_path


GREEN = {"command": ["pytest"], "exit_code": 0, "summary": "8 passed"}


def _record(repo, accept, *, out="contracts/components/lord-z/handmap-adoption.json",
            run_tests=lambda paths, repo_root: dict(GREEN), notes=None):
    return HA.record_adoption(
        repo_root=repo, checkpoint_path="runtime/lord-z/active-intake.json",
        accept_paths=accept, out=repo / out, reviewed_by="canonical Lead",
        review_notes=(notes if notes is not None else {p: "reviewed" for p in accept}),
        run_tests=run_tests)


# --- the allowlist ------------------------------------------------------------------

def test_the_allowlist_is_the_closed_eight_paths():
    assert HA.ALLOWLIST == EIGHT
    assert HA.SCHEMA == "af-handmap-adoption/1"


# --- recording -------------------------------------------------------------------------

def test_a_full_adoption_names_every_path_with_its_intake_hash(repo):
    receipt = _record(repo, EIGHT)
    doc = json.loads((repo / "contracts/components/lord-z/handmap-adoption.json")
                     .read_text(encoding="utf-8"))
    assert doc == receipt
    assert doc["schema"] == HA.SCHEMA
    assert doc["accepted_count"] == 8
    assert doc["accepted_paths"] == sorted(EIGHT)
    for row in doc["decisions"]:
        assert row["decision"] == "ACCEPTED"
        assert row["sha256"] == _sha((repo / row["path"]).read_bytes())
        assert row["review"] == "reviewed"
    assert doc["not_accepted"] == []
    assert doc["test_evidence"]["exit_code"] == 0
    assert doc["intake"]["intake_record_sha256"] == json.loads(
        (repo / "runtime/lord-z/active-intake.json").read_text(encoding="utf-8"))["intake_record_sha256"]
    assert doc["reviewed_by"] == "canonical Lead"
    assert (repo / "contracts/components/lord-z/handmap-adoption.json").read_bytes().count(b"\r") == 0


def test_omission_is_recorded_as_not_accepted_never_assumed(repo):
    accept = ("factory/handmap/chirality.py", "tests/unit/handmap/test_chirality.py")
    doc = _record(repo, accept)
    assert doc["accepted_paths"] == sorted(accept)
    omitted = {row["path"]: row for row in doc["not_accepted"]}
    assert set(omitted) == set(EIGHT) - set(accept)
    assert all(row["decision"] == "NOT_ACCEPTED" for row in omitted.values())
    assert all("omission" in row["why"] for row in omitted.values())


def test_a_path_outside_the_allowlist_refuses_even_when_in_the_intake(repo):
    with pytest.raises(HA.HandmapAdoptionError, match="stray.py"):
        _record(repo, ("factory/handmap/chirality.py", "stray.py"))
    assert not (repo / "contracts/components/lord-z/handmap-adoption.json").exists()


def test_a_path_absent_from_the_intake_refuses(repo):
    intake = repo / "builds/_lead/lord-z-intake/t/intake.json"
    doc = json.loads(intake.read_text(encoding="utf-8"))
    doc["untracked"] = [r for r in doc["untracked"] if r["path"] != "factory/handmap/ringchain.py"]
    intake.write_bytes(json.dumps(doc).encode("utf-8"))
    sel = repo / "runtime/lord-z/active-intake.json"
    sel.write_text(json.dumps({
        "schema": M.INTAKE_SELECTION_SCHEMA,
        "intake_record_path": "builds/_lead/lord-z-intake/t/intake.json",
        "intake_record_sha256": _sha(intake.read_bytes())}), encoding="utf-8")
    with pytest.raises(HA.HandmapAdoptionError, match="ringchain.py"):
        _record(repo, ("factory/handmap/ringchain.py",))


def test_a_changed_file_refuses(repo):
    (repo / "factory/handmap/chirality.py").write_text("changed\n", encoding="utf-8")
    with pytest.raises(HA.HandmapAdoptionError, match="chirality.py"):
        _record(repo, ("factory/handmap/chirality.py",))


def test_an_empty_acceptance_refuses(repo):
    with pytest.raises(HA.HandmapAdoptionError, match="no path"):
        _record(repo, ())


def test_a_red_adopted_suite_refuses_and_writes_nothing(repo):
    red = lambda paths, repo_root: {"command": ["pytest"], "exit_code": 1,  # noqa: E731
                                    "summary": "1 failed"}
    with pytest.raises(HA.HandmapAdoptionError, match="exit"):
        _record(repo, EIGHT, run_tests=red)
    assert not (repo / "contracts/components/lord-z/handmap-adoption.json").exists()


def test_the_test_runner_receives_only_accepted_test_paths(repo):
    seen = {}

    def spy(paths, repo_root):
        seen["paths"] = list(paths)
        return dict(GREEN)
    _record(repo, EIGHT, run_tests=spy)
    assert seen["paths"] == ["tests/unit/handmap/test_chirality.py",
                             "tests/unit/handmap/test_landmark_record.py",
                             "tests/unit/handmap/test_ringchain.py"]


def test_a_missing_review_note_refuses(repo):
    with pytest.raises(HA.HandmapAdoptionError, match="review"):
        _record(repo, ("factory/handmap/chirality.py",), notes={})


def test_the_receipt_is_published_exclusively(repo):
    _record(repo, EIGHT)
    with pytest.raises(HA.HandmapAdoptionError, match="exists"):
        _record(repo, EIGHT)


# --- closure at record time ------------------------------------------------------------

def test_accepting_a_test_without_its_untracked_dependency_refuses(repo):
    with pytest.raises(HA.HandmapAdoptionError, match="chirality.py"):
        _record(repo, ("tests/unit/handmap/test_chirality.py",))


def test_bare_helper_imports_inside_the_test_dir_are_dependencies(repo):
    with pytest.raises(HA.HandmapAdoptionError) as exc:
        _record(repo, ("factory/handmap/landmark_record.py",
                       "tests/unit/handmap/test_landmark_record.py"))
    assert "synthetic_hand5.py" in str(exc.value) or "conftest.py" in str(exc.value)


def test_a_tracked_dependency_is_not_required_in_the_receipt(repo):
    """`landmark_record` imports `factory.handmap.contracts`, tracked at
    intake: closure is about the intake's UNTRACKED files only."""
    doc = _record(repo, ("factory/handmap/landmark_record.py",))
    deps = doc["decisions"][0]["dependencies"]
    assert "factory/handmap/contracts.py" in deps["tracked"]
    assert deps["untracked_at_intake"] == []


# --- verification ------------------------------------------------------------------------

def test_verify_rehashes_and_reports_the_accepted_set(repo):
    _record(repo, EIGHT)
    report = HA.verify_adoption(repo / "contracts/components/lord-z/handmap-adoption.json",
                                repo_root=repo)
    assert report["result"] == "VERIFIED" and report["schema"] == HA.SCHEMA
    assert report["accepted_paths"] == sorted(EIGHT)
    assert report["accepted_count"] == 8


def test_verify_refuses_a_changed_file_that_git_does_not_track(repo):
    _record(repo, EIGHT)
    (repo / "factory/handmap/ringchain.py").write_text("changed\n", encoding="utf-8")
    with pytest.raises(HA.HandmapAdoptionError, match="ringchain.py"):
        HA.verify_adoption(repo / "contracts/components/lord-z/handmap-adoption.json",
                           repo_root=repo, tracked=lambda rel: False)


def test_verify_reports_a_tracked_file_that_evolved_after_adoption(repo):
    """The receipt records the adoption event; once committed, the file
    is git's to version. It is reported, not refused."""
    _record(repo, EIGHT)
    (repo / "factory/handmap/ringchain.py").write_text("changed\n", encoding="utf-8")
    report = HA.verify_adoption(
        repo / "contracts/components/lord-z/handmap-adoption.json",
        repo_root=repo, tracked=lambda rel: rel == "factory/handmap/ringchain.py")
    assert report["result"] == "VERIFIED"
    assert report["paths"]["factory/handmap/ringchain.py"]["status"] == "TRACKED_EVOLVED"
    assert report["paths"]["factory/handmap/chirality.py"]["status"] == "AT_ADOPTION_HASH"


def test_verify_refuses_a_receipt_hash_that_is_not_the_intake_hash(repo):
    _record(repo, EIGHT)
    path = repo / "contracts/components/lord-z/handmap-adoption.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["decisions"][0]["sha256"] = "e" * 64
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(HA.HandmapAdoptionError, match="intake"):
        HA.verify_adoption(path, repo_root=repo, tracked=lambda rel: True)


def test_verify_refuses_a_receipt_whose_closure_was_edited_open(repo):
    _record(repo, EIGHT)
    path = repo / "contracts/components/lord-z/handmap-adoption.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["decisions"] = [r for r in doc["decisions"]
                        if r["path"] != "factory/handmap/chirality.py"]
    doc["accepted_paths"] = [p for p in doc["accepted_paths"]
                             if p != "factory/handmap/chirality.py"]
    doc["accepted_count"] = 7
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(HA.HandmapAdoptionError, match="chirality.py"):
        HA.verify_adoption(path, repo_root=repo)


def test_verify_refuses_an_unexpected_or_unallowlisted_path(repo):
    _record(repo, EIGHT)
    path = repo / "contracts/components/lord-z/handmap-adoption.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["decisions"].append({"path": "stray.py", "sha256": _sha(b"x = 1\n"),
                             "decision": "ACCEPTED", "review": "r",
                             "dependencies": {"tracked": [], "untracked_at_intake": []}})
    doc["accepted_paths"] = sorted(doc["accepted_paths"] + ["stray.py"])
    doc["accepted_count"] = 9
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(HA.HandmapAdoptionError, match="stray.py"):
        HA.verify_adoption(path, repo_root=repo)


def test_verify_with_staged_closure_requires_every_accepted_path_in_the_index(repo):
    _record(repo, EIGHT)
    path = repo / "contracts/components/lord-z/handmap-adoption.json"
    staged = set(EIGHT) - {"tests/unit/handmap/synthetic_hand5.py"}
    with pytest.raises(HA.HandmapAdoptionError, match="synthetic_hand5.py"):
        HA.verify_adoption(path, repo_root=repo, require_staged_closure=True,
                           staged=lambda: staged, tracked=lambda rel: False)
    report = HA.verify_adoption(path, repo_root=repo, require_staged_closure=True,
                                staged=lambda: set(EIGHT), tracked=lambda rel: False)
    assert report["staged_closure"] == "VERIFIED"
    # already committed counts as carried
    report = HA.verify_adoption(path, repo_root=repo, require_staged_closure=True,
                                staged=lambda: staged,
                                tracked=lambda rel: rel.endswith("synthetic_hand5.py"))
    assert report["staged_closure"] == "VERIFIED"


# --- the real adoption, in a clean tree of committed files ------------------------

REAL_RECEIPT = REPO_ROOT / "contracts/components/lord-z/handmap-adoption.json"


def test_the_real_receipt_verifies_against_the_live_intake():
    if not REAL_RECEIPT.is_file():
        pytest.skip("the handmap adoption has not been recorded yet")
    report = HA.verify_adoption(REAL_RECEIPT, repo_root=REPO_ROOT)
    assert report["result"] == "VERIFIED"
    assert set(report["accepted_paths"]) <= set(EIGHT)


def test_the_adopted_suite_passes_in_a_clean_tree_of_committed_files(tmp_path):
    """`git archive HEAD` of the handmap directories plus ONLY the
    receipt's accepted paths, run with the clean tree first on sys.path
    so `factory.handmap` resolves there and not in this checkout."""
    if not REAL_RECEIPT.is_file():
        pytest.skip("the handmap adoption has not been recorded yet")
    doc = json.loads(REAL_RECEIPT.read_text(encoding="utf-8"))
    clean = tmp_path / "clean"
    clean.mkdir()
    archive = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD", "factory/handmap",
         "tests/unit/handmap", "tests/conftest.py", "contracts/hand-landmarks",
         "pyproject.toml", "factory/__init__.py", "tools/af/evidencebarrier.py",
         "tools/af/evidenceseal.py"],
        cwd=REPO_ROOT, capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(clean)], input=archive.stdout, check=True)
    # a path still at its adoption hash comes from the working tree (it
    # may not be committed yet); a path that evolved under git comes
    # from HEAD with the archive, never from the working tree
    report = HA.verify_adoption(REAL_RECEIPT, repo_root=REPO_ROOT)
    for rel in doc["accepted_paths"]:
        if report["paths"][rel]["status"] != "AT_ADOPTION_HASH":
            continue
        target = clean / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO_ROOT / rel).read_bytes())
    (clean / "tests/unit/handmap/test_adoption.py").unlink(missing_ok=True)
    for rel in EIGHT:
        if rel not in doc["accepted_paths"]:
            assert not (clean / rel).exists(), f"{rel} is in HEAD without a receipt"
    env = dict(os.environ, PYTHONPATH=str(clean))
    where = subprocess.run(
        [sys.executable, "-c", "import factory.handmap.chirality as c; print(c.__file__)"],
        cwd=clean, capture_output=True, text=True, env=env)
    assert where.returncode == 0, where.stderr
    assert Path(where.stdout.strip()).resolve().is_relative_to(clean.resolve())
    run = subprocess.run(
        [sys.executable, "-m", "pytest", *doc["test_evidence"]["paths"], "-q",
         "-p", "no:cacheprovider"],
        cwd=clean, capture_output=True, text=True, env=env, timeout=600)
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-2000:]
    assert " passed" in run.stdout


# --- the CLI verbs -----------------------------------------------------------------------

def test_the_cli_records_and_verifies_an_adoption(repo, capsys, monkeypatch):
    sys.path.insert(0, str(REPO_ROOT / "tools" / "af"))
    import lord_z_components as CLI
    monkeypatch.setattr(CLI, "REPO_ROOT", repo)
    monkeypatch.setattr(HA, "default_test_runner", lambda paths, root: dict(GREEN))
    out = repo / "contracts/components/lord-z/handmap-adoption.json"
    argv = ["record-handmap-adoption", "--intake-checkpoint",
            "runtime/lord-z/active-intake.json", "--out", str(out),
            "--reviewed-by", "canonical Lead"]
    for rel in EIGHT:
        argv += ["--accept-path", rel, "--review-note", f"{rel}=read in full"]
    assert CLI.main(argv) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["result"] == "RECORDED" and doc["accepted_count"] == 8
    assert CLI.main(["verify-handmap-adoption", "--receipt", str(out), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == HA.SCHEMA and report["result"] == "VERIFIED"
    assert report["accepted_paths"] == sorted(EIGHT)
    # a note for an unaccepted path, or a missing note, refuses
    assert CLI.main(argv[:-2] + ["--review-note", "stray.py=x"]) == 1
    capsys.readouterr()


def test_the_cli_refuses_a_note_without_a_path_and_reports_the_staged_closure(
        repo, capsys, monkeypatch):
    sys.path.insert(0, str(REPO_ROOT / "tools" / "af"))
    import lord_z_components as CLI
    monkeypatch.setattr(CLI, "REPO_ROOT", repo)
    monkeypatch.setattr(HA, "default_test_runner", lambda paths, root: dict(GREEN))
    out = repo / "contracts/components/lord-z/handmap-adoption.json"
    rc = CLI.main(["record-handmap-adoption", "--intake-checkpoint",
                   "runtime/lord-z/active-intake.json", "--out", str(out),
                   "--accept-path", "factory/handmap/chirality.py",
                   "--review-note", "not-a-path-note"])
    assert rc == 2
    capsys.readouterr()
    rc = CLI.main(["record-handmap-adoption", "--intake-checkpoint",
                   "runtime/lord-z/active-intake.json", "--out", str(out),
                   "--accept-path", "factory/handmap/chirality.py",
                   "--review-note", "factory/handmap/chirality.py=ok"])
    assert rc == 0
    capsys.readouterr()
    monkeypatch.setattr(HA, "_staged_paths", lambda root: set())
    rc = CLI.main(["verify-handmap-adoption", "--receipt", str(out),
                   "--require-staged-dependency-closure"])
    assert rc == 1 and "not staged" in capsys.readouterr().out
