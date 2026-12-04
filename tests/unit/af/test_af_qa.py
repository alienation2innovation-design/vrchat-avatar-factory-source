"""AF-A0C clean-room QA on real (throwaway) git repos: commit-based
auditing, manifest binding, hostile refusal/detection cases, the
two-rebuild determinism gate, the pinned Trimesh layer and the review
pack contract — all without Blender (the python-kind recipe drives the
same pipeline; the Blender path is proven by the integration
acceptance)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import broker
import manifest as af
import qa
from factory.gitenv import git_env

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _git(repo: Path, *args: str, cwd: Path | None = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd or repo), "-c", "user.name=af-test",
         "-c", "user.email=af@test", *args],
        capture_output=True, text=True, timeout=60,
        env=git_env())
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "specs").mkdir(parents=True)
    (repo / "specs" / "input.json").write_text('{"seed": 1}\n',
                                               encoding="utf-8")
    (repo / "vendor").mkdir()
    (repo / "vendor" / "pinned.txt").write_text("pin\n", encoding="utf-8")
    (repo / "tracked.txt").write_text("hello\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


CAND = "lb1x-candidate-t"
QA_TASK = "qa-lb1x-candidate-t"

# The fake candidate build: a deterministic tetrahedron fixture that
# writes exactly the evidence contract clean_room.py writes (python
# build kind — same audit pipeline, no Blender needed).
BUILD_SCRIPT = '''\
import argparse, hashlib, json, os
from pathlib import Path

VERTS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
         (0.0, 0.0, 1.0)]
TRIS = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
VIEWS = ["front", "front_threequarter", "side", "back",
         "front_silhouette", "side_silhouette", "front_wireframe",
         "threequarter_wireframe"]


def vertex_digest():
    d = hashlib.sha256()
    for x, y, z in VERTS:
        d.update(("%.6f,%.6f,%.6f;" % (x, y, z)).encode("ascii"))
    return d.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recipe")
    p.add_argument("--checkout")
    p.add_argument("--out")
    p.add_argument("--review-dir", default=None)
    a, _ = p.parse_known_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fp = {"fingerprint_version": "af-qa-fingerprint-0.1.0",
          "mesh": {"name": "QAFixture", "vertex_count": len(VERTS),
                   "triangle_count": len(TRIS),
                   "vertex_digest": vertex_digest()},
          "armature": None}
    nondet = os.environ.get("QA_TEST_NONDET_FILE")
    if nondet:
        counter = Path(nondet)
        count = int(counter.read_text()) if counter.exists() else 0
        counter.write_text(str(count + 1))
        fp["mesh"]["nondet_witness"] = count
    (out / "fingerprint.json").write_text(
        json.dumps(fp, indent=2, sort_keys=True) + "\\n")
    lines = ["ply", "format ascii 1.0", "element vertex 4",
             "property float x", "property float y", "property float z",
             "element face 4",
             "property list uchar int vertex_indices", "end_header"]
    lines += ["%.6f %.6f %.6f" % v for v in VERTS]
    lines += ["3 %d %d %d" % t for t in TRIS]
    (out / "mesh.ply").write_text("\\n".join(lines) + "\\n")
    checks = {"mesh_checks": [{"name": "fixture_static_battery",
                               "ok": True, "expected": True,
                               "actual": True}],
              "pose_checks": []}
    (out / "checks.json").write_text(
        json.dumps(checks, indent=2, sort_keys=True) + "\\n")
    if a.review_dir:
        rd = Path(a.review_dir)
        rd.mkdir(parents=True, exist_ok=True)
        omit = os.environ.get("QA_TEST_OMIT_VIEW")
        views = {}
        for name in VIEWS:
            if name == omit:
                continue
            (rd / (name + ".png")).write_bytes(
                b"\\x89PNG-fixture-" + name.encode())
            views[name] = {"file": name + ".png", "mode": "fixture",
                           "camera": {}}
        (rd / "review-pack.json").write_text(json.dumps(
            {"pack_version": "af-qa-pack-0.1.0", "task_id": "fixture",
             "resolution": 1024, "engine": "FIXTURE", "views": views},
            indent=2, sort_keys=True) + "\\n")


main()
'''


def make_candidate_manifest(repo: Path, task_id: str = CAND) -> dict:
    base = _git(repo, "rev-parse", "HEAD")
    m = {
        "schema_version": "af-task-0.1.0",
        "task_id": task_id,
        "milestone": "AF-A0C-TEST",
        "role": "candidate-worker",
        "status": "assigned",
        "base_sha": base,
        "branch": f"agents/{task_id}",
        "worktree_path": f"worktrees/{task_id}",
        "owned_paths": [f"builds/_agents/{task_id}/",
                        f"agents/candidates/{task_id}/"],
        "forbidden_paths": ["vendor/"],
        "input_artifact_hashes": {},
        "output_namespace": f"builds/_agents/{task_id}/",
        "required_outputs": [f"builds/_agents/{task_id}/result.json"],
        "required_tests": [],
        "canonical_write": False,
        "completion_commit": None,
        "created_resources": [],
        "qa_status": "pending",
        "integration_status": "pending",
    }
    tasks = repo / "agents" / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    (tasks / f"{task_id}.json").write_text(json.dumps(m, indent=2) + "\n",
                                           encoding="utf-8")
    return m


def make_qa_manifest(repo: Path, qa_id: str = QA_TASK) -> dict:
    base = _git(repo, "rev-parse", "HEAD")
    m = {
        "schema_version": "af-task-0.1.0",
        "task_id": qa_id,
        "milestone": "AF-A0C-TEST",
        "role": "qa-auditor",
        "status": "assigned",
        "base_sha": base,
        "branch": f"agents/{qa_id}",
        "worktree_path": f"worktrees/{qa_id}",
        "owned_paths": [f"builds/_agents/{qa_id}/"],
        "forbidden_paths": [],
        "input_artifact_hashes": {},
        "output_namespace": f"builds/_agents/{qa_id}/",
        "required_outputs": [f"builds/_agents/{qa_id}/audit.json"],
        "required_tests": [],
        "canonical_write": False,
        "completion_commit": None,
        "created_resources": [],
        "qa_status": "pending",
        "integration_status": "pending",
    }
    (repo / "agents" / "tasks" / f"{qa_id}.json").write_text(
        json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return m


def recipe_doc(task_id: str = CAND) -> dict:
    return {
        "recipe_version": "af-qa-recipe-0.1.0",
        "task_id": task_id,
        "build": {"kind": "python",
                  "script": f"agents/candidates/{task_id}/build.py",
                  "args": []},
        "mesh_object": "QAFixture",
        "armature_object": None,
        "poses": [],
        "checks": {"expected_boundary_edges": 0,
                   "expect_watertight": True},
    }


def finish_candidate(repo: Path, task_id: str = CAND) -> str:
    """Prepare, commit recipe+build script on the branch, produce the
    claimed output, finish. Returns the completion commit."""
    broker.prepare(task_id, repo)
    worktree = repo / "worktrees" / task_id
    src = worktree / "agents" / "candidates" / task_id
    src.mkdir(parents=True)
    (src / "qa.recipe.json").write_text(
        json.dumps(recipe_doc(task_id), indent=2) + "\n", encoding="utf-8")
    (src / "build.py").write_text(BUILD_SCRIPT, encoding="utf-8")
    _git(repo, "add", "-A", cwd=worktree)
    _git(repo, "commit", "-q", "-m", f"{task_id}: fixture work",
         cwd=worktree)
    ns = repo / "builds" / "_agents" / task_id
    (ns / "result.json").write_text('{"result": "fixture"}\n',
                                    encoding="utf-8")
    completion = broker.finish(task_id, repo)
    return completion["commit"]


@pytest.fixture()
def repo(tmp_path):
    return make_repo(tmp_path)


@pytest.fixture()
def finished(repo):
    make_candidate_manifest(repo)
    commit = finish_candidate(repo)
    make_qa_manifest(repo)
    return commit


def audit_checks(doc: dict) -> dict:
    return {c["check"]: c["status"] for c in doc["checks"]}


# ---- the happy path ------------------------------------------------------

def test_full_audit_is_eligible_with_complete_provenance(repo, finished):
    doc = qa.audit(QA_TASK, CAND, repo_root=repo)
    assert doc["verdict"] == qa.ELIGIBLE
    statuses = audit_checks(doc)
    assert set(statuses.values()) == {"pass"}
    # complete provenance
    assert doc["base_sha"] == json.loads(
        (repo / "agents/tasks" / f"{CAND}.json").read_text())["base_sha"]
    assert doc["candidate_sha"] == finished
    assert doc["candidate_manifest_sha256"] == hashlib.sha256(
        (repo / "agents/tasks" / f"{CAND}.json").read_bytes()).hexdigest()
    assert doc["versions"]["qa"] == qa.QA_VERSION
    assert doc["versions"]["recipe"] == qa.RECIPE_VERSION
    assert doc["versions"]["trimesh_numpy"]["rebuild1"]["trimesh"] \
        == qa.TRIMESH_PIN
    fps = doc["rebuild_fingerprints"]
    assert fps["rebuild1"] == fps["rebuild2"] and fps["rebuild1"]
    assert len(doc["outputs"]["render_paths"]) == len(qa.REQUIRED_VIEWS)
    assert doc["started_utc"] and doc["finished_utc"]
    # evidence written only inside the auditor namespace
    audit_path = repo / "builds/_agents" / QA_TASK / "audit.json"
    assert audit_path.is_file()
    assert json.loads(audit_path.read_text())["verdict"] == qa.ELIGIBLE
    # both clean-room checkouts existed and were detached at the commit
    for r in (1, 2):
        assert (repo / "builds/_agents" / QA_TASK / f"rebuild{r}"
                / "out" / "fingerprint.json").is_file()


def test_cleanup_removes_checkouts_keeps_evidence(repo, finished):
    qa.audit(QA_TASK, CAND, repo_root=repo)
    ns = repo / "builds/_agents" / QA_TASK
    assert (ns / "rebuild1" / "checkout").exists()
    result = qa.cleanup(QA_TASK, repo_root=repo)
    assert len(result["removed"]) == 2
    assert not (ns / "rebuild1" / "checkout").exists()
    assert (ns / "audit.json").is_file()
    assert (ns / "rebuild1" / "out" / "fingerprint.json").is_file()
    assert (ns / "review" / "review-pack.json").is_file()


# ---- hostile case 1: manifest drift after prepare ------------------------

def test_broker_run_and_finish_refuse_manifest_drift(repo):
    m = make_candidate_manifest(repo)
    broker.prepare(CAND, repo)
    manifest_path = repo / "agents/tasks" / f"{CAND}.json"
    m["notes"] = "drifted after prepare"
    manifest_path.write_text(json.dumps(m, indent=2) + "\n",
                             encoding="utf-8")
    with pytest.raises(broker.BrokerError, match="manifest drift"):
        broker.run_job(CAND, [sys.executable, "-c", "pass"], repo)
    with pytest.raises(broker.BrokerError, match="manifest drift"):
        broker.finish(CAND, repo)


def test_audit_refuses_manifest_drift(repo, finished):
    manifest_path = repo / "agents/tasks" / f"{CAND}.json"
    m = json.loads(manifest_path.read_text())
    m["notes"] = "drifted after finish"
    manifest_path.write_text(json.dumps(m, indent=2) + "\n",
                             encoding="utf-8")
    with pytest.raises(qa.QAError, match="manifest drift"):
        qa.audit(QA_TASK, CAND, repo_root=repo)
    assert not (repo / "builds/_agents" / QA_TASK / "audit.json").exists()


# ---- hostile case 2: wrong candidate ancestry ----------------------------

def test_audit_fails_wrong_ancestry(repo, finished):
    # a lying worker: forge a parentless commit carrying the same tree
    # and point branch + state at it
    tree = _git(repo, "rev-parse", f"{finished}^{{tree}}")
    orphan = _git(repo, "commit-tree", tree, "-m", "orphan evidence")
    _git(repo, "worktree", "remove", "--force",
         str(repo / "worktrees" / CAND))
    _git(repo, "branch", "-f", f"agents/{CAND}", orphan)
    state_path = repo / "builds/_agents" / CAND / "task.state.json"
    state = json.loads(state_path.read_text())
    state["completion"]["commit"] = orphan
    state_path.write_text(json.dumps(state, indent=2) + "\n",
                          encoding="utf-8")
    doc = qa.audit(QA_TASK, CAND, repo_root=repo)
    assert doc["verdict"] == qa.FAIL
    statuses = audit_checks(doc)
    assert statuses["ancestry"] == "fail"
    assert statuses["rebuild_1"] == "skipped"
    assert statuses["determinism_replay"] == "skipped"


# ---- hostile case 3: ambiguous dirty/uncommitted candidate state ---------

def test_audit_refuses_dirty_candidate_worktree(repo, finished):
    worktree = repo / "worktrees" / CAND
    (worktree / "tracked.txt").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(qa.QAError, match="uncommitted"):
        qa.audit(QA_TASK, CAND, repo_root=repo)
    assert not (repo / "builds/_agents" / QA_TASK).exists()


def test_audit_refuses_commits_after_finish(repo, finished):
    worktree = repo / "worktrees" / CAND
    extra = worktree / "agents" / "candidates" / CAND / "late.txt"
    extra.write_text("post-finish work\n", encoding="utf-8")
    _git(repo, "add", "-A", cwd=worktree)
    _git(repo, "commit", "-q", "-m", "after finish", cwd=worktree)
    with pytest.raises(qa.QAError, match="ambiguous"):
        qa.audit(QA_TASK, CAND, repo_root=repo)


# ---- hostile case 4: protected-path modification -------------------------

def test_audit_detects_protected_and_out_of_scope_changes(repo):
    make_candidate_manifest(repo)
    broker.prepare(CAND, repo)
    worktree = repo / "worktrees" / CAND
    src = worktree / "agents" / "candidates" / CAND
    src.mkdir(parents=True)
    (src / "qa.recipe.json").write_text(
        json.dumps(recipe_doc(), indent=2) + "\n", encoding="utf-8")
    (src / "build.py").write_text(BUILD_SCRIPT, encoding="utf-8")
    # the hostile part: the commit also rewrites pinned vendor state
    (worktree / "vendor" / "pinned.txt").write_text("evil\n",
                                                    encoding="utf-8")
    _git(repo, "add", "-A", cwd=worktree)
    _git(repo, "commit", "-q", "-m", "touches protected state",
         cwd=worktree)
    commit = _git(repo, "rev-parse", "HEAD", cwd=worktree)
    # broker.finish would already refuse this diff; a lying worker
    # forges its state instead — QA must catch it from the commit
    state_path = repo / "builds/_agents" / CAND / "task.state.json"
    state = json.loads(state_path.read_text())
    state["completion"] = {"commit": commit, "output_hashes": {}}
    state_path.write_text(json.dumps(state, indent=2) + "\n",
                          encoding="utf-8")
    make_qa_manifest(repo)
    doc = qa.audit(QA_TASK, CAND, repo_root=repo)
    assert doc["verdict"] == qa.FAIL
    statuses = audit_checks(doc)
    assert statuses["diff_scope"] == "fail"
    assert statuses["protected_paths"] == "fail"
    detail = next(c["detail"] for c in doc["checks"]
                  if c["check"] == "protected_paths")
    assert detail["violations"][0]["path"] == "vendor/pinned.txt"
    assert statuses["rebuild_1"] == "skipped"


# ---- hostile case 5: manually tampered worker artifact -------------------

def test_audit_detects_tampered_worker_artifact(repo, finished):
    tampered = repo / "builds/_agents" / CAND / "result.json"
    tampered.write_text('{"result": "tampered after finish"}\n',
                        encoding="utf-8")
    doc = qa.audit(QA_TASK, CAND, repo_root=repo)
    assert doc["verdict"] == qa.FAIL
    statuses = audit_checks(doc)
    assert statuses["worker_output_claims"] == "fail"
    detail = next(c["detail"] for c in doc["checks"]
                  if c["check"] == "worker_output_claims")
    rel = f"builds/_agents/{CAND}/result.json"
    assert detail[rel]["verified"] is False


def test_audit_detects_tampered_worker_fingerprint_claim(repo, finished):
    claim = repo / "builds/_agents" / CAND / "fingerprint.json"
    claim.write_text(json.dumps({"mesh": {"vertex_count": 999}}) + "\n",
                     encoding="utf-8")
    doc = qa.audit(QA_TASK, CAND, repo_root=repo)
    assert doc["verdict"] == qa.FAIL
    assert audit_checks(doc)["worker_fingerprint_claim"] == "fail"


# ---- hostile case 6: first vs second rebuild mismatch --------------------

def test_audit_fails_nondeterministic_rebuilds(repo, finished, tmp_path,
                                               monkeypatch):
    monkeypatch.setenv("QA_TEST_NONDET_FILE",
                       str(tmp_path / "nondet-counter.txt"))
    doc = qa.audit(QA_TASK, CAND, repo_root=repo)
    assert doc["verdict"] == qa.FAIL
    statuses = audit_checks(doc)
    assert statuses["determinism_replay"] == "fail"
    fps = doc["rebuild_fingerprints"]
    assert fps["rebuild1"] != fps["rebuild2"]


# ---- hostile cases 7 + 8: QA write attempts are refused ------------------

def test_guard_refuses_candidate_source_writes(repo, finished):
    qa_m, _ = qa.load_qa_task(QA_TASK, repo)
    for target in (f"worktrees/{CAND}/tracked.txt",
                   f"agents/candidates/{CAND}/build.py",
                   f"builds/_agents/{CAND}/result.json",
                   f"agents/tasks/{CAND}.json"):
        with pytest.raises(qa.QAError, match="write refused"):
            qa.guard_write(qa_m, target, repo)


def test_guard_refuses_canonical_and_protected_writes(repo, finished):
    qa_m, _ = qa.load_qa_task(QA_TASK, repo)
    for target in ("config/factory.toml",
                   "assets/REGISTRY.json",
                   "vendor/pinned.txt",
                   "blender_scripts/builder/v2/data/production_base/"
                   "provenance.json",
                   "blender_scripts/authoring/promote_base.py"):
        with pytest.raises(qa.QAError, match="write refused"):
            qa.guard_write(qa_m, target, repo)
    outside = Path(repo).parent / "outside.txt"
    with pytest.raises(qa.QAError, match="outside the repo root"):
        qa.guard_write(qa_m, outside, repo)


def test_guard_allows_only_own_namespace(repo, finished):
    qa_m, _ = qa.load_qa_task(QA_TASK, repo)
    allowed = qa.guard_write(
        qa_m, f"builds/_agents/{QA_TASK}/rebuild1/out/x.json", repo)
    assert str(allowed).startswith(str(Path(repo).resolve()))


# ---- hostile case 9: audit namespace/resource collision ------------------

def test_second_audit_of_claimed_namespace_is_refused(repo, finished):
    qa.audit(QA_TASK, CAND, repo_root=repo)
    with pytest.raises(qa.QAError, match="fresh claim"):
        qa.audit(QA_TASK, CAND, repo_root=repo)


def test_conflicting_qa_manifest_is_refused_before_mutation(repo,
                                                            finished):
    rogue = make_qa_manifest(repo, "qa-rogue")
    rogue["output_namespace"] = f"builds/_agents/{QA_TASK}/"
    rogue["owned_paths"] = [f"builds/_agents/{QA_TASK}/"]
    (repo / "agents/tasks/qa-rogue.json").write_text(
        json.dumps(rogue, indent=2) + "\n", encoding="utf-8")
    with pytest.raises((qa.QAError, af.TaskManifestError)):
        qa.audit("qa-rogue", CAND, repo_root=repo)
    assert not (repo / "builds/_agents" / QA_TASK / "qa.state.json"
                ).exists()


# ---- hostile case 10: incomplete review pack -----------------------------

def test_audit_fails_incomplete_review_pack(repo, finished, monkeypatch):
    monkeypatch.setenv("QA_TEST_OMIT_VIEW", "back")
    doc = qa.audit(QA_TASK, CAND, repo_root=repo)
    assert doc["verdict"] == qa.FAIL
    statuses = audit_checks(doc)
    assert statuses["review_pack"] == "fail"
    detail = next(c["detail"] for c in doc["checks"]
                  if c["check"] == "review_pack")
    assert "back" in detail["missing"]


# ---- refusals: unbrokered / unfinished candidates ------------------------

def test_audit_refuses_candidate_without_broker_state(repo):
    make_candidate_manifest(repo)
    make_qa_manifest(repo)
    with pytest.raises(qa.QAError, match="no broker state"):
        qa.audit(QA_TASK, CAND, repo_root=repo)


def test_audit_refuses_candidate_without_completion(repo):
    make_candidate_manifest(repo)
    broker.prepare(CAND, repo)
    make_qa_manifest(repo)
    with pytest.raises(qa.QAError, match="no completion commit"):
        qa.audit(QA_TASK, CAND, repo_root=repo)


def test_audit_refuses_self_audit_and_wrong_role(repo, finished):
    with pytest.raises(qa.QAError, match="role"):
        qa.audit(CAND, CAND, repo_root=repo)


def test_audit_refuses_recipe_outside_candidate_ownership(repo, finished):
    with pytest.raises(qa.QAError, match="outside the candidate's"):
        qa.audit(QA_TASK, CAND, recipe_path="tracked.txt", repo_root=repo)


# ---- three independent audits coexist ------------------------------------

def test_three_audits_coexist_without_collisions(repo):
    letters = ("a", "b", "c")
    for letter in letters:
        make_candidate_manifest(repo, f"lb1x-cand-{letter}")
    for letter in letters:
        finish_candidate(repo, f"lb1x-cand-{letter}")
        make_qa_manifest(repo, f"qa-lb1x-cand-{letter}")
    docs = {letter: qa.audit(f"qa-lb1x-cand-{letter}",
                             f"lb1x-cand-{letter}", repo_root=repo)
            for letter in letters}
    for letter, doc in docs.items():
        assert doc["verdict"] == qa.ELIGIBLE, letter
        ns = repo / "builds/_agents" / f"qa-lb1x-cand-{letter}"
        assert (ns / "audit.json").is_file()
    # disjoint namespaces, disjoint checkouts, all still present
    checkouts = {letter: repo / "builds/_agents" / f"qa-lb1x-cand-{letter}"
                 / "rebuild1" / "checkout" for letter in letters}
    assert all(path.exists() for path in checkouts.values())
    for letter in letters:
        qa.cleanup(f"qa-lb1x-cand-{letter}", repo_root=repo)
    assert not any(path.exists() for path in checkouts.values())


# ---- trimesh layer unit surface ------------------------------------------

def test_trimesh_qa_is_read_only_and_correspondence_preserving(tmp_path):
    verts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
             (0.0, 0.0, 1.0)]
    tris = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    digest = hashlib.sha256()
    for v in verts:
        digest.update(("%.6f,%.6f,%.6f;" % v).encode("ascii"))
    fingerprint = {"mesh": {"vertex_count": 4, "triangle_count": 4,
                            "vertex_digest": digest.hexdigest()}}
    ply = tmp_path / "mesh.ply"
    lines = ["ply", "format ascii 1.0", "element vertex 4",
             "property float x", "property float y", "property float z",
             "element face 4", "property list uchar int vertex_indices",
             "end_header"]
    lines += ["%.6f %.6f %.6f" % v for v in verts]
    lines += ["3 %d %d %d" % t for t in tris]
    ply.write_text("\n".join(lines) + "\n", encoding="ascii")
    before = hashlib.sha256(ply.read_bytes()).hexdigest()
    result = qa.trimesh_qa(fingerprint, ply, expect_watertight=True)
    assert result["ok"], result["checks"]
    assert result["trimesh_version"] == qa.TRIMESH_PIN
    assert result["numpy_version"] == qa.NUMPY_PIN
    assert result["mesh_file_sha256"] == before
    assert hashlib.sha256(ply.read_bytes()).hexdigest() == before
    names = {c["name"] for c in result["checks"]}
    assert "vertex_digest_correspondence" in names
    assert "load_left_file_untouched" in names


def test_trimesh_qa_detects_geometry_divergence(tmp_path):
    ply = tmp_path / "mesh.ply"
    lines = ["ply", "format ascii 1.0", "element vertex 3",
             "property float x", "property float y", "property float z",
             "element face 1", "property list uchar int vertex_indices",
             "end_header",
             "0.000000 0.000000 0.000000",
             "1.000000 0.000000 0.000000",
             "0.000000 1.000000 0.000000",
             "3 0 1 2"]
    ply.write_text("\n".join(lines) + "\n", encoding="ascii")
    fingerprint = {"mesh": {"vertex_count": 3, "triangle_count": 1,
                            "vertex_digest": "0" * 64}}
    result = qa.trimesh_qa(fingerprint, ply, expect_watertight=False)
    assert not result["ok"]
    failing = {c["name"] for c in result["checks"] if not c["ok"]}
    assert "vertex_digest_correspondence" in failing


# ---- recipe validation ---------------------------------------------------

def test_recipe_validation_fails_closed(repo, finished):
    cand_m, _ = qa.load_candidate_task(CAND, repo)
    good = recipe_doc()
    assert qa.validate_recipe(good, cand_m) == []
    bad = json.loads(json.dumps(good))
    bad["recipe_version"] = "af-qa-recipe-9.9.9"
    bad["task_id"] = "someone-else"
    bad["build"]["kind"] = "shell"
    bad["build"]["script"] = "C:/evil.py"
    problems = qa.validate_recipe(bad, cand_m)
    assert len(problems) >= 4
    assert qa.validate_recipe("not a dict", cand_m)
    poses_without_armature = json.loads(json.dumps(good))
    poses_without_armature["poses"] = [{"name": "bend", "rotations": []}]
    assert any("armature" in p for p in
               qa.validate_recipe(poses_without_armature, cand_m))


def test_recipe_battery_profile_is_enumerated_never_numeric(repo,
                                                            finished):
    """A recipe may pick a FROZEN check profile by name; it can never
    carry a threshold number, and unknown profiles are refused."""
    cand_m, _ = qa.load_candidate_task(CAND, repo)
    for profile in qa.CHECK_BATTERIES:
        doc = recipe_doc()
        doc["checks"]["battery"] = profile
        assert qa.validate_recipe(doc, cand_m) == [], profile
    # default (absent) stays the fixture profile and validates
    default = recipe_doc()
    default["checks"].pop("battery", None)
    assert qa.validate_recipe(default, cand_m) == []
    for junk in ("custom", "", 2.8, {"max_edge_stretch": 99.0}):
        doc = recipe_doc()
        doc["checks"]["battery"] = junk
        assert any("checks.battery" in p for p in
                   qa.validate_recipe(doc, cand_m)), junk
