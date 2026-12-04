"""Agent-task manifest validation: fail-closed ownership, canonical
protection, namespace exclusivity, stale-base and diff-scope detection."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import manifest as af
from factory.gitenv import git_env

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def make_manifest(**overrides) -> dict:
    m = {
        "schema_version": "af-task-0.1.0",
        "task_id": "lb1d-candidate-a",
        "milestone": "LB-1D",
        "role": "candidate-worker",
        "status": "assigned",
        "base_sha": "b5c7ebd814b65c5cd69e445526136a51f37b6a75",
        "branch": "agents/lb1d-candidate-a",
        "worktree_path": "worktrees/lb1d-candidate-a",
        "owned_paths": ["builds/_agents/lb1d-candidate-a/",
                        "builds/_review/lb1d-beeruz-body/A/"],
        "forbidden_paths": ["builds/_review/lb1d-beeruz-body/compare/"],
        "input_artifact_hashes": {"specs/internal/base-masculine.json":
                                  "0" * 64},
        "output_namespace": "builds/_review/lb1d-beeruz-body/A/",
        "required_outputs": ["builds/_review/lb1d-beeruz-body/A/report.json"],
        "required_tests": ["python -m pytest tests/unit -q"],
        "canonical_write": False,
        "completion_commit": None,
        "created_resources": [
            {"type": "worktree", "path": "worktrees/lb1d-candidate-a"},
            {"type": "branch", "name": "agents/lb1d-candidate-a"},
            {"type": "output_namespace",
             "path": "builds/_review/lb1d-beeruz-body/A/"},
        ],
        "qa_status": "pending",
        "integration_status": "pending",
    }
    m.update(overrides)
    return m


def paths_of(errors):
    return {e["path"] for e in errors}


# ---- the good task ------------------------------------------------------

def test_good_manifest_validates():
    assert af.validate_manifest(make_manifest()) == []


def test_committed_probe_manifest_validates():
    m = af.load_manifest(REPO_ROOT / "agents" / "tasks"
                         / "af-a0a-worktree-probe.json")
    assert af.validate_manifest(m) == []


# ---- fail-closed ownership ----------------------------------------------

def test_missing_owned_paths_fails():
    m = make_manifest()
    del m["owned_paths"]
    assert af.validate_manifest(m)


def test_empty_owned_paths_fails():
    errors = af.validate_manifest(make_manifest(owned_paths=[]))
    assert "$.owned_paths" in paths_of(errors)


def test_missing_forbidden_paths_fails():
    m = make_manifest()
    del m["forbidden_paths"]
    assert af.validate_manifest(m)


def test_unknown_role_fails():
    errors = af.validate_manifest(make_manifest(role="unity-exporter"))
    assert errors


def test_canonical_write_defaults_false(tmp_path):
    m = make_manifest()
    del m["canonical_write"]
    path = tmp_path / "t.json"
    path.write_text(json.dumps(m), encoding="utf-8")
    assert af.load_manifest(path)["canonical_write"] is False


def test_canonical_write_true_refused_for_workers():
    for role in ("candidate-worker", "qa-auditor", "render-review"):
        errors = af.validate_manifest(
            make_manifest(role=role, canonical_write=True))
        assert "$.canonical_write" in paths_of(errors), role


def test_canonical_write_true_allowed_only_for_lead():
    m = make_manifest(role="avatar-lead", canonical_write=True)
    assert "$.canonical_write" not in paths_of(af.validate_manifest(m))


# ---- canonical protection -----------------------------------------------

@pytest.mark.parametrize("owned", [
    "blender_scripts/builder/v2/data/production_base/",
    "blender_scripts/builder/v2/data/production_base/provenance.json",
    "blender_scripts/builder/v2/data/production_base/history/m1b-r8/base_body.json",
    "blender_scripts/builder/v2/promotion.py",
    "blender_scripts/authoring/promote_base.py",
    "assets/REGISTRY.json",
    "config/factory.toml",
    "vendor/blender-mcp/MANIFEST.json",
    ".gary-dev-sessions/",
    "blender_scripts/",   # directory grab that would swallow canonical data
])
def test_protected_paths_never_ownable_by_any_role(owned):
    for role in af.ROLES:
        m = make_manifest(role=role,
                          owned_paths=[owned,
                                       "builds/_review/lb1d-beeruz-body/A/"],
                          canonical_write=(role == "avatar-lead"))
        errors = [e for e in af.validate_manifest(m)
                  if e["path"].startswith("$.owned_paths")]
        assert errors, f"{owned} accepted for {role}"


def test_lead_only_paths_refused_for_workers_allowed_for_lead():
    worker = make_manifest(owned_paths=[
        "briefs/lord-beeruz.md", "builds/_review/lb1d-beeruz-body/A/"])
    assert any(e["path"].startswith("$.owned_paths")
               for e in af.validate_manifest(worker))
    lead = make_manifest(role="avatar-lead", owned_paths=[
        "briefs/lord-beeruz.md", "builds/_review/lb1d-beeruz-body/A/"])
    assert not any(e["path"].startswith("$.owned_paths")
                   for e in af.validate_manifest(lead))


def test_absolute_and_dotdot_paths_rejected():
    for bad in ("C:/anything", "/etc/x", "a/../b", "a\\b"):
        errors = af.validate_manifest(make_manifest(
            owned_paths=[bad, "builds/_review/lb1d-beeruz-body/A/"]))
        assert any(e["path"].startswith("$.owned_paths")
                   for e in errors), bad


def test_forbidden_owned_contradiction_rejected():
    errors = af.validate_manifest(make_manifest(
        forbidden_paths=["builds/_review/lb1d-beeruz-body/A/"]))
    assert any(e["path"].startswith("$.forbidden_paths") for e in errors)


# ---- deterministic naming -----------------------------------------------

def test_worktree_path_must_match_task_id():
    errors = af.validate_manifest(
        make_manifest(worktree_path="worktrees/other-task"))
    assert "$.worktree_path" in paths_of(errors)


def test_branch_must_match_task_id():
    errors = af.validate_manifest(make_manifest(branch="agents/other-task"))
    assert "$.branch" in paths_of(errors)


# ---- namespaces ----------------------------------------------------------

def test_agents_namespace_must_match_task_id():
    errors = af.validate_manifest(make_manifest(
        output_namespace="builds/_agents/somebody-else/",
        owned_paths=["builds/_agents/somebody-else/"],
        required_outputs=[], created_resources=[]))
    assert "$.output_namespace" in paths_of(errors)


def test_namespace_outside_builds_rejected():
    errors = af.validate_manifest(make_manifest(
        output_namespace="docs/output/", owned_paths=["docs/output/"],
        required_outputs=[], created_resources=[]))
    assert "$.output_namespace" in paths_of(errors)


def test_namespace_must_be_owned():
    errors = af.validate_manifest(make_manifest(
        owned_paths=["builds/_agents/lb1d-candidate-a/"]))
    assert "$.output_namespace" in paths_of(errors)


def test_required_outputs_must_stay_in_namespace():
    errors = af.validate_manifest(make_manifest(
        required_outputs=["builds/_review/lb1d-beeruz-body/B/report.json"]))
    assert any(e["path"].startswith("$.required_outputs") for e in errors)


def test_overlapping_worker_namespaces_rejected():
    a = make_manifest()
    b = make_manifest(task_id="lb1d-candidate-b",
                      branch="agents/lb1d-candidate-b",
                      worktree_path="worktrees/lb1d-candidate-b",
                      owned_paths=["builds/_review/lb1d-beeruz-body/A/deep/"],
                      output_namespace="builds/_review/lb1d-beeruz-body/A/deep/",
                      required_outputs=[], created_resources=[])
    assert af.namespace_conflicts([a, b])


def test_disjoint_namespaces_pass():
    a = make_manifest()
    b = make_manifest(task_id="lb1d-candidate-b",
                      branch="agents/lb1d-candidate-b",
                      worktree_path="worktrees/lb1d-candidate-b",
                      owned_paths=["builds/_review/lb1d-beeruz-body/B/"],
                      output_namespace="builds/_review/lb1d-beeruz-body/B/",
                      required_outputs=[], created_resources=[])
    assert af.namespace_conflicts([a, b]) == []


def test_duplicate_task_ids_rejected():
    assert af.namespace_conflicts([make_manifest(), make_manifest()])


def test_existing_unrecorded_namespace_refused(tmp_path):
    m = make_manifest(created_resources=[])
    (tmp_path / "builds/_review/lb1d-beeruz-body/A").mkdir(parents=True)
    ok, why = af.namespace_fresh(m, tmp_path)
    assert not ok and "refusing" in why
    ok, _ = af.namespace_fresh(make_manifest(), tmp_path)
    assert ok  # same dir, but recorded as created by this task


# ---- stale base + diff scope (real git, throwaway repo) ------------------

def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=af-test",
         "-c", "user.email=af@test", *args],
        capture_output=True, text=True, timeout=60,
        env=git_env())
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


@pytest.fixture()
def tiny_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def test_base_sha_ok_stale_and_unknown(tiny_repo):
    base = _git(tiny_repo, "rev-parse", "HEAD")
    assert af.base_sha_status(base, tiny_repo)[0] == "ok"

    _git(tiny_repo, "checkout", "-q", "-b", "side")
    (tiny_repo / "b.txt").write_text("b\n", encoding="utf-8")
    _git(tiny_repo, "add", "b.txt")
    _git(tiny_repo, "commit", "-q", "-m", "side")
    side = _git(tiny_repo, "rev-parse", "HEAD")
    _git(tiny_repo, "checkout", "-q", "main")
    assert af.base_sha_status(side, tiny_repo)[0] == "stale"

    assert af.base_sha_status("f" * 40, tiny_repo)[0] == "unknown"
    assert af.base_sha_status("not-a-sha", tiny_repo)[0] == "unknown"


def test_diff_scope_detects_out_of_scope_writes(tiny_repo):
    base = _git(tiny_repo, "rev-parse", "HEAD")
    _git(tiny_repo, "checkout", "-q", "-b", "agents/lb1d-candidate-a")
    owned_dir = tiny_repo / "builds/_review/lb1d-beeruz-body/A"
    owned_dir.mkdir(parents=True)
    (owned_dir / "report.json").write_text("{}\n", encoding="utf-8")
    (tiny_repo / "a.txt").write_text("tampered\n", encoding="utf-8")
    _git(tiny_repo, "add", "-A")
    _git(tiny_repo, "commit", "-q", "-m", "work")
    done = _git(tiny_repo, "rev-parse", "HEAD")

    m = make_manifest(base_sha=base, completion_commit=done)
    violations = af.diff_scope_violations(m, tiny_repo)
    assert violations == ["a.txt"]

    m_ok = make_manifest(
        base_sha=base, completion_commit=done,
        owned_paths=["builds/_review/lb1d-beeruz-body/A/", "a.txt"])
    assert af.diff_scope_violations(m_ok, tiny_repo) == []


def test_diff_scope_failure_is_an_error_not_a_pass(tiny_repo):
    m = make_manifest(base_sha="e" * 40, completion_commit=None,
                      branch="agents/lb1d-candidate-a")
    with pytest.raises(af.TaskManifestError):
        af.diff_scope_violations(m, tiny_repo)


# ---------------------------------------------------------------------------
# guard_write — layer 2 at the moment of writing, for every role
# ---------------------------------------------------------------------------

def test_guard_write_allows_the_task_its_own_namespace(tmp_path):
    m = make_manifest()
    target = tmp_path / m["output_namespace"] / "result.json"
    assert af.guard_write(m, target, tmp_path) == target.resolve()


def test_guard_write_allows_a_relative_path_inside_the_namespace(tmp_path):
    m = make_manifest()
    rel = m["output_namespace"] + "nested/board.png"
    assert af.guard_write(m, rel, tmp_path) == (tmp_path / rel).resolve()


def test_guard_write_refuses_a_path_outside_the_repo_root(tmp_path):
    m = make_manifest()
    with pytest.raises(af.WriteRefused, match="outside the repo root"):
        af.guard_write(m, tmp_path.parent / "escaped.json", tmp_path)


def test_guard_write_refuses_a_traversal_out_of_the_namespace(tmp_path):
    m = make_manifest()
    escape = m["output_namespace"] + "../../../factory/cli.py"
    with pytest.raises(af.WriteRefused, match="outside this task's own"):
        af.guard_write(m, escape, tmp_path)


def test_guard_write_refuses_a_sibling_lanes_namespace(tmp_path):
    m = make_manifest()
    with pytest.raises(af.WriteRefused, match="outside this task's own"):
        af.guard_write(m, "builds/_agents/lb1d-candidate-b/result.json",
                       tmp_path)


@pytest.mark.parametrize("target", [
    "blender_scripts/builder/v2/data/production_base/base_body.json",
    "blender_scripts/builder/v2/promotion.py",
    "blender_scripts/authoring/promote_base.py",
    "assets/REGISTRY.json",
    "config/factory.toml",
    "vendor/blender-mcp/MANIFEST.json",
])
def test_guard_write_refuses_canonical_state(tmp_path, target):
    m = make_manifest()
    with pytest.raises(af.WriteRefused, match="canonical/protected state"):
        af.guard_write(m, target, tmp_path)


def test_canonical_state_is_refused_to_the_lead_as_well(tmp_path):
    """The role that MAY own briefs/ and schema/ still may not write
    canonical data through this door. Promotion has exactly one writer
    and it is not a guarded namespace write."""
    lead = make_manifest(task_id="af-lead-one", role="avatar-lead",
                         branch="agents/af-lead-one",
                         worktree_path="worktrees/af-lead-one",
                         canonical_write=True,
                         owned_paths=["builds/_agents/af-lead-one/",
                                      "schema/"],
                         forbidden_paths=[],
                         output_namespace="builds/_agents/af-lead-one/",
                         required_outputs=[
                             "builds/_agents/af-lead-one/result.json"])
    with pytest.raises(af.WriteRefused, match="whatever its role"):
        af.guard_write(
            lead, "blender_scripts/builder/v2/promotion.py", tmp_path)


def test_guard_write_refuses_a_manifest_with_no_namespace(tmp_path):
    with pytest.raises(af.WriteRefused, match="no output_namespace"):
        af.guard_write({}, "builds/_agents/anything/x.json", tmp_path)


def test_write_refused_is_a_manifest_error_so_callers_fail_closed():
    assert issubclass(af.WriteRefused, af.TaskManifestError)


def test_owned_output_case_colliding_with_a_declared_input_fails():
    """NEGATIVE FIXTURE. NTFS made a report and its brief one file.

    Three lanes hit this before it was caught. `z26` and `z27` wrote
    their report to `docs/r14/Z<ID>.md`, which on a case-insensitive
    filesystem IS `docs/r14/z<id>.md` -- their own brief -- and
    destroyed it in place. Because the brief is a declared INPUT and
    not an owned path, the overwrite is also a diff-scope violation
    against a ONE-SHOT `broker finish`, so the cost of the silent
    failure is a lane's only chance to finish.
    """
    m = make_manifest(
        owned_paths=["builds/_agents/probe-task/", "docs/r14/PROBE-TASK.md"],
        input_artifact_hashes={"docs/r14/probe-task.md": "a" * 64},
    )
    problems = af.validate_manifest(m)
    assert problems, "a case-variant owned path must be refused"
    assert any("only by case" in p["message"] for p in problems), problems


def test_owned_output_that_merely_shares_a_directory_is_fine():
    """The rule is case-variance, not proximity.

    A report beside its brief is normal and must keep working; only a
    name that collapses onto the brief under case-folding is refused.
    """
    m = make_manifest(
        owned_paths=["builds/_agents/probe-task/", "docs/r14/PROBE-REPORT.md"],
        input_artifact_hashes={"docs/r14/probe-task.md": "a" * 64},
    )
    assert not [p for p in af.validate_manifest(m)
                if "only by case" in p["message"]]
