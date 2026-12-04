"""Own-resource-only cleanup and per-task session identity markers."""

from __future__ import annotations

import pytest

import manifest as af
from test_af_tasks import make_manifest


def test_cleanup_allows_own_recorded_resources():
    m = make_manifest()
    for res in m["created_resources"]:
        allowed, why = af.cleanup_allowed(m, res)
        assert allowed, (res, why)


def test_cleanup_refuses_unrecorded_resource():
    allowed, why = af.cleanup_allowed(
        make_manifest(),
        {"type": "temp_dir", "path": "builds/_agents/lb1d-candidate-a/tmp/"})
    assert not allowed and "not recorded" in why


def test_cleanup_refuses_a_siblings_resource():
    sibling_worktree = {"type": "worktree",
                        "path": "worktrees/lb1d-candidate-b"}
    allowed, why = af.cleanup_allowed(make_manifest(), sibling_worktree)
    assert not allowed and "not recorded" in why


def test_cleanup_refuses_recorded_but_out_of_scope_path():
    m = make_manifest()
    rogue = {"type": "file", "path": "builds/_review/lb1d-beeruz-body/B/x"}
    m["created_resources"].append(rogue)
    allowed, why = af.cleanup_allowed(m, rogue)
    assert not allowed and "outside every scope" in why


def test_cleanup_refuses_canonical_paths_even_if_recorded():
    m = make_manifest()
    forged = {"type": "file",
              "path": "blender_scripts/builder/v2/data/production_base/"
                      "provenance.json"}
    m["created_resources"].append(forged)
    allowed, why = af.cleanup_allowed(m, forged)
    assert not allowed and "canonical" in why


def test_cleanup_pid_must_be_recorded():
    m = make_manifest()
    pid_res = {"type": "pid", "pid": 4242}
    assert not af.cleanup_allowed(m, pid_res)[0]
    m["created_resources"].append(pid_res)
    assert af.cleanup_allowed(m, pid_res)[0]


def test_manifest_rejects_resources_outside_owned_scope():
    m = make_manifest()
    m["created_resources"].append(
        {"type": "file", "path": "builds/_review/lb1d-beeruz-body/B/x"})
    assert any(e["path"].startswith("$.created_resources")
               for e in af.validate_manifest(m))


def test_manifest_rejects_worktree_resource_that_is_not_its_own():
    m = make_manifest()
    m["created_resources"][0] = {"type": "worktree",
                                 "path": "worktrees/lb1d-candidate-b"}
    assert any(e["path"].startswith("$.created_resources")
               for e in af.validate_manifest(m))


def test_manifest_rejects_branch_resource_that_is_not_its_own():
    m = make_manifest()
    m["created_resources"][1] = {"type": "branch",
                                 "name": "agents/lb1d-candidate-b"}
    assert any(e["path"].startswith("$.created_resources")
               for e in af.validate_manifest(m))


# ---- task markers: one task, one marker, never shared --------------------

def test_task_marker_roundtrip_and_isolation(tmp_path):
    a = make_manifest()
    b = make_manifest(task_id="lb1d-candidate-b",
                      branch="agents/lb1d-candidate-b",
                      worktree_path="worktrees/lb1d-candidate-b",
                      owned_paths=["builds/_review/lb1d-beeruz-body/B/"],
                      output_namespace="builds/_review/lb1d-beeruz-body/B/",
                      required_outputs=[], created_resources=[])
    marker_a = af.write_task_marker(a, tmp_path)
    marker_b = af.write_task_marker(b, tmp_path)
    assert af.task_marker_path(a, tmp_path) != af.task_marker_path(b, tmp_path)
    assert af.read_task_marker(a, tmp_path)["task_id"] == "lb1d-candidate-a"
    assert af.read_task_marker(b, tmp_path)["task_id"] == "lb1d-candidate-b"
    assert marker_a["pid"] > 0 and marker_b["worktree_path"] \
        == "worktrees/lb1d-candidate-b"


def test_task_marker_is_a_cleanup_target_only_for_its_owner(tmp_path):
    a = make_manifest()
    af.write_task_marker(a, tmp_path)
    marker_res = {"type": "task_marker",
                  "path": "builds/_review/lb1d-beeruz-body/A/task.marker.json"}
    assert not af.cleanup_allowed(a, marker_res)[0]  # not recorded yet
    a["created_resources"].append(marker_res)
    assert af.cleanup_allowed(a, marker_res)[0]
