"""RECIPE_REPLAY (Replay R1, Gary 2026-09-26): a faithful re-execution of a
recorded recipe. The postflight recomputes fidelity from the staged job files
and the deliverables' bytes -- never from what the receipt says."""
from __future__ import annotations

import copy
import hashlib
import json
import time

import pytest

from factory.avatar import project as P
from factory.qa import sourcegate as SG

MASTER = "a" * 64


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _families():
    return [
        {"family": "retopo", "code_commit": "0cb9e60c", "deliverable": "retopo.blend",
         "rebinding_keys": ["out_dir", "repo_root", "candidate_lineage"],
         "stages": [{"stage": "s0", "role": "production", "params": {"v": 1},
                     "params_source": "historical job"},
                    {"stage": "s8", "role": "qa", "params": {"v": 1, "label": "FINAL"},
                     "params_source": "historical job"}]},
        {"family": "rig", "code_commit": "38529a23", "deliverable": "rig.blend",
         "rebinding_keys": ["out_dir", "repo_root", "candidate_lineage", "input_blend",
                            "input_sha256", "frozen_dir"],
         "stages": [{"stage": "g0", "role": "production", "params": {"r": 2},
                     "params_source": "historical job"}]},
    ]


def _job(staging):
    return {"derivation": "RECIPE_REPLAY", "operation_id": "op-1", "action": "replay-r1-recipe",
            "subject": {"path": "master.blend", "sha256": MASTER},
            "construction_source": {"id": "meshy-master-blend", "sha256": MASTER},
            "acceptance": {"meaning": "recipe fidelity", "recipe": {"families": _families()}}}


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    path.write_bytes(data)
    return {"path": path.as_posix(), "sha256": _sha(data)}


def _staged(staging, *, rig_input=None, s8_outcome="FAIL", s0_params=None):
    """A complete, honest replay: retopo -> rig, the rig binding retopo's bytes."""
    retopo_out = _write(staging / "retopo" / "retopo.blend", b"retopo-bytes")
    rig_out = _write(staging / "rig" / "rig.blend", b"rig-bytes")
    s0 = _write(staging / "retopo" / "_jobs" / "s0.job.json",
                {"stage": "s0", "out_dir": "x", "repo_root": "y", "candidate_lineage": "r1",
                 **(s0_params or {"v": 1})})
    s8 = _write(staging / "retopo" / "_jobs" / "s8.job.json",
                {"stage": "s8", "out_dir": "x", "v": 1, "label": "FINAL"})
    rin = rig_input or retopo_out
    g0 = _write(staging / "rig" / "_jobs" / "g0.job.json",
                {"stage": "g0", "out_dir": "z", "r": 2, "input_blend": rin["path"],
                 "input_sha256": rin["sha256"], "frozen_dir": "retopo"})
    return {
        "operation_id": "op-1", "action": "replay-r1-recipe", "candidate": rig_out,
        "recipe_replay": {
            "source_guard": {"before": MASTER, "after": MASTER},
            "families": [
                {"family": "retopo", "code_commit": "0cb9e60c",
                 "input": {"path": "master.blend", "sha256": MASTER}, "deliverable": retopo_out,
                 "stages": [{"stage": "s0", "role": "production", "job": s0, "stage_outcome": "PASS"},
                            {"stage": "s8", "role": "qa", "job": s8, "stage_outcome": s8_outcome}]},
                {"family": "rig", "code_commit": "38529a23", "input": retopo_out,
                 "deliverable": rig_out,
                 "stages": [{"stage": "g0", "role": "production", "job": g0, "stage_outcome": "PASS"}]},
            ]}}


def _post(job, receipt, staging):
    return SG.postflight(job, receipt, staging, started=time.time() - 30)


def test_an_honest_replay_passes_and_a_failed_qa_stage_is_reported_not_fatal(tmp_path):
    receipt = _staged(tmp_path, s8_outcome="FAIL")
    assert _post(_job(tmp_path), receipt, tmp_path) == []


def test_a_parameter_the_recipe_does_not_bind_refuses(tmp_path):
    receipt = _staged(tmp_path, s0_params={"v": 1, "bake_margin": 8})
    problems = _post(_job(tmp_path), receipt, tmp_path)
    assert any("retopo.s0 ran parameters" in p and "bake_margin" in p for p in problems), problems


def test_a_changed_parameter_value_refuses(tmp_path):
    receipt = _staged(tmp_path, s0_params={"v": 2})
    problems = _post(_job(tmp_path), receipt, tmp_path)
    assert any("changed ['v']" in p for p in problems), problems


def test_a_family_that_read_anything_but_its_predecessor_refuses(tmp_path):
    """The historical bug: rig opened the FROZEN 0.2.0 whatever the out-dir said."""
    other = _write(tmp_path / "old" / "retopo.blend", b"historical-0.2.0")
    receipt = _staged(tmp_path, rig_input=other)
    problems = _post(_job(tmp_path), receipt, tmp_path)
    assert any("did not bind the previous family's deliverable" in p for p in problems), problems


def test_a_deliverable_replaced_after_the_run_refuses(tmp_path):
    receipt = _staged(tmp_path)
    (tmp_path / "retopo" / "retopo.blend").write_bytes(b"swapped")
    assert any("retopo deliverable" in p for p in _post(_job(tmp_path), receipt, tmp_path))


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: r["recipe_replay"]["families"][0].update(code_commit="deadbeef"), "ran code"),
    (lambda r: r["recipe_replay"]["families"][0]["stages"][0].update(stage_outcome="UNMEASURED"),
     "production stage retopo.s0"),
    (lambda r: r["recipe_replay"]["families"].pop(), "'rig' did not run"),
    (lambda r: r["recipe_replay"]["families"][0]["stages"].pop(1), "retopo.s8 did not run"),
    (lambda r: r["recipe_replay"]["source_guard"].update(after="b" * 64), "unchanged"),
    (lambda r: r["recipe_replay"]["families"][0].update(input={"sha256": "c" * 64}),
     "did not consume the approved source"),
    (lambda r: r.update(candidate=r["recipe_replay"]["families"][0]["deliverable"]),
     "not the last family's deliverable"),
    (lambda r: r.update(operation_id="op-0"), "stale receipt"),
    (lambda r: r.pop("recipe_replay"), "no recipe_replay"),
])
def test_each_unfaithful_replay_refuses(tmp_path, mutate, needle):
    receipt = _staged(tmp_path)
    mutate(receipt)
    problems = _post(_job(tmp_path), receipt, tmp_path)
    assert any(needle in p for p in problems), problems


def test_a_replay_whose_subject_is_not_its_source_refuses(tmp_path):
    job = _job(tmp_path)
    job["subject"] = {"sha256": "d" * 64}
    assert any("subject must be its bound approved source" in p
               for p in _post(job, _staged(tmp_path), tmp_path))


# --- the package side ---------------------------------------------------------

def test_recipe_problems_names_what_is_missing():
    good = {"meaning": "m", "recipe": {"families": _families()}}
    assert P.recipe_problems(good) == []
    for mutate, needle in [
        (lambda a: a.pop("meaning"), "without its meaning"),
        (lambda a: a["recipe"]["families"][0].pop("code_commit"), "binds no code commit"),
        (lambda a: a["recipe"]["families"][0]["stages"][0].pop("params_source"), "came from"),
        (lambda a: a["recipe"]["families"][0]["stages"][0].update(role="optional"), "role"),
        (lambda a: [s.update(role="qa") for s in a["recipe"]["families"][1]["stages"]],
         "no production stage"),
    ]:
        bad = copy.deepcopy(good)
        mutate(bad)
        assert any(needle in p for p in P.recipe_problems(bad)), (needle, P.recipe_problems(bad))


def test_the_live_package_derives_the_recipe_on_the_master():
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    proj = P.load_project(root, "lord-z")
    master = P.source(proj, "meshy-master-blend")
    work = P.work_request(proj, "replay-r1-recipe", repo_root=root,
                          subject_sha256=master["sha256"])
    assert work["derivation"] == "RECIPE_REPLAY"
    fams = work["acceptance"]["recipe"]["families"]
    assert [f["family"] for f in fams] == ["retopo", "rig", "face"]
    s4 = next(s for f in fams for s in f["stages"] if s["stage"] == "s4_uvbake")
    # the ADOPTED bake: no prev-variant override may ride in
    assert set(s4["params"]) == {"retopo_version"}, s4["params"]
    assert "ADOPTED" in s4["params_source"]


def test_a_geometry_writer_still_may_not_use_its_subject_as_source():
    """The replay exception is scoped to RECIPE_REPLAY."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    proj = P.load_project(root, "lord-z")
    src = P.source(proj, "meshy-arm-extract-2-2-1")
    with pytest.raises(P.ProjectError, match="its own subject"):
        P.work_request(proj, "cuff-source-pilot", repo_root=root,
                       subject_sha256=src["sha256"])


# --- the Blender-side input binding and the driver's code check ---------------

def test_bound_input_refuses_a_mismatch_and_an_unhashed_input(tmp_path):
    from blender_scripts.authoring.lb_retopo import common
    blend = tmp_path / "in.blend"
    blend.write_bytes(b"retopo")
    default = tmp_path / "frozen.blend"
    try:
        common._JOB.clear()
        assert common.bound_input(default) == default and common.bound_input_record() is None
        common._JOB.update(input_blend=str(blend), input_sha256=_sha(b"retopo"))
        assert common.bound_input(default) == blend
        common._JOB["input_sha256"] = "0" * 64
        with pytest.raises(SystemExit, match="BOUND INPUT MISMATCH"):
            common.bound_input(default)
        common._JOB["input_sha256"] = ""
        with pytest.raises(SystemExit, match="without a full input_sha256"):
            common.bound_input(default)
        common._JOB.update(input_blend=str(tmp_path / "gone.blend"), input_sha256="1" * 64)
        with pytest.raises(SystemExit, match="does not exist"):
            common.bound_input(default)
    finally:
        common._JOB.clear()


def test_the_driver_refuses_an_overlay_that_is_not_the_pinned_one(tmp_path):
    from tools.af import lord_z_replay as R
    family = {"family": "retopo", "code_commit": "0cb9e60c904f4dc598393942907051d33c6479ff",
              "overlay": {"blender_scripts/authoring/lb_retopo/common.py": "0" * 64}}
    with pytest.raises(SystemExit, match="overlay .* the recipe pins"):
        R.snapshot_code(family, tmp_path / "code")


def test_the_code_marker_is_read_from_a_stage_log(tmp_path):
    from tools.af import lord_z_replay as R
    log = tmp_path / "s0.log"
    log.write_text("noise\n<<<LBCODE>>>C:/snap/blender_scripts/authoring/lb_retopo/common.py"
                   "<<<END>>>\nmore", encoding="utf-8")
    assert R.code_path_from_log(log).endswith("lb_retopo/common.py")
    log.write_text("no marker", encoding="utf-8")
    assert R.code_path_from_log(log) is None


def test_the_comparison_reports_every_difference_and_ignores_only_run_facts(tmp_path):
    from tools.af import lord_z_replay as R
    h, r = tmp_path / "h.json", tmp_path / "r.json"
    h.write_text(json.dumps({"triangles": 29000, "p95_mm": 1.25, "ok": True, "wall_seconds": 3,
                             "blend": "C:/old/x.blend", "uv": {"islands": 12},
                             "gone": 1}), encoding="utf-8")
    r.write_text(json.dumps({"triangles": 29000, "p95_mm": 1.31, "ok": True, "wall_seconds": 9,
                             "blend": "C:/new/x.blend", "uv": {"islands": 13},
                             "new": 2}), encoding="utf-8")
    got = R.compare_reports(h, r)
    assert {d["key"] for d in got["differing"]} == {"p95_mm", "uv.islands"}
    assert got["only_historical"] == ["gone"] and got["only_replay"] == ["new"]
    assert got["identical_leaves"] == 2          # triangles, ok -- seconds and paths ignored
