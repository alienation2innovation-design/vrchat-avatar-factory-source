"""PoseDump reach evidence cannot turn a label or stale FBX into a fit verdict."""
import copy
import hashlib
import json
import math

import pytest
import achieved_synthetic as S

from tools.phase import arm_fit_report as F


def dump(**motion):
    source = S.dump([("rest", None, {}), ("sweep", "elbow90", motion)])
    names = [b["name"] for b in source["bones"]]
    rows = source["poses"]
    return {
        "axes": {"right": [1, 0, 0], "up": [0, 1, 0], "forward": [0, 0, 1]},
        "bind": {n: {"pos": t[:3], "rot": t[3:]} for n, t in zip(names, rows[0]["transforms"])},
        "poses": [{"name": "rest" if i == 0 else "elbow90",
                   "bones": {n: t[:3] for n, t in zip(names, row["transforms"])},
                   "rot": {n: t[3:] for n, t in zip(names, row["transforms"])}}
                  for i, row in enumerate(rows)],
    }


def target(metric="elbow_flexion_abs_deg", value=90):
    return {"pose": "elbow90", "side": "Left", "metric": metric,
            "value": value, "tolerance": 3.0}


def test_90_label_over_103_degrees_is_not_reached():
    report = F.measure(dump(elbow=98), [target()])
    check = report["targets"][0]
    assert check["status"] == "NOT_REACHED"
    assert check["achieved"] == pytest.approx(103)
    assert check["error"] == pytest.approx(13)
    assert report["use"] == "DIAGNOSTIC_ONLY"
    assert report["wearer_fit"] == "UNVERIFIED"


def test_bind_relative_target_is_explicit_and_never_substituted_for_absolute():
    report = F.measure(dump(elbow=90), [target(), target("elbow_flexion_deg")])
    assert [r["status"] for r in report["targets"]] == ["NOT_REACHED", "REACHED"]
    assert report["poses"][1]["sides"]["Left"]["elbow_flexion_abs_deg"] == pytest.approx(95)


def test_upperarm_twist_target_crosses_quaternion_branch_without_false_failure():
    report = F.measure(dump(upper_roll=181), [target("upperarm_roll_deg", 179)])
    check = report["targets"][0]
    assert check["status"] == "REACHED"
    assert check["achieved"] == pytest.approx(-179)
    assert check["error"] == pytest.approx(2)
    assert check["error_kind"] == "circular_orientation"


def test_post_solve_rest_is_not_used_as_the_imported_bind():
    meta = dump(elbow=90)
    new_rest = copy.deepcopy(dump(elbow=20)["poses"][1])
    new_rest["name"] = "rest"
    meta["poses"][0] = new_rest
    report = F.measure(meta)
    assert report["poses"][0]["sides"]["Left"]["elbow_flexion_deg"] == pytest.approx(20)
    assert report["poses"][1]["sides"]["Left"]["elbow_flexion_deg"] == pytest.approx(90)
    definition = report["definitions"]["elbow_flexion_deg"]
    assert definition["zero"] == "meta.bind before the humanoid solve"
    assert "rest" not in definition["quantity"]
    assert "label" not in definition.get("note", "")


def test_cli_does_not_overwrite_evidence(tmp_path):
    fbx, meta, run = files(tmp_path)
    output = tmp_path / "keep.json"
    output.write_text("keep these bytes")
    with pytest.raises(SystemExit) as error:
        F.main(["--dump", str(meta), "--run", str(run), "--fbx", str(fbx),
                "--candidate-id", "example-candidate", "--out", str(output)])
    assert error.value.code == 2
    assert output.read_text() == "keep these bytes"


def test_labels_and_muscle_values_do_not_create_targets_or_wingspan():
    meta = dump()
    meta["poses"][1]["name"] = "lateral"
    meta["poses"][1]["muscles"] = {"Left Arm Down-Up": 0}
    report = F.measure(meta)
    assert report["targets"] == []
    assert report["effective_tpose"] == "UNVERIFIED"
    assert report["poses"][1]["sides"]["Right"]["upperarm_elevation_deg"] == pytest.approx(-90)
    assert report["bind"]["sides"]["Right"]["joint_chain_mm"] == pytest.approx(550)
    assert report["bind"]["upperarm_pivot_separation_mm"] == pytest.approx(400)


def test_non_default_coordinate_frame_is_used():
    meta = dump(elbow=20)
    expected = F.measure(meta)["poses"][1]["sides"]["Left"]
    q = S.aa(53, (1, 0, 1))
    for b in meta["bind"].values():
        b["pos"] = list(S.rot(q, b["pos"]))
        b["rot"] = list(S.mul(q, b["rot"]))
    for p in meta["poses"]:
        p["bones"] = {n: list(S.rot(q, v)) for n, v in p["bones"].items()}
        p["rot"] = {n: list(S.mul(q, v)) for n, v in p["rot"].items()}
    meta["axes"] = {k: list(S.rot(q, v)) for k, v in meta["axes"].items()}
    got = F.measure(meta)["poses"][1]["sides"]["Left"]
    for metric in ("upperarm_elevation_deg", "reach_forward_mm", "reach_up_mm", "reach_right_mm"):
        assert got[metric] == pytest.approx(expected[metric], abs=1e-4)


def test_missing_frame_fingers_or_rotations_are_not_guessed():
    meta = dump()
    meta.pop("axes")
    for row in [meta["bind"], *[p["bones"] for p in meta["poses"]]]:
        row.pop("LeftMiddleProximal")
    for p in meta["poses"]:
        p.pop("rot")
    report = F.measure(meta, [target("forearm_roll_deg", 0)])
    side = report["poses"][1]["sides"]["Left"]
    assert side["upperarm_elevation_deg"] is None
    assert side["palm_normal_root"] is None
    assert side["forearm_roll_deg"] is None
    assert report["targets"][0]["status"] == "UNMEASURED"


def test_missing_pose_remains_a_requested_unmeasured_row():
    wanted = dict(target(), pose="not_captured")
    assert F.measure(dump(), [wanted])["targets"][0]["status"] == "UNMEASURED"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True])
def test_nonfinite_or_boolean_coordinates_are_refused(bad):
    meta = dump()
    meta["poses"][1]["bones"]["LeftHand"][0] = bad
    with pytest.raises(ValueError):
        F.measure(meta)


def test_zero_segment_and_duplicate_names_refused():
    meta = dump()
    meta["poses"][1]["bones"]["LeftHand"] = meta["poses"][1]["bones"]["LeftLowerArm"]
    with pytest.raises(ValueError):
        F.measure(meta)
    meta = dump()
    meta["poses"].append(copy.deepcopy(meta["poses"][1]))
    with pytest.raises(ValueError):
        F.measure(meta)


@pytest.mark.parametrize("change", [
    {"metric": "made_up"}, {"side": "Centre"}, {"tolerance": -1},
    {"value": math.nan}, {"tolerance": math.inf},
])
def test_malformed_target_is_not_silently_skipped(change):
    with pytest.raises(ValueError):
        F.measure(dump(), [dict(target(), **change)])


def files(tmp_path):
    fbx = tmp_path / "model.fbx"
    meta = tmp_path / "meta.json"
    run = tmp_path / "run.json"
    fbx.write_bytes(b"synthetic candidate, not an FBX")
    meta.write_text(json.dumps(dump(elbow=98)))
    sha = hashlib.sha256(fbx.read_bytes()).hexdigest()
    record = {"schema": "af-unity-run-manifest/1", "status": "COMPLETED", "exit_status": 0,
              "run_id": "fixture", "method": "PoseDump.Run", "candidate": str(fbx),
              "candidate_sha256_before": sha, "candidate_sha256_after": sha,
              "identity": {"avatar_id": "example-candidate", "candidate_sha256": sha},
              "binding": {"status": "BOUND", "problems": [], "run_id": "fixture",
                          "candidate_sha256": sha, "files": [{"path": str(meta),
                          "sha256": hashlib.sha256(meta.read_bytes()).hexdigest()}]}}
    run.write_text(json.dumps(record))
    return fbx, meta, run


def test_bound_report_rechecks_candidate_and_dump_bytes(tmp_path):
    fbx, meta, run = files(tmp_path)
    report = F.build_report(meta, run, fbx, "example-candidate")
    assert report["identity"]["status"] == "SAVED_RUN_FILES_MATCH"
    assert report["runtime_ik"] == "UNVERIFIED"
    fbx.write_bytes(b"changed")
    with pytest.raises(ValueError):
        F.build_report(meta, run, fbx, "example-candidate")


@pytest.mark.parametrize("change", ["dump", "candidate_id", "run_id", "exit", "method", "output_path"])
@pytest.mark.record_not_live
def test_stale_or_mismatched_run_cannot_supply_bound_results(tmp_path, change):
    fbx, meta, run = files(tmp_path)
    r = json.loads(run.read_text())
    ident = "example-candidate"
    if change == "dump":
        meta.write_text(meta.read_text() + " ")
    elif change == "candidate_id":
        ident = "other-avatar"
    elif change == "run_id":
        r["binding"]["run_id"] = "other"
    elif change == "exit":
        r["exit_status"] = 1
    elif change == "method":
        r["method"] = "SomethingElse.Run"
    else:
        r["binding"]["files"][0]["path"] = str(tmp_path / "not-meta.json")
    run.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        F.build_report(meta, run, fbx, ident)
