"""Hang review 2026-11-18, part 3: the pose measurements are calculated OUTSIDE the application from a snapshot.  These tests check the calculation against analytic
fixtures and exact brute-force references, the orientation controls on both sides, the snapshot file's own integrity rules, the measuring command's refusal to leave a
partial or stale result, and the batch `compute` step.  Numpy only: no Blender, no avatar."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from factory.avatar import diagnostic_envelope as DE
from factory.avatar import pose_snapshot as PS
from factory.qa import pose_measure as PM
from tools import diag_batch as DB
from tools import diag_measure as DM
from tools import diag_session_profile as PROFILE

REPO = Path(__file__).resolve().parents[3]


def sphere(n=40, r=1.0, c=(0.0, 0.0, 0.0)):
    co, quads = PS._grid_mesh(n * n * 2, r, c, (1.0, 1.0, 1.0))
    rows = max(8, int(round((n * n * 2 / 2.0) ** 0.5)))
    cols = max(8, (n * n * 2) // rows)
    top, bot = len(co), len(co) + 1                                       # close the two polar holes of the grid so that inside / outside is defined
    co = np.vstack([co, [[c[0], c[1], c[2] + r], [c[0], c[1], c[2] - r]]])
    first, last = np.arange(cols), np.arange(cols) + (rows - 1) * cols
    tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]], np.stack([np.full(cols, top), first, np.roll(first, -1)], 1), np.stack([np.full(cols, bot), np.roll(last, -1), last], 1)])
    return co, tri.astype(int)


def brute_parity(co, tri, pts, d):
    """exact reference: Moller-Trumbore against every triangle"""
    out = []
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    e1, e2 = b - a, c - a
    for p in pts:
        h = np.cross(d, e2)
        det = (e1 * h).sum(1)
        ok = np.abs(det) > 1e-14
        f = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = p - a
        u = f * (s * h).sum(1)
        q = np.cross(s, e1)
        v = f * (q @ d)
        t = f * (e2 * q).sum(1)
        out.append(int((ok & (u > 0) & (v > 0) & (u + v < 1) & (t > 0)).sum()) % 2 == 1)
    return np.array(out)


def brute_nearest(co, tri, pts):
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    out = []
    for p in pts:
        q = PM._closest_on_triangles(np.repeat(p[None], len(tri), 0), a, b, c)
        out.append(float(np.linalg.norm(q - p, axis=1).min()))
    return np.array(out)


# ------------------------------------------------------------------------------------------------------------------------------------------------ geometry
def test_contact_against_a_sphere_gives_the_known_depth_and_clearance():
    co, tri = sphere(40)
    rng = np.random.default_rng(3)
    dirs = rng.normal(size=(200, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    inside, outside = dirs * 0.8, dirs * 1.25
    r = PM.contact(co, tri, np.array(["body"] * len(tri)), np.vstack([inside, outside]))
    b = r["by_nearest_region"]["body"]
    assert r["tested"] == 400 and b["inside"] == 200
    assert 195.0 <= b["deepest_mm"] <= 200.5 and 244.0 <= b["min_clearance_mm"] <= 250.5      # 0.2 and 0.25 from a faceted unit sphere, in mm
    assert PM.contact(co, tri, np.array(["body"] * len(tri)), np.zeros((0, 3))) == {"tested": 0}


def test_ray_parity_equals_the_exact_reference_on_every_ray_and_point():
    co, tri = sphere(24, 0.7, (0.1, -0.2, 0.3))
    rng = np.random.default_rng(11)
    co = co + rng.normal(scale=0.01, size=co.shape)                      # an irregular closed surface
    pts = rng.uniform(-1.0, 1.0, size=(300, 3))
    for d in PM.RAYS:
        assert (PM.ray_parity(co, tri, pts, d) == brute_parity(co, tri, pts, d)).all()


def test_nearest_distance_equals_the_exact_reference():
    co, tri = sphere(20, 0.5)
    rng = np.random.default_rng(5)
    pts = np.vstack([rng.uniform(-0.9, 0.9, size=(150, 3)), rng.uniform(-6, 6, size=(20, 3))])   # near, inside, and far away (where a fixed neighbour count would fail)
    d, f = PM.nearest_on_mesh(co, tri, pts, k=4)
    assert np.abs(d - brute_nearest(co, tri, pts)).max() < 1e-9 and (f >= 0).all()


# ------------------------------------------------------------------------------------------------------------------------------------------------ orientation controls
def rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def test_hands_at_rest_are_mirror_images_with_opposite_handedness_on_both_figures():
    h = PM.measure_hands(PS.synthetic_arrays(6000, 3000))
    for fig in ("original", "candidate"):
        L, R = h["figures"][fig]["Left"], h["figures"][fig]["Right"]
        assert abs(L["rest_chirality_det"]) > 0.05 and L["rest_chirality_det"] * R["rest_chirality_det"] < 0
        m = h["%s_left_against_mirrored_right" % fig]
        assert m["opposite_chirality"] and m["palm_normal_angle_deg"] <= 0.2 and m["thumb_side_angle_deg"] <= 0.2 and m["finger_direction_angle_deg"] <= 0.2
        for s in (L, R):
            assert s["ancestry_problems (a link below the Shoulder that is not this side's)"] == {} and s["hand_skin_on_the_wrong_side_of_the_body"] == 0
    for side in ("Left", "Right"):
        c = h["candidate_against_original"][side]
        assert c["same_rest_chirality_sign"] and c["palm_normal_angle_deg"] == 0.0 and c["rest_hand_skin_original_to_candidate"]["best_fit_is_a_rotation_not_a_mirror"]


@pytest.mark.parametrize("deg", [60.0, -60.0, 25.0])
def test_a_known_twist_of_one_hand_is_reported_as_that_angle_and_breaks_the_mirror_symmetry(deg):
    base = PS.synthetic_arrays(6000, 3000)
    spec = {n: i for i, n in enumerate([str(x) for x in base["candidate_bone_names"]])}
    fore = base["candidate_bone_rest_head"][spec["LeftHand"]] - base["candidate_bone_rest_head"][spec["LeftLowerArm"]]
    a = PS.synthetic_arrays(6000, 3000, move={"candidate": {"LeftHand": (rot(fore, deg), (0, 0, 0))}})
    h = PM.measure_hands(a)
    c = h["candidate_against_original"]
    assert abs(c["Left"]["thumb_side_angle_deg"] - abs(deg)) <= 0.3 and abs(c["Left"]["palm_normal_angle_deg"] - abs(deg)) <= 0.3     # the turned hand
    assert c["Right"]["thumb_side_angle_deg"] == 0.0 and c["Right"]["palm_normal_angle_deg"] == 0.0                                  # the control side did not move
    assert abs(h["candidate_left_against_mirrored_right"]["thumb_side_angle_deg"] - abs(deg)) <= 0.3
    assert h["original_left_against_mirrored_right"]["thumb_side_angle_deg"] <= 0.2                                                   # the control figure stays symmetric


def test_the_same_twist_mirrored_on_both_hands_keeps_them_mirror_images_and_the_same_sense_does_not():
    base = PS.synthetic_arrays(6000, 3000)
    names = [str(x) for x in base["candidate_bone_names"]]
    hd = lambda n: base["candidate_bone_rest_head"][names.index(n)]
    fl, fr = hd("LeftHand") - hd("LeftLowerArm"), hd("RightHand") - hd("RightLowerArm")
    mirrored = PS.synthetic_arrays(6000, 3000, move={"candidate": {"LeftHand": (rot(fl, 50), (0, 0, 0)), "RightHand": (rot(fr, -50), (0, 0, 0))}})
    same_sense = PS.synthetic_arrays(6000, 3000, move={"candidate": {"LeftHand": (rot(fl, 50), (0, 0, 0)), "RightHand": (rot(fr, 50), (0, 0, 0))}})
    assert PM.measure_hands(mirrored)["candidate_left_against_mirrored_right"]["thumb_side_angle_deg"] <= 0.3
    assert abs(PM.measure_hands(same_sense)["candidate_left_against_mirrored_right"]["thumb_side_angle_deg"] - 100.0) <= 0.6      # the pose-step error of 2026-11-18, as a number


def test_an_arm_pushed_into_the_body_is_reported_inside_by_about_that_much_on_that_side_only():
    rest = PM.measure_pose(PS.synthetic_arrays(8000, 3000))
    for fig in ("original", "candidate"):
        for side in ("Left", "Right"):
            c = rest["figures"][fig]["sides"][side]["contact_of_forearm_and_hand_with_the_rest_of_the_body"]
            assert sum(v["inside"] for v in c["by_nearest_region"].values()) == 0
    push = PS.synthetic_arrays(8000, 3000, move={"candidate": {"LeftLowerArm": (None, (-0.30, 0.0, 0.05))}})        # the left forearm and hand carried 30 cm toward the midline
    r = PM.measure_pose(push)
    L = r["figures"]["candidate"]["sides"]["Left"]["contact_of_forearm_and_hand_with_the_rest_of_the_body"]["by_nearest_region"]
    R = r["figures"]["candidate"]["sides"]["Right"]["contact_of_forearm_and_hand_with_the_rest_of_the_body"]["by_nearest_region"]
    assert sum(v["inside"] for v in L.values()) > 50 and max(v["deepest_mm"] for v in L.values()) > 20.0
    assert sum(v["inside"] for v in R.values()) == 0
    o = r["figures"]["original"]["sides"]["Left"]["contact_of_forearm_and_hand_with_the_rest_of_the_body"]["by_nearest_region"]
    assert sum(v["inside"] for v in o.values()) == 0                                                                  # the other figure is untouched
    assert abs(r["figures"]["candidate"]["sides"]["Left"]["wrist_xyz_m"][0] - (rest["figures"]["candidate"]["sides"]["Left"]["wrist_xyz_m"][0] - 0.30)) < 1e-3


def test_the_retained_rest_results_of_the_saved_candidate_are_reproduced_when_its_saved_data_is_on_this_host():
    session = Path("C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-arm-a/session")
    if not (session / "candidate" / "motion_state_reference_v013.npz").is_file():
        pytest.skip("the saved candidate data is not on this host")
    from tools import diag_measure_retained_check as RC
    rep = RC.compare(session)
    assert rep["verdict"] == "AGREE" and rep["compared_fields"] >= 100, rep["problems"][:5]


# ------------------------------------------------------------------------------------------------------------------------------------------------ snapshot file
def snap(tmp_path, name="a.npz", session="S1", **kw):
    a = PS.synthetic_arrays(3000, 2000, **kw)
    p = tmp_path / name
    sha = PS.write_snapshot(p, a, PS.synthetic_meta(a, session))
    return p, sha, a


def test_a_snapshot_is_written_once_and_read_back_with_its_signature(tmp_path):
    p, sha, a = snap(tmp_path)
    arrays, meta = PS.load_snapshot(p)
    assert meta["pose_signature"] == PS.pose_signature(arrays) and meta["session"] == "S1" and not list(tmp_path.glob("*.writing"))
    with pytest.raises(FileExistsError):
        PS.write_snapshot(p, a, PS.synthetic_meta(a))


def test_a_truncated_foreign_incomplete_or_altered_snapshot_is_refused(tmp_path):
    p, sha, a = snap(tmp_path)
    cut = tmp_path / "cut.npz"
    cut.write_bytes(p.read_bytes()[: p.stat().st_size // 2])
    with pytest.raises(ValueError):
        PS.load_snapshot(cut)
    foreign = tmp_path / "foreign.npz"
    np.savez(foreign, x=np.zeros(3))
    with pytest.raises(ValueError):
        PS.load_snapshot(foreign)
    b = dict(a)
    del b["candidate_body_tri"]
    np.savez(tmp_path / "incomplete.npz", meta=np.array(json.dumps(PS.synthetic_meta(a))), **b)
    with pytest.raises(ValueError, match="lacks"):
        PS.load_snapshot(tmp_path / "incomplete.npz")
    c = dict(a)
    c["candidate_body_posed"] = a["candidate_body_posed"] + 0.01          # another pose under the first pose's signature
    np.savez(tmp_path / "altered.npz", meta=np.array(json.dumps(PS.synthetic_meta(a))), **c)
    with pytest.raises(ValueError, match="signature"):
        PS.load_snapshot(tmp_path / "altered.npz")


# ------------------------------------------------------------------------------------------------------------------------------------------------ the measuring command
def test_a_result_names_the_snapshot_it_was_calculated_from_and_is_never_replaced(tmp_path):
    p, sha, _ = snap(tmp_path)
    said = []
    assert DM.measure("pose", p, tmp_path / "r.json", "S1", say=said.append) == 0
    doc = json.loads((tmp_path / "r.json").read_text())
    assert doc["snapshot"]["sha256"] == sha and doc["snapshot"]["session"] == "S1" and doc["schema"] == PM.POSE_SCHEMA and set(doc["figures"]) == {"original", "candidate"}
    assert DM.result_problems(tmp_path / "r.json", p) == []
    before = (tmp_path / "r.json").read_bytes()
    assert DM.measure("pose", p, tmp_path / "r.json", "S1", say=said.append) == DM.RESULT_EXISTS and (tmp_path / "r.json").read_bytes() == before
    assert DM.measure("hands", p, tmp_path / "h.json", "S1", say=said.append) == 0


def test_no_result_is_left_by_a_snapshot_of_another_session_a_bad_snapshot_or_a_failed_calculation(tmp_path, monkeypatch):
    p, sha, _ = snap(tmp_path)
    say = lambda s: None
    assert DM.measure("pose", p, tmp_path / "other.json", "ANOTHER", say=say) == DM.OTHER_SESSION
    assert DM.measure("pose", tmp_path / "absent.npz", tmp_path / "absent.json", "S1", say=say) == DM.BAD_SNAPSHOT
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a snapshot")
    assert DM.measure("pose", bad, tmp_path / "bad.json", "S1", say=say) == DM.BAD_SNAPSHOT
    monkeypatch.setattr(PM, "measure_pose", lambda a: (_ for _ in ()).throw(RuntimeError("the calculation broke half way")))
    assert DM.measure("pose", p, tmp_path / "broke.json", "S1", say=say) == DM.FAILED
    assert not any((tmp_path / n).exists() for n in ("other.json", "absent.json", "bad.json", "broke.json")) and not list(tmp_path.glob("*.calculating"))


def test_a_result_of_other_bytes_is_not_a_measurement_of_this_snapshot(tmp_path):
    p, sha, _ = snap(tmp_path)
    DM.measure("hands", p, tmp_path / "h.json", "S1", say=lambda s: None)
    q, _, _ = snap(tmp_path, "b.npz", move={"candidate": {"LeftHand": (rot((0, 0, 1), 20), (0, 0, 0))}})
    assert DM.result_problems(tmp_path / "h.json", q) and DM.result_problems(tmp_path / "missing.json", p)


# ------------------------------------------------------------------------------------------------------------------------------------------------ the batch compute step
TOY_CTL = '''import json, sys, time
from pathlib import Path
D = Path(__file__).resolve().parent
with open(D / "calls.jsonl", "a") as fh:
    fh.write(json.dumps({"argv": sys.argv[1:], "t": time.time()}) + "\\n")
print("%s -> ok" % sys.argv[1])
'''


def toy(tmp_path, session="S1"):
    d = tmp_path / "session"
    (d / "steps").mkdir(parents=True)
    (d / "candidate").mkdir()
    (d / "steps" / "pose.py").write_text("x = 1\n", "utf-8")
    (d / "candidate" / "env_pose.json").write_text("{}", "utf-8")
    (d / "ctl.py").write_text(TOY_CTL, "utf-8")
    (d / "SESSION.json").write_text(json.dumps({"session": session, "pid": os.getpid()}), "utf-8")
    a = PS.synthetic_arrays(3000, 2000)
    PS.write_snapshot(d / "candidate" / "snap_a.npz", a, PS.synthetic_meta(a, session))
    return d


def plan(timeout=120, kind="hands"):
    ex = {"op": "exec", "step": "steps/pose.py", "args": ["a=1"], "envelope": "candidate/env_pose.json"}
    return {"schema": DB.PLAN_SCHEMA, "steps": [ex, {"op": "compute", "kind": kind, "snapshot": "candidate/snap_a.npz", "out": "candidate/result_a.json", "timeout_s": timeout}, dict(ex, args=["b=2"])]}


def calls(d):
    p = d / "calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_the_next_request_runs_only_after_the_calculation_finished_and_its_result_was_validated(tmp_path):
    d = toy(tmp_path)
    got, rep = DB.run_batch(d, plan(), window=lambda p: "ok", out=lambda s: None)
    assert got == 0 and rep["completed"] and DM.result_problems(d / "candidate" / "result_a.json", d / "candidate" / "snap_a.npz") == []
    c = calls(d)
    assert [x["argv"][2] for x in c] == ["a=1", "b=2"]
    assert c[1]["t"] >= (d / "candidate" / "result_a.json").stat().st_mtime - 0.05            # the later pose was requested after the result existed, never before


def test_a_failed_calculation_ends_the_batch_and_the_later_pose_is_never_requested(tmp_path):
    d = toy(tmp_path, session="S1")
    (d / "SESSION.json").write_text(json.dumps({"session": "S2", "pid": os.getpid()}), "utf-8")        # the snapshot is of an earlier session: stale input
    got, rep = DB.run_batch(d, plan(), window=lambda p: "ok", out=lambda s: None)
    assert got == DM.OTHER_SESSION and rep["stopped"]["at_step"] == 1 and len(calls(d)) == 1 and not (d / "candidate" / "result_a.json").exists()


def test_a_result_that_is_not_a_finished_measurement_of_the_snapshot_ends_the_batch(tmp_path):
    d = toy(tmp_path)

    def fake(session_dir, step, sid):
        (Path(session_dir) / step["out"]).write_text(json.dumps({"schema": "x", "figures": {}, "snapshot": {"sha256": "0" * 64}}), "utf-8")
        return 0, "claims success"
    got, rep = DB.run_batch(d, plan(), window=lambda p: "ok", out=lambda s: None, computer=fake)
    assert got == DB.COMPUTE_FAILED and "was not calculated from the bytes" in rep["stopped"]["message"] and len(calls(d)) == 1


def test_a_calculation_that_exceeds_its_declared_time_is_stopped_fails_and_leaves_no_result(tmp_path, monkeypatch):
    d = toy(tmp_path)
    fake_repo = tmp_path / "repo"
    (fake_repo / "tools").mkdir(parents=True)
    (fake_repo / "tools" / "diag_measure.py").write_text("import time\ntime.sleep(60)\n", "utf-8")       # a harmless worker that never finishes in time
    monkeypatch.setattr(DB, "REPO", fake_repo)
    t = time.time()
    got, rep = DB.run_batch(d, plan(timeout=2), window=lambda p: "ok", out=lambda s: None)
    assert got == DB.COMPUTE_TIMEOUT and time.time() - t < 30 and rep["stopped"]["category"] == "COMPUTE_TIMEOUT"
    assert len(calls(d)) == 1 and not (d / "candidate" / "result_a.json").exists()


def test_a_session_lost_before_the_calculation_ends_the_batch_without_calculating(tmp_path):
    d = toy(tmp_path)
    life = iter([True, False])
    ran = []
    got, rep = DB.run_batch(d, plan(), window=lambda p: "ok", alive=lambda pid: next(life), out=lambda s: None, computer=lambda *a: ran.append(a) or (0, ""))
    assert got == DB.SESSION_LOST and ran == [] and len(calls(d)) == 1


def test_a_compute_step_must_declare_its_time_limit_and_a_new_result(tmp_path):
    d = toy(tmp_path)
    p = plan()
    del p["steps"][1]["timeout_s"]
    assert DB.run_batch(d, p, window=lambda q: "ok", out=lambda s: None)[0] == DB.PLAN_ERROR and calls(d) == []
    (d / "candidate" / "result_a.json").write_text("{}", "utf-8")
    assert DB.run_batch(d, plan(), window=lambda q: "ok", out=lambda s: None)[0] == DB.PLAN_ERROR and calls(d) == []


def test_the_compute_step_through_the_real_command_line(tmp_path):
    d = toy(tmp_path)
    pf = tmp_path / "plan.json"
    pf.write_text(json.dumps(plan(kind="pose")), "utf-8")
    r = subprocess.run([sys.executable, "-B", "-m", "tools.diag_batch", "run", "--session", str(d), "--plan", str(pf), "--log", str(tmp_path / "log.jsonl")], cwd=str(REPO), capture_output=True, text=True)
    assert r.returncode == 0 and "BATCH COMPLETE: 3 of 3" in r.stdout
    doc = json.loads((d / "candidate" / "result_a.json").read_text())
    assert doc["schema"] == PM.POSE_SCHEMA and doc["calculated"]["outside_the_application_by"].startswith("tools/diag_measure.py")


# ------------------------------------------------------------------------------------------------------------------------------------------------ the self-test request
def empty_world(tmp_path):
    w = PROFILE.build(tmp_path, 30, 3, 3)
    s = dict(w["session"], opened=None)                                    # an empty-scene session opened no file
    (w["d"] / "SESSION.json").write_text(json.dumps(s), "utf-8")
    return w, s


def st_req(w, s, **over):
    return dict({"op": "selftest", "session": s["session"], "queued_epoch": time.time(), "test": "pose_snapshot", "vertices": 5000, "garment_vertices": 3000,
                 "out": str(w["d"] / "selftest" / "run_a.npz")}, **over)


def test_a_selftest_is_data_and_is_refused_in_a_session_that_opened_a_file(tmp_path):
    w, s = empty_world(tmp_path)
    assert DE.request_kind(w["d"], st_req(w, s)) == ("selftest", [])
    assert DE.authorize(w["repo"], w["d"], st_req(w, s), s, phase="execute") == []
    with_file = dict(s, opened={"path": "x.blend", "sha256": "a" * 64})
    assert any("empty-scene" in x for x in DE.authorize(w["repo"], w["d"], st_req(w, s), with_file, phase="execute"))


@pytest.mark.parametrize("over,word", [({"test": "run_my_code"}, "test must be"), ({"vertices": 10 ** 9}, "vertices"), ({"vertices": True}, "vertices"), ({"file": "steps/x.py"}, "unknown field"),
                                       ({"code": "import os"}, "unknown field"), ({"out": "C:/elsewhere/a.npz"}, "out must be"), ({"out": None}, "out must name")])
def test_a_selftest_names_no_code_and_writes_nowhere_else(tmp_path, over, word):
    w, s = empty_world(tmp_path)
    bad = DE.authorize(w["repo"], w["d"], st_req(w, s, **over), s, phase="execute")
    assert any(word in x for x in bad), bad


def test_a_selftest_path_outside_its_folder_or_an_existing_file_is_refused(tmp_path):
    w, s = empty_world(tmp_path)
    d = w["d"]
    for o in (d / "steps" / "a.npz", d / "selftest" / ".." / "steps" / "a.npz", d / "cmd" / "a.npz", d / "selftest" / "a.json"):
        assert DE.authorize(w["repo"], d, st_req(w, s, out=str(o)), s, phase="execute"), o
    (d / "selftest").mkdir()
    (d / "selftest" / "run_a.npz").write_bytes(b"earlier")
    assert any("exists" in x for x in DE.authorize(w["repo"], d, st_req(w, s), s, phase="execute"))


def test_through_the_queue_a_selftest_may_write_its_one_file_and_nothing_else(tmp_path):
    w, s = empty_world(tmp_path)
    d = w["d"]
    (d / "selftest").mkdir()
    got = []

    def app(c):
        got.append(c)
        a = PS.synthetic_arrays(c["vertices"], c["garment_vertices"])
        PS.write_snapshot(c["out"], a, PS.synthetic_meta(a, c["session"]))
    (d / "cmd" / "1799000000001.json").write_text(json.dumps(st_req(w, s)), "utf-8")
    assert DE.process_next(d, s, w["repo"], app) == "ok" and got[0]["request"] == "1799000000001.json"
    assert (d / "selftest" / "run_a.npz").is_file() and not (json.loads((d / "SESSION.json").read_text()) or {}).get("tainted")
    (d / "cmd" / "1799000000002.json").write_text(json.dumps(st_req(w, s, out=str(d / "selftest" / "run_b.npz"))), "utf-8")
    text = DE.process_next(d, s, w["repo"], lambda c: (d / "steps" / "extra.py").write_text("x", "utf-8"))
    assert "BOUNDARY VIOLATED" in text


def test_the_application_side_of_a_selftest_refuses_a_scene_with_a_file_and_an_unknown_test():
    class Data:
        filepath = "C:/some/avatar.blend"

    class Bpy:
        data = Data()
    ok = {"test": "pose_snapshot", "vertices": 5000, "garment_vertices": 3000, "out": "x.npz"}
    with pytest.raises(ValueError, match="file open"):
        DE.run_selftest(ok, Bpy())
    with pytest.raises(ValueError, match="unknown test"):
        DE.run_selftest(dict(ok, test="other"), Bpy())


# ------------------------------------------------------------------------------------------------------------------------------------------------ the live entry points
def test_the_live_measuring_steps_driver_and_controller_are_the_tracked_ones_when_the_folder_exists():
    live = Path("C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-arm-a/session")
    if not live.is_dir():
        pytest.skip("the Lord Z arm session folder is not on this host")
    t = REPO / "tools" / "diag_session"
    for rel, src in (("steps/m04_measure_pose.py", t / "steps" / "m04_measure_pose.py"), ("steps/h02_hand_orientation.py", t / "steps" / "h02_hand_orientation.py"),
                     ("session_driver.py", t / "lord-z-arm-a" / "session_driver.py"), ("ctl.py", t / "lord-z-arm-a" / "ctl.py")):
        assert (live / rel).read_bytes() == src.read_bytes(), "%s in the live session folder is not the tracked file" % rel


def test_the_tracked_measuring_steps_calculate_nothing_in_the_application():
    for name in ("m04_measure_pose.py", "h02_hand_orientation.py"):
        text = (REPO / "tools" / "diag_session" / "steps" / name).read_text(encoding="utf-8")
        assert "session_step" in text and "BVHTree" not in text and "ray_cast" not in text and "for v in" not in text
