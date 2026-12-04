"""The receipt reader RE-DERIVES the geometry view numbers from the exact bound captures (factory.qa.face_geometry_rederive), it does not merely re-judge the stored numbers.
SYNTHETIC world only (fidelity_fixtures): nothing here is Relay evidence and no limit here is a Relay limit.  Every must-fail below keeps the stored numbers BELOW the frozen
limits (or the hashes correct) so only the re-derivation can catch it.

Authority: Approved Meshy source = binding construction and appearance authority. Reviewed interface = authorized derivative topology carrier."""
from __future__ import annotations

import copy
import json
import os
import shutil
import time

import pytest

from factory.qa import face_fidelity as FF
from factory.qa import face_geometry_rederive as GR
from factory.qa import face_records as FR
from tests.unit.qa import fidelity_fixtures as X

REDERIVED = "re-derived"


def _doc(result):
    return {"schema": "face-fidelity-receipt/2", "product": "relay", "lineage": "relay-v1", "candidate": result["candidate"], "source": result["source"],
            "capture_manifest": result["capture_manifest"], "camera_set_sha256": result["camera_set_sha256"], "thresholds": result["thresholds"],
            "thresholds_sha256": result["thresholds_sha256"], "threshold_class": copy.deepcopy(result["threshold_class"]), "evidence": copy.deepcopy(result["evidence"]),
            "operation": {"stage": FR.FIDELITY_STAGE, "plan_id": "p", "writer_id": "w", "operation_id": "o"}, "operation_record": {"path": "x", "sha256": "0" * 64},
            "synthetic_control": False}


def _check(env, result, monkeypatch, edit=None):
    """The PRODUCTION reader (fidelity_receipt_problems) over a receipt built from `result` and edited by `edit(doc)`."""
    monkeypatch.setattr(FR, "scope", lambda repo_root, product: {"product": "relay", "lineage": "relay-v1"})
    monkeypatch.setattr(FR, "operation_record_problems", lambda *a, **k: (None, []))
    doc = _doc(result)
    if edit:
        edit(doc)
    p = env["root"] / "receipt.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return FR.fidelity_receipt_problems(env["root"], "relay", p)[2]


def _geo(problems):
    return [p for p in problems if REDERIVED in p or "swapped" in p or "different candidate" in p or "stale" in p or "role" in p or "was written for camera" in p
            or "different registration" in p or "missing" in p or "changed since" in p or "not the manifest" in p]


@pytest.fixture
def world(tmp_path, monkeypatch):
    env = X.build_env(tmp_path)
    t0 = time.perf_counter()
    res = X.measure(env)
    return type("W", (), {"env": env, "res": res, "measure_s": time.perf_counter() - t0, "mp": monkeypatch})


# ------------------------------------------------------------------ positive control
def test_a_genuine_receipt_passes_the_whole_reader_and_the_geometry_rederivation(world):
    assert _check(world.env, world.res, world.mp) == []
    doc = _doc(world.res)
    man = json.loads(world.env["manifest"].read_text("utf-8"))
    assert GR.reader_problems(world.env["root"], doc, {}, man, world.env["manifest"].parent, world.res["source"]["sha256"]) == []


def test_the_rederived_numbers_equal_the_measured_numbers_for_every_key(world):
    """Same pure functions on the same bound bytes: the stored and the re-derived dictionaries are identical, key for key."""
    env, res = world.env, world.res
    man = json.loads(env["manifest"].read_text("utf-8"))
    imgs = {i["camera"]: i for i in man["images"] if i["mode"] == FF.CAPTURE_MODE}
    msks = {m["camera"]: m for m in man["masks"] if m["region"] == "transition"}
    for cam, c in zip(man["cameras"], res["evidence"]["cameras"]):
        sa, sm = FF.read_fcap(env["manifest"].parent / imgs[cam["name"]]["file"])
        ka, km = FF.read_fcap(env["root"] / c["candidate_capture"]["path"])
        mask = FF.read_fcap(env["manifest"].parent / msks[cam["name"]]["file"])[0]["mask"].astype(bool)
        assert GR.recompute_camera(sa, sm, ka, km, cam, mask, man.get("material_equivalence"), FF.continuity_masks(man, env["manifest"].parent, cam["name"])) == c["measurements"]


def test_cost_is_recorded_and_the_rederivation_is_fast_on_synthetic_fixtures(world):
    doc = _doc(world.res)
    man = json.loads(world.env["manifest"].read_text("utf-8"))
    t0 = time.perf_counter()
    for _ in range(3):
        GR.reader_problems(world.env["root"], doc, {}, man, world.env["manifest"].parent, world.res["source"]["sha256"])
    per = (time.perf_counter() - t0) / 3
    print(f"\nCOST synthetic 3 cameras x {X.RES}px: re-derivation {per * 1000:.1f} ms/receipt; whole measure() {world.measure_s * 1000:.0f} ms")
    assert per < 2.0


# ------------------------------------------------------------------ must-fail: an altered geometry number, per verdict-bearing key class
GEOMETRY_KEYS = ("depth_p95_norm", "silhouette_mismatch", "normal_p99_deg", "material_mismatch", "source_coverage_fraction", "joint_coverage_fraction",
                 "mask_area_fraction", "measured_pixel_fraction", "boundary_normal_jump_excess_p99_deg", "boundary_material_mismatch", "boundary_pairs",
                 "unmasked_depth_dev_p99_norm", "unmasked_depth_dev_max_norm", "unmasked_depth_defect_area_fraction",
                 "resid_inward_max_mm", "resid_inward_component_mm2", "resid_local_mean_6mm_max_mm", "resid_local_mean_8mm_max_mm", "resid_local_mean_12mm_max_mm", "resid_flip_normal_component_mm2")


@pytest.mark.parametrize("key", GEOMETRY_KEYS)
def test_must_fail__an_altered_geometry_number_is_caught_even_when_it_stays_inside_the_limit(world, key):
    def edit(d):
        m = d["evidence"]["cameras"][0]["measurements"]
        assert key in m
        m[key] = m[key] + 1.0 if key == "boundary_pairs" else (m[key] * 0.5 if m[key] > 1e-6 else m[key] + 1e-6)      # smaller = "better": a limit check alone would accept it
    p = _check(world.env, world.res, world.mp, edit)
    assert any(REDERIVED in m and key in m for m in p), p


@pytest.mark.parametrize("key", GEOMETRY_KEYS)
def test_must_fail__every_verdict_bearing_key_is_covered_by_the_measurement(world, key):
    assert key in world.res["evidence"]["cameras"][0]["measurements"]


def test_must_fail__a_dropped_or_extra_measurement_key_is_caught(world):
    p = _check(world.env, world.res, world.mp, lambda d: d["evidence"]["cameras"][1]["measurements"].pop("material_mismatch"))
    assert any(REDERIVED in m and "material_mismatch" in m for m in p), p
    p = _check(world.env, world.res, world.mp, lambda d: d["evidence"]["cameras"][1]["measurements"].update(invented=0.0))
    assert any(REDERIVED in m for m in p), p


def test_must_fail__altered_continuity_aggregates_are_caught(world):
    def edit_n(d):
        d["evidence"]["normal_continuity"]["p99_deg"] = world.res["evidence"]["normal_continuity"]["p99_deg"] + 0.5
    def edit_m(d):
        d["evidence"]["material_continuity"]["mismatch_fraction"] = world.res["evidence"]["material_continuity"]["mismatch_fraction"] + 0.001
    assert any("normal_continuity" in m and REDERIVED in m for m in _check(world.env, world.res, world.mp, edit_n))
    assert any("material_continuity" in m and REDERIVED in m for m in _check(world.env, world.res, world.mp, edit_m))


def test_a_float_difference_within_the_declared_tolerance_is_not_a_refusal(world):
    def edit(d):
        d["evidence"]["cameras"][0]["measurements"]["depth_p95_norm"] += GR.FLOAT_TOL / 10
    assert _check(world.env, world.res, world.mp, edit) == []


# ------------------------------------------------------------------ must-fail: swapped captures
def test_must_fail__candidate_and_source_captures_swapped(world):
    def edit(d):
        c = d["evidence"]["cameras"][0]
        c["source_capture"], c["candidate_capture"] = c["candidate_capture"], c["source_capture"]
    p = _check(world.env, world.res, world.mp, edit)
    assert any("swapped or foreign" in m or "swapped" in m for m in p), p


def test_must_fail__left_and_right_camera_candidate_captures_swapped(world):
    def edit(d):
        a, b = d["evidence"]["cameras"][0], d["evidence"]["cameras"][1]
        a["candidate_capture"], b["candidate_capture"] = b["candidate_capture"], a["candidate_capture"]            # both files hash correctly: each is the other camera's
    p = _check(world.env, world.res, world.mp, edit)
    assert any("was written for camera" in m for m in p), p


def test_must_fail__left_and_right_camera_source_captures_swapped(world):
    def edit(d):
        a, b = d["evidence"]["cameras"][0], d["evidence"]["cameras"][1]
        a["source_capture"], b["source_capture"] = b["source_capture"], a["source_capture"]
    p = _check(world.env, world.res, world.mp, edit)
    assert any("not the manifest's source capture" in m for m in p), p


def test_must_fail__the_candidate_capture_file_itself_replaced_by_the_source_capture_bytes(world):
    """The recorded hash is updated to match the replaced bytes (so the file-hash check passes): the capture's own meta says it is a source capture."""
    env = world.env
    man = json.loads(env["manifest"].read_text("utf-8"))
    src_file = env["manifest"].parent / next(i["file"] for i in man["images"] if i["camera"] == "front")
    cand_file = env["root"] / world.res["evidence"]["cameras"][0]["candidate_capture"]["path"]
    shutil.copyfile(src_file, cand_file)
    sha = FF._file_sha(cand_file)

    def edit(d):
        d["evidence"]["cameras"][0]["candidate_capture"]["sha256"] = sha
    p = _check(env, world.res, world.mp, edit)
    assert any("front" in m and ("role" in m or "different candidate" in m) for m in p), p


# ------------------------------------------------------------------ must-fail: stale captures
def _second_measure(world, out_name, **head_kw):
    X.write_glb(world.env["candidate"], X.candidate_parts(**head_kw))
    return X.measure(world.env, out_dir=world.env["root"] / "builds/_work" / out_name)


def test_must_fail__captures_of_an_earlier_candidate_paired_with_the_current_candidate(world):
    """Stale: the receipt's candidate is B but its capture entries point at A's (correctly hashed) captures."""
    res_b = _second_measure(world, "relay-fidelity-b", flatten=0.97)
    assert res_b["candidate"]["sha256"] != world.res["candidate"]["sha256"]

    def edit(d):
        for c, a in zip(d["evidence"]["cameras"], world.res["evidence"]["cameras"]):
            c["candidate_capture"] = a["candidate_capture"]                          # A's captures, A's hashes
    p = _check(world.env, res_b, world.mp, edit)
    assert any("different candidate" in m for m in p), p


def test_must_fail__a_candidate_capture_older_than_the_candidate_it_claims_to_measure(world):
    cf = world.env["root"] / world.res["evidence"]["cameras"][0]["candidate_capture"]["path"]
    old = time.time() - 3600
    os.utime(cf, (old, old))                                                          # content unchanged, hash unchanged
    p = _check(world.env, world.res, world.mp)
    assert any("stale" in m and "older than" in m for m in p), p


# ------------------------------------------------------------------ must-fail: correct hashes, FOREIGN measurement
def test_must_fail__numbers_of_one_measurement_with_correctly_hashed_captures_of_another(world):
    """Receipt B's NUMBERS and candidate identity, but A's captures (hash-correct, but they belong to measurement A)."""
    res_b = _second_measure(world, "relay-fidelity-b", flatten=0.9, swap_iris=True)

    def edit(d):
        for c, a in zip(d["evidence"]["cameras"], world.res["evidence"]["cameras"]):
            c["candidate_capture"] = a["candidate_capture"]
    p = _check(world.env, res_b, world.mp, edit)
    assert _geo(p), p
    assert any("different candidate" in m for m in p), p


def test_must_fail__A_numbers_on_B_captures_with_A_candidate_identity_is_still_caught_by_the_recomputation(world):
    """The captures are B's, hash-correct AND the receipt claims A's candidate sha: only the capture's own bound candidate / the numbers can expose it."""
    res_b = _second_measure(world, "relay-fidelity-b", flatten=0.9, swap_iris=True)

    def edit(d):
        d["candidate"] = copy.deepcopy(world.res["candidate"])
        for c, b in zip(d["evidence"]["cameras"], res_b["evidence"]["cameras"]):
            c["candidate_capture"] = b["candidate_capture"]
    # the candidate file on disk is now B's, so the existing freshness check also fires; assert the geometry layer independently refuses
    doc = _doc(world.res)
    edit(doc)
    man = json.loads(world.env["manifest"].read_text("utf-8"))
    p = GR.reader_problems(world.env["root"], doc, {}, man, world.env["manifest"].parent, world.res["source"]["sha256"])
    assert any("different candidate" in m for m in p), p


def test_must_fail__B_captures_with_A_numbers_when_the_candidate_identity_is_B(world):
    """Identity and capture hashes are all correct for B; the NUMBERS are A's (a foreign measurement): the recomputation refuses."""
    res_b = _second_measure(world, "relay-fidelity-b", flatten=0.9, swap_iris=True)
    assert res_b["evidence"]["cameras"][0]["measurements"] != world.res["evidence"]["cameras"][0]["measurements"]

    def edit(d):
        for c, a in zip(d["evidence"]["cameras"], world.res["evidence"]["cameras"]):
            c["measurements"] = copy.deepcopy(a["measurements"])
        d["evidence"]["normal_continuity"] = copy.deepcopy(world.res["evidence"]["normal_continuity"])
        d["evidence"]["material_continuity"] = copy.deepcopy(world.res["evidence"]["material_continuity"])
    p = _check(world.env, res_b, world.mp, edit)
    assert any(REDERIVED in m for m in p), p


# ------------------------------------------------------------------ must-fail: missing / changed capture files
@pytest.mark.parametrize("which", ("candidate", "source"))
def test_must_fail__a_missing_capture_file(world, which):
    env = world.env
    c = world.res["evidence"]["cameras"][1]
    f = env["root"] / c[f"{which}_capture"]["path"]
    f.unlink()
    p = _check(env, world.res, world.mp)
    assert any(which in m and "missing" in m for m in p), p


def test_must_fail__a_missing_transition_mask(world):
    env = world.env
    man = json.loads(env["manifest"].read_text("utf-8"))
    (env["manifest"].parent / next(m["file"] for m in man["masks"] if m["camera"] == "front")).unlink()
    p = _check(env, world.res, world.mp)
    assert any("transition mask" in m and "missing" in m for m in p), p


def test_must_fail__a_changed_candidate_capture_file(world):
    f = world.env["root"] / world.res["evidence"]["cameras"][0]["candidate_capture"]["path"]
    b = bytearray(f.read_bytes())
    b[-1] ^= 0xFF
    f.write_bytes(bytes(b))
    p = _check(world.env, world.res, world.mp)
    assert any("candidate capture" in m and "changed since" in m for m in p), p
