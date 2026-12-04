"""GAP-5 APPEARANCE extension: the approved Meshy GLB is the binding construction AND appearance authority, so identical geometry with different texture must be MEASURED, not passed.
SYNTHETIC textured controls only (a real PNG skin texture, two different eye textures, an emissive gem) - none of this is Relay appearance evidence."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from PIL import Image

from factory.qa import face_appearance as APP
from factory.qa import face_fidelity as FF
from tests.unit.qa import appearance_fixtures as A
from tests.unit.qa import fidelity_fixtures as X
from tests.unit.qa.test_face_fidelity import _reader_problems

THR = A.THR


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return A.World(tmp_path_factory.mktemp("app_world"))


@pytest.fixture(scope="module")
def unmasked(tmp_path_factory):
    """The gem is NOT in any transition mask here (so a change to it is a change OUTSIDE the permitted region)."""
    return A.World(tmp_path_factory.mktemp("app_unmasked"), masks={"front": None, "eye_l": None, "eye_r": None})


def _failing(fails, *needles):
    return all(any(n in f for f in fails) for n in needles)


# ------------------------------------------------------------------ positive controls
def test_positive__byte_identical_derivative_measures_zero_and_passes(world):
    nums, fails = world.failures("same", path=world.source)
    for name, m in nums["cameras"].items():
        for k, v in m.items():
            if k in ("detail_ratio",):
                assert v == pytest.approx(1.0, abs=1e-6), (name, k)
            elif k in ("mask_area_fraction", "eye_side_margin"):
                continue
            else:
                assert v == 0.0, (name, k, v)
    assert nums["global"]["texture_pixel_mismatch_fraction"] == 0.0 and fails == []
    assert nums["cameras"]["eye_l"]["eye_side_margin"] > THR["matched_view_min"]["eye_side_margin"]      # the positive control really discriminates the eye sides


def test_positive__a_resplit_derivative_node_layout_passes(world):
    nums, fails = world.failures("split", scene_kw=dict(split=True))
    assert fails == [] and all(m["albedo_err_mean"] < 1e-6 for m in nums["cameras"].values())


def test_positive__allowed_material_renaming_with_identical_bound_content_passes(world):
    nums, man, _ = world.candidate("renamed", scene_kw=dict(skin_name="completely_different_skin_name"))
    assert APP.threshold_failures(nums, THR) == []
    sm, cm = world.src_man["bindings"]["materials"], man["bindings"]["materials"]
    assert [m["name"] for m in sm] != [m["name"] for m in cm]
    assert [m["definition_sha256"] for m in sm] == [m["definition_sha256"] for m in cm]            # the definition hash ignores the name
    assert world.src_man["bindings"]["images"] == man["bindings"]["images"]


def test_positive__khr_texture_transform_equals_the_same_shift_baked_into_the_uvs(tmp_path):
    w = A.World(tmp_path, source_kw=dict(head_transform={"offset": [0.0, 0.05]}))
    nums, fails = w.failures("baked", scene_kw=dict(uv_shift=(0.0, 0.05)))
    assert fails == [], fails
    assert max(m["albedo_err_mean"] for m in nums["cameras"].values()) < 1e-3


def test_positive__a_permitted_functional_change_confined_to_the_mask_passes_and_the_same_change_outside_it_fails(world, unmasked):
    change = dict(gem_rgb=(0.1, 0.9, 0.1))                                                         # the gem is the functional-transition region in `world`
    nums, fails = world.failures("gem_in_mask", scene_kw=change)
    assert fails == [] and nums["cameras"]["front"]["albedo_err_mean"] == 0.0
    nums2, fails2 = unmasked.failures("gem_outside_mask", scene_kw=change)                          # identical candidate bytes, mask elsewhere
    assert nums2["cameras"]["front"]["albedo_bad_fraction"] > THR["matched_view_max"]["albedo_bad_fraction"]
    assert _failing(fails2, "albedo_bad_fraction")
    cheek = dict(head_png=A.recolor(A.HEAD_PNG, (54, 56, 74, 76), (255, 0, 0)))                    # a change of comparable kind on the skin, outside the gem mask
    n3, f3 = world.failures("cheek", scene_kw=cheek)
    assert n3["cameras"]["front"]["albedo_err_mean"] > THR["matched_view_max"]["albedo_err_mean"] and _failing(f3, "albedo_err_mean")


# ------------------------------------------------------------------ MUST-FAIL regressions
def test_must_fail__identical_geometry_with_a_blurred_texture(world):
    nums, fails = world.failures("blur", scene_kw=dict(head_png=A.blur(A.HEAD_PNG)))
    assert nums["cameras"]["front"]["detail_ratio"] < 0.5 and _failing(fails, "detail_ratio", "albedo_err_mean")        # blur FAILS (edge/detail retention)
    assert nums["cameras"]["front"]["uv_displacement_p95"] == 0.0                                                   # geometry/UV identical: only the appearance differs


def test_must_fail__shifted_uvs(world):
    nums, fails = world.failures("shift", scene_kw=dict(uv_shift=(0.05, 0.0)))
    assert nums["cameras"]["front"]["uv_displacement_p95"] == pytest.approx(0.05, abs=1e-4) and _failing(fails, "uv_displacement_p95", "albedo_err_mean")


def test_must_fail__missing_texture(world):
    nums, fails = world.failures("notex", scene_kw=dict(head_textured=False))
    assert nums["cameras"]["front"]["missing_texture_fraction"] > 0.9 and _failing(fails, "missing_texture_fraction")


def test_must_fail__black_replacement_texture(world):
    nums, fails = world.failures("black", scene_kw=dict(head_png=A.black(A.HEAD_PNG)))
    assert nums["cameras"]["front"]["black_excess_fraction"] > 0.9 and _failing(fails, "black_excess_fraction")


def test_must_fail__lost_emission(unmasked):
    nums, fails = unmasked.failures("noemit", scene_kw=dict(gem_emission=False))
    assert nums["cameras"]["front"]["emissive_loss_fraction"] > 0.9 and _failing(fails, "emissive_loss_fraction")


def test_must_fail__lost_emission_cannot_hide_behind_a_texture_swap_of_the_same_kind_inside_the_mask(world):
    # the gem is masked here, so the per-view number is blind to it - but the bound texture identity is not
    nums, fails = world.failures("noemit_masked", scene_kw=dict(gem_emission=False))
    assert nums["cameras"]["front"]["emissive_loss_fraction"] == 0.0
    assert nums["global"]["texture_pixel_mismatch_fraction"] > 0 and _failing(fails, "texture_pixel_mismatch_fraction")


def test_must_fail__eye_texture_applied_to_the_wrong_side(world):
    nums, fails = world.failures("swap", scene_kw=dict(swap_eyes=True))
    for cam in ("eye_l", "eye_r"):
        m = nums["cameras"][cam]
        assert m["eye_side_margin"] < 0 < m["eye_own_err_mean"]                                     # each eye now resembles ITS OPPOSITE side more than its own
        assert _failing([f for f in fails if cam in f], "eye_side_margin", "eye_own_err_mean")
    # a plain albedo mean in the full-frame view would have been blind to it
    assert nums["cameras"]["front"]["albedo_err_mean"] < THR["matched_view_max"]["albedo_err_mean"]


def test_must_fail__oversized_transition_mask_is_refused_and_would_hide_the_defect_if_accepted(tmp_path):
    src = tmp_path / "s.glb"
    A.write_scene(src)
    big = A.head_masks(src)
    with pytest.raises(FF.FidelityRefused, match="more than the frozen maximum"):
        APP.capture_appearance(src, A.cameras(), big, tmp_path / "refused", role="source", max_mask_area_fraction=THR["max_mask_area_fraction"])
    permissive = dict(THR, max_mask_area_fraction=1.0, global_max={"texture_pixel_mismatch_fraction": 1.0})
    w = A.World(tmp_path / "permissive", thr=permissive, masks=big)
    nums, fails = w.failures("blur_hidden", scene_kw=dict(head_png=A.blur(A.HEAD_PNG)))
    assert fails == [], "the oversized mask hid a fully blurred head - that is why the maximum area is frozen"
    legit = A.World(tmp_path / "legit")                                                              # the SAME defect with the legitimate small mask is caught
    assert legit.failures("blur_caught", scene_kw=dict(head_png=A.blur(A.HEAD_PNG)))[1]
    # and the reader-side check refuses a mask that grew after the thresholds were frozen
    nums["cameras"]["front"]["mask_area_fraction"] = 0.9
    assert _failing(APP.threshold_failures(nums, THR), "transition mask area")


def test_must_fail__same_material_name_with_changed_texture_bytes(world):
    nums, man, _ = world.candidate("same_name", scene_kw=dict(head_png=A.invert(A.HEAD_PNG)))
    assert [m["name"] for m in man["bindings"]["materials"]] == [m["name"] for m in world.src_man["bindings"]["materials"]]               # the NAME is unchanged
    assert man["bindings"]["materials"][0]["definition_sha256"] != world.src_man["bindings"]["materials"][0]["definition_sha256"]
    assert nums["global"]["texture_pixel_mismatch_fraction"] > 0
    assert _failing(APP.threshold_failures(nums, THR), "albedo_err_mean", "texture_pixel_mismatch_fraction")


def test_must_fail__candidate_capture_missing_a_required_camera(world):
    _, _, ent = world.candidate("cam_missing_base")
    ent = {k: v for k, v in ent.items() if k != "eye_r"}
    with pytest.raises(FF.FidelityRefused, match="do not cover camera"):
        APP.measure_entries(world.src_entries, ent, THR, world.cams, world.src_man["bindings"], world.src_man["bindings"])


def test_must_fail__candidate_capture_missing_a_required_layer(world):
    _, man, ent = world.candidate("layer_missing_base")
    f = ent["front"]["path"]
    arrs, meta = FF.read_fcap(f)
    del arrs["emissive"]
    sha = FF.write_fcap(f, arrs, meta)                                                              # a CONSISTENTLY re-hashed capture that simply lacks the layer
    hashed = {**ent, "front": {**ent["front"], "sha256": sha}}
    with pytest.raises(FF.FidelityRefused, match="lacks required layers"):
        APP.measure_entries(world.src_entries, hashed, THR, world.cams, world.src_man["bindings"], man["bindings"])
    undeclared = {**ent, "front": {**ent["front"], "sha256": sha, "layers": [l for l in ent["front"]["layers"] if l != "emissive"]}}
    with pytest.raises(FF.FidelityRefused, match="does not declare required layers"):
        APP.measure_entries(world.src_entries, undeclared, THR, world.cams, world.src_man["bindings"], man["bindings"])


def test_must_fail__a_changed_capture_file_and_a_candidate_chosen_mask_are_refused(world):
    _, man, ent = world.candidate("tamper_base")
    f = ent["eye_l"]["path"]
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(FF.FidelityRefused, match="changed since it was recorded"):
        APP.measure_entries(world.src_entries, ent, THR, world.cams, world.src_man["bindings"], man["bindings"])
    with pytest.raises(FF.FidelityRefused, match="not the frozen source mask"):
        world.candidate("own_mask", scene_kw={}, masks={"front": None, "eye_l": None, "eye_r": None})


def test_must_fail__an_undecodable_or_unsupported_texture_is_unmeasured_never_skipped(tmp_path):
    for tag, raw, why in (("garbage", b"this is not an image", "cannot be decoded"), ("truncated", A.HEAD_PNG[:60], "cannot be decoded")):
        A.write_scene(tmp_path / f"{tag}.glb", head_png=raw)
        with pytest.raises(FF.FidelityRefused, match=why):
            APP.capture_appearance(tmp_path / f"{tag}.glb", A.cameras(), {}, tmp_path / tag, role="candidate", max_mask_area_fraction=1.0)
    import io
    b = io.BytesIO()
    Image.fromarray(np.full((8, 8), 1000, np.uint16)).save(b, "PNG")                                 # 16-bit grey: a pixel format this tool does not sample
    A.write_scene(tmp_path / "u16.glb", head_png=b.getvalue())
    with pytest.raises(FF.FidelityRefused, match="unsupported pixel format"):
        APP.capture_appearance(tmp_path / "u16.glb", A.cameras(), {}, tmp_path / "u16", role="candidate", max_mask_area_fraction=1.0)


def test_must_fail__null_or_missing_thresholds_are_unmeasured_and_never_pass(world):
    assert APP.threshold_problems(None) and APP.threshold_problems({})
    for path in (("matched_view_max", "albedo_err_mean"), ("matched_view_min", "detail_ratio"), ("global_max", "texture_pixel_mismatch_fraction"), ("max_mask_area_fraction",),
                 ("matched_view_max", "eye_own_err_mean"), ("matched_view_min", "eye_side_margin")):
        thr = copy.deepcopy(THR)
        d = thr
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = None
        assert APP.threshold_problems(thr, ["front", "eye_l", "eye_r"]), path
        with pytest.raises(FF.FidelityRefused, match="UNMEASURED"):
            APP.measure_entries(world.src_entries, world.candidate("nullthr", path=world.source)[2], thr, world.cams, world.src_man["bindings"], world.src_man["bindings"])
    nums = world.candidate("nullthr", path=world.source)[0]
    broken = copy.deepcopy(THR)
    broken["matched_view_max"]["albedo_err_mean"] = None
    assert _failing(APP.threshold_failures(nums, broken), "no frozen limit")                         # even the recomputation fails closed
    assert APP.threshold_problems(dict(THR, bogus=1)) == [] and APP.threshold_problems(dict(THR, matched_view_max={**THR["matched_view_max"], "typo_metric": 1.0}))


# ------------------------------------------------------------------ the full measure() path and the reader
@pytest.fixture
def env(tmp_path):
    return A.build_env(tmp_path)


def test_integration__the_positive_control_passes_the_reader_with_appearance_recomputed(env, monkeypatch):
    r = X.measure(env)
    ap = r["evidence"]["appearance"]
    assert ap["tool"] == {"name": APP.TOOL_NAME, "version": APP.TOOL_VERSION} and sorted(ap["layers"]) == sorted(APP.REQUIRED_LAYERS)
    assert {c["name"] for c in ap["cameras"]} == {"front", "eye_l", "eye_r"} and all(len(c["mask_sha256"]) == 64 for c in ap["cameras"])
    assert ap["thresholds_sha256"] == FF._canon_sha(THR) and not _bools(ap)
    assert _reader_problems(env, r, monkeypatch) == []


def _bools(o):
    if isinstance(o, bool):
        return [o]
    if isinstance(o, dict):
        return [b for v in o.values() for b in _bools(v)]
    if isinstance(o, list):
        return [b for v in o for b in _bools(v)]
    return []


def test_integration__identical_geometry_blurred_texture_passes_every_geometric_check_and_is_rejected_on_appearance(tmp_path, monkeypatch):
    e = A.build_env(tmp_path, candidate_kw=dict(head_png=A.blur(A.HEAD_PNG)))
    r = X.measure(e)
    for m in (c["measurements"] for c in r["evidence"]["cameras"]):
        assert m["depth_p95_norm"] == 0.0 and m["silhouette_mismatch"] == 0.0 and m["material_mismatch"] == 0.0           # GAP-5 geometry is BLIND to this defect
    probs = _reader_problems(e, r, monkeypatch)
    assert not [p for p in probs if "appearance" not in p], probs
    assert _failing(probs, "appearance albedo_err_mean", "appearance detail_ratio")


def test_integration__hand_edited_appearance_numbers_or_layer_bytes_do_not_hold(env, monkeypatch):
    good = X.measure(env)
    bad_env = A.build_env(env["root"].parent / "second", candidate_kw=dict(head_png=A.blur(A.HEAD_PNG)))
    blurred = X.measure(bad_env)
    blurred["evidence"]["appearance"]["cameras"][0]["measurements"] = dict(good["evidence"]["appearance"]["cameras"][0]["measurements"])    # claim the good numbers
    assert _failing(_reader_problems(bad_env, blurred, monkeypatch), "not what the bound layers measure")
    f = env["root"] / good["evidence"]["appearance"]["cameras"][1]["candidate_layers"]["path"]
    f.write_bytes(f.read_bytes() + b"tamper")
    assert _failing(_reader_problems(env, good, monkeypatch), "changed since it was recorded")


def test_integration__a_receipt_without_an_appearance_section_is_unmeasured_not_a_pass(env, monkeypatch):
    r = X.measure(env)
    r = copy.deepcopy(r)
    del r["evidence"]["appearance"]
    probs = _reader_problems(env, r, monkeypatch)
    assert probs and _failing(probs, "appearance"), probs


def test_integration__missing_appearance_in_contract_or_manifest_refuses_the_measurement(tmp_path):
    e = A.build_env(tmp_path / "nomanifest", freeze_appearance=False)
    with pytest.raises(FF.FidelityRefused, match="no source appearance layers|never frozen|frozen"):
        X.measure(e)
    e2 = A.build_env(tmp_path / "nocontract", appearance_thresholds=None, freeze_appearance=False)
    with pytest.raises(FF.FidelityRefused, match="appearance is UNMEASURED|no source appearance layers"):
        X.measure(e2)


def test_integration__frozen_appearance_thresholds_cannot_be_edited_after_freezing(env, monkeypatch):
    r = X.measure(env)
    c = json.loads(env["contract"].read_text("utf-8"))
    c["threshold_classes"]["source_copy_integrity"]["appearance_thresholds"]["matched_view_max"]["albedo_err_mean"] = 0.9      # loosen AFTER the source captures were frozen
    env["contract"].write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="appearance thresholds are not the ones frozen|limits of threshold class"):
        X.measure(env)
    assert _failing(_reader_problems(env, r, monkeypatch), "frozen appearance thresholds changed")
    c["threshold_classes"]["source_copy_integrity"]["appearance_thresholds"]["matched_view_max"]["albedo_err_mean"] = THR["matched_view_max"]["albedo_err_mean"]
    env["contract"].write_text(json.dumps(c), encoding="utf-8")
    assert X.measure(env)["state"] == "MEASURED"                                                    # restoring the frozen values is accepted again


def test_integration__measure_is_deterministic_including_appearance(env):
    a, b = X.measure(env), X.measure(env)
    assert a["numbers_sha256"] == b["numbers_sha256"] and a["evidence"]["appearance"] == b["evidence"]["appearance"]


# ------------------------------------------------------------------ calibration from declared controls only
def _merge(nums):
    """One measurement dict per candidate: the WORST camera for each metric (largest; smallest for eye_side_margin; furthest from 1 for detail_ratio)."""
    out = {}
    for m in nums["cameras"].values():
        for k, v in m.items():
            if k not in out:
                out[k] = v
            elif k == "detail_ratio":
                out[k] = v if abs(v - 1) > abs(out[k] - 1) else out[k]
            elif k == "eye_side_margin":
                out[k] = min(out[k], v)
            else:
                out[k] = max(out[k], v)
    out.update(nums["global"])
    return out


def _controls(world, unmasked):
    pos = [{"id": t, "origin": "declared_control", "measurements": _merge(world.candidate(t, **kw)[0])}
           for t, kw in (("same", dict(path=world.source)), ("split", dict(scene_kw=dict(split=True))), ("rename", dict(scene_kw=dict(skin_name="renamed"))))]
    neg = []
    for t, kw, viol, w in (("blur", dict(head_png=A.blur(A.HEAD_PNG)), ["albedo_err_mean", "albedo_err_p95", "albedo_bad_fraction", "detail_ratio", "texture_pixel_mismatch_fraction"], world),
                           ("shift", dict(uv_shift=(0.05, 0)), ["uv_displacement_p95", "albedo_err_mean"], world),
                           ("notex", dict(head_textured=False), ["missing_texture_fraction", "albedo_err_mean"], world),
                           ("black", dict(head_png=A.black(A.HEAD_PNG)), ["black_excess_fraction"], world),
                           ("noemit", dict(gem_emission=False), ["emissive_loss_fraction"], unmasked),
                           ("swap", dict(swap_eyes=True), ["eye_side_margin", "eye_own_err_mean"], world)):
        neg.append({"id": t, "origin": "declared_control", "violates": viol, "measurements": _merge(w.candidate("cal_" + t, scene_kw=kw)[0])})
    return {"positive": pos, "negative": neg}


def test_calibrate_derives_thresholds_only_from_declared_controls_and_separates_them(world, unmasked):
    controls = _controls(world, unmasked)
    cal = APP.calibrate(controls)
    assert cal == APP.calibrate(copy.deepcopy(controls))                                             # deterministic
    p = cal["proposed"]
    for sect in ("matched_view_max", "global_max"):
        for k, lim in p[sect].items():
            if lim is None:
                continue
            assert all(c["measurements"][k] <= lim for c in controls["positive"]), (k, lim)
            assert all(c["measurements"][k] > lim for c in controls["negative"] if k in c["violates"]), (k, lim)
    for k, lim in p["matched_view_min"].items():
        if lim is None:
            continue
        assert all(c["measurements"][k] >= lim for c in controls["positive"]), (k, lim)
        assert all(c["measurements"][k] < lim for c in controls["negative"] if k in c["violates"]), (k, lim)
    assert p["matched_view_max"]["albedo_err_mean"] > 0 and p["matched_view_min"]["detail_ratio"] < 1.0
    assert p["matched_view_min"]["eye_side_margin"] is not None and p["matched_view_min"]["eye_side_margin"] < min(c["measurements"]["eye_side_margin"] for c in controls["positive"])
    # a metric no negative control violates gets NO limit, and thresholds with a None limit are UNUSABLE (fail closed), never silently passing
    assert "spurious_emissive_mean" in cal["inseparable"] and p["matched_view_max"]["spurious_emissive_mean"] is None
    assert APP.threshold_problems(dict(p, eye_views=THR["eye_views"]), ["front", "eye_l", "eye_r"])


def test_calibrate_refuses_controls_that_are_not_declared_and_inseparable_metrics_get_no_limit(world):
    good = {"id": "p", "origin": "declared_control", "measurements": {"albedo_err_mean": 0.0}}
    neg = {"id": "n", "origin": "declared_control", "measurements": {"albedo_err_mean": 0.5}, "violates": ["albedo_err_mean"]}
    assert APP.calibrate({"positive": [good], "negative": [neg]}, alpha=0.5)["proposed"]["matched_view_max"]["albedo_err_mean"] == pytest.approx(0.25)
    for bad in (dict(neg, origin="candidate"), dict(neg, origin=None), {**neg, "id": ""}):
        with pytest.raises(FF.FidelityRefused, match="not a declared control"):
            APP.calibrate({"positive": [good], "negative": [bad]})
    with pytest.raises(FF.FidelityRefused):
        APP.calibrate({"positive": [good], "negative": []})
    with pytest.raises(FF.FidelityRefused):
        APP.calibrate({"positive": [good], "negative": [neg]}, alpha=1.0)
    overlap = dict(neg, measurements={"albedo_err_mean": 0.0})
    cal = APP.calibrate({"positive": [good], "negative": [overlap]})
    assert cal["proposed"]["matched_view_max"]["albedo_err_mean"] is None and "albedo_err_mean" in cal["inseparable"]


# ------------------------------------------------------------------ budget -> source registration (the candidate is in the INTERFACE frame, cameras/masks are SOURCE space)
def _geom_and_app(r):
    g = max(c["measurements"]["depth_p95_norm"] for c in r["evidence"]["cameras"])
    return g, max(c["measurements"]["albedo_err_mean"] for c in r["evidence"]["appearance"]["cameras"])


def test_registration__a_scaled_and_correctly_registered_copy_of_the_source_measures_about_zero(tmp_path, monkeypatch):
    e = A.build_env(tmp_path, candidate_kw=dict(budget=True))
    r = X.measure(e)
    reg = r["evidence"]["registration"]
    assert reg["kind"] == "budget_to_source" and reg["scale"] == pytest.approx(A.BUDGET_SCALE, abs=1e-6) and len(reg["registration_id"]) == 64
    g, a = _geom_and_app(r)
    assert g < 1e-3 and a < 1e-3
    assert r["evidence"]["appearance"]["bindings"]["candidate"]["registration_id"] == reg["registration_id"]
    assert _reader_problems(e, r, monkeypatch) == []


def test_registration__an_unregistered_scaled_candidate_fails_the_numbers(tmp_path, monkeypatch):
    e = A.build_env(tmp_path, candidate_kw=dict(budget=True, reg_matrix=np.eye(4)))      # geometry in the budget frame, registration claims identity
    r = X.measure(e)
    probs = _reader_problems(e, r, monkeypatch)
    assert _failing(probs, "depth_p95_norm") and _failing(probs, "silhouette_mismatch")
    assert _geom_and_app(r)[0] > 10 * 0.01


def test_registration__no_registration_or_a_foreign_one_refuses_a_real_measurement(tmp_path):
    e = A.build_env(tmp_path / "none", candidate_kw=dict(reg_source=None))
    with pytest.raises(FF.FidelityRefused, match="carries no budget->source registration"):
        X.measure(e)
    e = A.build_env(tmp_path / "ok", candidate_kw=dict(budget=True))
    with pytest.raises(FF.FidelityRefused, match="not the producer receipt's"):
        X.measure(e, expected_registration_id="0" * 64)
    rid = X.measure(e)["evidence"]["registration"]["registration_id"]
    assert X.measure(e, expected_registration_id=rid)["evidence"]["registration"]["origin"].endswith("producer receipt")
    rec = e["root"] / FF.REGISTRATION_RECORD                                                # a ratified record with ANOTHER id
    rec.write_text(json.dumps({"registration_id": "f" * 64}), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="not the ratified record"):
        X.measure(e)
    rec.write_text(json.dumps({"registration_id": rid}), encoding="utf-8")
    assert "ratified record" in X.measure(e)["evidence"]["registration"]["origin"]
    other = A.build_env(tmp_path / "foreign", candidate_kw=dict(budget=True, reg_source="e" * 64))      # registers some OTHER source
    with pytest.raises(FF.FidelityRefused, match="registers another source"):
        X.measure(other)


def test_registration__a_tampered_registration_id_is_refused(tmp_path):
    e = A.build_env(tmp_path, candidate_kw=dict(budget=True))
    b = e["candidate"].read_bytes()
    rid = X.measure(e)["evidence"]["registration"]["registration_id"].encode()
    e["candidate"].write_bytes(b.replace(rid, b"0" * 64))
    with pytest.raises(FF.FidelityRefused, match="not the hash of the transform bytes"):
        X.measure(e)


def test_registration__the_identity_registration_is_a_labelled_synthetic_control_only(tmp_path, monkeypatch):
    e = A.build_env(tmp_path, candidate_kw=dict(reg_source=None))
    with pytest.raises(FF.FidelityRefused, match="synthetic control only"):
        X.measure(e, registration=FF.IDENTITY_REGISTRATION)
    r = X.measure(e, registration=FF.IDENTITY_REGISTRATION, synthetic_control=True)
    assert r["evidence"]["registration"]["kind"] == FF.IDENTITY_REGISTRATION
    assert _failing(_reader_problems(e, r, monkeypatch), "only the producer's budget_to_source registration")


def test_registration__the_reader_rejects_a_registration_that_is_not_the_ratified_one(tmp_path, monkeypatch):
    e = A.build_env(tmp_path, candidate_kw=dict(budget=True))
    r = X.measure(e)
    (e["root"] / FF.REGISTRATION_RECORD).write_text(json.dumps({"registration_id": "f" * 64}), encoding="utf-8")       # ratified AFTER the measurement, with another id
    assert _failing(_reader_problems(e, r, monkeypatch), "not the ratified record")
    forged = copy.deepcopy(r)
    forged["evidence"]["registration"]["matrix"][0][0] = 1.0
    assert _failing(_reader_problems(e, forged, monkeypatch), "registration_id is not the hash of its matrix")
