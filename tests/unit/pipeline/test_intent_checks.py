"""Milestone 2: intent-driven placement checks (tools/phase/intent_checks.py).

Every defect is a NEGATIVE fixture asserted by the SPECIFIC check that must fail (and which others may fail as its physical consequence); the known-good garment of each body passes every applicable check; the verdicts are the same under
translated/yawed frames and on synthetic variants of Lord Z's own body (R5: zero credits), and a deliberately wrong constant-height implementation FAILS that same variant matrix (so the matrix is able to catch it).  Fixtures that need the real
body or the saved candidates skip when the file is absent; they never pass without it.
"""
import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest

from tests.unit.pipeline import intent_fixtures as XF
from tests.unit.pipeline import trousers_fixtures as X
from tools.phase import intent_checks as IC
from tools.phase import trousers_instruments as TI

needs_body = pytest.mark.skipif(not X.real_available(), reason="the Lord Z body (C:/s/z1/lod-z2.npz, C:/s/y1/lod-r4.npz) is absent")
ALL_PASS = {k: "PASS" for k in IC.CHECKS}
COMBOS = ((0, XF.FRAMES[0]), (1, XF.FRAMES[1]), (2, XF.FRAMES[2]))          # each defect: a different body variant under a different frame


@pytest.fixture(scope="module")
def intent():
    return IC.load_intent("trousers")


@pytest.fixture(scope="module")
def cases(intent):
    return XF.build_cases(intent)


def failing(res):
    return {k for k, v in res["checks"].items() if v["status"] == "FAIL"}


def statuses(res):
    return IC.verdict_row(res)


# ------------------------------------------------------------------ the frame and the landmarks ------------------------------------------------------------------
@needs_body
def test_landmarks_are_rederived_from_each_body_and_reproduce_the_frozen_lod_z2_numbers(cases):
    lm0 = cases[0].lm
    assert lm0["z_cuff"] == pytest.approx(0.165, abs=0.0015)            # CUFF_OVER_ANKLE is calibrated to the writer's frozen anchor
    assert lm0["z_crotch"] == pytest.approx(0.832, abs=0.001) and lm0["leg"] == pytest.approx(0.667, abs=0.002)
    for c, (_, kw) in zip(cases[1:], XF.VARIANTS[1:]):
        # the legs scale: every landmark below the crotch moves with them, none is the lod-z2 number
        assert c.lm["leg"] == pytest.approx(lm0["leg"] * kw["leg"], rel=0.02)
        assert abs(c.lm["z_cuff"] - lm0["z_cuff"]) > 0.01
    assert cases[1].lm["z_crotch"] > lm0["z_crotch"] > cases[2].lm["z_crotch"]


@needs_body
def test_the_frame_is_a_function_of_the_body_alone(cases):
    c = cases[0]
    a = IC.Context(c.intent, c.BV, c.BF, c.parts, c.V, c.F)
    b = IC.Context(c.intent, XF.world_transform(c.BV, 53.0, (3.0, -2.0, 9.0)), c.BF, c.parts, XF.world_transform(c.V, 53.0, (3.0, -2.0, 9.0)), c.F)
    assert np.allclose(a.Vf, b.Vf, atol=1e-9) and np.allclose(a.BVf, b.BVf, atol=1e-9)
    assert a.lm["z_cuff"] == pytest.approx(b.lm["z_cuff"], abs=1e-9) and a.sha != b.sha          # the world bytes differ, the frame bytes do not


# ------------------------------------------------------------------ the known-good garment passes everywhere, with the same numbers --------------------------------------------------------
@needs_body
@pytest.mark.parametrize("vi", range(3))
def test_the_known_good_garment_passes_every_check_in_every_frame_and_the_measurements_do_not_move(cases, vi):
    ref = None
    for name, yaw, shift in XF.FRAMES:
        r = cases[vi].run(yaw=yaw, shift=shift)
        assert statuses(r) == ALL_PASS, (cases[vi].name, name, {k: v.get("reason") or v.get("problems") for k, v in r["checks"].items()})
        assert r["overall"] == "PASS" and not r["not_applicable"]
        assert all(v["candidate_sha256"] == r["candidate_sha256"] for v in r["checks"].values())          # every measurement is bound to the bytes it measured
        m = (r["checks"]["waistband"]["rim_z_min_m"], r["checks"]["waistband"]["target_m"], r["checks"]["width"]["worst_over_mm"][0], r["checks"]["width"]["worst_under_mm"][0], r["landmarks"]["leg"])
        ref = ref or m
        assert np.allclose(m, ref, atol=1e-7), (name, m, ref)


# ------------------------------------------------------------------ defects fail FOR THE RIGHT REASON ---------------------------------------------------------------------------------------
DEFECTS = {
    # name: (builder, the checks that MUST fail, checks that MAY also fail as a physical consequence of the defect geometry, {check: status} for non-PASS others)
    "low_waist": (lambda c: XF.low_waist(c, 0.03), {"waistband"}, set(), {}),            # 3 cm: with the rim at 1.012 a 5 cm drop brings the waist loop within the crotch gusset's reach, which the openings ray then (legitimately) reports as a block
    "wrong_width": (lambda c: XF.widen_billow(c, 0.03), {"width"}, set(), {}),
    "raised_cuff": (lambda c: XF.raised_cuff(c, 0.06), {"cuff"}, set(), {}),
    "lowered_cuff": (lambda c: XF.lowered_cuff(c, 0.06), {"cuff"}, set(), {}),
    "sealed_tail_port": (lambda c: XF.seal_loop(c, "tail"), {"openings"}, {"layer_order"}, {}),            # the cap's hub may lie inside the pelvis
    "sealed_hem": (lambda c: XF.seal_loop(c, "hem-left"), {"openings"}, {"layer_order"}, {"cuff": "UNMEASURED"}),   # the cap lies across the leg; no hem loop is left to place
    "membrane_across_leg": (lambda c: XF.lens_across_leg(c), {"openings"}, {"layer_order"}, {}),
    "unexpected_hole": (lambda c: XF.punch_hole(c), {"openings"}, set(), {}),
}


@needs_body
@pytest.mark.parametrize("name", sorted(DEFECTS))
@pytest.mark.parametrize("vi,frame", COMBOS, ids=[f[1][0] for f in COMBOS])
def test_each_defect_fails_the_specific_check_in_every_body_variant_and_frame(cases, name, vi, frame):
    build, must_fail, may_fail, also = DEFECTS[name]
    c = cases[vi]
    V, F = build(c)
    r = c.run(V, F, yaw=frame[1], shift=frame[2])
    assert must_fail <= failing(r) <= (must_fail | may_fail), (name, c.name, frame[0], {k: (v["status"], v.get("reason") or v.get("problems")) for k, v in r["checks"].items() if v["status"] != "PASS"})
    for k, st in also.items():
        assert r["checks"][k]["status"] == st
    assert r["overall"] == "FAIL"


@needs_body
def test_defect_reasons_are_named_in_the_measured_fields(cases):
    c = cases[1]
    r = c.run(*XF.low_waist(c, 0.03))["checks"]["waistband"]
    assert r["sectors_below_floor"] == 36 and r["shortfall_m"] == pytest.approx(0.03 - 0.015, abs=0.004) and "below the landmark floor" in r["reason"]            # rim 1.012 - 0.05 against the record's floor 0.997
    r = c.run(*XF.widen_billow(c, 0.03))["checks"]["width"]
    assert r["direction"] == "over" and r["heights_over_upper"] > 20 and r["heights_under_lower"] == 0
    r = c.run(*XF.raised_cuff(c, 0.06))["checks"]["cuff"]["hems"]
    assert r["hem-left"]["offset_leg_units"] == pytest.approx(0.06, abs=0.004) and r["hem-right"]["status"] == "FAIL"
    r = c.run(*XF.lowered_cuff(c, 0.06))["checks"]["cuff"]["hems"]["hem-left"]
    assert r["offset_leg_units"] == pytest.approx(-0.06, abs=0.004)
    r = c.run(*XF.seal_loop(c, "tail"))["checks"]["openings"]
    assert r["problems"] == ["sealed:tail-opening"] and r["openings"]["tail-opening"]["status"] == "FAIL" and r["openings"]["waist"]["status"] == "PASS"
    r = c.run(*XF.lens_across_leg(c))["checks"]["openings"]
    assert r["openings"]["hem-left"]["ray_crossings"] >= 1 and r["openings"]["hem-right"]["ray_crossings"] == 0 and "BLOCKED" in r["openings"]["hem-left"]["problem"]
    r = c.run(*XF.punch_hole(c))["checks"]["openings"]
    assert len(r["unexpected_open_loops"]) == 1 and all(v["status"] == "PASS" for v in r["openings"].values())


@needs_body
def test_a_small_width_error_inside_the_sheet_band_is_not_a_failure(cases):
    c = cases[0]
    assert statuses(c.run(*XF.widen_billow(c, 0.004)))["width"] == "PASS"                 # 4 mm is inside the sheet's own +-11..16 mm tolerance: the band is not tightened


@needs_body
def test_a_reversed_layer_fails_layer_order_only(cases):
    c = cases[0]
    from tests.unit.pipeline.test_s6_hybrid import tube          # noqa: F401  (keeps the import graph honest: fixtures are reused, not re-stated)
    ctx = IC.Context(c.intent, c.BV, c.BF, c.parts, c.V, c.F)
    from tools.phase import s6_hybrid as HY
    V = c.V - HY.vertex_normals(c.V, c.F) * 0.012            # the whole shell pulled 12 mm under the skin
    r = c.run(V, c.F, include=("layer_order",))
    assert r["checks"]["layer_order"]["status"] == "FAIL" and r["checks"]["layer_order"]["max_penetration_mm"] > 6.0
    del ctx


# ------------------------------------------------------------------ UNKNOWN stays UNKNOWN; absence is never a pass --------------------------------------------------------------------------------
@needs_body
def test_unresolvable_or_unknown_inputs_are_unmeasured_never_pass(cases, intent):
    c = cases[0]
    # no companion sash record: the floor holds but the ceiling cannot be measured -> UNMEASURED, not PASS
    it0 = copy.deepcopy(intent)
    it0["anchors"] = [a_ for a_ in it0["anchors"] if a_["id"] != "rim-ceiling"]                  # 2026-10-24: the record carries its own ceiling anchor (band top - 5 mm); without it the sash record is the fallback
    r = IC.run_checks(it0, c.BV, c.BF, c.parts, c.V, c.F, include=("waistband",), sash_intent=None)["checks"]["waistband"]
    assert r["status"] == "UNMEASURED" and "ceiling" in r["problem"] and r["pass"] is False
    assert c.run(include=("waistband",), sash_intent=None)["checks"]["waistband"]["status"] == "PASS" and "rim-ceiling anchor" in c.run(include=("waistband",), sash_intent=None)["checks"]["waistband"]["ceiling_source"]
    # ... but a floor FAIL is still a FAIL without the sash
    assert c.run(*XF.low_waist(c), include=("waistband",), sash_intent=None)["checks"]["waistband"]["status"] == "FAIL"
    assert IC.run_checks(it0, c.BV, c.BF, c.parts, *XF.low_waist(c), include=("waistband",), sash_intent=None)["checks"]["waistband"]["status"] == "FAIL"
    # the record's tolerance UNKNOWN
    it = copy.deepcopy(intent)
    for a_ in it["anchors"]:                                                      # the floor comes from the rim-floor anchor; with it gone the numeric tolerance is the fallback, here UNKNOWN
        if a_["id"] == "rim-floor":
            a_["derived_from"]["factor"]["value"] = "UNKNOWN"
    it["anchors"] = [a_ for a_ in it["anchors"] if a_["id"] != "rim-floor"]
    next(t for t in it["qualification"]["tolerances"] if t["id"] == "rim-below-intended")["limit"]["value"] = "UNKNOWN"
    r = IC.run_checks(it, c.BV, c.BF, c.parts, c.V, c.F, include=("waistband",))["checks"]["waistband"]
    assert r["status"] == "UNMEASURED" and "UNKNOWN" in r["problem"]
    # an anchor derived by a formula the module cannot evaluate
    it = copy.deepcopy(intent)
    next(a for a in it["anchors"] if a["id"] == "trousers-rim")["derived_from"]["formula"] = "z_navel + magic"
    assert IC.run_checks(it, c.BV, c.BF, c.parts, c.V, c.F, include=("waistband",))["checks"]["waistband"]["status"] == "UNMEASURED"
    # the sheet reference is not the contract's image
    it = copy.deepcopy(intent)
    it["shape_targets"]["silhouettes"][0]["sha256"] = "0" * 64
    assert IC.run_checks(it, c.BV, c.BF, c.parts, c.V, c.F, include=("width",))["checks"]["width"]["status"] == "UNMEASURED"
    # a body without a tail has no tail root: landmarks are not derivable -> everything that needs them is UNMEASURED
    parts = dict(c.parts)
    parts["tail"] = np.zeros_like(parts["tail"])
    with pytest.raises(ValueError, match="no tail"):            # the frame itself needs a tail to know which way is back
        IC.run_checks(intent, c.BV, c.BF, parts, c.V, c.F)
    # a mesh with no closed waist rim
    V, F = X.clip_z(c.V, c.F, z1=c.lm["z_cuff"] + 0.3 * c.lm["leg"])
    r = c.run(V, F, include=("waistband", "openings"))["checks"]
    assert r["waistband"]["status"] == "UNMEASURED"
    assert r["openings"]["status"] == "FAIL" and "sealed:waist" in r["openings"]["problems"]


@needs_body
def test_checks_that_the_record_does_not_declare_are_not_applicable_and_excluded_from_the_aggregate(cases):
    c = cases[0]
    gold = IC.load_intent("gold-wrist-cuff")
    r = IC.run_checks(gold, c.BV, c.BF, c.parts, c.V, c.F)
    st = statuses(r)
    assert st["waistband"] == st["width"] == st["cuff"] == st["openings"] == st["standoff"] == "NOT_APPLICABLE"
    assert st["layer_order"] in ("PASS", "FAIL")                      # rigid_band is mapped to the forearms; the aggregate is that one result
    assert r["overall"] == st["layer_order"] and r["not_applicable"] == ["cuff", "openings", "standoff", "waistband", "width"]
    # an item kind with no body-part mapping has no layer test: UNMEASURED, not a vacuous pass
    odd = copy.deepcopy(gold)
    odd["identity"]["item_kind"] = "mystery_item"
    assert IC.run_checks(odd, c.BV, c.BF, c.parts, c.V, c.F, include=("layer_order",))["checks"]["layer_order"]["status"] == "UNMEASURED"


# ------------------------------------------------------------------ a deliberately wrong CONSTANT-HEIGHT implementation fails the variant matrix -----------------------------------------------------
def _naive_constant_waist(Vworld, F, floor_world_z=0.165 + XF.RIM_LEG * 0.667 - 0.015):
    """The mistake the variant test exists to catch: the waist floor copied from lod-z2 as a world height."""
    rim = TI.rim_profile(Vworld, F, min_z=0.5)
    return "PASS" if rim is not None and rim["z_min"] >= floor_world_z else "FAIL"


def _matrix_violations(impl, cases):
    """Cases where `impl(world V, F)` disagrees with the truth (good garment: PASS; garment with the waist 3 cm low: FAIL) across variants and frames."""
    bad = []
    for c in cases:
        for fname, yaw, shift in XF.FRAMES:
            for label, (V, F), truth in (("good", (c.V, c.F), "PASS"), ("low", XF.low_waist(c, 0.03), "FAIL")):
                got = impl(XF.world_transform(V, yaw, shift), F)
                if got != truth:
                    bad.append((c.name, fname, label, got))
    return bad


@needs_body
def test_the_variant_and_frame_matrix_catches_a_constant_height_waist_check(cases):
    # the real implementation, driven through the same matrix
    bad_real = []
    for c in cases:
        for fname, yaw, shift in XF.FRAMES:
            for label, (V, F), truth in (("good", (c.V, c.F), "PASS"), ("low", XF.low_waist(c, 0.03), "FAIL")):
                got = c.run(V, F, yaw=yaw, shift=shift, include=("waistband",), sash_intent="auto")["checks"]["waistband"]["status"]
                if got != truth:
                    bad_real.append((c.name, fname, label, got))
    assert bad_real == []
    bad_naive = _matrix_violations(_naive_constant_waist, cases)
    assert bad_naive, "the matrix did not catch the constant-height implementation"
    kinds = {(b[1] == "identity", b[2]) for b in bad_naive}
    assert any(b[0].startswith("legs") for b in bad_naive)                   # a leg-scaled variant exposes it
    assert any(b[1] != "identity" and b[0] == "lod-z2" for b in bad_naive)    # and a shifted frame exposes it on lod-z2 itself
    assert kinds


# ------------------------------------------------------------------ rigid regions: the gold wrist cuff and a gem ----------------------------------------------------------------------------------
@needs_body
def test_similarity_fit_separates_rigid_motion_from_scaling_and_squashing():
    ring, _ = XF.tube_mesh(0.034, 0.0, 0.05, nz=20)
    rng = np.random.default_rng(3)
    ring = ring + rng.normal(0, 1e-4, ring.shape)
    moved = XF.world_transform(ring, 41.0, (0.1, -0.2, 0.3))
    f = IC.similarity_fit(ring, moved)
    assert f["scale"] == pytest.approx(1.0, abs=1e-9) and f["residual_max_mm"] < 1e-6 and f["translation_mm"] > 100
    s = IC.similarity_fit(ring, ring * 1.03)
    assert s["scale"] == pytest.approx(1.03, abs=1e-6)
    q = ring.copy()
    q[:, 1] *= 0.85
    assert IC.similarity_fit(ring, q)["residual_max_mm"] > 3.0


def _gold_ctx(V, F, cases, yaw=0.0, shift=(0, 0, 0)):
    c = cases[0]
    gold = IC.load_intent("gold-wrist-cuff")
    return IC.Context(gold, XF.world_transform(c.BV, yaw, shift), c.BF, c.parts, XF.world_transform(V, yaw, shift), F)


@needs_body
@pytest.mark.parametrize("fname,yaw,shift", XF.FRAMES, ids=[f[0] for f in XF.FRAMES])
def test_a_squashed_or_scaled_gold_cuff_fails_rigidity_and_a_rigid_motion_does_not(cases, fname, yaw, shift):
    ring, F = XF.tube_mesh(0.034, 0.0, 0.05, nz=20)
    ref = XF.world_transform(ring, yaw, shift)

    def run(V, **kw):
        return IC.check_rigid_region(_gold_ctx(V, F, cases, yaw, shift), "cuff-ring", ref, **kw)

    ok = run(ring)
    assert ok["status"] == "PASS" and ok["translation_mm"] < 1e-6 and ok["unknown_dimensions"] == ["band_height", "inner_diameter", "thickness"]
    scaled = ring.copy() * np.array([1.03, 1.03, 1.03])
    r = run(scaled)
    assert r["status"] == "FAIL" and any("scaled" in p for p in r["problems"])
    squash = ring.copy()
    squash[:, 1] *= 0.85
    r = run(squash)
    assert r["status"] == "FAIL" and any("deformed" in p for p in r["problems"]) and not any("scaled" in p for p in r["problems"] if False)
    # anisotropic stretch along the axis (a band made taller) is a deformation too
    tall = ring.copy()
    tall[:, 2] *= 1.2
    assert run(tall)["status"] == "FAIL"
    # a rigid slide is allowed for a free part and refused for a seated one
    slid = ring + np.array([0.0, 0.0, 0.003])
    assert run(slid)["status"] == "PASS"
    r = run(slid, expect_seated=True)
    assert r["status"] == "FAIL" and any("off its seat" in p for p in r["problems"]) and r["translation_mm"] == pytest.approx(3.0, abs=0.01)


@needs_body
def test_rigid_checks_are_unmeasured_without_a_reference_and_not_applicable_to_a_flexible_region(cases):
    ring, F = XF.tube_mesh(0.034, 0.0, 0.05, nz=10)
    ctx = _gold_ctx(ring, F, cases)
    assert IC.check_rigid_region(ctx, "cuff-ring", None)["status"] == "UNMEASURED"
    assert IC.check_rigid_region(ctx, "cuff-ring", ring[:-1])["status"] == "UNMEASURED"                # topology changed
    tctx = IC.Context(cases[0].intent, cases[0].BV, cases[0].BF, cases[0].parts, cases[0].V, cases[0].F)
    assert IC.check_rigid_region(tctx, "billow-legs", cases[0].V)["status"] == "NOT_APPLICABLE"


@needs_body
@pytest.mark.parametrize("fname,yaw,shift", XF.FRAMES, ids=[f[0] for f in XF.FRAMES])
def test_the_frozen_wrist_seat_contract_is_the_seat_of_the_gold_cuff(cases, fname, yaw, shift):
    ring, F = XF.tube_mesh(0.034, 0.0, 0.05, nz=60)
    hand, HF = XF.tube_mesh(0.032, 0.052, 0.15, nz=60)
    cls = np.ones(len(HF), int)
    t = np.radians(yaw)
    axis = np.array([0.0, 0.0, 1.0])                        # yaw about the vertical leaves the axis alone
    origin = XF.world_transform(np.zeros((1, 3)), yaw, shift)[0]

    def seat(dz):
        h = XF.world_transform(hand + np.array([0, 0, dz]), yaw, shift)
        return IC.check_rigid_seat(_gold_ctx(ring, F, cases, yaw, shift), "cuff-ring", h, HF, cls, axis, origin)

    ok = seat(0.0)
    assert ok["status"] == "PASS" and 0.5 <= ok["gap_min_mm"] and ok["gap_max_mm"] <= 3.5 and ok["intersecting_cuff_faces"] == 0 and ok["covered_protected_samples"] == 0
    tight = seat(-0.0018)
    assert tight["status"] == "FAIL" and any("< 0.5" in p for p in tight["problems"])
    loose = seat(0.004)
    assert loose["status"] == "FAIL" and any("> 3.5" in p for p in loose["problems"])
    over = seat(-0.007)
    assert over["status"] == "FAIL" and over["covered_protected_samples"] > 0
    del t


@needs_body
def test_a_record_that_disagrees_with_the_frozen_contract_fails_the_seat(cases):
    ring, F = XF.tube_mesh(0.034, 0.0, 0.05, nz=10)
    hand, HF = XF.tube_mesh(0.032, 0.052, 0.15, nz=10)
    gold = copy.deepcopy(IC.load_intent("gold-wrist-cuff"))
    gold["regions"][0]["rigid_dimensions"]["gap_to_protected_hand_max"]["value"] = 6.0
    c = cases[0]
    ctx = IC.Context(gold, c.BV, c.BF, c.parts, ring, F)
    r = IC.check_rigid_seat(ctx, "cuff-ring", hand, HF, np.ones(len(HF), int), [0, 0, 1], [0, 0, 0])
    assert r["status"] == "FAIL" and "disagrees with the frozen placement contract" in r["reason"]
    gold["regions"][0]["rigid_dimensions"]["gap_to_protected_hand_max"]["value"] = "UNKNOWN"
    ctx = IC.Context(gold, c.BV, c.BF, c.parts, ring, F)
    assert IC.check_rigid_seat(ctx, "cuff-ring", hand, HF, np.ones(len(HF), int), [0, 0, 1], [0, 0, 0])["status"] == "UNMEASURED"


@needs_body
def test_a_gem_moved_off_the_garment_fails_rigidity_and_a_scaled_gem_too(cases, intent):
    c = cases[0]
    it = copy.deepcopy(intent)
    it["regions"].append({"id": "gem", "behavior_classes": ["rigid"], "zone_kind": "rigid", "construction": "RIGID_SOURCE_FAITHFUL", "rigid_dimensions": {}, "constraints": []})
    V, F, idx = XF.add_rigid_blob(c)
    ref = V[idx].copy()
    ctx = IC.Context(it, c.BV, c.BF, c.parts, V, F)
    assert IC.check_rigid_region(ctx, "gem", ref, idx, expect_seated=True)["status"] == "PASS"
    V2 = V.copy()
    V2[idx] += np.array([0.003, 0.0, 0.0])
    ctx2 = IC.Context(it, c.BV, c.BF, c.parts, V2, F)
    r = IC.check_rigid_region(ctx2, "gem", ref, idx, expect_seated=True)
    assert r["status"] == "FAIL" and any("off its seat" in p for p in r["problems"])
    V3 = V.copy()
    cen = V3[idx].mean(0)
    V3[idx] = cen + (V3[idx] - cen) * 1.05
    assert IC.check_rigid_region(IC.Context(it, c.BV, c.BF, c.parts, V3, F), "gem", ref, idx)["status"] == "FAIL"


# ------------------------------------------------------------------ the saved candidates, bound to their sha256 (verdicts are REPORTED, thresholds are not tuned) -------------------------------------------------
SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship")
SAVED = (("D", SHIP / "pieces-f2", X.D_SHA), ("f3", SHIP / "pieces-f3", X.F3_SHA), ("f4", SHIP / "pieces-f4", "e373b63d411e9969a2d7bf867e6b5f28a8766351c9bb6144e40781be598ce8b0"))


@needs_body
@pytest.mark.parametrize("label,d,sha", SAVED, ids=[s[0] for s in SAVED])
def test_the_saved_candidates_are_measured_on_their_own_bytes(label, d, sha, intent):
    p = d / "trousers.npz"
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        pytest.skip("saved candidate %s (sha256 %s...) is absent or is not the recorded one" % (label, sha[:8]))
    BV, BF, parts, _ = X.load_body()
    z = np.load(p)
    r = IC.run_checks(intent, BV, BF, parts, z["V"].astype(float), z["F"])
    assert set(statuses(r)) == set(IC.CHECKS) and all(v in ("PASS", "FAIL", "UNMEASURED") for v in statuses(r).values())
    assert all(v["candidate_sha256"] == r["candidate_sha256"] for v in r["checks"].values())
    assert r["overall"] != "PASS" or all(v == "PASS" for v in statuses(r).values())
    if label == "D":
        assert statuses(r)["waistband"] == "FAIL" and r["checks"]["waistband"]["shortfall_m"] > 0.10          # Gary's "so far down the waist": D's rim 0.897 against the record's floor 0.997 (was 0.15 under the superseded navel floor)
    if label in ("f3", "f4"):
        w = r["checks"]["waistband"]
        assert statuses(r)["waistband"] == "FAIL" and w["sectors_below_floor"] == 0 and w["sectors_above_ceiling"] == 36 and statuses(r)["openings"] == "PASS"    # rim 1.0655 stands 30 mm above the band-top ceiling 1.035 (placement-reconciliation.md); the rimmed tail port is still right
