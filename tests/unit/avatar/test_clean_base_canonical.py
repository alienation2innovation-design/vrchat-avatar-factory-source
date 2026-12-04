"""Must-fail regression tests for the canonical clean-base checks (factory/avatar/clean_base.py)."""
import numpy as np
import pytest

from factory.avatar import clean_base as CB

TMPL = [0.45, 0.33, 0.58]


def census(extra_mats=()):
    mats = [{"slot": 0, "name": "BASE_template_skin", "flat_base_color_linear": TMPL},
            {"slot": 1, "name": "BASE_bare_atlas", "bare_variant": {"k": 1}}, {"slot": 2, "name": "BASE_bare_Material_0", "bare_variant": {"k": 1}}]
    mats += list(extra_mats)
    return {"materials": mats}


def faces(mat, rgb, metal=None):
    n = len(mat)
    return {"mat": np.array(mat), "rgb": np.array(rgb, float), "metal": np.zeros(n) if metal is None else np.array(metal, float)}


SKIN = TMPL


def test_clean_body_passes_material_check():
    fails, st = CB.material_problems(census(), faces([0, 1, 1], [SKIN, SKIN, SKIN]))
    assert fails == [] and st["legacy_faces"] == 0


def test_legacy_head_is_not_exempt():
    C = census([{"slot": 3, "name": "LB_Beeruz_Body"}])
    fails, _ = CB.material_problems(C, faces([0, 3], [SKIN, [0.05, 0.02, 0.08]]))
    assert any("legacy material" in f and "head included" in f for f in fails)


def test_gold_paint_on_bare_material_refuses():
    fails, _ = CB.material_problems(census(), faces([0, 1], [SKIN, [0.8, 0.6, 0.1]]))
    assert any("garment-colour" in f for f in fails)


def test_declared_claw_keep_is_named_not_failed():
    fails, st = CB.material_problems(census(), faces([0, 2], [SKIN, [0.2, 0.1, 0.05]]))
    assert fails == [] and st["keep_faces_named"] == 1


def test_ring_residual_limit_is_absolute_not_relative_to_a_noisy_control():
    res = {"L": [{"t_from_m": 0.05, "t_to_m": 0.09, "worst_ring_residual_mm": 8.46, "control_worst_outside_zones_mm": 10.7}]}
    fails, worst = CB.ring_problems(res, 3.0)
    assert fails and worst == 8.46
    assert CB.ring_problems({"L": [{"t_from_m": 0, "t_to_m": 1, "worst_ring_residual_mm": 2.9}]}, 3.0)[0] == []


def _tube(r_fn, n_t=120, n_a=48, L=0.42):
    SH = np.array([0.25, 0.02, 1.28])
    WR = np.array([0.545, 0.01, 1.0])
    ax = (WR - SH) / np.linalg.norm(WR - SH)
    u = np.cross(ax, [0, 0, 1.0]); u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    pts = []
    for t in np.linspace(0, L, n_t):
        for a in np.linspace(0, 2 * np.pi, n_a, endpoint=False):
            pts.append(SH + ax * t + r_fn(t, a) * (np.cos(a) * u + np.sin(a) * w))
    return np.array(pts), SH, WR


def test_rest_form_recoloured_legacy_tube_cannot_pass():
    src, SH, WR = _tube(lambda t, a: 0.045 + 0.012 * np.sin(t * 14) * (1 + 0.5 * np.cos(2 * a)))      # muscular source
    tube, _, _ = _tube(lambda t, a: 0.040)                                                          # plain legacy tube
    r = CB.arm_rest_form(tube, src, SH, WR)
    assert CB.rest_form_problems({"L": r})


def test_rest_form_matching_arm_passes():
    src, SH, WR = _tube(lambda t, a: 0.045 + 0.012 * np.sin(t * 14))
    r = CB.arm_rest_form(src + 0.0005, src, SH, WR)
    assert CB.rest_form_problems({"L": r}) == []


def test_rest_form_unmeasured_refuses():
    assert CB.rest_form_problems({})


def ident(**kw):
    d = {"tour_mode": "base_v1", "region": [{"name": n} for n in ("head", "arms_hands", "torso", "legs_feet")], "candidate_name": "BASE-v1 CANDIDATE 4", "banner_derived": [], "composition": {}}
    d.update(kw)
    return d


def test_clean_preview_identity_passes():
    assert CB.preview_problems(ident()) == []


def test_region_null_refused():
    assert any("region=null" in p for p in CB.preview_problems(ident(region=None)))


def test_candidate04_binding_refused():
    assert any("foreign" in p for p in CB.preview_problems(ident(appearance_binding={"material_maps": {"diamond_base": "x"}})))
    assert any("foreign" in p for p in CB.preview_problems(ident(unity_fbx_sha256="ab")))


def test_contradictory_gate_claims_refused():
    d = ident(banner_derived=["GATE 2 (clean base) on THIS file: REFUSED - 8 problem(s)", "CLEAN-BASE CENSUS (this file): PASS"])
    assert any("contradictory" in p for p in CB.preview_problems(d))
    d = ident(clean_gate={"verdict": "PASS"}, gate2_problems=["legacy clothing texture 1e8d"])
    assert any("build-order base-body gate" in p for p in CB.preview_problems(d))


def test_stale_candidate_name_refused():
    d = ident(banner_derived=["BASE-v1 CANDIDATE 1: Lord Z head"], candidate_name="BASE-v1 CANDIDATE 4 CHECKPOINT x")
    assert any("stale candidate name" in p for p in CB.preview_problems(d))


def test_material_pass_is_not_base_ready():
    v = CB.verdicts([], [], ["arm L rest form differs"], [], [], [], [])
    assert v["material"] == CB.MATERIAL_CLEAN_PASS and v["base"] != CB.BASE_CLEAN_READY
    assert CB.verdicts([], [], [], [], [], [], [])["base"] == CB.BASE_CLEAN_READY


def test_non_base_preview_untouched():
    assert CB.preview_problems({"tour_mode": "other", "region": None}) == []


def test_build_order_refuses_material_pass_without_base_ready():
    from factory.avatar import build_order as BO
    assert BO.clean_base_gate_problems({})
    assert BO.clean_base_gate_problems({"material_verdict": "MATERIAL_CLEAN_PASS", "base_verdict": "NOT_READY", "head_exempt": False})
    assert BO.clean_base_gate_problems({"base_verdict": "BASE_CLEAN_READY", "head_exempt": True})
    assert BO.clean_base_gate_problems({"base_verdict": "BASE_CLEAN_READY", "head_exempt": False})           # no technical verdict recorded
    assert BO.clean_base_gate_problems({"base_verdict": "BASE_CLEAN_READY", "technical_verdict": "BASE_CLEAN_TECHNICAL_PASS", "head_exempt": False, "visual_defect_failures": ["x"]})
    assert BO.clean_base_gate_problems({"base_verdict": "BASE_CLEAN_READY", "technical_verdict": "BASE_CLEAN_TECHNICAL_PASS", "head_exempt": False}) == []


def test_publish_refuses_region_null_whole_body_preview(tmp_path):
    from factory.avatar import livepreview as lp
    ident = {"product": "lord-z", "lineage": "x", "app": "BLENDER", "kind": "DIAGNOSTIC", "candidate_path": "x.blend", "candidate_sha256": "0" * 64, "source_path": "s", "source_sha256": "0" * 64,
             "stage": "s", "operation_id": "o", "app_project_path": str(tmp_path), "tour_mode": "base_v1", "region": None}
    with pytest.raises(lp.PreviewRefused, match="region=null"):
        lp.publish(tmp_path, ident, view_script=tmp_path / "v.py", busy=lambda *a: False, launcher=lambda c: 1)


def test_ring_excess_over_the_matched_source_is_the_measured_quantity():
    cand = {"L": [{"t_from_m": 0.05, "t_to_m": 0.09, "worst_ring_residual_mm": 8.46}]}
    src_relief = {"L": [{"t_from_m": 0.05, "t_to_m": 0.09, "worst_ring_residual_mm": 7.9}]}
    assert CB.ring_problems(cand, 3.0, src_relief)[0] == []                    # the arm is as muscular as the source: not a cuff
    src_smooth = {"L": [{"t_from_m": 0.05, "t_to_m": 0.09, "worst_ring_residual_mm": 2.0}]}
    fails, worst = CB.ring_problems(cand, 3.0, src_smooth)
    assert fails and abs(worst - 6.46) < 1e-6                                   # a ring on a smooth source arm refuses
    assert CB.ring_problems(cand, 3.0)[0]                                       # no source: absolute limit applies
    assert CB.ring_problems(cand, 3.0, {})[0]                                   # a source without that arm cannot be used to excuse it


def test_declared_flat_claw_material_is_named_not_a_legacy_material():
    C = census([{"slot": 3, "name": "BASE_claw", "flat_base_color_linear": [0.33, 0.25, 0.30]}])
    fails, st = CB.material_problems(C, faces([0, 3], [SKIN, [0.33, 0.25, 0.30]]))
    assert fails == [] and st["keep_faces_named"] == 1
    C2 = census([{"slot": 3, "name": "BASE_claw"}])                              # no constant colour recorded: it is just an unexplained material
    assert CB.material_problems(C2, faces([0, 3], [SKIN, SKIN]))[0]


def _plane_patch(z, xs=(0.12, 0.45), ys=(-0.1, 0.1), step=0.004):
    gx, gy = np.meshgrid(np.arange(*xs, step), np.arange(*ys, step))
    return np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, z)]


def test_rebuilt_zone_surface_distance_passes_matching_and_refuses_offset():
    src = _plane_patch(1.30)
    cand = _plane_patch(1.30)[::7]
    ok = CB.surface_distance(cand, src, {"shoulder_L": ((0.12, -1, 1.15), (0.45, 1, 1.5))})
    assert CB.surface_distance_problems(ok) == []
    off = CB.surface_distance(cand + np.array([0, 0, 0.012]), src, {"shoulder_L": ((0.12, -1, 1.15), (0.45, 1, 1.5))})
    assert CB.surface_distance_problems(off)                                    # a recoloured/unrebuilt shoulder 12 mm off the source refuses
    assert CB.surface_distance_problems({})                                     # unmeasured refuses
    assert CB.surface_distance_problems({"x": {"n": 0, "median_mm": None, "p90_mm": None, "p99_mm": None}})


def test_eyes_referencing_the_legacy_clothing_atlas_refuse():
    legacy = {"1e8d655313f8" + "0" * 52}
    C = {"scene_objects": [{"object": "Beeruz_Body", "materials": ["BASE_template_skin"], "images": []},
                           {"object": "LeftEye", "materials": ["LB_Beeruz_Body"], "images": [{"name": "LB_beeruz_basecolor", "sha256": "1e8d655313f8" + "0" * 52}]}]}
    fails = CB.scene_texture_problems(C, legacy)
    assert fails and "LeftEye" in fails[0] and "1e8d655313f8" in fails[0]
    C["scene_objects"][1]["images"] = [{"name": "BASE_eye_basecolor", "sha256": "b" * 64}]
    assert CB.scene_texture_problems(C, legacy) == []


def test_census_without_scene_inventory_proves_nothing():
    assert CB.scene_texture_problems({"materials": []}, {"a" * 64})


def test_numeric_pass_is_technical_only_never_ready():
    v = CB.verdicts([], [], [], [], [], ["no Gary verdict"], [])
    assert v["technical"] == CB.BASE_CLEAN_TECHNICAL_PASS and v["base"] == "BASE_CLEAN_TECHNICAL_PASS_VISUAL_REPAIR_REQUIRED"
    import pytest
    with pytest.raises(TypeError):
        CB.verdicts([], [], [], [])                                       # omitted evidence never reads as a pass
    assert CB.verdicts([], [], [], [], ["unresolved"], [], [])["base"] != CB.BASE_CLEAN_READY
    assert CB.verdicts([], [], [], [], [], ["no verdict"], [])["base"] != CB.BASE_CLEAN_READY
    assert CB.verdicts([], [], [], [], [], [], ["temp"])["base"] != CB.BASE_CLEAN_READY
    assert CB.verdicts([], [], [], [], [], [], [])["base"] == CB.BASE_CLEAN_READY


def test_visual_defect_record_must_be_present_and_fully_resolved():
    assert CB.visual_defect_problems(None)
    assert CB.visual_defect_problems([{"id": "neck", "region": "neck", "description": "ragged ring", "status": "OPEN"}])
    assert CB.visual_defect_problems([{"id": "ear", "region": "head", "description": "inherited, still open"}])      # no status = open
    assert CB.visual_defect_problems([{"id": "neck", "status": "RESOLVED"}]) == []


def test_gary_verdict_is_bound_to_the_exact_hash():
    good = {"candidate_sha256": "ab" * 32, "verdict": "APPROVED", "by": "Gary"}
    assert CB.gary_verdict_problems(good, "ab" * 32) == []
    assert CB.gary_verdict_problems(good, "cd" * 32)                    # another candidate
    assert CB.gary_verdict_problems(None, "ab" * 32)
    assert CB.gary_verdict_problems(dict(good, verdict="REPAIR_REQUIRED"), "ab" * 32)
    assert CB.gary_verdict_problems(dict(good, by="Claude"), "ab" * 32)


def test_temporary_data_blocks_ready_and_pale_template_colour_is_not_authority():
    assert CB.temporary_data_problems(["neck loft weights copied from the nearest vertex"])
    assert CB.temporary_data_problems([]) == []
    pale = [0.45, 0.33, 0.58]
    assert CB.skin_target_problems(pale)
    lin = [CB.lin2srgb.__globals__["np"].asarray(x) for x in (0, 0, 0)]
    from tests.unit.avatar.test_base_v1_clean_gate import TMPL
    assert CB.skin_target_problems(TMPL) == []


def test_repairs_may_not_wander_outside_their_declared_boxes():
    base = np.random.default_rng(0).random((500, 3))
    boxes = {"neck": ((0.0, 0.0, 0.0), (0.3, 1.0, 1.0))}
    new = base.copy()
    new[base[:, 0] < 0.3] += 0.01                                    # moved only inside the box
    assert CB.preservation_problems(base, new, boxes)[0] == []
    new2 = base.copy()
    new2[base[:, 0] > 0.8][:3] += 0.01
    idx = np.nonzero(base[:, 0] > 0.8)[0][:3]
    new2[idx] += 0.002                                               # three vertices outside any box moved 2 mm
    fails, st = CB.preservation_problems(base, new2, boxes)
    assert fails and st["outside_missing_or_moved"] == 3
    fails, _ = CB.preservation_problems(base, new[:400], boxes)      # vertices removed outside the box refuse as well
    assert fails


def test_repair_topology_refuses_zipper_lofts_and_large_surface_moves():
    """rp2 looked closed numerically but joined radically mismatched rings with triangle fans."""
    report = {
        "schema": "af-base-v1-c4-repair/1",
        "bands": {
            "neck_head": {
                "boundary_loops": [129, 244],
                "edge_lower_mm": 3.0,
                "edge_upper_mm": 6.81,
                "max_displacement_of_survivors_mm": 19.344,
            },
            "upper_arm_R": {
                "boundary_loops": [40, 142],
                "edge_lower_mm": 3.71,
                "edge_upper_mm": 9.05,
                "max_displacement_of_survivors_mm": 4.893,
            },
        },
    }
    failures = CB.repair_topology_problems(report)
    assert any("neck_head" in x and "loop-count ratio" in x for x in failures)
    assert any("neck_head" in x and "edge-spacing ratio" in x for x in failures)
    assert any("neck_head" in x and "survivor displacement" in x for x in failures)
    assert any("upper_arm_R" in x and "loop-count ratio" in x for x in failures)


def test_repair_topology_accepts_a_bounded_density_matched_transition():
    report = {
        "schema": "af-base-v1-c4-repair/1",
        "bands": {
            "wrist_L": {
                "boundary_loops": [64, 66],
                "edge_lower_mm": 4.1,
                "edge_upper_mm": 4.3,
                "max_displacement_of_survivors_mm": 2.0,
            }
        },
    }
    assert CB.repair_topology_problems(report) == []


def test_repair_topology_missing_measurements_never_passes():
    assert CB.repair_topology_problems(None)
    assert CB.repair_topology_problems({"bands": {"neck": {}}})
