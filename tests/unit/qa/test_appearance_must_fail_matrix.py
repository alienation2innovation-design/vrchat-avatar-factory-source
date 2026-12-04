"""MUST-FAIL MATRIX for the appearance / local-defect / carrier-channel readers.

Codex's required controls, one executable row each.  Every row runs a small harness over the REAL measurement and judging code (face_appearance.measure_entries / threshold_failures,
face_local_defects.measure_camera / threshold_failures, face_carrier_bake.measure_channels) in a SYNTHETIC world, records WHICH metric / key caught it, and asserts the expected verdict.
Rows that an existing test file already proves in the full receipt reader cite those test node ids; this file asserts the cited nodes EXIST (a renamed or deleted test breaks the matrix).

Nothing here is Relay evidence and no limit here is a Relay limit.  The synthetic limits are the ones the cited fixtures declare (appearance THR) or calibrate from declared controls
(local gate); the real-source numbers (the carrier ledger, the calibration ledger) are listed in docs/afgen/relay-baseline/CARRIER-CONTROL.md and CALIBRATION.md.

Set MUST_FAIL_MATRIX_OUT=<file.json> to write the recorded matrix."""
from __future__ import annotations

import importlib
import json
import os
import re
import types
from pathlib import Path

import numpy as np
import pytest

from factory.qa import face_appearance as APP
from factory.qa import face_carrier_bake as CB
from factory.qa import face_fidelity as FF
from factory.qa import face_local_defects as LD
from tests.unit.qa import appearance_fixtures as A
from tests.unit.qa import local_defect_fixtures as W
from tests.unit.qa import test_face_carrier_bake as TCB
from tests.unit.qa import test_face_local_defects as TLD
from tools import relay_fidelity_carrier_control as CC

THR = A.THR
RECORDED: dict = {}


# ------------------------------------------------------------------ worlds (module scoped: each is built once)
@pytest.fixture(scope="module")
def aw(tmp_path_factory):
    """appearance world, the gem is the functional-transition region (masked)."""
    return A.World(tmp_path_factory.mktemp("mf_app"))


@pytest.fixture(scope="module")
def aw_unmasked(tmp_path_factory):
    return A.World(tmp_path_factory.mktemp("mf_app_unmasked"), masks={"front": None, "eye_l": None, "eye_r": None})


@pytest.fixture(scope="module")
def lw():
    P0 = W.base_positions()
    src = W.render(P0)
    return types.SimpleNamespace(P0=P0, src=src, albedo=W.skin(src["uv"], src["cov"]))


@pytest.fixture(scope="module")
def lthr(lw):
    controls = TLD._controls(lw)
    return LD.calibrate({"positive": [c for p, c in controls if p == "positive"], "negative": [c for p, c in controls if p == "negative"]})["proposed"]


@pytest.fixture(scope="module")
def cw(tmp_path_factory):
    """carrier channel world: a textured sphere source, a 300-vertex reconstructed carrier."""
    d = tmp_path_factory.mktemp("mf_carrier")
    sp = TCB.write_source(d / "src.glb")
    S = CB.SourceSurface.from_glb(sp)
    st = CB.Settings(max_distance=0.25, atlas_size=512, normal_mode="stored", gutter_texels=4)
    rec = CB.reconstruct(S, CB.decimate_cluster(S, target_vertices=300, seed=1), st)
    return {"dir": d, "S": S, "st": st, "pack": CC.Pack(rec, S.single_material())}


# ------------------------------------------------------------------ key extraction (which metric / key caught it)
APP_KEYS = tuple(sorted(set(APP.CORE_MAX + APP.EYE_MAX + APP.EYE_MIN + APP.GLOBAL_MAX + ("mask_area_fraction",)), key=len, reverse=True))


def app_keys(fails):
    out = set()
    for f in fails:
        for k in APP_KEYS:
            if re.search(rf"\b{k}\b", f) or (k == "mask_area_fraction" and "transition mask area" in f):
                out.add(k)
                break
    return sorted(out)


def local_keys(fails):
    return sorted({f.split(" local defect ")[1].split(" ")[0] for f in fails if " local defect " in f})


def lfails(lw, thr, cand=None, **kw):
    m = TLD.measure(lw, cand, **kw)
    return LD.threshold_failures({"cameras": {"cheek": m}}, thr), m


def ch_measure(cw, pack, name):
    p = cw["dir"] / f"{name}.glb"
    pack.emit(p, {"synthetic_control": True})
    return CB.measure_channels(cw["S"], p, equivalence=TCB.EQ, n_samples=20000, st=cw["st"])


# ------------------------------------------------------------------ the rows.  Each returns {"verdict", "caught_by", "detail"}
def row_blur_eye(aw, **_):
    nums, fails = aw.failures("mf_eye_blur", scene_kw=dict(eye_l_png=A.blur(A.EYE_L_PNG)))
    eye = [f for f in fails if "'eye_l'" in f]
    assert eye and nums["cameras"]["eye_l"]["detail_ratio"] < THR["matched_view_min"]["detail_ratio"] + 0.5
    return {"verdict": "FAIL", "caught_by": app_keys(eye), "detail": {"eye_l.albedo_err_mean": nums["cameras"]["eye_l"]["albedo_err_mean"], "eye_l.detail_ratio": nums["cameras"]["eye_l"]["detail_ratio"]}}


def row_blur_cheek(lw, lthr, **_):
    f, m = lfails(lw, lthr, albedo_c=W.blur_patch(lw.albedo, W.disk(*W.px_of(-0.03, -0.06), 26), 4))
    keys = local_keys(f)
    assert "albedo_detail_ratio_tile_min_x1" in keys and "albedo_tile_mean_x1" in keys
    return {"verdict": "FAIL", "caught_by": keys, "detail": {k: m[k] for k in ("albedo_tile_mean_x1", "albedo_detail_ratio_tile_min_x1")}}


def row_small_uv_shift(aw, lw, lthr, **_):
    nums, fails = aw.failures("mf_uv_small", scene_kw=dict(uv_shift=(0.02, 0.0)))               # 2 % of the atlas: ~2.6 texels of the 128 px head texture
    glob = app_keys(fails)
    f, m = lfails(lw, lthr, albedo_c=W.uv_shift_patch(lw.src, W.disk(*W.px_of(-0.05, -0.02), 24), 2.0))
    loc = local_keys(f)
    assert glob and loc
    return {"verdict": "FAIL", "caught_by": glob + ["local:" + k for k in loc], "detail": {"uv_displacement_p95": nums["cameras"]["front"]["uv_displacement_p95"]}}


def row_normal_map_orientation(tmp_path, **_):
    ts = np.array([0.0, 0.5, np.sqrt(0.75)])
    sp = TCB.write_source(tmp_path / "plane.glb", plane=True, nm_const=ts)
    S = CB.SourceSurface.from_glb(sp)
    st = CB.Settings(max_distance=0.2, atlas_size=256, normal_mode="stored", gutter_texels=2)
    rec = CB.reconstruct(S, CB.CarrierMesh(S.P.copy(), S.F.copy(), S.N.copy(), None), st)
    pack = CC.Pack(rec, S.single_material())
    pack.emit(tmp_path / "g.glb", {})
    good = CB.measure_channels(S, tmp_path / "g.glb", n_samples=4000, st=st)
    CC.d_green_flip(pack.clone()).emit(tmp_path / "f.glb", {})
    bad = CB.measure_channels(S, tmp_path / "f.glb", n_samples=4000, st=st)
    assert good["normal_angle_p95_deg"] < 1.5 and bad["normal_angle_p95_deg"] > 40.0
    return {"verdict": "FAIL", "caught_by": ["ch.normal_angle_p95_deg"], "detail": {"good_deg": good["normal_angle_p95_deg"], "green_flipped_deg": bad["normal_angle_p95_deg"]}}


def row_missing_normal_map(cw, **_):
    good = ch_measure(cw, cw["pack"], "mf_g_nm")
    bad = ch_measure(cw, CC.d_normal_missing(cw["pack"].clone()), "mf_b_nm")
    assert bad["normal_angle_p95_deg"] > 8.0 and bad["normal_angle_p95_deg"] > 3 * max(good["normal_angle_p95_deg"], 1e-6)
    return {"verdict": "FAIL", "caught_by": ["ch.normal_angle_p95_deg"], "detail": {"good_deg": good["normal_angle_p95_deg"], "missing_deg": bad["normal_angle_p95_deg"]}}


def row_black_or_missing_texture(aw, cw, **_):
    nb, fb = aw.failures("mf_black", scene_kw=dict(head_png=A.black(A.HEAD_PNG)))
    nm, fm = aw.failures("mf_notex", scene_kw=dict(head_textured=False))
    assert nb["cameras"]["front"]["black_excess_fraction"] > 0.9 and nm["cameras"]["front"]["missing_texture_fraction"] > 0.9
    good = ch_measure(cw, cw["pack"], "mf_g_tex")
    carrier = ch_measure(cw, CC.d_texture_missing(cw["pack"].clone()), "mf_b_tex")
    assert carrier["albedo_err_p95"] > 0.05 and carrier["albedo_err_p95"] > 3 * max(good["albedo_err_p95"], 1e-6)
    return {"verdict": "FAIL", "caught_by": sorted(set(app_keys(fb) + app_keys(fm))) + ["ch.albedo_err_p95"], "detail": {"black.black_excess_fraction": nb["cameras"]["front"]["black_excess_fraction"],
            "missing.missing_texture_fraction": nm["cameras"]["front"]["missing_texture_fraction"], "carrier.ch.albedo_err_p95": carrier["albedo_err_p95"]}}


def row_lost_emission(aw_unmasked, **_):
    nums, fails = aw_unmasked.failures("mf_noemit", scene_kw=dict(gem_emission=False))
    assert nums["cameras"]["front"]["emissive_loss_fraction"] > 0.9
    return {"verdict": "FAIL", "caught_by": app_keys(fails), "detail": {"emissive_loss_fraction": nums["cameras"]["front"]["emissive_loss_fraction"]}}


def row_same_name_changed_bytes(aw, **_):
    nums, man, _ = aw.candidate("mf_samename", scene_kw=dict(head_png=A.invert(A.HEAD_PNG)))
    assert [m["name"] for m in man["bindings"]["materials"]] == [m["name"] for m in aw.src_man["bindings"]["materials"]]
    fails = APP.threshold_failures(nums, THR)
    assert nums["global"]["texture_pixel_mismatch_fraction"] > 0
    return {"verdict": "FAIL", "caught_by": app_keys(fails), "detail": {"texture_pixel_mismatch_fraction": nums["global"]["texture_pixel_mismatch_fraction"]}}


def row_bake_miss_concealed_by_average(lw, lthr, **_):
    al = W.black_blocks(lw.albedo, 0.022, block=8, seed=5)
    valid = lw.src["cov"] & ~TLD.MASK
    d = APP._err(lw.albedo[valid], al[valid])
    glob = {"mean": float(d.mean()), "p95": float(np.percentile(d, 95))}
    assert glob["mean"] < 0.02 and glob["p95"] < 0.06                                       # the GLOBAL numbers pass limits of the appearance gate's size
    f, m = lfails(lw, lthr, albedo_c=al)
    keys = local_keys(f)
    assert keys
    return {"verdict": "FAIL", "caught_by": ["local:" + k for k in keys], "detail": {"global_albedo_err_mean": glob["mean"], "global_albedo_err_p95": glob["p95"], "concealed": True}}


def row_wrong_side_eye(aw, **_):
    nums, fails = aw.failures("mf_swap", scene_kw=dict(swap_eyes=True))
    for cam in ("eye_l", "eye_r"):
        assert nums["cameras"][cam]["eye_side_margin"] < 0
    return {"verdict": "FAIL", "caught_by": app_keys(fails), "detail": {c: nums["cameras"][c]["eye_side_margin"] for c in ("eye_l", "eye_r")}}


def row_seam_outside_mask(lw, lthr, **_):
    f, m = lfails(lw, lthr, W.render(W.band_step(lw.P0, -0.07, 1.2, 1.0, (-0.02, 0.05))))
    keys = [k for k in local_keys(f) if k.startswith(("depth_", "normal_"))]
    assert keys
    fi, _ = lfails(lw, lthr, W.render(W.band_step(lw.P0, TLD.MASK_C[1], 1.0, 1.0, (TLD.MASK_C[0] - 0.008, TLD.MASK_C[0] + 0.008))))
    assert fi == []                                                                              # the same seam INSIDE the transition mask is permitted
    return {"verdict": "FAIL", "caught_by": ["local:" + k for k in keys], "detail": {"inside_mask_passes": True}}


def row_rasterization_noise(lw, lthr, **_):
    hot = np.zeros(lw.src["cov"].shape, bool)
    hot[300, 200] = True
    c, a = TLD.hot_candidate(lw, hot)
    c["depth"][hot] += 1.0e6
    f1, _ = lfails(lw, lthr, c, albedo_c=a)
    hot2 = W.hot_pixels(lw.src["cov"].shape, 40, seed=21, cluster2=8)
    c2, a2 = TLD.hot_candidate(lw, hot2 & ~TLD.MASK)
    f2, _ = lfails(lw, lthr, c2, albedo_c=a2)
    f3, _ = lfails(lw, lthr, W.render(lw.P0, W.jitter_camera(W.CAMERA, 0.15, (-1.0, 0.7))))
    f4, _ = lfails(lw, lthr, W.render(W.one_ulp(W.one_ulp(lw.P0))))
    assert f1 == f2 == f3 == f4 == []
    return {"verdict": "PASS", "caught_by": [], "detail": {"cases": ["one enormous hot pixel", "40 hot pixels + 8 2x2 clusters", "0.15 px camera jitter", "2 ulp vertices"]}}


def row_permitted_in_mask_change(lw, lthr, aw, **_):
    f1, _ = lfails(lw, lthr, W.render(W.dent(lw.P0, TLD.MASK_C, 9.0, 2.0)))
    f2, _ = lfails(lw, lthr, albedo_c=W.blur_patch(lw.albedo, W.disk(*W.px_of(*TLD.MASK_C), 33), 4))
    nums, fails = aw.failures("mf_gem_in_mask", scene_kw=dict(gem_rgb=(0.1, 0.9, 0.1)))
    assert f1 == [] and f2 == [] and fails == []
    return {"verdict": "PASS", "caught_by": [], "detail": {"cases": ["in-mask dent", "in-mask texture blur", "in-mask gem recolour"]}}


def row_byte_identical_copy(lw, lthr, aw, **_):
    f, _ = lfails(lw, lthr)
    nums, fails = aw.failures("mf_same", path=aw.source)
    assert f == [] and fails == [] and nums["global"]["texture_pixel_mismatch_fraction"] == 0.0
    return {"verdict": "PASS", "caught_by": [], "detail": {"texture_pixel_mismatch_fraction": 0.0}}


# (control id, Codex's wording, harness, expected verdict, existing nodes that prove the same control in the full receipt reader)
T = "tests/unit/qa/"
MATRIX = [
    ("M01", "locally blurred eye", row_blur_eye, "FAIL", [T + "test_face_appearance.py::test_must_fail__identical_geometry_with_a_blurred_texture"]),
    ("M02", "locally blurred cheek", row_blur_cheek, "FAIL", [T + "test_face_local_defects.py::test_blurred_patch_fails_on_the_albedo_and_detail_layer"]),
    ("M03", "small UV shift", row_small_uv_shift, "FAIL", [T + "test_face_appearance.py::test_must_fail__shifted_uvs", T + "test_face_local_defects.py::test_small_uv_shift_confined_to_a_patch_fails"]),
    ("M04", "incorrect normal-map orientation", row_normal_map_orientation, "FAIL", [T + "test_face_carrier_bake.py::test_normal_map_orientation_survives_a_different_chart"]),
    ("M05", "missing normal map", row_missing_normal_map, "FAIL", [T + "test_face_carrier_bake.py::test_each_degradation_is_detected_by_its_metric"]),
    ("M06", "black or missing texture", row_black_or_missing_texture, "FAIL", [T + "test_face_appearance.py::test_must_fail__black_replacement_texture", T + "test_face_appearance.py::test_must_fail__missing_texture"]),
    ("M07", "lost emission", row_lost_emission, "FAIL", [T + "test_face_appearance.py::test_must_fail__lost_emission", T + "test_face_carrier_bake.py::test_emission_and_alpha_dropped_are_detected_on_a_source_that_has_them"]),
    ("M08", "material with the correct name but changed texture bytes", row_same_name_changed_bytes, "FAIL", [T + "test_face_appearance.py::test_must_fail__same_material_name_with_changed_texture_bytes"]),
    ("M09", "bake miss concealed by an average", row_bake_miss_concealed_by_average, "FAIL", [T + "test_face_local_defects.py::test_bake_miss_concealed_by_a_global_average_fails"]),
    ("M10", "wrong-side eye texture", row_wrong_side_eye, "FAIL", [T + "test_face_appearance.py::test_must_fail__eye_texture_applied_to_the_wrong_side"]),
    ("M11", "seam discontinuity outside the transition mask", row_seam_outside_mask, "FAIL", [T + "test_face_local_defects.py::test_seam_discontinuity_outside_the_mask_fails_and_inside_passes"]),
    ("P01", "harmless rasterization noise", row_rasterization_noise, "PASS", [T + "test_face_local_defects.py::test_single_hot_pixel_passes_even_when_enormous", T + "test_face_local_defects.py::test_scattered_harmless_noise_cluster_passes"]),
    ("P02", "permitted in-mask change", row_permitted_in_mask_change, "PASS", [T + "test_face_local_defects.py::test_permitted_change_fully_inside_the_mask_passes",
                                                                           T + "test_face_appearance.py::test_positive__a_permitted_functional_change_confined_to_the_mask_passes_and_the_same_change_outside_it_fails"]),
    ("P03", "byte-identical copy", row_byte_identical_copy, "PASS", [T + "test_face_appearance.py::test_positive__byte_identical_derivative_measures_zero_and_passes"]),
]

# the reader-side class discipline (a receipt that records the wrong class is refused): proven in the full reader by these nodes, existence-checked here
CLASS_NODES = [T + "test_local_defect_wiring.py::test_must_fail__the_reader_refuses_a_missing_mismatched_or_empty_class",
               T + "test_local_defect_wiring.py::test_must_fail__source_captures_frozen_under_one_class_are_refused_under_another",
               T + "test_local_defect_wiring.py::test_the_optimized_carrier_slot_is_not_borrowed_from_the_other_class",
               T + "test_local_defect_wiring.py::test_REAL_PATH_a_local_dent_outside_every_mask_fails_the_full_reader_through_the_local_keys_only",
               T + "test_face_appearance.py::test_integration__identical_geometry_blurred_texture_passes_every_geometric_check_and_is_rejected_on_appearance"]


def node_exists(node: str) -> bool:
    path, name = node.split("::")
    mod = importlib.import_module(path.replace("/", ".").removesuffix(".py"))
    return callable(getattr(mod, name, None))


@pytest.mark.parametrize("cid,wording,fn,expected,nodes", MATRIX, ids=[m[0] for m in MATRIX])
def test_matrix_row(cid, wording, fn, expected, nodes, aw, aw_unmasked, lw, lthr, cw, tmp_path):
    out = fn(aw=aw, aw_unmasked=aw_unmasked, lw=lw, lthr=lthr, cw=cw, tmp_path=tmp_path)
    assert out["verdict"] == expected, (cid, out)
    if expected == "FAIL":
        assert out["caught_by"], f"{cid} failed but no metric / key is recorded as the catcher"
    else:
        assert out["caught_by"] == []
    for n in nodes:
        assert node_exists(n), f"{cid}: the cited test {n} does not exist"
    RECORDED[cid] = {"control": wording, "expected": expected, **out, "cited_tests": nodes}


def test_class_discipline_nodes_exist():
    for n in CLASS_NODES:
        assert node_exists(n), n


def test_every_codex_control_has_a_row():
    required = {"locally blurred eye", "locally blurred cheek", "small UV shift", "incorrect normal-map orientation", "missing normal map", "black or missing texture", "lost emission",
                "material with the correct name but changed texture bytes", "bake miss concealed by an average", "wrong-side eye texture", "seam discontinuity outside the transition mask",
                "harmless rasterization noise", "permitted in-mask change", "byte-identical copy"}
    assert required == {m[1] for m in MATRIX}


def test_optimized_carrier_class_is_separate_from_source_copy_in_the_contract():
    """Real contract file: both classes are named, selecting one never returns the other's blocks, and their hashes differ (a receipt recording the wrong class cannot match)."""
    contract = json.loads((Path(__file__).resolve().parents[3] / "docs/afgen/relay-baseline/operational-contract-proposal.json").read_text("utf-8"))
    classes = contract["threshold_classes"]
    assert set(classes) == {FF.CLASS_SOURCE_COPY, FF.CLASS_OPTIMIZED_CARRIER}
    sel = {}
    for name in (FF.CLASS_SOURCE_COPY, FF.CLASS_OPTIMIZED_CARRIER):
        if not classes[name]:
            pytest.skip(f"{name} slot is not filled in this checkout")
        sel[name] = FF.select_threshold_class(contract, name)
    a, b = sel[FF.CLASS_SOURCE_COPY]["threshold_class"], sel[FF.CLASS_OPTIMIZED_CARRIER]["threshold_class"]
    assert a["sha256"] != b["sha256"] and a["name"] != b["name"]
    for k in FF.CLASS_BLOCKS:
        assert sel[FF.CLASS_SOURCE_COPY][k] != sel[FF.CLASS_OPTIMIZED_CARRIER][k]
    assert FF.threshold_class_sha(FF.CLASS_OPTIMIZED_CARRIER, classes[FF.CLASS_OPTIMIZED_CARRIER]) == b["sha256"]
    assert FF.threshold_class_sha(FF.CLASS_SOURCE_COPY, classes[FF.CLASS_OPTIMIZED_CARRIER]) != b["sha256"]          # the name is part of the hash: a relabelled class does not verify


def test_zz_write_matrix():
    if os.environ.get("MUST_FAIL_MATRIX_OUT"):
        Path(os.environ["MUST_FAIL_MATRIX_OUT"]).write_text(json.dumps(RECORDED, indent=1, sort_keys=True, default=str), encoding="utf-8")
    assert True
