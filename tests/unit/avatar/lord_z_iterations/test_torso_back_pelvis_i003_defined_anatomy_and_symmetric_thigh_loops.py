"""torso-back-pelvis i003: defined anatomy and symmetric thigh loops.

The focused test for defect `defined-anatomy-and-symmetric-thigh-loops`
(Gary's CHANGE_AGAIN on i002, 2026-09-12: "an overly smooth mannequin
rather than convincing authored feline-humanoid anatomy"). RED while
the module is absent. GREEN only when the module plans, from a clothed
figure's points and texel colours alone: defined pectoral, ribcage,
abdominal, oblique, spinal, glute and pelvic forms as a smooth authored
displacement field, bounded so the proportions stay; a groin that does
not protrude, the thighs brought together at the crotch; a body that is
an exact mirror about its midline with two mirror-image thigh loops;
the smooth surface and the linear colour kept.
"""
from __future__ import annotations

import importlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blender_scripts.authoring.lord_z import body_core as BC  # noqa: E402

MODULE = ("blender_scripts.authoring.lord_z.iterations.torso_back_pelvis."
          "i003_defined_anatomy_and_symmetric_thigh_loops")
SELECTOR = REPO_ROOT / "runtime" / "lord-z" / "corrections" / "torso-back-pelvis.json"
SKIN = [0.35, 0.25, 0.37]
GOLD = [0.8, 0.7, 0.2]
CLOTH = [0.1, 0.3, 0.1]


def _module():
    return importlib.import_module(MODULE)


def _clothed_figure(segs=64):
    """Trunk with a collar ornament and a vest, two trousered legs below
    the crotch, neck skin above the neck base; the pelvis band wider
    than deep and the thighs nearly filling it, as on the master. The
    figure is built slightly ASYMMETRIC (the vest hangs lower on one
    side) so a symmetric result is proof of authoring, not of input."""
    pts, rgb = [], []
    crotch, neck_base, neck_top = -0.50, 0.50, 0.58
    for z in np.linspace(crotch, neck_top, 110):
        collar = 0.44 < z < 0.50
        for j in range(segs):
            a = 2 * np.pi * j / segs
            wide = 1.0
            vest_low = -0.02 if np.cos(a) > 0 else 0.0
            if z > neck_base:
                r, c = 0.07, SKIN
            elif collar:
                r, c = 0.16, GOLD
            elif vest_low < z < 0.36 and np.sin(a) < -0.3:
                r, c = 0.15 + 0.03, CLOTH
            elif z < -0.15:
                r, c = 0.17, CLOTH
                wide = 1.0 + 0.15 * min(1.0, (-0.15 - z) / 0.15)
            else:
                r, c = 0.15, SKIN
            pts.append([wide * r * np.cos(a), r * np.sin(a), z])
            rgb.append(c)
    for z in np.linspace(crotch - 0.12, crotch - 0.005, 14):
        for sx in (1.0, -1.0):
            for j in range(segs // 2):
                a = 2 * np.pi * j / (segs // 2)
                pts.append([sx * 0.085 + 0.105 * np.cos(a), 0.13 * np.sin(a), z])
                rgb.append(CLOTH)
    return np.asarray(pts), np.asarray(rgb), {
        "crotch_z": crotch, "neck_torso_z": neck_base, "head_neck_z": neck_top,
        "shoulder_z": 0.30, "deltoid_x": 0.30, "thigh_root_z": crotch - 0.05}


def test_the_correction_module_exists_at_the_derived_path():
    module = _module()
    assert module.COMPONENT_ID == "torso-back-pelvis"
    assert module.SEQUENCE == 3
    assert module.SLUG == "defined-anatomy-and-symmetric-thigh-loops"


def test_the_module_declares_the_defect_packets_mask_digest():
    module = _module()
    digest = module.MUTABLE_MASK_SHA256
    assert isinstance(digest, str) and len(digest) == 64
    if not SELECTOR.is_file():
        pytest.skip("no correction selector in this checkout")
    selector = json.loads(SELECTOR.read_text("utf-8"))
    packet = json.loads(Path(selector["defect_packet_path"]).read_text("utf-8"))
    if packet.get("next_sequence") != 3:
        pytest.skip("the open packet is not this iteration's")
    assert digest == packet["mutable_mask_sha256"]


def test_apply_takes_the_context_and_the_lent_operators_only():
    module = _module()
    sig = inspect.signature(module.apply)
    assert list(sig.parameters) == ["context", "job", "ops", "staging"]
    source = inspect.getsource(module)
    assert "bpy.ops" not in source


_PLAN = {}


def _plan():
    """Computed once per session INSIDE a test (never a fixture: an
    absent module must FAIL the test, not error its setup)."""
    if "plan" not in _PLAN:
        module = _module()
        pts, rgb, stations = _clothed_figure()
        _PLAN["plan"] = module.plan_defined_body(
            pts, rgb, np.ones(pts.shape[0], dtype=bool), stations)
    return _PLAN["plan"]


def _rings(plan):
    slices, bins = plan["trunk_slices"], plan["trunk_bins"]
    return plan["vertices"][:slices * bins].reshape(slices, bins, 3)


def _u(plan, z):
    st = plan["stations"]
    return (z - st["crotch_z"]) / (st["neck_torso_z"] - st["crotch_z"])


def _radius_at(plan, u, deg):
    """Body radius about the slice AXIS at height u and angle deg
    (-90 the front midline, +90 the back)."""
    rings = _rings(plan)
    us = np.array([_u(plan, z) for z in rings[:, 0, 2]])
    k = int(np.argmin(np.abs(us - u)))
    ring = rings[k]
    centre = np.asarray(plan["trunk_centres"][k])
    ang = np.degrees(np.arctan2(ring[:, 1] - centre[1], ring[:, 0] - centre[0]))
    d = np.abs((ang - deg + 180) % 360 - 180)
    j = int(np.argmin(d))
    return float(np.linalg.norm(ring[j, :2] - centre))


# --- the body is an exact mirror ----------------------------------------------------

def test_the_body_and_its_thigh_loops_are_exact_mirrors_about_the_midline():
    plan = _plan()
    verts = plan["vertices"]
    mirrored = verts * np.array([-1.0, 1.0, 1.0])
    q, qm = np.round(verts, 7), np.round(mirrored, 7)
    order = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
    order_m = np.lexsort((qm[:, 2], qm[:, 1], qm[:, 0]))
    assert np.allclose(q[order], qm[order_m], atol=1e-6)
    left, right = verts[plan["rings"]["hip-left"]], verts[plan["rings"]["hip-right"]]
    assert left.shape == right.shape and left[:, 0].min() > 0 > right[:, 0].max()
    rl = np.sort(np.round(left * np.array([-1, 1, 1]), 6), axis=0)
    rr = np.sort(np.round(right, 6), axis=0)
    assert np.allclose(rl, rr, atol=1e-6)
    report = BC.require_manifold_sheet(plan["triangles"], verts.shape[0], expected_loops=3)
    assert report["non_manifold_edges"] == 0


def test_the_thighs_meet_at_the_crotch_and_the_groin_does_not_protrude():
    """i002 left the inner thighs 110 mm apart with a 20 mm seam dip: a
    horizontal web between the legs and a mound at the pubis."""
    plan = _plan()
    verts = plan["vertices"]
    left, right = verts[plan["rings"]["hip-left"]], verts[plan["rings"]["hip-right"]]
    gap = left[:, 0].min() - right[:, 0].max()
    assert 0.005 < gap <= 0.03                                  # nearly touching, never fused
    for loop in (left, right):                                  # pressed flat against each other
        assert (np.abs(np.abs(loop[:, 0]) - gap / 2) < 1e-6).sum() >= 5
    assert plan["thigh_gap"]["kind"] == "DECISION" and plan["thigh_gap"]["why"]
    assert plan["seam_depth_m"] <= 0.010
    bottom = _rings(plan)[0]
    thighs = np.vstack([left, right])
    assert bottom[:, 1].min() >= thighs[:, 1].min() - 0.004      # the pubis is not ahead of the thighs
    front_mid = bottom[np.abs(bottom[:, 0]) < 0.012]              # the midline bins
    assert front_mid[:, 1].min() >= thighs[:, 1].min() + 0.003   # and sits BEHIND them: no bulb
    assert plan["pubic_recess"]["kind"] == "DECISION" and plan["pubic_recess"]["why"]
    # the lower abdomen never hangs past the thighs' front plane: the
    # front panel and sash stand far off the body there and are cloth
    rings = _rings(plan)
    us = np.array([_u(plan, zz) for zz in rings[:, 0, 2]])
    lower = rings[us < 0.28]
    assert lower[:, :, 1].min() >= thighs[:, 1].min() - 0.006
    assert plan["lower_abdomen_cap"]["kind"] == "DECISION"
    crotch_z = plan["stations"]["crotch_z"]
    seam = verts[(np.abs(verts[:, 0]) < 1e-6) & (verts[:, 2] < crotch_z + 0.02)]
    assert seam.shape[0] >= 3 and seam[:, 2].min() >= crotch_z - 0.012


def test_no_loft_fold_at_the_junction():
    """Every triangle at the crotch junction faces outward with its
    neighbours: no fold, no pinched sliver."""
    plan = _plan()
    verts, tris = plan["vertices"], np.asarray(plan["triangles"])
    slices, bins = plan["trunk_slices"], plan["trunk_bins"]
    junction = tris[(tris.max(axis=1) >= slices * bins) & (tris.min(axis=1) < slices * bins)]
    assert junction.shape[0] > 0
    a, b, c = verts[junction[:, 0]], verts[junction[:, 1]], verts[junction[:, 2]]
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n, axis=1)
    assert area2.min() > 1e-7                                   # no degenerate sliver
    n = n / area2[:, None]
    centres = (a + b + c) / 3
    axis = centres.copy()
    axis[:, 2] = 0
    axis[:, 0] = np.where(centres[:, 0] >= 0, centres[:, 0] - 0.08, centres[:, 0] + 0.08)
    axis[:, 1] = centres[:, 1] - plan["vertices"][:slices * bins][:, 1].mean()
    outward = np.einsum("ij,ij->i", n, axis / np.maximum(np.linalg.norm(axis, axis=1), 1e-9)[:, None])
    assert (outward > -0.5).all()                               # nothing turned back on itself


# --- the anatomy is authored, not smoothed away --------------------------------------

def test_pectorals_sternum_abdominals_and_obliques_read_on_the_front():
    plan = _plan()
    # pectoral mounds either side of a sternal groove
    left_pec, right_pec = _radius_at(plan, 0.79, -68), _radius_at(plan, 0.79, -112)
    sternum = _radius_at(plan, 0.79, -90)
    assert left_pec - sternum > 0.004 and right_pec - sternum > 0.004
    assert abs(left_pec - right_pec) < 1e-6
    # the rectus columns either side of the linea alba, with an inscription between
    col, alba = _radius_at(plan, 0.55, -77), _radius_at(plan, 0.55, -90)
    assert col - alba > 0.003
    above, groove, below = (_radius_at(plan, 0.635, -77), _radius_at(plan, 0.59, -77),
                            _radius_at(plan, 0.545, -77))
    assert groove < above - 0.0015 and groove < below - 0.0015
    # the obliques carry the flank forward of the side
    oblique, flank = _radius_at(plan, 0.50, -45), _radius_at(plan, 0.50, -5)
    assert oblique > flank - 0.02                              # not collapsed behind the side
    forms = {f["name"]: f for f in plan["anatomy_forms"]}
    for name in ("pectorals", "sternal_groove", "pectoral_border", "rectus_columns",
                 "linea_alba", "inscriptions", "costal_arch", "obliques", "ribcage",
                 "iliac_crests", "inguinal_creases", "pubic_tuck", "scapulae",
                 "erector_spinae", "spinal_groove", "glutes", "gluteal_cleft",
                 "gluteal_fold", "sacral_dimples"):
        assert name in forms and forms[name]["kind"] == "DECISION" and forms[name]["why"], name


def test_spine_glutes_and_pelvis_read_on_the_back():
    plan = _plan()
    groove, erector = _radius_at(plan, 0.55, 90), _radius_at(plan, 0.55, 77)
    assert erector - groove > 0.004
    cleft, glute = _radius_at(plan, 0.13, 90), _radius_at(plan, 0.13, 62)
    assert glute - cleft > 0.008
    assert abs(_radius_at(plan, 0.13, 62) - _radius_at(plan, 0.13, 118)) < 1e-6
    fold, glute_low = _radius_at(plan, 0.035, 75), _radius_at(plan, 0.10, 75)
    assert glute_low > fold + 0.002
    crest, waist = _radius_at(plan, 0.30, 0), _radius_at(plan, 0.40, 0)
    assert crest > waist - 0.002


def test_the_forms_keep_the_proportions_and_stay_under_the_cloth():
    plan = _plan()
    rings = _rings(plan)
    z = rings[:, 0, 2]
    trouser = (z < -0.15) & (z > -0.45)
    width = 0.17 * (1.0 + 0.15 * np.clip((-0.15 - z) / 0.15, 0, 1))
    assert (np.abs(rings[trouser][:, :, 0]).max(axis=1) <= width[trouser] - 0.008 + 1e-9).all()
    assert (np.abs(rings[trouser][:, :, 1]).max(axis=1) <= 0.17 - 0.008 + 1e-9).all()
    shown = (z > 0.05) & (z < 0.28)                            # the bare midriff and back
    assert rings[shown][:, :, 1].max() <= 0.15 + 0.005 + 1e-9  # never past the shown skin + tolerance
    assert plan["bounds"]["skin_tolerance_m"] <= 0.005
    assert plan["bounds"]["hidden_headroom_m"] > 0
    extents = plan["extent_m"]
    assert 0.28 < extents[0] < 0.42 and 0.30 < extents[1] < 0.42


def test_the_surface_stays_smooth_and_the_colour_linear():
    plan = _plan()
    rings = _rings(plan)
    second = np.abs(np.diff(rings, n=2, axis=0))
    assert second.max() < 0.004
    centres = rings[:, :, :2].mean(axis=1)
    assert np.abs(np.diff(centres, n=2, axis=0)).max() < 0.002
    assert np.abs(centres[:, 0]).max() < 1e-9                  # the axis is on the midline
    assert plan["skin_colour_linear"] is not None
    assert np.allclose(plan["skin_colour_linear"], BC.srgb_to_linear(plan["skin_colour_srgb"]))


def test_the_change_is_described_and_the_garments_stay_excluded():
    module = _module()
    described = module.describe_change()
    text = " ".join(described["changed"]).lower()
    for word in ("pector", "abdom", "oblique", "spin", "glute", "pelv", "groin",
                 "symmetr", "thigh"):
        assert word in text, word
    assert described["excluded_components"] == ["upper-garments", "trousers-sash-panels",
                                                "accessories"]
