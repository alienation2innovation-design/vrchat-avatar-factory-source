"""torso-back-pelvis i002: authored anatomy and two thigh loops.

The focused test for defect `authored-anatomy-and-thigh-loops` (Gary's
CHANGE_AGAIN on i001, 2026-09-11). RED while the module is absent.
GREEN only when the module plans, from a clothed figure's points and
texel colours alone: one smooth continuous body with no collar shelf
and no terracing, authored anatomy where the skin is hidden and
bounded inside the garment silhouette, skin colour in linear space,
and a bottom that ends in two clean independent thigh loops through a
crotch seam.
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
          "i002_authored_anatomy_and_thigh_loops")
SELECTOR = REPO_ROOT / "runtime" / "lord-z" / "corrections" / "torso-back-pelvis.json"
SKIN = [0.35, 0.25, 0.37]
GOLD = [0.8, 0.7, 0.2]
CLOTH = [0.1, 0.3, 0.1]


def _module():
    return importlib.import_module(MODULE)


def _clothed_figure(segs=64):
    """Trunk with a collar ornament and a vest, two trousered legs below
    the crotch, neck skin above the neck base. The pelvis band is wider
    than deep and the thighs nearly fill it, as on the master."""
    pts, rgb = [], []
    crotch, neck_base, neck_top = -0.50, 0.50, 0.58
    for z in np.linspace(crotch, neck_top, 110):
        collar = 0.44 < z < 0.50
        for j in range(segs):
            a = 2 * np.pi * j / segs
            wide = 1.0
            if z > neck_base:
                r, c = 0.07, SKIN                       # the neck: skin
            elif collar:
                r, c = 0.16, GOLD                       # ornament standing off
            elif 0.0 < z < 0.30 and np.sin(a) < -0.3:
                r, c = 0.15 + 0.03, CLOTH               # the vest, front
            elif z < -0.15:
                r, c = 0.17, CLOTH                      # sash / trousers: hidden
                wide = 1.0 + 0.15 * min(1.0, (-0.15 - z) / 0.15)   # the pelvis widens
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
    assert module.SEQUENCE == 2
    assert module.SLUG == "authored-anatomy-and-thigh-loops"


def test_the_module_declares_the_defect_packets_mask_digest():
    module = _module()
    digest = module.MUTABLE_MASK_SHA256
    assert isinstance(digest, str) and len(digest) == 64
    if not SELECTOR.is_file():
        pytest.skip("no correction selector in this checkout")
    selector = json.loads(SELECTOR.read_text("utf-8"))
    packet = json.loads(Path(selector["defect_packet_path"]).read_text("utf-8"))
    if packet.get("next_sequence") != 2:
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
    """The plan, computed once per session INSIDE a test (never a fixture:
    an absent module must FAIL the test, not error its setup)."""
    if "plan" not in _PLAN:
        module = _module()
        pts, rgb, stations = _clothed_figure()
        _PLAN["plan"] = module.plan_authored_body(
            pts, rgb, np.ones(pts.shape[0], dtype=bool), stations)
    return _PLAN["plan"]


def test_the_body_ends_in_two_independent_thigh_loops_and_one_neck_ring():
    plan = _plan()
    verts, tris = plan["vertices"], plan["triangles"]
    report = BC.require_manifold_sheet(tris, verts.shape[0], expected_loops=3)
    assert report["non_manifold_edges"] == 0
    rings = plan["rings"]
    assert set(rings) == {"neck-torso", "hip-left", "hip-right"}
    left, right = verts[rings["hip-left"]], verts[rings["hip-right"]]
    assert left[:, 0].min() > 0 > right[:, 0].max()
    assert np.intersect1d(rings["hip-left"], rings["hip-right"]).size == 0
    assert abs(left[:, 2].mean() - plan["stations"]["thigh_root_z"]) < 1e-6
    assert abs(verts[rings["neck-torso"]][:, 2].mean() - plan["stations"]["neck_torso_z"]) < 1e-6
    for loop in (rings["hip-left"], rings["hip-right"]):
        assert loop.size >= 24


def test_no_collar_shelf_and_a_natural_neck_to_chest_transition():
    plan = _plan()
    verts = plan["vertices"]
    z = verts[:, 2]
    # radius of the front-midline profile from the chest to the neck base
    band = (z > 0.30) & (np.abs(verts[:, 0]) < 0.02) & (verts[:, 1] < 0)
    prof = verts[band]
    order = np.argsort(prof[:, 2])
    r = np.linalg.norm(prof[order][:, :2], axis=1)
    assert r.max() <= 0.15 + 0.01                       # never wider than the chest
    assert r[-1] < 0.10                                 # narrows to the neck
    assert np.all(np.diff(r) <= 0.006)                  # monotone taper, no shelf


def test_no_terracing_along_the_body():
    """Consecutive RINGS change smoothly: the second difference of the
    swept vertices along z stays small everywhere on the trunk. The
    radii alone proved nothing on the master (i002's first run: radii
    within 4.7 mm, rings zig-zagging 57 mm because the slice centres
    followed the point density)."""
    plan = _plan()
    slices, bins = plan["trunk_slices"], plan["trunk_bins"]
    rings = plan["vertices"][:slices * bins].reshape(slices, bins, 3)
    second = np.abs(np.diff(rings, n=2, axis=0))
    assert second.max() < 0.004
    centres = rings[:, :, :2].mean(axis=1)
    assert np.abs(np.diff(centres, n=2, axis=0)).max() < 0.002
    assert slices >= 60
    assert plan["smoothing"]["axis_sigma_slices"] > 0


def test_the_figure_with_a_dense_medallion_still_sweeps_straight():
    module = _module()
    pts, rgb, stations = _clothed_figure()
    extra_p, extra_c = [], []
    for z in np.linspace(0.05, 0.45, 12):              # a dense ornament, every other slice
        for _ in range(40):
            for a in np.linspace(-1.9, -1.2, 10):
                extra_p.append([0.15 * np.cos(a), 0.15 * np.sin(a), z])
                extra_c.append(GOLD)
    pts = np.vstack([pts, np.asarray(extra_p)])
    rgb = np.vstack([rgb, np.asarray(extra_c)])
    plan = module.plan_authored_body(pts, rgb, np.ones(pts.shape[0], dtype=bool), stations)
    slices, bins = plan["trunk_slices"], plan["trunk_bins"]
    rings = plan["vertices"][:slices * bins].reshape(slices, bins, 3)
    centres = rings[:, :, :2].mean(axis=1)
    assert np.abs(np.diff(centres, axis=0)).max() < 0.002


def test_hidden_anatomy_is_authored_inside_the_garment_silhouette():
    plan = _plan()
    verts = plan["vertices"]
    z = verts[:, 2]
    pelvis = verts[(z > -0.45) & (z < -0.25)]
    assert np.abs(pelvis[:, 0]).max() < 0.17 * 1.15 - 0.01               # inside the cloth
    assert np.abs(pelvis[:, 1]).max() < 0.17 - 0.01
    above_blend = verts[(z > -0.35) & (z < -0.25)]
    assert np.linalg.norm(above_blend[:, :2], axis=1).min() > 0.10        # not collapsed
    back = pelvis[pelvis[:, 1] > 0.05]
    front = pelvis[pelvis[:, 1] < -0.05]
    assert back[:, 1].max() > -front[:, 1].min() - 0.005                 # glutes carry the back
    decisions = plan["anatomy_decisions"]
    for name in ("glutes", "pelvis", "lumbar", "pectorals", "groin"):
        assert name in decisions and decisions[name]["why"], name
    assert plan["skin_colour_linear"] is not None
    assert np.allclose(plan["skin_colour_linear"], BC.srgb_to_linear(plan["skin_colour_srgb"]))


def test_the_tail_root_is_not_body_and_the_thigh_loops_do_not_flare():
    """Second run on the master: the skin-coloured tail root, 60 mm
    proud of the trousers, read as body and the back carried a 30 mm
    lump; the harem cloth flares below the crotch and each thigh loop
    wore a cuff. Skin outside the cloth is not body; a thigh never
    widens below its root."""
    module = _module()
    pts, rgb, stations = _clothed_figure()
    crotch = stations["crotch_z"]
    tail_p, tail_c = [], []
    for z in np.linspace(-0.40, -0.25, 8):
        for a in np.linspace(np.pi / 2 - 0.25, np.pi / 2 + 0.25, 6):
            for r in (0.20, 0.22, 0.24):
                tail_p.append([r * np.cos(a), r * np.sin(a), z])
                tail_c.append(SKIN)
    flare_p, flare_c = [], []
    for z in np.linspace(crotch - 0.12, crotch - 0.005, 14):
        for sx in (1.0, -1.0):
            for j in range(32):
                a = 2 * np.pi * j / 32
                r = 0.105 + 0.03 * (crotch - z) / 0.12               # wider going down
                flare_p.append([sx * 0.085 + r * np.cos(a), 0.13 / 0.105 * r * np.sin(a), z])
                flare_c.append(CLOTH)
    pts = np.vstack([pts, np.asarray(tail_p), np.asarray(flare_p)])
    rgb = np.vstack([rgb, np.asarray(tail_c), np.asarray(flare_c)])
    plan = module.plan_authored_body(pts, rgb, np.ones(pts.shape[0], dtype=bool), stations)
    verts = plan["vertices"]
    z = verts[:, 2]
    back = verts[(z > -0.40) & (z < -0.25) & (np.abs(verts[:, 0]) < 0.03) & (verts[:, 1] > 0)]
    assert back[:, 1].max() < 0.17 - 0.015 + 0.005                  # under the trousers, not the tail
    for side in ("hip-left", "hip-right"):
        loop = verts[plan["rings"][side]]
        centre = loop[:, :2].mean(axis=0)
        root_r = np.linalg.norm(loop[:, :2] - centre, axis=1).max()
        assert root_r <= 0.13 - 0.025 + 0.012                        # no cuff at the root
    assert "outside the cloth" in plan["rule"]
    assert plan["leg_rule"] and "taper" in plan["leg_rule"]


def test_the_pelvis_flows_into_the_thighs_without_a_ledge():
    """Third run on the master: the trunk's crotch slice stood 30 mm
    ahead of the thigh fronts (the front panel and sash read as
    fitted cloth) and the legs looked stuck on. The lowest trunk
    slices blend into the two thigh rings' envelope."""
    plan = _plan()
    verts = plan["vertices"]
    slices, bins = plan["trunk_slices"], plan["trunk_bins"]
    bottom = verts[:bins]
    left, right = verts[plan["rings"]["hip-left"]], verts[plan["rings"]["hip-right"]]
    thighs = np.vstack([left, right])
    assert abs(bottom[:, 1].min() - thighs[:, 1].min()) < 0.008     # front
    assert abs(bottom[:, 1].max() - thighs[:, 1].max()) < 0.008     # back
    assert abs(bottom[:, 0].max() - thighs[:, 0].max()) < 0.008     # outer
    assert plan["crotch_blend"]["u"] > 0 and plan["crotch_blend"]["why"]


def test_the_change_is_described_and_the_garments_stay_excluded():
    module = _module()
    described = module.describe_change()
    text = " ".join(described["changed"]).lower()
    for word in ("shelf", "terrac", "glute", "linear", "thigh"):
        assert word in text, word
    assert described["excluded_components"] == ["upper-garments", "trousers-sash-panels",
                                                "accessories"]
