"""torso-back-pelvis i004: the source-bound torso.

The focused test for defect `source-bound-torso` (Gary's CHANGE_AGAIN on
i003 and his correction of the governing premise, 2026-09-12: the chest
and abdomen are EXPOSED source skin). RED while the module is absent.
GREEN only when the module plans, from a source MESH (points, faces,
texel colours) and the region alone: a torso whose exposed cells lie ON
the source surface with the source's own features intact; occluded
patches reconstructed inside the cloth and joined continuously to the
skin, an occluded cell borrowing its exposed mirror's skin; the torso
ending at the ribcage wall above the armpit; two mirror-image D-shaped
thigh loops with no bulb at the crotch; denser topology where the
source shows skin; and a measured account of what the source lost.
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

MODULE = "blender_scripts.authoring.lord_z.iterations.torso_back_pelvis.i004_source_bound_torso"
SELECTOR = REPO_ROOT / "runtime" / "lord-z" / "corrections" / "torso-back-pelvis.json"
SKIN = [0.35, 0.25, 0.37]
GOLD = [0.8, 0.7, 0.2]
CLOTH = [0.1, 0.3, 0.1]
CROTCH, NECK_BASE, NECK_TOP = -0.50, 0.50, 0.58
VEST_LEFT_LOW, VEST_RIGHT_LOW = 0.02, -0.06            # the right lapel hangs lower
STATIONS = {"crotch_z": CROTCH, "neck_torso_z": NECK_BASE, "head_neck_z": NECK_TOP,
            "shoulder_z": 0.32, "deltoid_x": 0.30, "thigh_root_z": CROTCH - 0.05,
            "neck_width_m": 0.14}


def _module():
    return importlib.import_module(MODULE)


def skin_radius(deg, z):
    """The synthetic source's SKIN: a torso with two pectoral mounds
    about a sternal groove, three abdominal ridges, and a waist."""
    u = (z - CROTCH) / (NECK_BASE - CROTCH)
    d = (deg + 90.0 + 180.0) % 360.0 - 180.0             # 0 at the front midline
    r = 0.15 - 0.01 * np.exp(-0.5 * ((u - 0.45) / 0.12) ** 2)
    pec = 0.008 * (np.exp(-0.5 * ((d - 28) / 14) ** 2) + np.exp(-0.5 * ((d + 28) / 14) ** 2)) \
        * np.exp(-0.5 * ((u - 0.78) / 0.06) ** 2)
    sternum = -0.004 * np.exp(-0.5 * (d / 6) ** 2) * np.exp(-0.5 * ((u - 0.78) / 0.08) ** 2)
    abs_ = 0.0
    for u0 in (0.52, 0.60, 0.68):
        abs_ = abs_ + 0.003 * np.exp(-0.5 * ((u - u0) / 0.02) ** 2) * np.exp(-0.5 * (d / 20) ** 2)
    return r + pec + sternum + abs_


def in_vest(deg, z):
    d = (deg + 90.0 + 180.0) % 360.0 - 180.0
    lapel = 42 < abs(d) < 72                           # the pectorals at +-28 are EXPOSED
    low = VEST_LEFT_LOW if d < 0 else VEST_RIGHT_LOW
    return lapel and low < z < 0.42


def _source_mesh(rings=112, segs=96):
    """The synthetic Meshy master as a triangle mesh: the skin surface,
    with the vest lapels standing 30 mm proud, a collar, trousers over
    the pelvis standing 20 mm proud, and two trousered legs."""
    pts, rgb, faces = [], [], []
    zs = np.linspace(CROTCH, NECK_TOP, rings)
    for z in zs:
        for j in range(segs):
            deg = 360.0 * j / segs
            if z > NECK_BASE:
                r, c = 0.07 + (skin_radius(deg, NECK_BASE) - 0.07) * (NECK_TOP - z) / (NECK_TOP - NECK_BASE), SKIN
            elif 0.44 < z <= NECK_BASE:
                r, c = 0.16, GOLD
            elif in_vest(deg, z):
                r, c = skin_radius(deg, z) + 0.03, CLOTH
            elif z < -0.15:
                r, c = 0.17 * (1.0 + 0.15 * min(1.0, (-0.15 - z) / 0.15)), CLOTH
            else:
                r, c = skin_radius(deg, z), SKIN
            a = np.radians(deg)
            pts.append([r * np.cos(a), r * np.sin(a), z])
            rgb.append(c)
    for k in range(rings - 1):
        for j in range(segs):
            a, b = k * segs + j, k * segs + (j + 1) % segs
            c_, d_ = (k + 1) * segs + j, (k + 1) * segs + (j + 1) % segs
            faces.append([a, b, c_])
            faces.append([b, d_, c_])
    base = len(pts)
    lz = np.linspace(CROTCH - 0.12, CROTCH - 0.005, 14)
    lsegs = segs // 2
    for sx in (1.0, -1.0):
        start = len(pts)
        for z in lz:
            for j in range(lsegs):
                a = 2 * np.pi * j / lsegs
                pts.append([sx * 0.085 + 0.105 * np.cos(a), 0.13 * np.sin(a), z])
                rgb.append(CLOTH)
        for k in range(len(lz) - 1):
            for j in range(lsegs):
                a, b = start + k * lsegs + j, start + k * lsegs + (j + 1) % lsegs
                c_, d_ = start + (k + 1) * lsegs + j, start + (k + 1) * lsegs + (j + 1) % lsegs
                faces.append([a, b, c_])
                faces.append([b, d_, c_])
    return np.asarray(pts), np.asarray(faces, dtype=np.int64), np.asarray(rgb)


def test_the_correction_module_exists_at_the_derived_path():
    module = _module()
    assert module.COMPONENT_ID == "torso-back-pelvis"
    assert module.SEQUENCE == 4
    assert module.SLUG == "source-bound-torso"


def test_the_module_declares_the_defect_packets_mask_digest():
    module = _module()
    digest = module.MUTABLE_MASK_SHA256
    assert isinstance(digest, str) and len(digest) == 64
    if not SELECTOR.is_file():
        pytest.skip("no correction selector in this checkout")
    selector = json.loads(SELECTOR.read_text("utf-8"))
    packet = json.loads(Path(selector["defect_packet_path"]).read_text("utf-8"))
    if packet.get("next_sequence") != 4:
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
    if "plan" not in _PLAN:
        module = _module()
        pts, faces, rgb = _source_mesh()
        _PLAN["plan"] = module.plan_source_bound_body(
            pts, faces, rgb, np.ones(pts.shape[0], dtype=bool), STATIONS)
    return _PLAN["plan"]


def _rings(plan):
    return plan["vertices"][:plan["trunk_vertices"]].reshape(plan["trunk_slices"],
                                                             plan["trunk_bins"], 3)


def _cell(plan, k, i):
    """The cell's vertex in the SOURCE's polar frame (about the origin
    the synthetic master is built on): on the surface iff its radius is
    `skin_radius` at its angle and height. The body axis the rays leave
    from is not the origin, so radii about the axis would not do."""
    v = _rings(plan)[k, i]
    return float(np.linalg.norm(v[:2])), float(np.degrees(np.arctan2(v[1], v[0]))), float(v[2])


def _polar(plan, k):
    """A whole ring in the source's polar frame: (r, deg)."""
    ring = _rings(plan)[k]
    return np.linalg.norm(ring[:, :2], axis=1), np.degrees(np.arctan2(ring[:, 1], ring[:, 0]))


# --- the source skin is preserved, not re-authored ----------------------------------------

def test_exposed_cells_lie_on_the_source_surface_with_its_features_intact():
    plan = _plan()
    rings = _rings(plan)
    exposed = plan["exposed"]                                   # (slices, bins) bool
    assert exposed.any() and (~exposed).any()
    devs = []
    for k in range(rings.shape[0]):
        for i in range(rings.shape[1]):
            if not exposed[k, i]:
                continue
            r, deg, z = _cell(plan, k, i)
            devs.append(abs(r - float(skin_radius(deg, z))))
    devs = np.asarray(devs)
    assert np.percentile(devs, 99) < 0.0015                     # ON the source, to the sampling
    assert devs.max() < 0.005                                   # save a few cells at lapel corners
    # the sternal groove and the pectoral mounds are the source's, not smoothed away
    z78 = CROTCH + 0.78 * (NECK_BASE - CROTCH)
    k = int(np.argmin(np.abs(rings[:, 0, 2] - z78)))
    r, deg = _polar(plan, k)
    d = (deg + 90.0 + 180.0) % 360.0 - 180.0
    sternum = r[np.abs(d) < 4].min()
    pec = r[(np.abs(np.abs(d) - 28) < 5)].max()
    assert pec - sternum > 0.009                                # the source has ~12 mm here
    assert plan["source_comparison"]["exposed_p95_mm"] < 1.5
    lost = plan["source_comparison"]["lost_regions"]            # named, cell by cell
    assert len(lost) <= 2 and all(r["mean_abs_dev_mm"] < 3.0 for r in lost)


def test_occluded_patches_sit_inside_the_cloth_and_join_the_skin_continuously():
    plan = _plan()
    rings = _rings(plan)
    exposed = plan["exposed"]
    # under the trousers: inside the cloth, never collapsed
    z = rings[:, 0, 2]
    pelvis = (z > -0.45) & (z < -0.25)
    width = 0.17 * (1.0 + 0.15 * np.clip((-0.15 - z) / 0.15, 0, 1))
    assert (np.abs(rings[pelvis][:, :, 0]).max(axis=1) <= width[pelvis] - 0.006 + 1e-9).all()
    assert (np.abs(rings[pelvis][:, :, 1]).max(axis=1) <= width[pelvis] - 0.006 + 1e-9).all()
    assert np.linalg.norm(rings[pelvis][:, :, :2], axis=2).min() > 0.10
    # across every exposed/occluded edge around a ring the radius steps < 4 mm
    # (below the collar zone: the synthetic neck steps 80 mm in 70 mm of
    # height, and the continuation toward it is steep by construction)
    worst = 0.0
    for k in range(rings.shape[0]):
        if z[k] > NECK_BASE - 0.1:
            continue
        r = np.linalg.norm(rings[k][:, :2] - np.asarray(plan["trunk_centres"][k]), axis=1)
        for i in range(rings.shape[1]):
            j = (i + 1) % rings.shape[1]
            if exposed[k, i] != exposed[k, j]:
                worst = max(worst, abs(r[i] - r[j]))
    assert worst < 0.004
    assert plan["reconstruction"]["rule"] and plan["reconstruction"]["nominal_inset_m"] > 0


def test_an_occluded_cell_borrows_its_exposed_mirror():
    """The right lapel hangs 80 mm lower than the left: cells under it
    whose mirror shows skin take the mirror's skin, not the cloth."""
    plan = _plan()
    rings = _rings(plan)
    z = rings[:, 0, 2]
    band = (z > VEST_RIGHT_LOW + 0.02) & (z < VEST_LEFT_LOW - 0.02)   # clear of the lapel edges
    assert band.any()
    for k in np.nonzero(band)[0]:
        r, deg = _polar(plan, k)
        d = (deg + 90.0 + 180.0) % 360.0 - 180.0
        right_lapel = (d > 44) & (d < 70)                        # under cloth on this side only
        for i in np.nonzero(right_lapel)[0]:
            assert abs(r[i] - float(skin_radius(deg[i], z[k]))) < 0.002, (k, i)
    assert plan["reconstruction"]["mirrored_cells"] > 0


def test_the_torso_ends_at_the_ribcage_wall_above_the_armpit():
    plan = _plan()
    rings = _rings(plan)
    z = rings[:, 0, 2]
    upper = rings[z > STATIONS["shoulder_z"] + 0.02]
    wall = plan["shoulder_wall"]
    assert wall["kind"] == "DECISION" and wall["why"]
    assert np.abs(upper[:, :, 0]).max() <= wall["value"] + 1e-6
    assert wall["value"] < STATIONS["deltoid_x"] - 0.05          # not the deltoid plane
    # the neck-torso ring is the neck, not the collar: the collar rows taper to it
    neck = plan["vertices"][plan["rings"]["neck-torso"]]
    assert np.linalg.norm(neck[:, :2] - neck[:, :2].mean(axis=0), axis=1).max() <= 0.07 + 0.008
    assert plan["neck_ring"]["kind"] == "DECISION"


def test_two_mirror_thigh_loops_and_no_bulb_at_the_crotch():
    plan = _plan()
    verts = plan["vertices"]
    left, right = verts[plan["rings"]["hip-left"]], verts[plan["rings"]["hip-right"]]
    rl = np.sort(np.round(left * np.array([-1, 1, 1]), 6), axis=0)
    rr = np.sort(np.round(right, 6), axis=0)
    assert np.allclose(rl, rr, atol=1e-6)
    gap = left[:, 0].min() - right[:, 0].max()
    assert 0.01 < gap <= 0.035
    for loop in (left, right):
        assert (np.abs(np.abs(loop[:, 0]) - gap / 2) < 1e-6).sum() >= 5
    report = BC.require_manifold_sheet(plan["triangles"], verts.shape[0], expected_loops=3)
    assert report["non_manifold_edges"] == 0
    rings = _rings(plan)
    thighs = np.vstack([left, right])
    us = (rings[:, 0, 2] - CROTCH) / (NECK_BASE - CROTCH)
    assert rings[us < 0.28][:, :, 1].min() >= thighs[:, 1].min() - 0.010
    tris = np.asarray(plan["triangles"])
    n_trunk = plan["trunk_vertices"]
    junction = tris[(tris.max(axis=1) >= n_trunk) & (tris.min(axis=1) < n_trunk)]
    a, b, c = verts[junction[:, 0]], verts[junction[:, 1]], verts[junction[:, 2]]
    assert np.linalg.norm(np.cross(b - a, c - a), axis=1).min() > 1e-7


def test_topology_is_denser_where_the_source_shows_skin():
    plan = _plan()
    rings = _rings(plan)
    z = rings[:, 0, 2]
    dz = np.diff(z)
    exposed_rows = plan["exposed"].any(axis=1)
    assert dz[exposed_rows[:-1]].max() <= 0.0125                  # 12.5 mm rings on the shown skin
    first = int(np.argmax(exposed_rows))
    assert first > 2 and dz[:first - 1].min() >= 0.015            # coarser under the trousers
    deg = np.degrees(plan["trunk_angles"])
    step = np.diff(np.concatenate([deg, [deg[0] + 360.0]]))
    front = (deg > 240) & (deg < 300)
    flank = (deg > 330) | (deg < 30)
    assert step[front].max() <= 4.0 and step[flank].min() >= 6.0
    assert len(plan["triangles"]) <= BC.TRIANGLE_SHARES["torso-back-pelvis"]
    assert plan["topology"]["rule"]


def test_the_change_is_described_and_the_colour_linear():
    module = _module()
    described = module.describe_change()
    text = " ".join(described["changed"]).lower()
    for word in ("source", "exposed", "occluded", "separat", "vest", "thigh", "groin",
                 "ribcage wall"):
        assert word in text, word
    assert described["excluded_components"] == ["upper-garments", "trousers-sash-panels",
                                                "accessories"]
    plan = _plan()
    assert np.allclose(plan["skin_colour_linear"], BC.srgb_to_linear(plan["skin_colour_srgb"]))
