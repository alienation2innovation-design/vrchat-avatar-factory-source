"""Independent hand regions and the reclassification-proof weight metric.

Gary, 2026-09-29: palm weighting can be legitimate, but changing dominant
weights must not redefine ownership so the checker hides a defect. These
tests pin the three pieces that make that true:

  * `hr2_regions.build` reads mesh + bone landmarks and NO weights;
  * `hr2_score.score` measures the gate's rule over FROZEN owners, so a
    palm-dominance move cannot hide leakage (negative fixture);
  * `hr2_plan` repairs by region: leakage removed in a finger, sharing KEPT
    in a web, nothing declared owned by the palm to clear a checker.

Pure numpy; no Blender.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from blender_scripts.authoring.hand import hr2_plan, hr2_regions, hr2_score

FINGERS = ("Index", "Middle", "Ring", "Little")
CENTRES = {"Index": -30.0, "Middle": -10.0, "Ring": 10.0, "Little": 30.0}


X0 = 500.0   # the hands sit far out from the body, as in the real rig


def _bone(sgn, head, tail):
    """x is given relative to the wrist column; `sgn` carries the side."""
    def lift(p):
        return np.array([sgn * (X0 + p[0]), p[1], p[2]], float)
    return {"head": lift(head), "tail": lift(tail)}


def _bones():
    bones = {}
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        bones[f"{side}Hand"] = _bone(sgn, (-70, 0, 0), (-30, 0, 0))
        for d in FINGERS:
            y = CENTRES[d]
            bones[f"{side}{d}Proximal"] = _bone(sgn, (10, y, 0), (30, y, 0))
            bones[f"{side}{d}Distal"] = _bone(sgn, (40, y, 0), (60, y, 0))
        bones[f"{side}ThumbProximal"] = _bone(sgn, (-20, -60, 0),
                                              (-10, -70, 0))
        bones[f"{side}ThumbDistal"] = _bone(sgn, (0, -80, 0), (15, -90, 0))
    return bones


def _mesh():
    """Left hand only (+x): a palm slab (x <= 0) and four separate fingers
    (x > 0, |y - centre| <= 6). Right-hand vertices are absent."""
    pts, index = [], {}
    for xi in range(-60, 61, 4):
        for yi in range(-50, 51, 4):
            in_finger = xi > 0 and any(abs(yi - c) <= 6
                                       for c in CENTRES.values())
            if xi <= 0 or in_finger:
                index[(xi, yi)] = len(pts)
                pts.append((X0 + float(xi), float(yi), 0.0))
    edges = []
    for (xi, yi), i in index.items():
        for dx, dy in ((4, 0), (0, 4)):
            j = index.get((xi + dx, yi + dy))
            if j is not None:
                edges.append((i, j))
    return np.array(pts), np.array(edges), index


def test_regions_use_only_geometry_and_landmarks():
    params = set(inspect.signature(hr2_regions.build).parameters)
    assert params == {"co", "edges", "bones"}
    assert "weight" not in inspect.getsource(hr2_regions.build).lower()


def test_regions_separate_finger_web_and_palm():
    co, edges, index = _mesh()
    built = hr2_regions.build(co, edges, _bones())
    region = built["region"]
    tip = index[(56, 10)]
    palm = index[(-40, -2)]
    assert region[tip] == "FINGER:Left:Ring"
    assert region[palm].startswith("PALM:Left")
    # the crotch between two fingers is measured on the mesh: the last
    # bisector crossing before the air gap opens up (x ~ 0)
    crotch = built["crotches"]["Left:Ring+Little"]
    assert X0 - 6.0 <= crotch["point_mm"][0] <= X0 + 6.0
    kinds = {r.split(":")[0] for r in region if r}
    assert {"FINGER", "PALM"} <= kinds


def _score(weights, region, owner):
    return hr2_score.score(weights, region, owner)


def test_palm_reclassification_does_not_hide_leakage():
    """NEGATIVE FIXTURE (record_not_live category, weights form): a Ring
    finger vertex leaks 0.06 of Little. The hr1b 'palm' move made the palm
    bone dominant with the leak untouched: the gate's dominance rule then
    reports 0 while the leak is still there. The frozen-owner metric and the
    region metric must both still see it."""
    region = {7: "FINGER:Left:Ring"}
    owner = {7: ("Left", "Ring")}
    leaking = {7: {"LeftRingProximal": 0.55, "LeftHand": 0.39,
                   "LeftLittleProximal": 0.06}}
    hidden = {7: {"LeftRingProximal": 0.46, "LeftHand": 0.48,
                  "LeftLittleProximal": 0.06}}
    before, after = _score(leaking, region, owner), _score(hidden, region,
                                                          owner)
    assert before["gate_style_dominance"] == pytest.approx(0.06)
    assert after["gate_style_dominance"] == 0.0            # the gate is fooled
    assert after["fixed_owner_cross"]["max"] == pytest.approx(0.06)
    assert after["finger_leak"]["leaking"] == 1            # ... these are not


def test_repair_removes_finger_leak_and_keeps_web_sharing():
    raw_finger = {"LeftRingProximal": 0.55, "LeftHand": 0.39,
                  "LeftLittleProximal": 0.06}
    new, note = hr2_plan.plan_vertex(raw_finger, "FINGER:Left:Ring",
                                     "LeftHand")
    assert "LeftLittleProximal" not in new
    assert sum(new.values()) == pytest.approx(sum(raw_finger.values()))
    raw_web = {"LeftRingProximal": 0.35, "LeftLittleProximal": 0.30,
               "LeftHand": 0.35}
    assert hr2_plan.plan_vertex(raw_web, "WEB:Left:Ring+Little",
                                "LeftHand") is None       # sharing is legal
    raw_bad_web = dict(raw_web, LeftMiddleProximal=0.08)
    new, _ = hr2_plan.plan_vertex(raw_bad_web, "WEB:Left:Ring+Little",
                                  "LeftHand")
    assert "LeftMiddleProximal" not in new
    assert new["LeftLittleProximal"] > 0.30      # renormalised, not zeroed


def test_leak_mode_never_touches_palm_and_webpalm_never_touches_fingers():
    raw = {"LeftIndexProximal": 0.6, "LeftHand": 0.4}
    assert hr2_plan.plan_vertex(raw, "PALM:Left", "LeftHand") is None
    assert hr2_plan.plan_web_palm(
        {"LeftRingProximal": 0.6, "LeftHand": 0.4},
        "FINGER:Left:Ring", "LeftHand") is None
    new, _ = hr2_plan.plan_web_palm(
        {"LeftRingProximal": 0.4, "LeftLittleProximal": 0.3,
         "LeftHand": 0.3}, "WEB:Left:Ring+Little", "LeftHand")
    assert max(new, key=new.get) == "LeftHand"
    assert sum(new.values()) == pytest.approx(1.0)


def test_hop_to_boundary_counts_edges_from_the_region_edge():
    region = np.array(["A", "A", "A", "A", "B"], dtype=object)
    edges = np.array([(0, 1), (1, 2), (2, 3), (3, 4)])
    hop = hr2_regions.hop_to_boundary(region, edges)
    assert hop[3] == 1 and hop[2] == 2 and hop[1] == 3 and hop[0] == 4
    assert hop[4] == 1


def test_fade_keeps_boundary_blend_and_removes_interior_leak():
    raw = {"LeftRingProximal": 0.55, "LeftHand": 0.30,
           "LeftLittleProximal": 0.15}
    assert hr2_plan.plan_vertex(raw, "FINGER:Left:Ring", "LeftHand",
                                hop=1) is None            # boundary: blend ok
    new2, _ = hr2_plan.plan_vertex(raw, "FINGER:Left:Ring", "LeftHand", hop=2)
    assert new2["LeftLittleProximal"] == pytest.approx(
        0.15 * hr2_plan.FADE[2] / (1 - 0.15 + 0.15 * hr2_plan.FADE[2]),
        rel=1e-6)
    new3, _ = hr2_plan.plan_vertex(raw, "FINGER:Left:Ring", "LeftHand", hop=3)
    assert "LeftLittleProximal" not in new3
    assert sum(new3.values()) == pytest.approx(1.0)
    moved, note = hr2_plan.plan_vertex(raw, "FINGER:Left:Ring", "LeftHand",
                                       to_palm=True)
    assert moved["LeftRingProximal"] == pytest.approx(0.55)   # own digit kept
    assert moved["LeftHand"] == pytest.approx(0.45)           # palm took it
