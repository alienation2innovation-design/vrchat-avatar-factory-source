"""AF-RC1 SYNTHETIC ABLATIONS — known single-region defects.

Each ablation reproduces, deliberately and in isolation, one class of
failure a head architecture was actually rejected for. They are the
control group: because exactly one region was touched and by exactly
how much, an attribution can be scored as right or wrong rather than
merely plausible.

They are applied to a BUILT avatar's vertices, not to a head builder's
parameters, so the same defect can be injected into any architecture —
including the 1.x heads, whose parameters have no counterpart in
2.0.0.

WHAT EACH ONE STANDS FOR

  NO_CHIN       the chin recedes. Rejected on 1.1.0 as "no chin", and
                invisible to a front silhouette, which is exactly why
                the depth family exists.
  PIG_MUZZLE    the muzzle and whisker pads broaden and flatten. The
                "blunt pig/bat creature" verdict.
  TINY_EYES     the apertures shrink toward slits. The "slit eyes"
                verdict.
  WRONG_EARS    the ears lose their height and become blocky. The
                "blocky ears" verdict on LB-2R1 A/B/C.
  BIG_CRANIUM   the rear skull swells. The "bulbous rear capsule"
                verdict on 1.0.0.
  NECK_STEP     the jaw drops against the weld band, reproducing the
                "cylindrical neck transition" complaint.

Every ablation is a pure deterministic function of the input
vertices — no randomness, no dependence on iteration order.
"""

from __future__ import annotations

import numpy as np

from factory.rc1.contracts import RC1Error, Region, region_for_head_vertex

ABLATIONS_VERSION = "rc1-ablations-0.1.0"


class AblationError(RC1Error):
    """An ablation could not be applied to this avatar."""


def region_indices(avatar: dict) -> dict:
    """Vertex indices grouped by AF-RC1 region."""
    grouped: dict = {}
    for index, name in enumerate(avatar["regions"]):
        region = region_for_head_vertex(name)
        if region is not None:
            grouped.setdefault(region, []).append(index)
    if not grouped:
        raise AblationError("this avatar carries no head vertices")
    return grouped


def _scale_about_centroid(verts, indices, factors):
    centre = verts[indices].mean(axis=0)
    verts[indices] = centre + (verts[indices] - centre) * np.asarray(
        factors, dtype=np.float64)


def _no_chin(verts, groups, strength):
    """Pull the chin backward (+y is backward; the head faces -y)."""
    verts[groups[Region.CHIN], 1] += 0.022 * strength


def _pig_muzzle(verts, groups, strength):
    idx = groups[Region.MUZZLE] + groups[Region.WHISKER_PADS]
    _scale_about_centroid(verts, idx,
                          (1.0 + 0.55 * strength,
                           1.0 - 0.45 * strength,
                           1.0 + 0.35 * strength))


def _tiny_eyes(verts, groups, strength):
    """Shrink each eye about ITS OWN centre, so the apertures close
    without the two eyes sliding toward the midline."""
    factor = 1.0 - 0.65 * strength
    for side in (+1, -1):
        idx = [i for i in groups[Region.EYES]
               if (verts[i][0] > 0) == (side > 0)]
        if len(idx) > 4:
            _scale_about_centroid(verts, idx, (factor,) * 3)


def _wrong_ears(verts, groups, strength):
    _scale_about_centroid(verts, groups[Region.EARS],
                          (1.0, 1.0, 1.0 - 0.58 * strength))


def _big_cranium(verts, groups, strength):
    idx = groups[Region.CRANIUM]
    _scale_about_centroid(verts, idx,
                          (1.0, 1.0 + 0.55 * strength, 1.0))
    verts[idx, 1] += 0.030 * strength


def _neck_step(verts, groups, strength):
    verts[groups[Region.JAW], 2] -= 0.012 * strength


#: name -> (the region that MUST be blamed, the mutation, what it
#: reproduces)
ABLATIONS = {
    "NO_CHIN": (Region.CHIN, _no_chin,
                "the 'no chin' verdict on feline-head-1.1.0"),
    "PIG_MUZZLE": (Region.WHISKER_PADS, _pig_muzzle,
                   "the 'blunt pig/bat creature' verdict"),
    "TINY_EYES": (Region.EYES, _tiny_eyes,
                  "the 'slit eyes' verdict"),
    "WRONG_EARS": (Region.EARS, _wrong_ears,
                   "the 'blocky ears' verdict on LB-2R1 A/B/C"),
    "BIG_CRANIUM": (Region.CRANIUM, _big_cranium,
                    "the 'bulbous rear capsule' verdict on 1.0.0"),
    "NECK_STEP": (Region.JAW, _neck_step,
                  "the 'cylindrical neck transition' complaint"),
}

#: Regions that are anatomically contiguous with the blamed one and
#: may legitimately share its error. Attribution to a NEIGHBOUR is
#: reported honestly rather than counted as a clean hit.
NEIGHBOURS = {
    "NO_CHIN": {Region.MOUTH, Region.JAW},
    "PIG_MUZZLE": {Region.MUZZLE, Region.MOUTH, Region.NOSE},
    "TINY_EYES": {Region.BROW},
    "WRONG_EARS": set(),
    "BIG_CRANIUM": {Region.BROW},
    "NECK_STEP": {Region.CHIN, Region.NECK},
}


def apply_ablation(avatar: dict, name: str, *, strength: float = 1.0
                   ) -> np.ndarray:
    """Return a NEW vertex array with one region deliberately wrong.

    The avatar is not modified: an ablation is a control specimen, and
    mutating the champion to make one would be exactly the canonical
    contamination AF-RC1 is forbidden to cause.
    """
    if name not in ABLATIONS:
        raise AblationError(
            f"unknown ablation {name!r}; known: {sorted(ABLATIONS)}")
    if not 0.0 < strength <= 4.0:
        raise AblationError(
            f"ablation strength {strength!r} must be in (0, 4]")
    _region, mutate, _why = ABLATIONS[name]
    verts = np.array(avatar["verts"], dtype=np.float64)
    groups = region_indices(avatar)
    mutate(verts, groups, float(strength))
    return verts


def expected_region(name: str) -> Region:
    return ABLATIONS[name][0]


def describes(name: str) -> str:
    return ABLATIONS[name][2]
