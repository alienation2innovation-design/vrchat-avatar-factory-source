"""Where every bone goes, measured off the frozen retopology.

Nothing here is a generic humanoid proportion. Each joint is a centroid
of the mesh's own vertices inside a thin band of the region that owns
it, so the skeleton lands inside the character rather than inside an
idea of a character. The regions come from the ``lb_region`` attribute
the retopology carries.

Two conventions this project has already paid to learn are respected
throughout: +X is the character's LEFT, and -Y is forward.
"""
from __future__ import annotations

import numpy as np

from blender_scripts.authoring.lb_rig import common


def masks(points, region):
    return {name: (region == code) for code, name in common.REGIONS.items()}


def band_centroid(points, mask, axis, value, half, fallback=None):
    """Centroid of the region's vertices in a thin slab."""
    sel = mask & (np.abs(points[:, axis] - value) < half)
    if sel.sum() < 6:
        sel = mask & (np.abs(points[:, axis] - value) < half * 3)
    if sel.sum() < 3:
        return fallback
    return points[sel].mean(axis=0)


def spine_curve(points, torso, neck, samples=40):
    """Centroid per horizontal slab up the trunk: the spine's own path."""
    trunk = torso | neck
    z = points[trunk][:, 2]
    lo, hi = float(z.min()), float(z.max())
    rows = []
    for i in range(samples):
        level = lo + (hi - lo) * (i + 0.5) / samples
        centre = band_centroid(points, trunk, 2, level, (hi - lo) / samples)
        if centre is not None:
            rows.append({"z": float(level),
                         "centre": [float(v) for v in centre]})
    return rows, lo, hi


def crotch_z(points, leg_left, leg_right, lo, hi, samples=60):
    """The highest slab where the two legs are still two blobs."""
    from blender_scripts.authoring.lb_retopo import anatomy

    legs = leg_left | leg_right
    best = None
    for i in range(samples):
        level = lo + (hi - lo) * (i + 0.5) / samples
        sel = legs & (np.abs(points[:, 2] - level) < (hi - lo) / samples)
        if sel.sum() < 40:
            continue
        labels, count = anatomy.grid_components(points[sel][:, :2],
                                                cell=0.012)
        blobs = []
        for lab in range(count):
            member = labels == lab
            if member.sum() >= 20:
                blobs.append(float(points[sel][member][:, 0].mean()))
        if any(b > 0.02 for b in blobs) and any(b < -0.02 for b in blobs):
            best = level if best is None else max(best, level)
    return best


def limb_chain_x(points, mask, side, lo_abs, hi_abs, fractions):
    """Sample a limb that runs along X (an arm) at given fractions."""
    span = hi_abs - lo_abs
    out = []
    for frac in fractions:
        value = (lo_abs + span * frac) * side
        centre = band_centroid(points, mask, 0, value, span * 0.06)
        out.append(None if centre is None else np.array(centre))
    return out


def limb_chain_z(points, mask, lo, hi, fractions):
    """Sample a limb that runs along Z (a leg, the neck) at fractions."""
    span = hi - lo
    out = []
    for frac in fractions:
        value = lo + span * frac
        centre = band_centroid(points, mask, 2, value, span * 0.05)
        out.append(None if centre is None else np.array(centre))
    return out


def arc_chain(points, mask, count, axis=2, descending=True, window=None):
    """Equal-length samples down a curved appendage (tail, ear).

    Parametrised by the chosen axis rather than by arc length, which is
    adequate here because both the tail and the ears are monotonic in Z
    over their whole length -- checked, not assumed: the tail spans
    z 0.07 to 0.85 without reversing.
    """
    values = points[mask][:, axis]
    lo, hi = float(values.min()), float(values.max())
    if window is not None:
        # A SHARED window, when the caller has a pair to keep symmetric.
        # The two ear regions do not span the same heights -- the right
        # one reaches 136 mm lower, because the tagger caught part of
        # the jaw with it -- so sampling each over its own range put the
        # two chains' first bones 152 mm apart before symmetrisation.
        lo, hi = float(window[0]), float(window[1])
    levels = np.linspace(hi, lo, count) if descending else \
        np.linspace(lo, hi, count)
    half = (hi - lo) / (count * 1.2)
    chain = []
    for level in levels:
        centre = band_centroid(points, mask, axis, float(level), half)
        if centre is not None:
            chain.append(np.array(centre))
    return chain, lo, hi


def _contours_at(points, triangles, origin, axis):
    """Closed contours of a plane cut, WITH their cut-edge membership.

    The retopology milestone already proved this is the only reliable
    way to count this hand's digits: a vertex-blob count said the master
    had one finger and the retopology had eight, because a grid coarse
    enough to bridge the master's 2-3 mm webbing is also coarse enough
    to find gaps inside a single sparse finger. Cutting the surface has
    no such freedom, and here it also hands back WHICH vertices belong
    to which tube, which is what a bone needs.
    """
    signed = (points - np.asarray(origin)) @ np.asarray(axis)
    st = signed[triangles]
    positive = st > 0.0
    count = positive.sum(axis=1)
    crossed = np.nonzero((count == 1) | (count == 2))[0]
    if not len(crossed):
        return []

    parent = {}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    edges_of = ((0, 1), (1, 2), (2, 0))
    for index in crossed:
        tri = triangles[index]
        keys = []
        for i, j in edges_of:
            if positive[index, i] != positive[index, j]:
                a, b = int(tri[i]), int(tri[j])
                key = (a, b) if a < b else (b, a)
                parent.setdefault(key, key)
                keys.append(key)
        for key in keys[1:]:
            union(keys[0], key)

    groups = {}
    for key in parent:
        groups.setdefault(find(key), []).append(key)
    return [sorted({v for edge in members for v in edge})
            for members in groups.values()]


def digits(points, hand_mask, triangles, edges, wrist_point, *,
           min_contour_verts=6, lo_frac=0.45, hi_frac=0.95, steps=34):
    """Find the hand's digits by cutting it, then growing each tube.

    Deliberately does NOT assume five. The approved master resolves into
    four digits at best and Gary has accepted that as
    character-faithful, so this reports what the surface contains.

    The plane sweep finds the height at which the most separate tubes
    exist. Each tube's cut edges seed a flood fill that is allowed to
    travel DISTALLY ONLY, so the webbing below the cut -- which is what
    merges the digits -- can never leak one digit into another.
    """
    hand_index = np.nonzero(hand_mask)[0]
    hand = points[hand_index]
    if len(hand) < 40:
        return [], {"measured": False, "why": "hand region too small"}

    centred = hand - hand.mean(axis=0)
    _, _, vectors = np.linalg.svd(centred, full_matrices=False)
    axis = vectors[0]
    if np.dot(hand.mean(axis=0) - wrist_point, axis) < 0:
        axis = -axis
    projection = (points - wrist_point) @ axis
    lo = float(projection[hand_index].min())
    hi = float(projection[hand_index].max())

    keep = hand_mask[triangles].all(axis=1)
    hand_triangles = triangles[keep]
    if not len(hand_triangles):
        return [], {"measured": False, "why": "no hand triangles"}

    sweep, best = [], None
    for frac in np.linspace(lo_frac, hi_frac, steps):
        origin = wrist_point + axis * (lo + (hi - lo) * float(frac))
        contours = [c for c in _contours_at(points, hand_triangles,
                                            origin, axis)
                    if len(c) >= min_contour_verts]
        sweep.append({"frac": round(float(frac), 4),
                      "contours": len(contours), "_contours": contours})

    # Take the highest count that PERSISTS over at least two adjacent
    # cuts, and use the middle cut of that run. Taking the single
    # maximum picks up transients: the right hand shows one isolated cut
    # with five tubes between runs of three and four, which is a sliver
    # of surface and not a fifth finger.
    counts = [row["contours"] for row in sweep]
    best = None
    for level in range(max(counts), 1, -1):
        runs, start = [], None
        for index, value in enumerate(counts + [-1]):
            if value >= level and start is None:
                start = index
            elif value < level and start is not None:
                runs.append((start, index - 1))
                start = None
        runs = [r for r in runs if r[1] - r[0] >= 1]
        if runs:
            first, last = max(runs, key=lambda r: r[1] - r[0])
            middle = (first + last) // 2
            best = (float(sweep[middle]["frac"]), sweep[middle]["_contours"])
            break
    for row in sweep:
        row.pop("_contours", None)

    if best is None or len(best[1]) < 2:
        return [], {"measured": False, "why": "no persistent tube run",
                    "sweep": sweep}

    cut_projection = lo + (hi - lo) * best[0]
    neighbours = {}
    for a, b in edges:
        if hand_mask[a] and hand_mask[b]:
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)

    found = []
    for contour in best[1]:
        seeds = [v for v in contour if hand_mask[v]]
        if not seeds:
            continue
        seen = set(seeds)
        stack = list(seeds)
        while stack:
            current = stack.pop()
            for other in neighbours.get(current, ()):
                if other in seen:
                    continue
                if projection[other] < cut_projection - 0.0015:
                    continue          # never travel back into the palm
                seen.add(other)
                stack.append(other)
        members = np.array(sorted(seen))
        if len(members) < min_contour_verts:
            continue
        member_points = points[members]
        member_projection = projection[members]
        base = points[np.array(seeds)].mean(axis=0)
        tip_slab = member_points[member_projection >
                                 member_projection.max() - 0.004]
        tip = tip_slab.mean(axis=0) if len(tip_slab) else \
            member_points[member_projection.argmax()]
        direction = tip - base
        length = float(np.linalg.norm(direction))
        found.append({
            "base": base,
            "tip_on_axis": tip,
            "tip": member_points[member_projection.argmax()],
            "direction": (direction / length if length > 1e-6
                          else axis.copy()),
            "length_m": length,
            "vertices": int(len(members)),
            "flood_fill_ok": length >= 0.020,
        })

    # A tube whose flood fill came back short is a SEGMENTATION failure,
    # not a missing finger: the cut proves the tube is there. Its base is
    # trustworthy -- it is a contour centroid -- so the base is kept and
    # the length and direction are borrowed from the digits that did
    # resolve. Dropping it instead is what made the two hands disagree
    # three and five, on a character whose hands are mirror images.
    healthy = [d for d in found if d["flood_fill_ok"]]
    if healthy:
        median_length = float(np.median([d["length_m"] for d in healthy]))
        mean_direction = np.mean([d["direction"] for d in healthy], axis=0)
        mean_direction /= max(np.linalg.norm(mean_direction), 1e-9)
        for digit in found:
            if digit["flood_fill_ok"]:
                continue
            digit["direction"] = mean_direction
            digit["length_m"] = median_length
            digit["tip_on_axis"] = digit["base"] + mean_direction * \
                median_length
            digit["substituted"] = True

    found.sort(key=lambda d: -d["length_m"])
    return found[:5], {
        "tubes_substituted": sum(1 for d in found
                                 if d.get("substituted")),
        "measured": True,
        "hand_axis": [round(float(v), 4) for v in axis],
        "cut_fraction": round(best[0], 4),
        "tubes_at_cut": len(best[1]),
        "digits_kept": len(found[:5]),
        "sweep": sweep,
        "method": "plane-cut contours, then a distal-only flood fill "
                  "from each contour's own cut edges",
    }


def name_digits(found, side):
    """Order digits and give them Unity finger slots.

    The thumb is identified geometrically: on any hand it is the digit
    whose base sits furthest from the line the other bases lie along.
    The rest are ordered across the hand from the thumb outward and
    mapped Index, Middle, Little.

    LITTLE, not Ring, for the outermost of three. Unity leaves one of
    the two empty either way; leaving Ring empty keeps the OUTERMOST
    digit named as the outermost digit, which is what a rigger reading
    the hierarchy expects, and VRChat's gesture muscles drive whatever
    is mapped.
    """
    if len(found) < 2:
        return [], {"named": False, "why": "fewer than two digits"}

    bases = np.array([d["base"] for d in found])
    centre = bases.mean(axis=0)
    spread = bases - centre
    _, _, vectors = np.linalg.svd(spread, full_matrices=False)
    across = vectors[0]
    residual = np.linalg.norm(
        spread - np.outer(spread @ across, across), axis=1)

    thumb_index = int(np.argmax(residual))
    rest = [i for i in range(len(found)) if i != thumb_index]
    thumb_base = bases[thumb_index]
    rest.sort(key=lambda i: float(np.linalg.norm(bases[i] - thumb_base)))

    slots = ["Index", "Middle", "Little"]
    mapping = [(thumb_index, "Thumb")]
    for position, i in enumerate(rest[:3]):
        mapping.append((i, slots[min(position, len(slots) - 1)]))

    named = []
    for i, slot in mapping:
        row = dict(found[i])
        row["slot"] = slot
        row["off_axis_mm"] = round(float(residual[i]) * 1000, 3)
        named.append(row)
    return named, {
        "named": True,
        "side": side,
        "thumb_off_axis_mm": round(float(residual[thumb_index]) * 1000, 3),
        "off_axis_mm": [round(float(v) * 1000, 3) for v in residual],
        "unmapped_unity_slot": "Ring",
        "why_ring_is_empty": "this hand has three non-thumb digits and "
                             "Unity has four slots for them; leaving Ring "
                             "empty keeps the outermost digit named "
                             "Little, which is what it anatomically is",
    }
