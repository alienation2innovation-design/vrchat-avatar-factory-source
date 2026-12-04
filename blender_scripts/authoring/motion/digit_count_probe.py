"""MASTER_DIGIT_COUNT — count digits on an unrigged mesh, from geometry alone.

Gary's ruling, 2026-09-03: do not determine the master's digit count from a
render. Reading a digit count off a picture is the error that produced the
retracted `Ring1.R` finding — a defect named from the wrong subject. Measure it,
weight-independently and rig-independently, and report
`MASTER_DIGIT_COUNT = 4 | 5 | UNRESOLVED` with evidence.

WHY NOT THE EXISTING SEPARABILITY TABLE. `limbref_render_manifest.json` samples
cross-sections in a BAND along the hand's long axis and clusters each section.
That is a fine measure of whether digits are welded, and it answered that. It
cannot answer COUNT, for two reasons: a band can miss a digit that leaves the
hand at a different angle — precisely the thumb's situation — and a single
section's cluster count is noisy. Its one 5-cluster row is
`[274, 270, 252, 3, 1]`, where two of the five "surfaces" are three points and
one point.

WHAT THIS DOES INSTEAD. Extremity clustering on the whole hand cloud:

  1. isolate the hand by radius about a seed point (no bones, no weights);
  2. take the palm centroid as the robust centre of that cloud;
  3. keep the FAR SHELL — vertices beyond a distance quantile from the centre.
     Digit tips are the far shell of a hand whatever direction they point, so
     the thumb cannot fall outside the sample the way it can outside a band;
  4. single-link cluster the far shell in 3D at a stated link distance;
  5. drop clusters below a JUSTIFIED minimum size and report what was dropped.

DETERMINISM. Vertices are read in mesh order, clustering is a deterministic
union-find over a sorted neighbour list, and no random seed is involved. Two
runs on the same file return the same answer.

READ-ONLY. Opens a .blend and writes JSON. There is no save call in this module
and `--job` never mutates the scene.

Usage:
    blender --background --factory-startup \\
        --python blender_scripts/authoring/motion/digit_count_probe.py -- \\
        --src <blend> --out <json> [--hand L|R]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


# --------------------------------------------------------------------
# pure geometry — importable and testable without bpy
# --------------------------------------------------------------------

def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def centroid(points):
    n = len(points)
    if not n:
        return (0.0, 0.0, 0.0)
    return (sum(p[0] for p in points) / n,
            sum(p[1] for p in points) / n,
            sum(p[2] for p in points) / n)


def quantile(sorted_values, q):
    """Nearest-rank quantile. Deterministic, no interpolation."""
    if not sorted_values:
        return 0.0
    k = max(0, min(len(sorted_values) - 1,
                   int(math.ceil(q * len(sorted_values))) - 1))
    return sorted_values[k]


def single_link_clusters(points, link):
    """Union-find single-link clustering. Deterministic in input order.

    O(n^2) on purpose: the far shell is a few thousand points at most, and a
    spatial index would introduce a tie-breaking order that is harder to
    reason about than the cost it saves.
    """
    n = len(points)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    link2 = link * link
    for i in range(n):
        pi = points[i]
        for j in range(i + 1, n):
            pj = points[j]
            dx = pi[0] - pj[0]
            if dx * dx > link2:
                continue
            dy = pi[1] - pj[1]
            dz = pi[2] - pj[2]
            if dx * dx + dy * dy + dz * dz <= link2:
                union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=len, reverse=True)


def median_nn_spacing(points, sample=400):
    """Median nearest-neighbour distance — the mesh's own length scale.

    THE LINK DISTANCE MUST BE RELATIVE TO THIS, NOT ABSOLUTE, AND THE CONTROL
    PROVED IT. With a fixed 2-4 mm link the probe returned 4 on the 1,018,750
    vertex master and ZERO on the 28,353 vertex rigged build that is known to
    have four digits from its own bones. A 3 mm link is smaller than a 28k
    retopo's edge spacing, so every vertex became its own cluster. An
    instrument that returns 0 for a known-four case cannot be trusted when it
    returns 4 for an unknown one.
    """
    step = max(1, len(points) // sample)
    probe = points[::step]
    out = []
    for i, a in enumerate(probe):
        best = None
        for j, b in enumerate(points[::max(1, len(points) // 2000)]):
            if a is b:
                continue
            d = _norm(_sub(a, b))
            if d > 0 and (best is None or d < best):
                best = d
        if best is not None:
            out.append(best)
    out.sort()
    return quantile(out, 0.5) if out else 0.0


def count_digits(points, link, min_cluster, far_quantile=0.75, distal=None):
    """Cluster the DISTAL far shell of a hand cloud and count digit tips.

    THE DISTAL FILTER IS NOT OPTIONAL AND THE FIRST RUN PROVED WHY. Selecting
    "far from the hand centroid" alone keeps the wrist stump as well as the
    fingertips, because both ends of a hand are far from its middle. That run
    returned clusters `[2293, 677, 555, 466, 354, 138]`: one cluster three
    times the size of any other, which is the proximal cut, plus the digits.
    Counting it as a digit inflates the answer by exactly one.

    `distal` is a unit vector pointing from the palm toward the fingertips.
    Only points ahead of the centroid along it are kept.
    """
    c = centroid(points)
    if distal is not None:
        ahead = [p for p in points
                 if sum(a * b for a, b in zip(_sub(p, c), distal)) > 0.0]
        points_for_shell = ahead or points
    else:
        points_for_shell = points
    dists = sorted(_norm(_sub(p, c)) for p in points_for_shell)
    cut = quantile(dists, far_quantile)
    shell = [p for p in points_for_shell if _norm(_sub(p, c)) >= cut]

    clusters = single_link_clusters(shell, link)
    kept = [g for g in clusters if len(g) >= min_cluster]
    dropped = [len(g) for g in clusters if len(g) < min_cluster]
    return {
        "hand_points": len(points),
        "centroid_m": [round(v, 6) for v in c],
        "far_quantile": far_quantile,
        "distal_filter": distal is not None,
        "points_after_distal_filter": len(points_for_shell),
        "far_cut_m": round(cut, 6),
        "shell_points": len(shell),
        "link_m": link,
        "min_cluster": min_cluster,
        "clusters_kept": len(kept),
        "sizes_kept": [len(g) for g in kept],
        # Cluster centroids, so a reader can see WHETHER one of them is
        # the thumb -- offset from the row of fingers -- rather than
        # taking the count on trust. The band method missed the thumb;
        # a count that cannot show its clusters cannot prove it did not.
        "cluster_centroids_m": [
            [round(v, 5) for v in centroid([shell[i] for i in g])]
            for g in kept],
        "cluster_spread_from_row_mm": None,
        "sizes_dropped_as_specks": sorted(dropped, reverse=True)[:20],
        "n_dropped": len(dropped),
    }


# --------------------------------------------------------------------
# bpy driver
# --------------------------------------------------------------------

def _argv():
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def main() -> int:
    import bpy
    from mathutils import Vector

    args = _argv()

    def opt(name, default=None):
        return args[args.index(name) + 1] if name in args else default

    src = Path(opt("--src"))
    out = Path(opt("--out"))
    side = opt("--hand", "L")
    seed_arg = opt("--seed")

    bpy.ops.wm.open_mainfile(filepath=str(src), load_ui=False)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    subject = max(meshes, key=lambda o: len(o.data.vertices))
    mw = subject.matrix_world
    world = [mw @ v.co for v in subject.data.vertices]

    # Seed: the extreme point on the side asked for. On an A-posed figure the
    # hand is the most lateral geometry below the shoulder, and taking an
    # extreme rather than a named bone is what keeps this rig-independent.
    sign = 1.0 if side.upper() == "L" else -1.0
    if seed_arg:
        seed = Vector([float(x) for x in seed_arg.split(",")])
    else:
        seed = max(world, key=lambda p: sign * p.x)

    RADIUS = 0.14                      # same capture radius the recon used
    hand = [(p.x, p.y, p.z) for p in world
            if (p - seed).length <= RADIUS]

    # JUSTIFIED MINIMUM CLUSTER SIZE. The committed separability table shows
    # real digit sections carrying 123-231 points and its two spurious
    # "surfaces" carrying 3 and 1. Twenty is an order of magnitude below the
    # smallest real section and an order above the largest speck, so the
    # verdict does not turn on where in that gap the line is drawn. Swept
    # below so the insensitivity is in the output, not in this comment.
    # Distal axis: palm centroid -> the seed extremity, normalised. The
    # seed is the most lateral vertex, i.e. a fingertip, so this points
    # out along the digits without consulting a bone.
    hc = centroid(hand)
    d = _sub((seed.x, seed.y, seed.z), hc)
    dl = _norm(d) or 1.0
    distal = (d[0] / dl, d[1] / dl, d[2] / dl)

    spacing = median_nn_spacing(hand)
    results = {}
    # Link as a MULTIPLE of the mesh's own spacing, and min_cluster as a
    # FRACTION of the shell, so neither is tied to one mesh density.
    for mult in (2.0, 3.0, 4.0):
        link = spacing * mult
        for frac in (0.01, 0.02, 0.04):
            key = f"link{mult:g}x_min{frac:g}"
            results[key] = count_digits(
                hand, link, max(3, int(frac * len(hand) * 0.25)),
                distal=distal)

    counts = {k: v["clusters_kept"] for k, v in results.items()}
    agreed = sorted(set(counts.values()))
    verdict = str(agreed[0]) if len(agreed) == 1 else "UNRESOLVED"

    record = {
        "schema": "af-digit-count/1",
        "source": str(src),
        "subject_object": subject.name,
        "subject_vertices": len(subject.data.vertices),
        "hand_side_requested": side,
        "seed_m": [round(v, 6) for v in seed],
        "distal_axis": [round(v, 6) for v in distal],
        "capture_radius_m": RADIUS,
        "median_nn_spacing_m": round(spacing, 6),
        "MASTER_DIGIT_COUNT": verdict,
        "counts_by_parameters": counts,
        "agreement": ("every parameter combination agrees" if len(agreed) == 1
                      else f"parameters disagree across {agreed}; UNRESOLVED "
                           f"rather than a picked value"),
        "detail": results,
        "method": ("extremity clustering on the whole hand cloud. A band along "
                   "the hand axis can miss a digit that leaves at a different "
                   "angle, which is exactly the thumb's situation; the far "
                   "shell cannot."),
        "reads_no_weights": True,
        "reads_no_bones": True,
        "canon_note": ("Production Lord Zyvrax is permanently 1 opposable thumb "
                       "+ 3 fingers = 4 digits regardless of this result "
                       "(Gary's ruling 2026-09-03). A source count of 5 means "
                       "the master is not authority for digit count; it does "
                       "not move canon."),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("DIGIT_COUNT_JSON_BEGIN")
    print(json.dumps({k: record[k] for k in
                      ("MASTER_DIGIT_COUNT", "counts_by_parameters",
                       "agreement", "subject_object", "subject_vertices")},
                     indent=2))
    print("DIGIT_COUNT_JSON_END")
    print("WROTE", out)
    return 0


if __name__ == "__main__":
    try:
        import bpy  # noqa: F401
    except ImportError:
        raise SystemExit("this probe must run inside Blender")
    raise SystemExit(main())
