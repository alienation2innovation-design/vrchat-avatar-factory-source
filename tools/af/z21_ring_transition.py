"""A ring-local weight-transition correction, host-side and disposable.

WHAT IS BEING REPAIRED. `4fc19ad` measured the defect: across the whole
hand the thumb-chain weight is flat edge to edge (median and p90 of
|delta| are both exactly 0.0000), while inside the little+thumb band it
STEPS 0.3903 across a single edge -- a ring at thumb 0.1858 adjoining a
ring at 0.5761 with no intermediate ring. `cap_out` scales a chain's mass
proportionally, so it preserves the ratio between two adjacent rings and
can never close a step. That is why middle-cap moved nothing, little-cap
made it worse, and thumb-cap past the optimum made it worse.

THE EDITABLE SET IS DERIVED, NOT LISTED. It is every vertex of a triangle
whose vertices carry two or more distinct non-palm digits -- "two digits
meet here", a topological fact -- intersected with the EXISTING
protections: strictly below the 0.35 digit cut, and never a pad vertex.
No collision vertex id appears anywhere in this module. On this hand the
rule yields 22 Left / 29 Right editable vertices, and it protects the
entire 0.4681 ring, which therefore acts as a fixed boundary anchor
rather than as something to be moved.

THE OPERATION. Jacobi Laplacian smoothing of the per-vertex weight vector
over the editable set only, every non-editable neighbour held fixed as a
Dirichlet anchor, then clamped non-negative and renormalized. Nothing
outside the editable set is written. No bone, geometry, topology, shape
key, pose or trajectory is touched, and no vertex is relabelled.

WHAT WOULD MAKE IT A LIE. A smoother weight field is not a repair. The
only thing that counts is the measured crossing set, so every variant is
scored with the same instruments as the refuted controls, cleared and
introduced crossings are never netted against each other, and a
`--no-change` control must reproduce the baseline bit for bit.

Usage:
    python -m tools.af.z21_ring_transition --field
    python -m tools.af.z21_ring_transition --score
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib

from factory.motion import lbs
from factory.motion import pinchfeasibility as pf
from factory.motion import topology

from tools.af.z21_collar_override import _load, CUT, PINCH_CEILING_MM
from tools.af.z21_cap_extend import cap_out_digits, _side_inputs
from tools.af.z21_little_control import BASELINE, measure, _weight_delta

#: (strength, iterations) pairs. A short ladder, not a search.
LADDER = ((0.5, 1), (0.5, 4), (1.0, 1), (1.0, 4), (1.0, 12))


def adjacency(subject):
    """Edge neighbours, from the recorded faces."""
    neighbours = collections.defaultdict(set)
    for triangle in topology.triangulate(subject["faces"]):
        a, b, c = triangle[0]
        for u, v in ((a, b), (b, c), (a, c)):
            neighbours[u].add(v)
            neighbours[v].add(u)
    return neighbours


def editable_vertices(subject, hops=0):
    """Derived from topology and the EXISTING protections. No id list.

    A vertex is editable when it belongs to a triangle carrying two or
    more distinct non-palm digits, sits strictly below the 0.35 digit
    cut, and is not a pad vertex. `hops` optionally grows the set along
    mesh edges under the same protections; it is not `ring_k` and does
    not touch the collar.
    """
    regions = subject["vertex_region"]
    fractions = {int(v): float(f)
                 for v, f in subject["vertex_fraction"].items()}
    pads = set(subject["thumb_pad_vertices"]) | set(
        subject["index_pad_vertices"])

    def permitted(vertex):
        return (vertex in fractions and fractions[vertex] < CUT
                and vertex not in pads)

    seam = set()
    for triangle in topology.triangulate(subject["faces"]):
        digits = {pf._DIGIT.get(regions.get(v)) for v in triangle[0]}
        if len(digits - {"palm"}) >= 2:
            seam.update(triangle[0])
    editable = {v for v in seam if permitted(v)}
    if hops:
        neighbours = adjacency(subject)
        frontier = set(editable)
        for _ in range(hops):
            grown = set()
            for vertex in frontier:
                grown |= {u for u in neighbours[vertex] if permitted(u)}
            grown -= editable
            editable |= grown
            frontier = grown
    return editable


def smooth(weights, editable, neighbours, strength, iterations):
    """Jacobi Laplacian smoothing of the weight vectors, anchors fixed."""
    current = {v: dict(row) for v, row in weights.items()}
    for _ in range(iterations):
        updated = {}
        for vertex in editable:
            row = current.get(vertex, {})
            ring = [current.get(u, {}) for u in neighbours[vertex]
                    if u in current]
            if not ring:
                continue
            bones = set(row)
            for other in ring:
                bones |= set(other)
            blended = {}
            for bone in bones:
                mean = sum(other.get(bone, 0.0) for other in ring) / len(ring)
                blended[bone] = ((1.0 - strength) * row.get(bone, 0.0)
                                 + strength * mean)
            blended = {b: w for b, w in blended.items() if w > 0.0}
            total = sum(blended.values())
            if total <= 0.0:
                continue
            # Renormalize only when it is actually needed. A recorded row
            # whose sum is already 1.0 must come back bit for bit, or the
            # no-change control cannot tell a real edit from float noise.
            if abs(total - 1.0) > 1e-12:
                blended = {b: w / total for b, w in blended.items()}
            updated[vertex] = blended
        current.update(updated)
    return current


def check_protections(before, after, editable):
    """Every promise this operation made, asserted rather than described."""
    problems = []
    for vertex, row in after.items():
        if vertex not in editable:
            old = before.get(vertex, {})
            if set(old) != set(row) or any(
                    abs(row[b] - old.get(b, 0.0)) > 1e-12 for b in row):
                problems.append("non-editable vertex {0} changed".format(
                    vertex))
        if any(w < 0.0 for w in row.values()):
            problems.append("negative weight at {0}".format(vertex))
        total = sum(row.values())
        if row and abs(total - 1.0) > 1e-9:
            problems.append("vertex {0} sums to {1!r}".format(vertex, total))
    return problems


def band_step(subject, weights, side):
    """The worst thumb-weight step across an edge inside the seam band."""
    regions = subject["vertex_region"]
    bones = {"{0}{1}".format(side, b) for b in lbs.CHAIN_BONES["Thumb"]}

    def mass(vertex):
        return sum(weights.get(vertex, {}).get(b, 0.0) for b in bones)

    band = set()
    for triangle in topology.triangulate(subject["faces"]):
        digits = {pf._DIGIT.get(regions.get(v)) for v in triangle[0]}
        if digits == {"little", "thumb"}:
            band.update(triangle[0])
    worst = 0.0
    for triangle in topology.triangulate(subject["faces"]):
        a, b, c = triangle[0]
        for u, v in ((a, b), (b, c), (a, c)):
            if u in band and v in band:
                worst = max(worst, abs(mass(u) - mass(v)))
    return worst



def adjacent_ring(subject, editable, neighbours):
    """The complete CLOSED RING immediately adjacent to the editable set.

    Derived, never listed. Candidates are the protected (at/above the
    0.35 cut, non-pad) vertices that share a mesh edge with the editable
    set. They are grouped by digit fraction, and a group qualifies only
    if every member has exactly TWO neighbours inside the group -- the
    definition of a closed loop. A group that is a partial arc, a fan or
    a stray vertex is refused rather than silently edited.

    This function does NOT decide that the ring may be edited. It only
    says which vertices form it; the exception is granted by the caller
    and recorded explicitly.
    """
    fractions = {int(v): float(f)
                 for v, f in subject["vertex_fraction"].items()}
    pads = set(subject["thumb_pad_vertices"]) | set(
        subject["index_pad_vertices"])
    candidates = {v for e in editable for v in neighbours[e]} - set(editable)
    protected = [v for v in candidates
                 if v not in pads and v in fractions
                 and fractions[v] >= CUT]
    groups = collections.defaultdict(set)
    for vertex in protected:
        groups[round(fractions[vertex], 4)].add(vertex)
    rings = []
    for fraction, members in groups.items():
        if len(members) < 3:
            continue
        if all(len([u for u in neighbours[v] if u in members]) == 2
               for v in members):
            rings.append((fraction, members))
    if len(rings) != 1:
        raise ValueError(
            "expected exactly one adjacent closed ring, found {0}: {1}"
            .format(len(rings), [(f, sorted(m)) for f, m in rings]))
    return rings[0]


def exception_report(before, after, ring):
    """Every vertex the exception actually edited, and by how much.

    The formerly protected vertices are NEVER reported as unchanged.
    """
    rows = []
    for vertex in sorted(ring):
        old = before.get(vertex, {})
        new = after.get(vertex, {})
        bones = set(old) | set(new)
        delta = max((abs(new.get(b, 0.0) - old.get(b, 0.0))
                     for b in bones), default=0.0)
        rows.append({
            "vertex": vertex,
            "max_weight_delta": delta,
            "before": {k: v for k, v in old.items() if v > 0},
            "after": {k: v for k, v in new.items() if v > 0},
        })
    return rows


def _prepare(loaded, side, hops):
    subject, chains, joints, base, allowance = _side_inputs(loaded, side)
    p0, _ = cap_out_digits(base, subject, side, chains, BASELINE[side])
    editable = editable_vertices(subject, hops)
    return subject, chains, joints, allowance, p0, editable, adjacency(subject)


def run_field(loaded, sides, ladder, hops, out):
    """Weight-space only: does the step actually close, and legally?"""
    report = {}
    for side in sides:
        subject, chains, joints, allowance, p0, editable, nbrs = _prepare(
            loaded, side, hops)
        base_step = band_step(subject, p0, side)
        print("=== {0}  editable {1} vertices (hops={2})  baseline band "
              "step {3:.4f}".format(side, len(editable), hops, base_step))
        rows = []
        control = smooth(p0, editable, nbrs, 0.0, 1)
        identical = not check_protections(p0, control, editable) and all(
            control[v] == p0[v] for v in p0)
        print("   NO-CHANGE CONTROL reproduces baseline bit for bit: {0}"
              .format(identical))
        if not identical:
            raise AssertionError("the no-change control is not a control")
        for strength, iterations in ladder:
            w = smooth(p0, editable, nbrs, strength, iterations)
            problems = check_protections(p0, w, editable)
            touched, worst, _ = _weight_delta(p0, w)
            step = band_step(subject, w, side)
            print("   s={0:<4g} n={1:<3d} band step {2:.4f} -> {3:.4f}"
                  "   v={4:<4d} max dw={5:.4f}  protections={6}".format(
                      strength, iterations, base_step, step, touched, worst,
                      "OK" if not problems else problems[:2]))
            rows.append({"strength": strength, "iterations": iterations,
                         "band_step_before": base_step,
                         "band_step_after": step,
                         "vertices_changed": touched,
                         "max_weight_delta": worst,
                         "protection_problems": problems})
        report[side] = {"editable_count": len(editable),
                        "editable_vertices": sorted(editable),
                        "hops": hops, "variants": rows}
        print()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8",
                       newline=chr(10))
    return report


def run_score(loaded, sides, ladder, hops, out):
    """The only thing that counts: the measured crossing set."""
    report = {}
    for side in sides:
        subject, chains, joints, allowance, p0, editable, nbrs = _prepare(
            loaded, side, hops)
        base = measure(subject, joints, p0, allowance, side)
        base_residual = sum(1 for r in base["forbidden"].values()
                            if r["thumb_present"])
        base_nothumb = sum(1 for r in base["forbidden"].values()
                           if not r["thumb_present"])
        print("=== {0}  BASELINE  physical={1} forbidden={2} "
              "thumb-involved={3} non-thumb={4} above_cut={5} "
              "gap={6:.4f} mm".format(
                  side, len(base["physical"]), len(base["forbidden"]),
                  base_residual, base_nothumb,
                  base["totals"][pf.FORBIDDEN_ABOVE_CUT], base["min_gap_mm"]))
        rows = []
        for strength, iterations in ladder:
            w = smooth(p0, editable, nbrs, strength, iterations)
            problems = check_protections(p0, w, editable)
            if problems:
                raise AssertionError(problems[:3])
            m = measure(subject, joints, w, allowance, side)
            residual = {k: v for k, v in m["forbidden"].items()
                        if v["thumb_present"]}
            nothumb = {k: v for k, v in m["forbidden"].items()
                       if not v["thumb_present"]}
            cleared = set(base["physical"]) - set(m["physical"])
            introduced = set(m["physical"]) - set(base["physical"])
            f_introduced = set(m["forbidden"]) - set(base["forbidden"])
            touched, worst, deltas = _weight_delta(p0, w)
            ok = (not residual
                  and m["totals"][pf.FORBIDDEN_ABOVE_CUT] == 0
                  and m["min_gap_mm"] <= PINCH_CEILING_MM)
            print("   s={0:<4g} n={1:<3d} thumb-involved={2:4d} (was {3})"
                  "  non-thumb={4:3d}  physical {5}->{6}"
                  "  cleared={7:3d} introduced={8:3d}  above_cut={9:3d}"
                  "  gap={10:.4f}  v={11}  {12}".format(
                      strength, iterations, len(residual), base_residual,
                      len(nothumb), len(base["physical"]),
                      len(m["physical"]), len(cleared), len(introduced),
                      m["totals"][pf.FORBIDDEN_ABOVE_CUT], m["min_gap_mm"],
                      touched, "C4 MET" if ok else ""))
            rows.append({
                "strength": strength, "iterations": iterations,
                "thumb_involved": len(residual),
                "non_thumb": len(nothumb),
                "physical_count": len(m["physical"]),
                "physical_cleared": len(cleared),
                "physical_introduced": len(introduced),
                "forbidden_introduced": len(f_introduced),
                "above_cut": m["totals"][pf.FORBIDDEN_ABOVE_CUT],
                "min_pad_gap_mm": m["min_gap_mm"],
                "vertices_changed": touched,
                "max_weight_delta": worst,
                "c4_met": ok,
                "weight_changes": deltas,
            })
        report[side] = {
            "baseline": {
                "strengths": BASELINE[side],
                "physical_count": len(base["physical"]),
                "thumb_involved": base_residual,
                "non_thumb": base_nothumb,
                "above_cut": base["totals"][pf.FORBIDDEN_ABOVE_CUT],
                "min_pad_gap_mm": base["min_gap_mm"]},
            "editable_count": len(editable),
            "editable_vertices": sorted(editable),
            "hops": hops,
            "variants": rows}
        print()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8",
                       newline=chr(10))
    return report



#: The per-hand correction this lane proposes. Per-hand because the two
#: collars were derived independently and have never shared an optimum.
PROPOSED = {"Left": {"hops": 2, "strength": 1.0, "iterations": 32},
            "Right": {"hops": 3, "strength": 1.0, "iterations": 32}}


def run_evidence(loaded, sides, out):
    """Matched before/after posed evidence, host-side and labelled.

    Per FRAME, on the same recorded trajectory: the thumb-involved
    forbidden crossings before and after. This is a DIAGNOSTIC PLOT from
    the host re-skinner. It is not a Blender render and must never be
    presented as one.
    """
    series, summary = {}, {}
    for side in sides:
        spec = PROPOSED[side]
        subject, chains, joints, allowance, p0, editable, nbrs = _prepare(
            loaded, side, spec["hops"])
        after = smooth(p0, editable, nbrs, spec["strength"],
                       spec["iterations"])
        problems = check_protections(p0, after, editable)
        if problems:
            raise AssertionError(problems[:3])
        rows = []
        for label, weights in (("before", p0), ("after", after)):
            m = measure(subject, joints, weights, allowance, side)
            per_frame = collections.Counter()
            for (pair, frac), row in m["forbidden"].items():
                if row["thumb_present"]:
                    per_frame[round(frac, 6)] += 1
            rows.append((label, m, per_frame))
        frames = sorted({round(float(f["frac"]), 6)
                         for f in subject["frames"]})
        series[side] = {
            "frames": frames,
            "before": [rows[0][2].get(f, 0) for f in frames],
            "after": [rows[1][2].get(f, 0) for f in frames],
        }
        summary[side] = {
            "spec": spec,
            "editable_count": len(editable),
            "before": {"thumb_involved": sum(series[side]["before"]),
                       "physical": len(rows[0][1]["physical"]),
                       "above_cut": rows[0][1]["totals"][
                           pf.FORBIDDEN_ABOVE_CUT],
                       "min_pad_gap_mm": rows[0][1]["min_gap_mm"]},
            "after": {"thumb_involved": sum(series[side]["after"]),
                      "physical": len(rows[1][1]["physical"]),
                      "above_cut": rows[1][1]["totals"][
                          pf.FORBIDDEN_ABOVE_CUT],
                      "min_pad_gap_mm": rows[1][1]["min_gap_mm"]},
        }
        print("=== {0}  hops={1} s={2} n={3}  editable {4}".format(
            side, spec["hops"], spec["strength"], spec["iterations"],
            len(editable)))
        for name in ("before", "after"):
            row = summary[side][name]
            print("   {0:<6s} thumb-involved={1:4d}  physical={2:5d}"
                  "  above_cut={3}  pad_gap={4:.4f} mm".format(
                      name, row["thumb_involved"], row["physical"],
                      row["above_cut"], row["min_pad_gap_mm"]))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "series": series},
                                  indent=2), encoding="utf-8",
                       newline=chr(10))
        _svg(out.with_suffix(".svg"), series, summary)
        print("wrote {0} and {1}".format(out.name, out.with_suffix(".svg").name))
    return summary


def _svg(path, series, summary):
    """A plain matched before/after chart. No library, no dependency."""
    W, H, pad = 900, 300, 46
    panels = []
    top = 14
    for index, side in enumerate(sorted(series)):
        data = series[side]
        peak = max(max(data["before"]), max(data["after"]), 1)
        x0 = pad + index * (W // 2)
        w = (W // 2) - pad - 20
        h = H - 2 * pad
        def pt(values):
            n = max(len(values) - 1, 1)
            return " ".join("{0:.1f},{1:.1f}".format(
                x0 + w * i / n, top + h - h * v / peak)
                for i, v in enumerate(values))
        panels.append(
            '<text x="{0}" y="{1}" font-size="13" font-family="sans-serif"'
            ' font-weight="bold">{2}  thumb-involved forbidden crossings'
            ' per frame</text>'.format(x0, top - 2, side))
        panels.append('<rect x="{0}" y="{1}" width="{2}" height="{3}"'
                      ' fill="none" stroke="#bbb"/>'.format(x0, top, w, h))
        panels.append('<polyline points="{0}" fill="none" stroke="#c0392b"'
                      ' stroke-width="2"/>'.format(pt(data["before"])))
        panels.append('<polyline points="{0}" fill="none" stroke="#1e8449"'
                      ' stroke-width="2"/>'.format(pt(data["after"])))
        panels.append(
            '<text x="{0}" y="{1}" font-size="11" font-family="sans-serif"'
            ' fill="#c0392b">before {2}</text>'.format(
                x0 + 6, top + 16, summary[side]["before"]["thumb_involved"]))
        panels.append(
            '<text x="{0}" y="{1}" font-size="11" font-family="sans-serif"'
            ' fill="#1e8449">after {2}</text>'.format(
                x0 + 6, top + 32, summary[side]["after"]["thumb_involved"]))
        panels.append(
            '<text x="{0}" y="{1}" font-size="10" font-family="sans-serif"'
            ' fill="#555">frame fraction 0 -> 1   (peak {2})</text>'.format(
                x0, top + h + 16, peak))
    note = ('HOST-SIDE DIAGNOSTIC from the falsified re-skinner. '
            'NOT a Blender render. Candidate .blend unchanged.')
    body = "".join(panels)
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="{0}" height="{1}"'
           ' viewBox="0 0 {0} {1}"><rect width="100%" height="100%"'
           ' fill="white"/>{2}<text x="{3}" y="{4}" font-size="10"'
           ' font-family="sans-serif" fill="#777">{5}</text></svg>').format(
               W, H, body, pad, H - 8, note)
    path.write_text(svg, encoding="utf-8", newline=chr(10))



def run_exception(loaded, sides, ladder, out):
    """The DECLARED experimental exception: one adjacent ring may move.

    The production protection predicate is unchanged and is still the
    thing that runs; it is simply called with the widened set, and every
    formerly protected vertex it now permits is reported by name and by
    weight delta in `experimental_exception`. Nothing here is presented
    as satisfying the original edit scope.
    """
    report = {}
    for side in sides:
        spec = PROPOSED[side]
        subject, chains, joints, allowance, p0, editable, nbrs = _prepare(
            loaded, side, spec["hops"])
        fraction, ring = adjacent_ring(subject, editable, nbrs)
        widened = set(editable) | set(ring)
        control = measure(subject, joints, p0, allowance, side)
        base_res = sum(1 for r in control["forbidden"].values()
                       if r["thumb_present"])
        # the existing best profile, as the control to beat
        held = smooth(p0, editable, nbrs, spec["strength"],
                      spec["iterations"])
        held_m = measure(subject, joints, held, allowance, side)
        held_res = sum(1 for r in held_m["forbidden"].values()
                       if r["thumb_present"])
        print("=== {0}  EXCEPTION: adjacent closed ring at fraction {1} "
              "({2} vertices) added to {3} editable -> {4}".format(
                  side, fraction, len(ring), len(editable), len(widened)))
        print("   control: baseline {0}, current best profile {1}".format(
            base_res, held_res))
        rows = []
        for strength, iterations in ladder:
            w = smooth(p0, widened, nbrs, strength, iterations)
            problems = check_protections(p0, w, widened)
            if problems:
                raise AssertionError(problems[:3])
            m = measure(subject, joints, w, allowance, side)
            residual = {k: v for k, v in m["forbidden"].items()
                        if v["thumb_present"]}
            nothumb = {k: v for k, v in m["forbidden"].items()
                       if not v["thumb_present"]}
            cleared = set(control["physical"]) - set(m["physical"])
            surviving = set(control["physical"]) & set(m["physical"])
            introduced = set(m["physical"]) - set(control["physical"])
            f_introduced = set(m["forbidden"]) - set(control["forbidden"])
            touched, worst, deltas = _weight_delta(p0, w)
            ok = (not residual
                  and m["totals"][pf.FORBIDDEN_ABOVE_CUT] == 0
                  and m["min_gap_mm"] <= PINCH_CEILING_MM)
            print("   s={0:<4g} n={1:<3d} thumb-involved={2:4d} (best without "
                  "exception {3})  non-thumb={4:3d}  physical {5}->{6}"
                  "  cleared={7:3d} surviving={8:5d} introduced={9:3d}"
                  "  above_cut={10:3d}  gap={11:.4f}  v={12}  {13}".format(
                      strength, iterations, len(residual), held_res,
                      len(nothumb), len(control["physical"]),
                      len(m["physical"]), len(cleared), len(surviving),
                      len(introduced),
                      m["totals"][pf.FORBIDDEN_ABOVE_CUT], m["min_gap_mm"],
                      touched, "C4 MET (with exception)" if ok else ""))
            rows.append({
                "strength": strength, "iterations": iterations,
                "thumb_involved": len(residual),
                "non_thumb": len(nothumb),
                "physical_count": len(m["physical"]),
                "physical_cleared": len(cleared),
                "physical_surviving": len(surviving),
                "physical_introduced": len(introduced),
                "forbidden_introduced": len(f_introduced),
                "forbidden_introduced_detail": [
                    {"pair": list(k[0]), "frame": k[1],
                     "digit": m["forbidden"][k]["digit"],
                     "thumb_present": m["forbidden"][k]["thumb_present"],
                     "vertices": m["forbidden"][k]["vertices"]}
                    for k in sorted(f_introduced,
                                    key=lambda k: (str(k[0]), k[1]))],
                "above_cut": m["totals"][pf.FORBIDDEN_ABOVE_CUT],
                "min_pad_gap_mm": m["min_gap_mm"],
                "vertices_changed": touched,
                "max_weight_delta": worst,
                "c4_met_with_exception": ok,
                "experimental_exception": {
                    "declared": True,
                    "why": ("these vertices are ABOVE the 0.35 digit cut "
                            "and are edited only under the bounded "
                            "experimental amendment; the global cut and "
                            "every classification rule are unchanged"),
                    "ring_fraction": fraction,
                    "ring_vertices": sorted(ring),
                    "edits": exception_report(p0, w, ring),
                },
            })
        report[side] = {
            "control_baseline_thumb_involved": base_res,
            "control_best_profile_thumb_involved": held_res,
            "spec": spec,
            "editable_count": len(editable),
            "ring_fraction": fraction,
            "ring_vertices": sorted(ring),
            "widened_count": len(widened),
            "variants": rows,
        }
        print()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8",
                       newline=chr(10))
    return report



def freeze(loaded, sides, out):
    """Write the two proposed overrides as EXACT reproducible controls.

    Only the vertices that actually change are recorded, with their
    before and after rows at full precision, plus a digest over the
    resulting weight field. A later run that does not reproduce the
    digest has drifted, and `test_z21_ring_transition` says so rather
    than letting a "the same profile" claim stand on a filename.
    """
    report = {}
    for side in sides:
        spec = PROPOSED[side]
        subject, chains, joints, allowance, p0, editable, nbrs = _prepare(
            loaded, side, spec["hops"])
        after = smooth(p0, editable, nbrs, spec["strength"],
                       spec["iterations"])
        problems = check_protections(p0, after, editable)
        if problems:
            raise AssertionError(problems[:3])
        changed = []
        for vertex in sorted(after):
            old, new = p0.get(vertex, {}), after[vertex]
            bones = set(old) | set(new)
            if all(abs(new.get(b, 0.0) - old.get(b, 0.0)) <= 1e-12
                   for b in bones):
                continue
            changed.append({
                "vertex": vertex,
                "before": {b: repr(old[b]) for b in sorted(old)},
                "after": {b: repr(new[b]) for b in sorted(new)},
            })
        m = measure(subject, joints, after, allowance, side)
        residual = sum(1 for r in m["forbidden"].values()
                       if r["thumb_present"])
        nothumb = sum(1 for r in m["forbidden"].values()
                      if not r["thumb_present"])
        report[side] = {
            "cap_baseline": BASELINE[side],
            "transition": spec,
            "changed_vertex_count": len(changed),
            "weight_digest": weight_digest(after),
            "measured": {
                "thumb_involved": residual,
                "non_thumb": nothumb,
                "physical": len(m["physical"]),
                "above_cut": m["totals"][pf.FORBIDDEN_ABOVE_CUT],
                "min_pad_gap_mm": m["min_gap_mm"],
            },
            "changed": changed,
        }
        print("=== {0}  cap {1} + transition {2}".format(
            side, BASELINE[side], spec))
        print("   {0} vertices changed   weight_digest {1}".format(
            len(changed), report[side]["weight_digest"][:16]))
        print("   thumb-involved={0}  non-thumb={1}  above_cut={2}"
              "  pad_gap={3:.4f} mm".format(
                  residual, nothumb, m["totals"][pf.FORBIDDEN_ABOVE_CUT],
                  m["min_gap_mm"]))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True),
                       encoding="utf-8", newline=chr(10))
    return report


def weight_digest(weights):
    """A digest over the whole weight field, at full float precision."""
    parts = []
    for vertex in sorted(weights):
        row = weights[vertex]
        parts.append("{0}:{1}".format(vertex, ",".join(
            "{0}={1!r}".format(b, row[b]) for b in sorted(row))))
    return hashlib.sha256(chr(10).join(parts).encode("utf-8")).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="z21-ring-transition")
    parser.add_argument("--field", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--evidence", action="store_true")
    parser.add_argument("--exception-ring", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--cap-middle", type=float, default=None,
                        help="override the cap_out middle strength "
                             "of the baseline profile")
    parser.add_argument("--hops", type=int, default=0)
    parser.add_argument("--strength", type=float, action="append")
    parser.add_argument("--iterations", type=int, action="append")
    parser.add_argument("--side", choices=("Left", "Right"), action="append")
    parser.add_argument("--json", type=pathlib.Path)
    args = parser.parse_args(argv)
    if not (args.field or args.score or args.evidence
            or args.exception_ring or args.freeze):
        parser.error("choose --field, --score, --evidence or "
                     "--exception-ring")
    sides = args.side or ["Left", "Right"]
    if args.strength and args.iterations:
        ladder = [(s, n) for s in args.strength for n in args.iterations]
    else:
        ladder = list(LADDER)
    loaded = _load()
    if args.cap_middle is not None:
        for _side in BASELINE:
            BASELINE[_side] = dict(BASELINE[_side])
            BASELINE[_side]['Middle'] = args.cap_middle
    if args.field:
        run_field(loaded, sides, ladder, args.hops, args.json)
    if args.score:
        run_score(loaded, sides, ladder, args.hops, args.json)
    if args.evidence:
        run_evidence(loaded, sides, args.json)
    if args.exception_ring:
        run_exception(loaded, sides, ladder, args.json)
    if args.freeze:
        freeze(loaded, sides, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
