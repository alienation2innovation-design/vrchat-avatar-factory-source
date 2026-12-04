"""Gates of the functional-eye AUTHORING iteration (pure functions returning problem lists + metrics).

Every bound is declared in contracts/eye/relay-eye-author-frozen-v6.json with an independent basis BEFORE the real run; `THRESHOLDS` here are the
code defaults the frozen file must equal (the tool asserts it).  Nothing here relaxes a bound of an earlier lane.
"""
from __future__ import annotations

import numpy as np

from factory.dcc import relay_blink_frames as BF
from factory.dcc.relay_eye_params import Tracked
from factory.qa import eye_rim as RIM
from factory.qa import eye_topology as QT

THRESHOLDS = Tracked("thresholds", dict(
    lid_clearance_bound_mm=0.3,          # lid / socket vertices stay at least this far outside the eyeball surface at every frame
    seam_gap_mm=RIM.CLOSED_SEAM_GAP_M * 1000.0,           # 0.2 mm: the two rims at 100 % (existing check_closed_seam bound)
    seam_corrugation=RIM.CLOSED_SEAM_CORRUGATION,         # 0.15: third difference / segment length (existing bound)
    lid_lid_slack_mm=0.2,                # upper lid never goes below the lower lid by more than this (per column)
    area_ratio_min=0.02,                 # triangle area at any frame / neutral area (collapse)
    area_ratio_max=60.0,                 # (stretch; a transition ring is stretched, never torn)
    normal_dot_min=0.0,                  # oriented normal at any frame . neutral normal (inversion)
    min_neutral_area_mm2=1.0e-3,         # triangles below this neutral area are degenerate in the reviewed interface and are not judged
    void_pixels_max=0,
    fidelity_p99_delta_e=25.0,           # CIELAB dE76 through the opening, neutral front view (the budget-bake bound of frozen v5)
    fidelity_median_delta_e=5.0,
    band_membership_min=1.0,
    texture_unchanged_delta_e=0.5,
    closed_eye_visible_pixels_max=0,     # at Blink 100 no pixel of the closed eye shows the eyeball / socket (checked from 6 view directions)
    closed_rim_bad_pixels_max=0,         # ... and no pixel of the closed lids shows painted eyeball colour (iris blue / sclera white)
    seam_min_step_mm=0.01,               # consecutive margin vertices keep at least this distance at every frame (no duplicated seam targets)
    seam_backstep_mm=0.0,                # the margin vertices advance along the eye axis in the same order at every frame (no crossing)
))


# ---------------------------------------------------------------- inventory

def check_eyeball_inventory(eye_nodes, interior_triangles, sides=("left", "right")):
    """Exactly ONE eyeball per side, none duplicated; no face-body triangle left inside any eyeball (old eye shells are gone)."""
    problems = []
    for side in sides:
        n = [s for _, s in eye_nodes].count(side)
        if n != 1:
            problems.append("eyeball: %d eyeball objects for the %s side (must be exactly 1)" % (n, side))
    if len(set(name for name, _ in eye_nodes)) != len(eye_nodes):
        problems.append("eyeball: duplicate eyeball object names")
    for side, k in interior_triangles.items():
        if k:
            problems.append("eyeball: %d face-body triangles (an old eye shell) lie inside the %s eyeball" % (k, side))
    return problems


def check_void(counts, label):
    """No pixel of the front camera fan through the opening sees background or a back face."""
    bad = int(counts.get("background", 0) + counts.get("back_face", 0))
    return (["void: %s: %d of %d rays through the opening hit background (%d) or a back face (%d)"
             % (label, bad, counts.get("total", 0), counts.get("background", 0), counts.get("back_face", 0))] if bad > THRESHOLDS["void_pixels_max"] else [])


# ---------------------------------------------------------------- static regions

def check_static_exact(displacement_m, label):
    """Vertices that must not move: displacement is EXACTLY zero at every frame."""
    d = np.asarray(displacement_m, float)
    n = int((d != 0).sum()) if d.size else 0
    return (["static: %s: %d vertices move (max %.4f mm)" % (label, n, float(np.abs(d).max()) * 1000)] if n else [])


def check_exterior_identical(rest_new, rest_reference, ring_mask):
    """The rest (Basis) positions of every reviewed-interface vertex OUTSIDE the declared ring are bit-identical to the reviewed mesh."""
    a = np.asarray(rest_new)
    b = np.asarray(rest_reference)
    if a.shape != b.shape:
        return ["exterior: vertex count differs from the reviewed interface (%d vs %d)" % (len(a), len(b))]
    outside = ~np.asarray(ring_mask, bool)
    bad = int((a[outside] != b[outside]).any(1).sum())
    return (["exterior: %d vertices outside the transition ring differ from the reviewed interface mesh" % bad] if bad else [])


def check_band_membership(fraction_all_weight_one, max_texture_delta_e):
    problems = []
    if fraction_all_weight_one < THRESHOLDS["band_membership_min"]:
        problems.append("band: only %.4f of the black band area belongs to the moving lid with weight 1 (must be 1.0)" % fraction_all_weight_one)
    if max_texture_delta_e > THRESHOLDS["texture_unchanged_delta_e"]:
        problems.append("band: the band texture changed after the cut (dE %.2f > %.2f)" % (max_texture_delta_e, THRESHOLDS["texture_unchanged_delta_e"]))
    return problems


# ---------------------------------------------------------------- clearances

def check_clearance(min_clearance_mm_by_frame, label, bound_mm=None):
    bound = THRESHOLDS["lid_clearance_bound_mm"] if bound_mm is None else bound_mm
    bad = [(k, v) for k, v in min_clearance_mm_by_frame.items() if v < bound]
    return (["clearance: %s: %d of %d frames closer than %.2f mm to the eyeball (worst %.3f mm at %s)"
             % (label, len(bad), len(min_clearance_mm_by_frame), bound, min(v for _, v in bad), min(bad, key=lambda z: z[1])[0])] if bad else [])


def check_lid_lid(slack_mm_by_frame):
    """slack = (upper-lid lowest phi) - (lower-lid highest phi), as arc length: negative means the lids cross."""
    bad = [(k, v) for k, v in slack_mm_by_frame.items() if v < -THRESHOLDS["lid_lid_slack_mm"]]
    return (["lid-lid: the upper lid crosses the lower lid by up to %.3f mm (frame %s)" % (-min(v for _, v in bad), min(bad, key=lambda z: z[1])[0])] if bad else [])


# ---------------------------------------------------------------- closure

def check_margin_order(chains_by_frame, label):
    """The margin vertices of one lid (ordered canthus to canthus along the eye axis in the NEUTRAL pose) keep their order through every frame: the
    coordinate along the eye axis never goes backwards (no crossing) and consecutive vertices never coincide (no duplicated seam targets).
    chains_by_frame: {frame: (n, 3) positions in the eye frame (axis, up, out) in metres}."""
    problems = []
    frames = sorted(chains_by_frame.items())
    neutral_step = np.diff(np.asarray(frames[0][1], float)[:, 0]) * 1000.0            # a rounded canthus turns back along the axis already at rest: only NEW reversals count
    for t, V in frames:
        V = np.asarray(V, float)
        step = np.diff(V[:, 0]) * 1000.0
        back = int(((step < -THRESHOLDS["seam_backstep_mm"] - 1e-9) & (neutral_step >= -1e-9)).sum())
        dup = int((np.linalg.norm(np.diff(V, axis=0), axis=1) * 1000.0 < THRESHOLDS["seam_min_step_mm"]).sum())
        if back:
            problems.append("%s: margin order: %d vertices step backwards along the eye axis at frame %.4g (worst %.3f mm)" % (label, back, t, -float(step[(neutral_step >= -1e-9)].min())))
        if dup:
            problems.append("%s: margin order: %d consecutive margin vertices closer than %.3f mm (duplicated targets) at frame %.4g" % (label, dup, THRESHOLDS["seam_min_step_mm"], t))
    return problems


def check_seam(upper33, lower33, label):
    """Full closure of ONE side (each side independently): the two rims at 100 % form one smooth shared seam (existing check_closed_seam)."""
    return ["%s: %s" % (label, p) for p in RIM.check_closed_seam(upper33, lower33, gap_tol=THRESHOLDS["seam_gap_mm"] / 1000.0,
                                                                   corrugation_tol=THRESHOLDS["seam_corrugation"])]


def check_no_collapse(area_ratio, normal_dot, neutral_area_mm2):
    """No triangle collapses or inverts at any frame (degenerate neutral triangles of the reviewed interface are not judged)."""
    ar = np.asarray(area_ratio, float)
    nd = np.asarray(normal_dot, float)
    ok = np.asarray(neutral_area_mm2, float) >= THRESHOLDS["min_neutral_area_mm2"]
    problems = []
    n_c = int(((ar < THRESHOLDS["area_ratio_min"]) & ok).sum())
    n_s = int(((ar > THRESHOLDS["area_ratio_max"]) & ok).sum())
    n_i = int(((nd < THRESHOLDS["normal_dot_min"]) & ok).sum())
    if n_c:
        problems.append("triangles: %d collapse (area ratio < %.2f; min %.4f)" % (n_c, THRESHOLDS["area_ratio_min"], float(ar[ok].min())))
    if n_s:
        problems.append("triangles: %d stretch beyond %.0fx (max %.1f)" % (n_s, THRESHOLDS["area_ratio_max"], float(ar[ok].max())))
    if n_i:
        problems.append("triangles: %d invert (oriented normal dot < %.2f; min %.3f)" % (n_i, THRESHOLDS["normal_dot_min"], float(nd[ok].min())))
    return problems


# ---------------------------------------------------------------- appearance / contract

def check_fidelity(delta_e):
    d = np.asarray(delta_e, float)
    if not d.size:
        return ["fidelity: no pixel compared"]
    problems = []
    if np.percentile(d, 99) > THRESHOLDS["fidelity_p99_delta_e"]:
        problems.append("fidelity: p99 dE %.1f > %.1f through the opening" % (float(np.percentile(d, 99)), THRESHOLDS["fidelity_p99_delta_e"]))
    if np.median(d) > THRESHOLDS["fidelity_median_delta_e"]:
        problems.append("fidelity: median dE %.1f > %.1f through the opening" % (float(np.median(d)), THRESHOLDS["fidelity_median_delta_e"]))
    return problems


def check_blink_names(target_names):
    names = tuple(target_names)
    return ([] if names == tuple(BF.NAMES) else ["blink contract: shape keys %s differ from the contract names / order %s" % (list(names), list(BF.NAMES))])


def check_closed_eye(counts, label):
    """counts: {view: dict(visible=pixels showing eyeball / collar / shell, bad_colour=lid pixels near the seam showing iris blue or sclera white)}"""
    problems = []
    for view, c in sorted(counts.items()):
        if c["visible"] > THRESHOLDS["closed_eye_visible_pixels_max"]:
            problems.append("closed eye: %s: %d pixels of the closed eye show the eyeball / socket from the %s view" % (label, c["visible"], view))
        if c["bad_colour"] > THRESHOLDS["closed_rim_bad_pixels_max"]:
            problems.append("closed eye: %s: %d pixels of the closed lids near the seam show painted eyeball colour from the %s view" % (label, c["bad_colour"], view))
    return problems


# ---------------------------------------------------------------- per-eye status is derived from EVERYTHING that concerns the eye

def attribute_global_problems(global_problems, evaluated_sides, triangle_problems_by_side):
    """Which global problems concern which evaluated side.  A triangle problem belongs to the side whose region produced it (triangle_problems_by_side); every other global
    problem (exterior identity, static vertices, eyeball inventory) concerns every evaluated side.  Returns {side: [problem, ...]}.  A global problem that no side owns
    cannot exist: unattributed triangle problems are given to every evaluated side (610ff75a reported 2 inverted triangles beside a PASS right eye)."""
    tri_all = set()
    for lst in triangle_problems_by_side.values():
        tri_all |= set(lst)
    out = {s: [] for s in evaluated_sides}
    for p in global_problems:
        if p in tri_all:
            for s in evaluated_sides:
                if p in triangle_problems_by_side.get(s, []):
                    out[s].append(p)
        else:
            for s in evaluated_sides:
                out[s].append(p)
    return out


def derive_eye_status(side, evaluated_sides, side_problems, global_problems, triangle_problems_by_side=None, coverage_problems=()):
    """PASS only when the side has no problem of its own, none of the global problems is attributable to it AND the frozen contract covers every output-affecting parameter
    (a value read from a code default concerns every evaluated eye).  A side that was not evaluated is NOT_EVALUATED."""
    if side not in evaluated_sides:
        return "NOT_EVALUATED"
    att = attribute_global_problems(global_problems, evaluated_sides, triangle_problems_by_side or {})
    return "PASS" if not side_problems and not att[side] and not coverage_problems else "FAIL"


def derive_run_status(side_statuses, evaluated_sides, global_problems, coverage_problems=()):
    """The run is PASS only when every evaluated side is PASS, no global problem exists and the frozen coverage is complete."""
    return "PASS" if (evaluated_sides and all(side_statuses.get(s) == "PASS" for s in evaluated_sides) and not global_problems and not coverage_problems) else "FAIL"


# ------------------------------------------------------------------- typed result (a run that did not evaluate every side is a REGION_ONLY diagnostic, never avatar readiness)

RESULT_KINDS = ("PASS", "FAIL", "FOCUSED_DIAGNOSTIC_PASS", "FOCUSED_DIAGNOSTIC_FAIL")


def derive_result_kind(run_status, evaluated_sides, all_sides=("left", "right")):
    """`run_status` is derive_run_status()'s verdict.  A run that did not evaluate EVERY side is FOCUSED_DIAGNOSTIC_<status>: one eye's success says nothing about the avatar."""
    if run_status not in ("PASS", "FAIL"):
        raise ValueError("run status must be PASS or FAIL, not %r" % (run_status,))
    if set(all_sides) <= set(evaluated_sides):
        return run_status
    return "FOCUSED_DIAGNOSTIC_" + run_status


def is_focused(result_kind):
    return str(result_kind).startswith("FOCUSED_DIAGNOSTIC_")


def overall_line(result_kind):
    """The CLI's final line.  Never `OVERALL PASS` for a focused kind."""
    if result_kind not in RESULT_KINDS:
        raise ValueError("unknown result kind %r" % (result_kind,))
    if is_focused(result_kind):
        verdict = result_kind[len("FOCUSED_DIAGNOSTIC_"):]
        return "OVERALL %s (REGION_ONLY: selected side(s) only, focused diagnostic - not a face, not certifiable, not avatar readiness)" % ("FOCUSED DIAGNOSTIC " + verdict)
    return "OVERALL %s" % result_kind


def is_avatar_readiness(result_kind):
    """True only for a full run's PASS."""
    return result_kind == "PASS"
