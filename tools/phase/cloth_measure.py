"""Exact-candidate cloth measurements from the Unity pass of that candidate: one directory holding the AFGarment garment.json and its `dump/` (AFGarment.Run -afDump), plus the same directory of the PARENT candidate for the regression guard.

    crouch_metrics(run_dir, tail_centre, pose="crouch") -> {metrics, per_pose, ...}
    regressions(after, before)                          -> list of (what, after, before) that got worse

Metrics (the numbers the recorded closure criteria name): crouch_inside_body_fraction (trousers, Unity nearest-vertex-normal inside test), crouch_banner_behind_host_fraction, tail_opening_folded_cloth_crouch_mm2 (density-normalised
fold area at the tail opening, tools/phase/opening_motion_metrics.py).  Guards: no pose's inside / behind fraction above the parent's, crouch over-2x edges and fold-overs not above 5 / 10 percent over the parent's, the 80-frame transition
banner stretch at most max(1.42, parent), and the tail opening's folded and over-2x area not above the parent's in any pose.  Pure functions of files; no avatar names (the tail centre is an argument)."""
from __future__ import annotations

import json
from pathlib import Path

from tools.phase import opening_motion_metrics as OM

TAIL_POSES = ("crouch", "sit", "lhip90", "rhip90", "lcrouch")


def _pose(g, name):
    return next(p for p in g["poses"] if p["pose"] == name)


def crouch_metrics(run_dir, tail_centre, pose="crouch", tail_radius=0.09):
    run_dir = Path(run_dir)
    g = json.loads((run_dir / "garment.json").read_text(encoding="utf-8"))
    host, piece = _pose(g, pose)["host"], _pose(g, pose)["piece"]
    tail = {}
    for p in TAIL_POSES:
        if not (run_dir / "dump" / ("%s_driven_V.f32" % p)).is_file():
            continue
        m = OM.measure(str(run_dir), list(tail_centre), tail_radius, p)
        a = m["rest_area_m2"] * 1e6
        tail[p] = {"folded_mm2": round(m["fold_area"] * a, 1), "over2x_mm2": round(m["stretch2_area"] * a, 1)}
    return {"metrics": {"crouch_inside_body_fraction": host["inside_body_fraction"], "crouch_banner_behind_host_fraction": piece["behind_host_fraction"],
                        **({"tail_opening_folded_cloth_crouch_mm2": tail[pose]["folded_mm2"]} if pose in tail else {})},
            "guards": {"crouch_over2x_edges": host["edges_over_2x"], "crouch_fold_overs": host["fold_overs"], "transition_banner_stretch_max": max((t["piece_edge_stretch_max"] for t in g.get("transition", [])), default=0.0),
                       "inside_per_pose": {p["pose"]: p["host"]["inside_body_fraction"] for p in g["poses"]}, "behind_per_pose": {p["pose"]: p["piece"]["behind_host_fraction"] for p in g["poses"]}, "tail_per_pose": tail}}


def regressions(after, before):
    a, b = after["guards"], before["guards"]
    out = []
    for key, name in (("inside_per_pose", "inside-body fraction"), ("behind_per_pose", "banner behind-host fraction")):
        for p, v in a[key].items():
            if p in b[key] and v > b[key][p] + 1e-9:
                out.append(("%s in %s" % (name, p), v, b[key][p]))
    if a["crouch_over2x_edges"] > 1.05 * b["crouch_over2x_edges"]:
        out.append(("crouch over-2x edges (more than 5 percent over the parent)", a["crouch_over2x_edges"], b["crouch_over2x_edges"]))
    if a["crouch_fold_overs"] > 1.10 * b["crouch_fold_overs"]:
        out.append(("crouch fold-overs (more than 10 percent over the parent)", a["crouch_fold_overs"], b["crouch_fold_overs"]))
    if a["transition_banner_stretch_max"] > max(1.42, b["transition_banner_stretch_max"]) + 1e-9:
        out.append(("transition banner stretch", a["transition_banner_stretch_max"], b["transition_banner_stretch_max"]))
    for p, v in a["tail_per_pose"].items():
        w = b["tail_per_pose"].get(p)
        if w and (v["folded_mm2"] > w["folded_mm2"] + 1e-6 or v["over2x_mm2"] > w["over2x_mm2"] + 1e-6):
            out.append(("tail opening in %s" % p, v, w))
    return out
