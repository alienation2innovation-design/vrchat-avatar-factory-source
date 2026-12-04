"""Builders for the census documents `limbfacts` reads.

Two kinds, and each says which it is:

  * MEASURED: `census_report()` wraps real `sections.Census` objects cut
    from the analytic tubes in `limb_meshes.py`, and `replay_report()`
    ratios posed censuses against a rest one exactly the way
    `unity_pose_replay --census` does (`sections.ratios`, per segment).
  * RECORDED: `recorded_census()` writes a census straight from a table
    of per-station numbers, for replaying the figures a document
    recorded on a real candidate without the mesh that produced them.
    The numbers in such a fixture are the document's, not a
    measurement made here.
"""
from __future__ import annotations

import math

import numpy as np

from factory.limbs import frames, sections

SEGMENTS = ("upper_arm", "forearm", "hand")
SIDES = ("Left", "Right")


# --------------------------------------------------------------------------
# measured: real censuses of analytic tubes
# --------------------------------------------------------------------------

def segment_frame(segment: str, side: str, length: float = 200.0,
                  origin=(0.0, 0.0, 0.0)) -> frames.SegmentFrame:
    o = np.asarray(origin, dtype=np.float64)
    return frames.from_landmarks(segment, side, o, o + [0.0, 0.0, length],
                                 section_minor_axis=[1.0, 0.0, 0.0])


def census_report(censuses: dict, units: str = "mm", stations=None) -> dict:
    """`{side: {segment: Census}}` -> an `af-limb-section-census/1` dict."""
    return {"schema": "af-limb-section-census/1", "units": units,
            "stations": list(stations or ()),
            "inputs": {"blend": {"path": "x.blend", "sha256": "0" * 64}},
            "censuses": {side: {seg: c.to_json() for seg, c in segs.items()}
                         for side, segs in censuses.items()},
            "refused": {}}


def replay_report(rest: dict, poses: dict) -> dict:
    """`rest` and each pose are `{side: {segment: Census}}`; the ratios
    are formed as the driver forms them."""
    def block(cz, r0):
        out = {}
        for side, segs in cz.items():
            secs = {}
            for seg, c in segs.items():
                row = {"census": c.to_json()}
                base = (r0.get(side) or {}).get(seg)
                if base is not None:
                    try:
                        row["ratios_vs_rest"] = [r.to_json() for r in sections.ratios(c, base)]
                    except sections.SectionError as e:
                        row["ratios_vs_rest"] = {"comparable": False, "why": str(e)}
                secs[seg] = row
            out[side] = {"sections": secs}
        return out
    report = {"schema": "af-unity-pose-replay/1", "poses": {}, "refusals": []}
    report["poses"]["rest"] = {"sides": block(rest, rest)}
    for label, cz in poses.items():
        report["poses"][label] = {"sides": block(cz, rest)}
    return report


# --------------------------------------------------------------------------
# recorded: censuses written from tables of numbers
# --------------------------------------------------------------------------

def _measure(area: float, depth: float, width: float | None = None) -> dict:
    width = depth if width is None else width
    eq_r = math.sqrt(area / math.pi)
    per = 2.0 * math.pi * eq_r * 1.01
    return {"crossings": 64, "width": width, "depth": depth, "area": area,
            "perimeter": per, "aspect": width / depth, "eq_radius": eq_r,
            "isoperimetric": per / (2.0 * math.pi * eq_r),
            "pca_semi_major": width / 2.0, "pca_semi_minor": depth / 2.0,
            "pca_aspect": width / depth, "pca_orientation_deg": 0.0,
            "centroid_offset": 0.0, "centroid": [0.0, 0.0, 0.0]}


def recorded_census(segment: str, side: str, stations, rows, units: str = "mm") -> dict:
    """One segment's census from `rows`: per station `(area, depth)` or
    None for an INVALID station. Returns the `Census.to_json()` shape."""
    fr = segment_frame(segment, side).to_json()
    out = []
    for f, row in zip(stations, rows):
        if row is None:
            out.append({"fraction": f, "status": sections.INVALID,
                        "reasons": [sections.MULTIPLE_ENCLOSING_RINGS], "detail": {},
                        "rings_found": 2, "open_chains": 0, "enclosing_rings": 2,
                        "coplanar_faces": 0, "measure": None})
        else:
            area, depth = row
            out.append({"fraction": f, "status": sections.VALID, "reasons": [],
                        "detail": {}, "rings_found": 1, "open_chains": 0,
                        "enclosing_rings": 1, "coplanar_faces": 0,
                        "measure": _measure(float(area), float(depth))})
    return {"segment": segment, "side": side, "units": units, "frame": fr,
            "stations": out,
            "valid_stations": sum(1 for s in out if s["status"] == sections.VALID),
            "total_stations": len(out)}


def recorded_report(table: dict, stations, units: str = "mm") -> dict:
    """`{side: {segment: rows}}` -> an `af-limb-section-census/1` dict."""
    return {"schema": "af-limb-section-census/1", "units": units,
            "stations": list(stations), "inputs": {},
            "censuses": {side: {seg: recorded_census(seg, side, stations, rows, units)
                                for seg, rows in segs.items()}
                         for side, segs in table.items()},
            "refused": {}}


def recorded_replay(rest_table: dict, pose_tables: dict, stations) -> dict:
    """Recorded rest and posed tables -> a replay dict with `ratios_vs_rest`
    formed by `sections.ratios`, so an INVALID station is `comparable:
    false` exactly as the driver writes it."""
    def to_census(table):
        return {side: {seg: sections.Census.from_json(
                            recorded_census(seg, side, stations, rows))
                       for seg, rows in segs.items()}
                for side, segs in table.items()}
    return replay_report(to_census(rest_table),
                         {label: to_census(t) for label, t in pose_tables.items()})


def scaled(rows, ratios, depth_ratios=None):
    """Rows for a candidate whose per-station (area, depth) are the base
    rows times the recorded ratios; a None ratio marks INVALID."""
    out = []
    for i, (row, r) in enumerate(zip(rows, ratios)):
        if row is None or r is None:
            out.append(None)
            continue
        area, depth = row
        dr = r if depth_ratios is None else depth_ratios[i]
        if dr is None:
            out.append(None)
            continue
        out.append((area * r, depth * dr))
    return out
