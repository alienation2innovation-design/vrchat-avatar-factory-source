"""c007 rev 5, section 1: diagnose the G2 break after M2.  Host-side and read-only: no construction, no Blender.

D1  Where are the faces with dihedral > 60 deg in the M2 plan (row role, column, distance from the hem cut)?
D2  Which vertices does X2 sample for the garment zone, which did the Z1 smoother touch, and what is the high-pass RMS
    of each set?
D3  Every frozen gate evaluated in diagnostic mode (the verdict still stops at the first red).

The M2 pipeline is reproduced exactly as `tools/c007_morning_plan.py` runs it, and the same pipeline is run once more
with the raw (unsmoothed) offset so the two can be compared row for row.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_compat, c5_derive as D, c5_torso
from tools import c007_morning_plan as M
from tools import c007_rev4c_plan as R
from tools import c007_rev4f_plan as E

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev5"
LEDGER = OUT / "EXPERIMENT-LEDGER.json"


def jwrite(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", "utf-8", newline="\n")


# ----------------------------------------------------------------------------------------------------------- roles
def vertex_roles(assembled, prepared, loft_k: int, n: int, cloth_base: int) -> np.ndarray:
    """A role label per assembled vertex: skin_*, loft_row_r, cloth_join_r, cloth_*."""
    count = len(assembled["vertices"])
    role = np.full(count, "cloth_interior", object)
    role[:cloth_base] = "skin_interior"
    loft_start = cloth_base + len(prepared["cut"]["cloth"]["vertices"])
    # loft interior rows are appended in order after both sheets: rows 1..K-1
    for local in range(n, loft_k * n):
        role[loft_start + (local - n)] = f"loft_row_{local // n}"
    contract = assembled["join_relaxation_contract"]
    role[np.asarray(contract["above_row"], np.int64)] = f"loft_row_{loft_k - 1}"
    for j, row in enumerate(contract["join_rows"]):
        role[np.asarray(row, np.int64)] = "cloth_B_loft_end" if j == 0 else f"cloth_join_row_{j}"
    return role


def face_roles(faces, role) -> list:
    return [tuple(sorted(set(role[list(map(int, f))]))) for f in np.asarray(faces, np.int64)]


def dihedral_edges(points, faces, limit=None):
    """[(angle_deg, (va, vb), (fa, fb))] for every interior edge (optionally only > limit)."""
    points = np.asarray(points, float)
    faces = np.asarray(faces, np.int64)
    tri = points[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal = cross / np.maximum(np.linalg.norm(cross, axis=1)[:, None], 1e-18)
    edge_faces: dict = {}
    for fi, f in enumerate(faces):
        for a, b in zip(f, np.roll(f, -1)):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(fi)
    out = []
    for edge, linked in edge_faces.items():
        if len(linked) != 2:
            continue
        ang = float(np.degrees(np.arccos(np.clip(normal[linked[0]] @ normal[linked[1]], -1.0, 1.0))))
        if limit is None or ang > limit:
            out.append((ang, edge, tuple(linked)))
    return out


def summarize_dihedral(label, points, faces, roles, face_ids=None, limit=60.0, hem_z=0.0, centre=None):
    faces = np.asarray(faces, np.int64)
    sel = None if face_ids is None else set(map(int, face_ids))
    rows = [r for r in dihedral_edges(points, faces, limit) if sel is None or sel.intersection(r[2])]
    by_role: dict = {}
    for ang, (a, b), (fa, fb) in rows:
        key = " | ".join(sorted({roles[a], roles[b]}))
        by_role.setdefault(key, []).append(ang)
    pts = np.asarray(points, float)
    mid_z = [((pts[a][2] + pts[b][2]) / 2 - hem_z) * 1000.0 for _, (a, b), _ in rows]
    return {
        "label": label, "edges_over_limit": len(rows),
        "max_deg": round(max((r[0] for r in rows), default=0.0), 3),
        "by_row_role": {k: {"count": len(v), "max_deg": round(max(v), 3)} for k, v in sorted(by_role.items(), key=lambda kv: -max(kv[1]))},
        "distance_from_hem_plane_mm": ({"min": round(min(mid_z), 3), "p50": round(float(np.median(mid_z)), 3), "max": round(max(mid_z), 3)} if mid_z else None),
    }


# ------------------------------------------------------------------------------------------- the pipeline, twice
def build(prepared, cloth_points, offset_points, label):
    """Mirror tools/c007_morning_plan.py main(): assemble -> relax -> S2 -> hole close -> labelled surface."""
    assembled = C.assemble_ruled_pocket_surface(prepared["cut"], cloth_points, target_edge_length_m=prepared["target_edge"])
    contract = assembled["join_relaxation_contract"]
    relaxed = C.relax_join_rows(assembled["vertices"], zone=contract["zone"], above_row=contract["above_row"],
                                join_rows=contract["join_rows"], reference_vertices=cloth_points,
                                reference_faces=prepared["cut"]["cloth"]["faces"], rows=2, iterations=10)
    derived = C.derive_whole_surface(relaxed["vertices"], assembled["faces"], target_faces=E.TARGET_FACES)
    vertex_zones = np.asarray(assembled["face_zone"], object)[np.asarray(derived["source_face_ids"], np.int64)]
    closed = C.close_small_holes(derived["vertices"], derived["faces"], max_vertices=6, declared_interface_count=4,
                                 vertex_zones=vertex_zones)
    return {"label": label, "assembled": assembled, "relaxed": relaxed, "derived": derived, "closed": closed,
            "vertex_zones": vertex_zones, "contract": contract}


def main() -> int:
    prepared = R._prepare_loops()
    cloth_v = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cloth_f = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    cloth_loop = prepared["cut"]["cloth"]["hem_loop"]
    remaining = [loop for loop in D.boundary_loops_tri(cloth_f) if set(loop) != set(cloth_loop)]
    hip_loops = sorted(remaining, key=lambda loop: float(cloth_v[np.asarray(loop), 2].mean()))[:2]
    m8 = C.smooth_then_offset_cloth_sheet(cloth_v, cloth_f, hem_loop=cloth_loop, hip_loops=hip_loops,
                                          t_mean_mm=float(prepared["gap"]["signed_mean_mm"]), iterations=200, allow_irregular_taubin=True,
                                          feather_rings=3, radial_only=True)
    hem_z = float(cloth_v[np.asarray(cloth_loop), 2].mean())
    m2 = build(prepared, m8["vertices"], m8["vertices"], "M2 (smooth-then-offset, t=%.3f mm)" % float(prepared["gap"]["signed_mean_mm"]))
    raw = build(prepared, prepared["offset"]["vertices"], prepared["offset"]["vertices"], "RAW (unsmoothed offset, rev 4g path)")

    n = int(m2["assembled"]["report"]["N"])
    k = int(m2["assembled"]["report"]["K"])
    skin_base = len(prepared["cut"]["skin"]["vertices"])
    report = {"hem_plane_z_m": hem_z, "N": n, "K": k, "t_mean_mm": float(prepared["gap"]["signed_mean_mm"]), "pipelines": {}}
    for run in (m2, raw):
        roles = vertex_roles(run["assembled"], prepared, k, n, skin_base)
        a_faces = np.asarray(run["assembled"]["faces"], np.int64)
        loft_ids = np.flatnonzero(np.asarray(run["assembled"]["face_zone"], object) == C.AUTHORED_UNDER_GARMENT_LOFT)
        pre = summarize_dihedral("pre-S2 relaxed assembly, faces touching the loft", run["relaxed"]["vertices"], a_faces,
                                 roles, loft_ids, hem_z=hem_z)
        # delivered surface (post S2 + hole close), G2 definition: loft faces = >=2 vertices in the loft zone
        points = np.asarray(run["closed"]["vertices"], float)
        faces = np.asarray(run["closed"]["faces"], np.int64)
        delivered = {"vertices": points, "faces": faces, "source_face_ids": run["derived"]["source_face_ids"]}
        loft_faces = E._delivered_zone_faces(delivered, run["assembled"]["face_zone"], (C.AUTHORED_UNDER_GARMENT_LOFT,))
        g2 = C.band_quality(points, faces, loft_faces)
        # a delivered vertex's role = role of the assembled source face's vertices (S2 keeps a source_face id per vertex)
        src = np.asarray(run["derived"]["source_face_ids"], np.int64)
        src_roles = face_roles(a_faces[src], roles)
        vrole = np.asarray(["+".join(r) for r in src_roles], object)
        post = summarize_dihedral("post-S2 delivered surface, G2 loft faces", points, faces, vrole, loft_faces, hem_z=hem_z)
        report["pipelines"][run["label"]] = {"G2": g2, "pre_S2": pre, "post_S2": post,
                                             "loft_faces_pre_S2": int(len(loft_ids)), "loft_faces_post_S2": int(len(loft_faces))}
    report["radial_gap_skin_loop_to_cloth_loop_mm"] = radial_gap(prepared, m8["vertices"])
    jwrite(OUT / "D1.json", report)
    print(json.dumps(report, indent=2)[:6000])
    return 0


def radial_gap(prepared, cloth_points):
    skin = np.asarray(prepared["cut"]["skin"]["vertices"], float)[np.asarray(prepared["cut"]["skin"]["hem_loop"], np.int64)]
    cloth = np.asarray(cloth_points, float)[np.asarray(prepared["cut"]["cloth"]["hem_loop"], np.int64)]
    c = np.concatenate([skin, cloth]).mean(0)
    rs = np.linalg.norm(skin[:, :2] - c[:2], axis=1)
    rc = np.linalg.norm(cloth[:, :2] - c[:2], axis=1)
    # compare by nearest angle so the two loops are matched
    ang_s = np.arctan2(skin[:, 1] - c[1], skin[:, 0] - c[0])
    ang_c = np.arctan2(cloth[:, 1] - c[1], cloth[:, 0] - c[0])
    idx = np.abs(ang_c[:, None] - ang_s[None, :]).argmin(1)
    gap = (rs[idx] - rc) * 1000.0
    return {"mean": round(float(gap.mean()), 3), "min": round(float(gap.min()), 3), "max": round(float(gap.max()), 3),
            "std": round(float(gap.std()), 3), "vertical_gap_mm": round(float(np.mean(np.abs(skin[:, 2].mean() - cloth[:, 2].mean())) * 1000.0), 3)}


if __name__ == "__main__":
    sys.exit(main())
