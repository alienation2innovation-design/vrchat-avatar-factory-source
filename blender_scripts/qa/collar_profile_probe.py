"""The radial profile ACROSS the wrist adapter. Read-only, no writes.

WHY THIS EXISTS. The canonical connector proves that the collar is one
manifold shell whose seam is an identity: shells 1, boundary 0, true
non-manifold 0, preservation outside the mask 0.000103 mm. Every one of
those numbers is a statement about TOPOLOGY, and Gary rejected the
result on APPEARANCE -- "the collar creates an obvious bulge projecting
into the forearm just above the wrist seam".

A topology proof cannot see that, and neither can a circumference: the
seam ring's circumference is matched by construction, so it is equal
whatever the six rings between the seam and the hand do in between. The
defect lives in the stations the existing instruments never sample.

So this reports the SHAPE OF THE TRANSITION: mean radius as a function
of station along the limb axis, resolved into angular sectors about
that axis, over a window that spans frozen forearm, the whole adapter
mask, and frozen hand. Three things then become measurable rather than
arguable:

  OVERSHOOT -- a station inside the mask whose radius exceeds BOTH
  endpoints of the span it is interpolating. That is a balloon, and it
  cannot be explained as "the hand is simply wider than the wrist".

  SHOULDER -- the largest second difference of radius along the
  station axis. A smooth taper has a small one; an abrupt step has a
  large one, and it names the station where the step is.

  CONTINUITY AT THE SEAM -- the slope on the body side against the
  slope on the part side at station 0. The seam is positionally exact
  by construction; that says nothing about whether the surface arrives
  at it travelling in the same direction it leaves.

MEASURED ON THE BASE MESH, not the Basis shape key, because the base
mesh is what the connector measured and what ships -- those differ by
up to 13.3884 mm on this body, and a profile compared against the wrong
one is a comparison of two different surfaces.

RADIUS IS MEANED PER SECTOR, NEVER OVER THE WHOLE RING. This wrist is
64 x 101 mm in principal axes; a single mean radius folds that 1.58:1
ellipse into one number and would hide a bulge on one side entirely
while reporting the ring unchanged.

It writes one JSON file and touches nothing else. No geometry is
modified, no shape key is set, no blend is saved.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

#: Angular sectors about the limb axis. 36 gives 10 degrees each, which
#: at this wrist's 272 mm circumference is a ~7.5 mm arc -- fine enough
#: to localise a bulge to a side of the wrist, coarse enough that every
#: sector holds vertices at every station.
SECTORS = 36

#: Station bin half-width, metres. Vertices within +/- this of a bin
#: centre are counted into it. 0.75 mm against a 1 mm step means bins
#: overlap slightly, which keeps a bin from emptying where the mesh
#: happens to be sparse -- deliberate, and recorded because an
#: overlapping bin smooths the second difference and therefore
#: UNDER-reports a shoulder rather than inventing one.
BIN_HALF_M = 0.00075


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _mesh_object(bpy, wanted: str | None):
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("the subject carries no mesh")
    if wanted:
        obj = bpy.data.objects.get(wanted)
        if obj is None or obj.type != "MESH":
            raise SystemExit(f"no mesh object named {wanted!r}")
        return obj
    # The body is the mesh the hand was welded into: the largest one.
    return max(meshes, key=lambda o: len(o.data.vertices))


def _base_mesh_world(obj) -> np.ndarray:
    """Base-mesh vertex coordinates in world space.

    `obj.data.vertices[i].co` is the base mesh even when shape keys
    exist -- reading `shape_keys.key_blocks['Basis']` would give the
    other surface. The connector measured this one.
    """
    n = len(obj.data.vertices)
    flat = np.empty(n * 3, dtype=np.float64)
    obj.data.vertices.foreach_get("co", flat)
    co = flat.reshape(n, 3)
    m = np.array(obj.matrix_world, dtype=np.float64)  # 4x4, row-major
    return co @ m[:3, :3].T + m[:3, 3]


def profile(points: np.ndarray, frame: dict, lo_mm: float, hi_mm: float,
            step_mm: float, sectors: int) -> dict:
    origin = np.array(frame["origin"], dtype=np.float64)
    normal = np.array(frame["normal"], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    u = np.array(frame["tangent_u"], dtype=np.float64)
    u = u - normal * float(u @ normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)

    d = points - origin
    s_m = d @ normal                      # metres, +ve distal
    perp = d - np.outer(s_m, normal)
    r_mm = np.linalg.norm(perp, axis=1) * 1000.0
    theta = np.arctan2(perp @ v, perp @ u)          # -pi..pi
    sect = np.floor((theta + math.pi) / (2 * math.pi) * sectors).astype(int)
    np.clip(sect, 0, sectors - 1, out=sect)

    n_bins = int(round((hi_mm - lo_mm) / step_mm)) + 1
    stations = [round(lo_mm + step_mm * i, 4) for i in range(n_bins)]

    rows = []
    for st in stations:
        c = st / 1000.0
        sel = np.abs(s_m - c) <= BIN_HALF_M
        if not sel.any():
            rows.append({"station_mm": st, "count": 0,
                         "mean_radius_mm": None, "sectors": [None] * sectors})
            continue
        rr = r_mm[sel]
        ss = sect[sel]
        per = []
        for k in range(sectors):
            m = ss == k
            per.append(round(float(rr[m].mean()), 6) if m.any() else None)
        rows.append({
            "station_mm": st,
            "count": int(sel.sum()),
            "mean_radius_mm": round(float(rr.mean()), 6),
            "max_radius_mm": round(float(rr.max()), 6),
            "sectors": per,
        })
    return {"sectors": sectors, "stations": rows}


def _sector_series(rows, k):
    """(station, radius) pairs for one sector, skipping empty bins."""
    out = []
    for row in rows:
        val = row["sectors"][k]
        if val is not None:
            out.append((row["station_mm"], val))
    return out


def analyse(prof: dict, mask_lo_mm: float, mask_hi_mm: float) -> dict:
    """Overshoot, shoulder and seam continuity, per sector.

    OVERSHOOT is measured against the two ENDPOINTS OF THE MASK in the
    SAME sector, never against a global radius: a hand legitimately
    wider than a wrist makes every interior station exceed the seam,
    and calling that a bulge would condemn a correct taper.
    """
    rows = prof["stations"]
    sectors = prof["sectors"]
    worst_over = {"mm": 0.0, "station_mm": None, "sector": None}
    worst_shoulder = {"mm_per_mm2": 0.0, "station_mm": None, "sector": None}
    per_sector = []

    for k in range(sectors):
        series = _sector_series(rows, k)
        if len(series) < 3:
            per_sector.append(None)
            continue
        by_station = dict(series)

        def nearest(target):
            st = min(by_station, key=lambda s: abs(s - target))
            return st, by_station[st]

        _, r_lo = nearest(mask_lo_mm)
        _, r_hi = nearest(mask_hi_mm)
        cap = max(r_lo, r_hi)

        over_mm, over_at = 0.0, None
        for st, r in series:
            if mask_lo_mm < st < mask_hi_mm and r - cap > over_mm:
                over_mm, over_at = r - cap, st

        # Second difference on the uniform station grid, inside the
        # mask and one step either side of it.
        sh_mm, sh_at = 0.0, None
        for i in range(1, len(series) - 1):
            (s0, r0), (s1, r1), (s2, r2) = series[i - 1], series[i], series[i + 1]
            h = (s2 - s0) / 2.0
            if h <= 0 or not (mask_lo_mm - 4 <= s1 <= mask_hi_mm + 4):
                continue
            d2 = abs(r0 - 2 * r1 + r2) / (h * h)
            if d2 > sh_mm:
                sh_mm, sh_at = d2, s1

        entry = {
            "sector": k,
            "radius_at_mask_lo_mm": round(r_lo, 6),
            "radius_at_mask_hi_mm": round(r_hi, 6),
            "overshoot_mm": round(over_mm, 6),
            "overshoot_at_station_mm": over_at,
            "max_second_difference_mm_per_mm2": round(sh_mm, 8),
            "max_second_difference_at_station_mm": sh_at,
        }
        per_sector.append(entry)
        if over_mm > worst_over["mm"]:
            worst_over = {"mm": round(over_mm, 6), "station_mm": over_at, "sector": k}
        if sh_mm > worst_shoulder["mm_per_mm2"]:
            worst_shoulder = {"mm_per_mm2": round(sh_mm, 8),
                              "station_mm": sh_at, "sector": k}

    return {
        "mask_lo_mm": mask_lo_mm,
        "mask_hi_mm": mask_hi_mm,
        "worst_overshoot": worst_over,
        "worst_shoulder": worst_shoulder,
        "per_sector": per_sector,
    }


def seam_crease(obj, origin, axis, tolerance_m=1e-5):
    """The DIHEDRAL ACROSS THE SEAM RING, per seam vertex, in degrees.

    This is the number the eye is actually reading when a join looks
    "stuck on". The silhouette barely moves across this correction --
    under a millimetre -- while a third of the frame changes, because
    an abrupt shoulder on a limb seen side-on is a SHADING event: two
    surfaces meeting at an angle, lit differently, with a hard line
    between them. Measuring the outline answers a question nobody
    asked.

    For each vertex on the seam plane, the faces touching it are split
    by which side of that plane their centre falls on, each side's
    normals are averaged, and the angle between the two averages is
    the crease. Zero is tangent-continuous; large is a corner.
    """
    import numpy as _np

    verts = obj.data.vertices
    n = len(verts)
    flat = _np.empty(n * 3, dtype=_np.float64)
    verts.foreach_get("co", flat)
    co = flat.reshape(n, 3)
    m = _np.array(obj.matrix_world, dtype=_np.float64)
    world = co @ m[:3, :3].T + m[:3, 3]
    station = (world - origin) @ axis

    seam = _np.nonzero(_np.abs(station) <= tolerance_m)[0]
    if not len(seam):
        return {"seam_vertices": 0,
                "why": "no vertex lies on the seam plane in this subject"}
    seam_set = {int(i) for i in seam}

    proximal, distal = {i: [] for i in seam_set}, {i: [] for i in seam_set}
    for poly in obj.data.polygons:
        touched = [v for v in poly.vertices if int(v) in seam_set]
        if not touched:
            continue
        centre = _np.array(poly.center, dtype=_np.float64)
        centre = centre @ m[:3, :3].T + m[:3, 3]
        side = float((centre - origin) @ axis)
        normal = _np.array(poly.normal, dtype=_np.float64) @ m[:3, :3].T
        norm = _np.linalg.norm(normal)
        if norm == 0.0:
            continue
        normal = normal / norm
        bucket = distal if side > 0.0 else proximal
        for v in touched:
            bucket[int(v)].append(normal)

    angles, missing = [], 0
    for i in sorted(seam_set):
        if not proximal[i] or not distal[i]:
            missing += 1
            continue
        a = _np.mean(proximal[i], axis=0)
        b = _np.mean(distal[i], axis=0)
        na, nb = _np.linalg.norm(a), _np.linalg.norm(b)
        if na == 0.0 or nb == 0.0:
            missing += 1
            continue
        cos = float(_np.clip((a / na) @ (b / nb), -1.0, 1.0))
        angles.append(math.degrees(math.acos(cos)))

    if not angles:
        return {"seam_vertices": int(len(seam)),
                "measured": 0, "one_sided": missing,
                "why": "every seam vertex had faces on only one side"}
    arr = _np.array(angles)
    return {
        "seam_vertices": int(len(seam)),
        "measured": int(len(arr)),
        "one_sided": int(missing),
        "mean_deg": round(float(arr.mean()), 6),
        "median_deg": round(float(_np.median(arr)), 6),
        "p90_deg": round(float(_np.percentile(arr, 90)), 6),
        "max_deg": round(float(arr.max()), 6),
        "over_20_deg": int((arr > 20.0).sum()),
        "over_30_deg": int((arr > 30.0).sum()),
        "per_vertex_deg": [round(float(v), 4) for v in arr],
    }


def main() -> int:
    import bpy

    args = _args()
    subject = Path(args["subject"])
    connector = json.loads(Path(args["connector"]).read_text(encoding="utf-8"))
    out_path = Path(args["out"])
    lo = float(args.get("lo_mm", -60.0))
    hi = float(args.get("hi_mm", 90.0))
    step = float(args.get("step_mm", 1.0))
    sectors = int(args.get("sectors", SECTORS))

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = _mesh_object(bpy, args.get("mesh"))
    pts = _base_mesh_world(obj)

    frame = connector["frame"]
    mask = connector["transition_mask"]
    # The mask is stored as bone-relative stations; the profile's own
    # zero is the seam. Both are on the same axis, so the offset is the
    # seam's own bone-relative station.
    seam_station_m = float(frame["bone_relative"]["station_m"])
    mask_lo = (float(mask["from_station_m"]) - seam_station_m) * 1000.0
    mask_hi = (float(mask["to_station_m"]) - seam_station_m) * 1000.0

    axis_origin = np.asarray(frame["origin"], dtype=np.float64)
    unit_axis = np.asarray(frame["normal"], dtype=np.float64)
    unit_axis = unit_axis / np.linalg.norm(unit_axis)

    prof = profile(pts, frame, lo, hi, step, sectors)
    report = {
        "schema": "af-collar-profile/1",
        "subject": str(subject).replace("\\", "/"),
        "mesh": obj.name,
        "vertices": int(len(obj.data.vertices)),
        "surface": "base mesh (not Basis)",
        "connector_id": connector.get("connector_id"),
        "side": connector.get("side"),
        "seam_bone_station_m": seam_station_m,
        "window_mm": [lo, hi, step],
        "profile": prof,
        "analysis": analyse(prof, mask_lo, mask_hi),
        # BOTH ENDS OF THE MASK. The adapter has two junctions and the
        # renders show a line at each: one where it leaves the frozen
        # forearm, one where it meets the frozen hand. Reporting only
        # the first would answer half of what was rejected.
        "seam_crease": seam_crease(obj, axis_origin, unit_axis),
        "hand_junction_crease": seam_crease(
            obj, axis_origin + unit_axis * (mask_hi / 1000.0), unit_axis),
        # THE CONTROL, and it is what stops the junction figure being
        # over-read. The distal side of that junction is the generated
        # hand: 821,665 vertices of authored wrinkles whose face
        # normals turn sharply on their own. A dihedral taken across
        # ANY plane through it reads high with no join present at all,
        # so the junction number is only evidence of a join defect to
        # the extent that it EXCEEDS this.
        "hand_interior_control_crease": seam_crease(
            obj, axis_origin + unit_axis * ((mask_hi + 6.0) / 1000.0),
            unit_axis, tolerance_m=2e-4),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    a = report["analysis"]
    print(f"[collar-profile] {obj.name} {len(obj.data.vertices)} verts "
          f"mask {mask_lo:.1f}..{mask_hi:.1f} mm")
    print(f"[collar-profile] worst overshoot  {a['worst_overshoot']}")
    print(f"[collar-profile] worst shoulder   {a['worst_shoulder']}")
    for label, key in (("seam    ", "seam_crease"),
                       ("hand-jct", "hand_junction_crease"),
                       ("control ", "hand_interior_control_crease")):
        c = report[key]
        print(f"[collar-profile] {label} crease deg "
              f"mean {c.get('mean_deg')} max {c.get('max_deg')} "
              f"over20 {c.get('over_20_deg')} of {c.get('measured')}")
    print(f"[collar-profile] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
