"""Reader of the probe's RUNTIME SURFACE dump (`<report>-runtime-mesh.json`,
schema af-unity-runtime-mesh/1, limb-runtime-1).

The probe records, for every limb-dominated vertex, BOTH of Unity's bakes
exactly as returned -- `SkinnedMeshRenderer.BakeMesh(mesh, true)` and
`(mesh, false)` -- beside the linear-blend control it computes in world
space and every matrix that could relate them. It does not decide which
bake, through which matrix, is the world-space skin: on this rig the two
obvious choices were each ~100x wrong in opposite directions
(docs/r14/evidence/replay-r1/pinch-frame-false-green.json).

This module FINDS the frame: at rest it applies every recorded candidate
transform to each bake and keeps the one that reproduces the control within
`FIT_MM`. A frame nothing reproduces is UNMEASURED, and every downstream
figure inherits that. With a frame found, `compare()` reports how far Unity's
skin departs from the solver's linear blend at every pose -- the "runtime
surface != solver LBS" figure -- and `blendshape_check()` proves the reader
against the probe's blend-shape control (the difference of two bakes must be
the shape's own delta carried through the fitted frame).

Pure Python on lists: the dump is at most a few tens of thousands of points.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

SCHEMA = "af-unity-runtime-mesh/1"
#: a bake reproduces the control when its worst vertex is within this
FIT_MM = 0.01
BAKES = ("bake_unscaled", "bake_scaled")


class RuntimeMeshError(Exception):
    pass


def load(path) -> dict:
    dump = json.loads(Path(path).read_text(encoding="utf-8"))
    if dump.get("schema") != SCHEMA:
        raise RuntimeMeshError("%s is not a %s dump (schema %r)" % (path, SCHEMA, dump.get("schema")))
    return dump


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------

def points(flat) -> list:
    if len(flat) % 3:
        raise RuntimeMeshError("a flat position array has %d numbers, not a multiple of 3" % len(flat))
    return [(float(flat[i]), float(flat[i + 1]), float(flat[i + 2])) for i in range(0, len(flat), 3)]


def matrix(text) -> list:
    """Unity's 16 numbers, COLUMN-MAJOR as `Matrix4x4[int]` indexes them:
    m[row + 4 * col]. `MatrixText` in MotionProbe.cs writes exactly that."""
    m = [float(x) for x in str(text).split(",")]
    if len(m) != 16:
        raise RuntimeMeshError("a matrix has %d numbers, not 16" % len(m))
    return m


def apply(m, p):
    x, y, z = p
    return (m[0] * x + m[4] * y + m[8] * z + m[12],
            m[1] * x + m[5] * y + m[9] * z + m[13],
            m[2] * x + m[6] * y + m[10] * z + m[14])


def apply_linear(m, v):
    x, y, z = v
    return (m[0] * x + m[4] * y + m[8] * z,
            m[1] * x + m[5] * y + m[9] * z,
            m[2] * x + m[6] * y + m[10] * z)


def strip_scale(m, scale) -> list:
    """The matrix with its column scales divided out: BakeMesh(mesh, true)
    already carries the renderer's own scale, so a renderer matrix applied to
    it would apply that scale twice."""
    out = list(m)
    for col, s in enumerate(scale[:3]):
        if abs(s) < 1e-12:
            continue
        for row in range(3):
            out[row + 4 * col] /= s
    return out


def _dist_mm(a, b):
    return 1000.0 * math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def residual_mm(got, want) -> dict:
    if len(got) != len(want):
        raise RuntimeMeshError("comparing %d against %d points" % (len(got), len(want)))
    if not got:
        return {"max_mm": None, "rms_mm": None, "count": 0}
    ds = [_dist_mm(g, w) for g, w in zip(got, want)]
    return {"max_mm": round(max(ds), 4), "rms_mm": round(math.sqrt(sum(d * d for d in ds) / len(ds)), 4),
            "count": len(ds)}


def _centroid(ps):
    n = float(len(ps))
    return (sum(p[0] for p in ps) / n, sum(p[1] for p in ps) / n, sum(p[2] for p in ps) / n)


def _rms_radius(ps, c):
    return math.sqrt(sum((p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 + (p[2] - c[2]) ** 2 for p in ps) / len(ps))


def similarity_fit(bake, control):
    """A rotation-free similarity: the scale that matches the two clouds'
    RMS radii and the translation that matches their centroids. It is the
    diagnostic for the case the named matrices miss (a bake that is the
    world skin up to one uniform scale factor), and it reports its scale so
    the factor can be traced to the ancestor that carries it."""
    if not bake:
        return None
    cb, cc = _centroid(bake), _centroid(control)
    rb = _rms_radius(bake, cb)
    if rb < 1e-12:
        return None
    s = _rms_radius(control, cc) / rb
    t = (cc[0] - s * cb[0], cc[1] - s * cb[1], cc[2] - s * cb[2])
    m = [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, t[0], t[1], t[2], 1]
    return {"scale": s, "matrix": m}


# --------------------------------------------------------------------------
# the frame
# --------------------------------------------------------------------------

def candidates(mats: dict) -> list:
    """Every transform the dump lets a reader try, named after where it
    came from, so the finding is 'bake_unscaled through renderer_local_to_world'
    and not 'a matrix'."""
    out = [("identity", [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])]
    for key in ("renderer_local_to_world", "root_local_to_world", "root_bone_local_to_world",
                "root_bone_parent_local_to_world"):
        if mats.get(key):
            out.append((key, matrix(mats[key])))
    if mats.get("renderer_local_to_world") and mats.get("renderer_lossy_scale"):
        out.append(("renderer_local_to_world/renderer_lossy_scale",
                    strip_scale(matrix(mats["renderer_local_to_world"]), mats["renderer_lossy_scale"])))
    for anc in mats.get("scaled_ancestors") or []:
        if anc.get("local_to_world"):
            out.append(("scaled_ancestor:" + str(anc.get("path")), matrix(anc["local_to_world"])))
    return out


def fit_frame(rest_renderer: dict, fit_mm: float = FIT_MM) -> dict:
    """For one renderer's REST row: every (bake, candidate) residual against
    control_lbs, sorted; `frame` is the first within `fit_mm`, or None."""
    control = points(rest_renderer["control_lbs"])
    mats = rest_renderer.get("matrices") or {}
    rows = []
    for bake_key in BAKES:
        bake = points(rest_renderer[bake_key])
        for name, m in candidates(mats):
            r = residual_mm([apply(m, p) for p in bake], control)
            rows.append(dict(r, bake=bake_key, transform=name, matrix=m))
        sim = similarity_fit(bake, control)
        if sim is not None:
            r = residual_mm([apply(sim["matrix"], p) for p in bake], control)
            rows.append(dict(r, bake=bake_key, transform="similarity_fit(scale=%.6g)" % sim["scale"],
                             matrix=sim["matrix"], fitted_scale=sim["scale"]))
    rows.sort(key=lambda r: (r["max_mm"] is None, r["max_mm"] if r["max_mm"] is not None else 0.0))
    best = rows[0] if rows else None
    found = best is not None and best["max_mm"] is not None and best["max_mm"] <= fit_mm
    return {"path": rest_renderer.get("path"), "fit_mm": fit_mm,
            "frame": ({"bake": best["bake"], "transform": best["transform"], "max_mm": best["max_mm"],
                       "rms_mm": best["rms_mm"], "matrix": best["matrix"]} if found else None),
            "status": "FOUND" if found else "UNMEASURED",
            "why": (None if found else
                    "no recorded transform reproduces the control at rest within %.3g mm; the best was %s "
                    "through %s at %s mm" % (fit_mm, best["bake"] if best else None,
                                             best["transform"] if best else None,
                                             best["max_mm"] if best else None)),
            "tried": [{k: v for k, v in r.items() if k != "matrix"} for r in rows]}


def frames(dump: dict, fit_mm: float = FIT_MM) -> dict:
    """{renderer path: fit_frame result} for every renderer in the rest row."""
    rest = dump.get("rest") or {}
    return {r["path"]: fit_frame(r, fit_mm) for r in rest.get("renderers") or []}


# --------------------------------------------------------------------------
# runtime surface against the solver
# --------------------------------------------------------------------------

def compare(dump: dict, fit_mm: float = FIT_MM) -> dict:
    """Per pose, per renderer: Unity's bake carried through the fitted frame
    against the linear-blend control. A renderer with no frame reports every
    pose UNMEASURED; nothing is inferred from a frame that was not found."""
    fr = frames(dump, fit_mm)
    poses = []
    for pose in [dict(dump.get("rest") or {}, _label="rest")] + list(dump.get("poses") or []):
        row = {"source": pose.get("source"), "sweep": pose.get("sweep"), "side": pose.get("side"),
               "start": pose.get("start"), "renderers": []}
        for r in pose.get("renderers") or []:
            f = fr.get(r.get("path"))
            if not f or f["status"] != "FOUND":
                row["renderers"].append({"path": r.get("path"), "status": "UNMEASURED",
                                         "why": "no bake frame was found at rest"})
                continue
            m = f["frame"]["matrix"]
            got = [apply(m, p) for p in points(r[f["frame"]["bake"]])]
            res = residual_mm(got, points(r["control_lbs"]))
            row["renderers"].append(dict(res, path=r.get("path"), status="MEASURED",
                                         bake=f["frame"]["bake"], transform=f["frame"]["transform"],
                                         blendshapes_nonzero=[b for b in r.get("blendshapes") or []
                                                              if float(b.get("weight") or 0) != 0.0]))
        poses.append(row)
    worst = max((rr["max_mm"] for p in poses for rr in p["renderers"]
                 if rr.get("status") == "MEASURED" and rr.get("max_mm") is not None), default=None)
    return {"schema": "af-runtime-surface-comparison/1", "fit_mm": fit_mm, "frames": fr, "poses": poses,
            "worst_runtime_vs_control_mm": worst,
            "meaning": "max_mm is how far Unity's own skinned surface sits from the probe's linear blend of "
                       "the same bones; the two differ by exactly what the runtime adds (blend shapes, any "
                       "non-linear skinning, whatever frame the bake resolves) and nothing here judges it"}


def blendshape_check(dump: dict, fit_mm: float = FIT_MM) -> dict:
    """The reader's own control: for each renderer with a blend shape, the
    probe baked all-zero and one-shape-at-100 at rest and carried that shape's
    delta through its own linear blend (`shape_delta_world_lbs`). The LINEAR
    part of the fitted frame applied to `one - zero` must equal that world
    delta scaled by driven/frame weight. A frame that passes this reads the
    bake in the space it claims; one that does not has not been found."""
    fr = frames(dump, fit_mm)
    out = {}
    for r in (dump.get("renderers") or []):
        ctl = r.get("blendshape_control") or {}
        f = fr.get(r.get("path"))
        if not ctl.get("measured"):
            out[r["path"]] = {"status": "NOT_MEASURED", "why": ctl.get("reason")}
            continue
        if not f or f["status"] != "FOUND":
            out[r["path"]] = {"status": "UNMEASURED", "why": "no bake frame was found at rest"}
            continue
        bake, m = f["frame"]["bake"], f["frame"]["matrix"]
        zero, one = points(ctl["zero"][bake]), points(ctl["one"][bake])
        fw = float(ctl.get("frame_weight") or 100.0)
        k = float(ctl.get("driven_weight") or 100.0) / fw if fw else 1.0
        got = [apply_linear(m, (o[0] - z[0], o[1] - z[1], o[2] - z[2])) for o, z in zip(one, zero)]
        want = [(d[0] * k, d[1] * k, d[2] * k) for d in points(ctl["shape_delta_world_lbs"])]
        res = residual_mm(got, want)
        moved = max((_dist_mm((0, 0, 0), w) for w in want), default=0.0)
        out[r["path"]] = dict(res, status="PASS" if res["max_mm"] is not None and res["max_mm"] <= fit_mm
                              else "FAIL", shape=ctl.get("shape"), shape_max_mm=round(moved, 4),
                              note=("the shape moves no listed vertex; the control cannot distinguish frames"
                                    if moved <= fit_mm else None))
    return out
