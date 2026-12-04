"""Skin seen THROUGH cloth in a posed avatar: an absolute measurement from a Unity pose dump (AFGarment.Run -afDump: `geometry.json`, `<pose>_driven_V.f32` for the
garment renderer and `<pose>_driven_body.f32` for the body, both baked with the configured corrective drivers).

WHY (Gary, 2026-11-21, wearing lord-z-ship-z4s: "legs are showing through the pants when he crouches").  The ship chain already dumped these poses, and its cloth guard only
compared fold and inside-body numbers with the PARENT candidate; the body-depth reading was UNCERTAIN (open proxy), so nothing ever asked the absolute question "can skin
that the outfit covers be seen in this pose?".  This asks it, per pose, with no parent:

    measure(dump_dir, poses=None) -> {"poses": {pose: {...}}, "covered_at_rest": {...}}
    verdict(result, limit_cm2=...)  -> (status, problems)

Method (pure function of the files; no avatar names, no avatar numbers):
  1. COVERED AT REST: body triangles that no view of the rest pose shows (a z-buffer from 36 directions), that lie at least `hem_m` from every open cloth edge and within
     `near_m` of cloth.  That is the skin the outfit conceals; hems, cuffs and openings are excluded by distance, not by name.
  2. Per pose, the same z-buffer: a covered triangle is SEEN when it wins a pixel by more than `bias_m` (a surface lying under the cloth by less than that would z-fight,
     not show).
  3. Each seen triangle is THROUGH CLOTH when it is on the outer side of the nearest cloth surface (the body has passed through the garment), otherwise THROUGH AN OPENING
     (looked at past a hem that moved).  Only the first is the defect; the second is reported and not judged.
  4. Where: side (left / right of the body's midline at rest), height band as a fraction of the covered region's height, front / back; all from the REST position of the
     triangle, so a region keeps its name in every pose.

LIMITS, stated in the result: the dump's poses are the ones the Editor set (synthetic hip and knee angles), not VRChat's IK; a pose that was not dumped is not measured;
visibility is orthographic from a fixed ring of directions; cloth is the dumped garment renderer with every piece on.  A zero here is not a runtime PASS."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

PIXEL_M = 0.002
SCHEMA = "af-skin-showthrough/2"
# What a clean verdict must have MEASURED (review R2 at f25d0cb1: an empty report with a clean verdict string was accepted).  Straight-ahead bends, the knees-out and
# knees-in squats (AFGarment's outPose table) and the client's own crouch clip.  Pose NAMES are the dump tool's; the geometry is each avatar's own.
REQUIRED_POSES = ("crouch", "sit", "lhip90", "rhip90", "lcrouch", "half_crouch_out", "crouch_out", "deep_crouch_out", "lcrouch_out", "rcrouch_out", "crouch_in", "frog_squat", "lfrog_squat", "rfrog_squat", "lfrog_half", "rfrog_half", "proxy_crouch_still")
CLEAN = "NO_SHOWTHROUGH_IN_MEASURED_POSES"
# THE acceptance limit (review R2b at 2b009d8e: the validator used to read the limit from the report it was judging, so a report could relax its own verdict).  It lives
# here, in the pipeline, and a record must carry exactly this number.  Another threshold is a change to this line with its own review, never a field of a report.
LIMIT_CM2 = 1.0
CONTRIBUTORS_MAX = 60        # most triangles listed per pose as the worst view's contributors
INPUT_KEYS = ("model", "meta", "prefab", "controller")
INPUTS_RECEIPT = "inputs-at-dump.json"
INPUTS_SCHEMA = "af-pose-dump-inputs/1"
DEFAULTS = {"hem_m": 0.04, "near_m": 0.08, "bias_m": 0.001, "outside_m": 0.0005}


def _f32(p):
    return np.fromfile(p, dtype="<f4").reshape(-1, 3).astype(np.float64)


def views():
    out = []
    for el in (0, 35, -35):
        for az in range(0, 360, 30):
            a, e = np.radians(az), np.radians(el)
            d = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])          # the camera looks along -d
            r = np.cross([0.0, 1.0, 0.0], d); r /= np.linalg.norm(r)
            out.append(("az%03d_el%+03d" % (az, el), d, r, np.cross(d, r)))
    return out


def _samples(V, T, r, u, d):
    """Barycentric samples of every triangle, denser than the pixel pitch.  -> (pixel x, pixel y, depth toward the camera, triangle index)"""
    P = np.stack([V @ r, V @ u, V @ d], 1)
    A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    edge = np.maximum.reduce([np.linalg.norm((A - B)[:, :2], axis=1), np.linalg.norm((B - C)[:, :2], axis=1), np.linalg.norm((C - A)[:, :2], axis=1)])
    level = np.clip(np.ceil(edge / (PIXEL_M * 0.7)).astype(int), 1, 64)
    xs, ys, zs, ts = [], [], [], []
    for L in np.unique(level):
        idx = np.where(level == L)[0]
        i, j = np.meshgrid(np.arange(L + 1), np.arange(L + 1), indexing="ij")
        keep = (i + j) <= L
        b0, b1 = i[keep] / L, j[keep] / L
        b2 = 1.0 - b0 - b1
        Q = A[idx, None, :] * b0[None, :, None] + B[idx, None, :] * b1[None, :, None] + C[idx, None, :] * b2[None, :, None]
        xs.append(Q[..., 0].ravel()); ys.append(Q[..., 1].ravel()); zs.append(Q[..., 2].ravel()); ts.append(np.repeat(idx, len(b0)))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(ts)


def visible(Vg, Tg, Vb, Tb, view, bias_m):
    """Body triangles that win at least one pixel against the cloth and the rest of the body.  -> (bool per body triangle, pixels won per body triangle)"""
    _, d, r, u = view
    gx, gy, gz, _ = _samples(Vg, Tg, r, u, d)
    bx, by, bz, bt = _samples(Vb, Tb, r, u, d)
    x0, y0 = min(gx.min(), bx.min()), min(gy.min(), by.min())
    W = int((max(gx.max(), bx.max()) - x0) / PIXEL_M) + 2
    H = int((max(gy.max(), by.max()) - y0) / PIXEL_M) + 2
    gp = ((gy - y0) / PIXEL_M).astype(np.int64) * W + ((gx - x0) / PIXEL_M).astype(np.int64)
    bp = ((by - y0) / PIXEL_M).astype(np.int64) * W + ((bx - x0) / PIXEL_M).astype(np.int64)
    zg = np.full(W * H, -np.inf); np.maximum.at(zg, gp, gz)
    zb = np.full(W * H, -np.inf); np.maximum.at(zb, bp, bz)
    win = (bz >= zb[bp] - 1e-9) & (bz > zg[bp] + bias_m)                 # nearest body sample of its pixel, and in front of the cloth by more than the bias
    px = np.unique(np.stack([bt[win], bp[win]], 1), axis=0)
    cnt = np.bincount(px[:, 0], minlength=len(Tb)) if len(px) else np.zeros(len(Tb), int)
    return cnt > 0, cnt


def _open_edge_vertices(V, T):
    key = np.round(V * 1e5).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)                # the dump splits vertices at UV seams: weld by position before calling an edge open
    inv = inv.ravel()
    e = np.sort(inv[np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])], 1)
    ue, c = np.unique(e, axis=0, return_counts=True)
    return np.where(np.isin(inv, np.unique(ue[c == 1])))[0]


def _vertex_normals(V, T):
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, T[:, k], n)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def _area(V, T):
    return 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)


def measure(dump_dir, poses=None, **opt):
    o = {**DEFAULTS, **opt}
    D = Path(dump_dir)
    g = json.loads((D / "geometry.json").read_text(encoding="utf-8"))
    Tg = np.array(g["triangles"], dtype=np.int64).reshape(-1, 3)
    Tb = np.array(g["body_triangles"], dtype=np.int64).reshape(-1, 3)
    rest_g_file = D / "rest_driven_V.f32"
    rest_b_file = D / "rest_driven_body.f32"
    if not rest_g_file.is_file() or not rest_b_file.is_file():
        raise FileNotFoundError("the dump has no rest pose for both renderers (rest_driven_V.f32, rest_driven_body.f32): covered skin cannot be defined, nothing is measured")
    Rg, Rb = _f32(rest_g_file), _f32(rest_b_file)
    V = views()
    seen_rest = np.zeros(len(Tb), bool)
    for v in V:
        seen_rest |= visible(Rg, Tg, Rb, Tb, v, o["bias_m"])[0]
    tc = Rb[Tb].mean(1)
    hem = cKDTree(Rg[_open_edge_vertices(Rg, Tg)]).query(tc)[0]
    near = cKDTree(Rg).query(tc)[0]
    covered = (~seen_rest) & (hem >= o["hem_m"]) & (near <= o["near_m"])
    area_rest = _area(Rb, Tb)
    if not covered.any():
        return {"schema": SCHEMA, "dump": str(D).replace("\\", "/"), "options": o, "covered_at_rest": {"triangles": 0, "area_cm2": 0.0}, "poses": {},
                "status": "NOT_MEASURED", "why": "no body surface is concealed by cloth at rest under these options"}
    ylo, yhi = tc[covered, 1].min(), tc[covered, 1].max()
    mid = float(np.median(Rb[:, 0]))
    band = np.clip(((tc[:, 1] - ylo) / max(yhi - ylo, 1e-9) * 5).astype(int), 0, 4)
    names = np.array(["%s %s band%d/5" % ("left" if x < mid else "right", "front" if z > 0 else "back", b + 1) for x, z, b in zip(tc[:, 0] - mid, tc[:, 2] - np.median(Rb[:, 2]), band)])
    have = sorted({p.name.split("_driven_body")[0] for p in D.glob("*_driven_body.f32")} - {"rest"})
    want = have if poses is None else list(poses)
    res = {"schema": SCHEMA, "dump": str(D).replace("\\", "/"), "options": o, "pixel_m": PIXEL_M, "views": len(V),
           "covered_at_rest": {"triangles": int(covered.sum()), "area_cm2": round(float(area_rest[covered].sum() * 1e4), 1), "height_range_m": [round(float(ylo), 3), round(float(yhi), 3)]},
           "poses": {}, "poses_not_in_dump": [p for p in want if p not in have],
           "limits": ["poses are the Editor's synthetic poses, not VRChat IK", "orthographic visibility from a fixed ring of directions", "all garment pieces on", "a zero is not a runtime PASS",
                      "through-cloth against through-an-opening reads the cloth's outward side from its triangle winding: on inward-wound or two-sided cloth the split and the size change (a bulge still fails in the reviewed control)"]}
    ci = np.where(covered)[0]
    for p in want:
        if p not in have:
            continue
        Pg, Pb = _f32(D / (p + "_driven_V.f32")), _f32(D / (p + "_driven_body.f32"))
        seen = np.zeros(len(Tb), bool); pix = np.zeros(len(Tb), int); per_view = {}
        for v in V:
            s, c = visible(Pg, Tg, Pb, Tb, v, o["bias_m"])
            seen |= s; pix = np.maximum(pix, c)
            per_view[v[0]] = c
        # through cloth or through an opening: the side of the nearest cloth surface the body triangle is on
        Ng = _vertex_normals(Pg, Tg)
        pc = Pb[Tb].mean(1)
        dist, j = cKDTree(Pg).query(pc)
        signed = np.einsum("ij,ij->i", pc - Pg[j], Ng[j])
        through = seen & covered & (signed > o["outside_m"]) & (dist <= o["near_m"])
        opening = seen & covered & ~through
        best = max(per_view, key=lambda k: int(per_view[k][through].sum())) if through.any() else None
        where = {}
        for n in np.unique(names[through]):
            m = through & (names == n)
            where[str(n)] = {"triangles": int(m.sum()), "surface_cm2": round(float(area_rest[m].sum() * 1e4), 1), "max_outside_mm": round(float(signed[m].max() * 1000), 1)}
        res["poses"][p] = {"through_cloth": {"triangles": int(through.sum()), "surface_cm2": round(float(area_rest[through].sum() * 1e4), 1),
                                              "max_outside_mm": round(float(signed[through].max() * 1000), 1) if through.any() else 0.0,
                                              "worst_view": best, "worst_view_projected_cm2": round(float(per_view[best][through].sum()) * (PIXEL_M * 100) ** 2, 1) if best else 0.0,
                                              "views_showing_1cm2_or_more": sorted(k for k, c in per_view.items() if c[through].sum() * (PIXEL_M * 100) ** 2 >= 1.0), "where": where},
                           "through_an_opening_not_judged": {"triangles": int(opening.sum()), "surface_cm2": round(float(area_rest[opening].sum() * 1e4), 1)}}
        # 2026-11-22: the worst view's figure, triangle by triangle.  The bands in `where` are fifths of the height range of ALL covered skin, over the union of
        # triangles seen in any view; they were read as leg anatomy ("waist", "behind the knee") and a repair was aimed at the wrong place.  A repair is located from THIS list: the exact
        # triangles that make the judged number, with their rest and posed positions.  Largest first, until 95 percent of the figure or CONTRIBUTORS_MAX entries.
        contrib = []
        if best:
            c = per_view[best] * through
            order = np.argsort(-c)
            total, run = int(c.sum()), 0
            for t in order[:CONTRIBUTORS_MAX]:
                if c[t] <= 0 or (total and run >= 0.95 * total):
                    break
                run += int(c[t])
                contrib.append({"body_triangle": int(t), "body_vertices": [int(x) for x in Tb[t]], "pixels": int(c[t]), "cm2": round(float(c[t]) * (PIXEL_M * 100) ** 2, 3),
                                "rest_centroid_m": [round(float(x), 4) for x in tc[t]], "posed_centroid_m": [round(float(x), 4) for x in pc[t]],
                                "outside_cloth_mm": round(float(signed[t] * 1000), 1), "nearest_garment_vertex": int(j[t])})
        res["poses"][p]["through_cloth"]["worst_view_contributors"] = contrib
        listed = sum(x["pixels"] for x in contrib)
        n_all = int((per_view[best] * through > 0).sum()) if best else 0
        res["poses"][p]["through_cloth"]["worst_view_contributors_coverage"] = {
            "total_pixels": int((per_view[best] * through).sum()) if best else 0, "listed_pixels": listed,
            "listed_fraction": round(listed / max(1, int((per_view[best] * through).sum())), 4) if best else 1.0,
            "contributing_triangles": n_all, "omitted_triangles": n_all - len(contrib),
            "truncated_by_cap": bool(best and len(contrib) >= CONTRIBUTORS_MAX and n_all > len(contrib))}
        res["poses"][p]["through_cloth"]["where_is"] = ("fifths of the height range of ALL covered skin (covered_at_rest.height_range_m); surface of the UNION of triangles seen "
                                                        "through cloth in any view, each counted once: NOT anatomical regions and not what makes the worst-view figure; "
                                                        "use worst_view_contributors to locate a defect")
        res["poses"][p]["_through_index"] = np.where(through)[0].tolist()
    return res


def verdict(result, limit_cm2=1.0):
    """FAIL when any view of any measured pose shows `limit_cm2` or more of covered skin through cloth.  NOT_MEASURED stays NOT_MEASURED: it is never a PASS."""
    if result.get("status") == "NOT_MEASURED" or not result.get("poses"):
        return "NOT_MEASURED", [result.get("why", "no pose measured")]
    bad = ["%s: %.1f cm2 of covered skin seen through cloth from %s (%d views at or over %.1f cm2; up to %.1f mm outside the cloth; %s)" %
           (p, r["through_cloth"]["worst_view_projected_cm2"], r["through_cloth"]["worst_view"], len(r["through_cloth"]["views_showing_1cm2_or_more"]), limit_cm2,
            r["through_cloth"]["max_outside_mm"], ", ".join(sorted(r["through_cloth"]["where"], key=lambda k: -r["through_cloth"]["where"][k]["surface_cm2"])[:3]))
           for p, r in result["poses"].items() if r["through_cloth"]["worst_view_projected_cm2"] >= limit_cm2]
    return ("FAIL" if bad else CLEAN), bad


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tool_identity():
    """sha256 of this measurement's own source: a record made by another version of the measurement is not this measurement's result"""
    return _sha(__file__)


def dump_evidence(dump_dir):
    """What the measurement read, hashed WHEN it was read: every file of the dump, the dump tool's report (garment.json) and its run record (DONE.json) beside it.
    A record can then be tied to one dump run; hashes taken later could not say which bytes were measured."""
    D = Path(dump_dir)
    files = {p.name: _sha(p) for p in sorted(D.glob("*")) if p.is_file()}
    run = {}
    for name in ("garment.json", "DONE.json"):
        f = D.parent / name
        run[name] = {"path": str(f).replace("\\", "/"), "sha256": _sha(f)} if f.is_file() else None
    done = {}
    if run["DONE.json"]:
        try:
            done = json.loads((D.parent / "DONE.json").read_text(encoding="utf-8"))
        except ValueError:
            done = {}
    poses_dumped = []
    if run["garment.json"]:
        try:
            poses_dumped = [p.get("pose") for p in json.loads((D.parent / "garment.json").read_text(encoding="utf-8")).get("poses") or []]
        except ValueError:
            poses_dumped = []
    rp = D.parent / INPUTS_RECEIPT
    return {"dir": str(D).replace("\\", "/"), "files": files, "report": run["garment.json"], "run_record": run["DONE.json"],
            "inputs_receipt": {"path": str(rp).replace("\\", "/"), "sha256": _sha(rp)} if rp.is_file() else None,
            "run": {k: done.get(k) for k in ("status", "exit_code", "run_id", "operation", "candidate_sha256", "avatar_id")}, "poses_in_report": poses_dumped}


def write_inputs_receipt(run_dir, before, after):
    """Called by whoever RUNS the pose dump, around that run: `before` and `after` are {model|meta|prefab|controller: {path, sha256}} hashed immediately before the
    dump tool started and immediately after it finished.  Writes <run_dir>/inputs-at-dump.json tying those bytes to that run's own record (DONE.json, by sha256) and
    returns it; raises when the run did not complete or an input changed while it ran.  This is the ONLY place the association between a dump and the outfit it posed
    is made (review R2a at 2b009d8e: hashing the current prefab when the dump is later MEASURED let an old dump be re-bound to a changed outfit)."""
    run_dir = Path(run_dir)
    done_p = run_dir / "DONE.json"
    done = json.loads(done_p.read_text(encoding="utf-8"))
    if done.get("status") != "COMPLETED" or done.get("exit_code") != 0:
        raise ValueError("the pose-dump run did not complete: no inputs receipt is written")
    for k in INPUT_KEYS:
        b, a = (before.get(k) or {}).get("sha256"), (after.get(k) or {}).get("sha256")
        if not b or not a:
            raise ValueError("the pose dump's %s could not be hashed around the run" % k)
        if b != a:
            raise ValueError("the pose dump's %s changed while the dump ran: the dump is not a measurement of either" % k)
    rec = {"schema": INPUTS_SCHEMA, "run_id": done.get("run_id"), "run_record_sha256": _sha(done_p), "inputs": {k: {"path": before[k].get("path"), "sha256": before[k]["sha256"]} for k in INPUT_KEYS},
           "hashed": "immediately before and after the dump tool ran; equal both times"}
    (run_dir / INPUTS_RECEIPT).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    return rec


def _receipt_problem(ev, inputs=None):
    """Why the dump's inputs receipt does not establish what the dump posed (None when it does).  With `inputs`, they must be the receipt's."""
    r = (ev or {}).get("inputs_receipt")
    if not isinstance(r, dict) or not r.get("path") or not r.get("sha256"):
        return "the dump run carries no inputs receipt: nothing ties its poses to an outfit, importer settings or controller (dump again)"
    p = Path(r["path"])
    if not p.is_file() or _sha(p) != r["sha256"]:
        return "the dump run's inputs receipt is missing or is not the one that was read"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return "the dump run's inputs receipt cannot be read"
    if doc.get("schema") != INPUTS_SCHEMA or doc.get("run_record_sha256") != ((ev.get("run_record") or {}).get("sha256")):
        return "the inputs receipt belongs to another dump run"
    for k in INPUT_KEYS:
        had = ((doc.get("inputs") or {}).get(k) or {}).get("sha256")
        if not had:
            return "the inputs receipt does not name the %s the dump posed" % k
        if inputs is not None and (inputs.get(k) or {}).get("sha256") != had:
            return "the dump posed another %s than the one this record names: an older dump is not a measurement of the current build (dump again)" % k
    return None


def _finite(x):
    import math
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def build_record(result, *, inputs, dump, required=REQUIRED_POSES):
    """The record a consumer may rely on: the measurement, what it was measured ON (`inputs`: model, importer .meta, the measured prefab, the controller that drives the
    correctives; each {path, sha256}), HOW (options, pixel, views, this tool's sha256, the required poses, THE limit) and FROM WHAT (`dump`: dump_evidence()).  `inputs`
    must be the ones the dump run's own receipt recorded when it ran (write_inputs_receipt): anything else is NOT_MEASURED, whatever the pose data says.  The verdict
    is computed here at LIMIT_CM2; `validate_record` recomputes it and never trusts the string."""
    res = {k: v for k, v in result.items()}
    for r in (res.get("poses") or {}).values():
        r.pop("_through_index", None)
    limit_cm2 = LIMIT_CM2
    status, bad = verdict(res, limit_cm2)
    missing = [p for p in required if p not in (res.get("poses") or {})]
    if missing and status != "FAIL":
        status, bad = "NOT_MEASURED", ["required poses were not measured: " + ", ".join(missing)]
    why = _receipt_problem(dump, inputs)
    if why:
        status, bad = "NOT_MEASURED", [why]
    res.update({"schema": SCHEMA, "inputs": inputs, "dump_evidence": dump,
                "measurement": {"options": dict(result.get("options") or DEFAULTS), "pixel_m": PIXEL_M, "views": len(views()), "tool_sha256": tool_identity(),
                                "required_poses": list(required), "limit_cm2": limit_cm2},
                "verdict": {"status": status, "limit_cm2": limit_cm2, "problems": bad}})
    return res


def validate_record(doc, current_inputs, *, required=REQUIRED_POSES):
    """-> (PASS | FAIL | UNVERIFIED, why).  `current_inputs`: {name: sha256 or None} for model, meta, prefab, controller as they are NOW (the consumer hashes them; the
    controller path comes from the record and is hashed by the consumer in the project).

    A FAIL counts only while it names the current inputs too (a stale failure describes another build); a stale or incomplete record of either kind is UNVERIFIED.  PASS needs ALL of: this schema; every input named and equal to
    the current bytes; this tool version and these options; a dump run that completed, names the same model and whose report lists every required pose; covered skin
    actually found at rest; every required pose present WITH its measurement; and the verdict recomputed from those measurements clean."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return "UNVERIFIED", "the skin-through-cloth record is not an %s record (made before the measurement was bound to its inputs): measure again" % SCHEMA
    inp = doc.get("inputs") or {}
    words = {"model": "the model", "meta": "the importer settings", "prefab": "the measured prefab (outfit, renderers, corrective bindings)", "controller": "the controller that drives the correctives"}
    for k in ("model", "meta", "prefab", "controller"):
        had = (inp.get(k) or {}).get("sha256")
        if not had:
            return "UNVERIFIED", "the skin-through-cloth record does not name %s it was measured on" % words[k]
        if current_inputs.get(k) is None:
            return "UNVERIFIED", "%s named by the skin-through-cloth record cannot be read now" % words[k]
        if had != current_inputs[k]:
            return "UNVERIFIED", "the skin-through-cloth record was measured on another build: %s changed since" % words[k]
    why = _receipt_problem(doc.get("dump_evidence"), inp)
    if why:
        return "UNVERIFIED", why
    m = doc.get("measurement") or {}
    if m.get("tool_sha256") != tool_identity():
        return "UNVERIFIED", "the skin-through-cloth record was made by another version of the measurement"
    if m.get("options") != DEFAULTS or m.get("pixel_m") != PIXEL_M or m.get("views") != len(views()):
        return "UNVERIFIED", "the skin-through-cloth record was made with other measurement settings"
    if not _finite(m.get("limit_cm2")) or m.get("limit_cm2") != LIMIT_CM2:
        return "UNVERIFIED", "the skin-through-cloth record carries another acceptance limit (%r) than the pipeline's (%s cm2): a report does not set its own limit" % (m.get("limit_cm2"), LIMIT_CM2)
    if list(m.get("required_poses") or []) != list(required):
        return "UNVERIFIED", "the skin-through-cloth record was made for another list of required poses"
    ev = doc.get("dump_evidence") or {}
    run = ev.get("run") or {}
    if not ev.get("files") or not ev.get("report") or not ev.get("run_record"):
        return "UNVERIFIED", "the skin-through-cloth record does not name the dump run it measured (files, report and run record)"
    if run.get("status") != "COMPLETED" or run.get("exit_code") != 0:
        return "UNVERIFIED", "the dump run behind the skin-through-cloth record did not complete"
    if run.get("candidate_sha256") != current_inputs.get("model"):
        return "UNVERIFIED", "the dump run behind the skin-through-cloth record was made on another model"
    for f in (ev["report"], ev["run_record"]):
        p = Path(f.get("path", ""))
        if not p.is_file() or _sha(p) != f.get("sha256"):
            return "UNVERIFIED", "the dump run's own record (%s) is missing or is not the one that was measured" % p.name
    poses = doc.get("poses") or {}
    lack = [p for p in required if p not in (ev.get("poses_in_report") or [])] + [p for p in required if (p + "_driven_body.f32") not in ev["files"] or (p + "_driven_V.f32") not in ev["files"]]
    if lack:
        return "UNVERIFIED", "the dump run did not produce every required pose: " + ", ".join(sorted(set(lack)))
    if not (doc.get("covered_at_rest") or {}).get("triangles"):
        return "UNVERIFIED", "the skin-through-cloth record found no covered skin at rest: nothing was measured"
    unmeasured = [p for p in required if not isinstance((poses.get(p) or {}).get("through_cloth"), dict) or "worst_view_projected_cm2" not in poses[p]["through_cloth"]]
    if unmeasured:
        return "UNVERIFIED", "required poses carry no measurement: " + ", ".join(unmeasured)
    invalid = [p for p, r in poses.items() if not isinstance((r or {}).get("through_cloth"), dict) or not _finite(r["through_cloth"].get("worst_view_projected_cm2")) or r["through_cloth"]["worst_view_projected_cm2"] < 0]
    if invalid:
        return "UNVERIFIED", "poses carry a measurement that is not a finite, non-negative number: " + ", ".join(sorted(invalid))
    status, bad = verdict({"poses": poses}, LIMIT_CM2)
    if status == "FAIL":
        return "FAIL", "; ".join(bad)[:700]
    if status != CLEAN:
        return "UNVERIFIED", "; ".join(bad)[:400] or "no verdict"
    return "PASS", None


def render(dump_dir, result, pose, out_png, view_name=None):
    """A flat picture of one pose from its worst view: cloth green, skin lilac, covered skin seen through cloth red.  For a person to look at; not a measurement."""
    import cv2
    D = Path(dump_dir)
    g = json.loads((D / "geometry.json").read_text(encoding="utf-8"))
    Tg = np.array(g["triangles"], dtype=np.int64).reshape(-1, 3); Tb = np.array(g["body_triangles"], dtype=np.int64).reshape(-1, 3)
    Pg, Pb = _f32(D / (pose + "_driven_V.f32")), _f32(D / (pose + "_driven_body.f32"))
    r0 = result["poses"][pose]
    name = view_name or r0["through_cloth"]["worst_view"] or "az000_el+00"
    _, d, r, u = next(v for v in views() if v[0] == name)
    red = np.zeros(len(Tb), bool); red[r0.get("_through_index", [])] = True
    gx, gy, gz, _ = _samples(Pg, Tg, r, u, d); bx, by, bz, bt = _samples(Pb, Tb, r, u, d)
    x0, y0 = min(gx.min(), bx.min()), min(gy.min(), by.min())
    W = int((max(gx.max(), bx.max()) - x0) / PIXEL_M) + 2; H = int((max(gy.max(), by.max()) - y0) / PIXEL_M) + 2
    gp = ((gy - y0) / PIXEL_M).astype(np.int64) * W + ((gx - x0) / PIXEL_M).astype(np.int64)
    bp = ((by - y0) / PIXEL_M).astype(np.int64) * W + ((bx - x0) / PIXEL_M).astype(np.int64)
    zg = np.full(W * H, -np.inf); np.maximum.at(zg, gp, gz); zb = np.full(W * H, -np.inf); np.maximum.at(zb, bp, bz)
    img = np.zeros((W * H, 3), np.uint8)
    img[np.isfinite(zg)] = (40, 110, 40)
    front = np.isfinite(zb) & (zb > zg + DEFAULTS["bias_m"])
    img[front] = (200, 150, 200)
    win = (bz >= zb[bp] - 1e-9) & front[bp] & red[bt]
    img[bp[win]] = (0, 0, 255)
    cv2.imwrite(str(out_png), img.reshape(H, W, 3)[::-1])
    return name


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dump"); ap.add_argument("--out"); ap.add_argument("--pose", action="append"); ap.add_argument("--limit-cm2", type=float, default=1.0)
    a = ap.parse_args(argv)
    res = measure(a.dump, a.pose)
    status, bad = verdict(res, a.limit_cm2)
    res["verdict"] = {"status": status, "limit_cm2": a.limit_cm2, "problems": bad}
    if a.out:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        for p, r in res["poses"].items():
            if r["through_cloth"]["worst_view"]:
                render(a.dump, res, p, out / ("%s_%s.png" % (p, r["through_cloth"]["worst_view"])))
    for r in res["poses"].values():
        r.pop("_through_index", None)
    if a.out:
        (Path(a.out) / "skin-showthrough.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(status)
    for b in bad:
        print("  " + b)
    return 0 if status == CLEAN else 1


if __name__ == "__main__":
    raise SystemExit(main())
