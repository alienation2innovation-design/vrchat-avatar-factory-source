"""Rim gates for the validated eye apertures of a Relay carrier (host only, numpy + scipy, no Blender / Unity).

Skin continuity (face_fidelity continuity definition v2) compares SKIN to skin and therefore excludes the aperture interior and its guard band.  What happens AT the aperture
is judged here, by six separate gates, each reported on its own, per eye, from the carrier GEOMETRY itself (never from a render):

    closed_manifold_loop     exactly one closed boundary loop lies on the validated opening; no open / branching / non-manifold rim vertices or edges; the loop IS the declared opening
    depth_profile            the rim loop's depth along the eye-forward axis follows a smooth (quadratic) profile: bounded residual range and bounded vertex-to-vertex step
    outward_orientation      no face incident to the rim winds inward (against the eye-forward direction)
    reversed_triangles       no triangle near the aperture winds against its own vertex normals
    exposed_cap              no front-facing triangle covers the aperture interior closer than the declared minimum interior depth behind the rim surface
    rim_to_skin_transition   the rim does not step away from the adjacent skin band by more than the declared step, and the skin band holds no open (crack) edge

The aperture is taken from the topology JSON exactly as factory.qa.face_masks does (opening polygon = the interface's own opening vertices, eye frame = views.source), so the
transition mask, the guard band and these gates all describe the SAME validated aperture.  The limits live in GATE_SPEC, are hashed (``spec_sha256``) and are DECLARED from the
topology / interface spec (the opening tolerances the topology already records), not tuned on any measured candidate.  This module emits numbers and violated keys; it is a measurement
aid and approves nothing.  ``reader_problems`` re-derives every number from the bound carrier GLB and topology JSON.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from factory.qa import face_fidelity as FF
from factory.qa import face_masks as FM

SCHEMA = "relay-rim-gates/1"
TOOL_VERSION = "1"
SENTINEL = 1.0e6                      # the number of a quantity that could not be measured because its structure is absent (never a pass)

# DECLARED, hashed, not calibrated on any candidate.  rim_match_mm = the topology's opening_on_loop_tolerance_mm (0.5); the opening deviation bound = its opening_on_boundary_tolerance_mm (1.0); the depth step bound is that same
# tolerance; the skin band and neighbourhood are multiples of the mask rim width (face_masks.RIM_OUT_MM).  Status: DECLARED_UNRATIFIED -- Gary / the Lead may change a limit, which
# changes spec_sha256 and so voids every receipt that recorded the old one.
GATE_SPEC = {
    "status": "DECLARED_UNRATIFIED",
    "near_mm": 6.0,                   # neighbourhood of the opening polygon (eye plane) the gates inspect
    "rim_match_mm": 0.5,              # a vertex belongs to the rim when it lies within this of the declared opening polygon (the topology's opening_on_loop_tolerance_mm)
    "skin_band_mm": 3.0,              # the skin band beyond the rim used for the rim-to-skin comparison
    "interior_min_depth_mm": 1.0,     # an interior surface seen through the aperture must lie at least this far behind the rim surface
    "gates": {
        "closed_manifold_loop": {"rim_boundary_loops": ["eq", 1], "rim_open_vertices": ["max", 0], "rim_nonmanifold_edges": ["max", 0], "rim_declared_deviation_mm": ["max", 1.0]},
        "depth_profile": {"rim_depth_residual_range_mm": ["max", 2.0], "rim_depth_step_max_mm": ["max", 1.0]},
        "outward_orientation": {"rim_inward_face_fraction": ["max", 0.0]},
        "reversed_triangles": {"reversed_triangles": ["max", 0]},
        "exposed_cap": {"exposed_cap_triangles": ["max", 0]},
        "rim_to_skin_transition": {"rim_skin_step_max_mm": ["max", 1.5], "skin_band_open_edges": ["max", 0]},
    },
}
SIDES = FM.EYES


class RimRefused(FF.FidelityRefused):
    """The rim gates cannot be measured (unbound / unreadable input).  Never a number."""


def _canon(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def spec_sha256(spec=None) -> str:
    return _canon(spec or GATE_SPEC)


def spec_problems(spec) -> list:
    if not isinstance(spec, dict) or not isinstance(spec.get("gates"), dict) or set(spec["gates"]) != set(GATE_SPEC["gates"]):
        return ["the rim gate spec does not define exactly the six gates"]
    out = []
    for g, keys in spec["gates"].items():
        if set(keys) != set(GATE_SPEC["gates"][g]):
            out.append(f"gate {g!r} keys differ from the declared set")
        for k, (op, lim) in keys.items():
            if op not in ("max", "eq") or not isinstance(lim, (int, float)) or isinstance(lim, bool):
                out.append(f"gate {g!r} key {k!r} has no numeric declared limit")
    for k in ("near_mm", "rim_match_mm", "skin_band_mm", "interior_min_depth_mm"):
        if not isinstance(spec.get(k), (int, float)) or isinstance(spec.get(k), bool) or not spec[k] > 0:
            out.append(f"spec {k} is not a positive number")
    return out


def _r(x, nd=9):
    return round(float(x), nd)


# ------------------------------------------------------------------ geometry helpers
def _edges(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    return u, cnt


def _face_normals(P, F):
    g = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n = np.linalg.norm(g, axis=1, keepdims=True)
    return g / np.where(n == 0, 1.0, n), 0.5 * n[:, 0]


def _components(nodes, edges):
    parent = {int(v): int(v) for v in nodes}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    comps = {}
    for v in parent:
        comps.setdefault(find(v), []).append(v)
    return list(comps.values())


def _cycle_order(comp, edges):
    """Vertices of one boundary component in traversal order (it is a simple cycle when every vertex has degree 2)."""
    adj = {}
    for a, b in edges:
        if int(a) in comp and int(b) in comp:
            adj.setdefault(int(a), []).append(int(b))
            adj.setdefault(int(b), []).append(int(a))
    start = min(comp)
    order, prev, cur = [start], None, start
    for _ in range(len(comp) + 1):
        nxt = [x for x in adj.get(cur, []) if x != prev]
        if not nxt:
            break
        prev, cur = cur, nxt[0]
        if cur == start:
            break
        order.append(cur)
    return order


def _quad_design(x, y):
    """Smooth rim-surface model [1, x, y, xy, x^2].  The rim loop is (close to) an ellipse, on which 1, x^2 and y^2 are linearly dependent, so y^2 is deliberately NOT a column (a
    six-term fit is rank deficient on the loop and extrapolates wildly into the aperture); the residual to this model is the depth-profile measurement."""
    return np.stack([np.ones_like(x), x, y, x * y, x * x], 1)


def measure_side(P, F, N, geom, spec) -> dict:
    """The rim-gate numbers for ONE eye.  P / N in the SOURCE frame (positions (V,3) metres), F (M,3), geom = face_masks.eye_geometry()[side]."""
    c, nfront, ax, up = geom["centre"], geom["normal"], geom["axis"], geom["up"]
    poly = geom["poly_mm"]
    rel = (P - c) * 1000.0
    lx, ly, dz = rel @ ax, rel @ up, rel @ nfront
    lo_b, hi_b = poly.min(0) - spec["near_mm"] - 1.0, poly.max(0) + spec["near_mm"] + 1.0
    cand = np.flatnonzero((lx >= lo_b[0]) & (lx <= hi_b[0]) & (ly >= lo_b[1]) & (ly <= hi_b[1]))
    sd = np.full(len(P), np.inf)
    if len(cand):
        s, _u, _l = FM._poly_fields(poly, lx[cand], ly[cand])
        sd[cand] = s
    # only the front hemisphere of the eye frame belongs to this aperture (the head's far side projects onto the same plane position)
    sd[dz < -(spec["near_mm"] + 20.0)] = np.inf
    gn, ga = _face_normals(P, F)
    edges, cnt = _edges(F)
    used = np.zeros(len(P), bool)
    used[np.unique(F)] = True
    rim_v = used & (np.abs(sd) <= spec["rim_match_mm"])
    near_v = used & (sd <= spec["near_mm"])
    # --- closed_manifold_loop
    bnd = edges[cnt == 1]
    rim_edges = bnd[rim_v[bnd[:, 0]] & rim_v[bnd[:, 1]]] if len(bnd) else bnd
    nm = edges[(cnt > 2) & near_v[edges[:, 0]] & near_v[edges[:, 1]]]
    rim_nodes = np.unique(rim_edges) if len(rim_edges) else np.zeros(0, np.int64)
    deg = {}
    for a, b in rim_edges:
        deg[int(a)] = deg.get(int(a), 0) + 1
        deg[int(b)] = deg.get(int(b), 0) + 1
    comps = _components(rim_nodes, rim_edges) if len(rim_nodes) else []
    open_v = sum(1 for v in rim_nodes if deg.get(int(v), 0) != 2)
    loops = len(comps)
    if len(rim_nodes):
        d = np.linalg.norm(geom["points"][:, None, :] - P[rim_nodes][None, :, :], axis=2).min(1) * 1000.0
        dev = float(d.max())
    else:
        dev = SENTINEL
    num = {"rim_boundary_loops": loops, "rim_open_vertices": int(open_v), "rim_nonmanifold_edges": int(len(nm)), "rim_declared_deviation_mm": _r(dev)}
    # --- depth_profile: the rim vertices (every used vertex on the declared opening), ordered by angle around the opening, against a smooth rim-surface model.  Independent of the
    # closed_manifold_loop gate: a broken loop does not hide a wrong profile, and a wrong profile does not hide a broken loop.
    rim_idx = np.flatnonzero(rim_v)
    rim_surface = None
    if len(rim_idx) >= 8:
        ang = np.arctan2(ly[rim_idx] - poly[:, 1].mean(), lx[rim_idx] - poly[:, 0].mean())
        o = rim_idx[np.argsort(ang)]
        x, y, z = lx[o], ly[o], dz[o]
        A = _quad_design(x, y)
        rim_surface, *_ = np.linalg.lstsq(A, z, rcond=None)
        num["rim_depth_residual_range_mm"] = _r(np.ptp(z - A @ rim_surface))
        num["rim_depth_step_max_mm"] = _r(np.abs(np.diff(np.append(z, z[0]))).max())
    else:
        num["rim_depth_residual_range_mm"] = SENTINEL
        num["rim_depth_step_max_mm"] = SENTINEL
    # --- outward_orientation: faces incident to the rim must not wind against the eye-forward direction
    rim_set = rim_v
    inc = rim_set[F].any(1)
    num["rim_inward_face_fraction"] = _r(float((gn[inc] @ nfront < 0).mean())) if inc.any() else SENTINEL
    # --- reversed_triangles: near the aperture, winding opposes the mean of the vertex normals
    nearf = near_v[F].any(1)
    vn = N[F].sum(1)
    rev = (np.einsum("ij,ij->i", gn, vn) < 0) & nearf
    num["reversed_triangles"] = int(rev.sum())
    # --- exposed_cap: front-facing triangle centroids inside the opening, closer than interior_min_depth_mm behind the rim surface
    cen = (rel[F[:, 0]] + rel[F[:, 1]] + rel[F[:, 2]]) / 3.0
    cx, cy, cz = cen @ ax, cen @ up, cen @ nfront
    inside = np.zeros(len(F), bool)
    cidx = np.flatnonzero((cx >= poly[:, 0].min()) & (cx <= poly[:, 0].max()) & (cy >= poly[:, 1].min()) & (cy <= poly[:, 1].max()))
    if len(cidx):
        s, _u, _l = FM._poly_fields(poly, cx[cidx], cy[cidx])
        inside[cidx] = s < 0
    surf = (_quad_design(cx, cy) @ rim_surface) if rim_surface is not None else np.zeros(len(F))
    exposed = inside & (gn @ nfront > 0) & (cz > surf - spec["interior_min_depth_mm"])
    num["exposed_cap_triangles"] = int(exposed.sum())
    # --- rim_to_skin_transition: the rim must continue the SKIN surface: depth of each rim vertex against a full quadratic fitted to the skin band just outside it
    skin_v = used & (sd > spec["rim_match_mm"]) & (sd <= spec["rim_match_mm"] + spec["skin_band_mm"])
    if len(rim_idx) and skin_v.sum() >= 12:
        sx, sy, sz = lx[skin_v], ly[skin_v], dz[skin_v]
        As = np.stack([np.ones_like(sx), sx, sy, sx * sy, sx * sx, sy * sy], 1)
        cs, *_ = np.linalg.lstsq(As, sz, rcond=None)
        rx, ry = lx[rim_idx], ly[rim_idx]
        pred = np.stack([np.ones_like(rx), rx, ry, rx * ry, rx * rx, ry * ry], 1) @ cs
        num["rim_skin_step_max_mm"] = _r(np.abs(dz[rim_idx] - pred).max())
    else:
        num["rim_skin_step_max_mm"] = SENTINEL
    band_b = bnd[(sd[bnd[:, 0]] > spec["rim_match_mm"]) & (sd[bnd[:, 0]] <= spec["near_mm"]) & (sd[bnd[:, 1]] > spec["rim_match_mm"]) & (sd[bnd[:, 1]] <= spec["near_mm"])] if len(bnd) else bnd
    num["skin_band_open_edges"] = int(len(band_b))
    return num


def judge(numbers: dict, spec=None) -> dict:
    """{gate: {'pass': bool, 'violations': [key...]}} for one eye's numbers against the declared limits.  A missing / non-numeric key is a violation (never a pass)."""
    spec = spec or GATE_SPEC
    out = {}
    for g, keys in spec["gates"].items():
        bad = []
        for k, (op, lim) in keys.items():
            v = numbers.get(k)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or (op == "max" and v > lim) or (op == "eq" and v != lim):
                bad.append(k)
        out[g] = {"pass": not bad, "violations": bad}
    return out


def measure(carrier, topology_json, *, to_source=None, spec=None) -> dict:
    """Rim-gate numbers for both eyes of a carrier GLB (path or face_fidelity mesh dict) against the topology JSON's validated apertures.  ``to_source`` = 4x4 carrier -> source frame."""
    spec = spec or GATE_SPEC
    bad = spec_problems(spec)
    if bad:
        raise RimRefused("; ".join(bad))
    mesh = FM.load_interface(carrier)
    M = np.eye(4) if to_source is None else np.asarray(to_source, float)
    geoms = FM.eye_geometry(mesh, topology_json, M)
    P = np.asarray(mesh["positions"], float) @ M[:3, :3].T + M[:3, 3]
    F = np.asarray(mesh["faces"], np.int64)
    N = np.asarray(mesh["normals"], float) @ M[:3, :3].T
    sides = {s: measure_side(P, F, N, geoms[s], spec) for s in SIDES}
    return {"schema": SCHEMA, "tool_version": TOOL_VERSION, "spec": spec, "spec_sha256": spec_sha256(spec), "sides": sides,
            "gates": {s: judge(sides[s], spec) for s in SIDES}}


def build_evidence(root, carrier_path, topology_path, *, to_source=None, spec=None) -> dict:
    """Receipt evidence ``rim_gates``: the numbers plus the bound inputs (carrier GLB, topology JSON, registration) so the reader can recompute them."""
    root = Path(root).resolve()
    res = measure(carrier_path, topology_path, to_source=to_source, spec=spec)
    M = np.eye(4) if to_source is None else np.asarray(to_source, float)
    rel = lambda p: Path(p).resolve().relative_to(root).as_posix()      # noqa: E731
    return {"schema": SCHEMA, "tool_version": TOOL_VERSION, "spec_sha256": res["spec_sha256"],
            "inputs": {"carrier": {"path": rel(carrier_path), "sha256": FF._file_sha(carrier_path)}, "topology": {"path": rel(topology_path), "sha256": FF._file_sha(topology_path)},
                       "to_source": [[_r(v, 12) for v in row] for row in M.tolist()]},
            "sides": res["sides"]}


# ------------------------------------------------------------------ the reader
def required(mdoc) -> bool:
    """Rim gates are mandatory where the frozen continuity definition is derived from validated apertures (face_masks), i.e. carries a mm guard band.  A pixel-space synthetic world
    has no aperture to gate."""
    d = ((mdoc or {}).get("continuity") or {}).get("definition")
    return isinstance(d, dict) and "guard_band_mm" in d


def reader_problems(repo_root, doc, mdoc, spec=None) -> list:
    """Recompute every rim-gate number from the bound carrier GLB and topology JSON; refuse any difference, an unbound / changed input, a carrier that is not the measured candidate, a
    changed spec, and report EACH violated gate individually (recomputed, never stored)."""
    spec = spec or GATE_SPEC
    ev = (doc.get("evidence") or {}).get("rim_gates")
    if ev is None:
        return ["the receipt carries no rim gates although the apertures are validated: rim gates UNMEASURED"] if required(mdoc) else []
    root = Path(repo_root)
    out = []
    if not isinstance(ev, dict) or ev.get("schema") != SCHEMA or ev.get("tool_version") != TOOL_VERSION:
        return ["the rim-gate evidence has another schema / tool version than this reader recomputes"]
    if ev.get("spec_sha256") != spec_sha256(spec):
        return ["the declared rim-gate spec changed since the measurement (spec_sha256 differs)"]
    inp = ev.get("inputs") or {}
    for key in ("carrier", "topology"):
        e = inp.get(key) or {}
        f = root / str(e.get("path", ""))
        if not f.is_file():
            out.append(f"the rim-gate {key} input is missing: UNMEASURED")
        elif FF._file_sha(f) != e.get("sha256"):
            out.append(f"the rim-gate {key} input changed since the measurement")
    if out:
        return out
    if inp["carrier"]["sha256"] != (doc.get("candidate") or {}).get("sha256"):
        return ["the rim-gate carrier is not the measured candidate (a foreign carrier)"]
    try:
        res = measure(root / inp["carrier"]["path"], root / inp["topology"]["path"], to_source=np.asarray(inp.get("to_source"), float), spec=spec)
    except (FF.FidelityRefused, ValueError, KeyError, OSError) as exc:
        return [f"the rim gates cannot be re-derived: {exc}"]
    if set(ev.get("sides") or {}) != set(SIDES):
        out.append("the rim-gate evidence does not cover both eyes")
    for s in SIDES:
        claimed = (ev.get("sides") or {}).get(s) or {}
        rec = res["sides"][s]
        if set(claimed) != set(rec) or any(not isinstance(claimed[k], (int, float)) or isinstance(claimed[k], bool) or abs(claimed[k] - rec[k]) > 1e-9 for k in rec if k in claimed):
            out.append(f"the {s} eye's rim-gate numbers are not what the bound carrier and topology measure (re-derived)")
        for g, v in res["gates"][s].items():
            if not v["pass"]:
                out.append(f"rim gate {g!r} fails for the {s} eye: {', '.join(f'{k}={rec[k]}' for k in v['violations'])} (recomputed)")
    return out
