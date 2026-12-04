"""Region-generic derivation entry points with torso as the first adapter."""
from __future__ import annotations

import hashlib
import importlib
import inspect

import numpy as np


class RegionDeriveRefused(RuntimeError):
    pass


REQUIRED_STEP_SIGNATURE = (
    "source_authority.resolve",
    "contract_skin_mask",
    "extract_exposed_region",
    "rim_lock",
    "collapse_decimate",
    "exact_shrinkwrap",
    "snap_then_split_cuts",
    "region_retopo_transitions",
    "capped_collars",
    "zone_report",
)


_TORSO_STEPS = (
    ("factory.source_authority", "resolve"),
    ("factory.avatar.c5_torso", "skin_mask"),
    ("factory.avatar.c5_derive", "extract_exposed_region"),
    ("factory.avatar.region_derive", "rim_lock"),
    ("factory.avatar.region_derive", "collapse_decimate"),
    ("factory.avatar.region_derive", "pin_to_source"),
    ("factory.avatar.region_derive", "snap_then_split_plane_tri"),
    # Bind the checked bridge entry point, not its unchecked strip primitive.
    # The bridge refuses opposite winding and displaced seams before it can
    # schedule faces, which makes the M8 loop contract part of every receipt.
    ("factory.avatar.region_derive", "scheduled_rim_bridge"),
    ("factory.avatar.c5_derive", "capped_tail_socket"),
    ("factory.avatar.c5_derive", "zone_report"),
)


def _module_sha256(module_name: str) -> str:
    module = importlib.import_module(module_name)
    path = inspect.getsourcefile(module)
    if not path:
        raise RegionDeriveRefused(f"cannot bind module bytes for {module_name}")
    with open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def _require_torso(region: str):
    if str(region) != "torso-back-pelvis":
        raise RegionDeriveRefused(
            f"no registered derivation for region {region!r}")


def step_signature(region: str) -> list[dict]:
    _require_torso(region)
    rows = []
    for step, (module_name, function_name) in zip(
            REQUIRED_STEP_SIGNATURE, _TORSO_STEPS):
        module = importlib.import_module(module_name)
        if not callable(getattr(module, function_name, None)):
            raise RegionDeriveRefused(
                f"derivation step {step} does not resolve to "
                f"{module_name}.{function_name}")
        rows.append({
            "step": step,
            "module": module_name,
            "function": function_name,
            "module_sha256": _module_sha256(module_name),
        })
    return rows


def step_signature_problems(region: str, receipt: dict) -> list[str]:
    """Compare ordered names, functions and live module bytes exactly."""
    got = receipt.get("step_signature")
    if not isinstance(got, list):
        return ["derivation receipt has no ordered region-pipeline step_signature"]
    expected = step_signature(region)
    if got == expected:
        return []
    problems = []
    if [row.get("step") for row in got if isinstance(row, dict)] != [row["step"] for row in expected]:
        problems.append("derivation step names are missing, reordered or foreign")
    for index, want in enumerate(expected):
        have = got[index] if index < len(got) and isinstance(got[index], dict) else {}
        for field in ("module", "function", "module_sha256"):
            if have.get(field) != want[field]:
                problems.append(
                    f"derivation step {want['step']}: {field} is "
                    f"{have.get(field)!r}, need {want[field]!r}")
    return problems



def _legacy():
    """Lazy access to low-level mesh primitives during the bounded lift."""
    return importlib.import_module("factory.avatar.c5_derive")


def collapse_sliver_faces(V, F, rest=None, min_cross=1e-9):
    """Collapse isolated numerical slivers without moving a boundary polyline.

    A shortest edge joining an interior vertex to a boundary vertex collapses
    *into* the boundary vertex.  Boundary-to-boundary edges are never changed.
    This removes normals that become unstable when the delivery plan is stored
    as float32 while retaining the source-derived rim itself exactly.
    """
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).copy()
    rest = V.copy() if rest is None else np.asarray(rest, float)
    collapsed = 0
    for _ in range(32):
        boundary = set(v for loop in _legacy().boundary_loops_tri(F) for v in loop)
        cross = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        candidates = np.flatnonzero(cross < min_cross)
        replacement = None
        for fi in candidates:
            face = F[fi]
            edges = sorted((float(np.linalg.norm(V[a] - V[b])), int(a), int(b))
                           for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])))
            for _length, a, b in edges:
                if a in boundary and b in boundary:
                    continue
                replacement = (b, a) if a in boundary else ((a, b) if b in boundary else (b, a))
                break
            if replacement:
                break
        if replacement is None:
            break
        remove, keep = replacement
        F[F == remove] = keep
        valid = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
        F = F[valid]
        collapsed += 1
    V2, F2, used = _legacy().compact(V, F)
    return V2, F2, rest[used], {"collapsed_vertices": collapsed, "min_cross_m2": float(min_cross)}


def snap_then_split_plane_tri(V, F, ids, *, centre, normal, keep,
                              snap_epsilon_m=0.0005,
                              discard_short_edge_m=0.0002):
    """Clip triangles only after snapping the source rim to its cut plane.

    Vertices within ``snap_epsilon_m`` are projected onto the plane first, so
    the cutter reuses them instead of creating a second almost-coincident rim.
    Only edges with endpoints strictly on opposite sides are split.  The
    forbidden side is discarded; any sub-``discard_short_edge_m`` segment on
    that discarded side disappears with it and is counted as collapsed.  The
    returned ring is the exact boundary produced by this construction.
    """
    V = np.asarray(V, float).copy()
    F = np.asarray(F, np.int64)
    ids = np.asarray(ids, np.int64)
    centre = np.asarray(centre, float)
    normal = np.asarray(normal, float)
    normal /= max(float(np.linalg.norm(normal)), 1e-18)
    signed = (V - centre) @ normal
    snap = np.abs(signed) <= float(snap_epsilon_m)
    V[snap] -= signed[snap, None] * normal
    signed[snap] = 0.0
    score = signed if keep == "pos" else -signed
    if keep not in ("pos", "neg"):
        raise ValueError("keep must be 'pos' or 'neg'")

    new_vertices = [point.copy() for point in V]
    split_cache = {}
    split_count = 0
    collapsed_discard = 0

    def intersection(a, b):
        nonlocal split_count, collapsed_discard
        if score[a] == 0.0:
            return int(a)
        if score[b] == 0.0:
            return int(b)
        key = (min(int(a), int(b)), max(int(a), int(b)))
        if key not in split_cache:
            t = signed[a] / (signed[a] - signed[b])
            point = V[a] + (V[b] - V[a]) * t
            point -= ((point - centre) @ normal) * normal
            new_vertices.append(point)
            split_cache[key] = len(new_vertices) - 1
            split_count += 1
            discard = a if score[a] < 0 else b
            if float(np.linalg.norm(point - V[discard])) < discard_short_edge_m:
                collapsed_discard += 1
        return split_cache[key]

    output_faces, output_ids = [], []
    for face, parent_id in zip(F.tolist(), ids.tolist()):
        polygon = []
        for index, b in enumerate(face):
            a = face[index - 1]
            a_inside = score[a] >= 0.0
            b_inside = score[b] >= 0.0
            if b_inside:
                if not a_inside:
                    polygon.append(intersection(a, b))
                polygon.append(int(b))
            elif a_inside:
                polygon.append(intersection(a, b))
        deduped = []
        for vertex in polygon:
            if not deduped or deduped[-1] != vertex:
                deduped.append(vertex)
        if len(deduped) > 1 and deduped[0] == deduped[-1]:
            deduped.pop()
        if len(set(deduped)) < 3:
            continue
        for index in range(1, len(deduped) - 1):
            tri = [deduped[0], deduped[index], deduped[index + 1]]
            if len(set(tri)) == 3:
                output_faces.append(tri)
                output_ids.append(parent_id)

    vertices2 = np.asarray(new_vertices, float)
    faces2 = np.asarray(output_faces, np.int64)
    used = np.unique(faces2)
    remap = -np.ones(len(vertices2), np.int64)
    remap[used] = np.arange(len(used))
    vertices3 = vertices2[used]
    faces3 = remap[faces2]
    on_plane = np.abs((vertices3 - centre) @ normal) <= 1e-12
    edge_counts = {}
    for tri in faces3:
        for a, b in zip(tri, np.roll(tri, -1)):
            key = tuple(sorted((int(a), int(b))))
            edge_counts[key] = edge_counts.get(key, 0) + 1
    ring = sorted({vertex for edge, count in edge_counts.items() if count == 1
                   for vertex in edge if on_plane[vertex]})
    minimum_edge = min((float(np.linalg.norm(vertices3[a] - vertices3[b]))
                        for edge in edge_counts for a, b in [edge]),
                       default=float("inf"))
    report = {
        "method": "snap-then-split",
        "snap_epsilon_mm": float(snap_epsilon_m * 1000.0),
        "discard_short_edge_mm": float(discard_short_edge_m * 1000.0),
        "snapped_source_vertices": int(snap.sum()),
        "split_crossing_edges": int(split_count),
        "discard_short_edges_collapsed": int(collapsed_discard),
        "ring_vertices": int(len(ring)),
        "minimum_output_edge_mm": float(minimum_edge * 1000.0),
        "cut_fragments": int(sum(
            1 for tri in faces3
            if np.all(np.abs((vertices3[tri] - centre) @ normal) <= 1e-12))),
    }
    return vertices3, faces3, np.asarray(output_ids, np.int64), ring, report


def rim_lock(V, F, tol=0.0004):
    """Seq 51: simplify the feature polylines FIRST - the region's rim loops are Douglas-Peucker simplified (tol m) and only the surviving vertices are locked for the collapse decimation (never a dense feature set)."""
    lock = np.zeros(len(V), bool)
    n_rim = 0
    for lp in _legacy().boundary_loops_tri(F):
        n_rim += len(lp)
        for k in _legacy().simplify_loop(V[lp], tol):
            lock[lp[k]] = True
    return lock, n_rim


def collapse_decimate(V, F, lock, target_faces):
    """Deterministic short-edge collapse decimation with immutable feature vertices.

    Each pass selects a disjoint set of the shortest eligible mesh edges and
    collapses each pair to its midpoint.  Boundary/feature vertices supplied by
    ``rim_lock`` are never endpoints, so their positions and identities survive.
    This is the host-side planning operation; Blender is not launched before the
    seq-47 receipt and launch gate exist.
    """
    V, F, lock = np.asarray(V, float).copy(), np.asarray(F, np.int64).copy(), np.asarray(lock, bool).copy()
    start_v, start_f = len(V), len(F)
    passes = collapses = 0
    while len(F) > target_faces:
        edges = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        eligible = edges[~lock[edges].any(axis=1)]
        if not len(eligible):
            raise RuntimeError(f"edge collapse cannot reach target {target_faces}: every remaining edge touches a locked feature vertex ({len(F)} faces remain)")
        order = np.argsort(np.linalg.norm(V[eligible[:, 0]] - V[eligible[:, 1]], axis=1), kind="stable")
        # An interior edge normally removes two triangles.  Select modest batches
        # so the manifold cleanup cannot overshoot the requested budget badly.
        want = max(1, min(len(eligible), (len(F) - target_faces + 1) // 2))
        used = np.zeros(len(V), bool)
        chosen = []
        vf = [[] for _ in range(len(V))]
        for fi, face in enumerate(F):
            for v in face:
                vf[int(v)].append(fi)

        def link_ok(a, b):
            """Preserve the triangle-manifold link while merging ``b`` into ``a``.

            The former batch collapse checked only geometry.  Two individually
            plausible collapses could therefore create a bow-tie; the later
            ``make_manifold`` call repaired that by deleting faces, which opened
            the ten rev-4f holes.  The link condition is the topological part of
            a legal edge collapse: the endpoints may share only the vertices
            opposite faces incident to their common edge.
            """
            fa, fb = set(vf[a]), set(vf[b])
            incident = fa & fb
            if len(incident) not in (1, 2):
                return False
            neighbours_a = {int(v) for fi in fa for v in F[fi]
                            if int(v) not in (a, b)}
            neighbours_b = {int(v) for fi in fb for v in F[fi]
                            if int(v) not in (a, b)}
            opposite = {int(v) for fi in incident for v in F[fi]
                        if int(v) not in (a, b)}
            return neighbours_a & neighbours_b == opposite

        def safe(a, b):
            q = (V[a] + V[b]) * 0.5
            for fi in set(vf[a]) | set(vf[b]):
                f = F[fi]
                if a in f and b in f:  # this triangle is intentionally removed
                    continue
                old = V[f]
                repl = old.copy()
                repl[f == a] = q
                repl[f == b] = q
                no = np.cross(old[1] - old[0], old[2] - old[0])
                nn = np.cross(repl[1] - repl[0], repl[2] - repl[0])
                lo, ln = np.linalg.norm(no), np.linalg.norm(nn)
                if ln < 1e-12 or lo < 1e-12 or float(no @ nn) / (lo * ln) < 0.2:
                    return False
            return True

        for k in order:
            a, b = map(int, eligible[k])
            neighbourhood = {a, b}
            neighbourhood.update(int(v) for fi in vf[a] for v in F[fi])
            neighbourhood.update(int(v) for fi in vf[b] for v in F[fi])
            if (used[a] or used[b] or not link_ok(a, b) or
                    not safe(a, b)):
                continue
            # Keep later endpoints out of every already-selected endpoint's
            # one-ring.  The post-batch topology check remains authoritative
            # and refuses the batch rather than deleting faces if interactions
            # through a shared third neighbour still invalidate the surface.
            used[list(neighbourhood)] = True
            chosen.append((a, b))
            if len(chosen) >= want:
                break
        if not chosen:
            raise RuntimeError(f"edge collapse cannot reach target {target_faces}: no disjoint eligible edge ({len(F)} faces remain)")
        parent = np.arange(len(V), dtype=np.int64)
        for a, b in chosen:
            V[a] = (V[a] + V[b]) * 0.5
            parent[b] = a
        F = parent[F]
        keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
        F = F[keep]
        faults = _legacy().directed_edge_faults(F)
        if faults["same_direction_twice"] or faults["non_manifold_edges"]:
            raise RuntimeError(
                "topology-safe edge collapse produced an invalid batch; "
                "refusing instead of deleting faces")
        V, F, ids = _legacy().compact(V, F)
        lock = lock[ids]
        passes += 1
        collapses += len(chosen)
    return V, F, lock, {"method": "deterministic_short_edge_collapse", "passes": passes,
                         "collapses": collapses, "vertices_before": start_v,
                         "vertices_after": int(len(V)), "faces_before": start_f,
                         "faces_after": int(len(F)), "target_faces": int(target_faces),
                         "topology_guard": "edge-link, endpoint-separated batch, refuse invalid topology",
                         "cleanup_deleted_faces": 0}


def pin_to_source(SS, Vdec, Fdec, levels=1, relax_passes=6):
    """Pin the decimated surface to the source, subdivide `levels` time(s) and pin again, so EVERY vertex lies on the extracted source surface.  Returns (V_pinned, F, V_before_final_pin, stats)."""
    F0 = _legacy().make_manifold(Fdec)
    V0, F0, _ = _legacy().compact(Vdec, F0)
    Vp, d_first, _ = SS.closest(V0, k=24, normals=_legacy().tri_vertex_normals(V0, F0), min_dot=0.2, retain_if_unmatched=True)
    pre = Vp
    for _ in range(levels):
        pre, F0 = _legacy().subdivide_tri(Vp, F0)
        Vp, _, _ = SS.closest(pre, k=24, normals=_legacy().tri_vertex_normals(pre, F0), min_dot=0.2, retain_if_unmatched=True)
    # tangential relaxation: collapse decimation leaves skinny / folded triangles where the rim is locked; relax the INTERIOR vertices (Taubin) and re-pin to the source after every pass, so the relaxed surface is still on the source
    rim = np.zeros(len(Vp), bool)
    for lp in _legacy().boundary_loops_tri(F0):
        rim[lp] = True
    for _ in range(relax_passes):
        Vp = _legacy().taubin_tri(Vp, F0, ~rim, iters=3)
        Vp, _, _ = SS.closest(Vp, k=24, normals=_legacy().tri_vertex_normals(Vp, F0), min_dot=0.2, retain_if_unmatched=True)
    return Vp, F0, pre, {"decimated_to_source_mean_mm": round(float(d_first.mean()) * 1000, 4), "decimated_to_source_max_mm": round(float(d_first.max()) * 1000, 3), "relaxation": f"{relax_passes} x (Taubin 3 on interior vertices, re-pinned to the source)"}



def _retopo():
    return importlib.import_module("factory.avatar.region_retopo")


def scheduled_rim_bridge(upper, lower) -> dict:
    """Validate the non-negotiable loop contract before strip scheduling.

    Construction may explicitly normalize a loop before calling this.  The
    generic bridge itself refuses opposite winding or a seam that is not the
    measured +Y back-midline point, so a caller can never silently twist it.
    """
    upper = np.asarray(upper, float)
    lower = np.asarray(lower, float)
    upper_winding = _retopo().loop_winding_z(upper)
    lower_winding = _retopo().loop_winding_z(lower)
    if upper_winding["sign"] != lower_winding["sign"]:
        raise ValueError("loop_direction_mismatch")
    if _retopo().back_midline_index(upper) != 0 or _retopo().back_midline_index(lower) != 0:
        raise ValueError("loop_seam_position_mismatch")
    return {
        "same_direction": True,
        "upper_winding": upper_winding,
        "lower_winding": lower_winding,
        "upper_s0": upper[0].tolist(),
        "lower_s0": lower[0].tolist(),
    }


def build_plan(region: str, *args, **kwargs):
    _require_torso(region)
    from factory.avatar import c5_torso
    return c5_torso.build_plan(*args, **kwargs)


def plan_arrays(region: str, plan: dict) -> dict:
    _require_torso(region)
    from factory.avatar import c5_torso
    return c5_torso.plan_arrays(plan)
