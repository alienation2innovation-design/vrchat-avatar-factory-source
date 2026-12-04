"""Generic triangle-deformation check (collapse / inversion / stretch) and its fixture runner.

Region-independent: a Subject is a rest mesh, named absolute frames, triangles and
per-vertex boolean tags. Adapters build Subjects from a stage's own output;
`SUBJECT_ADAPTERS` maps a name stored in fixture.json to its loader. The focused
loop evaluates ONLY the neighbourhood of the recorded failures (by neutral
centroid distance), so it keeps working when a fix renumbers the topology.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from factory.iterate.failures import FailureRecord, sha256_file

DEFAULT_THRESHOLDS = dict(area_ratio_min=0.02, area_ratio_max=60.0, normal_dot_min=0.0, min_neutral_area_mm2=1.0e-3)


@dataclass
class Subject:
    rest: np.ndarray                       # (V,3) metres
    frames: dict                           # name -> (V,3) absolute positions, in evaluation order
    tris: np.ndarray                       # (T,3)
    group: np.ndarray                      # (T,) int
    group_names: tuple
    vertex_tags: dict = field(default_factory=dict)     # name -> (V,) bool
    vertex_side: np.ndarray | None = None  # -1 none, else index into side_names
    side_names: tuple = ("left", "right")
    meta: dict = field(default_factory=dict)


def evaluate(S: Subject, thr: dict, tri_ids=None):
    """-> dict of arrays over tri_ids (all if None): ar_min, nd_min, first_collapse, first_invert, ok, neutral_area_mm2."""
    ids = np.arange(len(S.tris)) if tri_ids is None else np.asarray(tri_ids, int)
    T = S.tris[ids]
    q0 = S.rest[T]
    n0 = np.cross(q0[:, 1] - q0[:, 0], q0[:, 2] - q0[:, 0])
    a0 = np.linalg.norm(n0, axis=1) / 2
    n0u = n0 / np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-30)
    ar_min = np.full(len(T), np.inf)
    nd_min = np.full(len(T), np.inf)
    fc = np.full(len(T), -1)
    fi = np.full(len(T), -1)
    for k, (name, P) in enumerate(S.frames.items()):
        q = P[T]
        nt = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        ar = np.linalg.norm(nt, axis=1) / 2 / np.maximum(a0, 1e-30)
        nd = (nt * n0u).sum(1) / np.maximum(np.linalg.norm(nt, axis=1), 1e-30)
        fc = np.where((fc < 0) & (ar < thr["area_ratio_min"]), k, fc)
        fi = np.where((fi < 0) & (nd < thr["normal_dot_min"]), k, fi)
        ar_min = np.minimum(ar_min, ar)
        nd_min = np.minimum(nd_min, nd)
    ok = a0 * 1e6 >= thr["min_neutral_area_mm2"]
    return dict(ids=ids, ar_min=ar_min, nd_min=nd_min, first_collapse=fc, first_invert=fi, ok=ok, neutral_area_mm2=a0 * 1e6)


def failing_mask(ev: dict, thr: dict):
    return ev["ok"] & ((ev["ar_min"] < thr["area_ratio_min"]) | (ev["nd_min"] < thr["normal_dot_min"]))


def _tri_tags(S: Subject, ids) -> dict:
    T = S.tris[ids]
    return {name: tag[T].any(1) for name, tag in S.vertex_tags.items()}


def extract_failures(S: Subject, thr: dict, tri_ids=None) -> tuple[list[FailureRecord], dict]:
    """FailureRecords (one per category/side/group) + the per-triangle table."""
    ev = evaluate(S, thr, tri_ids)
    bad = failing_mask(ev, thr)
    names = list(S.frames)
    rows = []
    tags = _tri_tags(S, ev["ids"])
    for j in np.flatnonzero(bad):
        t = int(ev["ids"][j])
        vs = S.tris[t]
        side = None
        if S.vertex_side is not None:
            sv = S.vertex_side[vs]
            sv = sv[sv >= 0]
            if len(sv):
                side = S.side_names[int(np.bincount(sv).argmax())]
        if side is None:
            side = "left" if S.rest[vs][:, 0].mean() > 0 else "right"     # basis: neutral centroid x sign (recorded)
        cats = []
        if ev["ar_min"][j] < thr["area_ratio_min"]:
            cats.append(("triangle_collapse", ev["first_collapse"][j]))
        if ev["nd_min"][j] < thr["normal_dot_min"]:
            cats.append(("triangle_inversion", ev["first_invert"][j]))
        for cat, fr in cats:
            rows.append(dict(id=t, category=cat, side=side, group=S.group_names[int(S.group[t])],
                             first_failing_frame=names[int(fr)] if fr >= 0 else None,
                             area_ratio=float(ev["ar_min"][j]), normal_dot=float(ev["nd_min"][j]),
                             neutral_area_mm2=float(ev["neutral_area_mm2"][j]),
                             adjacency={k: bool(v[j]) for k, v in tags.items()}))
    recs = []
    for key in sorted({(r["category"], r["side"], r["group"]) for r in rows}):
        sel = [r for r in rows if (r["category"], r["side"], r["group"]) == key]
        recs.append(FailureRecord(category=key[0], ids=sorted(r["id"] for r in sel), side=key[1], region=key[2],
                                  frame=min((r["first_failing_frame"] for r in sel if r["first_failing_frame"]), default=None,
                                            key=lambda f: names.index(f)),
                                  details={"triangles": sel}))
    return recs, {"rows": rows, "n_failing_triangles": len({r["id"] for r in rows})}


def neighbourhood(S: Subject, centroids: np.ndarray, radius: float) -> np.ndarray:
    from scipy.spatial import cKDTree
    c = S.rest[S.tris].mean(1)
    d, _ = cKDTree(np.asarray(centroids)).query(c, k=1)
    return np.flatnonzero(d <= radius)


# ----------------------------------------------------------------- adapters

def load_eye_author_npz(path) -> Subject:
    """relay-eye-author.npz: rest_positions + per-frame morph DELTAS, tris in 4 groups (read only)."""
    z = np.load(path)
    rest = z["rest_positions"].astype(float)
    parts = [z["budget_tris"], z["patch_tris"], z["collar_tris"], z["shell_tris"]]
    tris = np.vstack(parts)
    group = np.concatenate([np.full(len(p), i, np.int8) for i, p in enumerate(parts)])
    frames = {k[len("frame_"):]: rest + z[k].astype(float) for k in z.files if k.startswith("frame_")}
    wu, wl = z["w_upper"], z["w_lower"]
    collar_v = np.zeros(len(rest), bool)
    collar_v[parts[2].ravel()] = True
    patch_v = np.zeros(len(rest), bool)
    patch_v[parts[1].ravel()] = True
    shell_v = np.zeros(len(rest), bool)
    shell_v[parts[3].ravel()] = True
    tags = {"upper_lid": wu > 0, "lower_lid": wl > 0, "collar": collar_v, "shell": shell_v, "socket_loop": collar_v & patch_v}
    return Subject(rest, frames, tris, group, ("budget", "patch", "collar", "shell"), tags,
                   z["vertex_side"].astype(int), ("left", "right"), {"adapter": "eye_author_npz"})


SUBJECT_ADAPTERS = {"eye_author_npz": load_eye_author_npz}


def build_fixture_from_subject(S: Subject, subject_path, adapter: str, thr: dict, failing_ids, *, radius_m: float = 0.003) -> dict:
    """Minimal geometry for the failures and their neighbourhood, plus the check description."""
    ids = np.asarray(sorted(failing_ids), int)
    cent = S.rest[S.tris[ids]].mean(1)
    near = neighbourhood(S, cent, radius_m)
    used = np.unique(S.tris[near].ravel())
    remap = -np.ones(len(S.rest), int)
    remap[used] = np.arange(len(used))
    arrays = dict(tri_ids=near, tris=remap[S.tris[near]], failing_tri_ids=ids, failing_centroids=cent,
                  vertex_ids=used, rest=S.rest[used])
    for name, P in S.frames.items():
        arrays["frame_" + name] = P[used]
    check = dict(kind="deform", adapter=adapter, subject_path=str(subject_path), subject_sha256=sha256_file(subject_path),
                 thresholds=thr, radius_m=radius_m, frame_order=list(S.frames))
    return {"arrays": arrays, "check": check, "neighbourhood_triangles": int(len(near)), "neighbourhood_vertices": int(len(used))}


def check_fixture(fixture_dir, subject=None) -> list[str]:
    """Run the focused regression: [] when the neighbourhood of every recorded failure is clean."""
    fx = Path(fixture_dir)
    doc = json.loads((fx / "fixture.json").read_text("utf-8"))
    chk = doc["meta"]["check"]
    thr = chk["thresholds"]
    z = np.load(fx / "fixture.npz")
    if subject:
        S = SUBJECT_ADAPTERS[chk["adapter"]](subject)                    # a NEWER output: re-select by centroid proximity
        near = neighbourhood(S, z["failing_centroids"], chk["radius_m"])
        src = f"subject {subject}"
    else:
        # stored minimal geometry only: no candidate file is read at all
        S = Subject(z["rest"], {k[6:]: z[k] for k in z.files if k.startswith("frame_")}, z["tris"],
                    np.zeros(len(z["tris"]), np.int8), ("fixture",), {}, None)
        near = np.arange(len(z["tris"]))
        src = "stored fixture geometry"
    ev = evaluate(S, thr, near)
    bad = failing_mask(ev, thr)
    if not bad.any():
        return []
    nc = int(((ev["ar_min"] < thr["area_ratio_min"]) & ev["ok"]).sum())
    ni = int(((ev["nd_min"] < thr["normal_dot_min"]) & ev["ok"]).sum())
    return [f"{int(bad.sum())} of {len(near)} neighbourhood triangles fail on {src}: {nc} collapse "
            f"(area ratio < {thr['area_ratio_min']}, min {float(ev['ar_min'][ev['ok']].min()):.5f}), "
            f"{ni} invert (normal dot < {thr['normal_dot_min']}, min {float(ev['nd_min'][ev['ok']].min()):.3f})"]
