# tests/fixtures/preserve/synthetic/gen.py
"""Deterministic synthetic meshes: one per prohibited failure class.

None of these is generated-source geometry. `SOURCE_SHA` is a marker, not
a hash, and every package is flagged `synthetic: True`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SOURCE_SHA = "synthetic-source-" + "0" * 48

# bump A sits ON a grid vertex of the default 41-grid (spacing 0.025) so its
# peak reaches the full 0.030 amplitude; (0.28, 0.30) is between vertices.
BUMPS = (((0.275, 0.30), 0.10, 0.030), ((0.72, 0.30), 0.08, 0.020), ((0.50, 0.78), 0.09, 0.015))
RIDGE_Y, RIDGE_X0, RIDGE_X1, RIDGE_STEP = 0.62, 0.20, 0.80, 0.010


def _grid(n):
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    V = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            F += [[a, b, c], [a, c, d]]
    return V, np.array(F, dtype=np.int64)


def featured_sheet(n: int = 41, seed: int = 0):
    V, F = _grid(n)
    x, y = V[:, 0], V[:, 1]
    z = np.zeros(len(V))
    for (cx, cy), r, amp in BUMPS:
        z += amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * (r / 2) ** 2))
    step = (y >= RIDGE_Y) & (x >= RIDGE_X0) & (x <= RIDGE_X1)
    z = z + np.where(step, RIDGE_STEP, 0.0)
    V = V.copy(); V[:, 2] = z
    c = V[F].mean(axis=1)
    face_class = np.where((c[:, 0] >= 0.5) & (c[:, 1] >= RIDGE_Y), 1, 0)
    # ridge edges: mesh edges whose two vertices straddle the step
    edges = set()
    for a, b, cc in F.tolist():
        for u, v in ((a, b), (b, cc), (cc, a)):
            if step[u] != step[v] and RIDGE_X0 <= x[u] <= RIDGE_X1 and RIDGE_X0 <= x[v] <= RIDGE_X1:
                edges.add((min(u, v), max(u, v)))
    landmarks = {name: V[np.argmin((x - cx) ** 2 + (y - cy) ** 2)]
                 for name, ((cx, cy), _, _) in zip(("bump_a", "bump_b", "bump_c"), BUMPS)}
    # the class boundary is where a class-0 face meets a class-1 face: the
    # ridge row for x >= 0.5 plus the x = 0.5 column above it (an L-shaped chain)
    fa, fb = F[:, [0, 1, 2]], F[:, [1, 2, 0]]
    tab: dict = {}
    for fi, (tri_a, tri_b) in enumerate(zip(fa.tolist(), fb.tolist())):
        for u, v in zip(tri_a, tri_b):
            tab.setdefault((min(u, v), max(u, v)), []).append(fi)
    chain = np.unique([v for e, fs in tab.items() if len(fs) == 2
                       and face_class[fs[0]] != face_class[fs[1]] for v in e]).astype(np.int64)
    return V, F, face_class.astype(np.int64), {
        "ridge_edges": np.array(sorted(edges), dtype=np.int64).reshape(-1, 2),
        "landmarks": landmarks, "class_boundary": chain}


def smoothed(V, F, passes: int):
    V = np.asarray(V, dtype=np.float64).copy()
    nbr = [set() for _ in range(len(V))]
    for a, b, c in F.tolist():
        nbr[a].update((b, c)); nbr[b].update((a, c)); nbr[c].update((a, b))
    boundary = (np.isclose(V[:, 0], 0) | np.isclose(V[:, 0], 1) |
                np.isclose(V[:, 1], 0) | np.isclose(V[:, 1], 1))
    for _ in range(passes):
        new = np.array([V[list(nb)].mean(axis=0) if nb else V[i] for i, nb in enumerate(nbr)])
        new[boundary] = V[boundary]
        V = new
    return V


def decimated_no_projection(V, F, keep_fraction: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    keep = rng.random(len(V)) < keep_fraction
    keep[np.unique(F[:, 0])[:4]] = True
    idx = np.flatnonzero(keep)
    remap = -np.ones(len(V), dtype=np.int64); remap[idx] = np.arange(len(idx))
    # faces whose vertices all survive keep their triangle; others are dropped
    F2 = [remap[f] for f in F.tolist() if (remap[f] >= 0).all()]
    return V[idx].copy(), np.array(F2, dtype=np.int64).reshape(-1, 3)


def resampled_rings(V, F, rings: int = 12, bins: int = 24):
    """Median-height bands: the i001-i004 replacement class."""
    ys = np.linspace(0, 1, rings); xs = np.linspace(0, 1, bins)
    Vr = []
    for yv in ys:
        band = np.abs(V[:, 1] - yv) < 0.5 / rings
        for xv in xs:
            cell = band & (np.abs(V[:, 0] - xv) < 0.5 / bins)
            zmed = float(np.median(V[cell, 2])) if cell.any() else 0.0
            Vr.append([xv + 1e-4, yv + 1e-4, zmed])
    Vr = np.array(Vr)
    Fr = []
    for i in range(rings - 1):
        for j in range(bins - 1):
            a, b, c, d = i * bins + j, (i + 1) * bins + j, (i + 1) * bins + j + 1, i * bins + j + 1
            Fr += [[a, b, c], [a, c, d]]
    return Vr, np.array(Fr, dtype=np.int64)


def local_loss(V, F, centre, radius_m: float, depth_m: float):
    V = np.asarray(V, dtype=np.float64).copy()
    d = np.linalg.norm(V[:, :2] - np.asarray(centre)[:2], axis=1)
    inside = d < radius_m
    V[inside, 2] -= depth_m * (1 - d[inside] / radius_m)
    return V


def two_domain_strip(width: int = 31, height: int = 9, gap_m: float = 0.004):
    xs = np.linspace(0, 0.3, width); ys = np.linspace(0, 0.08, height)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    skin = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    garment = np.stack([X.ravel(), Y.ravel(), np.full(X.size, gap_m)], axis=1)
    V = np.vstack([skin, garment])
    F = []
    n = width * height
    for base in (0, n):
        for i in range(width - 1):
            for j in range(height - 1):
                a, b, c, d = i * height + j, (i + 1) * height + j, (i + 1) * height + j + 1, i * height + j + 1
                F += [[base + a, base + b, base + c], [base + a, base + c, base + d]]
    # share the y=0 edge: weld garment's y=0 row onto skin's y=0 row
    F = np.array(F, dtype=np.int64)
    for i in range(width):
        F[F == n + i * height] = i * height
    used = np.unique(F); remap = -np.ones(len(V), dtype=np.int64); remap[used] = np.arange(len(used))
    V = V[used]; F = remap[F]
    face_class = np.array([0] * ((width - 1) * (height - 1) * 2) + [1] * ((width - 1) * (height - 1) * 2), dtype=np.int64)
    return V, F, face_class


def covered_patch(V, F, shell_offset_m: float):
    c = np.array([0.5, 0.5])
    d = np.linalg.norm(V[:, :2] - c, axis=1)
    inside = np.flatnonzero(d < 0.2)
    remap = -np.ones(len(V), dtype=np.int64); remap[inside] = np.arange(len(inside))
    Fs = np.array([remap[f] for f in F.tolist() if (remap[f] >= 0).all()], dtype=np.int64).reshape(-1, 3)
    Vs = V[inside].copy(); Vs[:, 2] += shell_offset_m
    return Vs, Fs


def write_all(root: Path) -> dict:
    from factory.preserve import formats
    root = Path(root)
    V, F, fc, feats = featured_sheet()
    packages = {
        "featured_sheet": ({"V": V, "F": F, "face_class": fc,
                            "ridge_edges": feats["ridge_edges"],
                            "class_boundary": feats["class_boundary"],
                            "landmarks": np.stack([feats["landmarks"][k] for k in ("bump_a", "bump_b", "bump_c")])},
                           {"kind": "synthetic-source"}),
        "smoothed_20": ({"V": smoothed(V, F, 20), "F": F}, {"kind": "synthetic-candidate", "class": "smoothing"}),
        "decimated_0_3": (dict(zip(("V", "F"), decimated_no_projection(V, F, 0.3))),
                          {"kind": "synthetic-candidate", "class": "decimated_region_without_projection"}),
        "resampled_rings": (dict(zip(("V", "F"), resampled_rings(V, F))),
                            {"kind": "synthetic-candidate", "class": "resampled_surface_with_good_distance"}),
        "local_loss_bump_a": ({"V": local_loss(V, F, feats["landmarks"]["bump_a"], 0.12, 0.025), "F": F},
                              {"kind": "synthetic-candidate", "class": "global_distance_hides_local_loss"}),
        "two_domain_strip": (dict(zip(("V", "F", "face_class"), two_domain_strip())),
                             {"kind": "synthetic-source", "class": "global_projection_crosses_domain"}),
        "covered_patch": (dict(zip(("Vs", "Fs"), covered_patch(V, F, 0.02))),
                          {"kind": "synthetic-shell", "class": "coverage"}),
    }
    digests = {}
    for name, (arrays, meta) in packages.items():
        meta = dict(meta); meta["synthetic"] = True; meta["source_sha256"] = SOURCE_SHA
        digests[name] = formats.write_package(root / name, arrays, meta)
    return digests


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    digests = write_all(here)
    (here / "MANIFEST.json").write_text(json.dumps({
        "schema": "af-preserve-synthetic-manifest/1",
        "generator": "tests/fixtures/preserve/synthetic/gen.py",
        "packages": digests}, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(digests, indent=1))
