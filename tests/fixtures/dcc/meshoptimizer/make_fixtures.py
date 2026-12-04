"""Deterministic synthetic OBJ fixtures for the meshoptimizer adapter tests.

Five triangle meshes, none of them a Lord Z asset, each under 3,000
faces, every face under a named `g` group and a `usemtl` material (the
adapter requires both: a group is an OWNER and a material is a material
IDENTITY, and a face with neither has no owner to preserve):

    broad_surface.obj    a dense closed blob, one owner `body`, one
                         material `skin`, with one sharp "mole" spike
                         declared as the PRIORITY region `mole` -- the
                         reclaim case
    two_owners.obj       two separated closed blobs of different size,
                         `g left` / `usemtl gold` at +x and `g right` /
                         `usemtl skin` at -x
    interface_ring.obj   an open tube, two boundary rings; the z=0 ring
                         is the FROZEN region `wrist_interface`
    seamed_body.obj      one closed blob with TWO materials, `skin`
                         above z=0 and `cloth` below, split by a seam
    folded_cuff.obj      an open sheet folded 90 degrees along its
                         middle column; the crease is the FOLD region
                         `cuff_fold`

Every coordinate is a closed-form function of the grid indices; the only
randomness is `random.Random(SEED)` noise on the broad blob, seeded, so
re-running this script rewrites byte-identical files. `fixtures.json`
beside them records the counts, bounding boxes, boundary rings, region
vertex indices (0-based) and the sha256 of each file the tests assert.

The generator uses NOTHING from `factory`; the adapter's own OBJ reader,
protection maps and statistics are proven against these numbers, not
the other way round. Run it as `python make_fixtures.py` from anywhere.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

SEED = 15
HERE = Path(__file__).resolve().parent
DECIMALS = 6
SCHEMA = "af-meshoptimizer-fixtures/1"


# ------------------------------------------------------------- helpers


def _fmt(value: float) -> str:
    rounded = round(value, DECIMALS)
    if rounded == 0:
        rounded = 0.0  # never "-0.0"
    return repr(rounded)


def _lat_long(n_lat: int, n_lon: int, radius_fn, centre=(0.0, 0.0, 0.0)):
    """A closed lat-long ball of TRIANGLES: two poles, `n_lat` rings of
    `n_lon`; every quad band is split into two triangles. Returns
    (vertices, faces) with 0-based faces."""
    cx, cy, cz = centre
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def point(theta: float, phi: float):
        dx = math.sin(theta) * math.cos(phi)
        dy = math.sin(theta) * math.sin(phi)
        dz = math.cos(theta)
        r = radius_fn(theta, phi, (dx, dy, dz))
        return (cx + r * dx, cy + r * dy, cz + r * dz)

    vertices.append(point(0.0, 0.0))                 # north pole, index 0
    for i in range(1, n_lat + 1):
        theta = math.pi * i / (n_lat + 1)
        for j in range(n_lon):
            phi = 2.0 * math.pi * j / n_lon
            vertices.append(point(theta, phi))
    vertices.append(point(math.pi, 0.0))             # south pole, last
    south = len(vertices) - 1

    def ring(i: int, j: int) -> int:                 # i in 1..n_lat
        return 1 + (i - 1) * n_lon + (j % n_lon)

    for j in range(n_lon):                           # north fan
        faces.append((0, ring(1, j), ring(1, j + 1)))
    for i in range(1, n_lat):                        # bands
        for j in range(n_lon):
            a, b = ring(i, j), ring(i + 1, j)
            c, d = ring(i + 1, j + 1), ring(i, j + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))
    for j in range(n_lon):                           # south fan
        faces.append((south, ring(n_lat, j + 1), ring(n_lat, j)))
    return vertices, faces


def _tube(n_around: int, n_rings: int, length: float, radius_fn):
    """An open tube of triangles along +z from z=0 to z=length; two
    boundary rings, returned as 0-based index lists (z=0 first)."""
    vertices = []
    for k in range(n_rings):
        z = length * k / (n_rings - 1)
        for j in range(n_around):
            phi = 2.0 * math.pi * j / n_around
            r = radius_fn(z, phi)
            vertices.append((r * math.cos(phi), r * math.sin(phi), z))
    faces = []

    def at(k: int, j: int) -> int:
        return k * n_around + (j % n_around)

    for k in range(n_rings - 1):
        for j in range(n_around):
            a, b = at(k, j), at(k, j + 1)
            c, d = at(k + 1, j + 1), at(k + 1, j)
            faces.append((a, b, c))
            faces.append((a, c, d))
    rings = [[at(0, j) for j in range(n_around)],
             [at(n_rings - 1, j) for j in range(n_around)]]
    return vertices, faces, rings


def _grid(nx: int, ny: int, place_fn):
    """An open grid of `nx` x `ny` vertices, triangulated; `place_fn(u, v)`
    maps grid parameters to a point. Returns (vertices, faces, [outer
    ring]) with 0-based indices."""
    vertices = []
    for iy in range(ny):
        for ix in range(nx):
            vertices.append(place_fn(ix, iy))
    faces = []

    def at(ix: int, iy: int) -> int:
        return iy * nx + ix

    for iy in range(ny - 1):
        for ix in range(nx - 1):
            a, b = at(ix, iy), at(ix + 1, iy)
            c, d = at(ix + 1, iy + 1), at(ix, iy + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))
    outer = ([at(ix, 0) for ix in range(nx)]
             + [at(nx - 1, iy) for iy in range(1, ny)]
             + [at(ix, ny - 1) for ix in range(nx - 2, -1, -1)]
             + [at(0, iy) for iy in range(ny - 2, 0, -1)])
    return vertices, faces, [outer]


def _obj_text(parts) -> str:
    """`parts` is a list of (group, vertices, [(material, faces), ...]);
    faces are 0-based WITHIN their part and are offset here."""
    lines = ["# synthetic fixture for the meshoptimizer adapter tests",
             "# generated by make_fixtures.py; do not hand-edit"]
    offset = 0
    for group, vertices, runs in parts:
        lines.append(f"g {group}")
        for x, y, z in vertices:
            lines.append(f"v {_fmt(x)} {_fmt(y)} {_fmt(z)}")
        for material, faces in runs:
            lines.append(f"usemtl {material}")
            for face in faces:
                lines.append("f " + " ".join(str(i + 1 + offset) for i in face))
        offset += len(vertices)
    return "\n".join(lines) + "\n"


def _parsed(text: str):
    vertices, faces, owners, materials = [], [], [], []
    group = material = None
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append(tuple(float(t) for t in parts[1:4]))
        elif parts[0] == "g":
            group = parts[1]
        elif parts[0] == "usemtl":
            material = parts[1]
        elif parts[0] == "f":
            faces.append(tuple(int(t) - 1 for t in parts[1:]))
            owners.append(group)
            materials.append(material)
    return vertices, faces, owners, materials


def _statistics(vertices, faces, owners, materials) -> dict:
    parent = list(range(len(vertices)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edge_use: dict[tuple[int, int], int] = {}
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
            key = (a, b) if a < b else (b, a)
            edge_use[key] = edge_use.get(key, 0) + 1
    roots = {find(v) for v in range(len(vertices))}
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    pairs = sorted({(o, m) for o, m in zip(owners, materials)})
    return {
        "vertices": len(vertices),
        "triangles": len(faces),
        "connected_components": len(roots),
        "boundary_edge_count": sum(1 for n in edge_use.values() if n == 1),
        "bbox_min": [min(xs), min(ys), min(zs)],
        "bbox_max": [max(xs), max(ys), max(zs)],
        "group_names": sorted({o for o in owners}),
        "material_names": sorted({m for m in materials}),
        "owner_materials": [list(p) for p in pairs],
        "material_face_counts": {
            f"{o}/{m}": sum(1 for oo, mm in zip(owners, materials)
                            if (oo, mm) == (o, m)) for o, m in pairs},
    }


# ------------------------------------------------------------ fixtures
# Each returns (text, boundary rings as 0-based index lists, regions).
# `regions` is {"frozen": {...}, "priority": {...}, "fold": {...}}, each
# name -> sorted 0-based vertex indices.


def broad_surface():
    rng = random.Random(SEED)
    n_lat, n_lon = 24, 40
    noise = [[rng.uniform(-0.004, 0.004) for _ in range(n_lon)]
             for _ in range(n_lat + 2)]

    def radius(theta, phi, direction):
        lumps = 0.03 * math.sin(3.0 * theta) * math.cos(2.0 * phi)
        i = min(int(round(theta / math.pi * (n_lat + 1))), n_lat + 1)
        j = int(round(phi / (2.0 * math.pi) * n_lon)) % n_lon
        return 1.0 + lumps + noise[i][j]

    vertices, faces = _lat_long(n_lat, n_lon, radius)
    # squash to an ellipsoid so no two axes are alike
    vertices = [(x * 1.0, y * 0.8, z * 0.9) for x, y, z in vertices]
    # the mole: one ring vertex pushed 0.12 outward along its direction,
    # a sharp spike whose one-ring is a feature a simplifier must keep
    apex = 1 + (8 - 1) * n_lon + 10           # ring 8, column 10
    x, y, z = vertices[apex]
    norm = math.sqrt(x * x + y * y + z * z)
    vertices[apex] = (x + 0.12 * x / norm, y + 0.12 * y / norm,
                      z + 0.12 * z / norm)
    neighbours = sorted({v for face in faces if apex in face for v in face})
    regions = {"frozen": {}, "priority": {"mole": neighbours}, "fold": {}}
    return _obj_text([("body", vertices, [("skin", faces)])]), [], regions


def two_owners():
    def left_radius(theta, phi, direction):
        return 0.50 + 0.04 * math.cos(4.0 * phi) * math.sin(theta)

    def right_radius(theta, phi, direction):
        return 0.35 + 0.03 * math.sin(3.0 * phi) * math.sin(theta)

    left_v, left_f = _lat_long(12, 20, left_radius, centre=(1.2, 0.0, 0.1))
    right_v, right_f = _lat_long(10, 16, right_radius, centre=(-1.5, 0.0, 0.0))
    text = _obj_text([("left", left_v, [("gold", left_f)]),
                      ("right", right_v, [("skin", right_f)])])
    return text, [], {"frozen": {}, "priority": {}, "fold": {}}


def interface_ring():
    def radius(z, phi):
        return 0.40 + 0.04 * math.cos(math.pi * z / 2.0) \
            + 0.015 * math.cos(3.0 * phi)

    vertices, faces, rings = _tube(32, 20, 2.0, radius)
    regions = {"frozen": {"wrist_interface": sorted(rings[0])},
               "priority": {}, "fold": {}}
    return _obj_text([("forearm", vertices, [("skin", faces)])]), rings, regions


def seamed_body():
    def radius(theta, phi, direction):
        return 1.0 + 0.04 * math.sin(2.0 * theta) * math.cos(3.0 * phi)

    vertices, faces = _lat_long(20, 32, radius)
    vertices = [(x * 0.9, y * 0.7, z * 1.1) for x, y, z in vertices]
    skin = [f for f in faces
            if sum(vertices[v][2] for v in f) / 3.0 >= 0.0]
    cloth = [f for f in faces
             if sum(vertices[v][2] for v in f) / 3.0 < 0.0]
    text = _obj_text([("body", vertices, [("skin", skin), ("cloth", cloth)])])
    return text, [], {"frozen": {}, "priority": {}, "fold": {}}


def folded_cuff():
    nx, ny = 41, 31
    cell = 0.05
    crease_column = 20

    def place(ix, iy):
        u = (ix - crease_column) * cell
        y = iy * cell
        if u <= 0.0:
            return (u, y, 0.0)
        return (0.0, y, u)                 # the second wing stands up

    vertices, faces, rings = _grid(nx, ny, place)
    crease = sorted(iy * nx + crease_column for iy in range(ny))
    regions = {"frozen": {}, "priority": {}, "fold": {"cuff_fold": crease}}
    return _obj_text([("cuff", vertices, [("cloth", faces)])]), rings, regions


FIXTURES = {
    "broad_surface": broad_surface,
    "two_owners": two_owners,
    "interface_ring": interface_ring,
    "seamed_body": seamed_body,
    "folded_cuff": folded_cuff,
}


def generate() -> dict[str, dict]:
    """Every fixture's text and recorded statistics, in memory."""
    out: dict[str, dict] = {}
    for name, make in FIXTURES.items():
        text, rings, regions = make()
        vertices, faces, owners, materials = _parsed(text)
        stats = _statistics(vertices, faces, owners, materials)
        stats["boundary_loops"] = [list(ring) for ring in rings]
        stats["regions"] = regions
        stats["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        out[name] = {"text": text, "stats": stats}
    return out


def write_all(directory: Path = HERE) -> dict:
    generated = generate()
    index = {"schema": SCHEMA, "seed": SEED, "generator": "make_fixtures.py",
             "fixtures": {}}
    for name, row in generated.items():
        path = directory / f"{name}.obj"
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(row["text"])
        index["fixtures"][name] = dict(row["stats"], file=path.name)
    with open(directory / "fixtures.json", "w", encoding="utf-8",
              newline="\n") as handle:
        json.dump(index, handle, indent=2)
        handle.write("\n")
    return index


if __name__ == "__main__":
    written = write_all()
    for name, row in written["fixtures"].items():
        print(f"{name}: {row['vertices']} v, {row['triangles']} tris, "
              f"{row['connected_components']} comp, "
              f"{row['boundary_edge_count']} boundary edges, "
              f"materials {row['material_names']}")
