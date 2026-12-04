"""Deterministic synthetic OBJ fixtures for the AutoRemesher adapter tests.

Four meshes, none of them a Lord Z asset, each under 2,000 faces:

    asymmetric_organic.obj   a closed lumpy blob with a large bump on +x,
                             so a mirrored copy has a different centroid
                             sign and a different bounding box
    garment_sheet.obj        an open draped sheet; one boundary ring, its
                             outer edge
    boundary_interface.obj   an open tube; two boundary rings, a wrist-
                             like interface
    multi_owner.obj          two separated closed ellipsoids of DIFFERENT
                             size, `g left` at +x and `g right` at -x, so
                             a mirror moves the bounding box

Every coordinate is a closed-form function of the grid indices plus, for
the blob only, noise from `random.Random(SEED)`. Re-running this script
rewrites byte-identical files; `fixtures.json` beside them records the
counts, bounding boxes, centroids and boundary rings the tests assert.

The generator uses NOTHING from `factory`; the adapter's own OBJ reader
and statistics are proven against these numbers, not the other way
round. Run it as `python make_fixtures.py` from anywhere.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

SEED = 14
HERE = Path(__file__).resolve().parent
DECIMALS = 6


# ------------------------------------------------------------- helpers


def _fmt(value: float) -> str:
    rounded = round(value, DECIMALS)
    if rounded == 0:
        rounded = 0.0  # never "-0.0"
    return repr(rounded)


def _lat_long(n_lat: int, n_lon: int, radius_fn, centre=(0.0, 0.0, 0.0)):
    """A closed lat-long ball: two poles, `n_lat` rings of `n_lon`.

    Faces: quads between neighbouring rings, triangle fans at the poles.
    Returns (vertices, faces) with 1-based face indices.
    """
    cx, cy, cz = centre
    vertices: list[tuple[float, float, float]] = []
    faces: list[list[int]] = []

    def point(theta: float, phi: float):
        dx = math.sin(theta) * math.cos(phi)
        dy = math.sin(theta) * math.sin(phi)
        dz = math.cos(theta)
        r = radius_fn(theta, phi, (dx, dy, dz))
        return (cx + r * dx, cy + r * dy, cz + r * dz)

    vertices.append(point(0.0, 0.0))                 # north pole, index 1
    for i in range(1, n_lat + 1):
        theta = math.pi * i / (n_lat + 1)
        for j in range(n_lon):
            phi = 2.0 * math.pi * j / n_lon
            vertices.append(point(theta, phi))
    vertices.append(point(math.pi, 0.0))             # south pole, last
    south = len(vertices)

    def ring(i: int, j: int) -> int:                 # i in 1..n_lat
        return 2 + (i - 1) * n_lon + (j % n_lon)

    for j in range(n_lon):                           # north fan
        faces.append([1, ring(1, j), ring(1, j + 1)])
    for i in range(1, n_lat):                        # quad bands
        for j in range(n_lon):
            faces.append([ring(i, j), ring(i + 1, j),
                          ring(i + 1, j + 1), ring(i, j + 1)])
    for j in range(n_lon):                           # south fan
        faces.append([south, ring(n_lat, j + 1), ring(n_lat, j)])
    return vertices, faces


def _sheet(nx: int, ny: int, height_fn):
    """An open grid of `nx` x `ny` vertices in x-y with a height field."""
    vertices = []
    for iy in range(ny):
        for ix in range(nx):
            x = -1.0 + 2.0 * ix / (nx - 1)
            y = -0.6 + 1.2 * iy / (ny - 1)
            vertices.append((x, y, height_fn(x, y)))
    faces = []

    def at(ix: int, iy: int) -> int:
        return 1 + iy * nx + ix

    for iy in range(ny - 1):
        for ix in range(nx - 1):
            faces.append([at(ix, iy), at(ix + 1, iy),
                          at(ix + 1, iy + 1), at(ix, iy + 1)])
    outer = ([at(ix, 0) for ix in range(nx)]
             + [at(nx - 1, iy) for iy in range(1, ny)]
             + [at(ix, ny - 1) for ix in range(nx - 2, -1, -1)]
             + [at(0, iy) for iy in range(ny - 2, 0, -1)])
    return vertices, faces, [outer]


def _tube(n_around: int, n_rings: int, radius_fn):
    """An open tube along +z from z=0 to z=1; two boundary rings."""
    vertices = []
    for k in range(n_rings):
        z = k / (n_rings - 1)
        for j in range(n_around):
            phi = 2.0 * math.pi * j / n_around
            r = radius_fn(z, phi)
            vertices.append((r * math.cos(phi), r * math.sin(phi), z))
    faces = []

    def at(k: int, j: int) -> int:
        return 1 + k * n_around + (j % n_around)

    for k in range(n_rings - 1):
        for j in range(n_around):
            faces.append([at(k, j), at(k, j + 1),
                          at(k + 1, j + 1), at(k + 1, j)])
    rings = [[at(0, j) for j in range(n_around)],
             [at(n_rings - 1, j) for j in range(n_around)]]
    return vertices, faces, rings


def _obj_text(groups) -> str:
    """`groups` is a list of (name or None, vertices, faces); faces are
    1-based WITHIN their group and are offset here."""
    lines = ["# synthetic fixture for the AutoRemesher adapter tests",
             "# generated by make_fixtures.py; do not hand-edit"]
    offset = 0
    for name, vertices, faces in groups:
        if name is not None:
            lines.append(f"g {name}")
        for x, y, z in vertices:
            lines.append(f"v {_fmt(x)} {_fmt(y)} {_fmt(z)}")
        for face in faces:
            lines.append("f " + " ".join(str(i + offset) for i in face))
        offset += len(vertices)
    return "\n".join(lines) + "\n"


def _parsed(text: str):
    """Read back what was written, so the recorded statistics describe
    the FILE BYTES (rounded coordinates), never the unrounded floats."""
    vertices, faces = [], []
    for line in text.splitlines():
        if line.startswith("v "):
            vertices.append(tuple(float(t) for t in line.split()[1:4]))
        elif line.startswith("f "):
            faces.append([int(t) for t in line.split()[1:]])
    return vertices, faces


def _statistics(vertices, faces) -> dict:
    parent = list(range(len(vertices)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    edge_use: dict[tuple[int, int], int] = {}
    for face in faces:
        idx = [i - 1 for i in face]
        for a, b in zip(idx, idx[1:] + idx[:1]):
            union(a, b)
            key = (min(a, b), max(a, b))
            edge_use[key] = edge_use.get(key, 0) + 1
    roots: dict[int, list[int]] = {}
    for v in range(len(vertices)):
        roots.setdefault(find(v), []).append(v)
    components = []
    for root in sorted(roots):
        members = roots[root]
        centroid = [sum(vertices[v][axis] for v in members) / len(members)
                    for axis in range(3)]
        components.append({"vertex_count": len(members),
                           "centroid": [round(c, DECIMALS) + 0.0 for c in centroid]})
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    return {
        "vertices": len(vertices),
        "faces": len(faces),
        "quads": sum(1 for f in faces if len(f) == 4),
        "triangles": sum(1 for f in faces if len(f) == 3),
        "ngons": sum(1 for f in faces if len(f) > 4),
        "connected_components": len(components),
        "boundary_edge_count": sum(1 for n in edge_use.values() if n == 1),
        "bbox_min": [min(xs), min(ys), min(zs)],
        "bbox_max": [max(xs), max(ys), max(zs)],
        "components": components,
    }


# ------------------------------------------------------------ fixtures


def asymmetric_organic() -> tuple[str, list[list[int]]]:
    rng = random.Random(SEED)
    n_lat, n_lon = 16, 24
    noise = [[rng.uniform(-0.02, 0.02) for _ in range(n_lon)]
             for _ in range(n_lat + 2)]

    def radius(theta, phi, direction):
        dx, dy, dz = direction
        lumps = 0.08 * math.sin(3.0 * theta) * math.cos(2.0 * phi)
        # a bump centred on +x: far enough from the poles to be clean
        bump = 0.80 * math.exp(-((dx - 1.0) ** 2 + dy ** 2 + dz ** 2) / 0.90)
        i = min(int(round(theta / math.pi * (n_lat + 1))), n_lat + 1)
        j = int(round(phi / (2.0 * math.pi) * n_lon)) % n_lon
        return 1.0 + lumps + bump + noise[i][j]

    vertices, faces = _lat_long(n_lat, n_lon, radius)
    return _obj_text([(None, vertices, faces)]), []


def garment_sheet() -> tuple[str, list[list[int]]]:
    def height(x, y):
        return 0.12 * math.sin(2.5 * x) * math.cos(1.5 * y) + 0.05 * x * x

    vertices, faces, rings = _sheet(30, 20, height)
    return _obj_text([(None, vertices, faces)]), rings


def boundary_interface() -> tuple[str, list[list[int]]]:
    def radius(z, phi):
        return 0.30 - 0.05 * z + 0.02 * math.cos(2.0 * phi)

    vertices, faces, rings = _tube(24, 12, radius)
    return _obj_text([(None, vertices, faces)]), rings


def multi_owner() -> tuple[str, list[list[int]]]:
    def left_radius(theta, phi, direction):
        return 0.50 + 0.04 * math.cos(4.0 * phi) * math.sin(theta)

    def right_radius(theta, phi, direction):
        return 0.35 + 0.03 * math.sin(3.0 * phi) * math.sin(theta)

    left_v, left_f = _lat_long(10, 16, left_radius, centre=(1.2, 0.0, 0.1))
    right_v, right_f = _lat_long(8, 12, right_radius, centre=(-1.5, 0.0, 0.0))
    return _obj_text([("left", left_v, left_f),
                      ("right", right_v, right_f)]), []


FIXTURES = {
    "asymmetric_organic": asymmetric_organic,
    "garment_sheet": garment_sheet,
    "boundary_interface": boundary_interface,
    "multi_owner": multi_owner,
}


def generate() -> dict[str, dict]:
    """Every fixture's text and recorded statistics, in memory."""
    out: dict[str, dict] = {}
    for name, make in FIXTURES.items():
        text, rings = make()
        vertices, faces = _parsed(text)
        stats = _statistics(vertices, faces)
        stats["boundary_loops"] = [
            [list(vertices[i - 1]) for i in ring] for ring in rings]
        stats["group_names"] = [line.split(None, 1)[1]
                                for line in text.splitlines()
                                if line.startswith("g ")]
        out[name] = {"text": text, "stats": stats}
    return out


def write_all(directory: Path = HERE) -> dict:
    generated = generate()
    index = {"schema": "af-autoremesher-fixtures/1", "seed": SEED,
             "generator": "make_fixtures.py", "fixtures": {}}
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
        print(f"{name}: {row['vertices']} v, {row['faces']} f "
              f"({row['quads']} quads, {row['triangles']} tris), "
              f"{row['connected_components']} comp, "
              f"{row['boundary_edge_count']} boundary edges")
