"""Is a glTF's UV layout usable as a bake target? Measured, not assumed.

WHY THIS EXISTS. hand4-a's retopology inherited its UV layout from the
approved master through the decimation, which is the best possible base
colour transfer -- the same texels, through the same coordinates, with
no resampling at all. But a decimation preserves UVs by INTERPOLATION,
and interpolation can fold an island back over itself. A folded island
bakes two different pieces of surface into the same texels and the
result is a smear that no triangle count, no boundary count and no hit
mask will report, because every one of them is satisfied by a fold.

So before the layout is reused it is rasterised. Two numbers decide it:

    overlap  -- texels covered by more than one triangle. The layout is
                a bake target only if this is zero, or a rounding-level
                handful along shared island edges.
    coverage -- the fraction of the atlas any triangle reaches. Low
                coverage is not a defect; it is wasted resolution, and
                it is what says whether 2048 is enough.

NO BLENDER. This reads the GLB container directly, so it runs beside a
Blender job rather than queueing behind one.

    python -m factory.qa.uvatlas <file.glb> [--size 2048] [--out report.json]

Exit 0 when the layout is usable, 1 when it is not.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

#: Texels covered twice that we will forgive. Two islands packed to
#: touching edges share a rasterised boundary line; a real fold does not
#: look like a line, it looks like a patch. The margin is a fraction of
#: covered texels rather than a count, so it does not change meaning
#: with the raster size.
OVERLAP_TOLERANCE = 0.0005

_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942
_GLB_MAGIC = 0x46546C67


def read_glb(path):
    """(gltf json, binary chunk) from a .glb container."""
    with open(path, "rb") as fh:
        magic, _version, _length = struct.unpack("<III", fh.read(12))
        if magic != _GLB_MAGIC:
            raise SystemExit("%s is not a .glb container" % path)
        gltf, blob = None, None
        while True:
            header = fh.read(8)
            if len(header) < 8:
                break
            clen, ctype = struct.unpack("<II", header)
            chunk = fh.read(clen)
            if ctype == _JSON_CHUNK:
                gltf = json.loads(chunk.decode("utf-8"))
            elif ctype == _BIN_CHUNK:
                blob = chunk
    if gltf is None:
        raise SystemExit("%s carries no JSON chunk" % path)
    return gltf, blob


_DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16,
          5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def accessor(gltf, blob, index):
    acc = gltf["accessors"][index]
    if "bufferView" not in acc:
        raise SystemExit("accessor %d is sparse or empty" % index)
    view = gltf["bufferViews"][acc["bufferView"]]
    dtype = _DTYPE[acc["componentType"]]
    width = _WIDTH[acc["type"]]
    offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride")
    itemsize = np.dtype(dtype).itemsize * width
    if stride and stride != itemsize:
        # INTERLEAVED. Reading it as a flat run would silently mix a
        # neighbouring attribute into the coordinates.
        raw = np.frombuffer(blob, dtype=np.uint8,
                            count=stride * acc["count"], offset=offset)
        raw = raw.reshape(acc["count"], stride)[:, :itemsize].copy()
        return raw.view(dtype).reshape(acc["count"], width)
    flat = np.frombuffer(blob, dtype=dtype,
                         count=acc["count"] * width, offset=offset)
    return flat.reshape(acc["count"], width)


def rasterise(uv, tris, size, counts=None):
    """Per-texel triangle count, by barycentric fill at size x size.

    Pixel CENTRES, so a shared island edge is claimed by one side rather
    than by both -- otherwise every packed layout reports overlap along
    every seam and the number stops meaning anything.
    """
    if counts is None:
        counts = np.zeros((size, size), dtype=np.int32)
    pts = np.asarray(uv, dtype=np.float64) * size
    for tri in tris:
        a, b, c = pts[tri[0]], pts[tri[1]], pts[tri[2]]
        min_x = max(int(np.floor(min(a[0], b[0], c[0]))), 0)
        max_x = min(int(np.ceil(max(a[0], b[0], c[0]))), size - 1)
        min_y = max(int(np.floor(min(a[1], b[1], c[1]))), 0)
        max_y = min(int(np.ceil(max(a[1], b[1], c[1]))), size - 1)
        if max_x < min_x or max_y < min_y:
            continue
        area = ((b[0] - a[0]) * (c[1] - a[1])
                - (c[0] - a[0]) * (b[1] - a[1]))
        if abs(area) < 1e-12:
            continue
        xs = np.arange(min_x, max_x + 1) + 0.5
        ys = np.arange(min_y, max_y + 1) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((b[0] - a[0]) * (gy - a[1])
              - (gx - a[0]) * (b[1] - a[1])) / area
        w1 = ((gx - a[0]) * (c[1] - a[1])
              - (c[0] - a[0]) * (gy - a[1])) / area
        inside = (w0 >= 0) & (w1 >= 0) & ((w0 + w1) <= 1)
        if inside.any():
            counts[min_y:max_y + 1, min_x:max_x + 1] += inside
    return counts


def probe(path, size=2048):
    gltf, blob = read_glb(path)
    report = {
        "schema": "af-uv-atlas-probe/1",
        "path": Path(path).as_posix(),
        "raster_size": size,
        "meshes": [],
    }
    total_tris = 0
    counts = np.zeros((size, size), dtype=np.int32)
    for mesh in gltf.get("meshes", []):
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if "TEXCOORD_0" not in attrs:
                report["meshes"].append({"name": mesh.get("name"),
                                         "uv": False})
                continue
            uv = accessor(gltf, blob, attrs["TEXCOORD_0"]).astype(np.float64)
            tris = accessor(gltf, blob, prim["indices"]).reshape(-1, 3)
            total_tris += len(tris)
            rasterise(uv, tris, size, counts)
            report["meshes"].append({
                "name": mesh.get("name"),
                "uv": True,
                "triangles": int(len(tris)),
                "uv_min": [float(uv[:, 0].min()), float(uv[:, 1].min())],
                "uv_max": [float(uv[:, 0].max()), float(uv[:, 1].max())],
                "uv_outside_unit_square": int(
                    ((uv < -1e-6) | (uv > 1.0 + 1e-6)).any(axis=1).sum()),
            })
    covered = int((counts > 0).sum())
    doubled = int((counts > 1).sum())
    report["coverage"] = {
        "texels_total": size * size,
        "texels_covered": covered,
        "coverage_pct": round(covered / float(size * size) * 100.0, 4),
        "texels_double_covered": doubled,
        "double_covered_pct_of_covered": round(
            (doubled / float(covered) * 100.0) if covered else 0.0, 6),
        "max_triangles_on_one_texel": int(counts.max()),
        "triangles": total_tris,
    }
    ratio = (doubled / float(covered)) if covered else 1.0
    report["usable_as_bake_target"] = bool(
        covered and ratio <= OVERLAP_TOLERANCE)
    report["overlap_tolerance"] = OVERLAP_TOLERANCE
    report["why"] = (
        "a folded UV island bakes two pieces of surface into one texel "
        "and nothing else in the pipeline reports it: the triangle "
        "count, the boundary count and the bake hit mask are all "
        "satisfied by a fold.")
    return report


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    path = argv[0]
    size, out = 2048, None
    for i, token in enumerate(argv):
        if token == "--size":
            size = int(argv[i + 1])
        elif token == "--out":
            out = argv[i + 1]
    report = probe(path, size)
    text = json.dumps(report, indent=2, sort_keys=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0 if report["usable_as_bake_target"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
