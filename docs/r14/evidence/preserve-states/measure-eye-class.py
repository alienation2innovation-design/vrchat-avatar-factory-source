# docs/r14/evidence/preserve-states/measure-eye-class.py
"""Measure why the Lord Z probe carries no eye-class face.

Read-only. Reproduces every number in this directory's README from the
committed probe package and the committed contracts, and writes
eye-class-measurement.json beside itself.

Not wired into the repo and not collected by pytest (the name does not
match test_*.py). It exists so the measurement is auditable, because a
STOP that cannot be re-derived is an assertion, not evidence.

    python docs/r14/evidence/preserve-states/measure-eye-class.py
"""
from __future__ import annotations

import collections
import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring.lb_retopo import common as lbc  # noqa: E402
from factory.preserve import formats  # noqa: E402

PROBE = REPO / "builds/_preserve/probe/lord-z-full-body"
RULES = REPO / "contracts/preserve/lord-z/ownership-rules.json"
CROPS = REPO / "contracts/preserve/lord-z/spike-crops.json"
GLB = REPO / ("builds/_vault/generation/meshy/"
              "01a051c4-38f2-7539-a87d-8887d2bd5ded/model.glb")
EYE_Z_LO, EYE_Z_HI = 0.60, 0.71          # the band the green cluster occupies


def glb_inventory(path: Path) -> dict:
    """The source's own object inventory, read from the GLB JSON chunk."""
    with open(path, "rb") as fh:
        magic, _ver, _total = struct.unpack("<4sII", fh.read(12))
        if magic != b"glTF":
            raise SystemExit(f"{path} is not a GLB")
        length, _ctype = struct.unpack("<I4s", fh.read(8))
        g = json.loads(fh.read(length).decode("utf-8"))
    mat = g["materials"][0]
    return {"meshes": len(g.get("meshes", [])),
            "primitives": sum(len(m["primitives"]) for m in g.get("meshes", [])),
            "materials": len(g.get("materials", [])),
            "images": len(g.get("images", [])),
            "base_colour_texture_index": mat["pbrMetallicRoughness"]["baseColorTexture"]["index"],
            "note": "Blender names GLB images Image_0.. in order, so Image_0 IS the base colour map"}


def components(F: np.ndarray, face_ids: np.ndarray) -> list[int]:
    """Sizes of the edge-connected components among `face_ids`, descending."""
    sub = F[face_ids]
    by_edge: dict[tuple, list[int]] = {}
    for i, f in enumerate(sub):
        for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            by_edge.setdefault((min(e), max(e)), []).append(i)
    adj = collections.defaultdict(list)
    for members in by_edge.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                adj[members[i]].append(members[j])
                adj[members[j]].append(members[i])
    seen, sizes = set(), []
    for start in range(len(sub)):
        if start in seen:
            continue
        stack, n = [start], 0
        seen.add(start)
        while stack:
            u = stack.pop()
            n += 1
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        sizes.append(n)
    return sorted(sizes, reverse=True)


def main() -> int:
    arrays, meta = formats.read_package(PROBE)
    V = np.asarray(arrays["V"], dtype=np.float64)
    F = np.asarray(arrays["F"], dtype=np.int64)
    face_class = np.asarray(arrays["face_class"], dtype=np.int64)
    rgb = np.asarray(arrays["rgb"], dtype=np.float64)
    centre = V[F].mean(axis=1)
    colour = rgb[F].mean(axis=1)
    value = colour.max(axis=1)

    # 1. which classes the ONLY producer of face_class can emit
    probe_rgb = np.array([[0.37, 0.26, 0.39],    # skin lavender
                          [0.35, 0.40, 0.11],    # leaf green
                          [0.04, 0.06, 0.04],    # near-black cloth
                          [0.74, 0.65, 0.31],    # gold
                          [0.50, 0.50, 0.50]])   # neutral -> other
    emitted = sorted({int(c) for c in lbc.classify_colours(probe_rgb)[0]})

    # 2. what the probe actually carries
    histogram = {int(k): int(v) for k, v in
                 sorted(collections.Counter(face_class.tolist()).items())}

    # 3. the green cluster at eye height
    eye = np.flatnonzero((face_class == lbc.MAT_CLASS_ID["cloth_green"])
                         & (centre[:, 2] > EYE_Z_LO) & (centre[:, 2] < EYE_Z_HI))
    sizes = components(F, eye)
    lobes = []
    for sign, label in ((1, "x_positive"), (-1, "x_negative")):
        m = eye[np.sign(centre[eye, 0]) == sign]
        if m.size:
            P = centre[m]
            lobes.append({"lobe": label, "faces": int(m.size),
                          "centroid_m": [round(float(x), 4) for x in P.mean(axis=0)],
                          "extent_m": [round(float(np.ptp(P[:, i])), 4) for i in range(3)]})

    # 4. green anywhere else near the head: the separating gap
    green = face_class == lbc.MAT_CLASS_ID["cloth_green"]
    bands = {f"[{lo},{hi})": int((green & (centre[:, 2] >= lo) & (centre[:, 2] < hi)).sum())
             for lo, hi in ((0.50, 0.60), (0.60, 0.65), (0.65, 0.71), (0.71, 0.80), (0.80, 1.00))}

    # 5. the sampling control: the same sampler DOES find dark texture elsewhere
    dark = value < 0.13
    control = {"faces_below_value_0_13_model_wide": int(dark.sum()),
               "their_max_z_m": round(float(centre[dark, 2].max()), 4),
               "min_value_above_z_0_856": round(float(value[centre[:, 2] > 0.856].min()), 4)}

    # 6. the consequence: which domain owns the eyes today
    rules = json.loads(RULES.read_text("utf-8"))
    owner = {d: info["kind"] for d, info in rules["domains"].items()
             if lbc.MAT_CLASS_ID["cloth_green"] in info["classes"]}
    absorb = int(rules["island_absorb"]["max_faces"])

    # 7. is the committed B0 evidence contaminated by this?
    crops = json.loads(CROPS.read_text("utf-8"))
    crop_top = {name: round(float(V[F[np.asarray(d["face_ids"], dtype=np.int64)]][:, :, 2].max()), 4)
                for name, d in crops["crops"].items()}

    out = {
        "schema": "af-preserve-eye-class-measurement/1",
        "probe": {"package": PROBE.relative_to(REPO).as_posix(),
                  "digest": meta["digest"], "source_sha256": meta["source_sha256"],
                  "object": meta["object"], "basecolor_image": meta["basecolor_image"],
                  "faces": int(len(F)), "vertices": int(len(V))},
        "source_glb": glb_inventory(GLB),
        "classifier": {
            "function": "blender_scripts/authoring/lb_retopo/common.py:classify_colours",
            "classes_it_can_emit": emitted,
            "eye_class": lbc.MAT_CLASS_ID["eye"],
            "mouth_line_class": lbc.MAT_CLASS_ID["mouth_line"],
            "eye_rule_exists": False,
            "mouth_line_rule_exists": False},
        "probe_face_class_histogram": histogram,
        "eye_cluster": {
            "band_z_m": [EYE_Z_LO, EYE_Z_HI],
            "faces": int(eye.size),
            "component_sizes": sizes,
            "lobes": lobes,
            "mean_rgb": [round(float(x), 4) for x in colour[eye].mean(axis=0)],
            "classified_as": lbc.MAT_CLASSES[int(lbc.MAT_CLASS_ID["cloth_green"])]},
        "green_by_height_band": bands,
        "sampling_control": control,
        "consequence": {
            "domain_owning_cloth_green": owner,
            "island_absorb_max_faces": absorb,
            "eye_components_above_absorb_threshold": [s for s in sizes if s >= absorb],
            "ownership_rules_declare_skin_classes": rules["domains"]["skin"]["classes"]},
        "b0_crops_max_z_m": crop_top,
    }
    dest = Path(__file__).resolve().parent / "eye-class-measurement.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))
    print("\nwrote", dest.relative_to(REPO).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
