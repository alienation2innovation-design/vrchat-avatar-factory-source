"""Recheck z4m wrist and hand widths from both sides. Run from the Lead checkout with python -B."""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


repo = Path.cwd()
evidence = repo / "avatar-projects/lord-z/reference-package/evidence/forearm-left"
diag = repo / "builds/_avatar/lord-z-ship-z4m/arm-regression-v4-vs-z4m"
package = read(evidence.parent.parent / "forearm-left.json")
array_path = diag / "arr_z4m.npz"
prep = read(evidence / "c2_reference_prep.json")
survey = read(diag / "lineage_survey.json")["z4m"]
candidate = package["candidate"]["sha256"]
if not (candidate == prep["candidate_sha256"] == survey["sha256_before"] ==
        survey["sha256_after"] == digest(Path(survey["path"]))):
    raise SystemExit("Candidate binding differs")
if digest(array_path) != prep["inputs"]["arr_z4m.npz"]:
    raise SystemExit("Archived array hash differs")
record = next(c["evidence"] for c in package["proportion_checks"] if c["name"] == "wrist_to_hand")
original = repo / record["path"]
if digest(original) != record["sha256"]:
    raise SystemExit("Original wrist measurement file hash differs")
# Exact landmark locations matter when a cutting plane crosses a mesh vertex.
# This is a reader for this hash only. z4m's embedded SDNA gives Bone index 62,
# stride 488, name[64] at byte 64 and arm_head[3] at byte 228. No Blender API.
expected_hash = "2039ce4ac232e1edf621383945b31dd11b3e87a1b8f34220eb3e5b9cc6f435b8"
copy = diag / "z4m_COPY_DIAGNOSTIC.blend"
if digest(copy) != expected_hash or candidate != expected_hash:
    raise SystemExit("Exact z4m file required")
landmarks = {}
needed = {"LeftLowerArm", "RightLowerArm", "LeftHand", "RightHand"}
with copy.open("rb") as stream:
    if stream.read(12) != b"BLENDER-v405":
        raise SystemExit("Unexpected blend header")
    while header := stream.read(24):
        code, length, _, schema, count = struct.unpack("<4sIQII", header)
        if code != b"DATA" or schema != 62:
            stream.seek(length, 1)
            continue
        if length != 488 * count:
            raise SystemExit("Unexpected Bone layout")
        for _ in range(count):
            bone = stream.read(488)
            name = bone[64:128].split(b"\0")[0].decode("utf-8")
            if name in needed:
                if name in landmarks:
                    raise SystemExit(f"Ambiguous bone {name}")
                landmarks[name] = np.array(struct.unpack_from("<3f", bone, 228))
if set(landmarks) != needed:
    raise SystemExit("Missing exact coordinates")
for name in needed & survey["joints_m"].keys():
    if not np.allclose(landmarks[name], survey["joints_m"][name], rtol=0, atol=0.0000051):
        raise SystemExit(f"{name} inconsistent with the separate lineage survey")
saved = read(original)
with np.load(array_path, allow_pickle=False) as archive:
    vertices = archive["rest"]
    triangles = archive["tri"]
edges = np.unique(np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                                          triangles[:, [2, 0]]]), axis=1), axis=0)


def measure_width(fraction, elbow, span, side_sign):
    # Reproduce the archived k01 method, including its spatial sampling window.
    axis = span / np.linalg.norm(span)
    origin = elbow + fraction * span
    distance = (vertices - origin) @ axis
    start, end = edges[(distance[edges[:, 0]] * distance[edges[:, 1]]) < 0].T
    ratio = distance[start] / (distance[start] - distance[end])
    points = vertices[start] + ratio[:, None] * (vertices[end] - vertices[start])
    delta = points - origin
    selected = points[(np.linalg.norm(delta, axis=1) < (0.13 if fraction > 1 else 0.09))
                      & (delta[:, 0] * side_sign > -0.06)]
    centered = selected - selected.mean(axis=0)
    centered -= (centered @ axis)[:, None] * axis
    _, _, principal = np.linalg.svd(centered, full_matrices=False)
    return float(np.ptp(centered @ principal[0]) * 1000)


out = {}
for side, sign in (("Left", 1), ("Right", -1)):
    elbow = landmarks[side + "LowerArm"]
    wrist = landmarks[side + "Hand"]
    span = wrist - elbow
    rows = []
    for row in saved[side]["sections"]:
        fraction = row["s"]
        if fraction < 0.93:
            continue
        width = measure_width(fraction, elbow, span, sign)
        rows.append({"fraction_elbow_to_wrist": fraction, "offset_from_wrist_mm":
                     round((fraction - 1.0) * np.linalg.norm(span) * 1000, 3),
                     "width_mm": round(width, 3), "recorded_width_mm": row["width_mm"],
                     "absolute_difference_mm": round(abs(width - row["width_mm"]), 3)})
    worst = max(r["absolute_difference_mm"] for r in rows)
    if worst > 0.2 or len(rows) != 6:
        raise SystemExit(f"{side} width control failed: {rows}")
    out[side] = {"interface": "wrist", "neighbour": "hand-" + side.lower(),
                 "elbow_origin_m": elbow.tolist(), "wrist_origin_m": wrist.tolist(),
                 "widths": rows, "largest_absolute_difference_mm": worst}
print(json.dumps({"scope": "z4m neutral Basis. Widths reproduce the historical sampling window; hand maximum and minimum are among sampled sections. Widths only; no appearance or motion verdict.",
    "candidate_sha256": candidate, "mesh_array_sha256": digest(array_path),
    "historical_report_sha256": digest(original), "sides": out}, indent=2))
