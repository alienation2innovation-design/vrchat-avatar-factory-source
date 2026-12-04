"""Read-only PNG/record verification; never imports or launches Blender.

Pillow reads encoded PNG values without a color transform. Normal data is
decoded as Non-Color; rows are flipped to Blender's lower-left convention.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
EXPECTED = {
    "flat": (0., 0., 1.), "tilted": (.36, .48, .8),
    "map_off": (0., 0., 1.), "rotated_uv": (-.48, .36, .8),
    "mirrored_uv": (-.36, .48, .8),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def angle(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.degrees(np.arccos(np.clip(
        np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1., 1.))))


def check(repo):
    repo = Path(repo).resolve()
    manifest = json.loads((HERE / "bindings.json").read_text())
    for rel, binding in manifest["archives"].items():
        archived = HERE / rel
        require(sha(archived) == binding["sha256"], f"archive hash: {rel}")
        require(sha(repo / binding["original_path"]) == binding["sha256"],
                f"original hash: {rel}")
    for rel, digest in manifest["code"].items():
        require(sha(repo / rel) == digest, f"code hash: {rel}")
    sys.path.insert(0, str(repo))
    from factory.supervisor import attest
    require(Path(attest.__file__).resolve() == repo / "factory/supervisor/attest.py",
            "foreign attestation module")
    parent = json.loads((HERE / "raw/parent.json").read_text())
    child = json.loads((HERE / "raw/child.json").read_text())
    attestation = attest.verify(parent, child)
    require(attestation["transaction_attestation"] == "PASS" and
            attestation["lease_held_across_subprocess"] and
            attestation["stage_returncode"] == 0, "failed transaction or stage")
    report = json.loads((HERE / "raw/report.json").read_text())
    source_sha = manifest["code"]["blender_scripts/qa/normal_transfer_probe.py"]
    require(parent["source_sha256"] == child["source_sha256"] ==
            report["launcher_binding"]["sha256"] == source_sha, "source binding")
    require(report["kernel"]["sha256"] ==
            manifest["code"]["blender_scripts/authoring/lb_retopo/s4_uvbake.py"],
            "kernel binding")
    require(report["status"] == "SYNTHETIC_TRANSFER_OBSERVED" and
            report["acceptance_gate"] is False and not report["scene_saved"] and
            report["avatar_inputs"] == [], "unsupported result claims")
    require(report["thresholds"] == {"max_sample_angle_degrees": 2.0,
            "decoded_length_min": .95, "decoded_length_max": 1.05,
            "min_map_on_off_angle_degrees": 25.0}, "changed thresholds")
    require(len(report["cases"]) == 5 and
            {row["case"] for row in report["cases"]} == set(EXPECTED), "case inventory")
    addresses = [[x, y] for y in range(20, 44) for x in range(20, 44)]
    result = []
    for row in report["cases"]:
        name = row["case"]
        image_path = HERE / "images" / (name + ".png")
        require(sha(image_path) == row["output_sha256"], f"output hash: {name}")
        with Image.open(image_path) as im:
            require(im.mode == "RGBA" and im.size == (64, 64), "PNG mode/size")
            pixels = np.flipud(np.asarray(im, dtype=np.float64)) / 255.
        encoded = np.array([pixels[y, x, :3] for x, y in addresses])
        decoded = encoded * 2. - 1.
        lengths = np.linalg.norm(decoded, axis=1)
        require(np.isfinite(decoded).all() and (lengths > 0).all(), "bad normals")
        directions = decoded / lengths[:, None]
        predicted = np.asarray(EXPECTED[name])
        errors = np.degrees(np.arccos(np.clip(directions @ predicted, -1., 1.)))
        require((errors <= 2).all() and (lengths >= .95).all() and
                (lengths <= 1.05).all(), f"sample bound failure: {name}")
        mean = directions.mean(axis=0)
        mean /= np.linalg.norm(mean)
        require(row["sample_addresses_xy"] == addresses and row["sample_count"] == 576
                and row["sample_origin"] == "LOWER_LEFT", "sample addresses")
        require(np.array_equal(row["expected_target_tangent_direction"], predicted),
                "expected vector differs")
        require(np.allclose(mean, row["mean_decoded_direction"], atol=3e-7, rtol=0)
                and abs(float(errors.max()) - row["max_angle_degrees"]) < 5e-5
                and abs(float(errors.mean()) - row["mean_angle_degrees"]) < 5e-5,
                f"Blender float32 vs PNG float64 directional discrepancy: {name}")
        require(np.allclose([lengths.min(), lengths.max()], row["decoded_length_range"],
                            atol=3e-7, rtol=0), "length discrepancy")
        require(row["passed"] and row["bad_sample_count"] == 0 and
                row["bad_sample_addresses_xy"] == [] and
                row["geometry_uv_normals_unchanged"] and
                row["before_sha256"] == row["after_sha256"], "failed recorded preservation")
        result.append({"case": name, "png_sha256": sha(image_path),
                       "sample_count": 576, "mean_direction": mean.tolist(),
                       "max_angle_degrees": float(errors.max()),
                       "length_range": [float(lengths.min()), float(lengths.max())],
                       "all_addressed_samples_pass": True,
                       "recorded_snapshot_hashes_match": True})
    by_name = {row["case"]: row for row in result}
    separation = angle(by_name["tilted"]["mean_direction"], by_name["map_off"]["mean_direction"])
    require(separation >= 25. and
            abs(separation - report["source_shader_detail_on_off_angle_degrees"]) < 5e-5,
            "on/off separation")
    return {"schema": "normal-transfer-saved-png-review/1", "status": "PASS",
            "reviewer": "Codex relay_generation_audit", "acceptance_gate": False,
            "bindings_sha256": sha(HERE / "bindings.json"),
            "independent_pixel_decoding": "Pillow uint8 / 255 float64; no color transform; lower-left addresses",
            "float32_report_agreement_tolerance": {"vector": 3e-7, "angle_degrees": 5e-5},
            "cases": result, "map_on_off_degrees": separation,
            "transaction_attestation": attestation["transaction_attestation"],
            "lease_held_across_subprocess": attestation["lease_held_across_subprocess"],
            "run_id": parent["run_id"], "parent_pid": parent["launcher_pid"],
            "child_pid": child["child_pid"], "stage_returncode": parent["child_returncode"],
            "second_blender_extraction": False, "blender_launched_by_review": False,
            "limits": ["Only 576 interior samples per constant planar field are independently measured.",
                       "Mesh before/after preservation is recorded hash equality, not independent array extraction.",
                       "Nonconstant detail, curved projection, seam padding, mips and Unity/VRChat parity remain unverified.",
                       "No avatar, visual, production or runtime acceptance."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--write", action="store_true", help="Create checked.json once; refuses overwrite")
    args = parser.parse_args()
    result = check(args.repo)
    path = HERE / "checked.json"
    if args.write:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        require(result == json.loads(path.read_text()), "checked result changed")
    print(json.dumps({"status": result["status"], "cases": len(result["cases"]),
                      "map_on_off_degrees": result["map_on_off_degrees"],
                      "transaction_attestation": result["transaction_attestation"]}))
