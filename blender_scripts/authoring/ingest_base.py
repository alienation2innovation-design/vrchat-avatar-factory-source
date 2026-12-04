"""M1A-R4-S1 canonical base ingestion (authoring, one-shot, deterministic).

Converts the Gary-selected CC0 source (candidate-01,
`GEO-body_female_realistic`, Human Base Meshes v1.4.1) into the
canonical Avatar Factory production body data. Run headless with the
pinned Blender:

  blender --background --factory-startup --python \
      blender_scripts/authoring/ingest_base.py [-- --out <dir>]

Pipeline (all deterministic, the staging bundle is opened READ-ONLY and
never saved):
  1. hash the staging archive + .blend (provenance),
  2. extract Multires LEVEL 0 of the body (topology/index order + UVs
     untouched) and record the eye meshes as reference hashes only
     (production eyes are deferred to M1B),
  3. build the geometry-SEEDED symmetry map and run the full
     topological PROOF — any failure STOPS ingestion (exit 1, report
     printed; no guessing, no silent repair),
  4. symmetrize (pair-average) into exact bilateral symmetry, centerline
     x = 0, feet on z = 0, round to 6 decimals,
  5. validate the canonical body (mesh_checks battery + symmetry) and
     export canonical JSON (sorted keys, compact, newline-terminated) —
     byte-identical on every re-run from the same staging bundle,
  6. if the frozen landmarks.json is present, validate it and write the
     complete provenance.json (including the skeleton-fit hash).

L0 is the PC/master topology (~21,160 body triangles). It is NOT
Quest-ready: a separate deterministic optimized derivative is a later
milestone. L1-L3 sculpt detail stays in the immutable staging bundle
as upstream authoring/detail reference only.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BLENDER_SCRIPTS = REPO_ROOT / "blender_scripts"
sys.path.insert(0, str(BLENDER_SCRIPTS))

import bpy  # noqa: E402

from builder.v2 import base_data, mesh_checks, symmetry  # noqa: E402

STAGING_DIR = REPO_ROOT / "builds" / "_adoption" / "human-base-meshes-v1.4.1"
STAGING_ARCHIVE = STAGING_DIR / "human-base-meshes-bundle-v1.4.1.zip"
STAGING_BLEND = (
    STAGING_DIR / "extracted" / "human-base-meshes-bundle-v1.4.1" / "human_base_meshes_bundle.blend"
)
SOURCE_OBJECT = "GEO-body_female_realistic"
EYE_OBJECTS = (SOURCE_OBJECT + ".eye.L", SOURCE_OBJECT + ".eye.R")
MULTIRES_LEVEL = 0  # base cage — the frozen PC/master runtime topology

INGEST_VERSION = "ingest-base-1.0.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message: str) -> None:
    print(f"INGEST FAIL: {message}")
    sys.exit(1)


def report_checks(title: str, checks: list[dict]) -> bool:
    ok = base_data.all_checks_pass(checks)
    print(f"[{title}] {'ALL PASS' if ok else 'FAILED'}")
    for c in checks:
        if not c["ok"]:
            print(f"  FAIL {c['name']}: expected {c['expected']}, actual {c['actual']}")
    return ok


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    # Since the m1a-r6 promotion, ingestion output is the m1a-r4 STAGE
    # of the canonical chain, not the canonical data itself — writing it
    # over data/production_base/ would clobber the promoted canonical
    # revision. --out is therefore REQUIRED (the committed stage lives
    # at data/production_base/history/m1a-r4/; canonical regeneration is
    # authoring/promote_base.py).
    if "--out" not in argv:
        fail(
            "--out <dir> is required: ingestion produces the m1a-r4 STAGE "
            "(canonical is the promoted m1a-r6 revision; see promote_base.py)"
        )
    out_dir = Path(argv[argv.index("--out") + 1])
    if out_dir.resolve() == base_data.PRODUCTION_BASE_DIR.resolve():
        fail(
            "refusing to write the r4 stage over the promoted canonical "
            "data dir; use a staging dir and promote_base.py"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in (STAGING_ARCHIVE, STAGING_BLEND):
        if not path.is_file():
            fail(f"staging file missing: {path}")

    archive_sha = sha256_file(STAGING_ARCHIVE)
    blend_sha = sha256_file(STAGING_BLEND)
    print(f"archive sha256: {archive_sha}")
    print(f"blend   sha256: {blend_sha}")

    bpy.ops.wm.open_mainfile(filepath=str(STAGING_BLEND))

    obj = bpy.data.objects.get(SOURCE_OBJECT)
    if obj is None or obj.type != "MESH":
        fail(f"source object {SOURCE_OBJECT!r} not found in staging .blend")
    mesh = obj.data
    multires = [m for m in obj.modifiers if m.type == "MULTIRES"]
    if not multires:
        fail("source object has no Multires modifier (expected 3 levels)")

    # Multires LEVEL 0 is the base mesh data itself; higher levels live
    # in the modifier and are deliberately NOT evaluated.
    raw_verts = [(v.co.x, v.co.y, v.co.z) for v in mesh.vertices]
    faces = [tuple(p.vertices) for p in mesh.polygons]
    if [l.vertex_index for l in mesh.loops] != [v for f in faces for v in f]:
        fail("loop order does not match flattened face order")
    if len(mesh.uv_layers) != 1:
        fail(f"expected exactly one UV layer, found {[l.name for l in mesh.uv_layers]}")
    uv_layer = mesh.uv_layers[0]
    raw_uvs = [(d.vector.x, d.vector.y) for d in uv_layer.uv]

    source_topology = mesh_checks.topology_hash(faces)
    if source_topology != base_data.SOURCE_L0_TOPOLOGY_HASH:
        fail(
            "source L0 topology hash mismatch: "
            f"{source_topology} != {base_data.SOURCE_L0_TOPOLOGY_HASH}"
        )

    # Eye meshes: provenance/reference ONLY (production eyes are M1B).
    eye_refs = []
    for name in EYE_OBJECTS:
        eye = bpy.data.objects.get(name)
        if eye is None or eye.type != "MESH":
            fail(f"reference eye object {name!r} not found")
        eye_faces = [tuple(p.vertices) for p in eye.data.polygons]
        eye_refs.append(
            {
                "object": name,
                "vert_count": len(eye.data.vertices),
                "face_count": len(eye_faces),
                "topology_hash": mesh_checks.topology_hash(eye_faces),
                "ingested": False,
                "note": "reference only - production eye geometry is deferred to M1B",
            }
        )

    # ---- the S1 hard gate: seeded map + full topological proof ----
    try:
        seeded = symmetry.build_symmetry_map(raw_verts)
    except ValueError as exc:
        fail(f"symmetry seeding failed: {exc}")
    partner = seeded["partner"]
    proof = symmetry.verify_symmetry_map(raw_verts, faces, partner)
    if not report_checks("symmetry proof", proof):
        fail(
            "the topology-valid symmetry map could not be proven - STOP "
            "(no guessing, no silent repair; return to Plan Mode)"
        )

    finite = [d for d in seeded["pair_distance"] if d != float("inf")]
    max_pair_mm = max(finite) * 1000.0
    self_pairs = sum(1 for i, p in enumerate(partner) if p == i)

    # ---- symmetrize + normalize + round ----
    sym_verts = symmetry.symmetrize(raw_verts, partner)
    movement_mm = symmetry.max_symmetrization_movement(raw_verts, sym_verts) * 1000.0
    z_shift = min(v[2] for v in sym_verts)
    nd = base_data.ROUND_DECIMALS
    canon_verts = [
        [round(x, nd), round(y, nd), round(z - z_shift, nd)] for x, y, z in sym_verts
    ]
    canon_uvs = [[round(u, nd), round(v, nd)] for u, v in raw_uvs]

    base = {
        "asset": "production-base-body",
        "source_object": SOURCE_OBJECT,
        "pose": "A-pose (source pose; canonical bind/authoring pose - see provenance)",
        "verts": canon_verts,
        "faces": [list(f) for f in faces],
        "uv": {"layer": uv_layer.name, "uvs": canon_uvs},
    }
    sym_map = {
        "asset": "production-base-body symmetry map",
        "partner": partner,
        "seed_center_x": seeded["seed_center_x"],
        "max_seed_pair_distance_mm": round(max_pair_mm, 6),
        "hard_max_pair_distance_mm": symmetry.MIRROR_MAX_DISTANCE * 1000.0,
        "self_pair_count": self_pairs,
        "max_symmetrization_movement_mm": round(movement_mm, 6),
        "proof": "all-pass (see builder.v2.symmetry.verify_symmetry_map)",
    }

    body_checks = base_data.validate_base_body(base, sym_map, revision="m1a-r4")
    if not report_checks("canonical body", body_checks):
        fail("canonical body validation failed after symmetrization")
    # The frozen map must also prove out against the CANONICAL verts.
    canon_proof = symmetry.verify_symmetry_map(
        [tuple(v) for v in canon_verts], faces, partner
    )
    if not report_checks("canonical symmetry proof", canon_proof):
        fail("symmetry proof failed on the canonical (symmetrized) body")

    base_data.write_data_file(out_dir / "base_body.json", base)
    base_data.write_data_file(out_dir / "symmetry_map.json", sym_map)
    print(f"wrote {out_dir / 'base_body.json'}")
    print(f"wrote {out_dir / 'symmetry_map.json'}")

    landmarks_path = out_dir / "landmarks.json"
    if not landmarks_path.is_file():
        print(
            "landmarks.json not present - provenance.json NOT written "
            "(author landmarks via propose_landmarks.py, then re-run)"
        )
        return

    landmarks = json.loads(landmarks_path.read_text(encoding="utf-8"))
    lm_checks = base_data.validate_landmarks(base, landmarks, sym_map)
    if not report_checks("landmarks", lm_checks):
        fail("frozen landmarks failed validation")

    from builder.v2 import skeleton_fit  # imported late: needs landmarks

    layout = skeleton_fit.fit_skeleton(base, landmarks)
    fit_checks = skeleton_fit.validate_fit(base, layout)
    if not report_checks("skeleton fit", fit_checks):
        fail("skeleton fit failed validation")

    provenance = {
        "asset": "production-base-body",
        "ingest_version": INGEST_VERSION,
        "source": {
            "bundle": "Human Base Meshes v1.4.1 (official Blender.org asset bundle)",
            "license": "CC0 (see assets/REGISTRY.json + builds/_adoption license evidence)",
            "archive_sha256": archive_sha,
            "blend_sha256": blend_sha,
            "object": SOURCE_OBJECT,
            "l0_topology_hash": source_topology,
            "multires_levels_in_source": int(multires[0].total_levels),
            "selected_multires_level": MULTIRES_LEVEL,
            "upstream_detail_levels": "L1-L3 sculpt detail preserved in the immutable staging bundle as authoring/detail reference only (never runtime)",
        },
        "normalization": {
            "pose": "A-pose kept from source (unweighted canonical mesh is never re-posed; deterministic weighted T-pose calibration is a later milestone)",
            "symmetrization": "pair-average under the proven symmetry map; centerline x = 0 exactly",
            "z_shift_applied_m": round(z_shift, 9),
            "rounding_decimals": nd,
        },
        "canonical": {
            "vert_count": len(canon_verts),
            "face_count": len(faces),
            "loop_count": sum(len(f) for f in faces),
            "triangle_count": base_data.EXPECTATIONS["m1a-r4"]["triangles"],
            "topology_hash": source_topology,
            "canonical_mesh_hash": base_data.canonical_mesh_hash(base),
            "uv_hash": base_data.uv_hash(base),
            "symmetry_map_hash": base_data.symmetry_map_hash(sym_map),
            "landmark_hash": base_data.landmark_hash(landmarks),
            "landmark_set_count": len(landmarks["sets"]),
            "max_seed_pair_distance_mm": round(max_pair_mm, 6),
            "max_symmetrization_movement_mm": round(movement_mm, 6),
        },
        "skeleton_fit": {
            "version": skeleton_fit.SKELETON_FIT_VERSION,
            "skeleton": "vrchat-humanoid-v2 (54 bones, frozen contract)",
            "fit_hash": skeleton_fit.fit_hash(layout),
            "previous": {
                "version": skeleton_fit.SKELETON_FIT_V1_VERSION,
                "fit_hash": skeleton_fit.SKELETON_FIT_V1_HASH,
                "superseded_by": "R1 (GATE-S2 root-cause fix): finger PIP/DIP re-derived on each MCP->tip axis at anatomical fractions (v1 BFS-band joints measured up to 1:0.95:1.19 phalanx ratios vs the anatomical ~1:0.63:0.40); thumb chain re-based at the CMC (v1 Thumb1 began at the thumb MCP, 66.7 mm from the wrist, making opposition impossible); knee pivot moved posterior to the condylar axis (v1 sat centered at 53% of knee depth). Bone POSITIONS only - bone set/names/hierarchy/eye axes unchanged; mesh/topology/UVs/symmetry map/landmark sets byte-identical.",
            },
            "constants": {
                "finger_pip_fraction": skeleton_fit.FINGER_PIP_FRACTION,
                "finger_dip_fraction": skeleton_fit.FINGER_DIP_FRACTION,
                "thumb_cmc_fraction": skeleton_fit.THUMB_CMC_FRACTION,
                "thumb_ip_fraction": skeleton_fit.THUMB_IP_FRACTION,
                "knee_pivot_depth_fraction": skeleton_fit.KNEE_PIVOT_DEPTH_FRACTION,
            },
        },
        "eyes_reference_only": eye_refs,
        "head_status": "PROVISIONAL - single welded source topology kept for S1 continuity; M1B decides keep-and-morph vs head-swap before any face investment",
        "quest_status": "L0 is the PC/master topology; NOT Quest-ready (body alone exceeds even the Quest Poor triangle threshold); a separate deterministic optimized derivative is a later milestone. Triangle count is only one VRChat Performance Rank input.",
    }
    base_data.write_data_file(out_dir / "provenance.json", provenance)
    print(f"wrote {out_dir / 'provenance.json'}")
    print("INGEST OK")


if __name__ == "__main__":
    main()
