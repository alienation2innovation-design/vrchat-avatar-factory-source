"""Canonical production-base data: loaders, validators, hash conventions.

Pure math, no bpy. The M1A-R4-S1 canonical body lives as committed JSON
under `data/production_base/` — the deterministic, symmetrized Multires
L0 of the Gary-selected CC0 source (candidate-01,
GEO-body_female_realistic, Human Base Meshes v1.4.1). This module is
the single source of truth for how that data is read, validated, and
hashed; the authoring ingestion script and the unit/integration tests
both go through it.

Hash convention: SHA-256 over canonical JSON bytes (sorted keys,
compact separators, UTF-8). Positions/UVs are rounded to 6 decimals at
ingestion; rounding is sign-symmetric, so exact bilateral symmetry
survives it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from builder.v2 import mesh_checks

PRODUCTION_BASE_DIR = Path(__file__).resolve().parent / "data" / "production_base"
# Frozen historical stages of the canonical chain (exact bytes). The
# committed m1a-r4 stage is what Blender ingestion reproduces; the
# host-side promotion chain (knee loops -> axilla rings -> the m1b-r8
# face repair -> the lb1-r9 body reinforcement) turns it into the
# committed canonical revision.
R4_STAGE_DIR = PRODUCTION_BASE_DIR / "history" / "m1a-r4"
R6_STAGE_DIR = PRODUCTION_BASE_DIR / "history" / "m1a-r6"
R7_STAGE_DIR = PRODUCTION_BASE_DIR / "history" / "m1a-r7"
R8_STAGE_DIR = PRODUCTION_BASE_DIR / "history" / "m1b-r8"
ROUND_DECIMALS = 6

# The canonical geometry revision (GATE-LB-TOPO approved promotion)
# and the frozen per-revision topology expectations. "m1a-r4" is the
# ingestion stage; "m1a-r6" adds the knee loops (GATE-T2); "m1a-r7"
# the axilla fold rings + reserve (GATE-AXILLA); "m1b-r8-face"
# converts all 14 mouth-zone triangle faces to quads + the pinned
# commissure rotations + the floor10 lip-roll respace
# (GATE-M1B-TOPO, archived at history/m1b-r8/); the canonical
# "lb1-r9-body" revision adds the LB-1B0 body reinforcement rings —
# thigh +4/side, shin +2/side, waist/abdomen +3, hip/glute +1 =
# +344 verts / +344 faces / +688 triangles (body-topology-1.0.0).
CANONICAL_REVISION = "lb1-r9-body"
SOURCE_L0_TOPOLOGY_HASH = "b3271cc63ca1df27440983f6abf99735389d4fa8c15f5e1db72e9b8db6ffac32"
R6_TOPOLOGY_HASH = "16c538fa43c2e68861f8ea8104cd58953ffd4b7e44ef92662db8e3b232601bd8"
R7_TOPOLOGY_HASH = "33c2e9c0c8288d399ee02ac3d3d62bc330f5bfd24f71d52b2928b164708d26c3"
R8_TOPOLOGY_HASH = "895c1f68d5b08628d6c920e88a9a054727bbe4ad5d939c8f4f8189c993ddd958"
# lb1-r9-body: the GATE-LB-TOPO-APPROVED body reinforcement, derived
# deterministically from the archived m1b-r8 stage by
# body_topology.insert_body_loops (the reviewed candidate hash —
# promotion byte-verifies the promoted body against it).
R9_TOPOLOGY_HASH = "44231daddc0b862e83829b3f971188b90c717bfa3822ad6a8d40b91f7d487585"
# Candidate-era alias (the LB-1B0 review record refers to this name).
R9_CANDIDATE_TOPOLOGY_HASH = R9_TOPOLOGY_HASH
EXPECTATIONS = {
    "m1a-r4": {
        "verts": 10582, "faces": 10590, "loops": 42340,
        "quads": 10570, "tris_faces": 20, "triangles": 21160,
        "topology_hash": SOURCE_L0_TOPOLOGY_HASH,
    },
    "m1a-r6-knee-topology": {
        "verts": 10726, "faces": 10734, "loops": 42916,
        "quads": 10714, "tris_faces": 20, "triangles": 21448,
        "topology_hash": R6_TOPOLOGY_HASH,
    },
    "m1a-r7-axilla": {
        "verts": 10846, "faces": 10854, "loops": 43396,
        "quads": 10834, "tris_faces": 20, "triangles": 21688,
        "topology_hash": R7_TOPOLOGY_HASH,
    },
    "m1b-r8-face": {
        "verts": 10867, "faces": 10868, "loops": 43466,
        "quads": 10862, "tris_faces": 6, "triangles": 21730,
        "topology_hash": R8_TOPOLOGY_HASH,
    },
    "lb1-r9-body": {
        "verts": 11211, "faces": 11212, "loops": 44842,
        "quads": 11206, "tris_faces": 6, "triangles": 22418,
        "topology_hash": R9_TOPOLOGY_HASH,
    },
}
# The canonical revision's frozen topology hash (r9 since GATE-LB-TOPO).
CANONICAL_TOPOLOGY_HASH = EXPECTATIONS[CANONICAL_REVISION]["topology_hash"]

# Frozen expectations for the CANONICAL master topology (PC/master).
EXPECTED_VERTS = EXPECTATIONS[CANONICAL_REVISION]["verts"]
EXPECTED_FACES = EXPECTATIONS[CANONICAL_REVISION]["faces"]
EXPECTED_LOOPS = EXPECTATIONS[CANONICAL_REVISION]["loops"]
EXPECTED_QUADS = EXPECTATIONS[CANONICAL_REVISION]["quads"]
EXPECTED_TRIS_FACES = EXPECTATIONS[CANONICAL_REVISION]["tris_faces"]
EXPECTED_TRIANGLES = EXPECTED_QUADS * 2 + EXPECTED_TRIS_FACES  # 21,448


def canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_of_canonical(obj) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def write_data_file(path: Path, obj) -> None:
    """Deterministic on-disk form: canonical bytes + trailing newline."""
    path.write_bytes(canonical_json_bytes(obj) + b"\n")


def _load(name: str, base_dir: Path | None = None) -> dict:
    directory = PRODUCTION_BASE_DIR if base_dir is None else Path(base_dir)
    return json.loads((directory / name).read_text(encoding="utf-8"))


def load_base_body(base_dir: Path | None = None) -> dict:
    return _load("base_body.json", base_dir)


def load_symmetry_map(base_dir: Path | None = None) -> dict:
    return _load("symmetry_map.json", base_dir)


def load_landmarks(base_dir: Path | None = None) -> dict:
    return _load("landmarks.json", base_dir)


def load_provenance(base_dir: Path | None = None) -> dict:
    return _load("provenance.json", base_dir)


def canonical_mesh_hash(base: dict) -> str:
    return sha256_of_canonical(
        {"verts": base["verts"], "faces": base["faces"], "uvs": base["uv"]["uvs"]}
    )


def uv_hash(base: dict) -> str:
    return sha256_of_canonical({"layer": base["uv"]["layer"], "uvs": base["uv"]["uvs"]})


def symmetry_map_hash(sym: dict) -> str:
    return sha256_of_canonical({"partner": sym["partner"]})


def landmark_hash(landmarks: dict) -> str:
    return sha256_of_canonical({"sets": landmarks["sets"]})


def validate_base_body(base: dict, sym: dict,
                       revision: str = CANONICAL_REVISION) -> list[dict]:
    """Canonical-body check battery; [{name, ok, expected, actual}].

    `revision` selects the frozen topology expectations: the canonical
    revision by default; ingestion validates its "m1a-r4" stage."""
    expect = EXPECTATIONS[revision]
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})

    check("vert_count", len(verts) == expect["verts"], expect["verts"], len(verts))
    check("face_count", len(faces) == expect["faces"], expect["faces"], len(faces))
    loops = sum(len(f) for f in faces)
    check("loop_count", loops == expect["loops"], expect["loops"], loops)
    quads = sum(1 for f in faces if len(f) == 4)
    tris = sum(1 for f in faces if len(f) == 3)
    check("quad_count", quads == expect["quads"], expect["quads"], quads)
    check("tri_face_count", tris == expect["tris_faces"], expect["tris_faces"], tris)
    triangles = quads * 2 + tris
    check("triangle_count", triangles == expect["triangles"], expect["triangles"], triangles)

    # Topology is byte-frozen per revision: r4 equals the untouched
    # source L0; the canonical revision equals the frozen post-insertion
    # hash (regenerated only through the deterministic promotion chain).
    topo = mesh_checks.topology_hash(faces)
    check("topology_hash_matches_revision", topo == expect["topology_hash"],
          expect["topology_hash"], topo)

    # The S1 welded-topology battery (closed body: 0 boundary edges).
    # Deliberately NOT the v0.2 max-dihedral smoothness bound: that
    # threshold was calibrated for the procedural subdivided surface;
    # the sculpted production base legitimately folds past it at the
    # eyelid margins (118 mirror-paired edges > 85 deg, worst 179.9 deg)
    # — anatomy, not weld defects. The S1 acceptance battery is
    # closed/manifold/component/dupes/zero-area/winding/volume.
    components = mesh_checks.connected_components(len(verts), faces)
    check("single_connected_component", components == 1, 1, components)
    boundary = mesh_checks.boundary_edges(faces)
    check("closed_no_boundary_edges", len(boundary) == 0, 0, len(boundary))
    bad_manifold = mesh_checks.non_manifold_edges(faces)
    check("manifold_edges", not bad_manifold, [], bad_manifold[:8])
    bad_winding = mesh_checks.inconsistent_winding_edges(faces)
    check("consistent_winding", not bad_winding, [], bad_winding[:8])
    duplicates = mesh_checks.duplicate_vertex_pairs(verts)
    check("no_duplicate_vertices", not duplicates, [], duplicates[:8])
    smallest = mesh_checks.min_face_area(verts, faces)
    check(
        "no_zero_area_faces",
        smallest > mesh_checks.ZERO_AREA_EPSILON,
        f"> {mesh_checks.ZERO_AREA_EPSILON}",
        smallest,
    )
    volume = mesh_checks.signed_volume(verts, faces)
    check("positive_signed_volume", volume > 0.0, "> 0", round(volume, 9))

    # UV layer preserved: one uv pair per loop.
    check("uv_loop_count", len(base["uv"]["uvs"]) == loops, loops, len(base["uv"]["uvs"]))

    partner = sym["partner"]
    check("symmetry_map_length", len(partner) == len(verts), len(verts), len(partner))
    if len(partner) == len(verts):
        # Exact bilateral symmetry: partner is the exact x-mirror.
        asym = 0
        for i, p in enumerate(partner):
            xi, yi, zi = verts[i]
            xp, yp, zp = verts[p]
            if xi != -xp or yi != yp or zi != zp:
                asym += 1
        check("exact_bilateral_symmetry", asym == 0, 0, asym)
        centerline_off = sum(1 for i, p in enumerate(partner) if p == i and verts[i][0] != 0.0)
        check("centerline_x_exactly_zero", centerline_off == 0, 0, centerline_off)

    min_z = min(v[2] for v in verts)
    check("feet_on_ground_z0", min_z == 0.0, 0.0, min_z)

    return checks


def validate_landmarks(base: dict, landmarks: dict, sym: dict) -> list[dict]:
    """Landmark-contract battery: index validity, L/R mirror agreement
    under the proven symmetry map, containment, centroid spacing sanity."""
    verts = [tuple(v) for v in base["verts"]]
    partner = sym["partner"]
    sets: dict[str, list[int]] = landmarks["sets"]
    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})

    bad_index = [
        name
        for name, indices in sets.items()
        if not indices or any(not (0 <= i < len(verts)) for i in indices)
    ]
    check("landmark_indices_in_range", not bad_index, [], bad_index)

    bad_dupe = [name for name, indices in sets.items() if len(set(indices)) != len(indices)]
    check("landmark_indices_unique_per_set", not bad_dupe, [], bad_dupe)

    bad_sorted = [name for name, indices in sets.items() if indices != sorted(indices)]
    check("landmark_indices_sorted", not bad_sorted, [], bad_sorted)

    # Every .L set mirrors exactly onto the same-named .R set (and the
    # mirror agreement is exact because the mesh is exactly symmetric).
    mirror_bad = []
    for name in sorted(sets):
        if not name.endswith(".L"):
            continue
        twin = name[:-2] + ".R"
        if twin not in sets:
            mirror_bad.append((name, "missing " + twin))
            continue
        if sorted(partner[i] for i in sets[name]) != sets[twin]:
            mirror_bad.append((name, "mirror mismatch"))
    check("left_right_sets_mirror_under_map", not mirror_bad, [], mirror_bad)

    # Centerline sets map onto themselves under the symmetry map.
    center_bad = []
    for name in sorted(sets):
        if name.endswith(".L") or name.endswith(".R"):
            continue
        if sorted(partner[i] for i in sets[name]) != sets[name]:
            center_bad.append(name)
    check("centerline_sets_self_mirror", not center_bad, [], center_bad)

    # Containment: centroids inside the mesh bounding box.
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    bounds = ((min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs)))
    outside = []
    for name, indices in sorted(sets.items()):
        cx = sum(verts[i][0] for i in indices) / len(indices)
        cy = sum(verts[i][1] for i in indices) / len(indices)
        cz = sum(verts[i][2] for i in indices) / len(indices)
        for axis, c in enumerate((cx, cy, cz)):
            if not (bounds[axis][0] <= c <= bounds[axis][1]):
                outside.append(name)
                break
    check("landmark_centroids_inside_bounds", not outside, [], outside)

    return checks


def landmark_centroid(base: dict, landmarks: dict, name: str) -> tuple[float, float, float]:
    verts = base["verts"]
    indices = landmarks["sets"][name]
    n = len(indices)
    return (
        sum(verts[i][0] for i in indices) / n,
        sum(verts[i][1] for i in indices) / n,
        sum(verts[i][2] for i in indices) / n,
    )


def all_checks_pass(checks: list[dict]) -> bool:
    return all(c["ok"] for c in checks)
