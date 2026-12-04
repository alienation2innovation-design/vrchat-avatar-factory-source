"""Hash-bound source/garment derivation contract for Lord Z's clean body."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


CONTRACT_PATH = Path("contracts/source/lord-z-body-derivation.json")


class DerivationContractRefused(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(*, repo_root, authority: dict) -> dict:
    root = Path(repo_root)
    path = root / CONTRACT_PATH
    try:
        contract = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DerivationContractRefused(f"Lord Z derivation contract is unreadable: {exc}") from exc
    expected = contract.get("source_authority") or {}
    checks = {
        "glb_sha256": authority.get("glb_sha256"),
        "meshy_task_id": authority.get("meshy_task_id"),
        "binding_record_id": authority.get("binding_record_id"),
        "prescreen_verdict": authority.get("prescreen_verdict"),
        "prescreen_evidence_sha256": authority.get("prescreen_evidence_sha256"),
        "scope": authority.get("scope"),
    }
    mismatch = [key for key, value in checks.items() if expected.get(key) != value]
    if mismatch:
        raise DerivationContractRefused(
            f"Lord Z derivation contract does not bind resolved source authority fields {mismatch}")
    inventory = [row.get("id") for row in contract.get("garment_inventory", [])]
    authored = contract.get("authored_under_garment_regions")
    derived = contract.get("derived_under_garment_regions")
    sockets = contract.get("authored_socket_regions")
    interfaces = contract.get("open_interface_regions")
    if (inventory != ["shorts"] or authored != [] or
            derived != ["under_shorts_offset"] or sockets != [] or
            interfaces != ["tail-root"]):
        raise DerivationContractRefused(
            "Lord Z derivation contract must declare shorts as the only garment "
            "with derived under-shorts offset and an open tail-root interface")
    parameter_set = contract.get("source_parameter_set") or {}
    if (parameter_set.get("path") != "contracts/source/lord-z-torso-parameters.json" or
            parameter_set.get("source_sha256") != authority.get("glb_sha256")):
        raise DerivationContractRefused(
            "Lord Z derivation contract does not bind the current source torso-parameter set")
    return contract | {"path": str(path), "sha256": _sha256(path)}


def skin_mask(colours, contract: dict):
    """Classify body-skin texels using the exact active contract."""
    colours = np.asarray(colours, dtype=np.int16)
    rule = contract["source_skin_classifier"]
    r, g, b = colours[:, 0], colours[:, 1], colours[:, 2]
    return ((r - g >= int(rule["r_minus_g_min"])) &
            (b - g >= int(rule["b_minus_g_min"])) &
            (r >= int(rule["r_min"])) & (b >= int(rule["b_min"])))


def register_and_weld_master(vertices, faces, colours, *, repo_root,
                             authority: dict, contract: dict,
                             legacy_loader_offset=None, tolerance_m=1e-6):
    """Apply the authority prescreen registration and remove GLB export splits.

    Production receives source-frame vertices and replays the exact registration
    measured by the passing plate-match prescreen. ``legacy_loader_offset`` is
    accepted only for historical fixture replay. Meshy can duplicate coincident vertices at UV/material seams;
    those duplicates made the old connected-component cleanup erase the entire
    approved skin surface.  Only spatially coincident vertices are welded here.
    """
    root = Path(repo_root)
    evidence_path = Path(authority.get("prescreen_evidence_path", ""))
    if not evidence_path.is_absolute():
        evidence_path = root / evidence_path
    try:
        evidence_bytes = evidence_path.read_bytes()
        evidence = json.loads(evidence_bytes)
    except (OSError, json.JSONDecodeError) as exc:
        raise DerivationContractRefused(
            f"source registration evidence is unreadable: {exc}") from exc
    actual_evidence_sha = hashlib.sha256(evidence_bytes).hexdigest()
    if actual_evidence_sha != authority.get("prescreen_evidence_sha256"):
        raise DerivationContractRefused(
            "source registration evidence hash does not match authority")
    if (evidence.get("verdict") != "PRESCREEN_PASS" or
            evidence.get("task_id") != authority.get("meshy_task_id") or
            evidence.get("glb_sha256") != authority.get("glb_sha256")):
        raise DerivationContractRefused(
            "source registration requires the authority's PRESCREEN_PASS evidence")
    registration = evidence.get("registration") or {}
    required = {"uniform_scale", "flip_yaw_180", "feet_to_z0",
                "translate_after_scale_m"}
    if set(registration) < required:
        raise DerivationContractRefused(
            f"source registration evidence lacks {sorted(required - set(registration))}")

    source = np.asarray(vertices, dtype=float).copy()
    if legacy_loader_offset is not None:
        source -= np.asarray(legacy_loader_offset, dtype=float)
    if bool(registration["flip_yaw_180"]):
        source[:, :2] *= -1.0
    source *= float(registration["uniform_scale"])
    if bool(registration["feet_to_z0"]):
        source[:, 2] -= float(source[:, 2].min())
    source += np.asarray(registration["translate_after_scale_m"], dtype=float)

    faces = np.asarray(faces, dtype=np.int64)
    colours = np.asarray(colours, dtype=np.uint8)
    if len(source) != len(colours) or faces.ndim != 2 or faces.shape[1] != 3:
        raise DerivationContractRefused(
            "source registration needs one colour per vertex and triangular faces")
    if tolerance_m <= 0:
        raise DerivationContractRefused("source weld tolerance must be positive")

    quantized = np.rint(source / float(tolerance_m)).astype(np.int64)
    _unique, first, inverse = np.unique(
        quantized, axis=0, return_index=True, return_inverse=True)
    counts = np.bincount(inverse)
    welded_vertices = np.zeros((len(first), 3), dtype=float)
    np.add.at(welded_vertices, inverse, source)
    welded_vertices /= counts[:, None]

    # Preserve the exposed-skin side of a UV/material split so the contract's
    # classifier does not turn a real skin seam into a garment boundary.
    welded_colours = colours[first].copy()
    skin_rows = np.flatnonzero(skin_mask(colours, contract))
    first_skin = np.full(len(first), len(source), dtype=np.int64)
    np.minimum.at(first_skin, inverse[skin_rows], skin_rows)
    has_skin = first_skin < len(source)
    welded_colours[has_skin] = colours[first_skin[has_skin]]

    welded_faces = inverse[faces]
    nondegenerate = ((welded_faces[:, 0] != welded_faces[:, 1]) &
                     (welded_faces[:, 1] != welded_faces[:, 2]) &
                     (welded_faces[:, 2] != welded_faces[:, 0]))
    removed_degenerate = int((~nondegenerate).sum())
    welded_faces = welded_faces[nondegenerate]
    canonical = np.sort(welded_faces, axis=1)
    _canonical_unique, unique_face_rows = np.unique(
        canonical, axis=0, return_index=True)
    unique_face_rows.sort()
    removed_duplicate = int(len(welded_faces) - len(unique_face_rows))
    welded_faces = welded_faces[unique_face_rows]
    if not len(welded_vertices) or not len(welded_faces):
        raise DerivationContractRefused("registered source mesh is empty")

    merged_distance = np.linalg.norm(
        source - welded_vertices[inverse], axis=1)
    report = {
        "prescreen_evidence_path": str(evidence_path),
        "prescreen_evidence_sha256": actual_evidence_sha,
        "registration": registration,
        "input_vertices": int(len(source)),
        "welded_vertices": int(len(welded_vertices)),
        "input_faces": int(len(faces)),
        "welded_faces": int(len(welded_faces)),
        "removed_degenerate_faces": removed_degenerate,
        "removed_duplicate_faces": removed_duplicate,
        "weld_tolerance_m": float(tolerance_m),
        "max_weld_displacement_mm": float(merged_distance.max() * 1000.0),
    }
    return welded_vertices, welded_faces, welded_colours, report


def assert_zone_report(report: dict) -> None:
    under = [row["zone"] for row in report.get("zones", [])
             if row.get("status") == "AUTHORED_UNDER_GARMENT"]
    allowed = {"under_shorts"}
    if not set(under).issubset(allowed):
        raise DerivationContractRefused(
            f"authored-under-garment zones are outside the shorts-only contract: {under}")
    tail = next((row for row in report.get("zones", [])
                 if row.get("zone") == "tail_socket"), None)
    if tail is not None:
        socket_gate = tail.get("socket_gate") or {}
        if tail.get("status") != "AUTHORED_SOCKET":
            raise DerivationContractRefused(
                "tail_socket must be declared AUTHORED_SOCKET")
        required = {"ring_planarity_mm", "collar_dihedral_p95_deg",
                    "non_ring_boundary_edges", "pelvis_clearance_mm"}
        if not required <= set(socket_gate):
            raise DerivationContractRefused(
                "authored tail socket geometry was not fully measured: "
                f"{socket_gate}")
