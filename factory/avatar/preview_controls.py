"""Pure (Blender-free) control logic for the live-preview viewer, so it can be tested on the host.

The viewer script imports this module; nothing here touches bpy.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

#: Blink-contract frames: each key is an ABSOLUTE pose (value 1.0) relative to Basis.
FRAME_KEYS = {25: "AF_Blink_025", 50: "AF_Blink_050", 75: "AF_Blink_075", 100: "Blink"}

#: modes whose viewer applies deformation (shape keys / eye-look) and says so in its banner.
FUNCTIONAL_MODES = {"eye_author": "functional Blink shape keys AF_Blink_025/050/075/Blink + eye-look (diagnostic, NOT certified)"}
READ_ONLY_MAPPING_MODES = {"eye_mapping", "eye_mapping2", "eye_mapping3"}


def banner_mode_line(mode: str) -> str:
    """Accurate capability statement for the identity banner."""
    if mode in FUNCTIONAL_MODES:
        return f"MODE {mode}: {FUNCTIONAL_MODES[mode]}"
    if mode in READ_ONLY_MAPPING_MODES:
        return f"MODE {mode} (read-only; no Blink deformation)"
    return f"MODE {mode}"


def blink_mix(percent: float, available=None) -> dict[str, float]:
    """Shape-key weights for any Blink percentage 0..100.

    Frames are absolute poses, so between two frames the pose is the linear mix of the two
    neighbouring keys (0 = Basis). `available` restricts to keys that exist; a missing helper key
    falls back to scaling the full `Blink` key.
    """
    p = float(min(max(percent, 0.0), 100.0))
    out = {k: 0.0 for k in FRAME_KEYS.values()}
    if p > 0:
        if p <= 25:  # Basis (neutral) -> frame 25
            out[FRAME_KEYS[25]] = p / 25.0
        else:
            lo = 25 if p <= 50 else 50 if p <= 75 else 75
            hi = lo + 25
            t = (p - lo) / 25.0
            out[FRAME_KEYS[lo]] = 1.0 - t
            out[FRAME_KEYS[hi]] = t
    if available is not None:
        if not all(k in available for k in FRAME_KEYS.values() if out[k] > 0):
            out = {k: 0.0 for k in FRAME_KEYS.values()}
            if "Blink" in available:
                out["Blink"] = p / 100.0
        out = {k: v for k, v in out.items() if k in available}
    return out


#: the glTF node names of an assembled Relay face and the side each eye node carries.
BODY_NODE = "Relay_Body"
EYE_NODES = {"left": "Relay_LeftEye", "right": "Relay_RightEye"}
INCOMPLETE_LABEL = "FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY"
INCOMPLETE_BANNER = "*** FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY - REGION ONLY ***"


def read_glb_json(path) -> dict:
    """The JSON chunk of a binary glTF (pure python). Raises ValueError for anything that is not a readable GLB."""
    data = Path(path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"not a binary glTF: {path}")
    length, kind = struct.unpack_from("<I4s", data, 12)
    if kind != b"JSON" or 20 + length > len(data):
        raise ValueError(f"GLB has no readable JSON chunk: {path}")
    try:
        return json.loads(data[20:20 + length].decode("utf-8"))
    except ValueError as exc:
        raise ValueError(f"GLB JSON chunk is not valid JSON: {path}: {exc}") from exc


def inventory_from_glb_json(gltf: dict) -> dict:
    """{nodes: [names], shape_keys: {mesh name: [target names]}, materials: [names]} from a parsed glTF document."""
    nodes = [n.get("name", "") for n in gltf.get("nodes", []) if isinstance(n, dict)]
    keys = {}
    for i, m in enumerate(gltf.get("meshes", [])):
        names = (m.get("extras") or {}).get("targetNames")
        if names is None:
            for prim in m.get("primitives", []):
                names = (prim.get("extras") or {}).get("targetNames")
                if names:
                    break
        if names:
            keys[m.get("name") or f"mesh{i}"] = list(names)
    mats = [m.get("name", "") for m in gltf.get("materials", []) if isinstance(m, dict)]
    return {"nodes": nodes, "shape_keys": keys, "materials": mats}


def inventory_matches(expected: dict, observed: dict) -> dict:
    """Every expected node / shape key / material must be observed; extras in `observed` are reported, not failures.

    Name lists are compared as sets. `ok` is False when anything expected is missing.
    """
    missing, extra = {}, {}
    for field in ("nodes", "materials"):
        exp, obs = set(expected.get(field) or []), set(observed.get(field) or [])
        if exp - obs:
            missing[field] = sorted(exp - obs)
        if obs - exp:
            extra[field] = sorted(obs - exp)
    exp_k = {k for ks in (expected.get("shape_keys") or {}).values() for k in ks}
    obs_k = {k for ks in (observed.get("shape_keys") or {}).values() for k in ks}
    if exp_k - obs_k:
        missing["shape_keys"] = sorted(exp_k - obs_k)
    if obs_k - exp_k:
        extra["shape_keys"] = sorted(obs_k - exp_k)
    return {"ok": not missing, "missing": missing, "extra": extra}


def read_region_marker(path, gltf: dict | None = None) -> dict | None:
    """REGION_ONLY marker: GLB `asset.extras.region_packet`, else the sidecar `region-packet.json` beside the file."""
    if gltf is not None:
        m = ((gltf.get("asset") or {}).get("extras") or {}).get("region_packet")
        if isinstance(m, dict) and m:
            return m
    side = Path(path).with_name("region-packet.json")
    if side.is_file():
        try:
            m = json.loads(side.read_text("utf-8"))
        except ValueError:
            return {"packet_kind": "UNREADABLE_SIDECAR"}
        if isinstance(m, dict) and m:
            return m
    return None


def assembly_status(nodes) -> dict:
    """Which parts of the assembled face (body + both eyes) a node list holds."""
    names = set(nodes)
    parts = (BODY_NODE, *EYE_NODES.values())
    present = [n for n in parts if n in names]
    missing = [n for n in parts if n not in names]
    return {"present": present, "missing": missing, "has_body": BODY_NODE in names,
            "sides": [s for s, n in EYE_NODES.items() if n in names], "complete": not missing}


def classify_packet(nodes, marker) -> dict:
    """COMPLETE / REGION_ONLY / REFUSED for a preview of an eye-author artifact.

    REFUSED: a whole-face-looking artifact (Relay_Body present) missing an eye; a partial artifact with no REGION_ONLY
    marker; an artifact with no eye node at all.
    """
    st = assembly_status(nodes)
    region_marked = bool(marker) and marker.get("packet_kind") == "REGION_ONLY"
    problems = []
    if st["has_body"] and not st["complete"]:
        problems.append("whole-face artifact (" + BODY_NODE + " present) is missing " + ", ".join(st["missing"])
                        + " -- an incomplete assembly is never published as a face")
    elif not st["sides"]:
        problems.append("artifact holds no Relay eye node; nothing to show")
    elif not st["complete"] and not region_marked:
        problems.append("partial artifact (missing " + ", ".join(st["missing"]) + ") carries no REGION_ONLY marker")
    kind = "REFUSED" if problems else ("COMPLETE" if st["complete"] else "REGION_ONLY")
    return {"kind": kind, "problems": problems, **st}


def packet_labels(incomplete_assembly: dict | None) -> dict:
    """Banner / permanent-label text for a packet; empty strings for a complete assembly."""
    if not incomplete_assembly:
        return {"banner": "", "label": ""}
    present = ", ".join(incomplete_assembly.get("present") or []) or "none"
    missing = ", ".join(incomplete_assembly.get("missing") or []) or "none"
    return {"banner": INCOMPLETE_BANNER,
            "label": f"{incomplete_assembly.get('label') or INCOMPLETE_LABEL} (present: {present}; missing: {missing})"}


def default_state(mode: str, regions: list[dict], final_view: str | None = None, sides=None) -> dict:
    """The interactive state the viewer must reach and stay in: candidate only, face framed, material.

    `sides` (default: both) restricts the Left/Right controls to eyes actually present. A region packet has no face
    region, so the frame falls back to `final_view`, else the first declared region.
    """
    names = [r["name"] for r in regions]
    face = next((n for n in names if "face" in n.lower() and not n.lower().startswith("source")), None)
    frame = final_view if final_view in names else face
    if frame is None and names:
        frame = names[0]
    sides = ("left", "right") if sides is None else tuple(sides)
    controls = ["Face"] if face else []
    controls += [f"{s.title()} Eye" for s in ("left", "right") if s in sides]
    controls += ["Material", "Clay", "Wireframe", "Compare Source",
                 "Blink slider", "Blink 0", "Blink 25", "Blink 50", "Blink 75", "Blink 100",
                 "Look center", "Look up", "Look down", "Look in", "Look out"]
    return {"source_visible": False, "candidate_visible": True, "shading": "MATERIAL", "blink_percent": 0.0,
            "frame_region": frame,
            "controls": controls if mode in FUNCTIONAL_MODES else ["Face", "Material", "Clay", "Wireframe", "Compare Source"]}


def compare_matrix_blender(target_to_source_gltf) -> list[list[float]]:
    """Source->candidate placement matrix in Blender (Z-up) coordinates from the glTF registration."""
    M = np.asarray(target_to_source_gltf, float)
    if M.shape != (4, 4) or not np.isfinite(M).all() or abs(np.linalg.det(M[:3, :3])) < 1e-12:
        raise ValueError("invalid registration matrix")
    C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)  # glTF Y-up -> Blender Z-up
    src_to_tgt = np.linalg.inv(M)
    return (C @ src_to_tgt @ np.linalg.inv(C)).tolist()


def label_text(compare_on: bool, preview_id: str, candidate_sha: str, source_sha: str, incomplete=None) -> str:
    """Permanent viewport label text; a region packet carries the FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY line."""
    if compare_on:
        text = f"SOURCE - original Meshy {source_sha[:12]} (matched camera/scale)"
    else:
        text = f"CANDIDATE (diagnostic) {candidate_sha[:12]}  preview {preview_id}"
    prefix = packet_labels(incomplete)["label"]
    return f"{prefix}  |  {text}" if prefix else text
