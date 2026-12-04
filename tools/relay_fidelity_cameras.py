"""Derive the Relay fidelity camera set from the APPROVED MESHY SOURCE geometry and the reviewed interface's eye frames.

    python -m tools.relay_fidelity_cameras --source <model.glb> --interface <repaired-working-mesh.glb> --topology <eye-topology.json> \
        --registration <body-point.json> [--out docs/afgen/relay-baseline/derived-cameras-proposal.json]

READ-ONLY, host numpy only (no Blender, no Unity, no network).  The output is a PROPOSAL in the contract layout (``cameras.names`` / ``cameras.definitions`` /
``definitions_sha256``); it is not authoritative until a reviewed contract commit adopts it.

Binding rulings this tool implements:
  * The approved Meshy GLB is the binding construction and appearance authority.  Head extent, ``length_scale`` and framing come from ITS geometry.  The reviewed
    interface supplies only the eye openings (centres, forward / up frames), as a topology / control reference -- never an appearance reference.
  * Cameras are re-derived from the source and the interface.  NOTHING is read from a rejected candidate or its frames (``eye-author-views.json`` of 9f03d8ed or any
    other eye-author run): such paths are refused outright.
  * Views: matched whole head, face front, both 3/4 views, both obliques, tight left and right eye.  Orthographic, glTF Y-up, avatar looks toward +Z, avatar-left is +X.
  * ``length_scale`` is ONE value for every camera: the head height measured on the source (top of the head to the neck waist), so ``depth_p95_norm`` has a single unit.
Deterministic: same inputs, same bytes, same hash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from factory.qa import face_fidelity as FF
from factory.qa import face_masks as FM

SCHEMA = "relay-fidelity-camera-proposal/1"
TOOL_VERSION = "1"
SOURCE_SHA = "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140"
STANDOFF_M = 1.0
THREE_QUARTER_DEG = 35.0
OBLIQUE_DEG = 60.0
OBLIQUE_ELEVATION_DEG = 15.0
WHOLE_HEAD_MARGIN = 1.15          # field = margin * max(head height, head width)
FACE_FIELD_OVER_HEAD = 0.72       # face views: field = 0.72 * head height
FACE_EYE_MARGIN_M = 0.02
EYE_FIELD_OVER_OPENING = 2.5     # tight eye views: field = 2.5 * opening width (brow, lid band and cheek stay in frame)
NECK_WINDOW_M = (0.40, 0.15)      # the neck waist is searched between top-0.40 and top-0.15
NECK_BIN_M = 0.005
NECK_TIE = 1.02                   # slices within 2 % of the minimum width tie; the highest of them is the head/neck boundary
NECK_MIN_FRACTION = 0.002        # a width bin needs at least this fraction of all vertices (ignores a chin cap)
NAMES = ("whole_head_front", "face_front", "face_three_quarter_left", "face_three_quarter_right", "face_oblique_left", "face_oblique_right", "eye_left_tight", "eye_right_tight")


class CameraRefused(FF.FidelityRefused):
    """An input is missing, unbound, or is a rejected candidate's frame."""


def _r(x, nd=9):
    return round(float(x), nd)


def _vec(v):
    return [_r(x) for x in np.asarray(v, float)]


def canon_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


REJECTED_MARKERS = ("eye-author", "9f03d8ed", "rejected")


def refuse_rejected_inputs(*paths):
    """Cameras must never be derived from a rejected candidate or its frames."""
    for p in paths:
        s = str(p).replace("\\", "/").lower()
        for m in REJECTED_MARKERS:
            if m in s:
                raise CameraRefused(f"{p}: names a rejected candidate / eye-author run ({m!r}); cameras are derived from the approved source and the reviewed interface only")


def head_metrics(positions) -> dict:
    """top / neck waist / height / width / depth of the head from the SOURCE vertices (the neck waist is the narrowest well-populated slice in a declared window)."""
    P = np.asarray(positions, float)
    top = float(P[:, 1].max())
    lo, hi = top - NECK_WINDOW_M[0], top - NECK_WINDOW_M[1]
    edges = np.arange(np.floor(lo / NECK_BIN_M) * NECK_BIN_M, hi + NECK_BIN_M, NECK_BIN_M)
    bins = []
    for a in edges:
        sel = P[(P[:, 1] >= a) & (P[:, 1] < a + NECK_BIN_M)]
        if len(sel) >= NECK_MIN_FRACTION * len(P):
            bins.append((float(np.ptp(sel[:, 0])), float(a + NECK_BIN_M / 2)))
    if not bins:
        raise CameraRefused("no well-populated slice in the neck window: the source head cannot be measured")
    wmin = min(w for w, _ in bins)
    best = max((b for b in bins if b[0] <= wmin * NECK_TIE), key=lambda b: b[1])       # the highest slice that is as narrow as the waist (within NECK_TIE)
    neck = best[1]
    head = P[P[:, 1] >= neck]
    return {"top_y": _r(top), "neck_waist_y": _r(neck), "neck_waist_width": _r(best[0]), "height": _r(top - neck), "width": _r(np.ptp(head[:, 0])),
            "depth": _r(np.ptp(head[:, 2])), "centre_z": _r(0.5 * (head[:, 2].min() + head[:, 2].max()))}


def _camera(name, group, target, direction, up, scale, length_scale, res, expects, **extra):
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    t = np.asarray(target, float)
    c = {"name": name, "group": group, "projection": "orthographic", "position": _vec(t + d * STANDOFF_M), "target": _vec(t), "up": _vec(up),
         "resolution": [int(res), int(res)], "ortho_scale": _r(scale), "length_scale": _r(length_scale), "expects_eyes": sorted(expects)}
    c.update({k: (_r(v) if isinstance(v, float) else v) for k, v in extra.items()})
    return c


def _dir(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])


def derive_definitions(source_positions, eyes, *, resolution=1024) -> tuple:
    """-> (definitions list, head metrics).  eyes = face_masks.eye_geometry(...) in SOURCE space."""
    hm = head_metrics(source_positions)
    H = hm["height"]
    cl, cr = eyes["left"]["centre"], eyes["right"]["centre"]
    xm = 0.5 * (cl[0] + cr[0])
    eye_y = 0.5 * (cl[1] + cr[1])
    eye_z = 0.5 * (cl[2] + cr[2])
    up = [0.0, 1.0, 0.0]
    res = int(resolution)
    cams = [
        _camera("whole_head_front", "whole", [xm, 0.5 * (hm["top_y"] + hm["neck_waist_y"]), hm["centre_z"]], [0, 0, 1], up,
                WHOLE_HEAD_MARGIN * max(H, hm["width"]), H, res, ["left", "right"], azimuth_deg=0.0, elevation_deg=0.0),
    ]
    face_cy = 0.5 * (eye_y + hm["neck_waist_y"])
    face_t = [xm, face_cy, eye_z]
    eye_top = max(float(eyes[s]["points"][:, 1].max()) for s in ("left", "right"))
    face_scale = max(FACE_FIELD_OVER_HEAD * H, 2.0 * (eye_top - face_cy + FACE_EYE_MARGIN_M))      # both openings always sit inside the face field with a margin
    cams.append(_camera("face_front", "face", face_t, [0, 0, 1], up, face_scale, H, res, ["left", "right"], azimuth_deg=0.0, elevation_deg=0.0))
    for name, az, near in (("face_three_quarter_left", THREE_QUARTER_DEG, "left"), ("face_three_quarter_right", -THREE_QUARTER_DEG, "right")):
        cams.append(_camera(name, "face", face_t, _dir(az, 0.0), up, face_scale, H, res, [near], azimuth_deg=az, elevation_deg=0.0))
    for name, az, near in (("face_oblique_left", OBLIQUE_DEG, "left"), ("face_oblique_right", -OBLIQUE_DEG, "right")):
        cams.append(_camera(name, "face", face_t, _dir(az, OBLIQUE_ELEVATION_DEG), up, face_scale, H, res, [near], azimuth_deg=az, elevation_deg=OBLIQUE_ELEVATION_DEG))
    for side in ("left", "right"):
        g = eyes[side]
        scale = np.ceil(EYE_FIELD_OVER_OPENING * g["width_mm"] / 1000.0 * 1000.0) / 1000.0
        cams.append(_camera(f"eye_{side}_tight", "eye", g["centre"], g["normal"], g["up"], scale, H, res, [side], side=side))
    assert tuple(c["name"] for c in cams) == NAMES
    return cams, hm


def build_proposal(source_path, interface_path, topology_path, registration_path, *, expected_source_sha=SOURCE_SHA, resolution=1024) -> dict:
    refuse_rejected_inputs(source_path, interface_path, topology_path, registration_path)
    sp = Path(source_path)
    if not sp.is_file():
        raise CameraRefused(f"the approved source is missing: {sp}")
    s0 = FF._file_sha(sp)
    if s0 != expected_source_sha:
        raise CameraRefused(f"the source hashes {s0[:12]}, not the approved {expected_source_sha[:12]}")
    src = FF.load_glb_mesh(sp)
    M = FM.read_registration(registration_path)
    iface = FF.load_glb_mesh(interface_path)
    eyes = FM.eye_geometry(iface, topology_path, M)
    defs, hm = derive_definitions(src["positions"], eyes, resolution=resolution)
    for c in defs:
        FF.normalize_camera(c)                                   # every definition must be a valid frozen camera
    if FF._file_sha(sp) != s0:
        raise CameraRefused("the source changed while the cameras were derived")
    sha = canon_sha(defs)
    return {
        "schema": SCHEMA, "status": "PROPOSAL_NOT_AUTHORITATIVE", "tool": {"name": "tools.relay_fidelity_cameras", "version": TOOL_VERSION},
        "note": ("Derived from the approved Meshy source geometry (binding construction and appearance authority) and the reviewed interface's eye openings "
                 "(topology / control reference, never an appearance reference).  Nothing here is a threshold, an approval or a ruling; a reviewed contract commit must adopt it."),
        "inputs": {"source": {"path": sp.name, "sha256_start": s0, "sha256_end": s0, "unchanged": True},
                   "interface": {"path": Path(interface_path).name, "sha256": FF._file_sha(interface_path)},
                   "topology": {"path": Path(topology_path).name, "sha256": FF._file_sha(topology_path)},
                   "registration": {"path": Path(registration_path).name, "sha256": FF._file_sha(registration_path), "to_source": [[_r(v, 12) for v in r] for r in M.tolist()]},
                   "rejected_candidate_frames_used": False},
        "convention": "glTF Y-up metres; the avatar looks toward +Z; avatar-left is +X; orthographic; ortho_scale = full view height; standoff 1 m",
        "rule": {"length_scale": "ONE value for every camera = source head height (top of head to the neck waist), so depth_p95_norm has a single unit",
                 "whole_head_front": f"field = {WHOLE_HEAD_MARGIN} x max(head height, head width)", "face_*": f"field = {FACE_FIELD_OVER_HEAD} x head height, centred between the eye line and the neck waist",
                 "three_quarter": f"azimuth +/-{THREE_QUARTER_DEG} deg", "oblique": f"azimuth +/-{OBLIQUE_DEG} deg, elevation +{OBLIQUE_ELEVATION_DEG} deg",
                 "eye_*_tight": f"centred on the interface opening, looking along the eye frame forward, field = {EYE_FIELD_OVER_OPENING} x opening width"},
        "head": hm,
        "eyes": {s: {"centre_source_m": _vec(eyes[s]["centre"]), "forward": _vec(eyes[s]["normal"]), "up": _vec(eyes[s]["up"]), "opening_width_mm": _r(eyes[s]["width_mm"], 4),
                     "opening_height_mm": _r(eyes[s]["height_mm"], 4)} for s in ("left", "right")},
        "cameras": {"names": [c["name"] for c in defs], "definitions": defs, "definitions_sha256": sha},
        "limitations": ["the neck-waist rule is a measured heuristic on the source, not a segmentation; it fixes head height and thus length_scale",
                        "oblique elevation and the 35 / 60 degree azimuths are proposals (decision D1)",
                        "eye frames come from the interface's views.source; the right and left eye cameras are NOT forced mirror images (the real openings are not exact mirrors)"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Derive the Relay fidelity camera proposal from the approved source + reviewed interface (read-only).")
    ap.add_argument("--source", required=True)
    ap.add_argument("--source-sha256", default=SOURCE_SHA)
    ap.add_argument("--interface", required=True)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--registration", required=True)
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--out", default=None, help="write the proposal JSON here (otherwise print it)")
    a = ap.parse_args(argv)
    try:
        doc = build_proposal(a.source, a.interface, a.topology, a.registration, expected_source_sha=a.source_sha256, resolution=a.resolution)
    except FF.FidelityRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(doc, indent=1, sort_keys=False) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(json.dumps({"out": a.out, "definitions_sha256": doc["cameras"]["definitions_sha256"], "cameras": doc["cameras"]["names"]}))
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
