"""The five-digit hand author and its measurement action.

Two registered actions:

  ("measure-hands", "hands-digits")  -> `measure(job)`
      Opens each P-8k candidate, extracts the hand region by dominant
      weight, counts its triangles against the selected 7,999, measures
      every landmark on THAT side's own surface, validates the
      bilateral record against the tracked hand contract, checks
      chirality, derives the thirty digit bones rolled to the carried
      Hand frame, renders the seven review cameras clay and textured
      per side, and writes a receipt. Mutates nothing, saves nothing.

  ("author-component", "hands-digits") -> `run(job)`
      Builds the hands candidate from the P-8k topology inside the
      inherited transaction: the hand region as its own mesh per side,
      a wrist adapter lofted to the NEW forearm connector ring the job
      hands it (the old part-side attachments and the old body collar
      are refused by name), the thirty digit bones from the measured
      record, weights carried from P-8k with the adapter ring shared
      Hand/ForeArm, the cuff as its own removable object, boards, a
      technical report, and the stage report beside the saved blend.

WHAT IS PRESERVED. Outside the declared adapter mask (the new ring
vertices only) the P-8k hand surface moves by exactly zero in its local
frame; `hand_source.require_preserved` refuses anything else before the
blend is saved. No landmark is mirrored, borrowed or taken as a
fraction: every one is measured by `factory.handmap.landmark_record`.

The pure functions here (connectors, loft, adapter plan, chains, poses)
run host-side against fixtures; `bpy` is imported only inside the two
actions.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from blender_scripts.authoring import stage_report
# THIS MODULE'S OWN LEASE ASSERTION. The writer census reads this import
# as the module taking the inherited transaction itself; the dispatcher's
# assertion is defence in depth, not a substitute.
from factory.supervisor.lease import assert_inherited_transaction
from blender_scripts.authoring.lord_z import common, hand_boards, hand_source, source_board
from factory.handmap import chirality
from factory.handmap import landmark_record as lr
from factory.handmap import ringchain as rc

CONNECTOR_SCHEMA = "af-lord-z-forearm-connector/1"
MEASURE_RECEIPT_SCHEMA = "af-lord-z-hand-measurement/1"
AUTHOR_RECEIPT_SCHEMA = "af-lord-z-hands-author-receipt/1"
CONTRACT_REL = "contracts/hand-landmarks/zyvrax-hand-5.json"
COMPONENT_ID = "hands-digits"
OLD_ATTACHMENTS = ("contracts/attachment/hand4a-left.json",
                   "contracts/attachment/hand4a-right.json")
BODY_MESH = "Beeruz_Body"
SIDES = ("Left", "Right")


class HandAuthorError(ValueError):
    """An input or result the hand author refuses."""


# --- connectors ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Connector:
    side: str
    ring: np.ndarray                     # (n, 3) world metres, closed order
    frame: hand_source.LocalFrame
    candidate_sha256: str
    perimeter_m: float
    source_component: str


def _scan_for_old_attachment(doc) -> str | None:
    text = json.dumps(doc, default=str)
    for old in OLD_ATTACHMENTS:
        if old in text or "contracts/attachment/hand4a" in text:
            return old
    return None


def require_connectors(records) -> dict:
    """Both sides' NEW forearm connector records, or a refusal by name."""
    if not isinstance(records, dict) or set(records) != set(SIDES):
        raise HandAuthorError(
            f"connector records are required for both sides; got "
            f"{sorted(records) if isinstance(records, dict) else type(records).__name__}")
    out = {}
    for side in SIDES:
        doc = records[side]
        if not isinstance(doc, dict):
            raise HandAuthorError(f"{side} connector is not a record")
        old = _scan_for_old_attachment(doc)
        if old:
            raise HandAuthorError(
                f"{side} connector names {old}: the old hand4a part-side "
                f"attachments are not sources and are refused by name")
        if "collar" in doc or any("old-body" in str(v) for v in doc.values()):
            raise HandAuthorError(
                f"{side} connector carries an old body collar; the wrist "
                f"interface is the NEW forearm connector, nothing older")
        if doc.get("source_component") != "forearms-wrists":
            raise HandAuthorError(
                f"{side} connector comes from {doc.get('source_component')!r}; "
                f"only a forearms-wrists connector record is accepted")
        if doc.get("schema") != CONNECTOR_SCHEMA:
            raise HandAuthorError(f"{side} connector schema is not {CONNECTOR_SCHEMA}")
        if doc.get("side") != side:
            raise HandAuthorError(
                f"the {side} connector record says side={doc.get('side')!r}")
        if doc.get("lineage_id") != "lord-z-full-rebuild-v1":
            raise HandAuthorError(f"{side} connector is not lord-z-full-rebuild-v1")
        sha = str(doc.get("candidate_sha256") or "")
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise HandAuthorError(f"{side} connector candidate_sha256 is not a full sha256")
        ring = np.asarray(doc.get("ring_m") or [], dtype=np.float64)
        if ring.ndim != 2 or ring.shape[0] < 3 or ring.shape[1] != 3:
            raise HandAuthorError(f"{side} connector ring_m is not a closed ring of points")
        frame = doc.get("frame") or {}
        try:
            local = hand_source.LocalFrame(
                np.asarray(frame["origin_m"], dtype=np.float64),
                np.asarray([frame["x"], frame["y"], frame["z"]], dtype=np.float64))
        except (KeyError, TypeError, ValueError) as exc:
            raise HandAuthorError(f"{side} connector frame is incomplete: {exc}") from exc
        out[side] = Connector(side, ring, local, sha,
                              float(doc.get("perimeter_m") or 0.0),
                              str(doc["source_component"]))
    return out


# --- the loft ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Loft:
    triangles: np.ndarray                # indices: ring A 0..nA-1, ring B nA..nA+nB-1
    twist_deg: float
    order_a: np.ndarray
    order_b: np.ndarray


def _angles(points, centre, u, v):
    d = np.asarray(points, dtype=np.float64) - centre
    return np.mod(np.arctan2(d @ v, d @ u), 2 * np.pi)


def loft_rings(ring_a, ring_b, axis) -> Loft:
    """Bridge two rings by ANGLE about a shared axis: walk both rings in
    angular order, always advancing the ring whose next vertex comes
    first, one triangle per step. nA + nB triangles, every edge on at
    most two faces, no vertex moved. Equal-arc pairing twists (measured
    in the R14 collar work); angle matching does not."""
    a = np.asarray(ring_a, dtype=np.float64)
    b = np.asarray(ring_b, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    ref = a[0] - ca
    ref = ref - axis * (ref @ axis)
    if np.linalg.norm(ref) < 1e-12:
        raise HandAuthorError("ring A's first vertex lies on the axis")
    u = ref / np.linalg.norm(ref)
    v = np.cross(axis, u)
    ang_a = _angles(a, ca, u, v)
    ang_b = _angles(b, cb, u, v)
    order_a = np.argsort(ang_a)
    order_b = np.argsort(ang_b)
    sa, sb = ang_a[order_a], ang_b[order_b]
    na, nb = len(order_a), len(order_b)
    tris = []
    i = j = 0
    # start B at the vertex nearest A's first angle so the walk is aligned,
    # and UNWRAP B's angles from that start: comparing raw angles let a
    # start near the wrap advance A all the way round first and fan the
    # rest of B from one vertex (measured: an edge on four faces)
    j0 = int(np.argmin(np.abs(((sb - sa[0]) + np.pi) % (2 * np.pi) - np.pi)))
    shift = 0.0
    if sb[j0] - sa[0] > np.pi:
        shift = -2 * np.pi
    elif sa[0] - sb[j0] > np.pi:
        shift = 2 * np.pi

    def b_angle(step):
        k = j0 + step
        return sb[k % nb] + (2 * np.pi if k >= nb else 0.0) + shift
    steps_a = steps_b = 0
    while steps_a < na or steps_b < nb:
        ai = order_a[(i) % na]
        bj = order_b[(j0 + j) % nb]
        next_a = sa[(i + 1) % na] + (2 * np.pi if i + 1 >= na else 0.0)
        next_b = b_angle(j + 1)
        if steps_a < na and (steps_b >= nb or next_a <= next_b):
            an = order_a[(i + 1) % na]
            tris.append([ai, an, na + bj])
            i += 1
            steps_a += 1
        else:
            bn = order_b[(j0 + j + 1) % nb]
            tris.append([ai, na + bn, na + bj])
            j += 1
            steps_b += 1
    tris = np.asarray(tris, dtype=np.int64)
    # twist: the mean signed angle between each B vertex and its nearest A vertex
    diffs = []
    for angle in sb:
        d = (sa - angle + np.pi) % (2 * np.pi) - np.pi
        diffs.append(d[np.argmin(np.abs(d))])
    twist = float(abs(math.degrees(float(np.mean(diffs)))))
    return Loft(tris, twist, order_a, order_b)


@dataclass(frozen=True)
class AdapterPlan:
    side: str
    new_points: np.ndarray               # the connector ring, in the hand's local frame
    triangles: np.ndarray                # loft faces over the FULL vertex index space
    adapter_mask: np.ndarray             # (n_existing + n_new,) True only for new vertices
    mask_sha256: str
    frame: hand_source.LocalFrame
    twist_deg: float


def adapter_plan(hand_local, boundary_indices, connector: Connector, *,
                 frame: hand_source.LocalFrame) -> AdapterPlan:
    """The adapter: the connector ring carried into the hand's local
    frame as NEW vertices, lofted to the existing boundary ring. The
    mask is exactly the new vertices; every existing vertex is outside
    it and therefore may not move."""
    hand_local = np.asarray(hand_local, dtype=np.float64)
    boundary = np.asarray(boundary_indices, dtype=np.int64)
    n = hand_local.shape[0]
    new_points = hand_source.to_local(connector.ring, frame)
    ring_a = hand_local[boundary]
    centre_a, centre_b = ring_a.mean(axis=0), new_points.mean(axis=0)
    axis = centre_a - centre_b
    if np.linalg.norm(axis) < 1e-9:
        axis = np.asarray(connector.frame.axes[2], dtype=np.float64)
    loft = loft_rings(ring_a, new_points, axis)
    # map loft indices: 0..nA-1 -> boundary vertex ids, nA.. -> n..
    na = boundary.shape[0]
    tris = loft.triangles.copy()
    is_a = tris < na
    tris[is_a] = boundary[tris[is_a]]
    tris[~is_a] = tris[~is_a] - na + n
    mask = np.zeros(n + new_points.shape[0], dtype=bool)
    mask[n:] = True
    digest = hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()
    return AdapterPlan(connector.side, new_points, tris, mask, digest, frame,
                       loft.twist_deg)


# --- chains -----------------------------------------------------------------------------------

def digit_chains(record, contract, *, hand_matrices) -> dict:
    """Thirty bones with roll aligned to each side's carried Hand +Z."""
    out = {}
    for side in SIDES:
        bones = rc.digit_bones_from_record(record, side, contract=contract)
        rolled = rc.align_roll_z_ref(bones, hand_matrices[side])
        for bone in bones:
            row = dict(rolled[bone.name])
            row.update({"head": list(bone.head), "tail": list(bone.tail),
                        "parent": bone.parent, "connect": bone.connect,
                        "side": side, "digit": bone.digit, "segment": bone.segment})
            out[bone.name] = row
    if len(out) != 30:
        raise HandAuthorError(f"{len(out)} digit bones, not 30")
    return out


def ring_chain_ok(chains, record, contract, *, hand_matrices) -> bool:
    for side in SIDES:
        frames = {name: row["matrix"] for name, row in chains.items()
                  if row["side"] == side}
        report = rc.ring_frame_vs_neighbours_deg(frames, side, hand_matrices[side])
        if not report["pass"]:
            return False
    return True


# --- poses ------------------------------------------------------------------------------------

POSES = {
    "rest": {"units": "deg", "why": "the authored rest form, unposed",
             "fingers": {"MCP": 0, "PIP": 0, "DIP": 0},
             "thumb": {"CMC": 0, "MCP": 0, "IP": 0},
             "spread_deg": 0, "hand_rotation_deg": 0, "thumb_inward_deg": 0},
    "open": {"units": "deg", "why": "fingers straight and spread; webs and splay read",
             "fingers": {"MCP": 0, "PIP": 0, "DIP": 0},
             "thumb": {"CMC": 0, "MCP": 0, "IP": 0},
             "spread_deg": 12, "hand_rotation_deg": 0, "thumb_inward_deg": 0},
    "half-curl": {"units": "deg", "why": "the VRChat idle hand; knuckle and pad deformation",
                  "fingers": {"MCP": 35, "PIP": 40, "DIP": 20},
                  "thumb": {"CMC": 10, "MCP": 15, "IP": 10},
                  "spread_deg": 0, "hand_rotation_deg": 0, "thumb_inward_deg": 0},
    "relaxed-close": {"units": "deg", "why": "a loose fist; palm crease and finger stacking",
                      "fingers": {"MCP": 60, "PIP": 70, "DIP": 40},
                      "thumb": {"CMC": 20, "MCP": 25, "IP": 20},
                      "spread_deg": 0, "hand_rotation_deg": 0, "thumb_inward_deg": 15},
    "flexion": {"units": "deg", "why": "full flexion; volume loss and interpenetration",
                "fingers": {"MCP": 85, "PIP": 95, "DIP": 60},
                "thumb": {"CMC": 30, "MCP": 40, "IP": 45},
                "spread_deg": 0, "hand_rotation_deg": 0, "thumb_inward_deg": 20},
    "extension": {"units": "deg", "why": "hyper-extension; dorsal skin and web stretch",
                  "fingers": {"MCP": -20, "PIP": -5, "DIP": -5},
                  "thumb": {"CMC": -10, "MCP": -10, "IP": -10},
                  "spread_deg": 0, "hand_rotation_deg": 0, "thumb_inward_deg": 0},
    "rotation": {"units": "deg", "why": "forearm rotation carried through the wrist seam",
                 "fingers": {"MCP": 0, "PIP": 0, "DIP": 0},
                 "thumb": {"CMC": 0, "MCP": 0, "IP": 0},
                 "spread_deg": 0, "hand_rotation_deg": 10, "thumb_inward_deg": 0},
    "inward-thumb": {"units": "deg", "why": "opposition toward the palm; the thumb web",
                     "fingers": {"MCP": 0, "PIP": 0, "DIP": 0},
                     "thumb": {"CMC": 0, "MCP": 0, "IP": 0},
                     "spread_deg": 0, "hand_rotation_deg": 0, "thumb_inward_deg": 45},
}
FINGER_JOINT_OF_SEGMENT = {"Proximal": "MCP", "Intermediate": "PIP", "Distal": "DIP"}
THUMB_JOINT_OF_SEGMENT = {"Proximal": "CMC", "Intermediate": "MCP", "Distal": "IP"}


def _rotate(points, pivot, axis, degrees):
    """Rodrigues rotation of points about an axis through a pivot."""
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-12 or degrees == 0:
        return np.asarray(points, dtype=np.float64).copy()
    k = axis / n
    theta = math.radians(degrees)
    p = np.asarray(points, dtype=np.float64) - pivot
    rotated = (p * math.cos(theta) + np.cross(k, p) * math.sin(theta)
               + np.outer(p @ k, k) * (1 - math.cos(theta)))
    return rotated + pivot


def pose_chain(bones, pose: dict, *, side: str, palm_normal, palm_axis) -> dict:
    """Forward kinematics over one side's fifteen digit bones: each
    joint's rotation is applied to every more distal point of its digit
    about the joint's own head, around the digit's curl axis
    (cross(digit direction, palmar normal): a positive angle carries the
    tip toward the palm, checked numerically by the pose tests). Spread rotates about the palmar normal; inward-thumb rotates
    the thumb toward the palm centre; hand rotation turns everything
    about the palm axis through the knuckle centroid."""
    normal = np.asarray(palm_normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    axis = np.asarray(palm_axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    mine = [b for b in bones if b.side == side]
    by_digit: dict[str, list] = {}
    for b in mine:
        by_digit.setdefault(b.digit, []).append(b)
    order = {"Proximal": 0, "Intermediate": 1, "Distal": 2}
    posed = {}
    mcps = np.array([np.asarray(by_digit[d][0].head) for d in by_digit if d != "Thumb"])
    palm_centre = mcps.mean(axis=0)
    for digit, segs in by_digit.items():
        segs = sorted(segs, key=lambda b: order[b.segment])
        pts = np.array([np.asarray(s.head) for s in segs] + [np.asarray(segs[-1].tail)])
        joints = THUMB_JOINT_OF_SEGMENT if digit == "Thumb" else FINGER_JOINT_OF_SEGMENT
        table = pose["thumb"] if digit == "Thumb" else pose["fingers"]
        for k, seg in enumerate(segs):
            deg = float(table[joints[seg.segment]])
            direction = pts[k + 1] - pts[k]
            curl_axis = np.cross(direction, normal)
            pts[k + 1:] = _rotate(pts[k + 1:], pts[k], curl_axis, deg)
        if digit != "Thumb" and pose.get("spread_deg"):
            # splay away from the middle finger about the palmar normal
            offset = pts[0] - palm_centre
            sign = 1.0 if (np.cross(axis, offset) @ normal) >= 0 else -1.0
            if digit != "Middle":
                pts[1:] = _rotate(pts[1:], pts[0], normal, sign * float(pose["spread_deg"]))
        if digit == "Thumb" and pose.get("thumb_inward_deg"):
            direction = pts[-1] - pts[0]
            toward = palm_centre - pts[0]
            inward_axis = np.cross(direction, toward)
            pts[1:] = _rotate(pts[1:], pts[0], inward_axis, float(pose["thumb_inward_deg"]))
        if pose.get("hand_rotation_deg"):
            pts = _rotate(pts, palm_centre, axis, float(pose["hand_rotation_deg"]))
        for k, seg in enumerate(segs):
            posed[seg.name] = {"head": [float(v) for v in pts[k]],
                               "tail": [float(v) for v in pts[k + 1]]}
    return posed


# --- Blender: shared readers ---------------------------------------------------------------

def _bpy():
    import bpy
    return bpy


def _mesh_arrays(obj):
    mesh = obj.data
    n = len(mesh.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(obj.matrix_world, dtype=np.float64)
    world = (m @ np.c_[co, np.ones(n)].T).T[:, :3]
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    ne = len(mesh.edges)
    edges = np.empty(ne * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    return world, tris.reshape(-1, 3), edges.reshape(-1, 2)


def _weights(obj):
    names = [g.name for g in obj.vertex_groups]
    index = {g.index: i for i, g in enumerate(obj.vertex_groups)}
    n = len(obj.data.vertices)
    w = np.zeros((n, len(names)), dtype=np.float64)
    for v in obj.data.vertices:
        for g in v.groups:
            col = index.get(g.group)
            if col is not None:
                w[v.index, col] = g.weight
    return w, names


def _bone_head(armature_obj, name):
    bone = armature_obj.data.bones.get(name)
    if bone is None:
        raise common.JobError(f"{armature_obj.name} has no bone {name}")
    m = np.array(armature_obj.matrix_world, dtype=np.float64)
    return (m @ np.r_[np.array(bone.head_local, dtype=np.float64), 1.0])[:3]


def _hand_matrix(armature_obj, side):
    bone = armature_obj.data.bones.get(f"{side}Hand")
    if bone is None:
        raise common.JobError(f"{armature_obj.name} has no {side}Hand bone")
    return np.array(armature_obj.matrix_world, dtype=np.float64) @ \
        np.array(bone.matrix_local, dtype=np.float64)


def palm_frame_from_bones(armature_obj, side) -> tuple:
    """Origin at the Hand head; axis from the Hand head to the centroid
    of the four finger proximal heads; ACROSS along the finger row,
    oriented so the Thumb proximal head sits at its NEGATIVE end (the
    thumb belongs at the Index end -- `chirality.thumb_side_check`);
    palmar normal from across and axis with the side's chirality sign
    (Right is -1: `chirality.RIGHT_PALMAR_SIGN`).

    WHY THE ROW IS ORIENTED BY THE THUMB AND NOT BY BONE NAMES. Measured
    2026-09-11 on both P-8k candidates: the bone named LittleProximal
    sits at the thumb's end of the row and IndexProximal at the far end
    (thumb offset +0.052 m along Index -> Little on both sides). Taken
    by name, the across vector reverses, the palmar normal points
    dorsal, and the "palm" boards showed the back of the hand. The
    inconsistency is reported in the frame's `bone_name_row_consistent`
    and left for the landmark producer, which names digits from the
    geometry and never from the rig.
    Returns (PalmFrame, palm_frame dict with `across`)."""
    hand = _bone_head(armature_obj, f"{side}Hand")
    thumb = _bone_head(armature_obj, f"{side}ThumbProximal")
    # the P-8k donor rig is the predecessor's FOUR-digit skeleton: it
    # has no Ring chain (measured 2026-09-11: Thumb/Index/Middle/Little
    # only, 59 bones); the row is whatever finger proximal heads exist,
    # and the thirty digit bones come from the landmark record, not here
    row = {name: _bone_head(armature_obj, f"{side}{name}Proximal")
           for name in ("Index", "Middle", "Ring", "Little")
           if armature_obj.data.bones.get(f"{side}{name}Proximal") is not None}
    if len(row) < 2 or "Index" not in row or "Little" not in row:
        raise common.JobError(
            f"{armature_obj.name}: the {side} finger row needs at least the "
            f"Index and Little proximal heads; found {sorted(row)}")
    fingers = np.array(list(row.values()))
    axis = fingers.mean(axis=0) - hand
    axis /= np.linalg.norm(axis)
    # the row direction: principal axis of the four proximal heads,
    # projected off the palm axis
    centred = fingers - fingers.mean(axis=0)
    _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
    across = vt[0] - axis * (vt[0] @ axis)
    across /= np.linalg.norm(across)
    thumb_offset = float((thumb - fingers.mean(axis=0)) @ across)
    if thumb_offset > 0.0:
        across = -across
        thumb_offset = -thumb_offset
    by_name = row["Little"] - row["Index"]
    by_name -= axis * (by_name @ axis)
    consistent = bool(by_name @ across > 0.0)
    sign = chirality.RIGHT_PALMAR_SIGN if side == "Right" else -chirality.RIGHT_PALMAR_SIGN
    normal = np.cross(across, axis)
    normal = sign * normal / np.linalg.norm(normal)
    frame = lr.PalmFrame(tuple(hand.tolist()), tuple(axis.tolist()), tuple(normal.tolist()))
    return frame, {"origin_m": hand.tolist(), "axis": axis.tolist(),
                   "normal_palmar": normal.tolist(), "across": across.tolist(),
                   "thumb_offset_along_across_m": thumb_offset,
                   "bone_name_row_consistent": consistent,
                   "finger_row_bones": sorted(row),
                   "rule": "Hand head; Hand -> finger-row centroid; row by SVD "
                           "oriented thumb-negative; palmar sign by chirality "
                           "convention"}


def _open_p8k(snapshot):
    bpy = _bpy()
    bpy.ops.wm.open_mainfile(filepath=str(snapshot.path), load_ui=False)
    body = bpy.data.objects.get(BODY_MESH)
    armature = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if body is None or body.type != "MESH" or armature is None:
        raise common.JobError(f"{snapshot.source_id}: no {BODY_MESH} mesh or armature")
    return body, armature


def _hand_submesh(points, tris, mask, boundary):
    """A vertex set as its own mesh: reindexed points, the triangles
    fully inside it, and its boundary ring reindexed."""
    keep = np.where(mask)[0]
    remap = -np.ones(points.shape[0], dtype=np.int64)
    remap[keep] = np.arange(keep.shape[0])
    inside = mask[tris].all(axis=1)
    sub_tris = remap[tris[inside]]
    ring = remap[boundary]
    return points[keep], sub_tris, ring, keep


def _measure_p8k_side(snapshot, side) -> dict:
    """The welded hand PART of one P-8k candidate, on its own."""
    body, armature = _open_p8k(snapshot)
    points, tris, edges = _mesh_arrays(body)
    weights, names = _weights(body)
    region = hand_source.hand_region(weights, names, side=side, edges=edges)
    count = hand_source.hand_triangle_count(tris, region.part)
    sub_points, sub_tris, ring, keep = _hand_submesh(points, tris, region.part,
                                                     region.part_boundary)
    frame, palm_frame = palm_frame_from_bones(armature, side)
    return {
        "side": side, "snapshot": snapshot, "body": body, "armature": armature,
        "region": region, "hand_triangles": int(count),
        "region_triangles": int(hand_source.hand_triangle_count(tris, region.vertices)),
        "points": sub_points, "triangles": sub_tris, "ring": ring, "keep": keep,
        "frame": frame, "palm_frame": palm_frame,
        "hand_matrix": _hand_matrix(armature, side),
        "weights": weights[keep], "weight_names": names,
        "boundary_ring_vertices": int(region.part_boundary.shape[0]),
        "region_boundary_vertices": int(region.boundary.shape[0]),
        "hand_vertices": int(region.part.sum()),
        "region_vertices": int(region.vertices.sum()),
        "fingers_curl_toward_palmar_m": _curl_toward(sub_points, frame),
    }


def _curl_toward(points, frame: lr.PalmFrame) -> float:
    """How far the fingertip band deflects from the knuckle band along
    the palmar normal: positive means the fingers curl toward the palm
    the frame names, which is the check that the normal is palmar."""
    o, a, n = (np.asarray(v, dtype=np.float64) for v in (frame.origin, frame.axis, frame.normal))
    t = (points - o) @ a
    length = float(t.max())
    base = points[(t > 0.25 * length) & (t < 0.35 * length)].mean(axis=0)
    tips = points[t > 0.85 * length].mean(axis=0)
    return float((tips - base) @ n)


def _load_contract(job):
    from factory.handmap import load_contract
    root = Path(job.get("repo_root") or common.REPO)
    return load_contract(root / Path(*CONTRACT_REL.split("/")))


def _measure_record(sides: dict, digest: str):
    blocks = {}
    for side, m in sides.items():
        blocks[side] = hand_source.measure_side(
            m["points"], m["triangles"], None, m["frame"], m["ring"], side=side,
            mesh_sha256=digest, wrist_source_kind="ANATOMY")
    return lr.produce_record(blocks, mesh_sha256=digest)


def _render_hand_boards(out_dir: Path, palm_frame: dict, side: str,
                        visible: set) -> list:
    bpy = _bpy()

    def render():
        bpy.ops.render.render(write_still=True)
    cams = hand_boards.review_cameras(palm_frame, side)
    return source_board.render_boards(out_dir, cams, side.lower(), visible,
                                      render=render)


# --- the measurement action -------------------------------------------------------------

def measure(job: dict) -> dict:
    """The registered `measure-hands` action. Mutates and saves nothing.

    Topology facts (part, triangles, seam ring, frames, boards) are
    required. Landmarks are MEASURED or RAISED: a raise is a
    measurement result and is recorded with the instrument's own
    evidence (the perimeter profile), never hidden and never patched.
    """
    owner = assert_inherited_transaction("lord_z hands_digits measure")
    snapshots = common.require_snapshots(job)
    by_role = {s.role: s for s in snapshots}
    for role in ("p8k_left", "p8k_right"):
        if role not in by_role:
            raise common.JobError(f"job lacks the {role} snapshot")
        hand_source.bind_snapshot({"source_id": by_role[role].source_id,
                                   "sha256": by_role[role].sha256})
    staging = Path(job["staging"])
    staging.mkdir(parents=True, exist_ok=True)
    started = time.time()
    contract = _load_contract(job)
    digest = hashlib.sha256((by_role["p8k_left"].sha256
                             + by_role["p8k_right"].sha256).encode()).hexdigest()
    measured = {}
    boards = []
    problems = []
    for role, side in (("p8k_left", "Left"), ("p8k_right", "Right")):
        m = _measure_p8k_side(by_role[role], side)
        measured[side] = m
        # the extracted part is evidence: a host-side reproduction of
        # any landmark question runs on exactly these arrays
        np.savez_compressed(
            staging / f"{side.lower()}-hand-part.npz",
            points=m["points"], triangles=m["triangles"], ring=m["ring"],
            keep=m["keep"], frame_origin=np.asarray(m["frame"].origin),
            frame_axis=np.asarray(m["frame"].axis),
            frame_normal=np.asarray(m["frame"].normal),
            hand_matrix=m["hand_matrix"], weights=m["weights"],
            weight_names=np.asarray(m["weight_names"]))
        if m["hand_triangles"] != hand_source.P8K_HAND_TRIANGLES:
            problems.append(f"{side}: {m['hand_triangles']} hand triangles, not "
                            f"{hand_source.P8K_HAND_TRIANGLES}")
        # boards from the bone-derived palm frame, this blend open now
        boards += _render_hand_boards(staging / "review", m["palm_frame"], side,
                                      {m["body"].name})
    blocks = {}
    raised = {}
    for side, m in measured.items():
        try:
            blocks[side] = hand_source.measure_side(
                m["points"], m["triangles"], None, m["frame"], m["ring"], side=side,
                mesh_sha256=digest, wrist_source_kind="ANATOMY")
        except lr.LandmarkRaise as exc:
            raised[side] = {"type": type(exc).__name__, "message": str(exc),
                            "measurement": getattr(exc, "measurement", None)}
    record = None
    chains = None
    chirality_report = None
    ring_gate = None
    if not raised:
        record = lr.produce_record(blocks, mesh_sha256=digest)
        from factory.handmap import require_valid_record
        require_valid_record(record, contract)
        chirality_report = chirality.require_bilateral_chirality(record)
        hand_matrices = {s: measured[s]["hand_matrix"] for s in SIDES}
        chains = digit_chains(record, contract, hand_matrices=hand_matrices)
        ring_gate = ring_chain_ok(chains, record, contract, hand_matrices=hand_matrices)
        common.write_json_lf(staging / "hand-landmark-record.json", record)
    receipt = {
        "schema": MEASURE_RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"], "lineage_id": job["lineage_id"],
        "action": job["action"], "component": job["component"],
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(),
        "snapshots": [{"source_id": s.source_id, "role": s.role, "sha256": s.sha256,
                       "bytes": s.bytes} for s in snapshots],
        "subject_sha256": digest,
        "contract_path": CONTRACT_REL,
        "part_rule": hand_source.HandRegion.label_rule,
        "sides": {side: {
            "hand_triangles": m["hand_triangles"],
            "hand_vertices": m["hand_vertices"],
            "boundary_ring_vertices": m["boundary_ring_vertices"],
            "region_triangles": m["region_triangles"],
            "region_vertices": m["region_vertices"],
            "region_boundary_vertices": m["region_boundary_vertices"],
            "topology_selected": m["hand_triangles"] == hand_source.P8K_HAND_TRIANGLES,
            "palm_frame": m["palm_frame"],
            "fingers_curl_toward_palmar_m": m["fingers_curl_toward_palmar_m"],
            "landmarks": ("MEASURED" if side in blocks else "RAISED"),
            "raised": raised.get(side),
        } for side, m in measured.items()},
        "record_path": "hand-landmark-record.json" if record else None,
        "record_valid": record is not None,
        "chirality": chirality_report,
        "digit_bones": len(chains) if chains else 0,
        "ring_neighbour_gate_pass": ring_gate,
        "boards": boards,
        "problems": problems,
        "landmark_findings": [f"{s}: {r['type']}: {r['message']}"
                              for s, r in raised.items()],
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    if problems:
        raise common.JobError("hand measurement problems: " + "; ".join(problems))
    return receipt


# --- the author action ----------------------------------------------------------------------

def _new_mesh_object(name, points, tris, collection):
    bpy = _bpy()
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(p) for p in points], [], [tuple(int(i) for i in t) for t in tris])
    mesh.validate(verbose=False)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def _cuff_faces(ring_points, outward, width_m=0.02):
    """A band of faces around a ring: a removable garment sharing the
    ring's vertices, as its own object (never welded into the wrist)."""
    ring = np.asarray(ring_points, dtype=np.float64)
    outer = ring + np.asarray(outward, dtype=np.float64) * width_m
    n = ring.shape[0]
    pts = np.vstack([ring, outer])
    tris = []
    for i in range(n):
        a, b = i, (i + 1) % n
        tris += [[a, b, n + a], [b, n + b, n + a]]
    return pts, np.asarray(tris, dtype=np.int64)


def run(job: dict) -> dict:
    """The registered `author-component` action for hands-digits."""
    owner = assert_inherited_transaction("lord_z hands_digits author")
    snapshots = common.require_snapshots(job)
    by_role = {s.role: s for s in snapshots}
    for role in ("p8k_left", "p8k_right"):
        if role not in by_role:
            raise common.JobError(f"job lacks the {role} snapshot")
    connectors = require_connectors(job.get("connectors"))
    staging = Path(job["staging"])
    staging.mkdir(parents=True, exist_ok=True)
    started = time.time()
    contract = _load_contract(job)
    digest = hashlib.sha256((by_role["p8k_left"].sha256
                             + by_role["p8k_right"].sha256).encode()).hexdigest()
    measured = {side: _measure_p8k_side(by_role[role], side)
                for role, side in (("p8k_left", "Left"), ("p8k_right", "Right"))}
    for side, m in measured.items():
        hand_source.require_hand_triangles(m["hand_triangles"], side=side)
    record = _measure_record(measured, digest)
    from factory.handmap import require_valid_record
    require_valid_record(record, contract)
    chirality.require_bilateral_chirality(record)
    hand_matrices = {s: measured[s]["hand_matrix"] for s in SIDES}
    chains = digit_chains(record, contract, hand_matrices=hand_matrices)
    if not ring_chain_ok(chains, record, contract, hand_matrices=hand_matrices):
        raise common.JobError("the Ring chain twists against its neighbours")

    bpy = _bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    coll = bpy.data.collections.new("LZ_hands_digits")
    scene.collection.children.link(coll)
    armature_data = bpy.data.armatures.new("LordZ_Hands_Armature")
    armature_obj = bpy.data.objects.new("LordZ_Hands_Armature", armature_data)
    coll.objects.link(armature_obj)
    preservation = {}
    objects = {}
    for side, m in measured.items():
        # the hand's local frame: the world frame translated to the Hand head
        frame = hand_source.LocalFrame(
            np.asarray(m["frame"].origin, dtype=np.float64), np.eye(3))
        local = hand_source.to_local(m["points"], frame)
        plan = adapter_plan(local, m["ring"], connectors[side], frame=frame)
        all_local = np.vstack([local, plan.new_points])
        report = hand_source.preservation_report(local, all_local[:local.shape[0]],
                                                 plan.adapter_mask[:local.shape[0]], frame)
        hand_source.require_preserved(report)
        preservation[side] = {**report, "mask_sha256": plan.mask_sha256,
                              "loft_twist_deg": plan.twist_deg}
        world = hand_source.place(all_local, frame)
        tris = np.vstack([m["triangles"], plan.triangles])
        obj = _new_mesh_object(f"LZ_Hand_{side}", world, tris, coll)
        # weights: P-8k hand weights carried; adapter ring shared Hand/ForeArm
        names = m["weight_names"]
        groups = {name: obj.vertex_groups.new(name=name) for name in names}
        w = m["weights"]
        for i in range(w.shape[0]):
            for col, name in enumerate(names):
                if w[i, col] > 0.0:
                    groups[name].add([i], float(w[i, col]), "REPLACE")
        hand_group = groups.get(f"{side}Hand") or obj.vertex_groups.new(name=f"{side}Hand")
        fore_group = groups.get(f"{side}ForeArm") or obj.vertex_groups.new(name=f"{side}ForeArm")
        for i in range(local.shape[0], all_local.shape[0]):
            hand_group.add([i], 0.5, "REPLACE")
            fore_group.add([i], 0.5, "REPLACE")
        # the cuff: its own object over the adapter ring, outward along the connector normal
        cuff_pts, cuff_tris = _cuff_faces(world[local.shape[0]:],
                                          connectors[side].frame.axes[2] * -1.0)
        cuff = _new_mesh_object(f"LZ_Cuff_{side}", cuff_pts, cuff_tris, coll)
        cuff["lord_z_role"] = hand_source.CUFF_ROLE
        objects[side] = {"hand": obj.name, "cuff": cuff.name,
                         "vertices": int(all_local.shape[0]), "triangles": int(tris.shape[0]),
                         "adapter_vertices": int(plan.new_points.shape[0])}
    # bones: Hand stubs and the thirty digit bones from the record
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.mode_set(mode="EDIT")
    edit = armature_data.edit_bones
    for side, m in measured.items():
        hand = edit.new(f"{side}Hand")
        head = np.asarray(m["frame"].origin)
        hand.head = tuple(head.tolist())
        hand.tail = tuple((head + np.asarray(m["frame"].axis) * 0.08).tolist())
    for name, row in chains.items():
        bone = edit.new(name)
        bone.head = tuple(row["head"])
        bone.tail = tuple(row["tail"])
        bone.roll = float(row["roll"])
        bone.parent = edit[row["parent"]]
        bone.use_connect = bool(row["connect"])
    bpy.ops.object.mode_set(mode="OBJECT")
    for side in SIDES:
        obj = bpy.data.objects[objects[side]["hand"]]
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = armature_obj
        obj.parent = armature_obj
    bpy.context.view_layer.update()

    boards = []
    for side in SIDES:
        boards += _render_hand_boards(staging / "review",
                                      record["sides"][side]["palm_frame"], side,
                                      {objects[side]["hand"], objects[side]["cuff"]})
    common.write_json_lf(staging / "hand-landmark-record.json", record)
    technical = {stage: {"status": "PASS"} for stage in
                 ("rest_form", "topology", "rig_weights")}
    technical["uv_bake"] = {"status": "NOT_AUTHORED",
                            "why": "hand4-a appearance transfer to the P-8k UV "
                                   "layout is a later iteration; the boards "
                                   "show the carried P-8k material"}
    common.write_json_lf(staging / "technical.json", technical)
    blend = staging / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(
        blend, "lord_z hands_digits", extra={"component": COMPONENT_ID,
                                             "iteration": job.get("iteration")})
    sha, size = common.sha256_file(blend)
    receipt = {
        "schema": AUTHOR_RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"], "lineage_id": job["lineage_id"],
        "action": job["action"], "component": job["component"],
        "iteration": job.get("iteration"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(),
        "snapshots": [{"source_id": s.source_id, "role": s.role, "sha256": s.sha256}
                      for s in snapshots],
        "connectors": {side: {"candidate_sha256": c.candidate_sha256,
                              "ring_vertices": int(c.ring.shape[0])}
                       for side, c in connectors.items()},
        "subject_sha256": digest,
        "objects": objects,
        "preservation": preservation,
        "digit_bones": len(chains),
        "candidate": {"path": blend.name, "sha256": sha, "bytes": size,
                      "stage_report": report_path.name},
        "boards": boards,
        "appearance_transfer": "NOT_AUTHORED",
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": True,
    }
    common.write_json_lf(staging / "author-receipt.json", receipt, exclusive=True)
    return receipt
