"""The Lord Z head, face and ears: the shipped head's METHODS on the new
source, and the `measure-head` action that re-measures every landmark.

PROVENANCE. The shipped head is LB-VR1 -> LB-PC1 -> LB-RIG1 -> LB-FACE1.
What made it work is authored functional surface and targeted
correction: apertures, rims and four-ring sockets around separate
eyeballs and an oral cavity (S2, `lb_retopo/faceparts.py`), rims read
from the mesh and geodesic falloff so one lip moves without the other
(`lb_face/faceops.py`), the jaw mask that kept the upper lip off the
Jaw bone and RIGID whole-bone companion parts (`lb_rig/g2_weights.py`),
and the atomic/baked viseme and expression recipes
(`lb_face/shapelib.py`). Those methods are imported here; the pure
numpy ones run host-side against fixtures. LB-2 / `feline_head.py`
never shipped and nothing is taken from it.

WHAT IS NOT CARRIED. No vertex id, no world-space coordinate, no
candidate hash and no visual-pass claim from the shipped candidates:
every landmark and mask is measured again on the bound full-body
master, and the boards are judged again. A number that came from the
old candidate would describe a surface that is not this one.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lb_face import faceops, shapelib
from blender_scripts.authoring.lord_z import common, head_boards, source_board
from factory.handmap import landmark_record as lr

COMPONENT_ID = "head-face-ears"
DONOR_LINEAGE = ("LB-VR1", "LB-PC1", "LB-RIG1", "LB-FACE1")
EXCLUDED_LINEAGE = ("LB-2", "LB-2R1")
METHOD_DONORS = (
    "blender_scripts/authoring/lb_retopo/faceparts.py",
    "blender_scripts/authoring/lb_face/faceops.py",
    "blender_scripts/authoring/lb_face/shapelib.py",
    "blender_scripts/authoring/lb_rig/g2_weights.py",
)
RIGID_PARTS = ("eyes", "teeth_upper", "teeth_lower", "tongue")
MEASURE_RECEIPT_SCHEMA = "af-lord-z-head-measurement/1"


class HeadAuthorError(ValueError):
    """An input or result the head pipeline refuses."""


@dataclass(frozen=True, slots=True)
class SourceBinding:
    source_id: str
    sha256: str
    role: str


SOURCES = {
    "full_body": SourceBinding(
        "meshy-full-body/model.glb",
        "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037",
        "APPEARANCE"),
    "identity_sheet": SourceBinding(
        "reference-pack/ChatGPT Image Aug 25, 2026, 09_58_36 PM.png",
        "a3fe17f08a18e0435b25213ff3daea7a81093d00acb8f43e66d8055406add27d",
        "IDENTITY"),
}

#: Every atomic shape the recipes may reference (Unified Expressions
#: names; `TongueOut`/`TongueUp` are carried by the tongue object).
ATOMIC_NAMES = frozenset({
    "JawOpen", "MouthUpperUp", "MouthLowerDown", "MouthPress", "LipBite",
    "LipPucker", "LipFunnel", "MouthClosed", "CheekPuff", "TongueOut", "TongueUp",
    *(f"{stem}{side}" for side in ("Left", "Right") for stem in (
        "MouthSmile", "MouthFrown", "MouthStretch", "NoseSneer", "EyeClosed",
        "EyeWide", "EyeSquint", "EyeLidFollowUp", "EyeLidFollowDown", "BrowDown",
        "BrowInnerUp")),
})


# --- ported methods ----------------------------------------------------------------------

def jaw_mask(points, hinge, chin, margin=0.030):
    """The lower jaw only: below the mouth line and in front of the hinge.

    PORTED VERBATIM from `lb_rig/g2_weights.py:94` (that module imports
    bpy at import time and cannot run host-side). The reason it exists:
    a region gate is not enough for the Jaw, because the whole muzzle is
    one region; left on region alone, bone heat gave the Jaw the UPPER
    lip as well. `tests/unit/avatar/test_lord_z_head.py` compares this
    body to the donor's so the port cannot drift.
    """
    limit = float(chin[2]) + margin
    return (points[:, 2] < limit) & (points[:, 1] < float(hinge[1]))


JAW_MASK_METHOD = jaw_mask


def resting_lip_gap(points, upper_lip, lower_lip, up) -> dict:
    """The gap between the two lip rows along `up`: closed resting lips
    are a small positive gap; a negative gap is interpenetration."""
    up = np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    pts = np.asarray(points, dtype=np.float64)
    gap = float(pts[np.asarray(upper_lip)].mean(axis=0) @ up
                - pts[np.asarray(lower_lip)].mean(axis=0) @ up)
    return {"gap_m": gap, "interpenetrating": gap < 0.0,
            "rule": "mean upper row minus mean lower row along up"}


def jaw_open_delta(points, mask, hinge, side_axis, *, angle_deg: float) -> np.ndarray:
    """Open the jaw: rotate the masked vertices about the hinge around
    the side axis (positive opens, downward for +side = character left).
    The geodesic operator from the donor does the rotation; the mask is
    the jaw mask, so the upper lip has weight zero and does not move."""
    weight = np.asarray(mask, dtype=np.float64)
    indices = np.nonzero(weight > 0.0)[0]
    return faceops.rotate_about(np.asarray(points, dtype=np.float64), indices, weight,
                                np.asarray(hinge, dtype=np.float64), side_axis,
                                math.radians(angle_deg))


def rigid_follow(part_points, hinge, side_axis, *, angle_deg: float) -> np.ndarray:
    """A companion part (teeth, tongue, eyes) is RIGID: every vertex is
    weighted wholly to one bone, so it turns with the jaw as one body."""
    pts = np.asarray(part_points, dtype=np.float64)
    weight = np.ones(pts.shape[0])
    delta = faceops.rotate_about(pts, np.arange(pts.shape[0]), weight,
                                 np.asarray(hinge, dtype=np.float64), side_axis,
                                 math.radians(angle_deg))
    return pts + delta


def aim_eye(ball_points, centre, *, yaw_deg: float, pitch_deg: float, up, side) -> np.ndarray:
    """Rotate an eyeball about its own centre: yaw about up, pitch about
    side. Every vertex keeps its radius, which is the whole point."""
    pts = np.asarray(ball_points, dtype=np.float64)
    weight = np.ones(pts.shape[0])
    idx = np.arange(pts.shape[0])
    centre = np.asarray(centre, dtype=np.float64)
    pts = pts + faceops.rotate_about(pts, idx, weight, centre, up, math.radians(yaw_deg))
    pts = pts + faceops.rotate_about(pts, idx, weight, centre, side, math.radians(pitch_deg))
    return pts


def blink_delta(points, upper_lid, lower_lid, eye_centre, side, forward):
    """The donor's `lid_close`: swing the upper lid down the eyeball
    until it meets the lower lid, never inside the ball."""
    weight = np.zeros(np.asarray(points).shape[0])
    weight[np.asarray(upper_lid)] = 1.0
    return faceops.lid_close(np.asarray(points, dtype=np.float64), list(upper_lid),
                             list(lower_lid), weight, eye_centre, side, forward)


def look_shapes() -> list:
    return list(shapelib.EYE_LOOK)


def atomic_names() -> frozenset:
    return ATOMIC_NAMES


def viseme_plan() -> list:
    """The fifteen baked visemes, in VRChat's index order, each a
    weighted sum of atomics -- the donor's recipes, unchanged."""
    return [{"name": f"vrc.v_{name}", "recipe": dict(shapelib.VISEMES[name])}
            for name in shapelib.VISEME_ORDER]


def expression_plan() -> list:
    return [{"name": name, "recipe": dict(recipe)}
            for name, recipe in shapelib.EXPRESSIONS.items()]


# --- ears -------------------------------------------------------------------------------------

def weld_map(points, tolerance_fraction: float = 1e-5) -> np.ndarray:
    """Canonical vertex id per vertex, merging coincident positions.

    A GLB arrives split along its UV islands (216 shells and 59,488
    boundary edges on the master before welding, one shell after), so
    an edge walk that does not weld sees an ear as its own island that
    never joins the head. The weld is a MAP for connectivity: the
    points, the UVs and the mesh are untouched."""
    pts = np.asarray(points, dtype=np.float64)
    extent = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    cell = max(extent * tolerance_fraction, 1e-12)
    keys = np.round(pts / cell).astype(np.int64)
    _uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    return inverse.reshape(-1)


def ear_roots(points, edges, up, side, *, floor_z: float, cuts: int = 60) -> dict:
    """Where each ear lobe meets the head. Lower a cutting plane from the
    highest point; above the plane the ear tips are their own connected
    components until the plane passes the root, where the component
    holding the tip joins the one holding the crown. The root is the
    highest cut at which they are joined; the tip is the lobe's highest
    vertex. Measured, never a fraction of the head height. Connectivity
    is walked over WELDED vertex ids (`weld_map`)."""
    pts = np.asarray(points, dtype=np.float64)
    canon = weld_map(pts)
    edges = canon[np.asarray(edges, dtype=np.int64)]
    up = np.asarray(up, dtype=np.float64) / np.linalg.norm(up)
    side = np.asarray(side, dtype=np.float64) / np.linalg.norm(side)
    height = pts @ up
    lateral = pts @ side
    width = float(lateral.max() - lateral.min())
    crown_idx = int(np.argmax(np.where(np.abs(lateral) < 0.15 * width, height, -np.inf)))
    tips = {"left": int(np.argmax(np.where(lateral > 0.15 * width, height, -np.inf))),
            "right": int(np.argmax(np.where(lateral < -0.15 * width, height, -np.inf)))}
    n = pts.shape[0]
    top = float(height.max())
    low = float(floor_z)
    if low >= top:
        raise HeadAuthorError("the cut floor is above the highest point")
    out = {}
    for side_name, tip in tips.items():
        root = None
        lobe = None
        for z in np.linspace(top, low, cuts):
            sel = np.unique(canon[np.nonzero(height >= z)[0]])
            groups = lr.components(sel, edges, n)
            holder = next((g for g in groups if canon[tip] in set(g.tolist())), None)
            if holder is None:
                continue
            if canon[crown_idx] in set(holder.tolist()):
                root = float(z)
                break
            members = np.isin(canon, holder)
            lobe = np.nonzero(members)[0]
        if root is None or lobe is None:
            raise HeadAuthorError(f"the {side_name} ear never joins the head above "
                                  f"the cut floor; no root is measured")
        out[side_name] = {"tip_z_m": float(height[tip]), "root_z_m": root,
                          "tip_index": tip, "lobe_vertices": int(lobe.shape[0]),
                          "centroid": [float(v) for v in pts[lobe].mean(axis=0)],
                          "rule": "highest cut joining the lobe to the crown component"}
    return out


# --- the neck transition -------------------------------------------------------------

def require_neck_transition(before, after, *, neck_z: float, band_m: float) -> dict:
    """Nothing at or below the neck seam plus its protected band moves:
    the head owns nothing there, and the seam is the neck's."""
    b = np.asarray(before, dtype=np.float64)
    a = np.asarray(after, dtype=np.float64)
    if a.shape != b.shape:
        raise HeadAuthorError("before and after must agree in size")
    protected = b[:, 2] <= float(neck_z) + float(band_m)
    delta = np.linalg.norm(a - b, axis=1)
    worst = float(delta[protected].max()) if protected.any() else 0.0
    report = {"neck_z_m": float(neck_z), "band_m": float(band_m),
              "protected_vertices": int(protected.sum()),
              "max_delta_in_band_m": worst,
              "moved_in_band": int(np.count_nonzero(delta[protected] > 0.0))}
    if worst != 0.0:
        raise HeadAuthorError(
            f"{report['moved_in_band']} vertices moved inside the neck seam "
            f"band (max {worst:.3e} m); the head component owns nothing at "
            f"or below the neck seam")
    return report


# --- Blender: the measurement action --------------------------------------------------

def _bpy():
    import bpy
    return bpy


def _head_region(points, neck_z):
    return points[:, 2] > float(neck_z)


def _vertex_uv(obj) -> np.ndarray:
    mesh = obj.data
    layer = mesh.uv_layers.active
    if layer is None:
        raise common.JobError(f"{obj.name} has no UV layer")
    n = len(mesh.vertices)
    loops = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loops)
    uv = np.empty(len(mesh.loops) * 2, dtype=np.float64)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    out = np.zeros((n, 2), dtype=np.float64)
    out[loops] = uv                      # last loop wins; any loop's uv serves
    return out


def _image_pixels(img) -> np.ndarray:
    w, h = int(img.size[0]), int(img.size[1])
    buf = np.empty(w * h * int(img.channels), dtype=np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape(h, w, int(img.channels))


def _iris_mask(rgb) -> np.ndarray:
    """Bright, saturated green: the approved sheet's eye colour."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return (g > 0.35) & (g > r * 1.35) & (g > b * 1.35) & (sat > 0.35)


def measure_eyes_by_colour(points, uv, head_mask, image_rgb, side_axis) -> dict:
    """Eye centres from the base-colour texture: head vertices whose
    texel is iris green, split by side, centroid per side, radius from
    the cluster's extent. Reported UNMEASURED when a side has too few
    texels to be an iris."""
    h, w = image_rgb.shape[:2]
    u = np.clip((uv[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(np.int64)
    v = np.clip((uv[:, 1] % 1.0) * (h - 1), 0, h - 1).astype(np.int64)
    green = _iris_mask(image_rgb[v, u, :3]) & head_mask
    lateral = points @ (np.asarray(side_axis, dtype=np.float64) / np.linalg.norm(side_axis))
    out = {}
    for name, sel in (("left", green & (lateral > 0)), ("right", green & (lateral < 0))):
        idx = np.nonzero(sel)[0]
        if idx.shape[0] < 20:
            out[name] = {"status": "UNMEASURED", "texels": int(idx.shape[0]),
                         "why": "fewer than 20 iris-green head vertices on this side"}
            continue
        pts = points[idx]
        centre = pts.mean(axis=0)
        radius = float(np.linalg.norm(pts - centre, axis=1).max())
        out[name] = {"status": "MEASURED", "vertices": int(idx.shape[0]),
                     "centre_m": [float(c) for c in centre], "radius_m": radius,
                     "rule": "centroid of iris-green head vertices by side"}
    return out


def _import_full_body(snapshot):
    from blender_scripts.authoring.lord_z import import_sources
    bpy = _bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objects = import_sources._import_glb(snapshot, "full_body")
    meshes = [o for o in objects if o.type == "MESH"]
    if len(meshes) != 1:
        raise common.JobError(f"{snapshot.source_id}: expected one mesh, got {len(meshes)}")
    bpy.context.view_layer.update()
    return meshes[0]


def measure(job: dict) -> dict:
    """The registered `measure-head` action. Mutates and saves nothing."""
    from factory.supervisor.lease import assert_inherited_transaction
    owner = assert_inherited_transaction("lord_z head_face_ears measure")
    snapshots = common.require_snapshots(job)
    by_role = {s.role: s for s in snapshots}
    if "full_body" not in by_role:
        raise common.JobError("job lacks the full_body snapshot")
    if by_role["full_body"].sha256 != SOURCES["full_body"].sha256:
        raise common.JobError("the full_body snapshot is not the bound master")
    staging = Path(job["staging"])
    staging.mkdir(parents=True, exist_ok=True)
    started = time.time()
    foundation = job.get("foundation") or {}
    neck = ((foundation.get("interfaces") or {}).get("head-neck") or {}).get(
        "station", {}).get("z_m")
    if not isinstance(neck, (int, float)):
        raise common.JobError("the foundation carries no measured head-neck station")
    body = _import_full_body(by_role["full_body"])
    from blender_scripts.authoring.lord_z import hands_digits
    points, tris, edges = hands_digits._mesh_arrays(body)
    head_mask = _head_region(points, neck)
    head_pts = points[head_mask]
    up, forward, side = np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    crown_z = float(head_pts[:, 2].max())
    centre = head_pts.mean(axis=0)
    head_frame = {"origin_m": [float(v) for v in centre], "up": up.tolist(),
                  "forward": forward.tolist(), "side": side.tolist(),
                  "height_m": crown_z - float(neck), "neck_z_m": float(neck),
                  "crown_z_m": crown_z, "vertices": int(head_mask.sum())}
    # ears on the head region only, reindexed
    keep = np.nonzero(head_mask)[0]
    remap = -np.ones(points.shape[0], dtype=np.int64)
    remap[keep] = np.arange(keep.shape[0])
    inside = head_mask[edges].all(axis=1)
    ears = ear_roots(head_pts, remap[edges[inside]], up, side, floor_z=float(neck))
    # eyes by iris colour from the base-colour image
    eyes = {"status": "UNMEASURED", "why": "no base-colour image on the mesh"}
    image = None
    for slot in body.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            img = getattr(node, "image", None)
            if img is not None and img.colorspace_settings.name == "sRGB":
                image = img
                break
        if image is not None:
            break
    if image is not None:
        rgb = _image_pixels(image)
        eyes = measure_eyes_by_colour(points, _vertex_uv(body), head_mask, rgb, side)
        eyes["image"] = image.name
    landmarks = {}
    if all(eyes.get(s, {}).get("status") == "MEASURED" for s in ("left", "right")):
        landmarks["eyes_m"] = ((np.asarray(eyes["left"]["centre_m"])
                                + np.asarray(eyes["right"]["centre_m"])) / 2).tolist()
    cams = head_boards.review_cameras(head_frame, landmarks)
    bpy = _bpy()

    def render():
        bpy.ops.render.render(write_still=True)
    boards = source_board.render_boards(staging / "review", cams, "head", {body.name},
                                        render=render)
    receipt = {
        "schema": MEASURE_RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"], "lineage_id": job["lineage_id"],
        "action": job["action"], "component": job["component"],
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(),
        "snapshots": [{"source_id": s.source_id, "role": s.role, "sha256": s.sha256,
                       "bytes": s.bytes} for s in snapshots],
        "foundation_sha256": job.get("foundation_sha256"),
        "donor_lineage": list(DONOR_LINEAGE),
        "excluded_lineage": list(EXCLUDED_LINEAGE),
        "head_frame": head_frame,
        "ears": ears,
        "eyes": eyes,
        "mouth": {"status": "UNMEASURED",
                  "why": "no mouth instrument runs on the master yet; the lip "
                         "line is read from the authored rims after S2-style "
                         "aperture construction, never guessed from the sculpt"},
        "boards": boards,
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
