"""WHERE THE SOURCE SAYS THE SHOULDER IS. Read-only, on the Meshy master.

`factory/qa/armgates.py` gate 3 counts every governed arm joint that is
not recorded as measured from the subject's own source mesh, and the
worn candidate's UpperArm and Shoulder heads came from
`lb_rig/g0_measure.py`'s percentiles with no record at all. FINDINGS
section 13.7 named the missing measurement -- the source's own humeral
head, from the section series where the arm leaves the torso -- and
section 14 sized nothing at the shoulder because that measurement did
not exist. This is it.

TWO LANDMARKS, BOTH SURFACE-DERIVED, NEITHER A FRACTION.

  1. THE HUMERAL HEAD, as the centre of the sphere the deltoid cap
     drapes over. The deltoid is a roughly spherical cap of muscle over
     the humeral head, so a least-squares sphere fitted to the source
     surface around the arm root has its centre at the head, offset
     inward by nothing this probe invents: the fit is algebraic (Pratt)
     and the residual is reported beside it. The cap points are the
     source vertices within `--cap-radii` equivalent radii of the
     arm-root section centroid, where the arm-root section is the most
     proximal station of the committed centreline that is one clean
     ring (components 1, no empty sectors, aspect under 1.35) -- the
     same census FINDINGS section 13.7 used to say the humeral head
     could not be read from that document alone.
  2. THE SUPRASTERNAL NOTCH, for the clavicle roots: the most posterior
     point of the front midline between the chest and the neck, which
     is the visible notch at the top of the sternum where the two
     clavicles meet. Both `{Side}Shoulder` heads are measured against
     it; the rig keeps them 1.9 mm either side of the midline and this
     probe does not move that.

Both are reported in the SOURCE frame and, through the head-fitted
registration the centreline carries, in the candidate frame, beside
the current bone heads and the distance to each.

    blender --background --python blender_scripts/qa/source_shoulder_probe.py -- \\
        --centreline docs/r14/evidence/z28-arm-divergence/source-arm-centreline.json \\
        --candidate <rigged.blend> --out <source-shoulder-landmarks.json>
        [--cap-radii 1.3]

It moves nothing and approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np

SCHEMA = "af-source-shoulder-landmarks/1"
DEFAULT_CAP_RADII = 1.3
#: |x| of a point counted as on the midline, mm.
MIDLINE_HALF_WIDTH_MM = 4.0
NEWLINE = chr(10)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _refuse(message):
    raise SystemExit("REFUSED: %s" % message)


def mesh_points_mm(obj, scale_mm):
    mesh = obj.data
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    pts = co.reshape(-1, 3)
    mw = np.array(obj.matrix_world, dtype=np.float64)
    pts = pts @ mw[:3, :3].T + mw[:3, 3]
    return pts * scale_mm


def sphere_fit(points):
    """Algebraic least-squares sphere: centre, radius, RMS radial residual."""
    A = np.c_[2.0 * points, np.ones(len(points))]
    b = (points ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    centre = sol[:3]
    radius = float(np.sqrt(sol[3] + (centre ** 2).sum()))
    residual = np.linalg.norm(points - centre, axis=1) - radius
    return centre, radius, float(np.sqrt((residual ** 2).mean()))


def main():
    args = _args()
    for required in ("centreline", "candidate", "out"):
        if not args.get(required):
            _refuse("--%s is required" % required)
    cap_radii = float(args.get("cap_radii", DEFAULT_CAP_RADII))
    cl_path = Path(args["centreline"])
    centreline = json.loads(cl_path.read_text(encoding="utf-8"))
    offset = np.array(centreline["registration"]["offset_mm"], dtype=np.float64)
    source_path = Path(centreline["source"]["path"])
    if _sha256(source_path) != centreline["source"]["sha256"]:
        _refuse("the source on disk is not the one the centreline measured")
    cand_path = Path(args["candidate"]).resolve()
    cand_sha = _sha256(cand_path)

    # ---- the candidate's current heads, first (cheap) ---------------
    bpy.ops.wm.open_mainfile(filepath=str(cand_path), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    scale_cand = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    mw = np.array(arm.matrix_world, dtype=np.float64)
    heads = {}
    for name in ("LeftShoulder", "RightShoulder", "LeftUpperArm", "RightUpperArm",
                 "LeftHand", "RightHand"):
        h = np.array(arm.data.bones[name].head_local, dtype=np.float64)
        heads[name] = (h @ mw[:3, :3].T + mw[:3, 3]) * scale_cand

    # ---- the source ---------------------------------------------------
    bpy.ops.wm.open_mainfile(filepath=str(source_path), load_ui=False)
    scale_src = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    pts = np.vstack([mesh_points_mm(o, scale_src) for o in meshes])
    report = {
        "schema": SCHEMA,
        "producer": "blender_scripts/qa/source_shoulder_probe.py",
        "source": {"path": str(source_path), "sha256": centreline["source"]["sha256"],
                   "vertices": int(len(pts))},
        "candidate": {"path": str(cand_path), "sha256": cand_sha},
        "centreline": {"path": str(cl_path), "sha256": _sha256(cl_path),
                       "schema": centreline.get("schema")},
        "registration": {"offset_mm": offset.tolist(),
                         "candidate_from_source": "source_mm - offset_mm"},
        "settings": {"cap_radii": cap_radii,
                     "midline_half_width_mm": MIDLINE_HALF_WIDTH_MM,
                     "clean_station": "components == 1, empty_sectors == 0, aspect < 1.35"},
        "sides": {},
    }

    # ---- 1. the humeral head, per side --------------------------------
    for side in ("Left", "Right"):
        stations = centreline["sides"][side]["stations"]
        clean = [s for s in stations
                 if s["components"] == 1 and s["empty_sectors"] == 0 and s["aspect"] < 1.35]
        root = min(clean, key=lambda s: s["along_mm"])
        centre = np.array(root["centre_mm"], dtype=np.float64)
        radius = float(root["equivalent_radius_mm"])
        near = pts[np.linalg.norm(pts - centre, axis=1) <= cap_radii * radius]
        if len(near) < 500:
            _refuse("%s: only %d source points within %.1f radii of the arm root"
                    % (side, len(near), cap_radii))
        sc, sr, rms = sphere_fit(near)
        sc_cand = sc - offset
        head = heads[side + "UpperArm"]
        report["sides"][side] = {
            "arm_root_station": {"along_mm": root["along_mm"],
                                 "centre_source_mm": [round(v, 4) for v in centre],
                                 "centre_candidate_mm": [round(v, 4) for v in (centre - offset)],
                                 "equivalent_radius_mm": round(radius, 4),
                                 "aspect": root["aspect"], "n": root["n"]},
            "humeral_head": {
                "method": "least-squares sphere on the source deltoid cap",
                "cap_points": int(len(near)),
                "centre_source_mm": [round(v, 4) for v in sc],
                "centre_candidate_mm": [round(v, 4) for v in sc_cand],
                "radius_mm": round(sr, 4),
                "rms_residual_mm": round(rms, 4),
                "current_upperarm_head_mm": [round(v, 4) for v in head],
                "distance_to_current_head_mm": round(float(np.linalg.norm(sc_cand - head)), 4),
                "distance_over_section_radius": round(
                    float(np.linalg.norm(sc_cand - head)) / radius, 4)},
        }
        print("%s arm root along %.0f eqr %.1f | sphere centre (cand) %s r %.1f rms %.2f "
              "| UpperArm head %s | distance %.1f mm" % (
                  side, root["along_mm"], radius, np.round(sc_cand, 1), sr, rms,
                  np.round(head, 1), np.linalg.norm(sc_cand - head)))

    # ---- 2. the suprasternal notch ------------------------------------
    # front is -Y in this rig; the notch is the most posterior (largest y)
    # point of the front midline between the chest and the neck. The
    # search band is anchored on the MEASURED humeral heads, never on the
    # rig's own Shoulder heads, which are the thing under question: on
    # the worn rig they sit 270 mm below the neck base, and a band drawn
    # around them found the chest.
    humeral_z_src = float(np.mean([report["sides"][s]["humeral_head"]["centre_source_mm"][2]
                                   for s in ("Left", "Right")]))
    band = pts[(np.abs(pts[:, 0]) <= MIDLINE_HALF_WIDTH_MM)
               & (pts[:, 2] >= humeral_z_src) & (pts[:, 2] <= humeral_z_src + 400.0)]
    shoulder_z_src = humeral_z_src
    if len(band) < 50:
        _refuse("only %d midline points in the notch search band" % len(band))
    # front surface only: per 4 mm z-bin, the most anterior (min y) point,
    # then the notch is the bin whose front point is most posterior.
    zbins = np.floor(band[:, 2] / 4.0)
    front = []
    for zb in np.unique(zbins):
        rows = band[zbins == zb]
        i = int(np.argmin(rows[:, 1]))
        front.append(rows[i])
    front = np.array(front)
    notch = front[int(np.argmax(front[:, 1]))]
    notch_cand = notch - offset
    profile = [[round(float(r[2] - offset[2]), 1), round(float(r[1] - offset[1]), 1)]
               for r in front[np.argsort(front[:, 2])]]
    report["suprasternal_notch"] = {
        "method": "most posterior point of the front midline (|x| <= %.0f mm) between "
                  "the chest and the neck, front point per 4 mm z-bin" % MIDLINE_HALF_WIDTH_MM,
        "search_band_z_candidate_mm": [round(shoulder_z_src - offset[2], 1),
                                       round(shoulder_z_src + 400.0 - offset[2], 1)],
        "search_band_anchored_on": "the measured humeral heads",
        "point_source_mm": [round(float(v), 4) for v in notch],
        "point_candidate_mm": [round(float(v), 4) for v in notch_cand],
        "front_midline_profile_candidate_zy_mm": profile,
        "shoulders": {
            side: {"current_head_mm": [round(v, 4) for v in heads[side + "Shoulder"]],
                   "distance_to_notch_mm": round(
                       float(np.linalg.norm(heads[side + "Shoulder"] - notch_cand)), 4),
                   "lateral_offset_kept_mm": round(float(heads[side + "Shoulder"][0]), 4)}
            for side in ("Left", "Right")},
    }
    print("notch (cand) %s | LeftShoulder head %s dist %.1f" % (
        np.round(notch_cand, 1), np.round(heads["LeftShoulder"], 1),
        np.linalg.norm(heads["LeftShoulder"] - notch_cand)))

    out = Path(args["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + NEWLINE,
                   encoding="utf-8", newline="\n")
    print("WROTE", out)


if __name__ == "__main__":
    main()
