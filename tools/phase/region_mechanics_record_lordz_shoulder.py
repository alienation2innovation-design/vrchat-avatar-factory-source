"""Write Lord Z's shoulder region-mechanics records (left and right, each from its OWN measurements) from the diagnostic inspection outputs, and Relay's eye-pivot record from the evidence
its PROJECT.json already binds.  Offline: reads JSON / npz evidence, launches nothing, changes no asset.

    python tools/phase/region_mechanics_record_lordz_shoulder.py [--evidence <dir>]

The records are evidence of the exact bytes they bind (z4m blend 2039ce4a...).  They are not a repair, an approval or a runtime verdict."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EVID = Path("C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-regression-v4-vs-z4m")
BLEND = "builds/_missions/lord-z/repairs/lz-trouser-silhouette/attempt-12.blend"
FBX = "builds/_work/base-v1/clothing-ready/ship/lord-z-asm-v5i-ship-z4m.fbx"


CANON = Path("C:/Projects/vrchat-avatar-factory")


def ref(path) -> dict:
    """a motion source reference bound by sha256 (the checker refuses a reference that does not exist or does not match)"""
    q = CANON / path.split("#")[0]
    return {"ref": path, "sha256": hashlib.sha256(q.read_bytes()).hexdigest()}


def fp(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.round(np.asarray(a, dtype=np.float64), 6)).tobytes())
    return h.hexdigest()


def shoulder_fingerprints(evid: Path, tag: str, sx: float) -> dict:
    """fingerprints of the retained shoulder components of one build, from the read-only lineage survey arrays (rest skin, six shoulder/chest weights, joints)"""
    z = np.load(evid / ("lin_%s.npz" % tag))
    co, W, J = z["co"], z["W"], z["J"]
    Js = J * np.array([sx, 1, 1])
    reg = (np.linalg.norm(co - Js, axis=1) < 0.20) & (co[:, 0] * sx > 0.02)
    order = np.lexsort((co[reg][:, 2], co[reg][:, 1], co[reg][:, 0]))                     # position-sorted: independent of vertex numbering elsewhere in the mesh
    survey = json.loads((evid / "lineage_survey.json").read_text())[tag]
    side = "Left" if sx > 0 else "Right"
    joints = [survey["joints_m"][b] for b in (side + "UpperArm", side + "LowerArm") if b in survey["joints_m"]]
    return {"rest_skin": fp(co[reg][order]), "weights": fp(W[reg][order]), "joints": fp(joints), "region_vertices": int(reg.sum())}


FBX_SHA = "494a7e03ac2f763d90b9e94e60b320997af542819568b2ef5a178f6699b556d1"
EXPORT_RECORD = "avatar-projects/lord-z/ship/export-z4m.json"


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finalize(rec: dict, side: str, sx: float, evid: Path, blend_sha: str) -> dict:
    """the evidence boundary: ONE candidate (the z4m blend); the FBX is its export (identity proven by the ship export record); motion evidence is written as af-region-motion-evidence/1 files
    whose contents name the candidate, the driver, the pose and its rest / requested / achieved values; retained components are bound to rows of the existing preservation gate."""
    rec["candidate"] = {"id": "lord-z-ship-z4m", "sha256": blend_sha}
    rec["subject"] = {"assets": [{"role": "candidate", "path": BLEND, "sha256": blend_sha}, {"role": "export", "path": FBX, "sha256": FBX_SHA}]}
    region = rec["region"]
    mdir = REPO / "avatar-projects/lord-z/region-mechanics/motion"
    mdir.mkdir(parents=True, exist_ok=True)
    pc_path = "builds/_avatar/lord-z-ship-z4m/arm-motion-v2/pose_check.json"
    pc = json.loads((CANON / pc_path).read_text(encoding="utf-8"))
    pose = {q["name"]: q["sides"][side] for q in pc["poses"]}

    def q_unity(name):
        v = pose[name]
        return {"elevation_deg": v["elevation_deg"], "flexion_deg": v["azimuth_deg"], "clavicle_elevation_deg": v["clavicle_elevation_deg"], "elbow_deg": v["elbow_deg"]}
    files = {
        "unity-editor": {"schema": "af-region-motion-evidence/1", "candidate_sha256": blend_sha, "driven_asset_sha256": FBX_SHA, "driver_kind": "recorded_editor_driver",
                         "driver": "Unity Humanoid muscles in the Editor (arm-motion-v2); NOT VRChat tracking or IK", "derived_from": [{"path": pc_path, "sha256": _sha(CANON / pc_path)}],
                         "quantities": "elevation_deg = upper arm above horizontal; flexion_deg = the capture's azimuth (forward of the side plane); axial twist was not recorded",
                         "poses": {"lateral_e60": {"region": region, "rest": q_unity("bind"), "requested": {"elevation_deg": 60.0}, "achieved": q_unity("lateral_e60"), "tolerance": 5.0,
                                                   "coordination": {"status": "RECORDED", "description": "clavicle left at its rest value by the driver; upper arm only"}},
                                   "forward_e45": {"region": region, "rest": q_unity("bind"), "requested": {"elevation_deg": 45.0, "flexion_deg": 75.0}, "achieved": q_unity("forward_e45"), "tolerance": 5.0,
                                                   "coordination": {"status": "RECORDED", "description": "clavicle left at its rest value by the driver; upper arm only"}}}},
        "blender-single-control": {"schema": "af-region-motion-evidence/1", "candidate_sha256": blend_sha, "driver_kind": "authored_rig_control", "driver": "upper-arm bone alone in Blender 4.5.16 on an unsaved copy of the candidate",
                                   "derived_from": [{"path": "builds/_avatar/lord-z-ship-z4m/arm-regression-v4-vs-z4m/poses.json", "sha256": _sha(evid / "poses.json")}],
                                   "poses": {"upper_arm_only_59": {"region": region, "rest": {"elevation_deg": -42.7}, "requested": {"elevation_deg": 59.0}, "achieved": {"elevation_deg": 59.0}, "tolerance": 0.5,
                                                                   "coordination": {"status": "SINGLE_CONTROL", "description": "an isolated stress test of one control, not coordinated movement"}}}},
        "scripted-convention": {"schema": "af-region-motion-evidence/1", "candidate_sha256": blend_sha, "driver_kind": "scripted_convention", "driver": "scripted clavicle share, withdrawn 2026-11-12",
                                "derived_from": [{"path": "builds/_avatar/lord-z-ship-z4m/arm-regression-v4-vs-z4m/normal_motion.json", "sha256": _sha(evid / "normal_motion.json")}],
                                "poses": {"side_raise_30": {"region": region, "rest": {"elevation_deg": -42.7}, "requested": {"elevation_deg": 30.0}, "achieved": {"elevation_deg": 30.0}, "tolerance": 0.5,
                                                            "coordination": {"status": "GUESSED", "description": "one third of the raise beyond 30 deg given to the clavicle"}}}},
    }
    refs = {}
    for name, doc in files.items():
        fpth = mdir / ("%s-%s.json" % (region, name))
        fpth.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
        refs[name] = (fpth.relative_to(REPO).as_posix(), _sha(fpth))

    def test(tid, name, pose_id):
        return {"id": tid, "source": {"kind": files[name]["driver_kind"], "ref": "%s#%s" % (refs[name][0], pose_id), "sha256": refs[name][1]}, "used_for": []}
    rec["motion_tests"] = [test("unity-editor-lateral-e60", "unity-editor", "lateral_e60"), test("unity-editor-forward-e45", "unity-editor", "forward_e45"),
                           test("blender-upper-arm-only-59", "blender-single-control", "upper_arm_only_59"), test("scripted-clavicle-share", "scripted-convention", "side_raise_30")]
    rec["evidence"]["export"] = [{"id": "z4m-export-identity", "source_sha256": blend_sha, "export_sha256": FBX_SHA, "path": FBX, "result": "RELATIONSHIP_ONLY",
                                  "relationship": {"path": EXPORT_RECORD, "sha256": _sha(REPO / EXPORT_RECORD)},
                                  "note": "the ship export record proves the FBX is the export of this blend; no check of the shoulder's exported bone frames or motion has passed, so the export class stays a gap"}]
    z = np.load(evid / "lin_z4m.npz")
    co, J = z["co"], z["J"] * np.array([sx, 1, 1])
    rows = [int(i) for i in np.where((np.linalg.norm(co - J, axis=1) < 0.20) & (co[:, 0] * sx > 0.02))[0]]
    bind = {"shoulder_rest_skin": "positions", "shoulder_weights": "weights"}
    comps = []
    for c in rec["retained"]["components"]:
        if c["name"] in bind:
            c.update(component="*", data_type=bind[c["name"]], rows={"Lord_Z_Base_Body": rows})
        else:
            c.update(component="*", data_type="rig", rows={})                                 # the arm joints: any writer whose scope includes the rig reaches them
        comps.append(c)
    comps.append({"name": "shoulder_shape_keys", "kind": "correctives", "fingerprint": "rows-only", "asset_sha256": blend_sha, "component": "*", "data_type": "shape_keys", "rows": {"Lord_Z_Base_Body": rows}})
    rec["retained"]["components"] = comps
    rec["retained"]["note"] += "; bound to the existing preservation gate (tools/phase/preservation_gate): rows of Lord_Z_Base_Body by data type, any part"
    return rec


def lordz(evid: Path) -> list:
    an = json.loads((evid / "shoulder_anatomy_z4m.json").read_text())
    blend_sha = an["blend_sha256"]
    out = []
    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        s = an["sides"][side]
        src = {"product_id": "lord-z", "asset_sha256": blend_sha}
        L = s["landmarks_m"]
        lms = [
            {"name": "cap_prominence", "kind": "surface", "location_m": L["CAP prominence"], "status": "MEASURED", "method": "support point of the rest skin along the bisector of up and the arm's outward normal", "source": src, "uses_existing_rig": False},
            {"name": "axilla_apex", "kind": "surface", "location_m": L["AXILLA apex"], "status": "MEASURED", "method": "highest outside-facing skin of the open arm/flank gap, rays from below", "source": src, "uses_existing_rig": False},
            {"name": "anterior_axillary_fold", "kind": "surface", "location_m": L["ANTERIOR axillary fold"], "status": "MEASURED", "method": "front-most slice of the axillary line", "source": src, "uses_existing_rig": False},
            {"name": "posterior_axillary_fold", "kind": "surface", "location_m": L["POSTERIOR axillary fold"], "status": "MEASURED", "method": "back-most slice of the axillary line", "source": src, "uses_existing_rig": False},
            {"name": "pectoral_forward_point", "kind": "surface", "location_m": L["PEC most forward"], "status": "MEASURED", "method": "most forward chest skin on this side below the shoulder ridge", "source": src, "uses_existing_rig": False},
            {"name": "upper_arm_shaft_axis", "kind": "axis", "location_m": s["shaft"]["point_m"], "direction": s["shaft"]["dir"], "status": "MEASURED",
             "method": "line through the area centroids of %d mid-shaft cross-sections (fit RMS %.1f mm)" % (s["shaft"]["stations"], s["shaft"]["fit_rms_mm"]), "source": src, "uses_existing_rig": False},
            {"name": "cap_curvature_centre", "kind": "surface_derived", "location_m": s["cap_sphere_fits"][0]["centre_m"], "status": "MEASURED",
             "method": "least-squares sphere on the deltoid cap patch (radius %d mm, RMS %.1f mm; three patch extents agree within %d mm)" % (
                 s["cap_sphere_fits"][0]["radius_mm"], s["cap_sphere_fits"][0]["rms_mm"],
                 round(1000 * max(np.linalg.norm(np.array(a["centre_m"]) - np.array(b["centre_m"])) for a in s["cap_sphere_fits"] for b in s["cap_sphere_fits"]))), "source": src, "uses_existing_rig": False},
        ]
        ex = s["existing_rig_compared_afterwards"]
        reg = s["proposed_region"]
        piv = ex[side + "UpperArm"]["head_m"]
        gap_mm = round(1000 * float(np.linalg.norm(np.array(piv) - np.array(reg["midpoint_m"]))))
        joints = [
            {"name": "glenohumeral (upper-arm pivot)", "structure_role": "ball_joint", "existing": {"bone": side + "UpperArm", "location_m": piv},
             "evidenced_region": {"end_a_m": reg["proximal_end_m"], "end_b_m": reg["distal_end_m"], "radius_mm": reg["lateral_radius_mm"]},
             "status": "INFERRED", "basis": ["upper_arm_shaft_axis", "cap_curvature_centre", "cap_prominence", "axilla_apex"],
             "inference": "on the arm's own shaft axis, between the cap-prominence level and the axilla-apex level; the cap curvature centre, found separately, lies %d mm off that axis, and the region is widened to contain it" % s["cap_sphere_fits"][0]["off_shaft_mm"],
             "observation": "the existing joint is %d mm from the region midpoint (offset from the shaft axis %s mm out/back/up; existing bone direction %.1f deg from the shaft axis)" % (
                 gap_mm, ex["existing_pivot_offset_from_shaft_axis_mm (out, back, up)"], ex["existing_upper_arm_bone_vs_shaft_axis_angle_deg"]),
             "needs": "the position along the shaft axis and the claim that the centre lies on that axis are inferences for this stylised anatomy; a qualified motion reference (bone rotations under the real runtime driver) or an anatomy/design reference Gary accepts is needed to confirm or refute them",
             "not_proof": "neither fitting the surface nor replaying the existing rig proves the correct pivot; the region stays INFERRED",
             "prior_research": [
                 {"source": "avatar-projects/lord-z/diagnostics/2026-11-08-whole-arm/joint-placement-assessment.json (support_for_placement.section_midpoint)", "says": "upper-arm bone line 33-51 mm forward of the skin-section middle",
                  "relation": "AGREES with today's shaft-axis measurement (existing joint 57 mm in front of the arm's centreline): the fore-aft offset is supported by two separate measurements"},
                 {"source": "same file (support_for_placement.deltoid_cap_sphere_fit)", "says": "centre 1-37 mm behind the current joint, 30-73 mm OUT, -18..+55 mm up depending on the cap patch, fit RMS 8-17 mm; 'agrees on direction only, not magnitude'",
                  "relation": "CONFLICTS with today's cap sphere fit (about 80 mm INBOARD and 65 mm above the existing joint, RMS 2-3 mm): the cap-curvature estimate depends on the patch chosen, so the in/out and height components are NOT supported"},
                 {"source": "same file (verdict, twist_regression_reconciled)", "says": "NOT SUPPORTED as a precise placement; moving the joint back alone traded a smaller rear web for more top/front crush in forward swings (offline prediction)",
                  "relation": "a fore-aft move by itself was already predicted to trade one defect for another"},
                 {"source": "tools/af/arm_landmarks.py:300-304", "says": "the glenohumeral region is ASSUMED within 0.4 x the section radius", "relation": "an assumption in the older analysis, not evidence"},
                 {"source": "builds/_work/lord-z-replay-r1/codex-arm-chain-20260929/landmarks-v3.json (arm-v4, a different body)", "says": "the approved arm-v4 process placed the shoulder by a hand cursor at the fore-aft midpoint of that body's shoulder",
                  "relation": "method precedent only; its coordinates and approval do not transfer to this body"}],
             "supported_components": {"fore_aft": "SUPPORTED by two separate measurements (11-08 section midpoint, 11-12 shaft axis): the existing joint is about 50-57 mm forward of the arm's centreline",
                                      "in_out": "NOT SUPPORTED: the two cap fits disagree in sign", "height": "NOT SUPPORTED: cap fits range from 18 mm below to 65 mm above the existing joint",
                                      "along_axis": "INFERRED only (between cap level and armpit level)"},
             "axes": {"status": "UNRESOLVED", "note": "no movement axis is derived from the static surface; torso-frame axes are a convention until a motion reference exists"}},
            {"name": "clavicle root", "structure_role": "saddle_or_compound_joint", "existing": {"bone": side + "Shoulder", "location_m": ex[side + "Shoulder"]["head_m"]}, "status": "ASSUMED", "basis": ["existing_bone", "generic_fraction"],
             "needs": "the rig stage places it at a fixed 45 mm from the midline (tools/phase/s4_joints.py); no anatomical evidence exists", "axes": {"status": "UNRESOLVED"}},
        ]
        fpm = shoulder_fingerprints(evid, "z4m", sx)
        rec = {
            "schema": "af-region-mechanics/1", "product_id": "lord-z", "region": "shoulder-" + side.lower(), "candidate": "lord-z-ship-z4m", "recorded": "2026-11-12", "recorded_by": "Lead (Claude Code), diagnostic inspection; no asset changed",
            "structure": {"kind": "ball_joint", "human_mechanics": True, "declared_in": "contracts/anatomy/lord-z.json (kind humanoid_derived, arm_chains)", "note": "humanoid-derived feline; clavicle + glenohumeral chain"},
            "subject": {"assets": [{"role": "rig_and_mesh_source", "path": BLEND, "sha256": blend_sha},
                                   {"role": "export", "path": FBX, "sha256": "494a7e03ac2f763d90b9e94e60b320997af542819568b2ef5a178f6699b556d1"}]},
            "frame": an["frame"], "landmarks": lms, "joints": joints,
            "motion_tests": [
                {"id": "unity-editor-lateral-e60", "covers": ["elevation_or_abduction"], "source": {"kind": "recorded_editor_driver", **ref("builds/_avatar/lord-z-ship-z4m/arm-motion-v2/pose_check.json#lateral_e60"), "driver": "Unity Humanoid muscles in the Editor; not VRChat tracking"},
                 "requested": {"elevation_deg": 60.0}, "achieved": {"elevation_deg": 58.993, "clavicle_elevation_deg": -5.427}, "tolerance": 5.0,
                 "coordination": {"status": "RECORDED", "description": "clavicle left at its rest value by the driver; upper arm only"}, "used_for": []},
                {"id": "blender-upper-arm-only-59", "covers": ["elevation_or_abduction"], "source": {"kind": "authored_rig_control", **ref("builds/_avatar/lord-z-ship-z4m/arm-regression-v4-vs-z4m/poses.json")}, "requested": {"elevation_deg": 59.0}, "achieved": {"elevation_deg": 59.0},
                 "tolerance": 0.5, "coordination": {"status": "SINGLE_CONTROL", "description": "upper-arm bone alone, clavicle at rest: an isolated stress test of that control, not coordinated movement"}, "used_for": []},
                {"id": "scripted-clavicle-share", "covers": [], "source": {"kind": "scripted_convention", **ref("builds/_avatar/lord-z-ship-z4m/arm-regression-v4-vs-z4m/normal_motion.json")}, "requested": {"elevation_deg": 30.0}, "achieved": {"elevation_deg": 30.0},
                 "tolerance": 0.5, "coordination": {"status": "GUESSED", "description": "one third of the raise beyond 30 deg given to the clavicle; withdrawn 2026-11-12 as not qualified"}, "used_for": []},
            ],
            "evidence": {
                "deformation": [{"id": "independent-image-review-lateral-59", "subject_sha256": blend_sha, "motion_test": "blender-upper-arm-only-59", "result": "FAIL",
                                 "path": "builds/_agents/vr-motion-review-armv4-vs-z4m/REVIEW.md", "note": "front pinch and back hook at an isolated upper-arm raise 59 deg above horizontal; this establishes the response to that single control only" if side == "Left" else "right side shown in the same sheets; reviewer verdict recorded for the pose"}],
                "export": []},
            "retained": {"note": "fingerprints of the shoulder as it stands (position-sorted rest skin within 200 mm of the joint, six shoulder/chest weights, arm joints); identical from ship-z2a to z4m in the lineage survey",
                         "components": [{"name": "shoulder_rest_skin", "kind": "geometry", "fingerprint": fpm["rest_skin"], "asset_sha256": blend_sha},
                                        {"name": "shoulder_weights", "kind": "weights", "fingerprint": fpm["weights"], "asset_sha256": blend_sha},
                                        {"name": "arm_joints", "kind": "rig", "fingerprint": fpm["joints"], "asset_sha256": blend_sha}]},
            "depends_on": ["elbow-" + side.lower(), "torso-chest", "garments:armbands,collar"],
            "open_questions": ["where along the shaft axis the joint belongs, and its height and in/out position (prior and current cap fits conflict)", "movement axes", "how the runtime drives the clavicle", "whether the visible fold is a weighting matter, a pivot matter or both"],
        }
        out.append(finalize(rec, side, sx, evid, blend_sha))
    return out


def relay() -> dict:
    pj = json.loads((REPO / "avatar-projects/relay/PROJECT.json").read_text(encoding="utf-8"))
    face = pj["mechanics_surface_measurements"]["face"]
    src_sha = face["source_sha256"]
    path = next((s.get("path") for s in pj.get("sources", []) if s.get("sha256") == src_sha), None) or "UNRESOLVED:relay-source-" + src_sha[:12]
    src = {"product_id": "relay", "asset_sha256": src_sha}
    return {
        "schema": "af-region-mechanics/1", "product_id": "relay", "region": "eyes", "candidate": "relay raw source (unrigged)", "recorded": "2026-11-12", "recorded_by": "Lead (Claude Code), transcribed from avatar-projects/relay/PROJECT.json; nothing measured anew",
        "structure": {"kind": "rigid_pivot", "human_mechanics": False, "declared_in": "avatar-projects/relay/PROJECT.json production_scope (eye movement and eyelid support)", "note": "each eye turns about its own pivot; no human eye geometry is assumed"},
        "candidate": {"id": "relay raw source", "sha256": src_sha},
        "subject": {"assets": [{"role": "candidate", "path": path, "sha256": src_sha}]},
        "landmarks": [{"name": "face_surface_anchors", "kind": "surface", "location_m": None, "status": "INFERRED", "method": "15 approximate visible picks with exact source attribution (%s, measurement sha %s)" % (face["evidence"], face["measurement_sha256"][:12]),
                       "source": src, "uses_existing_rig": False},
                      {"name": "eye_cycle_proposals", "kind": "surface", "location_m": None, "status": "INFERRED", "method": "proposed eye cycles (Right %d / Left %d vertices), %s" % (
                          face["contour_preparation"]["eye_cycle_vertices"]["Right"], face["contour_preparation"]["eye_cycle_vertices"]["Left"], face["contour_preparation"]["evidence"]), "source": src, "uses_existing_rig": False}],
        "joints": [{"name": "left eye pivot", "structure_role": "rigid_pivot", "status": "UNRESOLVED", "basis": ["eye_cycle_proposals"], "needs": "the project record states sphere fits are unstable and eye pivots remain undefined", "axes": {"status": "UNRESOLVED"}},
                   {"name": "right eye pivot", "structure_role": "rigid_pivot", "status": "UNRESOLVED", "basis": ["eye_cycle_proposals"], "needs": "the project record states sphere fits are unstable and eye pivots remain undefined", "axes": {"status": "UNRESOLVED"}}],
        "motion_tests": [], "evidence": {"deformation": [], "export": []}, "retained": {"components": []}, "depends_on": ["head-face"],
        "open_questions": ["eye pivot locations", "movable eye geometry does not exist yet"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default=str(EVID))
    a = ap.parse_args(argv)
    recs = lordz(Path(a.evidence)) + [relay()]
    for r in recs:
        p = REPO / "avatar-projects" / r["product_id"] / "region-mechanics" / (r["region"] + ".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("wrote", p.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
