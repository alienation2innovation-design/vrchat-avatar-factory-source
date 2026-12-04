"""Publish a read-only DIAGNOSTIC Blender review of ANY Phase 5 carrier candidate against the approved Meshy source: matched pairs on identical cameras, ONE avatar visible at a time.

    python -m tools.relay_phase5_review_preview --candidate <glb> --label SUCC2-b2 [--views whole_body|full|torso] [--shades textured|textured,clay,wire] [--print-tour]

The view list follows the Codex repair-lane ruling: complete front and back, both full side views, both three-quarter views, the whole upper body with both arm-to-torso gaps, the chest panel, the neck / collar
from the front and both obliques, both shoulders, both armpits and arm-to-hip negative spaces, the zipper, and both tight eye views; every view as a matched source / candidate pair; clean TEXTURED views first, then
clay, then wireframe.  Review copies only; nothing is authored; DIAGNOSTIC, never a production input."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import livepreview as lp  # noqa: E402
from factory.qa import face_fidelity as FF  # noqa: E402
from tools import relay_fidelity_featureweighted as FWB  # noqa: E402
from tools import relay_phase4_preview as P4  # noqa: E402

COPIES = REPO / "builds/_preview/relay/phase5-review-copies"


def views(frozen, src_pos, which):
    fc = {d["name"]: P4.frozen_cam(d) for d in frozen}

    def at(name, x, y, ortho, az=0.0, el=0.0, z=None):
        zz = P4.surface_z(src_pos, x, y, 0.01) if z is None else z
        return P4.az_cam(name, [x, y, zz], az, el, ortho)
    whole = [("front_full", at("front_full", 0.0, 0.0, 2.05, 0.0, z=0.0)), ("back_full", at("back_full", 0.0, 0.0, 2.05, 180.0, z=0.0)),
             ("side_left_full", at("side_left_full", 0.0, 0.0, 2.05, 90.0, z=0.0)), ("side_right_full", at("side_right_full", 0.0, 0.0, 2.05, -90.0, z=0.0)),
             ("three_quarter_left_full", at("three_quarter_left_full", 0.0, 0.0, 2.05, 35.0, z=0.0)), ("three_quarter_right_full", at("three_quarter_right_full", 0.0, 0.0, 2.05, -35.0, z=0.0))]
    torso = [("whole_upper_body_arm_gaps", at("whole_upper_body_arm_gaps", 0.0, 0.50, 0.95, 0.0, z=0.0)), ("chest_panel", at("chest_panel", 0.0, 0.53, 0.30, 0.0)),
             ("neck_collar_front", at("neck_collar_front", 0.0, 0.69, 0.16, 0.0)), ("neck_collar_oblique_left", at("neck_collar_oblique_left", 0.0, 0.68, 0.16, 50.0, 10.0)),
             ("neck_collar_oblique_right", at("neck_collar_oblique_right", 0.0, 0.68, 0.16, -50.0, 10.0)), ("shoulder_left", at("shoulder_left", 0.14, 0.62, 0.20, 25.0)),
             ("shoulder_right", at("shoulder_right", -0.14, 0.62, 0.20, -25.0)), ("armpit_arm_to_hip_left", at("armpit_arm_to_hip_left", 0.20, 0.30, 0.70, 60.0, z=0.0)),
             ("armpit_arm_to_hip_right", at("armpit_arm_to_hip_right", -0.20, 0.30, 0.70, -60.0, z=0.0)), ("zipper", at("zipper", 0.0, 0.58, 0.14, 0.0)),
             ("eye_left_tight", fc["eye_left_tight"]), ("eye_right_tight", fc["eye_right_tight"])]
    def two(name, x, y, ortho, az=0.0, el=0.0, z=None):
        return [(f"{name}_left", at(f"{name}_left", abs(x), y, ortho, az, el, z)), (f"{name}_right", at(f"{name}_right", -abs(x), y, ortho, -az, el, z))]
    census = (whole + [("head_face", fc["face_front"]), ("neck_collar_front", at("neck_collar_front", 0.0, 0.69, 0.16, 0.0)), ("chest_and_zipper", at("chest_and_zipper", 0.0, 0.42, 0.45, 0.0))]
              + two("shoulder_armpit", 0.20, 0.50, 0.30, 55.0) + two("elbow", 0.33, 0.37, 0.28, 0.0) + two("elbow_side", 0.33, 0.37, 0.28, 90.0)
              + two("wrist_front", 0.42, 0.15, 0.17, 0.0) + two("wrist_back", 0.42, 0.15, 0.17, 180.0) + two("wrist_radial", 0.42, 0.15, 0.17, 90.0) + two("wrist_ulnar", 0.42, 0.15, 0.17, -90.0)
              + two("hand", 0.45, 0.05, 0.28, 0.0) + [("waist_hem", at("waist_hem", 0.0, 0.15, 0.45, 0.0)), ("waist_hem_back", at("waist_hem_back", 0.0, 0.15, 0.45, 180.0))]
              + [("pants_front", at("pants_front", 0.0, -0.30, 1.05, 0.0, z=0.0)), ("pants_back", at("pants_back", 0.0, -0.30, 1.05, 180.0, z=0.0)), ("crotch_front", at("crotch_front", 0.0, 0.0, 0.32, 0.0)),
                 ("crotch_oblique", at("crotch_oblique", 0.0, 0.0, 0.32, 40.0, -10.0, z=0.0))]
              + two("thigh_outer", 0.11, -0.18, 0.42, 90.0, z=0.0) + two("thigh_inner", 0.11, -0.18, 0.42, -75.0, -8.0, z=0.0) + two("knee", 0.11, -0.40, 0.30, 0.0) + two("lower_leg_ankle", 0.11, -0.66, 0.46, 0.0)
              + two("shoe", 0.11, -0.86, 0.30, 0.0) + two("shoe_side", 0.11, -0.86, 0.30, 90.0) + two("headset_accessory", 0.09, 0.88, 0.22, 60.0) + [("eye_left_tight", fc["eye_left_tight"]), ("eye_right_tight", fc["eye_right_tight"])])
    return {"whole_body": whole, "torso": torso, "full": whole + torso, "census": census}[which]


def build_tour(frozen, src_pos, which, shades, label):
    tour = []

    def add(id_, lab, color, show, shade, cam):
        tour.append({"id": id_, "label": lab, "color": color, "show": show, "shade": shade, "cam": cam, "overlay": False, "synthetic": False, "partner": None})
        return len(tour) - 1
    names = {"source": ("MESHY SOURCE", "source"), "carrier": (label, "carrier")}
    vs = views(frozen, src_pos, which)
    for shade in shades:
        if shade == "wire":
            for n, cam in vs:
                add(f"{shade}-{n}", f"{label} | wireframe (clay + edges) | {cam['name']}", "carrier", ["carrier"], "wire", cam)
            continue
        for n, cam in vs:
            ids = []
            for k in ("source", "carrier"):
                nm, col = names[k]
                ids.append(add(f"{shade}-{n}-{k}", f"{nm} | {shade} | {cam['name']}", col, [k], shade, cam))
            tour[ids[0]]["partner"], tour[ids[1]]["partner"] = ids[1], ids[0]
    return tour


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--views", default="full", choices=["whole_body", "torso", "full", "census"])
    ap.add_argument("--shades", default="textured")
    ap.add_argument("--note", default="")
    ap.add_argument("--print-tour", action="store_true")
    a = ap.parse_args(argv)
    src, ctl, ledger = P4.resolve()
    cand = {"path": Path(a.candidate), "sha256": P4.sha_file(a.candidate)}
    frozen = json.loads(P4.CAMERAS.read_text("utf-8"))["cameras"]["definitions"]
    src_pos = FF.load_glb_mesh(P4.SOURCE)["positions"]
    shades = [s for s in a.shades.split(",") if s]
    tour = build_tour(frozen, src_pos, a.views, shades, a.label)
    if a.print_tour:
        print(len(tour), "views")
        return 0
    P4.COPIES = COPIES
    objects = {"source": P4.copy_verified(src, "meshy-source"), "carrier": P4.copy_verified(cand, a.label.replace(" ", "_"))}
    s, c = src["sha256"], cand["sha256"]
    banner = ["DIAGNOSTIC / NOT A PRODUCTION CANDIDATE  -  read-only review copies, no avatar authoring has occurred",
              f"{a.label}  |  carrier class NOT FROZEN  |  numeric checks do not clear a visible defect  |  live visibility is not approval" + (f"  |  {a.note}" if a.note else ""),
              f"MESHY SOURCE (approved)  sha256 {s}", f"{a.label}  sha256 {c}",
              "keys: T toggle source/candidate  |  Right/Left next/previous view  |  one avatar visible at a time, identical cameras"]
    ident = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind="DIAGNOSTIC", candidate_path=objects["carrier"]["path"], candidate_sha256=c, source_path=objects["source"]["path"], source_sha256=s,
                        stage="relay_phase5_review", operation_id=f"phase5-{a.label.replace(' ', '-')}", app_project_path=str(REPO))
    ov = P4.FLOOR.with_name("floor_overlay.json")
    first_textured = 1
    ident["phase4"] = {"phase4_commit": "f33ac619", "banner_lines": banner, "objects": objects, "source": {"sha256": s}, "carrier": {"sha256": c}, "overlay": {"path": str(ov), "sha256": P4.sha_file(ov)},
                       "tour": tour, "core_count": len(tour), "final_index": len(tour) - 1 if len(shades) > 1 else first_textured, "cameras_file_sha256": P4.sha_file(P4.CAMERAS), "ledger_sha256": ledger["ledger_sha256"]}
    r = lp.publish(REPO, ident, view_script=REPO / "blender_scripts/qa/phase4_diagnostic_view.py")
    print(json.dumps({k: r[k] for k in ("preview_id", "state", "pid", "queued", "opened", "message") if k in r}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
