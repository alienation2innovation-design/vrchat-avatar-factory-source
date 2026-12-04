"""Publish the read-only DIAGNOSTIC Blender preview of SUCC2 (layer-aware source patch-graft): approved Meshy source vs SUCC2, identical cameras, ONE avatar visible at a time.

    python -m tools.relay_phase5_succ2_preview --succ2 <succ2-carrier.glb> --succ1 <successor-carrier.glb> [--print-tour]

Auto-run order (Codex ruling item 10): clean TEXTURED views first (face front, both tight eyes, neck / collar close-up, left shoulder and zipper, right shoulder and zipper; every view as a matched
source / SUCC2 pair), then clay, then wireframe, ending on the clean textured whole upper body of SUCC2.  SUCC1-vs-SUCC2 views follow for on-demand stepping only (T toggles, Right / Left step).
Review copies only; nothing is authored; DIAGNOSTIC, never a production input."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import livepreview as lp  # noqa: E402
from factory.qa import face_fidelity as FF  # noqa: E402
from tools import relay_fidelity_featureweighted as FWB  # noqa: E402
from tools import relay_phase4_preview as P4  # noqa: E402

COPIES = REPO / "builds/_preview/relay/phase5-succ2-review-copies"
SUCC1_SHA = "dfc690fe18abd9c91053b3f79cf41dfcb8fa1c8ec80aeb52ceb19d9c9d60ba2a"


def build_tour(frozen, geo, src_pos, floor):
    tour = []

    def add(id_, label, color, show, shade, cam):
        tour.append({"id": id_, "label": label, "color": color, "show": show, "shade": shade, "cam": cam, "overlay": False, "synthetic": False, "partner": None})
        return len(tour) - 1
    names = {"source": ("MESHY SOURCE", "source"), "carrier": ("SUCC2 (source graft)", "carrier"), "fw1": ("SUCC1 (previous, failed)", "overlay")}

    def pair(base, cam, shade, a="source", b="carrier"):
        ids = []
        for k in (a, b):
            nm, col = names[k]
            ids.append(add(f"{base}-{k}", f"{nm} | {shade} | {cam['name']}", col, [k], shade, cam))
        tour[ids[0]]["partner"], tour[ids[1]]["partner"] = ids[1], ids[0]
    fc = {d["name"]: P4.frozen_cam(d) for d in frozen}
    m = floor["face_oblique_left"]

    def at(name, x, y, ortho, az=0.0):
        return P4.az_cam(name, [x, y, P4.surface_z(src_pos, x, y, 0.006)], az, 0.0, ortho)
    cams = [("face_front", fc["face_front"]), ("eye_left_tight", fc["eye_left_tight"]), ("eye_right_tight", fc["eye_right_tight"]),
            ("neck_collar_closeup", P4.az_cam("neck_collar_closeup (measured 1.24 mm region)", m["world_gltf"], 60.0, 15.0, 0.045)),
            ("left_shoulder_and_zipper", at("left_shoulder_and_zipper", 0.06, 0.60, 0.16)), ("right_shoulder_and_zipper", at("right_shoulder_and_zipper", -0.06, 0.60, 0.16))]
    for n, cam in cams:
        pair(f"A-{n}-textured", cam, "textured")
    for n, cam in cams:
        pair(f"B-{n}-clay", cam, "clay")
    for n, cam in (("neck_collar_closeup", cams[3][1]), ("left_shoulder_and_zipper", cams[4][1]), ("right_shoulder_and_zipper", cams[5][1])):
        add(f"C-{n}-wire", f"SUCC2 (source graft) | wireframe (clay + edges) | {cam['name']}", "carrier", ["carrier"], "wire", cam)
    body = at("whole_upper_body", 0.0, 0.66, 0.46)
    pair("D-whole_upper_body-textured", body, "textured")
    core_count = len(tour)
    final = core_count - 1                                           # SUCC2 textured whole upper body
    for n, cam in cams:                                              # on demand
        pair(f"X-{n}-succ1-vs-succ2", cam, "textured", a="fw1", b="carrier")
    for cn in ("face_three_quarter_left", "face_three_quarter_right"):
        pair(f"X-{cn}-textured", fc[cn], "textured")
    return tour, core_count, final


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--succ2", required=True)
    ap.add_argument("--succ1", required=True)
    ap.add_argument("--print-tour", action="store_true")
    a = ap.parse_args(argv)
    src, ctl, ledger = P4.resolve()
    succ2 = {"path": Path(a.succ2), "sha256": P4.sha_file(a.succ2)}
    succ1 = {"path": Path(a.succ1), "sha256": P4.sha_file(a.succ1)}
    if succ1["sha256"] != SUCC1_SHA:
        raise SystemExit("REFUSED: SUCC1 does not match its recorded sha256")
    floor = json.loads(P4.FLOOR.read_text("utf-8"))
    frozen = json.loads(P4.CAMERAS.read_text("utf-8"))["cameras"]["definitions"]
    geo = FWB.load_geometry(REPO)
    src_pos = FF.load_glb_mesh(P4.SOURCE)["positions"]
    tour, core_count, final = build_tour(frozen, geo, src_pos, floor)
    if a.print_tour:
        print(len(tour), "views; auto-run", core_count, "; ends on", tour[final]["id"])
        return 0
    P4.COPIES = COPIES
    objects = {"source": P4.copy_verified(src, "meshy-source"), "carrier": P4.copy_verified(succ2, "SUCC2_source_graft"), "fw1": P4.copy_verified(succ1, "SUCC1_previous")}
    s, c = src["sha256"], succ2["sha256"]
    banner = ["DIAGNOSTIC / NOT A PRODUCTION CANDIDATE  -  read-only review copies, no avatar authoring has occurred",
              "SUCC2 BUILD 1 - KNOWN DEFECT: 97 seam faces have a corner at the origin; the declared verification FAILED (succ2-verification.json). Shown as evidence only.",
              "Phase 5 SUCC2 layer-aware source patch-graft (amendments 4-5)  |  carrier class NOT FROZEN  |  numeric checks do not clear a visible defect  |  live visibility is not approval",
              f"MESHY SOURCE (approved)  sha256 {s}",
              f"SUCC2  sha256 {c}",
              f"parent SUCC1 (on demand only)  sha256 {SUCC1_SHA}",
              "keys: T toggle source/SUCC2  |  Right/Left next/previous view (auto tour = clean textured, clay, wireframe, whole upper body; extras follow)  |  one avatar visible at a time"]
    ident = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind="DIAGNOSTIC", candidate_path=objects["carrier"]["path"], candidate_sha256=c, source_path=objects["source"]["path"], source_sha256=s,
                        stage="relay_phase5_succ2_diagnostic", operation_id="phase5-succ2", app_project_path=str(REPO))
    ov = P4.FLOOR.with_name("floor_overlay.json")
    ident["phase4"] = {"phase4_commit": "f33ac619", "banner_lines": banner, "objects": objects, "source": {"sha256": s}, "carrier": {"sha256": c}, "overlay": {"path": str(ov), "sha256": P4.sha_file(ov)},
                       "tour": tour, "core_count": core_count, "final_index": final, "cameras_file_sha256": P4.sha_file(P4.CAMERAS), "ledger_sha256": ledger["ledger_sha256"]}
    r = lp.publish(REPO, ident, view_script=REPO / "blender_scripts/qa/phase4_diagnostic_view.py")
    print(json.dumps({k: r[k] for k in ("preview_id", "state", "pid", "queued", "opened", "message") if k in r}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
