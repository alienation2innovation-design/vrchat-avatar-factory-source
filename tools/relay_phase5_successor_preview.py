"""Publish the read-only DIAGNOSTIC Blender preview of the Phase 5 successor carrier (SUCC1): approved Meshy source vs the successor, identical frozen cameras, one model visible at a time.

    python -m tools.relay_phase5_successor_preview --successor <successor-carrier.glb> [--print-tour]

SHORT CORE TOUR first (the views the amendment requires: face front, both tight eye views, neck / collar close-up, both shoulders; source / successor toggled, textured); every extra view (clay, three-quarter
and oblique, wireframe, the previous FW1 carrier) is in the tour list for on-demand stepping with the keys, never auto-run.  Review copies only; nothing is authored; DIAGNOSTIC, never a production input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import livepreview as lp  # noqa: E402
from factory.qa import face_fidelity as FF  # noqa: E402
from tools import relay_fidelity_featureweighted as FWB  # noqa: E402
from tools import relay_phase4_preview as P4  # noqa: E402

COPIES = REPO / "builds/_preview/relay/phase5-review-copies"
FW1_SHA = "d35f0fa9e373a3469a040a8e9048f788ff8df194dbc14f37c92369aa5812e09d"
COMMIT_FIELD = "Phase 5 successor SUCC1 (amendments 2-3)"


def build_tour(frozen, geo, src_pos, floor):
    tour = []

    def add(id_, label, color, show, shade, cam):
        tour.append({"id": id_, "label": label, "color": color, "show": show, "shade": shade, "cam": cam, "overlay": False, "synthetic": False, "partner": None})
        return len(tour) - 1

    names = {"source": ("MESHY SOURCE", "source"), "carrier": ("SUCCESSOR SUCC1", "carrier"), "fw1": ("FW1 CARRIER (previous, visibly failed)", "overlay")}

    def pair(base, cam, shade, a="source", b="carrier"):
        ids = []
        for k in (a, b):
            nm, col = names[k]
            ids.append(add(f"{base}-{k}", f"{nm} | {shade} | {cam['name']}", col, [k], shade, cam))
        tour[ids[0]]["partner"], tour[ids[1]]["partner"] = ids[1], ids[0]

    fc = {d["name"]: P4.frozen_cam(d) for d in frozen}
    m = floor["face_oblique_left"]
    d, mx = geo["d_io"], geo["eye_mid_x"]

    def shoulder(side, x):
        return P4.az_cam(f"shoulder_{side}", [x, 0.62, P4.surface_z(src_pos, x, 0.62, 0.006)], 0.0, 0.0, 0.10)
    core = [("face_front", fc["face_front"]), ("eye_left_tight", fc["eye_left_tight"]), ("eye_right_tight", fc["eye_right_tight"]),
            ("neck_collar_closeup", P4.az_cam("neck_collar_closeup (measured 1.24 mm region)", m["world_gltf"], 60.0, 15.0, 0.045)),
            ("shoulder_left", shoulder("left", 0.11)), ("shoulder_right", shoulder("right", -0.11))]
    for n, cam in core:
        pair(f"K-{n}-textured", cam, "textured")
    core_count = len(tour)
    # ---- on demand (never auto-run)
    for n, cam in core:
        pair(f"X-{n}-clay", cam, "clay")
    pair("X-neck-front-clay", P4.az_cam("neck_collar_front", [mx, 0.655, P4.surface_z(src_pos, mx, 0.655, 0.006)], 0.0, 0.0, 0.12), "clay")
    for cn in ("face_three_quarter_left", "face_three_quarter_right", "face_oblique_left", "face_oblique_right"):
        pair(f"X-{cn}-textured", fc[cn], "textured")
    for n, cam in core:
        pair(f"X-{n}-fw1-vs-successor", cam, "textured", a="fw1", b="carrier")
    add("X-front-successor-wire", "SUCCESSOR SUCC1 | wireframe (clay + edges) | face_front", "carrier", ["carrier"], "wire", fc["face_front"])
    return tour, core_count


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--successor", required=True)
    ap.add_argument("--print-tour", action="store_true")
    a = ap.parse_args(argv)
    src, ctl, ledger = P4.resolve()
    succ = {"path": Path(a.successor), "sha256": P4.sha_file(a.successor)}
    floor = json.loads(P4.FLOOR.read_text("utf-8"))
    frozen = json.loads(P4.CAMERAS.read_text("utf-8"))["cameras"]["definitions"]
    geo = FWB.load_geometry(REPO)
    src_pos = FF.load_glb_mesh(P4.SOURCE)["positions"]
    tour, core_count = build_tour(frozen, geo, src_pos, floor)
    if a.print_tour:
        print(len(tour), "views, core", core_count)
        return 0
    P4.COPIES = COPIES
    objects = {"source": P4.copy_verified(src, "meshy-source"), "carrier": P4.copy_verified(succ, "SUCC1_successor"), "fw1": P4.copy_verified(ctl["carrier"], "FW1_previous")}
    s, c = src["sha256"], succ["sha256"]
    banner = ["DIAGNOSTIC / NOT A PRODUCTION CANDIDATE  -  read-only review copies, no avatar authoring has occurred",
              f"{COMMIT_FIELD}  |  carrier class NOT FROZEN  |  numeric checks do not clear a visible defect; visual review pending  |  live visibility is not approval",
              f"MESHY SOURCE (approved)  sha256 {s}",
              f"SUCCESSOR SUCC1  sha256 {c}",
              f"previous FW1 carrier (on demand only)  sha256 {FW1_SHA}",
              "keys: T toggle source/successor  |  Right/Left next/previous view (the core tour is the first 12; extras follow)  |  one model visible at a time, identical frozen cameras"]
    ident = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind="DIAGNOSTIC", candidate_path=objects["carrier"]["path"], candidate_sha256=c, source_path=objects["source"]["path"], source_sha256=s,
                        stage="relay_phase5_successor_diagnostic", operation_id="phase5-succ1", app_project_path=str(REPO))
    ov = P4.FLOOR.with_name("floor_overlay.json")
    ident["phase4"] = {"phase4_commit": "f33ac619", "banner_lines": banner, "objects": objects, "source": {"sha256": s}, "carrier": {"sha256": c}, "overlay": {"path": str(ov), "sha256": P4.sha_file(ov)},
                       "tour": tour, "core_count": core_count, "final_index": 1, "cameras_file_sha256": P4.sha_file(P4.CAMERAS), "ledger_sha256": ledger["ledger_sha256"]}
    r = lp.publish(REPO, ident, view_script=REPO / "blender_scripts/qa/phase4_diagnostic_view.py")
    print(json.dumps({k: r[k] for k in ("preview_id", "state", "pid", "queued", "opened", "message") if k in r}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
