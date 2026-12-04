"""Cuff PLACEMENT CHOICE board: the EXACT Meshy cuff, rigid and unmodified, at several distal-rim stations on the approved Left hand, each measured against the hand (no network, no credits).

    python -m tools.lordz_cuff_placement_choice --fit-scene <diag-fit.blend> --wrist-spec <wrist-boundary-spec.json> --check <dir with classification.json> --out <new dir>

Why this exists: neither a measured landmark, a rig weight, an inferred wrist plane nor a hand registration established where the Meshy cuff's distal edge belongs on the approved hand (the
estimates disagree by 40 mm).  So the deliverable is a visual choice among stations, each with its measured clearance.  Nothing is cut, thickened, ornamented or textured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import cuff_hand_clearance as H  # noqa: E402
from tools import lordz_cuff_hand_check as HC  # noqa: E402

BLENDER = "C:/Tools/Blender/4.5.12/blender.exe"
STATIONS = {"A": -67.3, "B": -50.0, "C": -38.0, "D": -26.0, "F": -21.0, "G": -16.0, "H": -12.0, "E": None}      # E = the earlier wrist-plane fit position (the rim as the fit scene placed it)
NOTES = {"F": "21 mm", "G": "16 mm", "H": "12 mm", "A": "the Meshy cuff's NATIVE station on the arm (rim 67 mm proximal of the wrist-joint foot)", "B": "50 mm", "C": "38 mm", "D": "26 mm",
         "E": "the earlier wrist-plane fit (rim at the plane): candidate 1's station, rejected by Gary for covering the back of the hand"}


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_blender(blend, spec_path):
    r = subprocess.run([BLENDER, "-b", "--factory-startup", str(blend), "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/authoring/lordz_cuff_placement_choice.py"), "--", str(spec_path)],
                       capture_output=True, text=True, timeout=3600)
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-scene", required=True)
    ap.add_argument("--wrist-spec", required=True)
    ap.add_argument("--check", required=True, help="a dir holding classification.json of the approved hand (frame)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cl = json.loads((Path(a.check) / "classification.json").read_text("utf-8"))
    frame = {"origin_mm": cl["frame"]["origin_mm"], "axis": cl["frame"]["axis"]}
    ws = json.loads(Path(a.wrist_spec).read_text("utf-8"))
    # the rim of the fit scene's cuff, to resolve station E
    probe_spec = {"out": str(out / "probe.blend"), "frame": frame, "stations_mm": {"E": -15.0}, "mode": "check", "letter": "E"}
    (out / "probe-spec.json").write_bytes(json.dumps(probe_spec).encode())
    r = run_blender(a.fit_scene, out / "probe-spec.json")
    line = [l for l in r.stdout.splitlines() if l.startswith("CHOICE_DONE")]
    rim0 = json.loads(line[0].split(" ", 1)[1])["source_rim_station_mm"]
    stations = {k: (rim0 if v is None else v) for k, v in STATIONS.items()}
    (out / "probe.blend").unlink(missing_ok=True)
    results = {}
    for letter, st in stations.items():
        d = out / f"variant-{letter}"
        d.mkdir(exist_ok=True)
        spec = {"out": str(d / "variant.blend"), "frame": frame, "stations_mm": {letter: st}, "mode": "check", "letter": letter}
        (d / "spec.json").write_bytes(json.dumps(spec).encode())
        run_blender(a.fit_scene, d / "spec.json")
        HC.main(["--blend", str(d / "variant.blend"), "--cuff", "Cuff_Meshy_Fit_Left", "--side", "Left", "--out", str(d / "check")])
        rep = json.loads((d / "check/hand-clearance-report.json").read_text("utf-8"))
        rest = rep["rest"]
        gaps = [g for g in rest["sector_gap_mm"] if g is not None]
        poses = {n: {"bvh_pairs": p["bvh_overlap_pairs"], "covered": p["covered_protected_samples_total"], "min_distance_mm": round(p["min_distance_to_protected_mm"], 2)} for n, p in rep["poses"].items()}
        worst = max(poses, key=lambda n: (poses[n]["covered"], poses[n]["bvh_pairs"]))
        results[letter] = {"rim_station_mm": round(st, 2), "note": NOTES[letter], "rest": {"bvh_pairs": rest["bvh_overlap_pairs"], "covered_protected_samples": rest["covered_protected_samples_total"],
                           "min_distance_to_protected_mm": round(rest["min_distance_to_protected_mm"], 2), "median_gap_mm": round(float(np.median(gaps)), 2) if gaps else None,
                           "gap_sectors_over_limit": sum(1 for g in gaps if g > H.GAP_MAX_MM), "sectors_measured": len(gaps)},
                           "poses": poses, "worst_pose": worst, "total_pose_bvh_pairs": sum(p["bvh_pairs"] for p in poses.values()), "total_pose_covered": sum(p["covered"] for p in poses.values()),
                           "report": str(d / "check/hand-clearance-report.json"), "report_sha256": sha(d / "check/hand-clearance-report.json")}
    meta = {}
    for letter, r_ in results.items():
        rs = r_["rest"]
        meta[letter] = {"object": f"Cuff_Meshy_Fit_Left_{letter}", "rim": r_["rim_station_mm"], "worst_pose": r_["worst_pose"],
                        "label": f"{letter}: rim {r_['rim_station_mm']:.0f} mm | rest: {rs['bvh_pairs']} pairs, {rs['covered_protected_samples']} covered, median gap {rs['median_gap_mm']} mm | poses: {r_['total_pose_bvh_pairs']} pairs, {r_['total_pose_covered']} covered (worst {r_['worst_pose']})"}
    spec = {"out": str(out / "choice.blend"), "frame": frame, "stations_mm": stations, "mode": "board", "center_mm": [float(x) for x in np.array(frame["origin_mm"]) + np.array(frame["axis"]) * -35.0],
            "palm_dir": ws["palm_dir"], "radial_dir": ws["radial_dir"], "variants_meta": meta}
    (out / "board-spec.json").write_bytes(json.dumps(spec).encode())
    r = run_blender(a.fit_scene, out / "board-spec.json")
    (out / "board.log").write_text(r.stdout[-3000:] + r.stderr[-2000:], "utf-8")
    rec = {"schema": "af-cuff-placement-choice/1", "status": "PENDING_PLACEMENT_DECISION", "what": "the exact Meshy cuff, rigid, unmodified (no cut, no thickness, no ornament, no texture), at five distal-rim stations on the approved Left hand",
           "source": {"arm_source_blend_sha256": "3d54e77e0c440fd2cc39ea1fd2845cbb15cbd017b394f7165ea5ff49f5bb424c", "object": "MeshyCuff_Left", "fit_scene": a.fit_scene, "fit_scene_sha256": sha(a.fit_scene)},
           "frame": frame, "fit_scene_rim_station_mm": rim0, "variants": results, "board": str(out / "choice.blend") if (out / "choice.blend").is_file() else None,
           "board_sha256": sha(out / "choice.blend") if (out / "choice.blend").is_file() else None,
           "authority_note": "none of the stations is a design: the wrist boundary is unresolved (INCOMPLETE_DIAGNOSTIC) and a human chooses by eye"}
    (out / "choice.json").write_bytes((json.dumps(rec, indent=1) + "\n").encode())
    for k, v in results.items():
        print(k, v["rim_station_mm"], "rest", v["rest"], "pose pairs", v["total_pose_bvh_pairs"], "covered", v["total_pose_covered"], "worst", v["worst_pose"])
    return 0 if rec["board"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
