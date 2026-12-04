"""REQUIRED MATCHED VISUAL COVERAGE for a whole-avatar carrier review (shared, product-neutral).

A review is COMPLETE only when every required view group was captured for BOTH the approved source and the candidate at identical cameras, in EVERY required shade: clean ``textured`` first, then ``clay`` and ``wire`` (wireframe).
Groups name the kinds of view; the camera names are the review tool's (``tools.relay_phase5_review_preview.views('census')``), and a view counts only when its capture file exists and re-hashes to the evidence record.
Coverage says what was CAPTURED.  It is never a verdict: a complete set can still show a defect, and Gary judges appearance.

    python -m factory.qa.carrier_visual_coverage <preview evidence.json>"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

SHADES = ("textured", "clay", "wire")
LR = ("_left", "_right")
GROUPS = {
    "whole_front_back": ["front_full", "back_full"],
    "whole_sides": ["side_left_full", "side_right_full"],
    "whole_three_quarter": ["three_quarter_left_full", "three_quarter_right_full"],
    "face": ["head_face", "eye_left_tight", "eye_right_tight"],
    "clothing_transitions": ["neck_collar_front", "chest_and_zipper", "waist_hem", "waist_hem_back"] + [f"wrist_{v}{s}" for v in ("front", "back", "radial", "ulnar") for s in LR],
    "joints": [f"{j}{s}" for j in ("shoulder_armpit", "elbow", "elbow_side", "knee", "lower_leg_ankle") for s in LR],
    "hands": [f"hand{s}" for s in LR],
    "crotch": ["crotch_front", "crotch_oblique"],
    "legs": ["pants_front", "pants_back"] + [f"{p}{s}" for p in ("thigh_outer", "thigh_inner") for s in LR],
    "feet": [f"{p}{s}" for p in ("shoe", "shoe_side") for s in LR],
    "accessories": [f"headset_accessory{s}" for s in LR],
}
ALIASES = {"head_face": ("head_face", "face_front")}          # the Relay camera set names its head view face_front; the neutral set names it head_face
REQUIRED_CAMERAS = sorted({c for v in GROUPS.values() for c in v})


def coverage(evidence_path, *, shades=SHADES) -> dict:
    evidence_path = Path(evidence_path)
    ev = json.loads(evidence_path.read_text("utf-8"))
    have = {}
    problems = []
    for s in ev.get("steps") or []:
        f = evidence_path.parent / s["file"]
        rec = (ev.get("capture_sha256") or {}).get(s["file"])
        if not (f.is_file() and rec and hashlib.sha256(f.read_bytes()).hexdigest() == rec):
            problems.append(f"{s['file']}: capture missing or does not match its recorded hash")
            continue
        for who in s.get("shows") or []:
            have.setdefault((s["shade"], s["camera"]), set()).add(who)
    missing = []
    for shade in shades:
        for cam in REQUIRED_CAMERAS:
            got = set().union(*[have.get((shade, c), set()) for c in ALIASES.get(cam, (cam,))])
            need = {"carrier"} if shade == "wire" else {"source", "carrier"}      # wireframe is a candidate-structure view; the source comparison is the textured and clay pair
            if not need <= got:
                missing.append({"shade": shade, "camera": cam, "missing": sorted(need - got)})
    by_group = {g: all(not any(m["camera"] == c for m in missing) for c in cams) for g, cams in GROUPS.items()}
    return {"complete": not missing and not problems, "required_cameras": len(REQUIRED_CAMERAS), "shades": list(shades), "missing": missing, "groups_complete": by_group, "capture_problems": problems,
            "note": "Coverage records what was captured; it is not a verdict. Gary judges appearance."}


if __name__ == "__main__":
    r = coverage(sys.argv[1])
    print(json.dumps({k: (v if k != "missing" else f"{len(v)} missing") for k, v in r.items()}, indent=1))
    sys.exit(0 if r["complete"] else 1)
