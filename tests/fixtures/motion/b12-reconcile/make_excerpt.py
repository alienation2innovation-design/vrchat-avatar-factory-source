"""Cut the B12 reconciliation fixtures from the verify-b49d6ae0 evidence.

    python tests/fixtures/motion/b12-reconcile/make_excerpt.py [--builds <builds root>]

Reads only (never writes under builds/). Every excerpt keeps the fields the
readers under test consume and nothing invented; provenance.json records
each source's path and sha256 beside each excerpt's sha256.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from factory.motion import pinchlocate as PL  # noqa: E402

#: `builds/` is gitignored, so a worktree has none: `--builds <root>` names
#: the checkout that holds the evidence (default: this repo's own builds/)
BUILDS = Path(sys.argv[sys.argv.index("--builds") + 1]) if "--builds" in sys.argv else REPO / "builds"
V = BUILDS / "_work" / "lord-z-replay-r1" / "verify-b49d6ae0"
EV = BUILDS / "_avatar" / "lord-z-replay-r1" / "motion" / "evidence" / "_adhoc" / "master-e374ffbb32c4"
U = V / "unity-parity"

POSE_FIELDS = ("sweep", "driver_swing_deg", "driver_twist_deg", "expected_response_deg",
               "actual_response_deg", "residual_deg", "residual_tolerance_deg", "validity",
               "why_undefined", "pass", "in_operating_range")
JOINT_TWIST_POSES = ("unity.rest", "arm.pronation", "angle.pronate_90", "angle.supinate_90",
                     "angle.supinate_45", "angle.wrist_flex_60", "angle.wrist_extend_60",
                     "wrist.flex", "wrist.flex+elbow_90", "hand.fist", "elbow_120+twist_0",
                     "angle.elbow_90+pronate_90")
REPLAY_POSES = ("rest", "hand.fist", "angle.wrist_flex_60", "angle.wrist_extend_60",
                "angle.pronate_90", "angle.supinate_90")
BOARD_POSES = ("neutral", "roll_out", "hand_roll_in", "hand_roll_out")
UNITY_SAMPLES = ("unity.rest", "arm.forward", "elbow_120+twist_0")
UNITY_FIELDS = ("sweep", "pose", "achieved", "mirror_delta_m", "reach_left_m", "reach_right_m",
                "shoulder_left", "shoulder_right", "wrist_left", "wrist_right", "elbow_left",
                "elbow_right", "muscle_group", "muscle_value")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write(name, data):
    p = HERE / name
    p.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return {"path": (p.relative_to(REPO)).as_posix(), "sha256": sha(p)}


def _r6(v):
    """Floats to 6 decimals (1e-6 deg / m: below every tolerance read here)."""
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, dict):
        return {k: _r6(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_r6(x) for x in v]
    return v


def oracle_excerpt(doc):
    o = doc["oracle"]
    helpers = [{k: h.get(k) for k in ("bone", "side", "signed_gain", "verdict", "fit", "diagnosis")}
               | {"poses": [_r6({k: p.get(k) for k in POSE_FIELDS}) for p in h["poses"]]}
               for h in o["helpers"]]
    jt = [row for row in o["joint_twists"] if row["sweep"] in JOINT_TWIST_POSES]
    return {"status": doc["status"], "question": doc["question"],
            "oracle": {"verdict": o["verdict"], "helpers": helpers, "joint_twists": jt}}


def replay_excerpt(doc):
    poses = {}
    for name in REPLAY_POSES:
        e = doc["poses"][name]
        poses[name] = {"sides": e["sides"], "garments": e.get("garments"),
                       "collision": {"sides": (e.get("collision") or {}).get("sides")}}
    return {"schema": doc["schema"], "blend": doc["blend"], "transforms": doc["transforms"],
            "collision_definitions": doc.get("collision_definitions"), "poses": poses}


def board_excerpt(doc):
    poses = {}
    for name in BOARD_POSES:
        e = doc["poses"][name]
        poses[name] = {"applied": e["applied"], "sides": {
            s: {"hard": {k: f["hard"][k] for k in ("flipped_faces", "flipped_face_index", "torn_edges",
                                                    "torn_at", "self_intersecting_pairs", "flipped_at_mm")},
                "joint_mm": f["joint_mm"]}
            for s, f in e["sides"].items()}}
    return {"schema": doc["schema"], "subject": doc["subject"], "poses": poses}


def certificate_excerpt(doc):
    return {k: doc[k] for k in ("schema", "certificate_id", "gates", "sweeps", "ik_check",
                                "motion_fingerprint", "tolerated_unmeasured", "required_unmeasured",
                                "refusals", "contracts", "sweep_reports")}


def unity_excerpt(doc):
    keep = [{k: s.get(k) for k in UNITY_FIELDS if k in s} for s in doc["samples"]
            if s.get("sweep") in UNITY_SAMPLES]
    return {"schema": doc["schema"], "sweep": doc["sweep"], "measured_by": doc["measured_by"],
            "report_sha256": doc["report_sha256"], "sample_count": doc["sample_count"],
            "all_labels": sorted({s.get("sweep") for s in doc["samples"]}),
            "facts": doc["facts"], "samples": keep}


def pinch_excerpt(poses, report):
    """Per side: every triangle touching a pad vertex (regions 2/3) plus every
    triangle a crossing involves, re-indexed. All crossings are pad-pad on
    this candidate, so the subset reproduces the probe's counts exactly."""
    sides = []
    for dump in poses["sides"]:
        sd = PL.SideDump(dump)
        keep_t = set(int(k) for k in np.nonzero(np.isin(sd.R[sd.T], (2, 3)).any(axis=1))[0])
        for c in PL.crossings(sd):
            keep_t.add(c["triangle"])
            for k in np.nonzero((sd.T == c["edge"][0]).any(axis=1) & (sd.T == c["edge"][1]).any(axis=1))[0]:
                keep_t.add(int(k))
        keep_t = sorted(keep_t)
        verts = sorted(set(int(v) for k in keep_t for v in sd.T[k]))
        remap = {v: i for i, v in enumerate(verts)}
        sides.append({"side": dump["side"], "space": dump["space"], "regions": dump["regions"],
                      "positions": [dump["positions"][v] for v in verts],
                      "region": [dump["region"][v] for v in verts],
                      "triangles": [[remap[int(v)] for v in sd.T[k]] for k in keep_t],
                      "subset": "triangles touching a pad vertex plus every crossing's triangles",
                      "reported": {"edge_triangle_crossings":
                                   report["pinch"]["sides"][dump["side"]]["chain_cross_check"]["edge_triangle_crossings"],
                                   "penetration_mm": report["pinch"]["sides"][dump["side"]]["best"]["penetration_mm"],
                                   "gap_mm": report["pinch"]["sides"][dump["side"]]["best"]["gap_mm"],
                                   "start": report["pinch"]["sides"][dump["side"]]["best"]["start"]}})
    return {"sides": sides}


def transforms_excerpt(doc, report):
    rows = []
    for side in ("Left", "Right"):
        start = report["pinch"]["sides"][side]["best"]["start"]
        rows += [r for r in doc["poses"] if r.get("source") == "pinch.refined_start"
                 and r.get("side") == side and r.get("start") == start]
    return {"schema": doc["schema"], "space": doc["space"], "bones": doc["bones"], "poses": rows}


def main():
    sources = {}

    def src(p, what):
        sources[Path(p).name] = {"path": Path(p).as_posix(), "sha256": sha(p), "what": what}
        return J(p)

    oracle = src(U / "mech-oracle.json", "mechanics oracle, B12 (factory/limbs/mechruntime.py)")
    replay = src(V / "play-render-b6" / "replay.json", "Blender replay of the Unity Play-Mode poses")
    verify = src(V / "verify.json", "lord_z_replay_verify summary")
    board = src(V / "arm-board" / "arm-deformation.json", "arm_deformation_board (Blender-posed)")
    cert_text = (V / "_logs" / "certify_motion.log").read_text(encoding="utf-8")
    sources["certify_motion.log"] = {"path": (V / "_logs" / "certify_motion.log").as_posix(),
                                     "sha256": sha(V / "_logs" / "certify_motion.log"),
                                     "what": "certify-motion --candidate --json output"}
    cert = json.loads(cert_text[cert_text.find("{"):])
    unity = src(EV / "unity_humanoid_sweep.json", "the one sweep report the certificate found")
    poses = src(U / "motion-probe-report-pinch-poses.json", "PoseDump of the selected pinch, per side")
    report = src(U / "motion-probe-report.json", "edit-mode motion probe report")
    pt = src(U / "motion-probe-report-pose-transforms.json", "bone world transforms per probe pose")
    sources["evidence_dir_listing"] = {"path": EV.as_posix(),
                                       "files": sorted(p.name for p in EV.iterdir() if p.is_file())}

    excerpts = {
        "mech-oracle": write("mech-oracle.excerpt.json", oracle_excerpt(oracle)),
        "replay": write("replay.excerpt.json", replay_excerpt(replay)),
        "deformation-failures": write("deformation-failures.excerpt.json",
                                      {"deformation": verify["acceptance"]["deformation"],
                                       "deformation_failures": verify["acceptance"]["deformation_failures"],
                                       "certified_candidate": verify["certified_candidate"]}),
        "arm-board": write("arm-board.excerpt.json", board_excerpt(board)),
        "certificate": write("certificate.excerpt.json", certificate_excerpt(cert)),
        "unity-sweep": write("unity-sweep.excerpt.json", unity_excerpt(unity)),
        "pinch-poses": write("pinch-poses.excerpt.json", pinch_excerpt(poses, report)),
        "pose-transforms": write("pose-transforms.excerpt.json", transforms_excerpt(pt, report)),
    }
    prov = {"schema": "af-fixture-provenance/1",
            "candidate": verify["certified_candidate"],
            "cut_by": "tests/fixtures/motion/b12-reconcile/make_excerpt.py",
            "excerpts": excerpts, "sources": sources}
    (HERE / "provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True) + "\n",
                                          encoding="utf-8", newline="\n")
    print(json.dumps({k: v["sha256"][:12] for k, v in excerpts.items()}, indent=1))


if __name__ == "__main__":
    main()
