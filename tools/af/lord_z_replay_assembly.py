"""Replay R1, family `assembly`: Gary's replay-r1-assembly c1-c4 (2026-09-28),
built through the same certified route as the hands family it replaces.

    python -m tools.af.lord_z_replay_assembly run [--timeout S]

Construction only; Gary judges appearance. Starting from the certified
pre-attachment face (construction material, never a rollback of later
work), it carries forward the accepted elbow joint placement and weight
smoothing (a1-a5, same bound parameters as `replay-r1-hands`), measures the
hand scale exactly as that family does (h1-h4), then:

  c1  each forearm cuff as its OWN closed component sampled from the
      approved Meshy body's actual surface (`limb/garment_component.py`)
  c0  the anatomical wrist ELECTED from two measured source cues (never the
      cuff border), the socket and rim placed inside the cuff
      (`factory.limbs.wriststation`)
  c2  only the hidden skin the cuff needs, labelled derived, tapered toward
      the approved hand's own measured wrist radius before the socket
      (`limb/hidden_skin.py`)
  h2/h6, h5/h7  the approved five-digit hand attached at the elected wrist
      (`hand_attach --place station`, no band blend, a collar inside the
      cuff), the socket cut local to the limb (`extract_connector`)
  h8-h13  the certified rig, weights, arm-matched skin and sliver flip
  c5  the cuffs bound by the skin beneath them (`limb/garment_bind.py`)
  q1  everything outside the scope proved identical to the elbow-corrected
      input (`qa/scope_preservation.py`)

The accepted deformation correction (replay-r1-deform, 17149dbf) is NOT
run here: its objective is a Unity pose dump of THIS rig, which exists only
after the candidate's own Unity verification -- the order the original
lineage kept (e98e90a6 -> verify -> d1). It is carried forward after Gary's
rest-form checkpoint, by that family.

Method parameters are the package's (bound, checked by the postflight);
paths and MEASURED values (station, scale, wrist/rim, taper, scope) are
rebinding keys recorded with the report each was read from.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.chronicle import iteration as LI  # noqa: E402
from factory.components import catalog  # noqa: E402
from tools.af import lord_z_replay as R  # noqa: E402
from tools.af import lord_z_replay_hands as H  # noqa: E402

ACTION = "replay-r1-assembly"
FACE_SOURCE_ID = "replay-r1-face"


def build_job(staging: Path, operation_id: str, repo_root=REPO_ROOT) -> dict:
    from factory.avatar import project as P
    proj = P.load_project(repo_root, catalog.AVATAR_ID)
    face = P.source(proj, FACE_SOURCE_ID)
    job = {"schema": "af-lord-z-replay-job/1", "avatar_id": catalog.AVATAR_ID,
           "lineage_id": catalog.LINEAGE_ID, "candidate_lineage": R.CANDIDATE_LINEAGE,
           "action": ACTION, "operation_id": operation_id,
           "subject": {"path": face["path"], "sha256": face["sha256"]},
           "repo_root": str(repo_root), "staging": str(staging),
           "receipt": str(staging / "receipt.json")}
    return LI.stamp_work(repo_root, job)


def _stations(garment_left, garment_right, landmarks, offset_mm, socket_inset, rim_inset):
    from factory.limbs import wriststation as WS
    lm = H._json(landmarks)
    out = {}
    for side, path in (("Left", garment_left), ("Right", garment_right)):
        g = H._json(path)
        out[side] = WS.wrist_stations(g, lm[side]["wrist_waist"]["centre_mm"], offset_mm,
                                      socket_inset_mm=socket_inset, rim_inset_mm=rim_inset)
    return out


def run(*, timeout=7200, repo_root=REPO_ROOT) -> dict:
    from tools import lb_qa
    from factory.qa import armlandmarks as AL
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    staging = R.REPLAY_ROOT / f"assembly-{run_id}"
    if staging.exists():
        raise H.HandsError(f"{staging} exists")
    staging.mkdir(parents=True)
    op = f"lord-z-replay-r1-assembly-{run_id}"
    job = build_job(staging, op, repo_root)
    (staging / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    authority = lb_qa.require_lord_z_authority("lord_z_replay_assembly",
                                               ["--job", str(staging / "job.json")], repo_root)
    started = time.time()
    family = job["acceptance"]["recipe"]["families"][0]
    clean = H.require_clean(family, repo_root)
    code_dir = staging / "_code" / family["family"]
    R.snapshot_code(family, code_dir, repo_root)
    face = Path(repo_root) / job["subject"]["path"]
    face_sha = job["subject"]["sha256"]
    before = R.sha256_file(face)
    run = H.Runner(family, staging, code_dir, run_id, timeout, repo_root)
    S = lambda *p: staging.joinpath(*p).as_posix()                     # noqa: E731

    # --- carried forward: the elbow Gary kept (same stages, same params) ------
    run.blender("a1_head_registration", {"candidate": face.as_posix(),
                                         "out": S("a1_head_registration", "registration.json")})
    run.blender("a2_arm_centreline", {"registration": S("a1_head_registration", "registration.json"),
                                      "out": S("a2_arm_centreline", "centreline.json")})
    run.host("a3_arm_landmarks",
             lambda centreline, out: H._write_landmarks(AL, centreline, out),
             {"centreline": S("a2_arm_centreline", "centreline.json"),
              "out": S("a3_arm_landmarks", "landmarks.json")})
    run.blender("a4_elbow_correction", {"subject": face.as_posix(), "out": S("a4_elbow_correction"),
                                        "landmarks": S("a3_arm_landmarks", "landmarks.json"),
                                        "centreline": S("a2_arm_centreline", "centreline.json")},
                source_path=face, check=H._refusals_in("arm_joint_correction.json"))
    run.blender("a5_elbow_weight_smooth", {"subject": S("a4_elbow_correction", "rigged.blend"),
                                           "out": S("a5_elbow_weight_smooth")},
                source_path=S("a4_elbow_correction", "rigged.blend"),
                check=H._refusals_in("elbow_weight_smooth.json"))
    elbow = S("a5_elbow_weight_smooth", "rigged.blend")

    # --- the hand scale, measured exactly as the hands family measures it -----
    run.blender("h1_wrist_sweep", {"subject": elbow, "out": S("h1_wrist_sweep", "sweep.json")},
                source_path=elbow)
    station = {}
    if not run.halted:
        sw = H._json(S("h1_wrist_sweep", "sweep.json"))
        station = {s: sw["sides"][s]["narrowest_single_ring"]["station_m"] for s in ("Left", "Right")}
    for side in ("left", "right"):
        run.blender("h2_connector_%s_measure" % side, {"subject": elbow, "out": S("h2_connector_%s_measure" % side),
                                                         "station": station.get(side.capitalize())},
                    measured={"station": {"value": station.get(side.capitalize()),
                                          "from": "h1_wrist_sweep/sweep.json narrowest_single_ring"}},
                    source_path=elbow, check=H._refusals_in("extraction.json"))
    for side in ("left", "right"):
        run.blender("h3_rest_form_" + side, {"out": S("h3_rest_form_" + side)},
                    check=H._refusals_in("rest-form.json"))
    bulk, wrist_r = {}, {}
    for side in ("left", "right"):
        run.blender("h4_scale_" + side, {
            "blend": S("h3_rest_form_" + side, "rest-form.blend"), "body": elbow,
            "conn_left": S("h2_connector_left_measure", "connector.json"),
            "conn_right": S("h2_connector_right_measure", "connector.json"),
            "out": S("h4_scale_" + side)},
            source_path=S("h3_rest_form_" + side, "rest-form.blend"),
            check=H._sentinel("HAND_SCALE_PROBE_OK"))
        if not run.halted:
            b = H._json(S("h4_scale_" + side, "scale.json"))["sides"][side]["candidates"]["bulk"]
            bulk[side] = b["mm_per_unit"]
            wrist_r[side] = b["part_wrist_circumference_mm"]
    scale = math.sqrt(bulk["left"] * bulk["right"]) / 1000.0 if len(bulk) == 2 else None
    scale_from = {"value": scale, "from": "geometric mean of h4_scale_left/right bulk mm_per_unit / 1000"}

    # --- c1: the cuffs as real components from the Meshy body ----------------
    run.blender("c1_cuff_left", {"subject": elbow, "out": S("c1_cuff_left")},
                source_path=elbow, check=H._refusals_in("garment-Left.json"))
    run.blender("c1_cuff_right", {"subject": S("c1_cuff_left", "component.blend"), "out": S("c1_cuff_right")},
                source_path=S("c1_cuff_left", "component.blend"), check=H._refusals_in("garment-Right.json"))

    # --- c0: the elected wrist, socket and rim --------------------------------
    stations = {}

    def _c0(garment_left, garment_right, landmarks, out, registration_offset_mm, socket_inset_mm,
            rim_inset_mm, taper_length_mm):
        offset = [float(x) for x in str(registration_offset_mm).split(",")]
        st = _stations(garment_left, garment_right, landmarks, offset, float(socket_inset_mm), float(rim_inset_mm))
        for side in ("Left", "Right"):
            circ = wrist_r[side.lower()] * (scale * 1000.0 / bulk[side.lower()])
            st[side]["taper_radius_mm"] = round(circ / (2 * math.pi), 3)
            st[side]["taper_radius_from"] = ("h4_scale_%s bulk part_wrist_circumference_mm x (family scale / "
                                             "bulk mm_per_unit) / 2 pi" % side.lower())
            st[side]["taper_length_mm"] = float(taper_length_mm)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
        stations.update(st)
        return {s: {k: st[s][k] for k in ("wrist_mm", "socket_mm", "rim_mm", "taper_radius_mm")} for s in st}

    run.host("c0_wrist_stations", _c0,
             {"garment_left": S("c1_cuff_left", "garment-Left.json"),
              "garment_right": S("c1_cuff_right", "garment-Right.json"),
              "landmarks": S("a3_arm_landmarks", "landmarks.json"),
              "out": S("c0_wrist_stations", "stations.json")})

    # --- c2: the hidden skin ----------------------------------------------------
    taper = ";".join("%sForearmCuff=%s:%s:%s" % (side, stations[side]["socket_mm"],
                                                  stations[side]["taper_radius_mm"], stations[side]["taper_length_mm"])
                     for side in ("Left", "Right")) if stations else None
    run.blender("c2_hidden_skin", {"subject": S("c1_cuff_right", "component.blend"), "out": S("c2_hidden_skin"),
                                   "garment-report": S("c1_cuff_left", "garment-Left.json") + ","
                                   + S("c1_cuff_right", "garment-Right.json"),
                                   "taper": taper},
                measured={"taper": {"value": taper, "from": "c0_wrist_stations/stations.json"}},
                source_path=S("c1_cuff_right", "component.blend"), check=H._refusals_in("hidden_skin.json"))
    hidden = S("c2_hidden_skin", "hidden.blend")

    # --- c3/c4: the approved hand at the elected wrist -----------------------------
    def m(side, key):
        return {"value": stations.get(side, {}).get(key), "from": "c0_wrist_stations/stations.json %s.%s" % (side, key)}

    run.blender("h2_socket_left", {"subject": hidden, "out": S("h2_socket_left"),
                                   "station": stations.get("Left", {}).get("socket_station_from_hand_head_m")},
                measured={"station": m("Left", "socket_station_from_hand_head_m")},
                source_path=hidden, check=H._refusals_in("extraction.json"))
    run.blender("h5_attach_left", {"socket": S("h2_socket_left", "socket.blend"),
                                   "connector": S("h2_socket_left", "connector.json"),
                                   "part": S("h3_rest_form_left", "rest-form.blend"), "original": hidden,
                                   "scale": scale, "wrist-at-mm": stations.get("Left", {}).get("wrist_at_mm"),
                                   "rim-at-mm": stations.get("Left", {}).get("rim_at_mm"),
                                   "out": S("h5_attach_left")},
                measured={"scale": scale_from, "wrist-at-mm": m("Left", "wrist_at_mm"),
                          "rim-at-mm": m("Left", "rim_at_mm")},
                check=H._refusals_in("attach.json"))
    left_attached = S("h5_attach_left", "attached.blend")
    run.blender("h6_socket_right", {"subject": left_attached, "out": S("h6_socket_right"),
                                    "station": stations.get("Right", {}).get("socket_station_from_hand_head_m")},
                measured={"station": m("Right", "socket_station_from_hand_head_m")},
                source_path=left_attached, check=H._refusals_in("extraction.json"))
    run.blender("h7_attach_right", {"socket": S("h6_socket_right", "socket.blend"),
                                    "connector": S("h6_socket_right", "connector.json"),
                                    "part": S("h3_rest_form_right", "rest-form.blend"), "original": hidden,
                                    "scale": scale, "wrist-at-mm": stations.get("Right", {}).get("wrist_at_mm"),
                                    "rim-at-mm": stations.get("Right", {}).get("rim_at_mm"),
                                    "out": S("h7_attach_right")},
                measured={"scale": scale_from, "wrist-at-mm": m("Right", "wrist_at_mm"),
                          "rim-at-mm": m("Right", "rim_at_mm")},
                check=H._refusals_in("attach.json"))
    both = S("h7_attach_right", "attached.blend")

    # --- rig and weights: the certified hands stages, unchanged ------------------
    for side, conn, att in (("Left", S("h2_socket_left", "connector.json"), S("h5_attach_left", "attach.json")),
                            ("Right", S("h6_socket_right", "connector.json"), S("h7_attach_right", "attach.json"))):
        run.blender("h8_registration_" + side.lower(), {
            "subject": both, "connector": conn,
            "part": S("h3_rest_form_" + side.lower(), "rest-form.blend"), "attach": att,
            "out": S("h8_registration_" + side.lower(), "registration.json")}, source_path=both)
    run.blender("h9_digit_rig", {
        "subject": both, "left": S("h2_socket_left", "connector.json"),
        "right": S("h6_socket_right", "connector.json"), "out": S("h9_digit_rig"),
        "source-affine-left": S("h8_registration_left", "registration.json"),
        "source-affine-right": S("h8_registration_right", "registration.json")},
        source_path=both, check=H._sentinel("<<<DIGIT_RIG_OK>>>"))
    run.blender("h10_weight_smooth", {"subject": S("h9_digit_rig", "rigged.blend"),
                                      "rig": S("h9_digit_rig", "digit_rig.json"), "out": S("h10_weight_smooth")},
                source_path=S("h9_digit_rig", "rigged.blend"), check=H._refusals_in("weight_smooth.json"))
    run.blender("h11_region_repair", {"subject": S("h10_weight_smooth", "rigged.blend"),
                                      "out": S("h11_region_repair")},
                source_path=S("h10_weight_smooth", "rigged.blend"), check=H._refusals_in("weight_region_repair.json"))
    run.blender("h12_hand_skin_match", {"subject": S("h11_region_repair", "rigged.blend"),
                                        "out": S("h12_hand_skin_match")},
                source_path=S("h11_region_repair", "rigged.blend"), check=H._refusals_in("hand_skin_match.json"))
    run.blender("h13_hand_sliver_flip", {"subject": S("h12_hand_skin_match", "rigged.blend"),
                                         "out": S("h13_hand_sliver_flip")},
                source_path=S("h12_hand_skin_match", "rigged.blend"), check=H._refusals_in("hand_sliver_flip.json"))

    # --- c5: the cuffs follow the skin beneath them ---------------------------------
    run.blender("c5_garment_bind", {"subject": S("h13_hand_sliver_flip", "rigged.blend"),
                                    "out": S("c5_garment_bind")},
                source_path=S("h13_hand_sliver_flip", "rigged.blend"), check=H._refusals_in("garment_bind.json"))

    # --- q1: nothing outside the scope changed ------------------------------------------
    scope = None
    if not run.halted:
        gl = H._json(S("c1_cuff_left", "garment-Left.json"))
        gr = H._json(S("c1_cuff_right", "garment-Right.json"))
        qp = run.params("q1_scope_preservation")
        m_ = float(qp["scope-margin-mm"])
        scope = ";".join("%sLowerArm,%sHand,from=%.2f,radius=%s,beyond=%s"
                         % (sd, sd, g["borders_summary_mm"]["proximal"][0] - m_,
                            qp["scope-radius-mm"], qp["scope-beyond-mm"])
                         for sd, g in (("Left", gl), ("Right", gr)))

    def _preserved(out_dir, _log):
        path = Path(out_dir) / "scope-preservation.json"
        if not path.is_file():
            return None, ["scope-preservation.json was not written"]
        doc = H._json(path)
        return {"verdict": doc["verdict"], "body": doc["body"], "objects": doc["objects"]}, \
            ([] if doc["verdict"] == "PRESERVED" else ["outside the scope: %s" % doc["body"]])

    run.blender("q1_scope_preservation", {"baseline": elbow, "candidate": S("c5_garment_bind", "rigged.blend"),
                                          "scope": scope, "out": S("q1_scope_preservation", "scope-preservation.json")},
                measured={"scope": {"value": scope, "from": "c1 garment reports: min proximal border - margin"}},
                source_path=S("c5_garment_bind", "rigged.blend"), check=_preserved)

    deliverable = staging / "c5_garment_bind" / family["deliverable"]
    after = R.sha256_file(face)
    fam_record = {"family": family["family"], "code_commit": family["code_commit"],
                  "clean_paths": clean, "input": {"path": face.as_posix(), "sha256": face_sha},
                  "stages": run.records, "halted": run.halted,
                  "deliverable": ({"path": deliverable.as_posix(), "sha256": R.sha256_file(deliverable)}
                                  if deliverable.is_file() and not run.halted else None)}
    receipt = {"schema": "af-lord-z-replay-receipt/1", "operation_id": op, "action": ACTION,
               "candidate_lineage": R.CANDIDATE_LINEAGE,
               "writer_iteration": authority.get("iteration_id") if authority else None,
               "candidate": fam_record["deliverable"],
               "recipe_replay": {"source_guard": {"before": before, "after": after}, "families": [fam_record]},
               "not_carried_here": {"replay-r1-deform (17149dbf)": (
                   "its objective is a Unity pose dump of THIS rig; carried forward after the candidate's own "
                   "Unity verification, as the original lineage did")},
               "not_a_verdict": "certifies what was executed and consumed; appearance is Gary's"}
    (staging / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str), encoding="utf-8")
    postflight = lb_qa.source_postflight(job, started)
    result = {"staging": staging.as_posix(), "operation_id": op, "halted": run.halted,
              "candidate": fam_record["deliverable"], "source_postflight": postflight,
              "stages": [{"stage": r["stage"], "role": r["role"], "stage_outcome": r["stage_outcome"],
                          "problems": (r["report"] or {}).get("problems")} for r in run.records]}
    (staging / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args(argv)
    result = run(timeout=a.timeout)
    print(json.dumps(result, indent=2, default=str))
    return 0 if (result["halted"] is None and result["source_postflight"]["verdict"] == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
