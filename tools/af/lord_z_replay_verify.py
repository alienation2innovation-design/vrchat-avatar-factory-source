"""Replay R1 -- carry one certified arms_hands candidate through verification,
export and the isolated Unity project, in ONE launch.

    python -m tools.af.lord_z_replay_verify <hands-run-dir> [--timeout S]

Before this existed the chain after `lord_z_replay_hands run` was a dozen
hand-typed commands (Replay R1, 2026-09-26). It is the same commands, in the
same order, each with its real exit code recorded:

  1. digit deformation (`lord_z_digit_deform.py`) and the arm pose board
     (`arm_deformation_board`) on the certified `h11_region_repair` rig -- QA,
     their findings are reported, never waived;
  2. export preparation (`hand/prune_material_slots.py`), which refuses unless
     coordinates, UVs, weights and face materials are unchanged;
  3. `lb_unity` `u0_export` bound to that exact candidate
     (`LB_CANDIDATE_MASTER`), with the adopted bake textures plus the hand
     images the preparation wrote;
  4. the lineage manifest (`manifests/lord-z-replay-r1.json`) re-pointed at
     THAT prepared candidate and export (blend_source, FBX, sidecar, export
     record) -- never a master pointer, because a replay candidate is not
     promoted. `blend_source` is what `avatar motion-probe` files the Unity
     sweep under; until 2026-09-27 it was never re-pointed (`repoint_manifest`);
  5. `avatar check-manifest`, `assemble`, `motion-probe` in the isolated
     Unity project;
  6. host-side parity: `parity.chain`, the Unity-vs-FBX arm bind
     (`fbxbind` + `armunity`) and the imported humanoid child order;
  7. the character board (clay, texture, material) from the cameras of an
     earlier board, so every candidate is shot the same way;
  8. the Motion Certificate for this candidate: the rest-pose facts Unity
     measured on the imported FBX (`assemble-report.json#/rig_pose`) are
     filed under the candidate's own evidence directory by
     `factory.motion.rigpose_facts`, then `avatar certify-motion --candidate`
     evaluates the EXISTING contract gates against them. ONE sha keys that
     directory -- the PREPARED candidate blend's, the same file the export
     was bound to and the same `blend_source` the Unity sweep was filed
     under (`evidence_candidate`). Recorded, never required: a refusal is a
     finding. `rest_is_t_pose` and `twist_consumed_at_rest` had no producer
     on this chain before 2026-09-27 -- Unity measured both and no
     certificate read either. The lineage manifest's `rig.anatomy_contract`
     (contracts/anatomy/lord-z.json) is what `certify-motion` resolves the
     anatomy from: `lord-z-replay-r1` is a manifest id, not a contract name.

The summary keeps THREE verdicts apart, because they are three different
questions about the same candidate: `acceptance.motion_probe` (did the Unity
probe accept the hands), `acceptance.deformation` (did the Blender
deformation instruments find defects) and `motion_certificate` (does the
motion contract certify the rig). None of them stands in for another.
Beside them, two helper STATUS LINES that are not verdicts on motion:
`runtime_helpers` (design conformance: the constraints run as declared) and
`mechanics_oracle` (factory/limbs/mechruntime.py: the helpers' signed twist
response against their design's expectation, bound to the certified
candidate); neither blocks acceptance.

ARM CALIBRATION. `--calibration <calibration.json>` applies a per-candidate
record solved by `tools.af.calibrate_arms` from this rig's own round trips
(reference, upper-arm and forearm reference rolls, twist windows, twist
distribution) and refuses it for any other candidate or reference mode
before anything runs (`resolve_arm_settings`). `--reference-roll` and
`--twist-window-shift` stay available as the EXPERIMENT path; verify.json's
`arm_calibration` says which one a run used.

It writes under `builds/_work/lord-z-replay-r1/verify-<sha8>/`, the lineage
manifest, and the candidate's motion evidence directory under
`builds/_avatar/<lineage>/motion/evidence/_adhoc/` (where `certify-motion`
already reads). It approves nothing: appearance is Gary's, and a headset
test needs `af-avatar human-test` first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LINEAGE = "lord-z-replay-r1"
ROOT = REPO_ROOT / "builds" / "_work" / LINEAGE
MANIFEST = REPO_ROOT / "manifests" / (LINEAGE + ".json")
BAKE_TEXTURES = ROOT / "recipe-20260926T180845Z" / "retopo" / "textures"
BAKE_NAMES = ("beeruz_basecolor.png", "beeruz_metallic.png", "beeruz_normal.png", "beeruz_roughness.png")
#: the Blender arm poses verified on every candidate: the elbow (flex 45/90/120,
#: horizontal) AND the forearm twist -- the LowerArm roll and the hand roll about
#: the forearm axis that VRChat's wrist tracking hands the rig. Until 2026-09-27
#: the twist poses existed in the board but were never asked for here.
ARM_BOARD_POSES = "neutral,horizontal,flex45,flex90,flex120,roll_in,roll_out,hand_roll_in,hand_roll_out"
#: the matched cameras: the board Codex first reviewed (candidate db4d9fe4)
BOARD_CAMERAS = ROOT / "verify-997bc803" / "character-board" / "candidate-db4d9fe4" / "board.json"


from tools.af import verify_common as _C  # noqa: E402
from tools.af.verify_common import (  # noqa: E402,F401  (re-exported: this module's public names are unchanged)
    _sha, _rel, Chain, _first_json_object, _humanoid_reference_check, motion_certificate_summary,
    verdict_lines, _relabel, HARD_ARM_KEYS, RELABEL, LABEL_NOTES,
    CERTIFIED, REFUSED, BLOCKED, UNREADABLE, NOT_ATTEMPTED)



TWIST_WINDOW_WHY = "B8 twist window centred on the bind (twist dof shifted from Unity's default)"


def _twist_window_shift(text):
    """'LU,LL,RU,RL' degrees -> {HumanBodyBones slot: shift}; None/empty -> None."""
    if not text:
        return None
    vals = [float(x) for x in str(text).split(",")]
    if len(vals) != 4:
        raise SystemExit("--twist-window-shift needs four values: LeftUpperArm,LeftLowerArm,RightUpperArm,RightLowerArm")
    return dict(zip(("LeftUpperArm", "LeftLowerArm", "RightUpperArm", "RightLowerArm"), vals))


def _reference_roll(text):
    """'LEFT,RIGHT' -> {"Left": l, "Right": r}; None/empty -> None."""
    if not text:
        return None
    vals = [float(x) for x in str(text).split(",")]
    if len(vals) == 2:
        return {"Left": vals[0], "Right": vals[1]}
    if len(vals) == 4:
        # B11: upper-arm roll per side, then the forearm (LowerArm-only) roll per side
        return {"Left": vals[0], "Right": vals[1], "LeftForearm": vals[2], "RightForearm": vals[3]}
    raise SystemExit("--reference-roll takes 'LEFT,RIGHT' or 'LEFT,RIGHT,LEFT_FOREARM,RIGHT_FOREARM' degrees")


EXPLICIT_SOURCE = "explicit flags (an EXPERIMENT: not a calibration record)"


def resolve_arm_settings(a, certified_sha256) -> dict:
    """The reference mode, reference rolls, twist windows and twist
    distribution THIS run applies, and where they came from.

    `--calibration <calibration.json>` (tools/af/calibrate_arms.py) applies a
    CONVERGED af-arm-calibration/1 record and REFUSES -- before anything is
    built, exported or launched -- a record of another candidate, another
    reference mode, one edited after it was written, or one combined with the
    explicit experiment flags. Without it, the explicit flags remain the
    experiment path and are recorded as such."""
    explicit = {k: v for k, v in (("reference_roll", _reference_roll(a.reference_roll)),
                                  ("twist_window_shift", _twist_window_shift(a.twist_window_shift))) if v}
    twist = {k: v for k, v in (("upper_arm", a.upper_arm_twist), ("lower_arm", a.lower_arm_twist)) if v is not None}
    cal_path = getattr(a, "calibration", None)
    if not cal_path:
        return {"humanoid_reference": a.humanoid_reference or "modelled",
                "reference_roll": explicit.get("reference_roll"),
                "twist_window_shift": explicit.get("twist_window_shift"), "humanoid_twist": twist,
                "provenance": {"source": EXPLICIT_SOURCE if explicit else "none (no roll, no twist windows)",
                               "reference_roll": explicit.get("reference_roll"),
                               "twist_window_shift": explicit.get("twist_window_shift")}}
    if explicit:
        raise SystemExit("--calibration cannot be combined with --reference-roll or --twist-window-shift: a "
                         "calibration record is applied whole, and explicit values are an experiment")
    from factory.limbs import calibration as CAL
    path = Path(cal_path).resolve()
    raw = path.read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
        settings = CAL.check_record(doc, candidate_sha256=certified_sha256, reference_mode=a.humanoid_reference)
    except (ValueError, CAL.CalibrationError) as e:
        raise SystemExit("--calibration %s REFUSED: %s" % (path.as_posix(), e))
    for k, v in twist.items():
        if float(v) != float(settings["humanoid_twist"].get(k)):
            raise SystemExit("--%s-twist %s contradicts the calibration record's %s: the record was measured with "
                             "its own twist distribution" % (k.replace("_", "-"), v,
                                                             settings["humanoid_twist"].get(k)))
    return dict(settings, provenance={
        "source": "calibration record", "path": path.as_posix(), "file_sha256": hashlib.sha256(raw).hexdigest(),
        "record_sha256": doc["record_sha256"], "candidate_sha256": doc["candidate"]["sha256"],
        "reference_mode": doc["reference_mode"],
        "certifying_probe": (doc.get("convergence") or {}).get("certifying_probe"),
        "reference_roll": settings["reference_roll"], "twist_window_shift": settings["twist_window_shift"],
        "humanoid_twist": settings["humanoid_twist"], "code": doc.get("code")})


def repoint_manifest(m: dict, *, prepared, fbx, export_dir, repo_root=None, humanoid_reference=None,
                     humanoid_twist=None, helper_constraints=None, reference_roll=None,
                     twist_window_shift=None) -> dict:
    """Step 4: the lineage manifest points at THIS run -- its prepared
    candidate blend, its FBX, its textures and its export record. Never a
    master pointer, because a replay candidate is not promoted.

    `avatar.blend_source` IS RE-POINTED TOO, to the PREPARED candidate
    (the blend `LB_CANDIDATE_MASTER` bound the export to; the export
    record's `/source_sha256` is its hash). `avatar motion-probe` files the
    Unity humanoid sweep under sha256(avatar.blend_source)
    (`factory.avatar.cli.sweep_filing`), and until 2026-09-27 this step
    re-pointed the FBX, the textures and the export record and left
    `blend_source` on the first prepared candidate (`verify-997bc803/
    prepared3/candidate.blend`, db4d9fe4). Every later candidate's sweep
    was filed under that stale hash, while `rigpose_facts` filed the same
    candidate's rest-pose facts under its own -- two evidence directories
    for one candidate, and `certify-motion` reading only one of them
    (record_not_live `manifest_blend_source_read_as_the_candidate`).

    `humanoid_reference` (M1 of the calibration matrix, 03-rest-form-plan)
    is written EXPLICITLY every run -- "modelled" when not asked for -- so a
    value left in the manifest by an earlier experiment can never ride into
    the next verification unrecorded.

    Pure on the dict; the caller writes it. `repo_root` is for tests.
    """
    root = Path(repo_root).resolve() if repo_root else REPO_ROOT

    def rel(p):
        return Path(p).resolve().relative_to(root).as_posix()

    export_dir = Path(export_dir)
    m["avatar"]["blend_source"] = rel(prepared)
    m["source_assets"]["fbx"] = rel(fbx)
    m["source_assets"]["textures"] = sorted(rel(p) for p in (export_dir / "lord-beeruz-0.5.0-unity.fbm").iterdir())
    from factory.avatar import humanoid_reference as HR
    mode = humanoid_reference or HR.DEFAULT
    if mode not in HR.MODES:
        raise SystemExit("humanoid reference %r is not one of %s" % (mode, HR.MODES))
    m.setdefault("rig", {})["humanoid_reference"] = mode
    # the twist distribution likewise: declared for THIS run or removed, so
    # Unity's default applies and the assemble report says "default"
    # B8 twist-window shifts: this run's entries replace earlier ones, every run
    limits = [e for e in (m["rig"].get("human_limits") or []) if not str(e.get("why", "")).startswith(TWIST_WINDOW_WHY)]
    for human, shift in (twist_window_shift or {}).items():
        limits.append({"human": human, "dof": 0, "shift": shift,
                       "why": TWIST_WINDOW_WHY + " -- measured per avatar, not a default"})
    if limits:
        m["rig"]["human_limits"] = limits
    else:
        m["rig"].pop("human_limits", None)
    # written explicitly every run, like the reference and the twist
    if reference_roll:
        m["rig"]["humanoid_reference_roll_deg"] = dict(reference_roll)
    else:
        m["rig"].pop("humanoid_reference_roll_deg", None)
    if humanoid_twist:
        m["rig"]["humanoid_twist"] = dict(humanoid_twist)
    else:
        m["rig"].pop("humanoid_twist", None)
    # the helpers THIS candidate's rig carries (its t1 stage report), or none:
    # never an earlier run's list, never a hand-typed one
    if helper_constraints:
        m["rig"]["helper_constraints"] = [dict(h) for h in helper_constraints]
    else:
        m["rig"].pop("helper_constraints", None)
    m["provenance"] = {"export_record": rel(export_dir / "u0_export.json"), "export_fbx_sha_pointer": "/export/sha256",
                       "export_source_sha_pointer": "/source_sha256", "export_source_path_pointer": "/source_blend"}
    return m


def candidate_helpers(run_dir: Path):
    """(declarations, provenance): the aim helpers the certified run's own
    t1 stage wrote, or none. A run whose rig carries helper BONES but whose
    report is missing is refused -- dead bones are not a configuration."""
    rep_path = Path(run_dir) / "t1_twist_helpers" / "twist_helpers.json"
    if not rep_path.is_file():
        return [], "the run has no t1_twist_helpers stage"
    doc = json.loads(rep_path.read_text(encoding="utf-8"))
    if doc.get("verdict") != "ADDED" or not doc.get("helper_constraints"):
        raise SystemExit("%s carries no usable helper declarations (verdict %r)" % (rep_path.as_posix(), doc.get("verdict")))
    return doc["helper_constraints"], rep_path.resolve().as_posix()


def runtime_helper_verdict(run_dir: Path, unity_dir: Path) -> dict:
    """PROVEN / REFUSED / NOT_REQUIRED for the recipe's runtime helpers."""
    from factory.limbs import helperevidence, helpergate
    if not (Path(run_dir) / "t1_twist_helpers").is_dir():
        return {"status": "NOT_REQUIRED", "why": "the certified run has no t1_twist_helpers stage"}
    recipe = json.loads((REPO_ROOT / "contracts" / "recipes" / "arm-mechanics.json").read_text(encoding="utf-8"))
    req = recipe["runtime_requirements"]["helpers"]
    names = helpergate.required_helpers(req)
    ar = json.loads((Path(unity_dir) / "assemble-report.json").read_text(encoding="utf-8"))
    play = Path(unity_dir) / "play-probe-report-pose-transforms.json"
    influence = Path(unity_dir) / "play-helper-influence.json"
    if not play.is_file():
        return {"status": "REFUSED", "recipe": "arm-mechanics " + recipe["version"],
                "refusals": ["no Play-Mode pose dump: helpers run only in the SDK's player-loop stage, and the "
                             "edit-mode probe cannot show them running (UNMEASURED is never proven)"],
                "records": []}
    decl = [h for h in (ar.get("helper_constraints") or {}).get("helpers") or []]
    recs = helperevidence.records_from_transforms(json.loads(play.read_text(encoding="utf-8")),
                                                  [helperevidence.declaration(h) for h in decl])
    # vertex influence: the replay of the play dump (unity_pose_replay --helper-influence 1)
    infl = json.loads(influence.read_text(encoding="utf-8")) if influence.is_file() else {}
    for r in recs:
        r["influence_mm"] = (infl.get("helpers") or {}).get(r["bone"], {}).get("max_influence_mm")
    # the forearm chain's k is the candidate's OWN (its t1 report's
    # derivation); a report without one leaves k UNMEASURED, which refuses
    t1 = Path(run_dir) / "t1_twist_helpers" / "twist_helpers.json"
    fc = (json.loads(t1.read_text(encoding="utf-8")).get("forearm_chain") or {}) if t1.is_file() else {}
    k = fc.get("applied_segments")
    chain_segments = {s: k for s in req.get("sides", helpergate.SIDES)} if isinstance(k, int) else None
    bad = helpergate.refusals(req, ar.get("helper_constraints"), recs, chain_segments=chain_segments)
    # RUNS_AS_DESIGNED says the helpers run, conform, move skin and reset --
    # never that the arm moves well (deformation and Gary's review judge that)
    return {"status": "REFUSED" if bad else "RUNS_AS_DESIGNED", "recipe": "arm-mechanics " + recipe["version"],
            "not_a_motion_verdict": True,
            "refusals": bad, "records": recs, "chain_segments": chain_segments}


def mechanics_oracle_status(run_dir: Path, unity_dir: Path, *, certified_sha256, fbx_sha256, assemble_sha256,
                            runtime_helpers) -> dict:
    """The MECHANICS ORACLE's status line (factory/limbs/mechruntime.py): does
    each forearm helper show the signed twist response its aim/up design
    implies, pose by pose, on THIS run's Play-Mode dump, bound to the
    certified candidate? A distinct question from `runtime_helpers` (design
    conformance) and from any motion verdict; it does not block acceptance.
    Refusals are recorded verbatim. The full record is written beside the
    evidence as unity-parity/mech-oracle.json."""
    from factory.limbs import mechruntime as MR
    labels = {"not_a_motion_verdict": True, "not_design_conformance": True, "blocks_acceptance": False}
    if not (Path(run_dir) / "t1_twist_helpers").is_dir():
        return dict(labels, status="NOT_REQUIRED", why="the certified run has no t1_twist_helpers stage")
    U = Path(unity_dir)
    play = U / "play-probe-report-pose-transforms.json"
    if not play.is_file():
        return dict(labels, status="UNMEASURED", refusals=[{"code": "NO_PLAY_DUMP", "detail": "no Play-Mode pose "
                                                                    "dump: the helpers run only in Play Mode"}])
    try:
        recipe = json.loads((REPO_ROOT / "contracts" / "recipes" / "arm-mechanics.json").read_text(encoding="utf-8"))
        pr = U / "play-probe-report.json"
        res = MR.evaluate_run(json.loads(play.read_text(encoding="utf-8")),
                              json.loads((U / "assemble-report.json").read_text(encoding="utf-8")),
                              json.loads(pr.read_text(encoding="utf-8")) if pr.is_file() else None, recipe,
                              runtime_helpers, certified_sha256=certified_sha256, fbx_sha256=fbx_sha256,
                              lineage=LINEAGE, assemble_sha256=_sha(U / "assemble-report.json"),
                              assemble_sha256_recorded=assemble_sha256)
    except Exception as e:  # noqa: BLE001 -- a crash is recorded as a refusal, never as a pass
        return dict(labels, status="REFUSED", refusals=[{"code": "ORACLE_ERROR", "detail": "%s: %s"
                                                         % (type(e).__name__, e)}])
    rec = U / "mech-oracle.json"
    with open(rec, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(MR.dumps(res))
    try:
        where = _rel(rec)
    except ValueError:                              # outside the repo (tests)
        where = rec.resolve().as_posix()
    return MR.status_line(res, where)


def mechanics_oracle_line(summary: dict) -> str:
    """One printed line, from `mechanics_oracle` only (verdict_lines keeps its three)."""
    m = summary.get("mechanics_oracle") or {}
    helpers = ", ".join("%s %s (worst %s at %s)" % (h.get("bone"), h.get("verdict"), h.get("worst_residual_deg"),
                                                     h.get("worst_at")) for h in m.get("helpers") or [])
    refused = "; ".join("%s: %s" % (r.get("code"), r.get("detail")) for r in m.get("refusals") or [])
    return "mechanics oracle         : %s -- %s [not a motion verdict; not design conformance; does not block]" % (
        m.get("status") or "NOT_ATTEMPTED", helpers or refused or m.get("why") or "")


def evidence_candidate(*, certified, prepared) -> Path:
    """WHICH blend's sha256 keys this candidate's motion evidence directory
    (`certify.candidate_evidence_dir`): the PREPARED candidate.

    Two blends describe one candidate here. `certified` is the rig the
    hands run certified (`result.json#/candidate`, the sha the verify
    directory is named for); `prepared` is that file after export
    preparation (`prune_material_slots.py`), which refuses unless
    coordinates, UVs, weights and face materials are unchanged. The
    export is bound to `prepared` (`u0_export.json#/source_sha256`), Unity
    imported the FBX exported from it, and every Unity measurement --
    the humanoid sweep filed under sha256(avatar.blend_source) and the
    rest-pose facts -- is a measurement of THAT geometry. So the
    certificate names the prepared blend, and its `candidate.sha256`
    joins the export record byte for byte; verify.json binds
    `prepared_candidate` to `certified_candidate` and
    `motion_certificate.evidence_candidate` says so beside the verdict.
    Keying by `certified` instead would have made the certificate claim a
    sha the export record never names, and would have split the evidence
    again (the sweep under the prepared sha, the facts under the certified
    one), which is the defect this replaces.
    """
    del certified  # named so the choice is visible at the call site
    return Path(prepared)


def _prepare_and_export(ch, stage, py, C, out, run_id):
    P = out / "prepared"
    ch.run("prepare", stage + ["--out", str(P), "--source-path", str(C),
                               "blender_scripts/authoring/hand/prune_material_slots.py", "--",
                               "--subject", str(C), "--out", str(P)])
    prep = json.loads((P / "candidate.json").read_text(encoding="utf-8"))
    cand = P / "candidate.blend"
    # 3. export bound to that exact candidate
    tex = {n: {"path": str((BAKE_TEXTURES / n).resolve()), "sha256": _sha(BAKE_TEXTURES / n)} for n in BAKE_NAMES}
    for e in prep["externalised_images"] + prep["split_metallic_roughness"]:
        f = Path(e["file"])
        tex[f.name] = {"path": str(f.resolve()), "sha256": e["sha256"]}
    E = ROOT / ("export-" + run_id)
    job = out / "export-job.json"
    job.write_text(json.dumps({"source_textures": tex, "candidate_lineage": LINEAGE, "out": str(E), "run": run_id},
                              indent=1), encoding="utf-8")
    env = dict(os.environ, LB_CANDIDATE_MASTER=str(cand.resolve()))
    ch.run("export", [py, "-c", (
        "import json,sys; from pathlib import Path; from tools import lb_unity; "
        "j=json.load(open(sys.argv[1])); "
        "r=lb_unity.run_stage('u0_export', Path(j['out']), {'source_textures': j['source_textures'], "
        "'candidate_lineage': j['candidate_lineage']}, 3600, True, j['run']); "
        "sys.exit(0 if r['stage_outcome'] == 'PASS' else 1)"), str(job)], env=env)
    ex = json.loads((E / "u0_export.json").read_text(encoding="utf-8"))
    if ex.get("source_sha256") != _sha(cand):
        raise SystemExit("the export names source %s, not the prepared candidate" % ex.get("source_sha256"))
    return cand, E, ex, E / "lord-beeruz-0.5.0-unity.fbx"


def deformation_failures(out: Path) -> list:
    """Lord Z's deformation rows: the shared reader, digit instrument labelled as Lord Z's."""
    return _C.deformation_failures(out, digit_instrument="lord_z_digit_deform")




def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("hands_run", help="a certified builds/_work/lord-z-replay-r1/hands-<run> directory")
    ap.add_argument("--timeout", type=int, default=5400)
    ap.add_argument("--reuse", help="a PRIOR verify-<sha8>[-<run>] directory of the same candidate: re-verify its "
                                    "exact prepared candidate and export (no re-export) into a NEW directory, "
                                    "leaving the prior evidence untouched -- for a re-run after a checker change")
    ap.add_argument("--humanoid-reference", default=None, choices=("modelled", "computed_tpose", "computed_tpose_swing", "computed_tpose_swing_bent",
                                                                         "computed_tpose_swing_handcarried"),
                    help="which pose the Humanoid Avatar is built against (rig.humanoid_reference); the "
                         "mesh bind is unchanged either way. One variable per run: the calibration matrix M1. "
                         "Default: modelled, or the --calibration record's reference")
    ap.add_argument("--calibration", help="an af-arm-calibration/1 record (tools.af.calibrate_arms): applies its "
                                          "reference, rolls, twist windows and twist distribution; REFUSED for any "
                                          "other candidate or reference mode")
    ap.add_argument("--skip-blender-qa", action="store_true",
                    help="a Unity DIAGNOSTIC run: skip the Unity-independent Blender instruments; deformation is "
                         "reported SKIPPED, never ACCEPTED")
    ap.add_argument("--no-helpers", action="store_true",
                    help="do NOT declare the candidate's twist helpers (an A/B run; the report says so)")
    ap.add_argument("--twist-window-shift", help="B8: 'LUPPER,LLOWER,RUPPER,RLOWER' degrees; writes "
                                                 "rig.human_limits shift entries for the twist dof (0) of each "
                                                 "arm bone, replacing earlier twist-window entries; absent removes them")
    ap.add_argument("--reference-roll", help="rig.humanoid_reference_roll_deg for this run, 'LEFT,RIGHT' degrees "
                                             "(package B6 calibration; computed references only)")
    ap.add_argument("--upper-arm-twist", type=float, help="rig.humanoid_twist.upper_arm for this run (M4a)")
    ap.add_argument("--lower-arm-twist", type=float, help="rig.humanoid_twist.lower_arm for this run (M4a)")
    a = ap.parse_args(argv)
    H = Path(a.hands_run).resolve()
    result = json.loads((H / "result.json").read_text(encoding="utf-8"))
    post = (result.get("source_postflight") or {}).get("verdict")
    if result.get("halted") or post != "PASS":
        raise SystemExit("%s is not a PASSED run (halted %r, postflight %r)" % (_rel(H), result.get("halted"), post))
    # the deliverable the run certified, wherever its last stage wrote it
    C = REPO_ROOT / result["candidate"]["path"] if not Path(result["candidate"]["path"]).is_absolute()         else Path(result["candidate"]["path"])
    csha = _sha(C)
    if csha != (result.get("candidate") or {}).get("sha256"):
        raise SystemExit("%s is not the candidate the run certified" % _rel(C))
    # the arm settings, bound to THIS candidate before anything is built or launched
    arm = resolve_arm_settings(a, csha)
    twist = arm["humanoid_twist"]
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    helpers, helpers_from = candidate_helpers(H)
    if a.no_helpers:
        helpers, helpers_from = [], "withheld by --no-helpers"
    prior = None
    if a.reuse:
        prior_dir = Path(a.reuse).resolve()
        prior = json.loads((prior_dir / "verify.json").read_text(encoding="utf-8"))
        if prior["certified_candidate"]["sha256"] != csha:
            raise SystemExit("%s verified %s, not this run's candidate %s"
                             % (_rel(prior_dir), prior["certified_candidate"]["sha256"][:12], csha[:12]))
        for key, rel in (("prepared candidate", prior["prepared_candidate"]),):
            if _sha(REPO_ROOT / rel["path"]) != rel["sha256"]:
                raise SystemExit("the prior %s no longer hashes as recorded" % key)
        if _sha(REPO_ROOT / Path(prior["export"]["record"]).parent / "lord-beeruz-0.5.0-unity.fbx") \
                != prior["export"]["fbx_sha256"]:
            raise SystemExit("the prior export's FBX no longer hashes as recorded")
    # A FIRST verification is verify-<sha8>; every later one of the same
    # candidate gets its own run-stamped directory, so no evidence is replaced.
    out = ROOT / ("verify-" + csha[:8])
    if out.exists():
        out = ROOT / ("verify-%s-%s" % (csha[:8], run_id))
    if out.exists():
        raise SystemExit("%s already exists: build dirs are immutable" % _rel(out))
    out.mkdir(parents=True)
    ch = Chain(out, a.timeout)
    py = sys.executable
    stage = [py, "-m", "tools.af.lord_z_replay", "stage"]

    # 1. QA on the certified rig
    O = out / "digit-deform"
    # a correction run (lord_z_replay_deform) carries no digit rig of its own:
    # its result names the certified hands run the source came from
    rig = H / "h9_digit_rig" / "digit_rig.json"
    if not rig.is_file() and (result.get("upstream") or {}).get("digit_rig"):
        rig = REPO_ROOT / result["upstream"]["digit_rig"]
    if not a.skip_blender_qa:
        ch.run("digit_deform", stage + ["--out", str(O), "--source-path", str(C),
                                        "blender_scripts/qa/lord_z_digit_deform.py", "--", "--blend", str(C),
                                        "--rig", str(rig), "--out", str(O)],
               required=False)
    O = out / "arm-board"
    if not a.skip_blender_qa:
        ch.run("arm_board", [py, "-m", "tools.lb_qa", "arm_deformation_board", "--quiet", "--source", str(C), "--",
                             "--blend", str(C), "--out", str(O), "--poses", ARM_BOARD_POSES,
                             "--views", "front,elbow,full", "--passes", "clay,heat,textured", "--res", "900",
                             "--label", "replay-r1-" + csha[:8]], required=False)

    # 2. export preparation (or the prior run's, byte-identical, when reused)
    if prior is not None:
        cand = REPO_ROOT / prior["prepared_candidate"]["path"]
        E = REPO_ROOT / Path(prior["export"]["record"]).parent
        ex = json.loads((E / "u0_export.json").read_text(encoding="utf-8"))
        if ex.get("source_sha256") != _sha(cand):
            raise SystemExit("the reused export names source %s, not the prepared candidate" % ex.get("source_sha256"))
        fbx = E / "lord-beeruz-0.5.0-unity.fbx"
    else:
        cand, E, ex, fbx = _prepare_and_export(ch, stage, py, C, out, run_id)

    # 4. the lineage manifest points at THIS run's prepared candidate and export
    m = repoint_manifest(json.loads(MANIFEST.read_text(encoding="utf-8")), prepared=cand, fbx=fbx, export_dir=E,
                         humanoid_reference=arm["humanoid_reference"], humanoid_twist=twist,
                         reference_roll=arm["reference_roll"],
                         twist_window_shift=arm["twist_window_shift"],
                         helper_constraints=helpers)
    MANIFEST.write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8", newline="\n")

    # 5. isolated Unity
    cli = [py, "-m", "factory.cli", "avatar"]
    ch.run("check_manifest", cli + ["check-manifest", LINEAGE])
    ch.run("assemble", cli + ["assemble", LINEAGE, "--timeout", str(a.timeout)])
    # NOT required: a probe that EXECUTES and REJECTS exits 1, and that is a
    # finding to record, not a reason to lose the rest of the evidence
    ch.run("motion_probe", cli + ["motion-probe", LINEAGE, "--timeout", str(a.timeout)], required=False)
    # THE SAME SWEEP IN PLAY MODE, where the VRChat SDK's own constraint
    # stage runs the helpers (the edit-mode probe never ticks it). Only for
    # a rig that declares helpers; not required -- its absence is judged.
    if helpers:
        ch.run("play_probe", cli + ["play-probe", LINEAGE, "--timeout", str(a.timeout)], required=False)
    A = REPO_ROOT / "builds" / "_avatar" / LINEAGE
    acc_path = A / "motion-probe-acceptance.json"
    if not acc_path.is_file():
        raise SystemExit("the motion probe produced no acceptance record (see %s)" % ch.steps[-1]["log"])
    assemble = json.loads((A / "assemble-report.json").read_text(encoding="utf-8"))
    imported = {k: v for k, v in assemble["import"]["digests"].items() if k.endswith(".fbx")}
    if list(imported.values()) != [_sha(fbx)]:
        raise SystemExit("Unity imported %s, not the exported FBX %s" % (imported, _sha(fbx)))

    # 6. parity, arm bind, child order
    U = out / "unity-parity"
    U.mkdir()
    # builds/_avatar/<id>/ is rewritten by every assemble; the evidence for THIS
    # candidate is copied beside it, byte for byte, with its digest
    import shutil
    # the pinch-poses, pose-transforms and (limb-runtime-1) runtime-mesh dumps
    # are display/replay evidence the probe writes beside its report; an older
    # probe wrote none of them
    optional = ("motion-probe-report-pinch-poses.json", "motion-probe-report-pose-transforms.json",
                "motion-probe-report-runtime-mesh.json", "motion-probe-report-pinch-control-pose.json",
                "play-probe-report.json", "play-probe-report-pose-transforms.json")
    for name in ("assemble-report.json", "motion-probe-report.json", "motion-probe-acceptance.json",
                 "hand-plan.json") + optional:
        if (A / name).is_file():
            shutil.copy2(A / name, U / name)
        elif name not in optional:
            raise SystemExit("Unity evidence %s is missing" % name)
    acceptance = json.loads((U / "motion-probe-acceptance.json").read_text(encoding="utf-8"))
    from factory.avatar import parity
    from factory.qa import armchildorder
    links = parity.chain(REPO_ROOT, m, "Windows")
    (U / "parity-chain.json").write_text(json.dumps(links, indent=1, default=str) + "\n", encoding="utf-8")
    ch.run("fbxbind", [py, "-m", "factory.qa.fbxbind", str(fbx), "--out", str(U / "fbx-bind.json")])
    ch.run("armunity", [py, "-m", "factory.qa.armunity", "--assemble", str(A / "assemble-report.json"),
                        "--fbx-bind", str(U / "fbx-bind.json"), "--out", str(U / "arm-unity-bind.json")])
    prefab = REPO_ROOT / "builds" / "_unity" / LINEAGE / "Assets" / "AvatarFactory" / LINEAGE / (LINEAGE + ".prefab")
    order = armchildorder.measure(prefab)
    (U / "arm-child-order.json").write_text(json.dumps(order, indent=1) + "\n", encoding="utf-8")

    # 8. the Motion Certificate, from what Unity measured on THIS import.
    # ONE sha keys every piece of motion evidence for this candidate: the
    # PREPARED candidate blend `cand` (see `evidence_candidate`). The Unity
    # humanoid sweep was already filed under sha256(avatar.blend_source) by
    # `avatar motion-probe` in step 5, and step 4 made that `cand`; the
    # rest-pose facts are filed under the same sha, bound to the imported
    # FBX, and `certify-motion --candidate` hashes the same file, so all
    # three read and write ONE evidence directory. Neither step is
    # required: a refusal is the finding, and it is recorded as one.
    ev = evidence_candidate(certified=C, prepared=cand)
    ev_sha = _sha(ev)
    facts_rc = ch.run("rigpose_facts", [py, "-m", "factory.motion.rigpose_facts", "write",
                                        "--assemble-report", str(U / "assemble-report.json"),
                                        "--export-sha", _sha(fbx), "--candidate-sha", ev_sha,
                                        "--avatar", LINEAGE, "--lineage", LINEAGE,
                                        # the report is joined against what the manifest DECLARED,
                                        # not against its own recorded mode
                                        "--manifest", str(MANIFEST)], required=False)
    facts_step = {"exit": facts_rc,
                  "result": _first_json_object((out / "_logs" / "rigpose_facts.log").read_text(encoding="utf-8"))}
    cert_rc = ch.run("certify_motion", cli + ["certify-motion", LINEAGE, "--candidate", str(ev), "--json"],
                     required=False)
    motion_certificate = motion_certificate_summary(
        cert_rc, (out / "_logs" / "certify_motion.log").read_text(encoding="utf-8"), facts_step=facts_step)
    motion_certificate["evidence_candidate"] = {
        "path": _rel(ev), "sha256": ev_sha, "prepared_from_certified_candidate": csha,
        "why": ("the prepared candidate is the blend the export was bound to (u0_export.json#/source_sha256) "
                "and the blend_source the Unity sweep was filed under; the certified candidate " + csha[:12] +
                " differs from it only by the export preparation, which refuses any change to coordinates, "
                "UVs, weights or face materials")}

    # 7. the character board from the matched cameras
    B = out / "character-board"
    if not a.skip_blender_qa:
        ch.run("character_board", stage + ["--out", str(B), "--source-path", str(cand),
                                           "blender_scripts/qa/character_board.py", "--", "--subject", str(cand),
                                           "--out", str(B), "--res", "1400", "--engine", "eevee",
                                           "--cameras", str(BOARD_CAMERAS)], required=False)

    # ACHIEVED ANGLES: every sweep row's measured joint angles, and every
    # label the pose did not reach (a nominal "elbow_90" that bent 142 deg)
    achieved_summary = {"status": "UNMEASURED: no pose-transforms dump"}
    pt = U / "motion-probe-report-pose-transforms.json"
    if pt.is_file():
        from factory.motion import achieved as ACH
        doc = json.loads(pt.read_text(encoding="utf-8"))
        try:
            (U / "achieved-angles.json").write_text(json.dumps(ACH.achieved(doc), indent=1) + "\n",
                                                     encoding="utf-8")
            lr = ACH.label_report(doc)
            (U / "achieved-label-check.json").write_text(json.dumps(lr, indent=1) + "\n", encoding="utf-8")
            achieved_summary = {"status": "MEASURED", "mislabelled": lr["mislabelled"],
                                "tolerance_deg": lr["tolerance_deg"],
                                "record": _rel(U / "achieved-angles.json")}
        except ACH.AchievedError as e:
            achieved_summary = {"status": "UNMEASURED: %s" % e}
    # the helpers' VERTEX INFLUENCE on Unity's own Play-Mode poses, replayed
    # on the exported candidate (unity_pose_replay --helper-influence 1)
    if helpers and (U / "play-probe-report-pose-transforms.json").is_file():
        from tools.lb_retopo import blender_exe
        ch.run("helper_influence", [str(blender_exe()), "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                                    str(REPO_ROOT / "blender_scripts" / "qa" / "unity_pose_replay.py"), "--",
                                    "--blend", str(cand), "--transforms",
                                    str(U / "play-probe-report-pose-transforms.json"),
                                    "--out", str(out / "play-replay"), "--helper-influence", "1",
                                    "--helper-influence-out", str(U / "play-helper-influence.json")],
               required=False)
    # RUNTIME HELPERS: required by the arm-mechanics recipe for a rig that
    # carries them (a t1 stage) -- declared, added, driven, moving vertices,
    # reset, all read from THIS run (factory/limbs/helpergate.py)
    runtime_helpers = runtime_helper_verdict(H, U)
    # MECHANICS ORACLE: a separate status line -- the helpers' signed twist
    # response against the design's expectation, bound to the certified
    # candidate; never a motion verdict, never design conformance, and it
    # does not gate acceptance (factory/limbs/mechruntime.py)
    mechanics_oracle = mechanics_oracle_status(H, U, certified_sha256=csha, fbx_sha256=_sha(fbx),
                                               assemble_sha256=_sha(U / "assemble-report.json"),
                                               runtime_helpers=runtime_helpers)
    bind =json.loads((U / "arm-unity-bind.json").read_text(encoding="utf-8"))
    deformation = deformation_failures(out) if not a.skip_blender_qa else []
    summary = {"schema": "af-replay-verify/1", "hands_run": _rel(H),
               "certified_candidate": {"path": _rel(C), "sha256": csha},
               "prepared_candidate": {"path": _rel(cand), "sha256": _sha(cand)},
               "export": {"record": _rel(E / "u0_export.json"), "fbx_sha256": _sha(fbx),
                          "textures_all_present_and_identical": ex["textures"]["all_present_and_identical"],
                          "triangles": ex["round_trip"].get("total_triangles")},
               "unity": {"imported_fbx_sha256": _sha(fbx),
                         "assemble_report": {"path": _rel(U / "assemble-report.json"),
                                             "sha256": _sha(U / "assemble-report.json")},
                         "motion_probe_report": {"path": _rel(U / "motion-probe-report.json"),
                                                 "sha256": _sha(U / "motion-probe-report.json")}},
               "execution": {"completed": all(s["returncode"] == 0 for s in ch.steps
                                              if s["step"] not in ("motion_probe", "digit_deform", "arm_board",
                                                                   "character_board", "rigpose_facts",
                                                                   "certify_motion"))
                             and acceptance.get("execution") == "COMPLETED",
                             "steps_nonzero": [s["step"] for s in ch.steps if s["returncode"] != 0]},
               # THREE VERDICTS, KEPT APART. The probe's acceptance and the
               # deformation instruments' findings live under `acceptance`;
               # the motion contract's certificate is its own key. A green
               # probe is not a certificate and a certificate is not a probe.
               "acceptance": {"motion_probe": acceptance.get("acceptance"),
                              "motion_probe_failures": acceptance.get("failures"),
                              "deformation": ("SKIPPED (--skip-blender-qa: a Unity diagnostic run)"
                                              if a.skip_blender_qa else
                                              "REJECTED" if deformation else "ACCEPTED"),
                              "deformation_failures": deformation},
               "motion_certificate": motion_certificate,
               "achieved_angles": achieved_summary,
               "runtime_helpers": runtime_helpers,
               "mechanics_oracle": mechanics_oracle,
               "reused_from": a.reuse and _rel(Path(a.reuse)),
               # what the Avatar was BUILT against, joined to what was asked
               # for (record != live): the report's block, not the flag
               "humanoid_reference": _humanoid_reference_check(U / "assemble-report.json", m),
               "helpers": {"declared_from": helpers_from, "declared": len(helpers),
                           "applied": (json.loads((U / "assemble-report.json").read_text(encoding="utf-8"))
                                       .get("helper_constraints"))},
               # where the reference roll and twist windows came from: a record
               # bound to this candidate, or explicit experiment flags
               "arm_calibration": arm["provenance"],
               "humanoid_twist": {"requested": twist or "Unity default (absent)",
                                  "applied": (json.loads((U / "assemble-report.json").read_text(encoding="utf-8"))
                                              .get("humanoid") or {}).get("humanoid_twist")},
               "parity_links": {k: v.get("status") for k, v in links["links"].items()},
               "arm_bind_worst_mm": bind.get("worst_bone_position_delta_mm"),
               "arm_child_order_problems": order.get("problems"),
               "steps": ch.steps,
               "approves": "nothing -- appearance is Gary's; a headset test needs af-avatar human-test first"}
    (out / "verify.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("certified_candidate", "export", "execution", "acceptance",
                                              "motion_certificate", "parity_links", "arm_bind_worst_mm",
                                              "arm_child_order_problems")},
                     indent=1))
    for line in verdict_lines(summary):
        print(line)
    print(mechanics_oracle_line(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
