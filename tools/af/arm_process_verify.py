"""Exact-candidate Unity verification for ANY avatar whose build manifest carries
an `arm_mechanics` process record (docs/ARM-MECHANICS-PROCESS.md, step 7-8).

    python -m tools.af.arm_process_verify manifests/<avatar>.json \\
        [--digit-rig <digit_rig.json>] [--timeout S] [--skip-blender-qa]

It never re-exports and never edits the manifest: the candidate is the one the
manifest names (`avatar.blend_source`) and the process record already proved.
Steps: the arm-process gate; Blender instruments on that exact blend (arm
deformation board, digit deformation when a digit rig is supplied); Unity
`check-manifest` / `assemble` / `motion-probe` (`play-probe` only when the
manifest declares helper constraints -- an older twist experiment is never
introduced here); the evidence copies, parity chain, FBX bind, arm bind and
child order; the rest-pose facts and `certify-motion --candidate`.

THREE VERDICTS, KEPT APART, each from its own source: probe acceptance,
deformation verification and the motion certificate. Nothing here relaxes a
gate: an UNMEASURED instrument is reported NOT_MEASURED, never PASS. It
approves nothing -- appearance is Gary's and a headset test needs
`af-avatar human-test` first.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.af import verify_common as V  # noqa: E402  (Chain, sha, deformation reader, certificate summary: avatar-neutral)
from tools.af import verify_profile as P  # noqa: E402  (per-avatar mappings + provenance guard)

WORK = REPO_ROOT / "builds" / "_work"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest")
    ap.add_argument("--digit-rig", help="digit_rig.json for the digit deformation instrument (absent: it is "
                                        "reported NOT_MEASURED, never passed)")
    ap.add_argument("--timeout", type=int, default=5400)
    ap.add_argument("--skip-blender-qa", action="store_true")
    ap.add_argument("--out-root", default=None, help="parent of the run directory (default builds/_work/arm-verify)")
    a = ap.parse_args(argv)

    mpath = Path(a.manifest).resolve()
    m = json.loads(mpath.read_text(encoding="utf-8"))
    lineage = m["avatar"]["id"]
    from factory.limbs import armprocess
    # foreign evidence / inherited approval / unbound candidate are refused BEFORE any launch
    try:
        prov = P.check_provenance(REPO_ROOT, m)
        profile = P.resolve_profile(REPO_ROOT, m, prov["process"])
    except (P.ProvenanceError, armprocess.ArmProcessError) as exc:
        raise SystemExit("PROVENANCE REFUSED: %s" % exc)
    gate = armprocess.require_arm_process(REPO_ROOT, m, verb="assemble")
    if gate is None:
        raise SystemExit("%s is not a humanoid manifest with an arm-mechanics record" % mpath.name)
    cand = REPO_ROOT / m["avatar"]["blend_source"]
    fbx = REPO_ROOT / m["source_assets"]["fbx"]
    cand_sha = V._sha(cand)
    if cand_sha != gate["export_source_sha256"]:
        raise SystemExit("manifest blend_source no longer hashes as the gate verified")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    root = Path(a.out_root).resolve() if a.out_root else WORK / "arm-verify"
    out = root / ("%s-%s-%s" % (lineage, cand_sha[:8], run_id))
    if out.exists():
        raise SystemExit("%s exists: run directories are immutable" % out)
    out.mkdir(parents=True)
    ch = V.Chain(out, a.timeout)
    py = sys.executable
    digit = profile["digit_deform"]
    digit_label = (digit or {}).get("instrument") or "digit_deform"

    # 1. Blender instruments on the EXACT candidate
    if not a.skip_blender_qa:
        if a.digit_rig and digit:
            O = out / "digit-deform"
            ch.run("digit_deform", [py] + digit["stage_launcher"] +
                   ["--out", str(O), "--source-path", str(cand),
                                            digit["script"], "--", "--blend", str(cand),
                                            "--rig", str(Path(a.digit_rig).resolve()), "--out", str(O)],
                   required=False)
        O = out / "arm-board"
        ch.run("arm_board", [py] + profile["arm_board"]["runner"] +
                            ["--quiet", "--source", str(cand), "--",
                             "--blend", str(cand), "--out", str(O), "--poses", profile["arm_board"]["poses"],
                             "--views", "front,elbow,full", "--passes", "clay,heat,textured", "--res", "900",
                             "--label", "arm-process-" + cand_sha[:8]]
                            + (["--garment-prefix", profile["arm_board"]["garment_prefix"]]
                               if profile["arm_board"].get("garment_prefix") else []), required=False)

    # 2. isolated Unity, from the manifest as committed evidence
    cli = [py, "-m", "factory.cli", "avatar"]
    ch.run("check_manifest", cli + ["check-manifest", lineage])
    ch.run("assemble", cli + ["assemble", lineage, "--timeout", str(a.timeout)])
    ch.run("motion_probe", cli + ["motion-probe", lineage, "--timeout", str(a.timeout)], required=False)
    helpers = (m.get("rig") or {}).get("helper_constraints") or []
    if helpers:
        ch.run("play_probe", cli + ["play-probe", lineage, "--timeout", str(a.timeout)], required=False)
    A = REPO_ROOT / "builds" / "_avatar" / lineage
    try:
        ident = prov["identity"]
        P.check_evidence_dir(A, lineage, cand_sha, identity=ident)
        P.check_evidence_dir(out, lineage, cand_sha, must_name_sha=True, identity=ident)
    except P.ProvenanceError as exc:
        raise SystemExit("PROVENANCE REFUSED: %s" % exc)
    if not (A / "motion-probe-acceptance.json").is_file():
        raise SystemExit("the motion probe produced no acceptance record (see %s)" % ch.steps[-1]["log"])
    assemble = json.loads((A / "assemble-report.json").read_text(encoding="utf-8"))
    imported = {k: v for k, v in assemble["import"]["digests"].items() if k.endswith(".fbx")}
    if list(imported.values()) != [V._sha(fbx)]:
        raise SystemExit("Unity imported %s, not the manifest's FBX %s" % (imported, V._sha(fbx)))

    # 3. evidence for THIS candidate, copied beside its verdicts
    U = out / "unity-parity"
    U.mkdir()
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
    prefab = REPO_ROOT / m["unity"]["project"] / m["unity"]["prefab"]
    order = armchildorder.measure(prefab)
    (U / "arm-child-order.json").write_text(json.dumps(order, indent=1) + "\n", encoding="utf-8")

    # 4. the Motion Certificate from what Unity measured on THIS import
    facts_rc = ch.run("rigpose_facts", [py, "-m", "factory.motion.rigpose_facts", "write",
                                        "--assemble-report", str(U / "assemble-report.json"),
                                        "--export-sha", V._sha(fbx), "--candidate-sha", cand_sha,
                                        "--avatar", lineage, "--lineage", lineage,
                                        "--manifest", str(mpath)], required=False)
    facts_step = {"exit": facts_rc,
                  "result": V._first_json_object((out / "_logs" / "rigpose_facts.log").read_text(encoding="utf-8"))}
    try:   # every record certify-motion will read must name THIS candidate and lineage as its subject
        certificate_evidence = P.certificate_evidence(REPO_ROOT, m, cand_sha, prov["identity"])
    except P.ProvenanceError as exc:
        raise SystemExit("PROVENANCE REFUSED: %s" % exc)
    cert_rc = ch.run("certify_motion", cli + ["certify-motion", lineage, "--candidate", str(cand), "--json"],
                     required=False)
    certificate = V.motion_certificate_summary(
        cert_rc, (out / "_logs" / "certify_motion.log").read_text(encoding="utf-8"), facts_step=facts_step)

    achieved = {"status": "UNMEASURED: no pose-transforms dump"}
    pt = U / "motion-probe-report-pose-transforms.json"
    if pt.is_file():
        from factory.motion import achieved as ACH
        doc = json.loads(pt.read_text(encoding="utf-8"))
        try:
            (U / "achieved-angles.json").write_text(json.dumps(ACH.achieved(doc), indent=1) + "\n", encoding="utf-8")
            lr = ACH.label_report(doc)
            (U / "achieved-label-check.json").write_text(json.dumps(lr, indent=1) + "\n", encoding="utf-8")
            achieved = {"status": "MEASURED", "mislabelled": lr["mislabelled"], "tolerance_deg": lr["tolerance_deg"],
                        "record": V._rel(U / "achieved-angles.json")}
        except ACH.AchievedError as e:
            achieved = {"status": "UNMEASURED: %s" % e}

    # FOURTH VERDICT: Unity's elbow against the AUTHORED hinge bound in the process record
    # (UNBOUND for a legacy record; Unity's own axis is never substituted for it)
    hinge = {"status": "UNMEASURED: no pose-transforms dump"}
    if pt.is_file():
        from factory.limbs import armprocess as AP
        try:
            h = AP.hinge_acceptance(REPO_ROOT, m, json.loads(pt.read_text(encoding="utf-8")))
            hinge = {"status": h["status"], "why": h.get("why"), "hinge_sha256": h.get("hinge_sha256"),
                     "verdict": h.get("verdict")}
            (U / "hinge-acceptance.json").write_text(json.dumps(h.get("verdict") or hinge, indent=1, default=str) + "\n",
                                                     encoding="utf-8")
        except Exception as e:  # a scoring failure is UNMEASURED, never a pass
            hinge = {"status": "UNMEASURED: %s: %s" % (type(e).__name__, e)}

    deformation = V.deformation_failures(out, digit_instrument=digit_label) if not a.skip_blender_qa else []
    if not a.skip_blender_qa and not (a.digit_rig and digit):
        deformation = [r for r in deformation if not (r["instrument"] == digit_label and r["failure"] == "NOT_MEASURED")]
        why = ("no --digit-rig supplied" if not a.digit_rig else
               "the avatar's arm_mechanics record declares no digit instrument (verification.digit_deform)")
        deformation.append({"instrument": digit_label, "failure": "NOT_MEASURED", "facts": {"why": why}})
    bind = json.loads((U / "arm-unity-bind.json").read_text(encoding="utf-8"))
    summary = {"schema": "af-arm-process-verify/1", "manifest": V._rel(mpath), "avatar": lineage,
               "arm_process": gate, "verification_profile": profile,
               "candidate": {"path": V._rel(cand), "sha256": cand_sha},
               "export": {"fbx": V._rel(fbx), "fbx_sha256": V._sha(fbx)},
               "unity": {"imported_fbx_sha256": V._sha(fbx),
                         "assemble_report": {"path": V._rel(U / "assemble-report.json"),
                                             "sha256": V._sha(U / "assemble-report.json")}},
               "execution": {"completed": all(s["returncode"] == 0 for s in ch.steps
                                              if s["step"] not in ("motion_probe", "digit_deform", "arm_board",
                                                                   "rigpose_facts", "certify_motion", "play_probe"))
                             and acceptance.get("execution") == "COMPLETED",
                             "steps_nonzero": [s["step"] for s in ch.steps if s["returncode"] != 0]},
               "acceptance": {"motion_probe": acceptance.get("acceptance"),
                              "motion_probe_failures": acceptance.get("failures"),
                              "deformation": ("SKIPPED (--skip-blender-qa)" if a.skip_blender_qa else
                                              "REJECTED" if deformation else "ACCEPTED"),
                              "deformation_failures": deformation},
               "motion_certificate": certificate,
               "certificate_evidence_sources": certificate_evidence,
               "achieved_angles": achieved,
               "hinge_acceptance": hinge,
               "humanoid_reference": V._humanoid_reference_check(U / "assemble-report.json", m),
               "helpers_declared": len(helpers),
               "parity_links": {k: v.get("status") for k, v in links["links"].items()},
               "arm_bind_worst_mm": bind.get("worst_bone_position_delta_mm"),
               "arm_child_order_problems": order.get("problems"),
               "steps": ch.steps,
               "approves": "nothing -- appearance is Gary's; a headset test needs af-avatar human-test first"}
    (out / "verify.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for line in V.verdict_lines(summary):
        print(line)
    print("evidence:", V._rel(out / "verify.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
