"""Per-rig ARM CALIBRATION of the Humanoid reference, driven from the rig's own
Unity round trip (factory/limbs/calibration.py). It PLANS verify runs and
INGESTS finished ones; it never launches Unity -- the Lead runs each verify.

    python -m tools.af.calibrate_arms start  <mechanics-run> --reference MODE \\
        --upper-arm-twist U --lower-arm-twist L [--tolerance-deg 0.05] \\
        [--window-tolerance-deg 0.1] [--first-step-deg 20] [--max-probes 12]
    python -m tools.af.calibrate_arms plan   <mechanics-run> --reference MODE
    python -m tools.af.calibrate_arms ingest <mechanics-run> --reference MODE <verify-dir>

`<mechanics-run>` is the CERTIFIED run whose `result.json` names the
candidate (the same directory `lord_z_replay_verify` takes). Everything
lives under `<mechanics-run>/../calibration/<candidate sha8>/<reference>/`:

  session.json            the binding (candidate sha256, reference, twist
                          distribution) and the DECLARED tolerances; written once
  probes/NNN-<run>.json   one per ingested verify run, never rewritten: the
                          settings Unity APPLIED (its assemble report), the four
                          round-trip residuals, the bind twist muscles and the
                          windows they were read with, and the sha256 of every
                          input file (joined to verify.json's own digests)
  calibration.json        af-arm-calibration/1, written ONCE when a probe
                          converges; `lord_z_replay_verify --calibration` applies
                          it and refuses it for any other candidate or reference

`plan` prints the next verify command, or -- once converged -- writes
calibration.json and prints the final verify command. Exit: 0 ok, 1 refused,
2 usage or unreadable input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.limbs import calibration as C  # noqa: E402

CODE_PATHS = ("factory/limbs/calibration.py", "tools/af/calibrate_arms.py")
VERIFY_FILES = {"verify": "verify.json",
                "assemble_report": "unity-parity/assemble-report.json",
                "motion_probe_report": "unity-parity/motion-probe-report.json",
                "edit_dump": "unity-parity/motion-probe-report-pose-transforms.json",
                "play_dump": "unity-parity/play-probe-report-pose-transforms.json"}
OPTIONAL = ("play_dump",)


class Refused(SystemExit):
    pass


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _show(p) -> str:
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _write_once(path: Path, doc: dict):
    if path.exists():
        raise Refused("%s exists; calibration evidence is never rewritten" % _show(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(doc, indent=1) + "\n")


def certified_candidate(mechanics_run) -> dict:
    """The candidate a PASSED mechanics run certified, re-hashed."""
    H = Path(mechanics_run).resolve()
    result = json.loads((H / "result.json").read_text(encoding="utf-8"))
    post = (result.get("source_postflight") or {}).get("verdict")
    if result.get("halted") or post != "PASS":
        raise Refused("%s is not a PASSED run (halted %r, postflight %r)" % (_show(H), result.get("halted"), post))
    cand = result.get("candidate") or {}
    path = Path(cand["path"])
    path = path if path.is_absolute() else REPO_ROOT / path
    sha = _sha(path.read_bytes())
    if sha != cand.get("sha256"):
        raise Refused("%s is not the candidate the run certified" % _show(path))
    return {"sha256": sha, "path": _show(path), "mechanics_run": _show(H)}


def calibration_dir(mechanics_run, candidate_sha256, reference, root=None) -> Path:
    base = Path(root) if root else Path(mechanics_run).resolve().parent / "calibration"
    return base / candidate_sha256[:8] / reference


def load_state(d: Path):
    s = d / "session.json"
    if not s.is_file():
        raise Refused("no calibration session at %s (run `start` first)" % _show(d))
    session = json.loads(s.read_text(encoding="utf-8"))
    probes = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((d / "probes").glob("*.json"))]
    # records are evidence: the state is re-derived from them, and each is re-checked in order
    checked = []
    for p in probes:
        checked = C.add_probe(session, checked, p)
    return session, checked


def read_verify_dir(verify_dir) -> tuple:
    """(docs, inputs): the run's evidence, its file digests joined to the
    digests verify.json recorded when it wrote them."""
    V = Path(verify_dir).resolve()
    docs, inputs = {}, {}
    for key, rel in VERIFY_FILES.items():
        f = V / rel
        if not f.is_file():
            if key in OPTIONAL:
                docs[key] = None
                continue
            raise Refused("%s has no %s" % (_show(V), rel))
        raw = f.read_bytes()
        docs[key] = json.loads(raw.decode("utf-8"))
        inputs[key] = {"path": _show(f), "sha256": _sha(raw)}
    unity = (docs["verify"].get("unity") or {})
    for key in ("assemble_report", "motion_probe_report"):
        want = (unity.get(key) or {}).get("sha256")
        if want != inputs[key]["sha256"]:
            raise Refused("%s: %s hashes %s but verify.json recorded %s -- not the evidence that run wrote"
                          % (_show(V), VERIFY_FILES[key], inputs[key]["sha256"][:12], str(want)[:12]))
    return docs, inputs


def ingest(d: Path, verify_dir) -> dict:
    session, probes = load_state(d)
    docs, inputs = read_verify_dir(verify_dir)
    probe = C.probe_from_evidence(run=Path(verify_dir).resolve().name, verify=docs["verify"],
                                  assemble_report=docs["assemble_report"], probe_report=docs["motion_probe_report"],
                                  edit_dump=docs["edit_dump"], play_dump=docs["play_dump"], inputs=inputs)
    probe["verify_dir"] = _show(verify_dir)
    C.add_probe(session, probes, probe)
    _write_once(d / "probes" / ("%03d-%s.json" % (len(probes) + 1, probe["run"])), probe)
    return probe


def _fmt(v) -> str:
    return ("%.4f" % v).rstrip("0").rstrip(".") if v != int(v) else str(int(v))


def verify_command(mechanics_run, session, nxt, reuse=None) -> list:
    """The exact probe invocation (a Unity diagnostic run: Blender QA skipped)."""
    r, w = nxt["roll_deg"], nxt["window_shift_deg"]
    cmd = ["python", "-m", "tools.af.lord_z_replay_verify", _show(mechanics_run),
           "--humanoid-reference", session["reference_mode"],
           "--upper-arm-twist", _fmt(session["humanoid_twist"]["upper_arm"]),
           "--lower-arm-twist", _fmt(session["humanoid_twist"]["lower_arm"])]
    rolls = [r["upper_arm"]["Left"], r["upper_arm"]["Right"], r["forearm"]["Left"], r["forearm"]["Right"]]
    if any(abs(x) > 0.0 for x in rolls):
        cmd += ["--reference-roll", ",".join(_fmt(x) for x in rolls)]
    shifts = [w.get(b, 0.0) for b in ("LeftUpperArm", "LeftLowerArm", "RightUpperArm", "RightLowerArm")]
    if any(abs(x) > 0.0 for x in shifts):
        cmd += ["--twist-window-shift", ",".join(_fmt(x) for x in shifts)]
    cmd += ["--skip-blender-qa"]
    if reuse:
        cmd += ["--reuse", reuse]
    return cmd


def code_identity() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(REPO_ROOT)] + list(args), capture_output=True, text=True,
                                  timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"commit": git("rev-parse", "HEAD"), "paths": list(CODE_PATHS),
            "dirty": bool(git("status", "--porcelain", "--", *CODE_PATHS))}


def finalize(d: Path, session, probes, planned, candidate) -> dict:
    """Write calibration.json once; an existing one must be the same solution."""
    path = d / "calibration.json"
    doc = C.calibration_record(session, probes, planned, candidate=candidate, code=code_identity())
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        same = (old.get("solution") == doc["solution"]
                and (old.get("convergence") or {}).get("certifying_probe") == planned["certifying_probe"]
                and old.get("record_sha256") == C.record_digest(old))
        if not same:
            raise Refused("%s exists with a different solution; calibration evidence is never rewritten" % _show(path))
        return old
    _write_once(path, doc)
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="calibrate_arms", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("start", "plan", "ingest"):
        p = sub.add_parser(name)
        p.add_argument("mechanics_run")
        p.add_argument("--reference", required=True)
        p.add_argument("--calibration-root", help="override <mechanics-run>/../calibration (tests)")
        if name == "start":
            p.add_argument("--upper-arm-twist", type=float, required=True)
            p.add_argument("--lower-arm-twist", type=float, required=True)
            p.add_argument("--tolerance-deg", type=float, default=C.DEFAULT_TOLERANCE_DEG)
            p.add_argument("--window-tolerance-deg", type=float, default=C.DEFAULT_WINDOW_TOLERANCE_DEG)
            p.add_argument("--first-step-deg", type=float, default=C.DEFAULT_FIRST_STEP_DEG)
            p.add_argument("--max-probes", type=int, default=C.DEFAULT_MAX_PROBES)
        if name == "ingest":
            p.add_argument("verify_dir")
    a = ap.parse_args(argv)
    try:
        from factory.avatar import humanoid_reference as HR
        if a.reference not in HR.COMPUTED:
            raise Refused("a reference roll exists only on a computed reference (%s), not %r"
                          % (", ".join(HR.COMPUTED), a.reference))
        cand = certified_candidate(a.mechanics_run)
        d = calibration_dir(a.mechanics_run, cand["sha256"], a.reference, a.calibration_root)
        if a.cmd == "start":
            s = C.new_session(candidate_sha256=cand["sha256"], reference_mode=a.reference,
                              humanoid_twist={"upper_arm": a.upper_arm_twist, "lower_arm": a.lower_arm_twist},
                              tolerance_deg=a.tolerance_deg, window_tolerance_deg=a.window_tolerance_deg,
                              first_step_deg=a.first_step_deg, max_probes=a.max_probes)
            s["candidate"] = cand
            _write_once(d / "session.json", s)
            print(json.dumps({"session": _show(d / "session.json"), "declared": s["declared"]}, indent=1))
            return 0
        if a.cmd == "ingest":
            probe = ingest(d, a.verify_dir)
            print(json.dumps({"ingested": probe["run"], "settings": probe["settings"],
                              "residuals_deg": probe["residuals_deg"], "bind_angle_deg": probe["bind_angle_deg"]},
                             indent=1))
            return 0
        session, probes = load_state(d)
        planned = C.plan(session, probes)
        if planned["status"] == "CONVERGED":
            rec = finalize(d, session, probes, planned, cand)
            print(json.dumps({"status": "CONVERGED", "record": _show(d / "calibration.json"),
                              "settings": rec["settings"], "convergence": rec["convergence"]}, indent=1))
            print("\nFINAL VERIFY (applies the record; refuses any other candidate or reference):")
            print(" ".join(["python", "-m", "tools.af.lord_z_replay_verify", _show(a.mechanics_run),
                            "--calibration", _show(d / "calibration.json")]))
            return 0
        reuse = probes[-1].get("verify_dir") if probes else None
        cmd = verify_command(a.mechanics_run, session, planned["next"], reuse)
        print(json.dumps(planned, indent=1))
        print("\nNEXT PROBE (%s): run, then ingest the verify directory it creates:" % planned["phase"])
        print(" ".join(cmd))
        print("python -m tools.af.calibrate_arms ingest %s --reference %s <the new verify-%s-<run> directory>"
              % (_show(a.mechanics_run), a.reference, cand["sha256"][:8]))
        return 0
    except C.CalibrationError as e:
        print("calibrate_arms: REFUSED %s" % e, file=sys.stderr)
        return 1
    except Refused as e:
        print("calibrate_arms: REFUSED %s" % e.code, file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as e:
        print("calibrate_arms: %s: %s" % (type(e).__name__, e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
