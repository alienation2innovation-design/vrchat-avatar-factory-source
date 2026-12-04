"""Calculate a pose measurement from a pose snapshot, OUTSIDE the application (hang review 2026-11-18).

    python -m tools.diag_measure pose|hands --snapshot <snapshot.npz> --out <result.json> [--require-session <id>]

The snapshot (factory/avatar/pose_snapshot.py) was written by the session step while the application was in the pose; this command reads only that file.  The result
names the snapshot it was calculated from (path, sha256, pose signature, session, request) and carries the snapshot's candidate binding, so a result can always be
traced to the exact pose and candidate, and a pose set later cannot enter it.

A result is written only when the whole calculation finished: it is built in a temporary file of its own and published without replacing anything
(factory/avatar/publish_once.py); a result that exists, also one that appears during the calculation, is left as it is (status 31), and any failure leaves no result file.  Exit status: 0 written; 30 the snapshot is missing, incomplete or not a snapshot; 31 the result file already exists; 32 the calculation
failed; 33 the snapshot belongs to another session than --require-session names."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

BAD_SNAPSHOT, RESULT_EXISTS, FAILED, OTHER_SESSION = 30, 31, 32, 33
KINDS = ("pose", "hands")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def measure(kind, snapshot, out, require_session=None, say=print) -> int:
    from factory.avatar import pose_snapshot as PS
    from factory.qa import pose_measure as PM
    snapshot, out = Path(snapshot), Path(out)
    if out.exists():
        say("REFUSED: %s exists; a result is written once and an earlier result is never replaced" % out)
        return RESULT_EXISTS
    if not snapshot.is_file():
        say("REFUSED: no snapshot %s" % snapshot)
        return BAD_SNAPSHOT
    sha = _sha(snapshot)
    try:
        arrays, meta = PS.load_snapshot(snapshot)
    except ValueError as exc:
        say("REFUSED: %s" % exc)
        return BAD_SNAPSHOT
    if not meta.get("session"):
        say("REFUSED: the snapshot names no session")
        return BAD_SNAPSHOT
    if require_session is not None and meta.get("session") != require_session:
        say("REFUSED: the snapshot was taken in session %s, not in %s" % (str(meta.get("session"))[:12], str(require_session)[:12]))
        return OTHER_SESSION
    t = time.perf_counter()
    try:
        res = PM.measure_pose(arrays) if kind == "pose" else PM.measure_hands(arrays)
    except Exception:  # noqa: BLE001 - a failed calculation writes nothing
        say("FAILED: the calculation raised\n" + traceback.format_exc()[-1500:])
        return FAILED
    binding = meta.get("candidate_binding") or {}
    motion = binding.get("motion_state")
    doc = {"schema": res.pop("schema"), "label": meta.get("label"), "pose": meta.get("pose"),
           "candidate_binding": {k: binding.get(k) for k in ("version", "candidate_sha256", "dependency_digest")},
           "in_session_body_equals_the_saved_file (rest coordinates hash against its read-back)": binding.get("rest_coordinates_equal_the_saved_file"),
           "in_session_motion_state_equals_the_saved_file (weights by group name, shape keys, rest bones; against the saved file's arrays)": motion,
           "original": meta.get("original"),
           "snapshot": {"file": snapshot.name, "sha256": sha, "pose_signature": meta.get("pose_signature"), "session": meta.get("session"), "request": meta.get("request"),
                        "created_utc": meta.get("created_utc"), "kind": meta.get("kind"), "seconds_in_the_application": meta.get("seconds_in_the_application")},
           "calculated": {"outside_the_application_by": "tools/diag_measure.py + factory/qa/pose_measure.py", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.perf_counter() - t, 3)}}
    doc.update(res)
    from factory.avatar import publish_once as PO
    try:
        with PO.staged(out) as tmp:                                      # a temporary file of this call's own; published without replacing anything
            tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    except PO.DestinationExists:
        say("REFUSED: %s appeared while the measurement was being calculated; it was left unchanged and this result was not published" % out)
        return RESULT_EXISTS
    except Exception as exc:  # noqa: BLE001
        say("FAILED: the result could not be written (%s: %s)" % (type(exc).__name__, str(exc)[:200]))
        return FAILED
    say("%s measured from %s (%s...) in %.2f s -> %s" % (kind, snapshot.name, sha[:12], doc["calculated"]["seconds"], out.name))
    return 0


def result_problems(out, snapshot) -> list:
    """why a result file is not a finished measurement of this snapshot (what a batch checks before it lets the next request run)"""
    out, snapshot = Path(out), Path(snapshot)
    try:
        doc = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["the result %s cannot be read" % out.name]
    s = doc.get("snapshot") if isinstance(doc, dict) else None
    if not isinstance(s, dict) or not doc.get("schema") or "figures" not in doc:
        return ["the result %s is not a measurement document" % out.name]
    if not snapshot.is_file() or s.get("sha256") != _sha(snapshot):
        return ["the result %s was not calculated from the bytes of %s" % (out.name, snapshot.name)]
    return []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kind", choices=KINDS)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-session")
    a = ap.parse_args(argv)
    return measure(a.kind, a.snapshot, a.out, a.require_session)


if __name__ == "__main__":
    raise SystemExit(main())
