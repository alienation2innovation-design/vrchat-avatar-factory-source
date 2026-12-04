"""Avatar-neutral verification helpers shared by the Lord Z replay verifier
(`tools.af.lord_z_replay_verify`) and the per-avatar arm-process driver
(`tools.af.arm_process_verify`).

Nothing here names an avatar. Instrument names that differ per avatar are
parameters. `lord_z_replay_verify` re-exports every public name unchanged.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(p) -> str:
    return Path(p).resolve().relative_to(REPO_ROOT).as_posix()


class Chain:
    def __init__(self, out: Path, timeout: int):
        self.out, self.timeout = out, timeout
        self.steps = []

    def run(self, name, argv, env=None, required=True):
        log = self.out / "_logs" / (name + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with log.open("w", encoding="utf-8") as fh:
            rc = subprocess.run(argv, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                timeout=self.timeout, env=env).returncode
        self.steps.append({"step": name, "argv": argv, "returncode": rc, "required": required,
                           "seconds": round(time.time() - t0, 1), "log": _rel(log)})
        print("%-22s exit %d" % (name, rc), flush=True)
        if required and rc != 0:
            raise SystemExit("%s exited %d (see %s)" % (name, rc, _rel(log)))
        return rc



def _humanoid_reference_check(report_path: Path, manifest: dict) -> dict:
    from factory.avatar import humanoid_reference as HR
    return HR.check(json.loads(Path(report_path).read_text(encoding="utf-8")), manifest)


#: Hard deformation defects: a flipped face, a self-intersection or a torn
#: edge is wrong at any count. Strain and girth failures are the digit
#: instrument's own verdicts (`happened`), never re-thresholded here.
HARD_ARM_KEYS = ("flipped_faces", "self_intersecting_pairs", "torn_edges")

#: WHAT THE NUMBERS ARE (Codex 2026-09-27). The digit instrument's
#: "deepest_crossing_mm" / "depth_floor_mm" are LENGTHS of intersection
#: segments, not penetration depths; the arm board's "torn_edges" are edges
#: stretched past TEAR_RATIO (3.0 x rest) -- under skinning the mesh keeps its
#: connectivity and no edge can open. The summary carries them under names
#: that say so; the raw instrument keys are kept beside them.
RELABEL = {"deepest_crossing_mm": "longest_intersection_segment_mm",
           "depth_floor_mm": "intersection_segment_floor_mm",
           "torn_edges": "edges_stretched_over_3x_rest"}
LABEL_NOTES = {
    "longest_intersection_segment_mm": "a LENGTH of the curve where two surfaces cross, not a penetration depth",
    "edges_stretched_over_3x_rest": "a stretch threshold (edge length > 3.0 x rest); not a mesh opening -- "
                                    "skinning keeps connectivity, so no edge can open",
}


def _relabel(facts):
    out = {}
    for k, v in facts.items():
        out[RELABEL.get(k, k)] = v
    notes = {k: LABEL_NOTES[k] for k in out if k in LABEL_NOTES}
    if notes:
        out["labels"] = notes
    return out


def deformation_failures(out: Path, digit_instrument: str = "digit_deform") -> list:
    """Every deformation failure the two Blender instruments measured, as rows.

    `digit_instrument` is the label the avatar's digit instrument reports under."""
    rows = []
    deform = out / "digit-deform" / "deform.json"
    summary = None
    doc = None
    if deform.is_file():
        try:
            doc = json.loads(deform.read_text(encoding="utf-8"))
            summary = doc.get("summary") if isinstance(doc, dict) else None
        except (ValueError, UnicodeDecodeError):
            summary = None
        # an empty or malformed report measured NOTHING, which is not a pass
        if not isinstance(summary, dict) or not summary or                 any(not isinstance(f, dict) or "happened" not in f for f in summary.values()):
            rows.append({"instrument": digit_instrument, "failure": "MALFORMED",
                         "facts": {"why": "deform.json has no usable summary: every entry must be an object "
                                          "with a 'happened' verdict"}})
            summary = {}
        for name, fact in summary.items():
            if isinstance(fact, dict) and fact.get("happened"):
                row = {"instrument": digit_instrument, "failure": name,
                       "at": fact.get("at"),
                       "facts": _relabel({k: v for k, v in fact.items() if k not in ("happened", "at", "note")})}
                rows.append(row)
        # THE SUMMARY NAMES ONE SIDE. Its clipping row carries the side with the
        # longest segment, so a defect both hands share read as "new on the
        # Left" (e98e90a6: Left 7 / Right 11 over the floor, both Middle/palm).
        # Every pose and side over the floor gets its own row.
        for pose, entry in ((doc.get("poses") if isinstance(doc, dict) else None) or {}).items():
            for side, facts in ((entry or {}).get("sides") or {}).items():
                c = (facts or {}).get("clipping") or {}
                if (c.get("over_depth_floor") or 0) > 0:
                    rows.append({"instrument": digit_instrument, "failure": "clipping_by_side",
                                 "at": "%s %s" % (pose, side),
                                 "facts": _relabel({"pairs_over_floor": c.get("over_depth_floor"),
                                                    "deepest_crossing_mm": c.get("max_depth_mm"),
                                                    "region_pairs": c.get("region_pairs")})})
    else:
        rows.append({"instrument": digit_instrument, "failure": "NOT_MEASURED"})
    board = out / "arm-board" / "arm-deformation.json"
    poses_doc = None
    if board.is_file():
        try:
            poses_doc = json.loads(board.read_text(encoding="utf-8")).get("poses")
        except (ValueError, UnicodeDecodeError, AttributeError):
            poses_doc = None
        if not isinstance(poses_doc, dict) or "neutral" not in poses_doc or len(poses_doc) < 2:
            rows.append({"instrument": "arm_deformation_board", "failure": "MALFORMED",
                         "facts": {"why": "arm-deformation.json has no usable poses (a neutral baseline and at "
                                          "least one posed entry are required)"}})
            poses_doc = None
    if poses_doc is not None:
        # The board counts hard defects in EVERY pose, neutral included, and
        # the neutral counts are already non-zero on this body (rest-state
        # layer crossings). A deformation failure is an INCREASE over the
        # same side's neutral; the neutral itself is reported as its own row.
        poses = poses_doc
        neutral = {side: ((f or {}).get("hard") or {})
                   for side, f in ((poses.get("neutral") or {}).get("sides") or {}).items()}
        for side, hard in neutral.items():
            base = {k: hard[k] for k in HARD_ARM_KEYS if (hard.get(k) or 0) > 0}
            if base:
                rows.append({"instrument": "arm_deformation_board", "failure": "rest_state_defects",
                             "at": "neutral %s" % side, "facts": _relabel(base)})
        for pose, entry in poses.items():
            if pose == "neutral":
                continue
            for side, facts in (entry.get("sides") or {}).items():
                hard = (facts or {}).get("hard") or {}
                base = neutral.get(side) or {}
                bad = {k: {"count": hard[k], "neutral": base.get(k, 0),
                           "added": hard[k] - (base.get(k) or 0)}
                       for k in HARD_ARM_KEYS if (hard.get(k) or 0) > (base.get(k) or 0)}
                if bad:
                    rows.append({"instrument": "arm_deformation_board", "failure": "hard_defects_added_by_pose",
                                 "at": "%s %s" % (pose, side), "facts": _relabel(bad),
                                 "lower_p01": ((facts or {}).get("lower") or {}).get("p01")})
    elif not board.is_file():
        rows.append({"instrument": "arm_deformation_board", "failure": "NOT_MEASURED"})
    return rows


#: `motion_certificate.status` values. Only CERTIFIED means the contract is
#: satisfied; every other value is a distinct way of NOT being certified.
CERTIFIED, REFUSED, BLOCKED, UNREADABLE, NOT_ATTEMPTED = (
    "CERTIFIED", "REFUSED", "BLOCKED", "UNREADABLE", "NOT_ATTEMPTED")


def _first_json_object(text: str):
    """The JSON document a `--json` CLI printed, tolerating stray lines
    around it. None when there is no parseable object."""
    start = text.find("{")
    while start >= 0:
        try:
            return json.loads(text[start:])
        except ValueError:
            pass
        start = text.find("{", start + 1)
    return None


def motion_certificate_summary(rc, log_text, facts_step=None, record=None) -> dict:
    """The `certify-motion --candidate --json` outcome, as a status the
    summary can carry beside (never inside) the probe acceptance.

    `rc` is the CLI's real exit code, `log_text` what it printed. The
    certificate's own `satisfied` is the only thing that says CERTIFIED;
    an exit code of 0 with no readable certificate is UNREADABLE, and a
    step that never ran is NOT_ATTEMPTED. `facts_step` is the
    `rigpose_facts write` result (its exit and JSON) so a reader can see
    which facts were filed before the certificate was asked for.
    """
    out = {"attempted": rc is not None, "exit": rc, "status": NOT_ATTEMPTED,
           "satisfied": False, "refused_on": [], "unmeasured": [], "refusals": [],
           "record": record, "facts_filed": facts_step}
    if rc is None:
        return out
    payload = _first_json_object(log_text or "")
    if not isinstance(payload, dict):
        out["status"] = UNREADABLE
        out["why"] = "certify-motion printed no readable JSON; exit code alone is not a verdict"
        return out
    if payload.get("result") == "BLOCKED" or "satisfied" not in payload:
        out["status"] = BLOCKED
        out["why"] = payload.get("why") or "certify-motion issued nothing and said why in its log"
        if payload.get("problems"):
            out["problems"] = payload["problems"]
        return out
    gates = payload.get("gates") if isinstance(payload.get("gates"), dict) else {}
    out["refused_on"] = sorted(n for n, r in gates.items()
                               if isinstance(r, dict) and r.get("status") == "FAIL")
    out["unmeasured"] = sorted(n for n, r in gates.items()
                               if isinstance(r, dict) and r.get("status") == "UNMEASURED")
    out["required_failed"] = list(payload.get("required_failed") or [])
    out["required_unmeasured"] = list(payload.get("required_unmeasured") or [])
    out["refusals"] = list(payload.get("refusals") or [])
    out["measured"] = {n: gates[n].get("measured") for n in out["refused_on"]
                       if isinstance(gates.get(n), dict)}
    out["certificate_id"] = payload.get("certificate_id")
    stored = payload.get("stored")
    if isinstance(stored, dict) and stored.get("path"):
        out["record"] = stored["path"]
    out["satisfied"] = payload.get("satisfied") is True
    out["status"] = CERTIFIED if out["satisfied"] else REFUSED
    if out["satisfied"] and rc != 0:
        # the record and the exit code disagree; neither is believed
        out["satisfied"], out["status"] = False, UNREADABLE
        out["why"] = "the certificate says satisfied but certify-motion exited %d" % rc
    return out


def verdict_lines(summary: dict) -> list:
    """The three verdicts, one line each, each from its own source only."""
    acc = summary.get("acceptance") or {}
    probe = acc.get("motion_probe")
    probe_n = len(acc.get("motion_probe_failures") or [])
    deform = acc.get("deformation")
    deform_n = len(acc.get("deformation_failures") or [])
    cert = summary.get("motion_certificate") or {}
    status = cert.get("status") or NOT_ATTEMPTED
    if status == CERTIFIED:
        detail = "record %s" % cert.get("record")
    elif status == REFUSED:
        detail = "FAIL %s; UNMEASURED %s" % (cert.get("refused_on") or [], cert.get("unmeasured") or [])
    else:
        detail = cert.get("why") or "not run"
    return ["probe acceptance         : %s (%d failure%s)" % (probe, probe_n, "" if probe_n == 1 else "s"),
            "deformation verification : %s (%d failure%s)" % (deform, deform_n, "" if deform_n == 1 else "s"),
            "motion certificate       : %s -- %s" % (status, detail)]
