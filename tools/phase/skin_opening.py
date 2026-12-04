"""Opening or penetration: the second record beside the skin-through-cloth measurement (2026-11-26).

    python -m tools.phase.skin_opening <candidate work dir>        writes <work>/skin-opening.json from <work>/skin-showthrough.json and its dump

WHY.  tools/phase/skin_showthrough.py counts covered skin that a camera sees and that lies outside the cloth.  It cannot tell skin seen UP AN OPEN TROUSER LEG (the
hem rode up; the skin is where it should be) from skin that came THROUGH the cloth.  Its figure and its FAIL are kept exactly as they are.  This record classifies
the same visible samples (tools/phase/skin_opening_classifier.py, a byte-exact copy of the reviewed experiment: capped tubes, winding number at rest and in the
pose, nearest surface cap or cloth, posed closure re-verified) and `resolve` lets a consumer treat a FAIL of the first record as an opening ONLY when everything
below holds.  Anything missing, stale, malformed or undecided leaves the FAIL standing.

    build(work)                      -> the record (runs the classifier on every required pose; minutes of CPU)
    resolve(legacy_doc, legacy_path, opening_doc) -> ("PASS" | "FAIL", why)     called by the gate only after the first record validated as FAIL on the current files

What a PASS here means: in the Editor's dumped poses, every view's penetration and penetration + undecided are under the unchanged limit.  It is not a statement
about how skin seen through an opening LOOKS, not VRChat IK, and not a visual approval.  Self-intersecting posed cloth is outside the qualification."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

from tools.phase import skin_showthrough as SS

SCHEMA = "af-skin-opening/1"
CLASSIFIER = Path(__file__).with_name("skin_opening_classifier.py")
WHOLE_TOLERANCE_CM2 = 0.5        # the classifier's own whole figure and the first record's figure count the same samples; they differ only by rounding


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def method():
    from tools.phase import skin_opening_classifier as C
    return {"classifier_sha256": _sha(CLASSIFIER), "record_tool_sha256": _sha(__file__), "winding_outside_below": C.LO, "winding_inside_above": C.HI, "cap_cloth_tie_m": C.TIE_M,
            "limit_cm2": SS.LIMIT_CM2, "pixel_m": SS.PIXEL_M, "views": len(SS.views())}


def _dump_hashes(dump, files):
    return {n: (_sha(dump / n) if (dump / n).is_file() else None) for n in files}


def build(work, required=SS.REQUIRED_POSES, run=None):
    """The record, bound to the bytes that were ACTUALLY read (review 2026-11-26: the first version hashed the dump before the minutes-long calculation and the first
    record after it, so a file replaced meanwhile was certified).  The first record is read ONCE and those bytes are what is parsed and hashed; every dump file and
    the method are hashed before the calculation and again after it; any difference is a refusal (ValueError), never a record.  `run`: the classifier (tests)."""
    from tools.phase import skin_opening_classifier as C
    work = Path(work)
    legacy_path = work / "skin-showthrough.json"
    legacy_bytes = legacy_path.read_bytes()
    legacy_sha = hashlib.sha256(legacy_bytes).hexdigest()
    legacy = json.loads(legacy_bytes.decode("utf-8"))
    if legacy.get("schema") != SS.SCHEMA:
        raise ValueError("the skin-through-cloth record is not an %s record" % SS.SCHEMA)
    dump = Path((legacy.get("dump_evidence") or {}).get("dir") or "")
    files = (legacy.get("dump_evidence") or {}).get("files") or {}
    if not dump.is_dir() or not files or any(not isinstance(h, str) for h in files.values()):
        raise ValueError("the skin-through-cloth record names no dump that can be read")
    before = _dump_hashes(dump, files)
    changed = sorted(n for n in files if before[n] != files[n])
    if changed:
        raise ValueError("the dump is not the one the skin-through-cloth record measured: %s" % ", ".join(changed[:6]))
    if C.LIMIT != SS.LIMIT_CM2:
        raise ValueError("the classifier carries another limit than the measurement")
    m_before = method()
    res = (run or C.run)(dump, list(required))
    after = _dump_hashes(dump, files)
    moved = sorted(n for n in files if after[n] != before[n])
    if moved:
        raise ValueError("dump files changed while they were being classified: %s; no record" % ", ".join(moved[:6]))
    if not legacy_path.is_file() or _sha(legacy_path) != legacy_sha:
        raise ValueError("the skin-through-cloth record changed while its samples were being classified; no record")
    if method() != m_before:
        raise ValueError("the classifier or this tool changed during the calculation; no record")
    poses = {}
    for p, r in res["poses"].items():
        poses[p] = {"penetration_cm2": r["penetration_cm2"], "penetration_view": r["penetration_view"], "penetration_or_undecided_cm2": r["penetration_or_undecided_cm2"],
                    "penetration_or_undecided_view": r["pu_view"], "whole_through_cm2": r["whole_through_cm2"], "whole_view": r["whole_view"], "in_whole_view": r["in_whole_view"],
                    "first_record_cm2": r["old_check_cm2"], "posed_unverified_tubes": r["posed_unverified_tubes"]}
    return {"schema": SCHEMA, "first_record": {"path": str(legacy_path).replace("\\", "/"), "sha256": legacy_sha}, "inputs": legacy.get("inputs"),
            "dump": {"dir": str(dump).replace("\\", "/"), "files": files, "verified": "every file hashed before and after the calculation, equal to the first record's"},
            "method": m_before, "required_poses": list(required),
            "tubes": res["tubes"], "rest_unverified_tubes": res["unverified_tubes"], "poses": poses,
            "scope": "Editor poses of the dump only. Classifies the first record's own visible samples; the first record and its figures are unchanged."}


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


def resolve(legacy_doc, legacy_path, opening_doc, required=SS.REQUIRED_POSES):
    """-> ("PASS", note) when the first record's over-limit figures are all openings; ("FAIL", why) otherwise.  Never raises on a bad record: a bad record is a FAIL."""
    try:
        if not isinstance(opening_doc, dict) or opening_doc.get("schema") != SCHEMA:
            return "FAIL", "no usable opening record (not an %s record)" % SCHEMA
        fr = opening_doc.get("first_record") or {}
        if not Path(legacy_path).is_file() or fr.get("sha256") != _sha(legacy_path):
            return "FAIL", "the opening record classifies another skin-through-cloth record than the current one"
        if opening_doc.get("inputs") != legacy_doc.get("inputs"):
            return "FAIL", "the opening record names other inputs than the skin-through-cloth record"
        if (opening_doc.get("dump") or {}).get("files") != (legacy_doc.get("dump_evidence") or {}).get("files") or not (opening_doc.get("dump") or {}).get("files"):
            return "FAIL", "the opening record was made from other dump files than the skin-through-cloth record"
        if opening_doc.get("method") != method():
            return "FAIL", "the opening record was made by another version or other settings of the classifier"
        if list(opening_doc.get("required_poses") or []) != list(required):
            return "FAIL", "the opening record was made for another list of required poses"
        if not isinstance(opening_doc.get("rest_unverified_tubes"), int) or isinstance(opening_doc.get("rest_unverified_tubes"), bool):
            return "FAIL", "the opening record does not say how many cloth tubes could not be closed at rest"
        rows = opening_doc.get("poses") or {}
        first = legacy_doc.get("poses") or {}
        limit = SS.LIMIT_CM2
        need = sorted(set(required) | {p for p, r in first.items() if (r.get("through_cloth") or {}).get("worst_view_projected_cm2", 0) >= limit})
        lack = [p for p in need if p not in rows]
        if lack:
            return "FAIL", "the opening record lacks poses: " + ", ".join(lack)
        pen, und = [], []
        for p in need:
            r = rows[p]
            if not isinstance(r, dict) or not all(_num(r.get(k)) for k in ("penetration_cm2", "penetration_or_undecided_cm2", "whole_through_cm2")) or not isinstance(r.get("posed_unverified_tubes"), list):
                return "FAIL", "the opening record's row for %s is not three finite, non-negative figures and a list of unverified tubes" % p
            if r["penetration_cm2"] > r["penetration_or_undecided_cm2"] + 1e-9 or r["penetration_or_undecided_cm2"] > r["whole_through_cm2"] + 1e-9:
                return "FAIL", "the opening record's figures for %s are inconsistent (penetration <= penetration + undecided <= whole does not hold)" % p
            legacy_fig = (first.get(p) or {}).get("through_cloth", {}).get("worst_view_projected_cm2")
            if not _num(legacy_fig) or abs(r["whole_through_cm2"] - legacy_fig) > WHOLE_TOLERANCE_CM2:
                return "FAIL", "the opening record's whole figure for %s (%s cm2) is not the skin-through-cloth record's (%s cm2): they did not measure the same thing" % (p, r["whole_through_cm2"], legacy_fig)
            if r["penetration_cm2"] >= limit:
                pen.append("%s %.2f cm2" % (p, r["penetration_cm2"]))
            elif r["penetration_or_undecided_cm2"] >= limit:
                und.append("%s %.2f cm2%s" % (p, r["penetration_or_undecided_cm2"], " (posed cloth tube not closed)" if r["posed_unverified_tubes"] else ""))
        if pen:
            return "FAIL", "skin came THROUGH the cloth: " + "; ".join(pen)
        if und:
            return "FAIL", "cannot tell an opening from a penetration (undecided counts as not clean): " + "; ".join(und)
        over = [p for p in need if (first.get(p) or {}).get("through_cloth", {}).get("worst_view_projected_cm2", 0) >= limit]
        return "PASS", ("the skin-through-cloth figures over the limit (%s) are skin seen through an opening of the cloth, not through the cloth: penetration and penetration + undecided are under %.1f cm2 "
                        "in every view of every required pose. How that skin looks is not judged here" % (", ".join(over) or "none", limit))
    except Exception as exc:  # noqa: BLE001 - a record that cannot be read is not a pass
        return "FAIL", "the opening record could not be evaluated (%s)" % type(exc).__name__


def main(argv=None):
    work = Path((argv or sys.argv[1:])[0])
    out = work / "skin-opening.json"
    doc = build(work)
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    legacy = json.loads((work / "skin-showthrough.json").read_text(encoding="utf-8"))
    state, why = resolve(legacy, work / "skin-showthrough.json", doc)
    print("first record:", (legacy.get("verdict") or {}).get("status"), "| opening record:", state, "|", why)
    for p, r in doc["poses"].items():
        print("%-20s first %5.1f | penetration %5.2f | penetration + undecided %5.2f | unverified posed tubes %s" % (p, r["first_record_cm2"], r["penetration_cm2"], r["penetration_or_undecided_cm2"], r["posed_unverified_tubes"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
