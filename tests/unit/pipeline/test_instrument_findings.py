"""Order Z standing lesson: an instrument finding that contradicts the reference is acted on, ruled on, or carried by a PROGRAMS row; it never just sits."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def problems(findings, programs):
    ids = {p["id"] for p in programs}
    out = []
    for r in findings:
        st = r.get("status")
        if st == "OPEN":
            if r.get("program_id") not in ids:
                out.append("%s: OPEN without a PROGRAMS row (%r)" % (r["id"], r.get("program_id")))
        elif st == "ACTIONED":
            if not r.get("evidence"):
                out.append("%s: ACTIONED without evidence" % r["id"])
        elif st == "RULED":
            if not r.get("ruling"):
                out.append("%s: RULED without a ruling document" % r["id"])
        else:
            out.append("%s: status %r" % (r.get("id"), st))
    return out


def test_every_recorded_finding_is_carried():
    f = json.loads((ROOT / "contracts/pipeline/instrument-findings.json").read_text(encoding="utf-8"))["rows"]
    p = json.loads((ROOT / "contracts/pipeline/programs.json").read_text(encoding="utf-8"))
    rows = p["rows"] if isinstance(p, dict) else p
    assert problems(f, rows) == []
    for r in f:
        if r["status"] == "ACTIONED":
            assert (ROOT / r["evidence"]).exists(), r["evidence"]


def test_a_finding_with_no_owner_is_flagged():
    assert problems([{"id": "x", "status": "OPEN"}], [{"id": "y"}])
    assert problems([{"id": "x", "status": "ACTIONED"}], [])
