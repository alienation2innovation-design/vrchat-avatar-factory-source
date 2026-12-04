"""P1 detector: every PAUSE/RESUME/SESSION handoff doc has a register row, no PAUSED/ACTIVE row is stale (> 30 days) without a dated touch note, the grammar is valid, and the plan brief prints overlapping PAUSED programs."""
import json
from datetime import date
from pathlib import Path

from tools.af import programs as PG
from tools.phase import programs_seed as SEED

ROOT = Path(__file__).resolve().parents[3]
REG = ROOT / "contracts" / "pipeline" / "programs.json"
TODAY = date(2026, 10, 21)


def handoff_docs(root=ROOT):
    out = []
    for g in SEED.HANDOFF_GLOBS:
        out += [p.relative_to(root).as_posix() for p in root.glob(g)]
    return sorted(set(out))


def missing_rows(rows, docs):
    owners = {r["owner_doc"] for r in rows}
    return [d for d in docs if d not in owners]


def stale_rows(rows, today=TODAY, days=30):
    out = []
    for r in rows:
        if r["status"] in ("PAUSED", "ACTIVE") and r.get("last_touched", "unknown") != "unknown":
            age = (today - date.fromisoformat(r["last_touched"])).days
            if age > days and not r.get("touch_note"):
                out.append((r["id"], age))
    return out


def test_real_register_is_complete_and_valid():
    rows = json.loads(REG.read_text())["rows"]
    assert all(r["status"] in SEED.STATUSES and r["resume_condition"] and r["owner_doc"] and r["scope"] for r in rows)
    assert len({r["id"] for r in rows}) == len(rows)
    assert missing_rows(rows, handoff_docs()) == []
    harvest = [r for r in rows if r["id"].startswith("harvest-")]
    assert len(harvest) == 37 and sum(1 for r in harvest if r["kind"] in ("adapt", "adapt-built")) == 17


def test_no_row_is_stale_without_a_dated_touch_note():
    rows = json.loads(REG.read_text())["rows"]
    assert stale_rows(rows) == []


def test_synthetic_pause_doc_without_a_row_fails(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "PAUSE-HANDOFF-2026-10-21-NEW-THING.md").write_text("# paused\n")
    docs = handoff_docs(tmp_path)
    assert docs == ["docs/PAUSE-HANDOFF-2026-10-21-NEW-THING.md"]
    assert missing_rows([{"owner_doc": "docs/other.md"}], docs) == docs
    assert stale_rows([{"id": "old", "status": "PAUSED", "last_touched": "2026-08-01"}]) == [("old", 81)]
    assert stale_rows([{"id": "old", "status": "PAUSED", "last_touched": "2026-08-01", "touch_note": "2026-10-20 still paused"}]) == []


def test_plan_brief_prints_overlapping_paused_programs():
    text = PG.brief("eye socket blink lids head")
    assert "eye-socket-part-k3" in text
    assert "no PAUSED" in PG.brief("zzzz qqqq")
