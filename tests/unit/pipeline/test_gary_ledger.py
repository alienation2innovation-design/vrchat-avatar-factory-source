"""GD-3 detector: nothing waits on Gary silently, nothing is decided for him invisibly.

Real ledger: valid, no open row older than 7 days without a re-surface, every PENDING_GARY-style marker covered by a row, every spend/network policy value pinned by a delegation row, the markdown in sync, the plan brief prints the section.
Synthetic: a marker without a row fails; a stale row fails and a re-surface clears it; a changed spend policy fails; a report without the section fails.
"""
import copy
import json
from datetime import date, timedelta
from pathlib import Path

from tools.phase import gary_ledger as GL

ROOT = Path(__file__).resolve().parents[3]


def led():
    return GL.load()


def test_real_ledger_is_valid_and_seeded_with_the_known_list():
    L = led()
    assert GL.problems(L) == []
    titles = " ".join(r["title"].lower() for r in L["rows"])
    for needle in ("ratify", "v5i", "ship candidate", "skin colour", "vest", "rear panel", "worn build", "meshy batch", "sdk upload",
                   "spend cap", "outreach", "14 paused", "11 parked", "assets.meshy.ai"):
        assert needle in titles, needle
    classes = {r["class"] for r in L["rows"]}
    assert classes == set(GL.CLASSES)
    flagged = {r["id"] for r in L["rows"] if r["class"] == "DECIDED_WITHOUT_AUTHORITY"}
    assert {"GD-D01", "GD-D02"} <= flagged


def test_no_open_row_is_stale_without_a_resurface_note():
    assert GL.stale_rows(led()) == []


def test_every_pending_gary_marker_has_a_row():
    assert GL.uncovered_markers(led()) == []


def test_spend_and_network_policy_is_pinned_by_a_delegation_row():
    assert GL.policy_problems(led()) == []


def test_markdown_is_rendered_from_the_json():
    assert (ROOT / "docs" / "GARY-DECISIONS.md").read_text(encoding="utf-8") == GL.render_md(led())


def test_plan_brief_prints_the_section():
    from tools.af import lessons
    assert GL.SECTION_HEADER in GL.brief()
    src = Path(lessons.__file__).read_text(encoding="utf-8")
    assert src.count("gary_ledger") >= 2, "both the hook brief and the open brief print the ledger section"


def test_surfacing_section_counts_and_lists_three_oldest_flagged_first():
    L = {"rows": [
        {"id": "A", "class": "AWAITING_GARY", "since": "2026-10-01", "title": "old"},
        {"id": "B", "class": "AWAITING_GARY", "since": "2026-10-05", "title": "mid"},
        {"id": "C", "class": "AWAITING_GARY", "since": "2026-10-09", "title": "new"},
        {"id": "D", "class": "AWAITING_GARY", "since": "2026-10-10", "title": "newest"},
        {"id": "F", "class": "DECIDED_WITHOUT_AUTHORITY", "since": "2026-10-20", "title": "flag"},
        {"id": "Z", "class": "AWAITING_GARY", "since": "2026-09-01", "title": "closed", "resolved": {"resolution": "x"}}]}
    s = GL.surfacing_section(L, today=date(2026, 10, 21))
    body = [x for x in s.splitlines() if x.startswith("  - ")]
    assert "5 open" in s and len(body) == 3
    assert body[0].lstrip(" -").startswith("FLAGGED F") and " A " in body[1] and " B " in body[2]


def test_gary_adoption_cleared_the_ledger_to_three_open_rows():
    L = led()
    assert sorted(r["id"] for r in GL.open_rows(L)) == ["GD-010", "GD-011", "GD-017"]
    done = {r["id"]: r["resolved"]["resolution"] for r in L["rows"] if r.get("resolved")}
    assert done["GD-D01"] == "BLESSED" and done["GD-D02"] == "BLESSED" and done["GD-001"] == "RATIFIED" and done["GD-009"] == "PRE-AUTHORISED"
    assert all(r["resolved"]["adoption_chronicle_seq"] == 450 for r in L["rows"] if r.get("resolved"))


def test_standing_batch_authorisation_is_pinned_in_the_spend_policy():
    spend = json.loads((ROOT / "contracts" / "spend.json").read_text(encoding="utf-8"))
    assert spend["authorisations"][0]["id"] == "batch-after-trousers-green"
    h = GL.policy_hash(ROOT / "contracts" / "spend.json")
    spend["authorisations"] = []
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "spend.json"
        f.write_text(json.dumps(spend), encoding="utf-8")
        assert GL.policy_hash(f) != h, "removing the authorisation changes the pinned policy"


def test_region_authoring_standard_is_ratified_and_bound_at_the_plan_gate():
    head = (ROOT / "docs" / "REGION-AUTHORING-STANDARD.md").read_text(encoding="utf-8")[:700]
    assert "status: RATIFIED" in head and "seq 450" in head
    assert "RATIFIED" in GL.standard_line() and "empty-deviation queue" in GL.standard_line()
    assert "RATIFIED universal production" in (ROOT / "CLAUDE.md").read_text(encoding="utf-8")


def test_skin_sw2_is_the_final_colour_authority():
    ca = json.loads((ROOT / "avatar-projects" / "lord-z" / "materials" / "color-authority.json").read_text(encoding="utf-8"))
    assert ca["skin"]["hex"] == "#8B6FAE" and ca["skin"]["status"] == "FINAL"
    assert "PROVISIONAL" not in (ROOT / "tools" / "phase" / "s1_albedo_tint.py").read_text(encoding="utf-8").split("SWATCHES", 1)[1][:400]


def test_synthetic_marker_without_a_row_fails(tmp_path):
    (tmp_path / "contracts").mkdir()
    (tmp_path / "contracts" / "new.json").write_text('{"status": "PENDING_GARY_APPROVAL"}', encoding="utf-8")
    L = {"marker_scan": {"roots": ["contracts"], "tokens": ["PENDING_GARY"], "waivers": []}, "rows": []}
    assert GL.uncovered_markers(L, tmp_path) == ["contracts/new.json"]
    L["rows"] = [{"covers": ["contracts/new.json"]}]
    assert GL.uncovered_markers(L, tmp_path) == []


def test_synthetic_stale_row_fails_and_a_resurface_clears_it():
    row = {"id": "X", "class": "AWAITING_GARY", "since": "2026-10-01"}
    L = {"staleness_days": 7, "rows": [row]}
    assert GL.stale_rows(L, today=date(2026, 10, 9)) == [("X", 8)]
    assert GL.stale_rows(L, today=date(2026, 10, 8)) == []
    row["resurfaced"] = [{"date": "2026-10-08", "where": "morning report"}]
    assert GL.stale_rows(L, today=date(2026, 10, 9)) == []
    row["resolved"] = {"seq": 1}
    row["resurfaced"] = []
    assert GL.stale_rows(L, today=date(2026, 12, 1)) == []


def test_synthetic_policy_change_without_its_row_fails(tmp_path):
    spend = tmp_path / "contracts" / "spend.json"
    spend.parent.mkdir()
    spend.write_text(json.dumps({"about": "x", "providers": {"meshy": {"hosts": ["api.meshy.ai"], "per_run_cap_credits": 300}}}), encoding="utf-8")
    pin = GL.policy_hash(spend)
    row = {"id": "P", "class": "DECIDED_UNDER_DELEGATION", "policy_pin": {"file": "contracts/spend.json", "sha256": pin}}
    L = {"policy_files": ["contracts/spend.json"], "rows": [row]}
    assert GL.policy_problems(L, tmp_path) == []
    spend.write_text(json.dumps({"about": "reworded only", "providers": {"meshy": {"hosts": ["api.meshy.ai"], "per_run_cap_credits": 300}}}), encoding="utf-8")
    assert GL.policy_problems(L, tmp_path) == [], "prose is not policy"
    spend.write_text(json.dumps({"about": "x", "providers": {"meshy": {"hosts": ["api.meshy.ai", "evil.example"], "per_run_cap_credits": 300}}}), encoding="utf-8")
    assert len(GL.policy_problems(L, tmp_path)) == 1
    spend.write_text(json.dumps({"about": "x", "providers": {"meshy": {"hosts": ["api.meshy.ai"], "per_run_cap_credits": 900}}}), encoding="utf-8")
    assert len(GL.policy_problems(L, tmp_path)) == 1
    assert GL.policy_problems({"policy_files": ["contracts/spend.json"], "rows": []}, tmp_path), "a policy file with no delegation row fails"


def test_ledger_grammar_refuses_an_awaiting_row_without_its_consequences():
    L = copy.deepcopy(led())
    L["rows"][0].pop("if_no")
    assert any("if_yes, if_no" in p for p in GL.problems(L))
    L = copy.deepcopy(led())
    d = next(r for r in L["rows"] if r["class"] == "DECIDED_UNDER_DELEGATION")
    d.pop("delegation")
    assert any("cites its grant" in p for p in GL.problems(L))


def test_report_without_the_section_fails_its_format_test():
    assert GL.report_format_problems("# Morning report\nnothing here\n")
    assert GL.report_format_problems("## Awaiting Gary\nsee ledger\n")
    assert GL.report_format_problems(GL.surfacing_section(led(), today=date(2026, 10, 21))) == []


def test_every_dated_report_from_the_effective_date_has_the_section():
    bad = {p.name: GL.report_format_problems(p.read_text(encoding="utf-8")) for p in GL.report_files()}
    assert {k: v for k, v in bad.items() if v} == {}
