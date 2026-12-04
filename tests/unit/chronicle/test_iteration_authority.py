"""Authority is BOUND, not inferred from a receipt's kind.

The audit (2026-09-24) found a writer iteration that checked its
parent's KIND and nothing else: a CLOSED plan, a plan from a different
target, or an edited open.json all authorised a Lord Z writer. Each test
below is a record that would have authorised a writer before, asserted
to refuse now, beside a positive control that still runs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.chronicle import iteration as IT
from factory.chronicle import lessons as L
from factory.chronicle.writer import Chronicle

SOURCE = "c" * 64
OTHER = "d" * 64
# the canonical rank-1 target since 2026-10-11 is the Astral Diamond (the former leaf final target is HISTORICAL_ONLY)
TARGET = ("0d7bce3a5c632679e776efb0de4094bca6660dc7ed1782e78333279beca47048")


def _plan(repo, source=SOURCE, scope="wrist recovery"):
    return IT.open_iteration(repo, "lord-z", kind="plan", subject="wrist",
                             scope=scope, source_sha256=source)


def _writer(repo, plan):
    return IT.open_iteration(repo, "lord-z", kind="writer",
                             subject="wrist run", parent=plan["iteration_id"])


def _none():
    return {"schema": IT.CLOSE_SCHEMA, "none_declared": True,
            "reason": "nothing was corrected"}


def _expect(**over):
    doc = {"product": "lord-z", "lineage_id": "lord-z-full-rebuild-v1",
           "target_sha256": TARGET, "source_sha256": SOURCE}
    doc.update(over)
    return doc


# --- the plan binds authority -------------------------------------------

def test_a_plan_records_every_authority_field(authority_repo):
    plan = _plan(authority_repo)
    assert plan["product"] == "lord-z"
    assert plan["mission"] == "AF-R15"
    assert plan["lineage_id"] == "lord-z-full-rebuild-v1"
    assert plan["target_sha256"] == TARGET
    assert plan["source_sha256"] == SOURCE
    assert plan["scope"] == "wrist recovery"
    assert plan["lesson_set_digest"] == \
        L.retrieve(authority_repo, "lord-z")["lesson_set_digest"]
    assert plan["receipt_digest"] == IT.receipt_digest(plan)


@pytest.mark.parametrize("over", [{"scope": ""}, {"source": None},
                                  {"source": "abc"}])
def test_a_plan_without_scope_or_source_is_refused(authority_repo, over):
    kwargs = {"source": SOURCE, "scope": "s"}
    kwargs.update(over)
    with pytest.raises(IT.IterationError):
        _plan(authority_repo, **kwargs)


def test_a_writer_inherits_the_plans_authority(authority_repo):
    plan = _plan(authority_repo)
    writer = _writer(authority_repo, plan)
    for field in IT.AUTHORITY_FIELDS:
        assert writer[field] == plan[field], field
    doc = IT.require_open(authority_repo, "lord-z", expect=_expect())
    assert doc["iteration_id"] == writer["iteration_id"]


def test_a_lord_z_plan_without_a_target_contract_is_refused(authority_repo):
    (authority_repo / "contracts/reference/lord-z-final-target.json").unlink()
    with pytest.raises(IT.IterationError, match="target"):
        _plan(authority_repo)


# --- the parent must be LIVE --------------------------------------------

def test_a_closed_plan_cannot_parent_a_writer(authority_repo):
    plan = _plan(authority_repo)
    IT.close_iteration(authority_repo, "lord-z", plan["iteration_id"],
                       _none())
    with pytest.raises(IT.IterationError, match="not OPEN"):
        _writer(authority_repo, plan)


def test_a_writer_whose_plan_closed_underneath_it_is_refused(authority_repo):
    plan = _plan(authority_repo)
    writer = _writer(authority_repo, plan)
    # a close.json written beside the plan by hand -- the ceremony
    # refuses to close a plan under an open writer, so forge the state
    close = Path(plan_dir(authority_repo, plan)) / "close.json"
    receipt = {"schema": IT.CLOSE_RECEIPT_SCHEMA,
               "iteration_id": plan["iteration_id"], "product": "lord-z",
               "closed_utc": "2026-09-24T00:00:00Z", "declaration": _none()}
    receipt["receipt_digest"] = IT.receipt_digest(receipt)
    close.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(IT.IterationError, match="not OPEN"):
        IT.require_open(authority_repo, "lord-z", expect=_expect())
    assert writer["parent"] == plan["iteration_id"]


def plan_dir(repo, doc):
    return Path(repo) / IT.ROOT / doc["product"] / doc["iteration_id"]


def test_a_missing_parent_refuses(authority_repo):
    with pytest.raises(IT.IterationError, match="no iteration"):
        IT.open_iteration(authority_repo, "lord-z", kind="writer",
                          subject="x", parent="plan-nope")


def test_a_stale_parent_refuses_a_new_writer(authority_repo):
    plan = _plan(authority_repo)
    _admit(authority_repo, "lesson:t:new")
    with pytest.raises(IT.IterationError, match="lesson set"):
        _writer(authority_repo, plan)


def test_a_writer_parented_by_a_writer_refuses(authority_repo):
    plan = _plan(authority_repo)
    writer = _writer(authority_repo, plan)
    with pytest.raises(IT.IterationError):
        IT.open_iteration(authority_repo, "lord-z", kind="writer",
                          subject="y", parent=writer["iteration_id"])


# --- tamper ---------------------------------------------------------------

def _edit(path, **changes):
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc.update(changes)
    path.write_text(json.dumps(doc), encoding="utf-8")


@pytest.mark.parametrize("field,value", [
    ("source_sha256", OTHER), ("lineage_id", "lord-zyvrax"),
    ("target_sha256", "e" * 64), ("scope", "anything")])
def test_a_tampered_writer_receipt_refuses(authority_repo, field, value):
    plan = _plan(authority_repo)
    writer = _writer(authority_repo, plan)
    _edit(plan_dir(authority_repo, writer) / "open.json", **{field: value})
    with pytest.raises(IT.IterationError, match="TAMPERED|digest"):
        IT.require_open(authority_repo, "lord-z")


def test_a_tampered_plan_receipt_refuses_its_writer(authority_repo):
    plan = _plan(authority_repo)
    _writer(authority_repo, plan)
    _edit(plan_dir(authority_repo, plan) / "open.json", scope="widened")
    with pytest.raises(IT.IterationError, match="TAMPERED|digest"):
        IT.require_open(authority_repo, "lord-z")


def test_a_tampered_close_receipt_refuses(authority_repo):
    plan = _plan(authority_repo)
    IT.close_iteration(authority_repo, "lord-z", plan["iteration_id"],
                       _none())
    _edit(plan_dir(authority_repo, plan) / "close.json",
          iteration_id="plan-someone-else")
    with pytest.raises(IT.IterationError, match="TAMPERED|digest"):
        _plan(authority_repo)


def test_a_consistent_forgery_with_a_fresh_digest_still_mismatches_live(
        authority_repo):
    """The self-digest catches an edit; a re-digested forgery is caught by
    the live join (the target contract) instead."""
    plan = _plan(authority_repo)
    writer = _writer(authority_repo, plan)
    for doc in (plan, writer):
        path = plan_dir(authority_repo, doc) / "open.json"
        body = json.loads(path.read_text(encoding="utf-8"))
        body["target_sha256"] = "e" * 64
        body["receipt_digest"] = IT.receipt_digest(body)
        path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(IT.IterationError, match="target"):
        IT.require_open(authority_repo, "lord-z")


# --- the launch's expectations ------------------------------------------

@pytest.mark.parametrize("over,word", [
    ({"lineage_id": "lord-zyvrax"}, "lineage"),
    ({"target_sha256": "e" * 64}, "target"),
    ({"source_sha256": OTHER}, "source"),
    ({"product": "kairo"}, "product"),
    ({"lesson_set_digest": "0" * 64}, "lesson"),
])
def test_require_open_refuses_a_mismatched_expectation(authority_repo, over,
                                                       word):
    plan = _plan(authority_repo)
    _writer(authority_repo, plan)
    with pytest.raises(IT.IterationError, match=word):
        IT.require_open(authority_repo, "lord-z", expect=_expect(**over))


def test_a_plan_with_no_source_refuses_a_launch_that_has_a_subject(
        authority_repo):
    plan = _plan(authority_repo, source=IT.NONE_SOURCE)
    _writer(authority_repo, plan)
    IT.require_open(authority_repo, "lord-z",
                    expect=_expect(source_sha256=None))
    with pytest.raises(IT.IterationError, match="source"):
        IT.require_open(authority_repo, "lord-z", expect=_expect())


def test_a_product_alias_expectation_is_the_same_product(authority_repo):
    plan = _plan(authority_repo)
    _writer(authority_repo, plan)
    IT.require_open(authority_repo, "lord-z",
                    expect=_expect(product="Lord Zythrax"))


def test_job_expectations_read_the_job(authority_repo):
    """A Lord Z job that states no action cannot be expected to match any
    plan (record_not_live `plan_authorizes_any_action`): it refuses."""
    job = {"avatar_id": "lord-z", "lineage_id": "lord-z-full-rebuild-v1",
           "subject": {"path": "x.blend", "sha256": SOURCE}}
    with pytest.raises(IT.IterationError, match="names no action"):
        IT.job_expectations(authority_repo, job)


def test_job_expectations_add_the_projects_work_when_a_package_exists(authority_repo):
    from tests.unit.chronicle.conftest import make_lord_z_package
    make_lord_z_package(authority_repo)
    job = {"avatar_id": "lord-z", "lineage_id": "lord-z-full-rebuild-v1",
           "action": "pose-crossing-audit",
           "subject": {"path": "x.blend", "sha256": SOURCE}}
    job = IT.stamp_work(authority_repo, job)
    got = IT.job_expectations(authority_repo, job)
    assert {k: v for k, v in got.items() if k != "work"} == _expect()
    assert got["work"]["action"] == "pose-crossing-audit"
    assert got["work"]["derivation"] == "READ_ONLY"


# --- retrieval verifies every log ---------------------------------------

def test_retrieve_refuses_a_tampered_chronicle(authority_repo):
    _admit(authority_repo, "lesson:t:one")
    path = authority_repo / "chronicle/lord-z/events.jsonl"
    rows = [json.loads(l) for l in path.read_text("utf-8").splitlines()]
    rows[0]["the_general_rule"] = "quietly rewritten"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows),
                    encoding="utf-8")
    assert not Chronicle(authority_repo, "lord-z").verify()["ok"]
    with pytest.raises(L.LessonError, match="verify"):
        L.retrieve(authority_repo, "lord-z")


def test_retrieve_refuses_a_tampered_predecessor_chronicle(authority_repo):
    Chronicle(authority_repo, "lord-zyvrax").append_event(_row("k"))
    path = authority_repo / "chronicle/lord-zyvrax/events.jsonl"
    rows = [json.loads(l) for l in path.read_text("utf-8").splitlines()]
    rows[0]["headline"] = "edited"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows),
                    encoding="utf-8")
    with pytest.raises(L.LessonError, match="lord-zyvrax"):
        L.retrieve(authority_repo, "lord-z")


def _row(key):
    from factory.chronicle.event import build
    return build(avatar_id="lord-zyvrax", event_type="lesson_retained",
                 actor_type="lead", status="REPORTED", logical_key=key,
                 headline="h")


# --- lesson content -------------------------------------------------------

def _admit(repo, key, **over):
    evidence = Path(repo) / "evidence.md"
    if not evidence.exists():
        evidence.write_text("measured\n", encoding="utf-8")
    body = {"logical_key": key, "lesson_kind": "METHOD", "headline": "h",
            "the_general_rule": "name the centre before the radius",
            "scope": "any radial measurement on a limb",
            "evidence_path": "evidence.md",
            "enforcement": [{"check": "regression_fixture.py",
                             "negative_regression": "tests/unit/chronicle/"
                             "test_iteration_authority.py::test_fixture"}],
            "applies_to": {"kind": "general", "regions": [], "stages": []}}
    body.update(over)
    return L.admit_lesson(repo, "lord-z", body)[0]


def _with_enforcement_file(repo):
    target = Path(repo) / "tests/unit/chronicle/test_iteration_authority.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# fixture\n", encoding="utf-8")
    (Path(repo) / "regression_fixture.py").write_text("# holds it\n",
                                                      encoding="utf-8")


@pytest.fixture(autouse=True)
def _enforcement(request):
    if "authority_repo" in request.fixturenames:
        _with_enforcement_file(request.getfixturevalue("authority_repo"))


@pytest.mark.parametrize("drop", ["the_general_rule", "scope",
                                  "evidence_path", "enforcement"])
def test_admission_refuses_a_lesson_missing_a_required_part(authority_repo,
                                                            drop):
    body = {"logical_key": "lesson:t:x", "lesson_kind": "METHOD",
            "headline": "h", "the_general_rule": "r", "scope": "s",
            "evidence_path": "evidence.md",
            "enforcement": [{"check": "regression_fixture.py",
                             "negative_regression": "tests/unit/chronicle/"
                             "test_iteration_authority.py::test_fixture"}],
            "applies_to": {"kind": "general", "regions": [], "stages": []}}
    (authority_repo / "evidence.md").write_text("e\n", encoding="utf-8")
    body.pop(drop)
    with pytest.raises(L.LessonError):
        L.admit_lesson(authority_repo, "lord-z", body)


def test_admission_refuses_evidence_that_does_not_exist(authority_repo):
    with pytest.raises(L.LessonError, match="evidence"):
        _admit(authority_repo, "lesson:t:x", evidence_path="nope.md")


def test_admission_refuses_an_enforcement_ref_that_does_not_exist(
        authority_repo):
    with pytest.raises(L.LessonError, match="enforcement"):
        _admit(authority_repo, "lesson:t:x",
               enforcement=[{"check": "regression_fixture.py",
                             "negative_regression":
                                 "tests/unit/nothing_here.py::test_x"}])


def test_admission_accepts_a_subject_as_evidence(authority_repo):
    data = b"bytes"
    (authority_repo / "s.json").write_bytes(data)
    event = _admit(authority_repo, "lesson:t:subj", evidence_path=None,
                   subject={"path": "s.json",
                            "sha256": hashlib.sha256(data).hexdigest()})
    assert event["subject"]["path"] == "s.json"


def test_old_rows_are_normalised_in_the_view_and_never_rewritten():
    repo = Path(__file__).resolve().parents[3]
    before = (repo / "chronicle/lord-zyvrax/events.jsonl").read_bytes()
    result = L.retrieve(repo, "lord-z")
    refuted = [l for l in result["lessons"]
               if l["event"].get("why_it_is_refuted")
               and not l["event"].get("the_general_rule")]
    assert refuted, "the fixture needs an old row with no the_general_rule"
    for lesson in refuted:
        assert lesson["rule"], lesson["logical_key"]
        assert lesson["rule_field"] != "the_general_rule"
    assert all(l["enforcement_missing"] for l in result["lessons"]
               if not l["event"].get("enforcement"))
    assert "no enforcement" in L.brief(result)
    assert (repo / "chronicle/lord-zyvrax/events.jsonl").read_bytes() == before


# --- close ------------------------------------------------------------------

def _finding(repo):
    (repo / "docs").mkdir(exist_ok=True)
    (repo / "docs/finding.md").write_text("the figure is WITHDRAWN\n",
                                          encoding="utf-8")


def test_already_recorded_must_cite_a_relevant_row(authority_repo):
    from factory.chronicle.event import build
    plan = _plan(authority_repo)
    _finding(authority_repo)
    note, _ = Chronicle(authority_repo, "lord-z").append_event(build(
        avatar_id="lord-z", event_type="note", actor_type="lead",
        status="REPORTED", logical_key="unrelated"))
    declaration = {"schema": IT.CLOSE_SCHEMA, "items": [{
        "kind": "RETRACTION", "evidence_path": "docs/finding.md",
        "disposition": f"ALREADY_RECORDED:{note['event_id']}"}]}
    with pytest.raises(IT.IterationError, match="relevant"):
        IT.close_iteration(authority_repo, "lord-z", plan["iteration_id"],
                           declaration)
    # positive control: a row whose subject IS the evidence
    data = (authority_repo / "docs/finding.md").read_bytes()
    row, _ = Chronicle(authority_repo, "lord-z").append_event(build(
        avatar_id="lord-z", event_type="note", actor_type="lead",
        status="REPORTED", logical_key="the-finding",
        subject={"path": "docs/finding.md",
                 "sha256": hashlib.sha256(data).hexdigest()}))
    declaration["items"][0]["disposition"] = \
        f"ALREADY_RECORDED:{row['event_id']}"
    IT.close_iteration(authority_repo, "lord-z", plan["iteration_id"],
                       declaration)


def test_an_empty_lesson_cannot_close_an_item(authority_repo):
    from factory.chronicle.event import build
    plan = _plan(authority_repo)
    _finding(authority_repo)
    empty, _ = Chronicle(authority_repo, "lord-z").append_event(build(
        avatar_id="lord-z", event_type="lesson_retained", actor_type="lead",
        status="REPORTED", logical_key="lesson:empty"))
    for head in ("ADMITTED", "ALREADY_RECORDED"):
        declaration = {"schema": IT.CLOSE_SCHEMA, "items": [{
            "kind": "RETRACTION", "evidence_path": "docs/finding.md",
            "disposition": f"{head}:{empty['event_id']}"}]}
        with pytest.raises(IT.IterationError, match="empty"):
            IT.close_iteration(authority_repo, "lord-z",
                               plan["iteration_id"], declaration)


def test_a_real_lesson_closes_the_item(authority_repo):
    plan = _plan(authority_repo)
    _finding(authority_repo)
    event = _admit(authority_repo, "lesson:t:centre", lesson_kind="RETRACTION")
    declaration = {"schema": IT.CLOSE_SCHEMA, "items": [{
        "kind": "RETRACTION", "evidence_path": "docs/finding.md",
        "disposition": f"ADMITTED:{event['event_id']}"}]}
    receipt = IT.close_iteration(authority_repo, "lord-z",
                                 plan["iteration_id"], declaration)
    assert receipt["receipt_digest"] == IT.receipt_digest(receipt)


# --- the CLI, as a session runs it ----------------------------------------

def test_the_cli_opens_a_plan_and_refuses_a_closed_parent(authority_repo,
                                                          capsys):
    from tools.af import lessons as CLI
    rc = CLI.main(["--repo", str(authority_repo), "open", "--avatar",
                   "lord-z", "--kind", "plan", "--subject", "s", "--scope",
                   "wrist", "--source-sha256", SOURCE])
    assert rc == 0
    plan_id = next(d["iteration_id"] for d in
                   IT.iterations(authority_repo, "lord-z"))
    decl = authority_repo / "decl.json"
    decl.write_text(json.dumps(_none()), encoding="utf-8")
    assert CLI.main(["--repo", str(authority_repo), "close", "--avatar",
                     "lord-z", "--iteration", plan_id, "--declare",
                     str(decl)]) == 0
    capsys.readouterr()
    rc = CLI.main(["--repo", str(authority_repo), "open", "--avatar",
                   "lord-z", "--kind", "writer", "--subject", "w",
                   "--parent", plan_id])
    assert rc == 1
    assert "not OPEN" in capsys.readouterr().err


def test_the_cli_require_open_takes_expectations(authority_repo, capsys):
    from tools.af import lessons as CLI
    plan = _plan(authority_repo)
    _writer(authority_repo, plan)
    base = ["--repo", str(authority_repo), "require-open", "--avatar",
            "lord-z"]
    assert CLI.main(base + ["--source-sha256", SOURCE]) == 0
    assert CLI.main(base + ["--source-sha256", OTHER]) == 1
    assert CLI.main(base + ["--lineage-id", "lord-zyvrax"]) == 1
