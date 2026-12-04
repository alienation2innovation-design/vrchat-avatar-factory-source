"""The rules snapshot: every check shown FIRING, and the values pinned.

TWO KINDS OF TEST LIVE HERE, and mixing them up is how a suite goes
green while checking nothing.

  1. THE CHECKS. Each validation rule gets a snapshot that BREAKS it
     and an assertion that the loader refuses with a message naming
     that rule. A check that has never been observed to fail is not a
     check -- that is the whole reason Wave F1 exists -- so there is no
     test here that merely loads a good file and calls the loader
     happy.

  2. THE VALUES. `BRIEF_VALUES` is this lane's transcription of the
     rules re-verified on 2026-09-02 and written into
     `docs/f1/af-f1-rules.md`. The fixture-based tests pin the SHAPE of
     those values -- that PC Good/Medium/Poor are one number and not a
     ladder, that the Android design target is 15,000 and not 20,000 --
     and `test_authored_snapshot_matches_the_brief` re-runs the same
     assertions against the Lead's real `contracts/vrchat/` snapshot
     the moment one exists. Until then that one test skips, loudly and
     by name, because a lane with no network may not author a citation.

WHY THE FIXTURES ARE BUILT IN THE TEST AND NOT COMMITTED. `contracts/`
is LEAD_ONLY: a rules snapshot is an authored citation, and a fixture
file sitting next to a real one is a fixture waiting to be cited.
Everything here is written into `tmp_path`.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.motion.contracts import digest as contract_digest
from factory.vrchat import rules as R

REPO_ROOT = Path(__file__).resolve().parents[3]


# -- the transcription ------------------------------------------------
#
# (rule_id, value, confidence, doc_last_updated). The quote is supplied
# by `_row` as fixture text: these rows are a TEST FIXTURE, and no
# string in this file is a citation of a page anybody read.

def tri(n):
    """A triangle budget in the typed form. `None` means unbounded."""
    return {"max": n, "unbounded": n is None, "unit": "triangles"}


# WHAT CHANGED AT INTEGRATION, and why this table is no longer "the
# brief".
#
# af-f1-rules had no network, so this table was the BRIEF's numbers and
# every row it built carried confidence UNVERIFIED with a null quote.
# The Lead then read the five pages on 2026-09-02 and authored
# contracts/vrchat/rules-2026-09-02.json with a verbatim quotation per
# row. Three things follow.
#
# 1. THE THRESHOLDS ARE TYPED. `pc.triangles.very_poor` used to be the
#    literal string "unbounded", which af-f1-rules raised as open
#    question 4: a consumer doing arithmetic on triangle budgets would
#    get an int for four ranks and a str for the fifth out of the same
#    field. The ruling is a declared `value_kind` of "bound" and a
#    `{max, unbounded, unit}` object, so the branch is on a boolean.
#    VRChat's own word IS "unbounded" -- "Since this rank is unbounded,
#    ..." -- so the concept stays and only the encoding changes.
#
# 2. THE DATES ARE THE REAL ONES. The brief guessed 2025-10-03 for every
#    page. The performance-rank page actually reads 2026-04-21, rig
#    requirements 2025-05-14 and avatar scaling 2024-02-27.
#
# 3. EIGHT BRIEF ROWS ARE GONE, deliberately. The five
#    `mobile.overrun.*` behaviours and `scaling.quantisation_dp` /
#    `scaling.application` were transcribed from the brief and the Lead
#    could NOT find them on the pages read on 2026-09-02. They are not
#    asserted here and they are not in the authored snapshot, because a
#    row nobody verified is exactly the unfalsifiable claim this whole
#    component replaces. If they are real, a later snapshot cites them.

BRIEF_VALUES = [
    ("unity.editor_version", "2022.3.22f1", "OFFICIAL", "2025-10-03"),

    ("mobile.triangles.excellent", tri(7500), "OFFICIAL", "2026-04-21"),
    ("mobile.triangles.good", tri(10000), "OFFICIAL", "2026-04-21"),
    ("mobile.triangles.medium", tri(15000), "OFFICIAL", "2026-04-21"),
    ("mobile.triangles.poor", tri(20000), "OFFICIAL", "2026-04-21"),
    ("mobile.triangles.very_poor", tri(None), "OFFICIAL", "2026-04-21"),

    ("pc.triangles.excellent", tri(32000), "OFFICIAL", "2026-04-21"),
    ("pc.triangles.good", tri(70000), "OFFICIAL", "2026-04-21"),
    ("pc.triangles.medium", tri(70000), "OFFICIAL", "2026-04-21"),
    ("pc.triangles.poor", tri(70000), "OFFICIAL", "2026-04-21"),
    ("pc.triangles.very_poor", tri(None), "OFFICIAL", "2026-04-21"),

    ("mobile.min_displayed_rank.default", "Medium", "OFFICIAL",
     "2026-04-21"),
    ("mobile.min_displayed_rank.can_be_disabled", False, "OFFICIAL",
     "2026-04-21"),
    ("mobile.design_target.triangles", tri(15000), "DERIVED",
     "2026-04-21"),

    ("rig.shoulders.parent", "Chest", "OFFICIAL", "2025-05-14"),
    ("rig.neck.parent", "Chest", "OFFICIAL", "2025-05-14"),
    ("rig.hips.is_humanoid_ancestor", True, "OFFICIAL", "2025-05-14"),
    ("rig.upperarm.first_listed_child", "LowerArm", "OFFICIAL",
     "2025-05-14"),
    ("rig.lowerarm.first_listed_child", "Hand", "OFFICIAL", "2025-05-14"),

    ("scaling.synced_measure", "eye_height", "OFFICIAL", "2024-02-27"),
    ("scaling.measured_in", "t_pose", "OFFICIAL", "2024-02-27"),

    ("policy.quest.commercial_target.triangles", tri(10000),
     "ENGINEERING_POLICY", "2026-04-21"),
]

RETRIEVED = "2026-09-02T00:00:00Z"


def _row(rule_id, value, confidence="OFFICIAL",
         doc_last_updated="2025-10-03", **over):
    row = {
        "rule_id": rule_id,
        "value": value,
        "source_url": "https://creators.vrchat.com/fixture",
        "doc_last_updated": doc_last_updated,
        "retrieved_utc": RETRIEVED,
        "verbatim_quote": f"fixture text supporting {value!r}",
        "confidence": confidence,
    }
    if confidence == "UNVERIFIED":
        row["verbatim_quote"] = None
    # A dict value is a BUDGET and must say so; a consumer reads
    # value_kind rather than guessing from the JSON type it finds.
    if isinstance(value, dict):
        row["value_kind"] = "bound"
    if confidence == "DERIVED":
        row["verbatim_quote"] = None
        row.setdefault("derivation",
                       "fixture derivation: stated so the row is not a "
                       "number with no published source and no reasoning")
        row.setdefault("derived_from", ["mobile.triangles.medium"])
    if confidence == "ENGINEERING_POLICY":
        # Never a quote: VRChat did not publish our target, we chose it,
        # and a quote here would attribute our decision to them.
        row["verbatim_quote"] = None
        row.setdefault("policy_owner", "Gary Barrios / VRChat Avatar Factory")
        row.setdefault("policy_rationale",
                       "fixture rationale: a product target, deliberately "
                       "stricter than anything VRChat publishes")
    row.update(over)
    return row


def _doc(rows=None, snapshot_id="rules-2026-09-02", **over):
    doc = {
        "schema": R.SNAPSHOT_SCHEMA,
        "snapshot_id": snapshot_id,
        "version": "1.0.0",
        "title": "fixture",
        "rules": rows if rows is not None else [_row("a.b", 1)],
    }
    doc.update(over)
    return doc


def _brief_doc(snapshot_id="rules-2026-09-02"):
    return _doc([_row(rid, val, conf, upd)
                 for rid, val, conf, upd in BRIEF_VALUES],
                snapshot_id=snapshot_id)


def _write(root: Path, doc, snapshot_id=None) -> Path:
    snapshot_id = snapshot_id or doc.get("snapshot_id") or "rules-2026-09-02"
    directory = Path(root) / R.RULES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{snapshot_id}.json"
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


@pytest.fixture
def brief_snapshot(tmp_path):
    """The brief's values, loaded from a tmp repo root."""
    _write(tmp_path, _brief_doc())
    return R.load_snapshot("rules-2026-09-02", tmp_path)


def _problems(doc, snapshot_id="rules-2026-09-02"):
    return R.check_snapshot(doc, snapshot_id)


def _refusal(tmp_path, doc, snapshot_id="rules-2026-09-02"):
    """Load a broken snapshot and return the refusal's problems."""
    _write(tmp_path, doc, snapshot_id)
    with pytest.raises(R.RulesError) as exc:
        R.load_snapshot(snapshot_id, tmp_path)
    return exc.value.problems


# ---------------------------------------------------------------------
# 1. THE CHECKS, each shown firing
# ---------------------------------------------------------------------

def test_a_valid_snapshot_produces_no_problems():
    """The control. Without it, a check that fires on EVERYTHING would
    pass every test below while rejecting every real snapshot."""
    assert _problems(_brief_doc()) == []


def test_missing_top_level_key_fires(tmp_path):
    doc = _brief_doc()
    del doc["version"]
    problems = _refusal(tmp_path, doc)
    assert any("missing required key: version" in p for p in problems)


def test_wrong_schema_string_fires(tmp_path):
    doc = _brief_doc()
    doc["schema"] = "af-motion-contract/1"
    problems = _refusal(tmp_path, doc)
    assert any("af-vrchat-rules/1" in p and "schema" in p
               for p in problems)


def test_snapshot_id_that_is_not_a_date_fires(tmp_path):
    doc = _brief_doc(snapshot_id="rules-latest")
    problems = _refusal(tmp_path, doc, "rules-latest")
    assert any("rules-YYYY-MM-DD" in p for p in problems)


def test_snapshot_id_disagreeing_with_its_filename_fires(tmp_path):
    """A snapshot that does not know its own name cannot be cited: the
    certificate would record the filename and the reader would open a
    document claiming to be something else."""
    doc = _brief_doc(snapshot_id="rules-2026-01-01")
    problems = _refusal(tmp_path, doc, "rules-2026-09-02")
    assert any("does not know its own name" in p for p in problems)


def test_empty_rules_array_fires(tmp_path):
    doc = _brief_doc()
    doc["rules"] = []
    problems = _refusal(tmp_path, doc)
    assert any("non-empty array" in p for p in problems)


def test_missing_row_key_fires(tmp_path):
    row = _row("mobile.triangles.medium", 15000)
    del row["source_url"]
    problems = _refusal(tmp_path, _doc([row]))
    assert any("missing required key: source_url" in p for p in problems)


def test_malformed_rule_id_fires(tmp_path):
    problems = _refusal(tmp_path, _doc([_row("Mobile Triangles", 1)]))
    assert any("is not a rule id" in p for p in problems)


def test_duplicate_rule_id_fires(tmp_path):
    """Two rows with one id means `rule()` answers with whichever row
    happened to come first -- a limit chosen by file order."""
    problems = _refusal(tmp_path, _doc([
        _row("mobile.triangles.medium", 15000),
        _row("mobile.triangles.medium", 20000),
    ]))
    assert any("already defined at" in p for p in problems)


def test_null_value_fires(tmp_path):
    problems = _refusal(tmp_path, _doc([_row("a.b", None)]))
    assert any("is null" in p and "value" in p for p in problems)


def test_false_and_zero_are_values_and_do_not_fire():
    """`False` is a rule VRChat published, not a missing rule. A truthy
    test here would delete `min_displayed_rank.can_be_disabled`, which
    is the single most load-bearing false in the snapshot."""
    assert _problems(_doc([
        _row("mobile.min_displayed_rank.can_be_disabled", False),
        _row("scaling.quantisation_dp", 0),
    ])) == []


def test_non_http_source_url_fires(tmp_path):
    problems = _refusal(tmp_path, _doc([
        _row("a.b", 1, source_url="docs/f1/af-f1-rules.md")]))
    assert any("not an http(s) URL" in p for p in problems)


def test_malformed_doc_last_updated_fires(tmp_path):
    problems = _refusal(tmp_path, _doc([
        _row("a.b", 1, doc_last_updated="Oct 2025")]))
    assert any("doc_last_updated" in p and "YYYY-MM-DD" in p
               for p in problems)


def test_retrieved_utc_without_a_zone_fires(tmp_path):
    problems = _refusal(tmp_path, _doc([
        _row("a.b", 1, retrieved_utc="2026-09-02 00:00:00")]))
    assert any("ending in Z" in p for p in problems)


def test_page_updated_after_it_was_read_fires(tmp_path):
    """The one that catches a real stale citation. If the page's own
    last-updated date is later than the moment a human read it, the
    quoted words may no longer be on the page -- and nothing else in
    this repo would notice."""
    problems = _refusal(tmp_path, _doc([
        _row("a.b", 1, doc_last_updated="2026-12-01",
             retrieved_utc="2026-09-02T00:00:00Z")]))
    assert any("is AFTER" in p for p in problems)


def test_unknown_confidence_fires(tmp_path):
    problems = _refusal(tmp_path, _doc([
        _row("a.b", 1, confidence="PROBABLY")]))
    assert any("is not one of" in p and "confidence" in p
               for p in problems)


def test_missing_quote_under_official_fires(tmp_path):
    """FAIL CLOSED. A row with no quote may not wear a confidence that
    claims somebody read the page."""
    problems = _refusal(tmp_path, _doc([
        _row("a.b", 1, confidence="OFFICIAL", verbatim_quote=None)]))
    assert any("may omit the quote" in p and "UNVERIFIED" in p
               for p in problems)


def test_missing_quote_under_unverified_is_allowed_and_flagged(tmp_path):
    """...and the row is READABLE, but never citable. That is the whole
    purpose of the UNVERIFIED class: a value nobody re-checked is worth
    more written down than remembered, and worth nothing as evidence."""
    _write(tmp_path, _doc([
        _row("a.b", 1, confidence="UNVERIFIED", verbatim_quote=None)]))
    snapshot = R.load_snapshot("rules-2026-09-02", tmp_path)
    assert R.rule(snapshot, "a.b").value == 1
    assert [r.rule_id for r in R.unverified(snapshot)] == ["a.b"]
    assert R.official_only(snapshot) == ()
    assert R.certificate_block(snapshot)["citable"] is False


def test_blank_quote_fires(tmp_path):
    problems = _refusal(tmp_path, _doc([
        _row("a.b", 1, verbatim_quote="   ")]))
    assert any("non-empty string or null" in p for p in problems)


def test_every_violation_is_reported_at_once(tmp_path):
    """Not the first one. A snapshot has dozens of rows and a loader
    that stopped at the first fault would cost one round trip per
    error."""
    doc = _doc([
        _row("BAD ID", 1),
        _row("a.b", None),
        _row("a.b", 2, confidence="NOPE"),
        _row("c.d", 3, source_url="ftp://x", retrieved_utc="yesterday"),
    ])
    del doc["version"]
    problems = _refusal(tmp_path, doc)
    assert len(problems) >= 6, problems
    joined = " | ".join(problems)
    for expected in ("missing required key: version", "is not a rule id",
                     "is null", "is not one of", "not an http(s) URL",
                     "ending in Z"):
        assert expected in joined, (expected, problems)


def test_an_absent_snapshot_is_a_refusal_not_an_empty_one(tmp_path):
    with pytest.raises(R.RulesError) as exc:
        R.load_snapshot("rules-2026-09-02", tmp_path)
    assert "never generated" in str(exc.value)


# ---------------------------------------------------------------------
# 2. THE SCHEMA FILE, which switches itself on
# ---------------------------------------------------------------------

def test_schema_absent_is_reported_not_assumed(brief_snapshot):
    """`schema_checked` is False when only the semantic pass ran. A
    report that said 'valid' either way would be claiming a validation
    that did not happen."""
    assert brief_snapshot.schema_checked is False
    assert R.certificate_block(brief_snapshot)["schema_checked"] is False


def test_a_landed_schema_file_is_used_without_a_code_change(tmp_path):
    schema_dir = tmp_path / "schema"
    schema_dir.mkdir()
    (schema_dir / R.SNAPSHOT_SCHEMA_FILE).write_text(json.dumps({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "required": ["schema", "snapshot_id", "version", "rules"],
        "properties": {"version": {"type": "string"}},
    }), encoding="utf-8")
    _write(tmp_path, _brief_doc())
    snapshot = R.load_snapshot("rules-2026-09-02", tmp_path)
    assert snapshot.schema_checked is True


def test_a_schema_violation_joins_the_same_problem_list(tmp_path):
    schema_dir = tmp_path / "schema"
    schema_dir.mkdir()
    (schema_dir / R.SNAPSHOT_SCHEMA_FILE).write_text(json.dumps({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {"version": {"pattern": "^9"}},
    }), encoding="utf-8")
    doc = _brief_doc()
    doc["rules"][0]["confidence"] = "NOPE"
    problems = _refusal(tmp_path, doc)
    joined = " | ".join(problems)
    assert "is not one of" in joined          # semantic
    assert "version" in joined                # schema


# ---------------------------------------------------------------------
# 3. latest(), and the tie it must refuse
# ---------------------------------------------------------------------

def test_latest_picks_the_newest_date(tmp_path):
    _write(tmp_path, _brief_doc("rules-2025-01-01"))
    _write(tmp_path, _brief_doc("rules-2026-09-02"))
    assert R.latest(tmp_path).snapshot_id == "rules-2026-09-02"


def test_latest_refuses_two_snapshots_claiming_one_date(tmp_path):
    """'The latest rules' must not depend on directory listing order:
    a compliance question whose answer depends on listing order has no
    answer."""
    _write(tmp_path, _brief_doc("rules-2026-09-02"))
    _write(tmp_path, _brief_doc("rules-2026-09-02-rev2"))
    with pytest.raises(R.RulesError) as exc:
        R.latest(tmp_path)
    assert "same date" in str(exc.value)
    assert any("rules-2026-09-02-rev2" in p for p in exc.value.problems)


def test_no_snapshots_at_all_is_a_refusal_not_no_limits(tmp_path):
    """An empty rules directory must never read as 'unconstrained'."""
    assert R.available(tmp_path) == ()
    with pytest.raises(R.RulesError) as exc:
        R.latest(tmp_path)
    assert "until one is authored" in str(exc.value)


# ---------------------------------------------------------------------
# 4. A value never arrives bare
# ---------------------------------------------------------------------

def test_rule_returns_provenance_with_the_number(brief_snapshot):
    got = R.rule(brief_snapshot, "mobile.triangles.medium")
    assert got.maximum == 15000
    prov = got.provenance()
    assert prov["source_url"].startswith("https://")
    assert prov["retrieved_utc"] == RETRIEVED
    assert prov["doc_last_updated"] == "2026-04-21"
    assert prov["snapshot_sha256"] == brief_snapshot.digest
    assert prov["confidence"] == "OFFICIAL"


def test_a_rule_is_not_a_number(brief_snapshot):
    """The bare `10000` in factory/motion/gates.py is unfalsifiable
    exactly because it is a number with nothing attached. A caller that
    wants the budget has to reach through `.value`, where the URL is
    one attribute away."""
    got = R.rule(brief_snapshot, "mobile.triangles.medium")
    with pytest.raises(TypeError):
        int(got)
    with pytest.raises(TypeError):
        got + 1                                    # noqa: B018


def test_an_unknown_rule_refuses_and_says_what_exists(brief_snapshot):
    """Not a default. A missing rule that read as 0 -- or as None --
    would be a limit nobody set, enforced as a limit somebody set."""
    with pytest.raises(R.RulesError) as exc:
        R.rule(brief_snapshot, "mobile.triangles.perfect")
    assert "defines no rule" in str(exc.value)
    assert "mobile.triangles.medium" in str(exc.value)


def test_official_only_excludes_derived_and_community(tmp_path):
    """DERIVED is this repo reasoning about VRChat's words. A
    compliance claim rests on the words."""
    _write(tmp_path, _doc([
        _row("a.official", 1, "OFFICIAL"),
        # A DERIVED row must name OFFICIAL rows that EXIST in this same
        # snapshot, so the derivation breaks if what it rests on is
        # deleted or downgraded. That is what makes it falsifiable.
        _row("b.derived", 2, "DERIVED", derived_from=["a.official"]),
        _row("c.community", 3, "COMMUNITY"),
        _row("d.unverified", 4, "UNVERIFIED"),
    ]))
    snapshot = R.load_snapshot("rules-2026-09-02", tmp_path)
    assert [r.rule_id for r in R.official_only(snapshot)] == ["a.official"]
    assert [r.rule_id for r in R.unverified(snapshot)] == ["d.unverified"]
    assert R.by_confidence(snapshot) == {
        "OFFICIAL": ["a.official"], "DERIVED": ["b.derived"],
        "COMMUNITY": ["c.community"], "UNVERIFIED": ["d.unverified"],
        # Empty and VISIBLE. A class that vanished when nothing was in
        # it would let a reader conclude the snapshot has no product
        # targets when it simply has none of THIS kind.
        "ENGINEERING_POLICY": []}


def test_by_confidence_keeps_empty_classes_visible(brief_snapshot):
    """A class with no rules shows as `[]` rather than vanishing: a
    missing key reads as 'not applicable', an empty list reads as
    'none, and somebody looked'."""
    split = R.by_confidence(brief_snapshot)
    assert set(split) == set(R.CONFIDENCE)
    assert split["UNVERIFIED"] == []
    assert split["DERIVED"] == ["mobile.design_target.triangles"]


def test_quote_review_pairs_value_and_quote_and_checks_nothing(
        brief_snapshot):
    """Whether a quote supports a value is READING. A regex that
    pretended to decide it would turn an unread citation into a green
    one."""
    review = R.quote_review(brief_snapshot)
    assert len(review) == len(BRIEF_VALUES)
    row = next(r for r in review
               if r["rule_id"] == "mobile.triangles.medium")
    assert row["value"] == {"max": 15000, "unbounded": False,
                            "unit": "triangles"}
    assert row["verbatim_quote"]
    assert row["human_must_read"] is True


# ---------------------------------------------------------------------
# 5. The binding, and staleness by comparison
# ---------------------------------------------------------------------

def test_binding_is_the_shape_a_certificate_already_embeds(
        brief_snapshot):
    block = R.binding(brief_snapshot)
    assert set(block) == {"id", "version", "sha256", "path"}
    assert block["id"] == "rules-2026-09-02"
    assert block["version"] == "1.0.0"
    assert len(block["sha256"]) == 64


def test_the_digest_is_the_repo_digest_and_not_a_sixteenth_one(
        brief_snapshot):
    """This repo carries fifteen canonical-JSON implementations and
    they do not all agree. A local one here would be a second opinion
    wearing the word 'hash'."""
    assert brief_snapshot.digest == contract_digest(brief_snapshot.data)


def test_key_order_does_not_change_the_hash(tmp_path):
    doc = _brief_doc()
    reordered = json.loads(json.dumps(
        {k: doc[k] for k in reversed(list(doc))}))
    assert contract_digest(doc) == contract_digest(reordered)


def test_one_edited_character_makes_every_citing_certificate_stale(
        tmp_path):
    """The point of carrying the sha256 and not only the id: an id
    alone names a moving target."""
    _write(tmp_path, _brief_doc())
    before = R.load_snapshot("rules-2026-09-02", tmp_path)
    cited = R.binding(before)

    edited = _brief_doc()
    for row in edited["rules"]:
        if row["rule_id"] == "mobile.triangles.medium":
            # ONE character inside the typed bound. The row still loads,
            # still validates and still looks entirely ordinary -- and
            # the snapshot digest moves, which is the whole point.
            row["value"] = {"max": 15001, "unbounded": False,
                            "unit": "triangles"}
    _write(tmp_path, edited)
    after = R.load_snapshot("rules-2026-09-02", tmp_path)

    assert after.digest != before.digest
    verdict = R.staleness(cited, after)
    assert verdict["verdict"] == "MUTATED"
    assert "EDITED in place" in verdict["reason"]


def test_a_new_dated_snapshot_makes_the_old_citation_stale(tmp_path):
    _write(tmp_path, _brief_doc("rules-2026-09-02"))
    old = R.load_snapshot("rules-2026-09-02", tmp_path)
    cited = R.binding(old)
    _write(tmp_path, _brief_doc("rules-2027-01-15"))
    verdict = R.staleness(cited, R.latest(tmp_path))
    assert verdict["verdict"] == "STALE"
    assert verdict["current"]["id"] == "rules-2027-01-15"


def test_a_certificate_citing_the_current_snapshot_is_current(
        brief_snapshot):
    verdict = R.staleness(R.binding(brief_snapshot), brief_snapshot)
    assert verdict["verdict"] == "CURRENT"


def test_certificate_block_counts_what_is_actually_citable(
        brief_snapshot):
    block = R.certificate_block(brief_snapshot)
    assert block["rule_count"] == len(BRIEF_VALUES)
    assert block["official_count"] == sum(
        1 for _, _, c, _ in BRIEF_VALUES if c == "OFFICIAL")
    assert block["unverified_count"] == 0
    assert block["snapshot_date"] == "2026-09-02"
    assert block["citable"] is True


# ---------------------------------------------------------------------
# 6. THE VALUES
# ---------------------------------------------------------------------

def _assert_brief_values(snapshot):
    """The assertions that must hold of the fixture AND of the Lead's
    real snapshot. One body, two callers, so the real file cannot drift
    from the brief without a test going red."""
    assert R.rule(snapshot, "unity.editor_version").value == "2022.3.22f1"

    mobile = {name: R.rule(snapshot, f"mobile.triangles.{name}").maximum
              for name in ("excellent", "good", "medium", "poor")}
    assert mobile == {"excellent": 7500, "good": 10000,
                      "medium": 15000, "poor": 20000}

    pc = {name: R.rule(snapshot, f"pc.triangles.{name}").maximum
          for name in ("excellent", "good", "medium", "poor")}
    assert pc["excellent"] == 32000
    # THE LADDER THAT ISN'T. Good, Medium and Poor are ONE number on
    # PC. Anything in this tree that reads them as three descending
    # budgets is reading a ladder VRChat does not publish.
    assert pc["good"] == pc["medium"] == pc["poor"] == 70000
    assert len({pc["good"], pc["medium"], pc["poor"]}) == 1

    # THE TOP RANK IS A BOOLEAN, NOT A WORD. Both platforms. `.maximum`
    # is None and `.unbounded` is True -- a consumer branches on the
    # boolean and never has to ask what type `max` happens to be.
    for platform in ("pc", "mobile"):
        top = R.rule(snapshot, f"{platform}.triangles.very_poor")
        assert top.is_bound
        assert top.unbounded is True
        assert top.maximum is None
        assert top.value["unit"] == "triangles"

    assert R.rule(snapshot, "rig.shoulders.parent").value == "Chest"
    assert R.rule(snapshot, "rig.neck.parent").value == "Chest"
    assert R.rule(snapshot, "rig.hips.is_humanoid_ancestor").value is True
    assert R.rule(
        snapshot, "rig.upperarm.first_listed_child").value == "LowerArm"
    assert R.rule(
        snapshot, "rig.lowerarm.first_listed_child").value == "Hand"

    assert R.rule(snapshot, "scaling.synced_measure").value == "eye_height"
    assert R.rule(snapshot, "scaling.measured_in").value == "t_pose"

    # THE THREE CLASSES, KEPT APART. The published Medium limit, the
    # conclusion drawn from it, and our own product target are three
    # different kinds of statement and exactly one of them is citable.
    published = R.rule(snapshot, "mobile.triangles.medium")
    derived = R.rule(snapshot, "mobile.design_target.triangles")
    policy = R.rule(snapshot, "policy.quest.commercial_target.triangles")

    assert published.confidence == "OFFICIAL" and published.citable
    assert derived.confidence == "DERIVED" and not derived.citable
    assert policy.confidence == "ENGINEERING_POLICY" and not policy.citable

    # The derived conclusion carries the SAME number as the published
    # rank it follows from -- which is precisely why it would be so easy
    # to report one as the other.
    assert derived.maximum == published.maximum == 15000
    # And the policy target is stricter than both, on purpose.
    assert policy.maximum == 10000 and policy.maximum < derived.maximum


def test_the_brief_values_load(brief_snapshot):
    _assert_brief_values(brief_snapshot)


def test_pc_is_not_a_four_step_ladder(brief_snapshot):
    """Given its own test because the plausible reading -- four ranks,
    four budgets -- is wrong, and a wrong budget of 45,000 or 55,000
    would look entirely reasonable in a report."""
    values = [R.rule(brief_snapshot, f"pc.triangles.{n}").maximum
              for n in ("excellent", "good", "medium", "poor")]
    assert values == [32000, 70000, 70000, 70000]
    assert len(set(values)) == 2, (
        "PC publishes TWO triangle budgets, not four")


def test_the_android_design_target_is_medium_not_poor(brief_snapshot):
    """ITS OWN RULE AND ITS OWN TEST, because the looser reading is
    already written down in this tree -- `docs/architecture.md` reasons
    against "Poor (20k)" and `docs/afgen/LB-VR1-PRERIG-AUDIT.md`
    against "Quest Poor is 20,000 triangles".

    Mobile's Minimum Displayed Performance Rank defaults to Medium and
    CANNOT be disabled. So a Poor avatar at 20,000 triangles is not a
    worse-looking avatar: it is an avatar a default-configured mobile
    viewer does not render at all. Building to 20,000 ships something
    nobody sees.
    """
    assert R.rule(
        brief_snapshot,
        "mobile.min_displayed_rank.default").value == "Medium"
    assert R.rule(
        brief_snapshot,
        "mobile.min_displayed_rank.can_be_disabled").value is False

    target = R.rule(brief_snapshot, "mobile.design_target.triangles")
    assert target.maximum == 15000
    assert target.maximum == R.rule(
        brief_snapshot, "mobile.triangles.medium").maximum
    assert target.maximum != R.rule(
        brief_snapshot, "mobile.triangles.poor").maximum

    # DERIVED, not OFFICIAL: the target is this repo's conclusion from
    # two published facts, so it must not be citable as a published
    # rule even though it is the number the factory should build to.
    assert target.confidence == "DERIVED"
    assert target.citable is False
    assert target.rule_id not in [
        r.rule_id for r in R.official_only(brief_snapshot)]


# ---------------------------------------------------------------------
# 7. The Lead's real snapshot, when it exists
# ---------------------------------------------------------------------

def test_authored_snapshot_matches_the_brief():
    """The pin that will fire on the REAL file.

    `contracts/` is LEAD_ONLY and this lane has no network, so it could
    not author the citation itself. The moment the Lead lands a
    snapshot, this test loads it and re-runs every value assertion
    above against it -- so a transcription slip in the authored file is
    a red test rather than a silent new limit.
    """
    if not R.available(REPO_ROOT):
        pytest.skip(
            "no contracts/vrchat/ snapshot in the tree yet: the "
            "citation is LEAD-authored and af-f1-rules had no network")
    snapshot = R.latest(REPO_ROOT)
    _assert_brief_values(snapshot)
    assert R.official_only(snapshot), (
        "the authored snapshot cites nothing OFFICIAL, so no "
        "certificate binding to it can support a compliance claim")


def test_the_authored_snapshot_is_citable_and_every_official_row_quotes():
    """What af-f1-rules could not produce, and said so.

    That lane's own required output reported `official_count 0,
    citable false` -- correctly, because it had no network and would
    not dress 26 remembered numbers as 26 read pages. This is the same
    assertion after the Lead read the five pages: every OFFICIAL row
    now carries a non-empty verbatim quotation, and the block a
    certificate embeds says citable.
    """
    if not R.available(REPO_ROOT):
        pytest.skip("no contracts/vrchat/ snapshot in the tree yet")
    snapshot = R.latest(REPO_ROOT)
    block = R.certificate_block(snapshot)
    assert block["citable"] is True
    assert block["official_count"] >= 30

    for rule in R.official_only(snapshot):
        assert rule.verbatim_quote and rule.verbatim_quote.strip(), (
            f"{rule.rule_id} is OFFICIAL with no quote")
        assert rule.source_url.startswith("https://creators.vrchat.com/"), (
            f"{rule.rule_id} cites {rule.source_url}, which is not a "
            f"VRChat-published page")

    assert R.unverified(snapshot) == (), (
        "the authored snapshot must contain no UNVERIFIED rows: a row "
        "nobody read is not a citation, and it should be absent rather "
        "than present-and-labelled")


# ---------------------------------------------------------------------
# TYPED VALUES -- every new rule driven to REFUSE
#
# af-f1-rules open question 4: "Rule on whether pc.triangles.very_poor
# may carry the string 'unbounded' as a value. The schema this lane
# implements accepts any non-null JSON value, so 'unbounded' passes. A
# consumer that does arithmetic on triangle budgets will get a string
# where it expected an int."
#
# The ruling is below, and every clause of it is shown firing.
# ---------------------------------------------------------------------

def test_a_threshold_may_not_be_the_word_unbounded(tmp_path):
    """THE RULING. The concept survives; the encoding does not."""
    problems = _refusal(tmp_path, _doc([
        _row("pc.triangles.very_poor", "unbounded")]))
    assert any("is the string 'unbounded'" in p for p in problems)
    # The refusal has to TEACH the replacement, or the next author
    # reaches for the same word.
    assert any('"value_kind": "bound"' in p for p in problems)


def test_the_word_is_refused_whatever_its_casing(tmp_path):
    problems = _refusal(tmp_path, _doc([
        _row("pc.triangles.very_poor", "  UNBOUNDED  ")]))
    assert any("may not be a word" in p for p in problems)


def test_an_object_value_must_declare_that_it_is_a_bound(tmp_path):
    """Silence may only ever mean the simple case.

    A dict value with no `value_kind` would make a consumer guess from
    the JSON type it happened to find -- which is the guessing the
    declared kind exists to remove.
    """
    problems = _refusal(tmp_path, _doc([
        dict(_row("a.b", 1), value={"max": 1, "unbounded": False,
                                    "unit": "triangles"})]))
    assert any("must declare 'bound'" in p for p in problems)


def test_a_bound_that_declares_no_ceiling_and_gives_one_is_refused(tmp_path):
    problems = _refusal(tmp_path, _doc([
        _row("a.b", {"max": 15000, "unbounded": True, "unit": "t"})]))
    assert any("unbounded is true but max is" in p for p in problems)


def test_a_bounded_rank_must_say_what_its_ceiling_is(tmp_path):
    problems = _refusal(tmp_path, _doc([
        _row("a.b", {"max": None, "unbounded": False, "unit": "t"})]))
    assert any("unbounded is false but max is null" in p for p in problems)


def test_unbounded_must_be_a_boolean_because_that_is_what_is_branched_on(
        tmp_path):
    problems = _refusal(tmp_path, _doc([
        _row("a.b", {"max": None, "unbounded": "yes", "unit": "t"})]))
    assert any("is not a boolean" in p for p in problems)


def test_a_budget_with_no_unit_is_refused(tmp_path):
    problems = _refusal(tmp_path, _doc([
        _row("a.b", {"max": 1, "unbounded": False, "unit": ""})]))
    assert any("unit" in p and "non-empty" in p for p in problems)


def test_a_family_may_not_mix_scalars_and_bounds(tmp_path):
    """THE CHECK THAT ACTUALLY PROTECTS THE CONSUMER.

    Iterating a ladder and getting four bounds and one scalar is the
    union the typed value was introduced to prevent, and no amount of
    per-row validation can see it -- each row is individually fine.
    """
    problems = _refusal(tmp_path, _doc([
        _row("mobile.triangles.good", {"max": 10000, "unbounded": False,
                                       "unit": "triangles"}),
        _row("mobile.triangles.medium", 15000),
    ]))
    assert any("mixes value_kinds" in p for p in problems)


def test_a_family_may_not_mix_units(tmp_path):
    """A ladder measured in two units is two ladders."""
    problems = _refusal(tmp_path, _doc([
        _row("a.b", {"max": 1, "unbounded": False, "unit": "triangles"}),
        _row("a.c", {"max": 2, "unbounded": False, "unit": "bones"}),
    ]))
    assert any("mixes units" in p for p in problems)


def test_asking_a_scalar_whether_it_is_unbounded_refuses(brief_snapshot):
    """Answering False would hide the caller's mistake."""
    version = R.rule(brief_snapshot, "unity.editor_version")
    assert version.is_bound is False
    with pytest.raises(R.RulesError):
        _ = version.unbounded
    with pytest.raises(R.RulesError):
        _ = version.maximum


# ---------------------------------------------------------------------
# THE THREE CLASSES -- each obligation shown firing
# ---------------------------------------------------------------------

def test_an_engineering_policy_row_must_name_its_owner(tmp_path):
    """A target with no owner and no reason reads exactly like a
    published limit, which is the confusion the class exists to end."""
    problems = _refusal(tmp_path, _doc([
        dict(_row("policy.x.y", 1, "ENGINEERING_POLICY"),
             policy_owner="")]))
    assert any("must name policy_owner" in p for p in problems)


def test_an_engineering_policy_row_must_state_its_rationale(tmp_path):
    problems = _refusal(tmp_path, _doc([
        dict(_row("policy.x.y", 1, "ENGINEERING_POLICY"),
             policy_rationale="   ")]))
    assert any("must name policy_rationale" in p for p in problems)


def test_an_engineering_policy_row_may_not_carry_a_quote(tmp_path):
    """A quote would attribute OUR decision to VRChat."""
    problems = _refusal(tmp_path, _doc([
        dict(_row("policy.x.y", 1, "ENGINEERING_POLICY"),
             verbatim_quote="VRChat requires 10,000 triangles")]))
    assert any("would attribute our decision to them" in p
               for p in problems)


def test_a_policy_row_is_never_citable(tmp_path):
    _write(tmp_path, _doc([
        _row("a.official", 1, "OFFICIAL"),
        _row("policy.x.y", 2, "ENGINEERING_POLICY")]))
    snapshot = R.load_snapshot("rules-2026-09-02", tmp_path)
    assert [r.rule_id for r in R.official_only(snapshot)] == ["a.official"]
    assert R.rule(snapshot, "policy.x.y").citable is False


def test_a_derived_row_must_state_its_derivation(tmp_path):
    problems = _refusal(tmp_path, _doc([
        _row("a.official", 1, "OFFICIAL"),
        dict(_row("b.derived", 2, "DERIVED", derived_from=["a.official"]),
             derivation="")]))
    assert any("must state the derivation in words" in p
               for p in problems)


def test_a_derived_row_must_name_the_rows_it_rests_on(tmp_path):
    problems = _refusal(tmp_path, _doc([
        dict(_row("b.derived", 2, "DERIVED"), derived_from=[])]))
    assert any("must name the rule_ids it was computed from" in p
               for p in problems)


def test_a_derivation_naming_a_rule_that_is_not_here_is_refused(tmp_path):
    """`derived_from` is decoration unless the reference is checked."""
    problems = _refusal(tmp_path, _doc([
        _row("b.derived", 2, "DERIVED", derived_from=["nowhere.at.all"])]))
    assert any("not a rule in this snapshot" in p for p in problems)


def test_a_conclusion_may_not_rest_on_an_unverified_row(tmp_path):
    """A guess resting on a guess.

    This is the rule that keeps DERIVED meaningful: the whole claim of
    a derived row is that it FOLLOWS from published words, so every row
    it names has to be one somebody actually read.
    """
    problems = _refusal(tmp_path, _doc([
        _row("a.unverified", 1, "UNVERIFIED"),
        _row("b.derived", 2, "DERIVED", derived_from=["a.unverified"])]))
    assert any("may only be derived from OFFICIAL rows" in p
               for p in problems)


def test_downgrading_a_cited_row_breaks_the_conclusion_resting_on_it(
        tmp_path):
    """The falsifiability check, driven both ways.

    The same two rows pass while the source is OFFICIAL and refuse the
    moment it is downgraded -- so a later snapshot that softens a
    citation cannot leave a conclusion standing on it.
    """
    good = _doc([
        _row("a.official", 1, "OFFICIAL"),
        _row("b.derived", 2, "DERIVED", derived_from=["a.official"])])
    assert _problems(good) == []

    downgraded = _doc([
        _row("a.official", 1, "COMMUNITY"),
        _row("b.derived", 2, "DERIVED", derived_from=["a.official"])])
    assert any("may only be derived from OFFICIAL rows" in p
               for p in _problems(downgraded))
