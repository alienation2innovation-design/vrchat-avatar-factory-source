"""AF-R14 / Z31 -- the derived status reader.

WHAT THESE TESTS ARE FOR. A status reader is trivially easy to write
badly: hardcode the numbers you were told to produce, and every test
passes forever while the report describes a tree that no longer exists.
That is the defect wearing a different hat, and it is the thing this
suite is built to catch.

So the load-bearing tests here are the NEGATIVE CONTROLS. Each one
takes a claim the report makes and drives it to failure:

  * `fact()` must REFUSE a value with no evidence pointer, or the
    pointer discipline is a convention rather than a mechanism.
  * the four FALSE flags must go TRUE when their certifier says PASS.
    A flag that reads FALSE because someone typed FALSE is worthless,
    and testing only that it is FALSE today cannot tell the two apart.
  * `core_bones` must come from the module's evaluated bone SET, so a
    test proves it against the set rather than against the literal 48.
  * a supersession the tree cannot evidence must be DROPPED, not
    asserted.

The rest assert the separations the report exists to preserve: visual
is not physical, core is not total, promotion is not publication.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import current_status as CS

REPO_ROOT = Path(__file__).resolve().parents[3]
AVATAR = "lord-zyvrax"


@pytest.fixture(scope="module")
def report():
    return CS.current_status(REPO_ROOT, AVATAR)


# ---------------------------------------------------------------------
# the pointer discipline -- the module's only real invariant
# ---------------------------------------------------------------------

def test_a_value_with_no_evidence_pointer_is_refused():
    """THE negative control. If this passes, nothing else here matters."""
    with pytest.raises(CS.EvidenceRefused):
        CS.fact(48, status=CS.PASS, why="because I said so", evidence=[])


def test_even_an_absence_needs_a_pointer():
    with pytest.raises(CS.EvidenceRefused):
        CS.unmeasured("nothing measured it", [])


def test_a_pointer_needs_both_a_kind_and_a_ref():
    with pytest.raises(CS.EvidenceRefused):
        CS.pointer("", "somewhere")
    with pytest.raises(CS.EvidenceRefused):
        CS.pointer("source_file", "")


def test_an_unknown_status_is_refused():
    with pytest.raises(CS.EvidenceRefused):
        CS.fact(1, status="GREEN", why="looks fine",
                evidence=[CS.pointer("derived", "x")])


def test_every_fact_in_a_real_report_carries_a_pointer(report):
    """Swept mechanically, so a new unsourced section cannot slip in."""
    unsourced = [path for path, row in CS._flat(report)
                 if not row["evidence"]]
    assert unsourced == [], (
        f"these values have no evidence pointer: {unsourced}")


def test_every_pointer_names_a_kind_and_a_ref(report):
    bad = []
    for path, row in CS._flat(report):
        for ptr in row["evidence"]:
            if not ptr.get("kind") or not ptr.get("ref"):
                bad.append((path, ptr))
    assert bad == []


def test_the_report_is_json_serialisable(report):
    """It is a MACHINE-readable report or it is not a report."""
    text = json.dumps(report, sort_keys=True, default=str)
    assert json.loads(text)["schema"] == CS.SCHEMA


# ---------------------------------------------------------------------
# the four flags -- derived, and proven derived
# ---------------------------------------------------------------------

#: All four were FALSE when this reader was written, hours ago. Two of
#: them moved on 2026-09-05 -- by work, not by assertion -- and keeping
#: the tuple as one undifferentiated list would have made a real
#: measured change look like a broken test.
ALL_FLAGS = ("WORKFLOW_AUTHORITATIVE", "unattended_blender_trustworthy",
             "LOOP_PRODUCTION_PROVEN", "CLOSED_LOOP_AUTONOMY_READY")

#: Still FALSE. `WORKFLOW_AUTHORITATIVE` because 0 of 37 declared stages
#: satisfy all nine compiler proofs; `CLOSED_LOOP_AUTONOMY_READY`
#: because it is the conjunction and that one is in it.
FALSE_FLAGS = ("WORKFLOW_AUTHORITATIVE", "CLOSED_LOOP_AUTONOMY_READY",
               "unattended_blender_trustworthy",
               # REVERTED 2026-09-05, second reversion of the day, and
               # for the same reason as the first: a derived fact was
               # standing in for an observation. The ten
               # REQUIRED_REHEARSAL_FACTS all hold for run
               # 20260905T141512Z. They are not ruling sec 5's six
               # conditions, and nothing had ever mapped one list onto
               # the other. Three conditions have no witnessing event:
               # "the implementation is complete" and "its tests pass"
               # are properties of the tree and of a pytest exit code
               # that no chronicle event cites, and "restart recovery is
               # exercised" is contradicted by the run it claims.
               "LOOP_PRODUCTION_PROVEN")

#: TRUE, on evidence, and named with what earned it. Either can go back
#: to FALSE and must be allowed to: the census is a ratchet on coverage,
#: not a latch on the flag.
#: `unattended_blender_trustworthy` WAS HERE AND WAS REVERTED the same
#: day. The census that flipped it is clean -- 0 of 73 writers outside
#: an owned launcher, from 29 -- and a clean census is a reachability
#: argument, not an observation. No chronicle event records a production
#: Blender transaction running inside an owned lease, so the requirement
#: is UNMEASURED and the flag is FALSE. A derived count is not evidence.
TRUE_FLAGS = {}
#: EMPTY, and that is the measurement. `LOOP_PRODUCTION_PROVEN` was the
#: last entry here. The rehearsal did run and its facts do re-derive --
#: that work stands and is not being thrown away. What it does not do is
#: witness a supervisor that died and came back:
#: `rehearsal._restart_recovery` builds a fresh `Chronicle` OBJECT in the
#: running process and says so in its own docstring, the only killed pid
#: in the run is the lane-c worker the rehearsal was written to kill, and
#: `relaunched_nothing` is derived from repeated `logical_key`s -- a key
#: with a per-purpose suffix, so the same lane launched twice never
#: collides. Run 20260905T141512Z launches `lane-d-refill` twice and
#: reports `relaunched_nothing: true`. The fact cannot see the failure it
#: is named after.


@pytest.mark.parametrize("name", FALSE_FLAGS)
def test_the_unearned_flags_are_still_false(report, name):
    row = report["flags"][name]
    assert row["value"] is False, f"{name} must not be green: {row['why']}"
    assert row["status"] == CS.FAIL


@pytest.mark.parametrize("name", sorted(TRUE_FLAGS))
def test_the_earned_flags_are_true_and_say_why(report, name):
    """A flag that flipped must carry the evidence that flipped it.

    This is not "assert True". If either of these goes back to FALSE the
    test fails and the reason is in `why` -- which is the behaviour
    wanted, because a regression here means a Blender writer escaped its
    transaction or the rehearsal receipt stopped reconstructing.
    """
    row = report["flags"][name]
    assert row["value"] is True, row["why"]
    assert row["status"] == CS.PASS
    assert row["evidence"], "a flag that went green with no pointer"


@pytest.mark.parametrize("name", ALL_FLAGS)
def test_the_four_flags_carry_a_pointer(report, name):
    assert report["flags"][name]["evidence"]


def test_full_autonomy_is_not_implied_by_the_two_that_moved(report):
    """The conjunction still fails, and that is the whole design.

    Two of four autonomy gates passing is two of four. A reader that let
    `CLOSED_LOOP_AUTONOMY_READY` drift true on partial evidence would be
    the false-green this repository exists to refuse.
    """
    closed = report["flags"]["CLOSED_LOOP_AUTONOMY_READY"]
    assert closed["value"] is False
    assert "WORKFLOW_AUTHORITATIVE" in closed["why"]


def test_the_supervisor_flags_would_go_true_if_the_certifier_said_pass(
        monkeypatch):
    """The control that separates DERIVED from HARDCODED.

    If these flags were literals, this test would fail: the certifier is
    replaced with one that passes everything and the flags must follow
    it. Asserting only that they are FALSE today cannot tell a derived
    FALSE from a typed one.
    """
    from factory.supervisor import certification as C

    def all_pass(repo_root=".", avatar_id=AVATAR):
        return {
            "schema": C.SCHEMA, "verdict": C.CERTIFIED, "blocking": [],
            "requirements": [
                {"requirement": "BLENDER_TRANSACTIONS_OWNED",
                 "status": C.PASS, "why": "stub"},
                {"requirement": "LOOP_PRODUCTION_PROVEN",
                 "status": C.PASS, "why": "stub"},
                {"requirement": "ORCHESTRATION_INVARIANTS",
                 "status": C.PASS, "why": "stub"},
            ],
        }

    monkeypatch.setattr(C, "certify", all_pass)
    sections = {"workflow_compiler_authority": {
        "WORKFLOW_AUTHORITATIVE": CS.fact(
            True, status=CS.PASS, why="stub",
            evidence=[CS.pointer("derived", "stub")])}}
    out = CS.flags(REPO_ROOT, AVATAR, sections)

    assert out["unattended_blender_trustworthy"]["value"] is True
    assert out["LOOP_PRODUCTION_PROVEN"]["value"] is True
    assert out["CLOSED_LOOP_AUTONOMY_READY"]["value"] is True


def test_closed_loop_autonomy_fails_closed_on_one_bad_input(monkeypatch):
    """One FAIL anywhere keeps the conjunction FALSE."""
    from factory.supervisor import certification as C

    def one_fail(repo_root=".", avatar_id=AVATAR):
        return {
            "schema": C.SCHEMA, "verdict": C.NOT_CERTIFIED,
            "blocking": ["LOOP_PRODUCTION_PROVEN"],
            "requirements": [
                {"requirement": "BLENDER_TRANSACTIONS_OWNED",
                 "status": C.PASS, "why": "stub"},
                {"requirement": "LOOP_PRODUCTION_PROVEN",
                 "status": C.FAIL, "why": "stub"},
                {"requirement": "ORCHESTRATION_INVARIANTS",
                 "status": C.PASS, "why": "stub"},
            ],
        }

    monkeypatch.setattr(C, "certify", one_fail)
    sections = {"workflow_compiler_authority": {
        "WORKFLOW_AUTHORITATIVE": CS.fact(
            True, status=CS.PASS, why="stub",
            evidence=[CS.pointer("derived", "stub")])}}
    out = CS.flags(REPO_ROOT, AVATAR, sections)

    assert out["CLOSED_LOOP_AUTONOMY_READY"]["value"] is False
    assert "LOOP_PRODUCTION_PROVEN" in out[
        "CLOSED_LOOP_AUTONOMY_READY"]["why"]


def test_unmeasured_is_not_a_pass(monkeypatch):
    """A certifier that cannot run leaves the flag FALSE, never True."""
    from factory.supervisor import certification as C

    def explode(repo_root=".", avatar_id=AVATAR):
        raise RuntimeError("the census could not run here")

    monkeypatch.setattr(C, "certify", explode)
    sections = {"workflow_compiler_authority": {
        "WORKFLOW_AUTHORITATIVE": CS.fact(
            True, status=CS.PASS, why="stub",
            evidence=[CS.pointer("derived", "stub")])}}
    out = CS.flags(REPO_ROOT, AVATAR, sections)

    assert out["unattended_blender_trustworthy"]["status"] == CS.UNMEASURED
    assert out["CLOSED_LOOP_AUTONOMY_READY"]["value"] is False


def test_creation_ready_is_not_conflated_with_autonomy(report):
    """Two INDEPENDENT certifications, and the report says so."""
    creation = report["sections"]["creation_system_readiness"]
    assert creation["certification"]["status"] == CS.PASS
    assert report["flags"]["CLOSED_LOOP_AUTONOMY_READY"]["value"] is False
    assert "INDEPENDENT" in report["flags"]["independent_certifications"]


# ---------------------------------------------------------------------
# the bone counts -- the stale-fact test
# ---------------------------------------------------------------------

def test_core_bones_comes_from_the_evaluated_bone_set_not_a_literal():
    """Proven against the module's own set, never against the number 48.

    If someone changes `FINGERS` or the bone table, this test moves with
    the tree. A test asserting `== 48` would keep passing on a rig that
    no longer had 48 bones, which is the failure mode.
    """
    module = CS._load_skeleton_v2(REPO_ROOT)
    expected = len(module.BONE_NAMES_V2)
    row = CS.skeleton(REPO_ROOT, AVATAR, [])["core_bones"]
    assert row["value"] == expected
    assert row["evidence"][0]["ref"] == CS.SKELETON_V2.as_posix()
    assert row["evidence"][0]["sha256"]


def test_core_bones_agrees_with_the_frozen_four_digit_arithmetic():
    """24 non-finger bones + 4 digits x 3 joints x 2 sides.

    Four digits is owner-permanent, so the arithmetic is checked rather
    than the total.
    """
    module = CS._load_skeleton_v2(REPO_ROOT)
    assert len(module.FINGERS) == 4
    assert len(module.BONE_NAMES_V2) == 24 + len(module.FINGERS) * 3 * 2


def test_core_bones_is_scoped_and_never_offered_as_this_avatars_core(report):
    """48 is the frozen `vrchat-humanoid-v2` contract, not Zyvrax's rig."""
    core = report["skeleton"]["core_bones"]
    assert "SCOPE" in core["why"]
    assert "vrchat-humanoid-v2" in core["why"]


def test_this_avatars_core_count_is_unmeasured_because_it_was_withdrawn(
        report):
    """The plan says core_bones == 48; the tree says that is another rig.

    `contracts/avatar-parity/lord-zyvrax.json` nulled `core_bone_count`
    in 1.1.0 with the reason recorded in the file. The reader reports
    that WITHDRAWAL rather than quietly serving 48 as this avatar's
    core.
    """
    row = report["skeleton"]["core_bones_for_this_avatar"]
    assert row["value"] is None
    assert row["status"] == CS.UNMEASURED
    assert "WRONG CHARACTER" in row["why"].upper()
    assert row["evidence"][0]["kind"] == "contract"


def test_total_bones_is_measured_and_bound_to_a_generation(report):
    row = report["skeleton"]["total_bones"]
    assert row["value"] == 59
    kinds = {p["kind"] for p in row["evidence"]}
    assert "evidence_artifact" in kinds
    artifact = next(p for p in row["evidence"]
                    if p["kind"] == "evidence_artifact")
    assert artifact["sha256"], "the cited evidence file must re-hash here"


def test_the_cited_bone_evidence_file_still_hashes_to_what_is_recorded():
    """A citation nobody re-derives is a citation to nothing."""
    import hashlib
    events = CS.read_events(REPO_ROOT, AVATAR)
    checked = 0
    for event in events:
        if event.get("logical_key") != "evidence:z-blender-1":
            continue
        for artifact in event.get("output_artifacts") or []:
            path = REPO_ROOT / artifact["path"]
            if not path.is_file():
                continue
            live = hashlib.sha256(path.read_bytes()).hexdigest()
            assert live == artifact["sha256"], artifact["path"]
            checked += 1
    assert checked, "no committed evidence artifact was checkable"


def test_core_and_total_are_never_collapsed(report):
    assert "different rigs" in report["skeleton"]["do_not_collapse_these"]


# ---------------------------------------------------------------------
# the ten sections stay ten
# ---------------------------------------------------------------------

TEN = ("creation_system_readiness", "workflow_compiler_authority",
       "technical_candidate", "visual", "physical_qa", "platform_parity",
       "rights", "promotion", "publish", "known_defects")


def test_all_ten_sections_are_reported_separately(report):
    assert tuple(report["sections"]) == TEN
    assert len(set(TEN)) == 10


def test_visual_and_physical_are_separate_answers(report):
    """APPROVE_VISUAL never implies PHYSICAL_QA_PASS, and vice versa."""
    visual = report["sections"]["visual"]
    physical = report["sections"]["physical_qa"]
    assert visual["visual_verdict"]["value"] == "REJECT_VISUAL"
    assert physical["answered"]["value"] >= 0
    assert "no gate in this factory is visual" in visual["gary_is_the_gate"]
    assert "not a substitute" in physical["not_a_substitute"] or \
        "never substitutes" in physical["not_a_substitute"]


def test_the_visual_verdict_is_resolved_through_verdict_py(report):
    """One admission authority. This module reads it; it never re-derives."""
    kinds = [p["ref"] for p in report["sections"]["visual"]["state"]["evidence"]]
    assert "factory/chronicle/verdict.py::state_of" in kinds


def test_a_verdict_on_unverifiable_evidence_is_flagged_not_counted(report):
    """SESSION_TRANSCRIPT is admitted as REPORTED and never as VERIFIED."""
    row = report["sections"]["visual"]["verdicts_on_unverifiable_evidence"]
    assert row["value"] >= 1
    assert row["status"] == CS.UNMEASURED


def test_the_shipped_head_has_no_post_authoring_visual_approval(report):
    row = report["sections"]["visual"]["head_post_authoring_approval"]
    assert row is not None and row["status"] == CS.UNMEASURED


def test_physical_qa_separates_requests_from_answers(report):
    """31 asked, 1 answered. An unanswered request is not a pass."""
    physical = report["sections"]["physical_qa"]
    assert physical["requested"]["value"] > physical["answered"]["value"]


def test_the_only_physical_answer_does_not_bind_to_the_current_master(report):
    """The exact substitution PRE-HUMAN-TEST-GATE exists to refuse.

    The one PASS was measured on generation `b8f1ac698a6b`; the master
    carried today is `7fb2dbdbed07`. Reporting that PASS as the
    candidate's physical status would be certifying a different build.
    """
    physical = report["sections"]["physical_qa"]
    generation = report["sections"]["technical_candidate"][
        "generation"]["value"]
    assert physical["binding_to_current_generation"]["value"] == 0
    assert physical["binding_to_current_generation"]["status"] == \
        CS.UNMEASURED
    assert all(row["generation"] != generation for row in physical["results"])


def test_platform_parity_answers_windows_and_android_separately(report):
    parity = report["sections"]["platform_parity"]
    assert parity["Windows"]["platform_built"]["value"] >= 1
    assert parity["Android"]["platform_built"]["value"] == 0
    assert parity["Android"]["platform_built"]["status"] == CS.UNMEASURED


def test_android_absence_is_not_read_as_parity(report):
    parity = report["sections"]["platform_parity"]
    assert "not version parity" in parity["never_collapse"]


def test_rights_reports_commercial_clearance_on_its_own(report):
    rights = report["sections"]["rights"]
    assert rights["position"]["value"] == "OWNED_ORIGINAL"
    assert rights["commercial_use_cleared"]["value"] is False
    assert rights["commercial_use_cleared"]["status"] == CS.FAIL


def test_promotion_is_not_offered_as_approval(report):
    assert "not approval" in report["sections"]["promotion"]["not_a_claim"]


def test_nothing_is_published_and_no_live_server_evidence_exists(report):
    publish = report["sections"]["publish"]
    assert publish["published"]["value"] is False
    assert publish["published"]["status"] == CS.UNMEASURED
    assert publish["live_server_evidence"]["value"] is False


def test_known_defects_come_from_the_masters_own_promotion_record(report):
    defects = report["sections"]["known_defects"]
    assert defects["open_gates"]["value"] >= 1
    assert "thumb_opposition" in defects["gates"]
    assert defects["gates"]["thumb_opposition"]["status"] == CS.RED


def test_an_unmeasured_gate_is_not_reported_as_passing(report):
    for name, row in report["sections"]["known_defects"]["gates"].items():
        assert row["status"] in (CS.RED, CS.UNMEASURED), name


# ---------------------------------------------------------------------
# supersession -- asserted only when the tree can evidence it
# ---------------------------------------------------------------------

def test_a_superseded_figure_still_quoted_live_is_reported_red(report):
    """52.7458 is superseded AND still quoted in the open-gate record."""
    rows = report["sections"]["known_defects"]["superseded_figures"]
    row = rows["thumb_pinch_gap_mm=52.7458"]
    assert row["status"] == CS.RED
    assert row["evidence"][0]["kind"] == "supersession_note"
    assert row["evidence"][0]["sha256"]


def test_a_supersession_with_no_committed_note_is_dropped(tmp_path):
    """The negative control on the supersession registry.

    An entry whose note is not in the tree must not be asserted -- it
    would be prose about a number nobody can find, which is the defect
    this module exists to remove.
    """
    out = CS._supersessions(tmp_path, {"thumb_opposition":
                                       "RED thumb_pinch_gap_mm 52.7458"})
    row = out["thumb_pinch_gap_mm=52.7458"]
    assert row["status"] == "REGISTRY_ENTRY_DROPPED"
    assert row["looked_at"]


def test_the_supersession_notes_named_by_the_registry_exist():
    for paths in CS.SUPERSESSION_NOTES.values():
        assert any((REPO_ROOT / p).is_file() for p in paths)


# ---------------------------------------------------------------------
# the reader is a READER
# ---------------------------------------------------------------------

def test_reading_the_status_does_not_mutate_the_chronicle():
    """A status read appends nothing, ever."""
    events = REPO_ROOT / "chronicle" / AVATAR / "events.jsonl"
    before = events.read_bytes()
    CS.current_status(REPO_ROOT, AVATAR)
    assert events.read_bytes() == before


def test_reading_the_status_leaves_sys_path_unchanged():
    """`_load_skeleton_v2` must clean up after itself."""
    import sys
    before = list(sys.path)
    CS.current_status(REPO_ROOT, AVATAR)
    assert sys.path == before


def test_the_head_sha_names_this_tree():
    """Derived with an explicit cwd, so it cannot name the caller's tree."""
    report = CS.current_status(REPO_ROOT, AVATAR)
    assert report["head_sha"] and len(report["head_sha"]) == 40
    assert report["repo_root"] == str(REPO_ROOT)


def test_a_missing_avatar_reports_unmeasured_rather_than_crashing(tmp_path):
    """An empty tree is UNMEASURED everywhere and green nowhere."""
    out = CS.current_status(tmp_path, "no-such-avatar")
    statuses = {row["status"] for _, row in CS._flat(out["sections"])}
    assert CS.PASS not in statuses, (
        "an empty tree produced a PASS, which is a fabricated green")


# ---------------------------------------------------------------------
# the human rendering
# ---------------------------------------------------------------------

def test_render_is_ascii_so_a_windows_console_cannot_swallow_it(report):
    """A UnicodeEncodeError in a reporter replaces the thing it reports.

    `tools/af/runner.py` has already lost a real exit code that way, so
    the rendering is held to ASCII rather than trusted to the console
    code page.
    """
    text = CS.render(report)
    text.encode("ascii")
    text.encode("cp1252")


def test_render_shows_every_flag_and_says_unmeasured_is_not_a_pass(report):
    text = CS.render(report)
    for name in FALSE_FLAGS:
        assert name in text
    assert "UNMEASURED is not a pass" in text
    assert "approves nothing" in text


def test_the_cli_exits_zero_and_prints_json_on_demand(capsys):
    assert CS.main(["--repo-root", str(REPO_ROOT), "--avatar", AVATAR,
                    "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == CS.SCHEMA
    assert payload["avatar_id"] == AVATAR


def test_the_cli_exits_zero_even_though_the_status_is_red(capsys):
    """`print the status` must not be a failing command on a red tree."""
    assert CS.main(["--repo-root", str(REPO_ROOT), "--avatar", AVATAR]) == 0
    assert "RED" in capsys.readouterr().out
