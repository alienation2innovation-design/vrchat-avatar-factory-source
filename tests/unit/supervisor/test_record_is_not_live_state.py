"""RECORD != LIVE STATE. The named regression category, with fixtures.

    Records are evidence. Live state is always DERIVED.

Gary's rule, ratified 2026-09-06 after one session produced three
instances of the same bug in three different modules. Every one of them
read a statement about what the RECORDS CONTAIN as a statement about
what is TRUE NOW:

  * a verdict with no `lane_collected` row       -> "there is work"
  * a request with no durable verdict            -> "Gary owes an answer"
  * a `human_decisions_outstanding` list with
    items in it                                  -> "a human is blocking"
  * a `supersedes` field                         -> "this never happened"
  * a lane's `blockers[]` note                   -> nothing at all
  * a `subject.sha256` that no longer matches    -> "the log was edited"

Fixing each one moved the phantom to the next, which is what marks it as
a CLASS rather than six bugs. The eighth commit of that run is the proof
the class is real and not merely tidy: `af-lead` itself reported "the
board is finished; nothing is left to do" while the whole limb pipeline
waited on a ruling nobody could see.

WHAT A DERIVATION OWES. A reader may not conclude current truth from one
record. It must JOIN that record against the live DAG, the current
lineage, the supersession state, the standing human verdicts, the
dependency edges and the workflow authority -- and where no honest join
exists, it reports NOTHING rather than guessing in either direction.

WHY THE FIXTURES ARE NEGATIVE. Each one is a record that WOULD have
fooled the code before, asserted to no longer fool it. A positive test
("the derivation works") passes just as happily against a reader that
believes every record it sees; only the negative fixture fails.

This module is the category's HOME, not the whole of it. The detailed
proofs live beside the modules they constrain --
`test_refill_classification.py`, `test_supersession_scope.py`,
`test_lane_blockers.py` -- and `test_every_class_has_a_negative_fixture`
below keeps this category from silently shrinking.
"""
from __future__ import annotations

import hashlib
import json
import re

import pathlib

import pytest

from factory.chronicle import verdict as V
from factory.chronicle.writer import Chronicle
from factory.supervisor import board as B
from factory.supervisor import refill as R
from factory.supervisor import verdict as SV
from tools.af import frontier

#: The real tree. Three fixtures below read the CANONICAL
#: chronicle on purpose: the five prose rows are live history,
#: and a synthetic copy of them would prove only that a synthetic
#: copy parses.
REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

pytestmark = pytest.mark.record_not_live


#: The record classes this category covers. A class here with no
#: `test_<class>__*` function fails `test_every_class_has_a_negative_
#: fixture`, so the category cannot lose a member quietly.
RECORD_CLASSES = {
    "manifest_blend_source_read_as_the_candidate":
        "a manifest's `avatar.blend_source`. Says which .blend the manifest "
        "was LAST POINTED AT; says nothing about which candidate Unity "
        "just measured, because the verify chain re-pointed the FBX, the "
        "textures and the export record and never this field. "
        "`avatar motion-probe` files the Unity humanoid sweep under "
        "sha256(blend_source), so every Replay R1 candidate after the "
        "first had its sweep filed under db4d9fe4 -- the first prepared "
        "candidate -- while `rigpose_facts` filed the same candidate's "
        "rest-pose facts under its own sha. Which file a manifest names "
        "and which candidate is under test are different questions "
        "until the same step answers both. Found 2026-09-27.",
    "avatar_id_read_as_the_anatomy_contract_name":
        "a manifest's `avatar.id`. Says which MANIFEST this is; says "
        "nothing about which anatomy contract governs the body, because "
        "a lineage that is not its own product (`lord-z-replay-r1`, a "
        "verification build of product lord-z) has no contract of its "
        "own name and the manifest schema gives it `rig.anatomy_contract` "
        "to say whose it uses. `certify-motion` resolved the id literally "
        "and was BLOCKED with 'no anatomy contract at contracts/anatomy/"
        "lord-z-replay-r1.json' while the Unity hand probe, reading the "
        "declaration, drove lord-z's five digits on the same manifest. "
        "A manifest's name and its body's contract are different "
        "questions. Found 2026-09-27.",
    "stage_receipt_is_not_the_final_receipt":
        "a receipt file at the path a component run will adopt. Says that "
        "SOMETHING wrote there; says nothing about whether the runner "
        "adopted a candidate. The runner used to hand the stage its own "
        "final receipt path as job['receipt'], so the stage's claim (what "
        "the launch boundary's postflight judges) and the runner's "
        "adoption were one path, and an exclusive create decided which "
        "one won. Found 2026-09-25; the stage now writes "
        "<staging>/stage-receipt.json and the final receipt binds it by "
        "sha256 with the postflight verdict.",
    "plan_authorizes_any_action":
        "an OPEN plan whose receipt binds the product, lineage, final target "
        "and the parent subject's sha256. Says that the plan may write FROM "
        "that subject; says nothing about WHICH action, region, construction "
        "source or derivation it authorised -- a plan opened for the Meshy "
        "cuff transfer let wrist-separate-cuff launch on the same d45 "
        "subject. Measured 2026-09-25; a plan now binds per-action work "
        "derived from avatar-projects/<id>/PROJECT.json.",
    "refusal_scoped_to_one_artifact_read_as_scoped_to_a_lineage":
        "a visual refusal measured on ONE named artifact. Says that THAT "
        "artifact's geometry was refused; says nothing about any other "
        "candidate in the same category, because the reviewer saw one "
        "set of boards. Measured: MESH_VISUAL_REUSE: REFUSED is recorded "
        "inside a provenance record whose own `candidate` field is the "
        "expedited rigged blend 7f33522a3c39, and was then written into "
        "budget.json and the Phase-2 plan as a statement about 'the "
        "existing candidate hands' -- a category that silently includes "
        "the P-8k candidates Gary had SELECTED and never reviewed.",
    "unmeasured_in_one_record_read_as_unmeasured_everywhere":
        "a contract field reading UNMEASURED. Says that ONE INSTRUMENT, "
        "in one window, could not resolve it; says nothing about whether "
        "the avatar has that measurement, because a later binding record "
        "of the same subject and lineage may carry it -- and a different "
        "question is being asked when a horizontal slab is replaced by a "
        "search along the limb axis. Measured: foundation.json records "
        "wrist-left UNMEASURED while pre-authoring-geometry.json, BINDS, "
        "same lineage, same approved GLB, seven days later, carries the "
        "station, normal, centroid and 24 digest-bound points.",
    "rule_rows_read_as_outcome_count":
        "the length of a correction record's rows, or of an array named "
        "for an outcome such as `reverted`, read as the number of times "
        "something was DONE. Says how many rows the record holds; says "
        "nothing about how many rules were APPLIED, because a row whose "
        "rule is None is a cluster nothing was ever tried on, and an "
        "array named `reverted` may carry those rows too. Measured on "
        "lord-z-rigbody-20260922T102726Z: 15 rows, 13 applications, 12 "
        "reverted, 1 kept -- reported as \"14 of 15\".",
    "agent_authored_shown_claim":
        "an agent writing `shown_to_gary: true`, or an evidence string "
        "like \"embedded inline\". Says an AGENT CLAIMED it displayed "
        "an image; says nothing about whether Gary ever saw one, "
        "because the agent writing the record is the same agent whose "
        "compliance the record would prove.",
    "historical_candidate_refuses_the_present":
        "a rejected candidate's surviving files, receipts and directory "
        "name. Says what was built and refused once; says nothing about "
        "what the current operation is building, and preserved evidence "
        "must not refuse a build it has nothing to do with.",
    "self_reported_measurement":
        "a fact naming its own method, like `{\"counted_by\": "
        "\"ray_crossings\", \"instances\": 1}`. Says a caller "
        "supplied a method AND an answer; says nothing about whether "
        "any instrument ran.",
    "stale_verdict":
        "an admitted verdict with no lane_collected row. Says the "
        "verdict was never ACTED ON; says nothing about whether acting "
        "on it is possible now.",
    "old_blocker":
        "a `blockers[]` note in a delivered lane's result. Says what "
        "stopped that lane on that day; says nothing about who can "
        "clear it now, unless the lane declared it.",
    "superseded_candidate":
        "a `supersedes` edge. Says a later event CLAIMS to overtake an "
        "earlier one; whether the claim is honored depends on who wrote "
        "each, and the scheduling half and the admission half are "
        "different questions.",
    "missing_result_row":
        "a request with no verdict bound to it. Says the factory has no "
        "record of an answer; says nothing about whether a human "
        "answered.",
    "stale_subject_hash":
        "a `subject.sha256` that no longer matches its file. Says what "
        "bytes the event measured; says nothing about tampering.",
    "non_empty_decision_list":
        "a `human_decisions_outstanding` list with entries in it. Says "
        "decisions were RAISED; says nothing about whether any blocks.",
    "quantised_digest_across_a_round_trip":
        "a weight-field digest that differs after a float32 probe round "
        "trip. Says the QUANTISED values landed in different buckets; "
        "says nothing about whether the field changed, because a value "
        "sitting on a quantum boundary flips on noise far smaller than "
        "the quantum itself.",
    "planning_doc_without_artifacts":
        "a node marked DELIVERED whose evidence is a DOCUMENT while its "
        "required ARTIFACTS are absent from disk. Says a plan was "
        "written; says nothing about whether the thing the plan "
        "describes exists, and a different question is exactly what it "
        "gets read as.",
    "driver_verdict_from_exit_code":
        "a driver's `stage_outcome: PASS`, derived from `returncode == "
        "0` alone. Says the PROCESS did not crash; says nothing about "
        "whether the stage's measurements passed, and Blender exits 0 "
        "on an uncaught exception.",
    "prose_decision_row":
        "a `decided` event whose `decision` is a STRING or null rather "
        "than the structured mapping `verdict.record()` writes. Says a "
        "human made a ruling about SCOPE OF WORK; says nothing about a "
        "visual verdict, and a reader that assumes the shape crashes "
        "rather than reporting the absence it actually found.",
    "frame_digest_without_pixels":
        "a board index entry whose sha256 differs from the previous "
        "run's. Says the FILE bytes differ; says nothing about whether "
        "the IMAGE differs, and a re-render of identical geometry "
        "produces new bytes every time.",
    "shrunken_scored_subject":
        "a re-probed `vertex_region` map with FEWER vertices than the "
        "base's. Says which vertices still clear the 0.5 "
        "dominant-influence floor in THIS candidate; says nothing about "
        "whether the missing ones stopped intersecting. A crossing count "
        "over a smaller subject falls for a bookkeeping reason, and a "
        "falling count is a different question from a repair.",
    "blocked_state_on_a_stale_node":
        "a DAG node carrying `state: \"BLOCKED\"` (or `\"SUPERSEDED\"`). "
        "Says what the AUTHOR intended when they wrote the row; says "
        "nothing about whether the frontier will schedule it, because "
        "liveness is measured and only CLOSED_BY_RULING, TERMINAL and "
        "DEFERRED are honoured as decisions not to run. Intent and "
        "schedulability are different questions.",
    "deferred_board_reads_as_finished":
        "a milestone verdict of READY_FOR_GARY with the reason `the "
        "board is finished; nothing is left to do`, computed over nodes "
        "that are all DEFERRED. Says the scheduler found nothing "
        "STARTABLE; says nothing about whether the mission is DONE, and "
        "whether the active work is finished is a different question "
        "from whether it was postponed.",
    "empty_withheld_list":
        "a board whose `withheld` list holds no HUMAN_BOUNDARY row. Says "
        "no READY node was held back for a human; says nothing about "
        "whether work is stopped behind a human boundary, because a "
        "`resource: human` node is never READY and so is never withheld "
        "at all. Read as 'no boundary blocks anything', it turns six "
        "blocked nodes into a finished board.",
    "delivered_gate_that_said_no":
        "a GATE node in state DELIVERED whose verdict is a REJECTION. "
        "Says the node FINISHED its job; says nothing about whether the "
        "thing it judged passed. Delivering a NO is the gate working, "
        "and reading it as permission launches the expensive work the "
        "gate exists to prevent.",
    "answered_boundary_that_still_blocks":
        "a `resource: human` node Gary has ANSWERED. Says a human "
        "decision EXISTS and which way it went; says nothing about "
        "whether a LANE finished it, which is a different question "
        "and the only one the frontier was asking. "
        "because a human node never receives a `measured` value and so "
        "could never satisfy an edge. The mirror of "
        "delivered_gate_that_said_no: that one unlocked work it had "
        "refused, this one refused work it had authorised.",
    "historical_count_in_a_live_state_test":
        "a certifiable-cell COUNT pinned in a test that derives the "
        "packet live. Says how many cells were certifiable ON THE DAY "
        "THE NUMBER WAS WRITTEN; says nothing about how many are "
        "certifiable now, which is a different question and the only "
        "one a live derivation answers.",
    "absent_record_root":
        "an absent `builds/_agents/` directory. Says THIS CHECKOUT holds "
        "no lane records, because builds/ is gitignored and none travels "
        "with a branch; says nothing about whether the lanes finished. "
        "Reading it as unstarted work is a different question from "
        "whether the work exists.",
    "descriptive_field_read_as_scheduler_state":
        "a DAG node carrying `execution.scheduler_authority: UNRESOLVED` "
        "and `execution.broker_launch: false`. Says how the Lead EXECUTES "
        "the step (directly, from the committed plan); says nothing about "
        "whether the frontier will schedule it, because the frontier reads "
        "`state` alone and only DEFERRED keeps a projected node off the "
        "board. A node whose prose says direct but whose state says READY "
        "is startable -- a different question from what its author wrote.",
    "gate_runs_after_the_artifact":
        "a HUMAN_TEST_NOT_READY verdict recorded beside a bundle that is "
        "already written, already loadable and already wearable. Says the "
        "gate EVALUATED the candidate and refused it; says nothing about "
        "whether anything was prevented, because the builder never "
        "consults the gate and the SDK had already written the .vrca. On "
        "candidate 4.11 the bundle landed at 18:09:59Z and the refusing "
        "receipt at 18:10:01Z -- eight seconds LATER -- and Gary then "
        "wore it. A verdict and a barrier are different questions, and a "
        "gate that runs after the artifact exists is not a gate.",
    "empty_refusal_list_from_a_partial_gate":
        "an empty list from `factory.connector.canonical.refusals()`. "
        "Says the checks THAT GATE MAKES found nothing wrong; says "
        "nothing about whether the artifact is usable, because the "
        "consumer checks fields the gate never looked at. Both H4 wrist "
        "connectors returned `[]` while `assemble_region.py` refuses "
        "them outright for a missing `frame.anatomy.palm_normal` -- "
        "\"there is no fallback\" -- and the registry defines EXTRACTED "
        "as \"passes factory.connector.canonical.refusals()\", so the "
        "empty list was promoting an artifact no writer could open. "
        "What a gate checked and what its consumer requires are "
        "different questions.",
    "asserted_count_in_a_measured_proof":
        "a `0` in a REQUIRED_PROOF count. Says the writer WROTE zero; "
        "says nothing about whether anything was examined, and "
        "`self_intersections` was the literal `0` in both assemblers "
        "beside seven counts that are genuinely taken. A clean surface "
        "and a surface nobody looked at report the same number, so the "
        "count is evidence only with the probe that says what it was "
        "taken over -- the same rule the drift-against-nothing fixture "
        "already carries.",
    "coordinate_write_not_evaluated":
        "a coordinate write with a vertex count beside it. Says the "
        "writer SET those coordinates; says nothing about whether the "
        "geometry moved, because on a shape-keyed mesh the Basis key is "
        "authoritative and `mesh.vertices` is overridden. Lord Z's "
        "`Beeruz_Body` carries 62 shape keys, its Basis already diverges "
        "from `mesh.vertices` by 3.042 mm, and a band taper written that "
        "way reported 1,923 vertices written while the cuff/body "
        "crossing count came back byte-identical three runs in a row.",
    "replacement_left_the_original":
        "a stage report naming the new component it produced. Says a "
        "replacement was BUILT; says nothing about whether the thing it "
        "replaced is gone. Four Lord Z cuff rebuilds appended beside the "
        "original because no field existed in which to declare a "
        "removal, and `vertices_written_to_body: 0` was recorded as "
        "proof of care by the stage that had enclosed the old cuff "
        "rather than replacing it.",
    "object_name_as_uniqueness_proof":
        "a census of object names and counts. Says how many objects are "
        "NAMED for a feature; says nothing about how many are visible, "
        "because a feature fused into `Beeruz_Body` owns no object and a "
        "nested one collides with nothing. "
        "`one_body_one_cuff_per_side: true` was reported on a candidate "
        "carrying two complete cuff bands per forearm.",
    "verified_return_reads_as_admissible":
        "a sealed external-DCC `return.json` whose every byte re-hashes "
        "to what it claims. Says an operator did the work and that "
        "nothing has been altered since; says nothing about whether the "
        "mission it was made for is still live, whether the candidate it "
        "branched from is still the parent, or whether the tool that "
        "produced it is cleared today. Byte integrity and admissibility "
        "are different questions, and the receipt answers only the "
        "first. The return deliberately carries no mission, lineage, "
        "parent or operation of its own -- a record that could state "
        "its own ancestry would be re-parenting itself.",
    "subagent_prose_reads_as_authority":
        "prose an agent wrote -- a value in a contract file authored "
        "inside a worker lane, a module docstring, a paragraph in a "
        "lane report, or a commit message headed `LEAD RULING` that "
        "quotes one. Says what an AGENT PROPOSED; says nothing about "
        "whether anybody decided it, because the agent writing the "
        "record is the same agent whose proposal the record would "
        "establish. Being committed is not being ratified, and a "
        "commit message is not a ratification mechanism: nothing reads "
        "it, nothing enforces it, and the next lane cannot discover "
        "it. What an agent proposed and what was decided are different "
        "questions.",
    "declared_digest_reads_as_the_program":
        "a sha256 declared for an executable -- in a pin file, a plan, a "
        "spec handed to `prepare`, or a receipt's pre-run measurement. "
        "Says what the bytes at that path hashed to WHEN SOMEONE LOOKED, "
        "or merely what someone WROTE; says nothing about what is at the "
        "path now, because same path is not same program. A caller's "
        "digest is a claim, not the pin's declaration; a pin that matched "
        "at prepare says nothing about the bytes at launch; and a pre-run "
        "match says nothing about a program that rewrote itself while it "
        "ran. Which program was declared and which program executed are "
        "different questions.",
    "gate_answered_with_empty_inputs":
        "a FAIL from a gate whose inputs the answering stage could not "
        "supply. Says that the stage had nothing to give it; says nothing "
        "about the subject, because a gate reading {} refuses whatever it "
        "is pointed at. Lord Z's wrist writer stubbed two REVIEW-PACKET "
        "gates -- a matched close-camera target comparison and a close-up "
        "verdict list -- with empty dicts and then refused its own mesh "
        "for failing them, while the mesh's own eleven measured clean. "
        "Whether a gate was satisfied and whether it was ASKABLE HERE are "
        "different questions, and a gate belongs where its inputs live.",
    "lineage_split_hides_lessons":
        "an EMPTY `lesson_retained` list read from one avatar id's "
        "chronicle. Says that THIS FILE holds no lessons; says nothing "
        "about whether the product has any, because the file is keyed "
        "on a literal id and the character was renamed twice. Measured "
        "2026-09-24: chronicle/lord-z held 0 lessons while "
        "chronicle/lord-zyvrax held 20 about the same character, and "
        "~25 lane briefs said 'retrieve Chronicle.by_type(...) first' "
        "against the empty one. Whether a log is empty and whether "
        "nothing was learned are different questions.",
    "predecessor_verdict_read_as_current":
        "a Gary verdict in a PREDECESSOR lineage's chronicle. Says what "
        "he decided about THAT lineage's candidate; says nothing about "
        "the current lineage, even under the same gate name or the same "
        "character, because the identity contract makes aliases "
        "provenance-only -- they join lessons and never move authority. "
        "The Zyvrax hand-master REJECT_VISUAL (seq 436) is about a "
        "four-digit master; a five-digit Lord Z candidate is a different "
        "question.",
    "region_acceptance_record_read_as_a_live_acceptance":
        "a `region_accepted` row in chronicle/relay. Says a packet's bytes "
        "were accepted at the moment it was written; says nothing about "
        "whether those bytes are still on disk, whether Gary's verdict is "
        "still the approval it cites, or whether a ruling has since refused "
        "them -- those are different questions answered only by "
        "face_records.resolve_region_acceptance.",
    "verified_baseline_receipt_read_as_a_live_baseline":
        "a `baseline_verified` row in chronicle/relay. Says a candidate was "
        "verified when the row was written; says nothing about its current "
        "bytes, the region acceptances beneath it, Gary's current verdict, "
        "the lineage, or the visual identity contract -- a different "
        "question answered only by face_records.resolve_baseline.",
    "producer_receipt_read_as_a_live_production":
        "a face-producer-receipt/1 file or the `baseline_review` row citing it. "
        "Says a producer once claimed these packets, this source and this "
        "interface made this candidate; says nothing about whether the packets "
        "are still accepted, the plan/writer still exist, the bytes are "
        "unchanged or a ruling has since refused an input -- a different "
        "question answered only by face_records.producer_receipt_problems.",
    "fidelity_receipt_read_as_a_live_measurement":
        "a face-fidelity-receipt/1 file or the `fidelity_receipt` row citing "
        "it. Says a measurement passed against the thresholds, capture manifest "
        "and camera set of that moment; says nothing about whether any of them "
        "changed or was superseded since -- a different question answered only "
        "by face_records.fidelity_receipt_problems.",
}


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------

class _FakeChronicle:
    """Enough chronicle to drive a derivation. No DAG, no repo."""

    def __init__(self, events, superseded=()):
        self._events = list(events)
        self._superseded = set(superseded)

    def read(self):
        return list(self._events)

    def superseded_ids(self):
        return set(self._superseded)


def _rejection(event_id="v1", request="revision:r1"):
    return {"event_type": "decided", "event_id": event_id,
            "actor_type": "gary",
            "logical_key": f"verdict:{request}",
            "human_test_request_id": request,
            "revision_id": "r1",
            "candidate_id": "builds/_lead/r1/candidate.blend",
            "ledger_fields": {"verdict": V.REJECT_VISUAL},
            "decision": {"verdict": V.REJECT_VISUAL}}


def _chronicle_on_disk(tmp_path, rows):
    d = tmp_path / "chronicle" / "zz"
    d.mkdir(parents=True)
    (d / "events.jsonl").write_bytes(
        "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8"))
    return Chronicle(tmp_path, "zz")


def _delivered_lane(root, task_id, blockers):
    d = root / "builds" / "_agents" / task_id
    d.mkdir(parents=True)
    (d / "result.json").write_text(
        json.dumps({"task_id": task_id, "outcome": "DELIVERED",
                    "blockers": blockers}), encoding="utf-8")


# ---------------------------------------------------------------------
# 1. a verdict with no lane_collected row is not work
# ---------------------------------------------------------------------

def test_stale_verdict__is_not_actionable_without_a_live_dag_node(tmp_path):
    """The R1 case, reduced. Thirteen hours of CONTINUE came from this.

    There is no `agents/dag/` under tmp_path, so the task has no node --
    and the DAG's own rule is that a node absent from it is not
    scheduled. Launching it would put an unmodelled writer against a
    capacity-1 resource.
    """
    chronicle = _FakeChronicle([_rejection()])
    rows = R.classify_pending(chronicle, tmp_path)
    assert [r["classification"] for r in rows] == [R.DEPENDENCY_BLOCKED]
    assert R.actionable_refills(chronicle, tmp_path) == []


def test_stale_verdict__is_still_pending_because_that_is_a_different_question(
        tmp_path):
    """The derivation may not achieve honesty by discarding the record.

    `pending_refills()` is crash-recovery and idempotency truth and must
    keep answering "this verdict was never acted on" -- which is TRUE.
    Collapsing the two questions into one is the bug in the other
    direction, and it would silently break restart recovery.
    """
    chronicle = _FakeChronicle([_rejection()])
    assert [e["event_id"] for e in R.pending_refills(chronicle)] == ["v1"]


# ---------------------------------------------------------------------
# 2. a blocker note is not a live blocker
# ---------------------------------------------------------------------

def test_old_blocker__undeclared_is_unclassified_never_escalated(tmp_path):
    _delivered_lane(tmp_path, "z-old", [
        {"what": "the fixture was not ready",
         "why": "written months ago and long since answered"}])
    out = frontier.lane_blockers(tmp_path)
    assert out["human_ruling"] == []
    assert out["unclassified"] == ["z-old#0"]


def test_old_blocker__prose_naming_gary_does_not_make_it_a_decision(tmp_path):
    """The record may MENTION a human without being about one.

    Matching the words would rebuild the prose-as-evidence defect
    `census.passes_token` shed in the same run, where a comment
    satisfied an ownership regex.
    """
    _delivered_lane(tmp_path, "z-prose", [
        {"what": "cannot proceed", "why": "this needs a ruling from Gary"}])
    assert frontier.lane_blockers(tmp_path)["human_ruling"] == []


# ---------------------------------------------------------------------
# 3. a supersedes field is a claim, not an erasure
# ---------------------------------------------------------------------

def test_superseded_candidate__a_machine_may_not_retract_a_human_refusal(
        tmp_path):
    rows = [_rejection(),
            {"event_id": "n1", "event_type": "superseded",
             "actor_type": "lead", "supersedes": ["v1"]}]
    chronicle = _chronicle_on_disk(tmp_path, rows)
    assert chronicle.superseded_ids() == set()
    assert V.state_of(chronicle)["visual"] == V.REJECT_VISUAL


def test_superseded_candidate__the_declaration_survives_for_the_scheduler(
        tmp_path):
    """Denied is not deleted, and the two readers ask different things.

    Admission reads the HONORED edges; scheduling reads the DECLARED
    ones. A Lead may close a plan; a Lead may not un-reject a candidate.
    """
    rows = [_rejection(),
            {"event_id": "n1", "event_type": "superseded",
             "actor_type": "lead", "supersedes": ["v1"]}]
    chronicle = _chronicle_on_disk(tmp_path, rows)
    edges = {e["target"]: e for e in chronicle.supersession_edges()}
    assert edges["v1"]["honored"] is False
    assert R._scheduling_closed(chronicle) == {"v1"}
    assert R.actionable_refills(chronicle, tmp_path) == []


# ---------------------------------------------------------------------
# 4. no record of an answer is not "nobody answered"
# ---------------------------------------------------------------------

def test_missing_result_row__is_not_read_as_a_question_for_gary(tmp_path):
    """The record says NO_DURABLE_VERDICT_FOUND. That is a fact about
    the factory's filing, and it was being reported as Gary's attention.

    The fixture is deliberately loud: the underlying reader finds the
    request unanswered, and the board still reports nothing awaiting
    review -- proving the distinction is live rather than vacuous.
    """
    rows = [{"event_id": "r1", "event_type": "human_test_requested",
             "actor_type": "lead", "seq": 1,
             "timestamp_utc": "2026-09-01T00:00:00Z",
             "ledger_fields": {"candidate": "cand-1", "feature": "floor"}}]
    chronicle = _chronicle_on_disk(tmp_path, rows)

    found = V.unanswered_requests(chronicle)
    assert [r["state"] for r in found] == [V.NO_DURABLE_VERDICT_FOUND], (
        "this fixture proves nothing unless the record really lacks a "
        "verdict")
    assert B._awaiting_review(tmp_path, "zz") == []


# ---------------------------------------------------------------------
# 5. a digest that no longer matches is not tampering
# ---------------------------------------------------------------------

def test_stale_subject_hash__does_not_make_the_log_unverifiable(tmp_path):
    """Measured on the real log: 12 of 58 resolvable subjects differ
    from the live bytes, 11 predating the session that measured it and 7
    of those live. `verify()` checks provenance digests and says so in
    as many words: it does NOT mean the claims in the events are true.
    """
    subject = tmp_path / "measured.json"
    subject.write_bytes(b'{"v": 1}\n')
    chronicle = _chronicle_on_disk(tmp_path, [])
    chronicle.append("measured", actor_type="lead", status="VERIFIED",
                     logical_key="measured:example",
                     subject={"path": subject.as_posix(),
                              "sha256": hashlib.sha256(
                                  subject.read_bytes()).hexdigest()},
                     claim="the file said 1")

    subject.write_bytes(b'{"v": 2}\n')          # the file moves on

    report = chronicle.verify()
    assert report["ok"] is True
    assert report["tampered_digests"] == []
    row = chronicle.read()[-1]
    live = hashlib.sha256(subject.read_bytes()).hexdigest()
    assert row["subject"]["sha256"] != live, (
        "this fixture proves nothing unless the digest really is stale")


def test_stale_subject_hash__is_not_repaired_by_rewriting_the_row(tmp_path):
    """The temptation this exists to refuse.

    Rewriting the row to match today's file destroys the only record of
    what was measured, and edits an append-only log. The correction path
    is a NEW event, never a mutated one.
    """
    subject = tmp_path / "measured.json"
    subject.write_bytes(b'{"v": 1}\n')
    chronicle = _chronicle_on_disk(tmp_path, [])
    first, _ = chronicle.append(
        "measured", actor_type="lead", status="VERIFIED",
        logical_key="measured:example",
        subject={"path": subject.as_posix(),
                 "sha256": hashlib.sha256(subject.read_bytes()).hexdigest()},
        claim="the file said 1")

    subject.write_bytes(b'{"v": 2}\n')
    second, created = chronicle.append(
        "measured", actor_type="lead", status="VERIFIED",
        logical_key="measured:example:restated",
        subject={"path": subject.as_posix(),
                 "sha256": hashlib.sha256(subject.read_bytes()).hexdigest()},
        supersedes=[first["event_id"]],
        claim="the file now says 2")

    assert created is True
    ids = [e["event_id"] for e in chronicle.read()]
    assert first["event_id"] in ids, "the original row was destroyed"
    assert chronicle.superseded_ids() == {first["event_id"]}
    assert chronicle.verify()["ok"] is True
    del second


# ---------------------------------------------------------------------
# 6. a non-empty list is not a blocked factory
# ---------------------------------------------------------------------

def test_non_empty_decision_list__counts_only_what_declares_it_blocks():
    """The live DAG's first entry reads "NONE. All five were ruled on
    2026-09-04". `decide()` read the list's LENGTH and proposed
    interrupting Gary on the strength of a note saying he had answered.
    A string cannot block: it has nowhere to say so.
    """
    entries = [
        "NONE. All five were ruled on 2026-09-04.",
        "The next human boundary is the visual review.",
        {"id": "HUMAN:deferred", "blocking": False},
        {"id": "HUMAN:ruled", "blocking": False},
    ]
    assert B._blocking_decisions(entries) == []
    entries.append({"id": "HUMAN:real", "blocking": True})
    assert B._blocking_decisions(entries) == ["HUMAN:real"]


def test_non_empty_decision_list__blocking_must_be_true_not_truthy():
    """`blocking: "false"` is a string and a truthy one. An entry that
    cannot say NO in the type the reader checks must not read as YES.
    """
    for value in ("false", "no", 0, 1, None, "true"):
        got = B._blocking_decisions([{"id": "x", "blocking": value}])
        assert got == ([] if value is not True else ["x"]), value


# ---------------------------------------------------------------------
# the category cannot shrink quietly
# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# blocked_state_on_a_stale_node
# ---------------------------------------------------------------------
# Found 2026-09-09 reconciling AF-R14 against a new arm mission.
# `h1-construction-loop` carried `"state": "BLOCKED"` and the board
# reported it startable with six host slots free, raising
# ORCHESTRATOR_DEFECT on every run. The state was not ignored by
# accident: `frontier` closes only CLOSED_BY_RULING, TERMINAL and
# DEFERRED, because "measurement overrides an INTENTION to run; it does
# not override a DECISION not to." BLOCKED is an intention. So is
# SUPERSEDED -- and that one is worse, because `refill` DOES treat it as
# closed, so the two halves of the system disagree about the same row.


def _one_node_dag(state, task_id="stale-node"):
    return {
        "milestone": "AF-TEST",
        "resource_classes": {"blender": {"capacity": 1},
                             "unity": {"capacity": 1},
                             "host": {"capacity": 12}},
        "nodes": [{"task_id": task_id, "state": state, "resource": "host",
                   "writes": True, "depends_on": [], "weight": "small"}],
    }


@pytest.mark.parametrize("state", ["BLOCKED", "SUPERSEDED", "PENDING",
                                   "REJECTED", "PAUSED", "ON_HOLD"])
def test_blocked_state_on_a_stale_node__does_not_take_it_off_the_schedule(state):
    """THE LOUD HALF. Every one of these reads as startable.

    This is not a defect to be fixed here -- it is the documented
    contract, and a lane that stops because a row said BLOCKED would be
    trusting a record over a measurement. The fixture exists so that
    "I marked it BLOCKED" is never mistaken for "I took it off the
    board".
    """
    result = _evaluate_against(_one_node_dag(state))
    assert result["startable_now"] == ["stale-node"], (
        f"state {state!r} was read as removing the node from the "
        f"schedule; only CLOSED_BY_RULING, TERMINAL and DEFERRED do that")


@pytest.mark.parametrize("state", ["CLOSED_BY_RULING", "TERMINAL", "DEFERRED"])
def test_blocked_state_on_a_stale_node__the_three_that_really_close_it(state):
    """The quiet half, so the parametrize above cannot pass vacuously."""
    result = _evaluate_against(_one_node_dag(state))
    assert result["startable_now"] == []
    assert "stale-node" in result["closed"]


def test_blocked_state_on_a_stale_node__the_two_halves_must_not_disagree():
    """SUPERSEDED is closed to `refill` and open to `frontier`.

    A row that one half of the supervisor treats as finished and the
    other treats as runnable is worse than either answer alone: the
    board offers it, the refiller declines to count it, and nothing
    reports the contradiction. Named here so the next reader meets it as
    a known member of this class rather than as a surprise.
    """
    frontier_closes = ("CLOSED_BY_RULING", "TERMINAL", "DEFERRED")
    refill_closes = ("CLOSED_BY_RULING", "TERMINAL", "SUPERSEDED")
    disagreed = set(frontier_closes) ^ set(refill_closes)
    assert disagreed == {"DEFERRED", "SUPERSEDED"}, (
        "the two closed-state vocabularies drifted; re-read "
        "frontier.evaluate and refill.classify before editing this")
    result = _evaluate_against(_one_node_dag("SUPERSEDED"))
    assert result["startable_now"] == ["stale-node"], (
        "if frontier ever honours SUPERSEDED this fixture must be "
        "retired deliberately, not deleted quietly")


def test_blocked_state_on_a_stale_node__the_live_h1_loop_is_no_longer_startable():
    """LIVE. The instance that produced the defect, asserted repaired.

    Structural, not a moment: the loop may say DELIVERED only with a
    `delivered_by` and an `evidence` path that is actually on disk --
    the same conditional shape as the planning-doc fixture, because a
    test that has to be edited when the work succeeds pins a moment
    rather than a rule.
    """
    dag = json.loads(
        (REPO_ROOT / "agents" / "dag" / "af-r14.json").read_text("utf-8"))
    nodes = {n["task_id"]: n for n in dag["nodes"]}
    loop = nodes["h1-construction-loop"]

    assert loop["state"] != "BLOCKED", (
        "BLOCKED removes this node from nothing and it read as startable "
        "on every board while six slots stood free")
    if loop["state"] == "DELIVERED":
        assert loop.get("delivered_by") == "lead"
        evidence = loop.get("evidence")
        assert evidence, "a DELIVERED lead node must name its evidence"
        assert (REPO_ROOT / evidence).is_file(), (
            f"{evidence} is the evidence for DELIVERED and it is not on disk")

    # AND THE THING IT UNBLOCKS MUST NOT RUN AHEAD OF GARY. Marking the
    # loop delivered makes its dependents reachable; rigging an
    # unapproved shape is the expensive downstream production the
    # standard puts AFTER a convincing rest form.
    rig = nodes["h1-rig-and-deformation"]
    assert "HUMAN_BOUNDARY:h1-visual-approval" in rig["depends_on"], (
        "rig-and-deformation must wait on the visual boundary, or "
        "closing the construction loop silently starts hand rigging")


# ---------------------------------------------------------------------
# deferred_board_reads_as_finished
# ---------------------------------------------------------------------
# Found 2026-09-09. `--milestone af-r15` answered READY_FOR_GARY, "the
# board is finished; nothing is left to do", over a milestone whose
# every node was DEFERRED. The sentence is byte-identical to the one the
# supervisor module was written to eliminate, and a reader cannot tell
# "postponed" from "done" from the verdict string alone. Deferral is not
# cancellation and it is not completion either.


def _all_deferred_dag(states):
    return {
        "milestone": "AF-TEST",
        "resource_classes": {"blender": {"capacity": 1},
                             "unity": {"capacity": 1},
                             "host": {"capacity": 12}},
        "nodes": [{"task_id": f"n{i}", "state": st, "resource": "host",
                   "writes": True, "depends_on": [], "weight": "small"}
                  for i, st in enumerate(states)],
    }


def test_deferred_board_reads_as_finished__a_deferred_milestone_is_not_done():
    """THE FIXTURE THAT WOULD HAVE FOOLED IT.

    Nothing startable, nothing running, no boundary raised -- and the
    ladder falls through to the finished sentence. The assertion is not
    that the verdict is wrong; it is that the verdict ALONE cannot be
    read as completion, so the board must still carry the evidence that
    distinguishes the two.
    """
    dag = _all_deferred_dag(["DEFERRED"] * 5)
    result = _evaluate_against(dag)
    assert result["startable_now"] == []
    assert result["ready"] == []
    assert len(result["closed"]) == 5
    assert result["done"] == [], (
        "DEFERRED must never be counted as done; postponing work does "
        "not do it")


def test_deferred_board_reads_as_finished__the_active_subset_still_shows():
    """A deferred milestone with ONE active node is not finished.

    This is the shape AF-R15 now has: fifteen deferred regions beside an
    authorised arm subset. If the deferred majority could silence the
    active minority, activating work would look like finishing it.
    """
    dag = _all_deferred_dag(["DEFERRED"] * 5 + ["READY"])
    result = _evaluate_against(dag)
    assert result["startable_now"] == ["n5"], (
        "an active node was swallowed by its deferred neighbours")
    assert result["orchestrator_defect"] is True


def test_deferred_board_reads_as_finished__the_live_r15_names_its_active_subset():
    """LIVE. The milestone must SAY which half of it is running.

    `mission_status` is the only place a reader can tell a postponed
    board from a completed one, because the verdict string cannot.
    """
    dag = json.loads(
        (REPO_ROOT / "agents" / "dag" / "af-r15.json").read_text("utf-8"))
    status = dag.get("mission_status") or {}
    nodes = {n["task_id"]: n for n in dag["nodes"]}

    active = [t for t, n in nodes.items()
              if n["resource"] != "human"
              and n["state"] not in ("DEFERRED", "CLOSED_BY_RULING",
                                     "TERMINAL")]
    deferred = [t for t, n in nodes.items() if n["state"] == "DEFERRED"]

    if active and deferred:
        assert status.get("state") == "PARTIALLY_ACTIVE", (
            "this milestone has both live and deferred nodes and its "
            "mission_status still claims one state for all of them")
        assert status.get("active_subset"), "it must name the active subset"
        assert (status.get("everything_else") or {}).get("state") == "DEFERRED"

    # The deferred full-character regions must stay unschedulable, and
    # the overlapping ones must say they are a different job from the
    # active chain rather than leaving a reader to guess.
    for tid in ("r15-upper-arms-elbows", "r15-forearms-wrists",
                "r15-neck-shoulders"):
        if tid in nodes:
            assert nodes[tid]["state"] == "DEFERRED", (
                f"{tid} belongs to the deferred full-character rebuild")
            assert nodes[tid].get("not_the_same_job_as"), (
                f"{tid} overlaps the active arm chain in NAME and must say "
                f"how it differs, or the next reader reads one as the other")


# ---------------------------------------------------------------------
# gate_runs_after_the_artifact
# ---------------------------------------------------------------------

#: The 4.11 shape, verbatim from the records. The bundle is written by
#: `IVRCSdkAvatarBuilderApi.BuildAndTest` inside the Unity verb; the
#: receipt is written by a SEPARATE CLI command that reads evidence and
#: launches nothing. Nothing sequences the two.
_FOUR_ELEVEN = {
    "bundle_written_utc": "2026-09-15T18:09:59Z",
    "bundle_sha256": ("53c5a36b981cdd67d466f39a490f0dc115aa815acae8f040"
                      "cb763605fc984552"),
    "receipt_created_utc": "2026-09-15T18:10:01Z",
    "gate_result": "HUMAN_TEST_NOT_READY",
    "refusals": [],
    "loadable_in_client": True,
    "test_slot_verdict": "ONE_CURRENT_TEST_ARTIFACT",
    "test_slot_refuses": False,
}


def _gate_prevented_anything(record):
    """Did this refusal PREVENT the artifact, or merely describe it?

    The derivation the category demands: join the verdict against WHEN
    the artifact came into existence. A refusal issued after the bundle
    is on disk prevented nothing, however loudly it refuses, because
    there is no unwind, no quarantine and no rename anywhere on the
    path.
    """
    if record.get("gate_result") != "HUMAN_TEST_NOT_READY":
        return True
    written = record.get("bundle_written_utc")
    refused = record.get("receipt_created_utc")
    if not written or not refused:
        return None
    return refused < written


def test_gate_runs_after_the_artifact__a_refusal_is_not_a_barrier():
    """NOT_READY beside a written bundle says nothing was prevented.

    This is the fixture that would have fooled the factory on
    2026-09-15: every record was present and correct, the gate said NO,
    and Gary wore the avatar anyway.
    """
    assert _gate_prevented_anything(_FOUR_ELEVEN) is False, (
        "the gate refused AFTER the bundle existed; reading NOT_READY as "
        "'the build was stopped' is the whole defect")
    # and the record that would have made it look harmless
    assert _FOUR_ELEVEN["refusals"] == []
    assert _FOUR_ELEVEN["loadable_in_client"] is True
    assert _FOUR_ELEVEN["test_slot_refuses"] is False


def test_gate_runs_after_the_artifact__a_gate_that_runs_first_is_a_barrier():
    """The positive control, so the check can distinguish the two."""
    ordered = dict(_FOUR_ELEVEN,
                   receipt_created_utc="2026-09-15T18:09:50Z")
    assert _gate_prevented_anything(ordered) is True


def test_gate_runs_after_the_artifact__unknown_timing_is_not_a_pass():
    """No timestamps means the question was not asked. Not answered NO."""
    assert _gate_prevented_anything(
        dict(_FOUR_ELEVEN, bundle_written_utc=None)) is None


def test_gate_runs_after_the_artifact__the_pipeline_now_owns_the_stage():
    """The live join: the graph must carry a runtime-test stage.

    The reason 4.11 walked through is that `factory/avatar/humantest.py`
    appeared in NONE of the ten region/item stages, so no stage depended
    on it and nothing could notice it had been skipped. Asserting the
    node exists is what stops the hole reopening silently.
    """
    graph = json.loads(
        (REPO_ROOT / "contracts" / "pipeline"
         / "region-item-workflow.json").read_text(encoding="utf-8"))
    nodes = {n["node_id"]: n for n in graph["nodes"]}
    assert "real_vrchat_runtime_test" in nodes, (
        "the runtime-test stage is gone; a graph without it cannot "
        "notice that a candidate reached a headset unproved")
    node = nodes["real_vrchat_runtime_test"]
    assert node["entrypoint"] == "factory/avatar/humantest.py"
    assert "visual_runtime_screenshots_present" in node["domain_gates"]
    # and the review stage must sit BEHIND it, not beside it
    assert nodes["review_and_collect"]["depends_on"] == [
        "real_vrchat_runtime_test"]


# ---------------------------------------------------------------------
# empty_refusal_list_from_a_partial_gate
#
# The live artifacts, read from the repo rather than synthesised: the
# two H4 wrist connectors are the record that would have fooled the
# factory, and they are still on disk.
# ---------------------------------------------------------------------

_H4 = [REPO_ROOT / "builds" / "_lead" / "h4-connector" / side
       / "connector.json" for side in ("left", "right")]


def _h4_connectors():
    present = [p for p in _H4 if p.is_file()]
    if not present:
        pytest.skip("builds/ is gitignored; the H4 connectors do not "
                    "travel with the branch")
    return [json.loads(p.read_text(encoding="utf-8")) for p in present]


def test_empty_refusal_list_from_a_partial_gate__the_h4_connectors_refuse():
    """The two artifacts that read valid and could not be assembled.

    `assemble_region.py` raises on a wrist connector with no
    `frame.anatomy.palm_normal`; `extract_connector.py` refuses to write
    one without it. The gate between them required neither, and the
    registry's definition of EXTRACTED is precisely "passes
    factory.connector.canonical.refusals()".
    """
    from factory.connector import canonical as C

    for connector in _h4_connectors():
        anatomy = (connector.get("frame") or {}).get("anatomy") or {}
        assert "palm_normal" not in anatomy, (
            "this fixture asserts the OLD artifact; a re-extracted "
            "connector belongs in a positive test, not here")
        assert C.refusals(connector), (
            "refusals() returned [] on a connector the only writer that "
            "consumes it refuses outright")


@pytest.mark.skip(reason=(
    "PROPOSED_NOT_APPROVED: asserts a registry clause and an "
    "INVALID_SUPERSEDED status Gary never ratified. The irony is the "
    "point -- this fixture was written to catch a record being read as "
    "a ruling, and it asserts a fabricated one "
    "(quarantine/unauthorized-m4-2026-09-16/INCIDENT.md)"))
def test_empty_refusal_list_from_a_partial_gate__status_is_a_ruling():
    """A STATUS may not be a computed property of a gate's silence.

    Gary's M4 ruling 2. The two wrist connectors are now
    INVALID_SUPERSEDED with a recorded ruling behind the change; what
    must never come back is a registry entry that reached EXTRACTED
    because `refusals()` happened to return `[]`.
    """
    registry = json.loads(
        (REPO_ROOT / "contracts" / "connectors" / "registry.json")
        .read_text(encoding="utf-8"))
    assert "may never be lifted by a gate passing" in registry[
        "an_empty_refusal_list_promotes_NOTHING"]
    for entry in registry["connectors"]:
        if entry["region"] == "wrist":
            assert entry["status"] == "INVALID_SUPERSEDED"
            assert entry["files_preserved"] is True
        if entry["status"] == "EXTRACTED":
            assert entry.get("promoted_by"), (
                "an EXTRACTED entry with no human ruling recorded is the "
                "defect returning")


def test_empty_refusal_list_from_a_partial_gate__other_regions_are_not_asked():
    """The fix may not become a wall in front of every other region.

    A neck, an ankle and a shoulder have no palm, so a gate that
    demanded the field everywhere would refuse work for a measurement
    that does not exist. Their roll reference is UNDECLARED, which is an
    open contract question and a different one.
    """
    from factory.connector import canonical as C

    assert "wrist" in C.PALM_NORMAL_REGIONS
    for region in ("neck", "ankle", "arm", "leg", "tail-root"):
        assert region not in C.PALM_NORMAL_REGIONS


# ---------------------------------------------------------------------
# asserted_count_in_a_measured_proof
# ---------------------------------------------------------------------

#: The proof shape `assemble_region.py` writes today: seven measured
#: counts and one asserted zero, with nothing beside it.
_ASSERTED = {
    "shells": 1,
    "boundary_edges_at_attachment": 0,
    "true_non_manifold_edges": 0,
    "internal_cap_faces": 0,
    "self_intersections": 0,          # the literal, at line 1693
    "max_deviation_outside_mask_mm": 0.000103,
    "correspondence_exact": True,
    "seam_welded": True,
    "preservation_probe": {"distal_vertices": 821665,
                           "source_vertices": 821667,
                           "sampled": False},
}


def test_asserted_count_in_a_measured_proof__a_bare_zero_is_refused():
    from factory.connector import canonical as C

    joined = " | ".join(C.assembly_refusals(dict(_ASSERTED)))
    assert "self_intersection_probe" in joined, (
        "a count with no probe beside it read as clean, which is the "
        "drift-against-nothing failure in a second field")


def test_asserted_count_in_a_measured_proof__an_honest_unmeasured_also_refuses():
    """Writing the truth must not be worse than writing a literal.

    `isinstance(value, int) and value != 0` was the whole test, so a
    writer that said `"UNMEASURED"` sailed through while one that said
    `1` was refused. The honest answer is now a refusal, which is what
    UNMEASURED has always meant here.
    """
    from factory.connector import canonical as C

    joined = " | ".join(C.assembly_refusals(
        dict(_ASSERTED, self_intersections="UNMEASURED")))
    assert "not a count" in joined


def test_asserted_count_in_a_measured_proof__a_measured_zero_passes():
    """The positive control, so the refusal is not merely unconditional."""
    from factory.connector import assemble as A
    from factory.connector import canonical as C

    _mesh, proof = A.positive_control()
    assert proof["self_intersection_probe"]["pairs_tested"] > 0
    assert C.assembly_refusals(proof) == []


# ---------------------------------------------------------------------
# agent_authored_shown_claim
# ---------------------------------------------------------------------
# Found 2026-09-18 while writing the Lord Z Phase 1 plan. An earlier
# draft of that plan proposed `progressvisibility.record_shown(ledger,
# stage, evidence="embedded inline")` and a gate that read the string as
# proof Gary had been shown a render. Gary refused it, and he was right:
# the agent writing the record is the same agent whose compliance the
# record would prove, which is the purest form of this category. What a
# machine may prove is that a board was GENERATED -- the files exist,
# carry both subjects, and went through one camera. Whether a person
# looked at it is not machine-knowable, and the design now has no field
# in which to claim it.


def test_agent_authored_shown_claim__no_module_can_record_being_seen():
    """The refusal is structural: there is nothing to call."""
    from factory.qa import boardevidence

    assert not hasattr(boardevidence, "record_shown")
    assert [n for n in dir(boardevidence) if "shown" in n.lower()] == []
    assert [n for n in dir(boardevidence) if "seen" in n.lower()] == []


def test_agent_authored_shown_claim__a_packet_cannot_carry_the_field():
    import pytest as _pytest
    from blender_scripts.authoring.lord_z import review_packet
    from blender_scripts.authoring.lord_z import whole_character_boards as W

    for banned in ("shown_to_gary", "shown", "seen_by", "acknowledged",
                   "displayed", "viewed"):
        assert banned in review_packet.FORBIDDEN_PACKET_KEYS
        with _pytest.raises(review_packet.PacketError):
            W.packet_spec(candidate_id="c", defect_id=None, changed=[],
                          remains=[], boards=[], kind="diagnostic",
                          **{banned: True})


def test_agent_authored_shown_claim__no_cli_verb_accepts_the_string():
    """The loud half: no tool exists that would write such a record."""
    banned = ("record-progress-shown", "record_shown", "shown_to_gary",
              "embedded inline")
    for path in (REPO_ROOT / "tools" / "af").glob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for token in banned:
            assert token not in text, f"{path} would accept {token!r}"


# ---------------------------------------------------------------------
# historical_candidate_refuses_the_present
# ---------------------------------------------------------------------
# Gary's instruction is that every rejected Lord Z candidate is
# PRESERVED as evidence: m4 through m10, s1, s2, v16, lod-v0. Their
# blends, receipts and REJECTED_LINEAGE.json sidecars are all still on
# disk and are meant to be. A gate that refused because a rejected
# candidate still exists would be reading the archive as the present,
# and would make preserving evidence impossible.


def test_historical_candidate_refuses_the_present__staging_is_not_active():
    from factory.qa import wholecharacter as W

    passed, measured, _limit = W.BY_NAME[
        "one_active_candidate_for_this_operation"].check({
            "active_candidates": ["a" * 64],
            "historical_candidates": ["m4", "m5", "m6", "m7", "m8", "m9",
                                      "m10", "s1", "s2", "v16", "lod-v0"],
        })
    assert passed is True
    assert measured == 1


def test_historical_candidate_refuses_the_present__a_superseded_freeze():
    """A withdrawn region event is not a live one."""
    from factory.qa import wholecharacter as W

    gate = W.BY_NAME[
        "no_region_frozen_promoted_or_approved_in_the_current_lineage"]
    passed, _measured, _limit = gate.check({
        "lineage_id": "lord-z-full-rebuild-v1",
        "live_region_events": [],
        "superseded_region_events": [
            {"kind": "freeze", "component": "torso-back-pelvis",
             "lineage_id": "lord-z-full-rebuild-v1"}],
    })
    assert passed is True


def test_historical_candidate_refuses_the_present__the_live_one_still_does():
    """The positive control, so the pass above is not unconditional."""
    from factory.qa import wholecharacter as W

    gate = W.BY_NAME[
        "no_region_frozen_promoted_or_approved_in_the_current_lineage"]
    passed, _measured, _limit = gate.check({
        "lineage_id": "lord-z-full-rebuild-v1",
        "live_region_events": [
            {"kind": "freeze", "component": "upper-garments",
             "lineage_id": "lord-z-full-rebuild-v1"}],
        "superseded_region_events": [],
    })
    assert passed is False


# ---------------------------------------------------------------------
# self_reported_measurement
# ---------------------------------------------------------------------
# `one_body_one_cuff_per_side: true` was reported beside a board showing
# two complete stacked cuff bands per forearm, because the instrument
# counted objects NAMED ArmCuff. The generalisation is that a record
# carrying both the method and the answer proves neither: nothing in it
# can be checked. A number reaches a gate now only through
# measuredfacts.measurement_of, which re-reads and re-hashes the receipt
# the number came from.


def test_self_reported_measurement__a_bare_dict_reaches_no_gate(tmp_path):
    from factory.qa import wholecharacter as W

    passed, _measured, _limit = W.BY_NAME[
        "visible_feature_instances_from_a_measurement_receipt"].check({
            "repo_root": tmp_path, "operation_id": "op",
            "candidate_sha256": "a" * 64,
            "instances_fact": {"counted_by": "ray_crossings",
                               "instances": 1},
        })
    assert passed is False


def test_self_reported_measurement__a_fabricated_digest_is_caught(tmp_path):
    """The receipt exists; the envelope lies about its digest."""
    import hashlib

    from factory.qa import measuredfacts as M

    (tmp_path / "docs").mkdir()
    (tmp_path / "builds").mkdir()
    (tmp_path / "builds/c.blend").write_bytes(b"candidate")
    (tmp_path / "builds/m.blend").write_bytes(b"master")
    M.write_receipt(tmp_path / "docs/r.json",
                    measurement={"instances": 1, "method": "ray_crossings"},
                    instrument="instance_census", instrument_version="1",
                    operation_id="op")

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    env = M.envelope(
        receipt_path="docs/r.json", receipt_sha256="0" * 64,
        candidate_path="builds/c.blend",
        candidate_sha256=sha(tmp_path / "builds/c.blend"),
        input_geometry_path="builds/m.blend",
        input_geometry_sha256=sha(tmp_path / "builds/m.blend"),
        instrument="instance_census", instrument_version="1",
        operation_id="op")
    problems = M.verify(env, repo_root=tmp_path, operation_id="op",
                        candidate_sha256=sha(tmp_path / "builds/c.blend"))
    assert any("recomputed" in p for p in problems)


def test_self_reported_measurement__a_real_receipt_does_reach_the_gate(
        tmp_path):
    """The positive control: verification is not merely unconditional."""
    import hashlib

    from factory.qa import measuredfacts as M
    from factory.qa import wholecharacter as W

    (tmp_path / "docs").mkdir()
    (tmp_path / "builds").mkdir()
    (tmp_path / "builds/c.blend").write_bytes(b"candidate")
    (tmp_path / "builds/m.blend").write_bytes(b"master")
    _path, digest = M.write_receipt(
        tmp_path / "docs/r.json",
        measurement={"instances": 1, "method": "ray_crossings"},
        instrument="instance_census", instrument_version="1",
        operation_id="op")

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    env = M.envelope(
        receipt_path="docs/r.json", receipt_sha256=digest,
        candidate_path="builds/c.blend",
        candidate_sha256=sha(tmp_path / "builds/c.blend"),
        input_geometry_path="builds/m.blend",
        input_geometry_sha256=sha(tmp_path / "builds/m.blend"),
        instrument="instance_census", instrument_version="1",
        operation_id="op")
    passed, measured, _limit = W.BY_NAME[
        "visible_feature_instances_from_a_measurement_receipt"].check({
            "repo_root": tmp_path, "operation_id": "op",
            "candidate_sha256": sha(tmp_path / "builds/c.blend"),
            "instances_fact": env,
        })
    assert passed is True
    assert measured == 1


# ---------------------------------------------------------------------
# refusal_scoped_to_one_artifact_read_as_scoped_to_a_lineage
# ---------------------------------------------------------------------
def test_refusal_scoped_to_one_artifact_read_as_scoped_to_a_lineage__the_subject_is_the_scope():
    """A refusal carries the identity of what was actually looked at.

    The live record: a provenance document whose own `candidate` is
    7f33522a3c39 records `hands.verdicts.MESH_VISUAL_REUSE = REFUSED`. A
    reader widened that to 'the existing candidate hands' and a different,
    Gary-SELECTED candidate fell inside the wider phrase without ever having
    been reviewed.
    """
    record = {"candidate": {"sha256": "7f33522a3c39dc79cce999443ac8ba5dff86516263aa6b5595b4a53537b0e0ed"},
              "hands": {"verdicts": {"MESH_VISUAL_REUSE": {
                  "status": "REFUSED",
                  "ruled_by": "Gary Barrios, from the corrected isolated boards",
                  "evidence": ["boards/TASK10__hand-left-REBUILT.png"]}}}}

    def refused_artifacts(rec):
        """What the refusal actually covers: the subject it was measured on."""
        v = rec["hands"]["verdicts"]["MESH_VISUAL_REUSE"]
        return {rec["candidate"]["sha256"]} if v["status"] == "REFUSED" else set()

    covered = refused_artifacts(record)
    assert covered == {"7f33522a3c39dc79cce999443ac8ba5dff86516263aa6b5595b4a53537b0e0ed"}
    # the two P-8k candidates are NOT covered, and no widening phrase adds them
    p8k = {"7f17bd6a49b5c01be8762153a3f473b3e8c8166f28cc5ca167138a5ee95d27f9",
           "d2b008d50254111be3a74e97e0253407933a1dbc1ba4ab427529b994955296c7"}
    assert not (covered & p8k), "a refusal may not reach an artifact its boards never showed"


def test_refusal_scoped_to_one_artifact_read_as_scoped_to_a_lineage__selection_survives_until_superseded():
    """And a standing SELECTION is not cancelled by a refusal of something else."""
    selection = {"decision": "D-2026-09-11-1", "selected": "P-8k", "superseded_by": None}
    refusal = {"verdict": "MESH_VISUAL_REUSE", "status": "REFUSED",
               "subject_sha256": "7f33522a3c39dc79cce999443ac8ba5dff86516263aa6b5595b4a53537b0e0ed"}
    assert selection["superseded_by"] is None
    assert refusal["subject_sha256"] != "P-8k"
    live = selection["superseded_by"] is None and refusal["subject_sha256"] not in ("P-8k",)
    assert live, "the P-8k selection is still live; nothing in the refusal names it"


# ---------------------------------------------------------------------
# unmeasured_in_one_record_read_as_unmeasured_everywhere
# ---------------------------------------------------------------------
def test_unmeasured_in_one_record_read_as_unmeasured_everywhere__the_join_finds_it():
    """The record that fooled me, asserted to no longer fool the resolver.

    Reading foundation.json alone, I reported to Gary that the wrist had no
    station. The resolver joins the records instead, and every clause of the
    join is exercised in tests/unit/components/test_stations.py.
    """
    from factory.components import stations as ST

    older_unmeasured = ST.Candidate(
        name="wrist-left", kind=ST.UNMEASURED, source="contracts/.../foundation.json",
        authority="BINDS", lineage_id="lord-z-full-rebuild-v1", subject_sha256="s",
        utc="2026-09-11T00:00:00Z")
    newer_measured = ST.Candidate(
        name="wrist-left", kind=ST.SECTION, source="contracts/.../pre-authoring-geometry.json",
        authority="BINDS", lineage_id="lord-z-full-rebuild-v1", subject_sha256="s",
        utc="2026-09-18T00:00:00Z", value={"station": {"t": 0.7375}})
    answer = ST.resolve_station(".", "wrist-left", wanted=ST.SECTION, scan=False,
                                extra=[older_unmeasured, newer_measured])
    assert answer.resolved
    assert answer.kind == ST.SECTION, "an UNMEASURED must not outrank a measurement"
    # and the absence is not evidence in the other direction either
    only_absence = ST.resolve_station(".", "knee-left", wanted=ST.SECTION, scan=False,
                                      extra=[ST.Candidate(name="knee-left", kind=ST.UNMEASURED,
                                                          source="f.json", authority="BINDS")])
    assert not only_absence.resolved
    assert only_absence.value is None, "an absence may not be filled in with a default"


def test_unmeasured_in_one_record_read_as_unmeasured_everywhere__a_section_is_not_a_pivot():
    """And the measurement the join DOES find still is not the answer asked for."""
    from factory.components import stations as ST

    section = ST.Candidate(name="wrist-left", kind=ST.SECTION, source="pre.json", authority="BINDS",
                           lineage_id="L", subject_sha256="s", value={"station": {"t": 0.7375}})
    assert ST.resolve_station(".", "wrist-left", wanted=ST.SECTION, scan=False, extra=[section]).resolved
    pivot = ST.resolve_station(".", "wrist-left", wanted=ST.PIVOT, scan=False, extra=[section])
    assert not pivot.resolved, "a measured limb section must not be returned as a bend pivot"


# ---------------------------------------------------------------------
# rule_rows_read_as_outcome_count
# ---------------------------------------------------------------------
def _rigbody_shaped_record():
    """The shape of lord-z-rigbody-20260922T102726Z, reduced to what matters.

    Fifteen correction rows. Two of them carry `rule: None` -- clusters the
    dispatcher matched no rule for, so nothing was applied to them. The
    evidence document then sorts rows into `kept` and `reverted`, and the
    `reverted` array carries those two no-rule rows as well, which is how it
    comes to hold fourteen.
    """
    rows = []
    for i in range(12):
        rows.append({"cluster": i, "rule": "joint_band_reblend:elbow", "result": "reverted"})
    rows.append({"cluster": 12, "rule": "joint_band_reblend:wrist", "result": "kept"})
    rows.append({"cluster": 13, "rule": None, "result": "reverted"})
    rows.append({"cluster": 14, "rule": None, "result": "reverted"})
    return {"corrections": rows,
            "kept": [r for r in rows if r["result"] == "kept"],
            "reverted": [r for r in rows if r["result"] != "kept"]}


def applications_and_outcomes(record):
    """Derive what was DONE, which is not what the record CONTAINS."""
    rows = record["corrections"]
    applied = [r for r in rows if r.get("rule")]
    return {"rows": len(rows),
            "applications": len(applied),
            "reverted": len([r for r in applied if r["result"] != "kept"]),
            "kept": len([r for r in applied if r["result"] == "kept"]),
            "no_rule_rows": len([r for r in rows if not r.get("rule")])}


def test_rule_rows_read_as_outcome_count__an_array_length_is_not_an_outcome_count():
    """The record would have fooled the reader, and is asserted not to now.

    `len(corrections)` is 15 and `len(reverted)` is 14, which is exactly the
    "14 of 15 rule applications" that was reported. Neither number is an
    application count: two rows had no rule at all.
    """
    rec = _rigbody_shaped_record()
    assert len(rec["corrections"]) == 15
    assert len(rec["reverted"]) == 14          # the number that was quoted
    got = applications_and_outcomes(rec)
    assert got["applications"] == 13, "a row with rule None is not an application"
    assert got["reverted"] == 12
    assert got["kept"] == 1
    assert got["no_rule_rows"] == 2
    assert got["reverted"] != len(rec["reverted"]), (
        "the reverted array's length must not be reported as the number reverted")
    assert got["applications"] != len(rec["corrections"]), (
        "the row count must not be reported as the number applied")


def test_rule_rows_read_as_outcome_count__a_kept_row_is_not_a_net_improvement():
    """The one kept rule is not a success, and the record cannot say so alone.

    The kept Left-wrist rule took its pose from 172 to 146. Against the bind
    that produced 44, and the hand stage that took 44 to 172, the net is 3.3x
    WORSE. A stage's own before/after says nothing about the lineage's.
    """
    stage = {"crossings_baseline": {"wrist_bend": 172}, "crossings_after": {"wrist_bend": 146}}
    lineage = [("rig-bind", 44), ("rig-correct-hands", 172), ("rig-correct-body", 146)]
    improved_within_the_stage = stage["crossings_after"]["wrist_bend"] < stage["crossings_baseline"]["wrist_bend"]
    assert improved_within_the_stage is True
    first, last = lineage[0][1], lineage[-1][1]
    assert last > first, "the lineage got worse even though the stage improved"
    assert round(last / first, 1) == 3.3


def test_every_class_has_a_negative_fixture():
    """A class named in RECORD_CLASSES with no fixture is a gap.

    The whole point of naming the category is that the next instance is
    recognised as a member rather than fixed as a one-off, so removing
    a member has to be a deliberate edit to this list.
    """
    names = [n for n in globals() if n.startswith("test_")]
    for record_class in RECORD_CLASSES:
        prefix = f"test_{record_class}__"
        assert any(n.startswith(prefix) for n in names), (
            f"record class {record_class!r} has no negative fixture")


def test_every_class_says_what_the_record_does_and_does_not_mean():
    """Each entry must draw the line, because the line IS the rule."""
    for record_class, text in RECORD_CLASSES.items():
        assert "says nothing about" in text or "different question" in text, (
            f"{record_class} does not say what its record fails to prove")


# ---------------------------------------------------------------------
# absent_record_root
# ---------------------------------------------------------------------
# Found 2026-09-07 running `tools.af.frontier` inside the z25 worktree.
# It reported nine finished lanes as READY and raised ORCHESTRATOR_DEFECT
# against them. Every one had a `result.json` saying DELIVERED -- in the
# MAIN checkout, because `builds/` is gitignored and no lane record ever
# travels with a branch. The frontier was not wrong about what it could
# see; it was reading "this tree has no record" as "this work never
# started", and those are different questions.


def test_absent_record_root__is_not_a_tree_full_of_unstarted_lanes(
        tmp_path, monkeypatch):
    """The loud half first: an empty tree really does read as nothing."""
    monkeypatch.setattr(frontier, "REPO", tmp_path)
    assert not (tmp_path / "builds" / "_agents").exists()
    assert frontier._lane_outcome("z20-cmc-multiaxis") is None

    # And with the record present, the SAME id measures delivered. The
    # difference is the checkout, not the work.
    _delivered_lane(tmp_path, "z20-cmc-multiaxis", [])
    assert frontier._lane_outcome("z20-cmc-multiaxis") == "DELIVERED"


def test_absent_record_root__does_not_make_a_finished_lane_startable(
        tmp_path, monkeypatch):
    """The consequence, not just the reader: with the records absent the
    frontier calls finished work READY and raises a defect against it."""
    monkeypatch.setattr(frontier, "REPO", tmp_path)
    monkeypatch.setattr(frontier, "_live_workers", lambda: 0)
    # CAPACITY NOW HAS TWO MORE INPUTS and a stub at
    # `_live_workers` alone stopped controlling it: `host_free`
    # is min(capacity - live_lanes(), memory_admits()), so this
    # test was measuring the real machine and reading 0 free.
    monkeypatch.setattr(frontier, "live_workers_detail", lambda: [])
    monkeypatch.setattr(
        frontier, "memory_headroom",
        lambda: {"total_gib": 128.0, "free_gib": 64.0,
                 "load_pct": 20, "commit_free_gib": 64.0})
    dag = {
        "schema_version": "af-dag-0.1.0",
        "resource_classes": {"host": {"capacity": 4}},
        "nodes": [{"task_id": "lane", "state": "DELIVERED",
                   "resource": "host", "depends_on": []}],
    }
    path = tmp_path / "agents" / "dag"
    path.mkdir(parents=True)
    (path / "m.json").write_text(json.dumps(dag), encoding="utf-8")

    without = frontier.evaluate("m")
    assert without["ready"] == ["lane"]
    assert without["orchestrator_defect"] is True

    _delivered_lane(tmp_path, "lane", [])
    with_record = frontier.evaluate("m")
    assert with_record["ready"] == []
    assert with_record["done"] == ["lane"]
    assert with_record["orchestrator_defect"] is False


def test_absent_record_root__a_lead_node_still_measures_from_its_evidence(
        tmp_path, monkeypatch):
    """Which is why a Lead-delivered node names a path that must EXIST:
    it is the one kind of finished work a worktree can still measure."""
    monkeypatch.setattr(frontier, "REPO", tmp_path)
    node = {"task_id": "z25-thumb-pinch-feasibility", "state": "DELIVERED",
            "delivered_by": "lead", "evidence": "docs/r14/evidence/x.json"}

    assert frontier._lead_outcome(node) is None
    target = tmp_path / "docs" / "r14" / "evidence"
    target.mkdir(parents=True)
    (target / "x.json").write_text("{}", encoding="utf-8")
    assert frontier._lead_outcome(node) == "DELIVERED"


# ---------------------------------------------------------------------
# shrunken_scored_subject
# ---------------------------------------------------------------------
# Found 2026-09-07 by `z29-production-weight-repair`, authoring a thumb
# ramp into a candidate's own vertex groups. Re-probing the saved
# candidate returned 20 FEWER vertices per hand, every one inside the
# declared edit domain: `vertex_region` is a DOMINANT-influence label at
# floor 0.5 on a SINGLE bone, the even ramp left rings C and D at 0.4655
# and 0.4999, and `posed_hand_probe` drops an unlabelled vertex from the
# region map WITH NO ERROR. Score the candidate against its own probe and
# the crossing count falls because the subject got smaller. That reads as
# progress and is not.
#
# z29's own numbers were unaffected -- its scorer takes labels from the
# BASE coarse probe -- but the hazard fires the moment a coarse probe is
# regenerated from a candidate, which is exactly what "regenerate
# candidate-dependent evidence" asks a lane to do.

_FLOOR = 0.5
_REGION_ORDER = ("thumb", "index", "middle", "little", "palm")


def _label_region(weights):
    """`posed_hand_probe`'s rule: first region at or above the floor.

    A vertex clearing the floor on no bone is simply ABSENT from the
    map -- not an error, not a sentinel, not a warning.
    """
    labelled = {}
    for vertex, per_bone in weights.items():
        for region in _REGION_ORDER:
            if per_bone.get(region, 0.0) >= _FLOOR:
                labelled[vertex] = region
                break
    return labelled


def _count_pairs(region_map, pairs):
    """A crossing survives only while BOTH of its vertices are labelled."""
    return sum(1 for a, b in pairs if a in region_map and b in region_map)


def test_shrunken_scored_subject__a_falling_count_is_not_progress():
    """The count falls, and nothing about the geometry changed."""
    base = {v: {"thumb": 0.62} for v in range(6)}
    # the authored ramp -- same mesh, same positions, two rings pushed
    # just under the dominant floor
    candidate = dict(base)
    candidate[4] = {"thumb": 0.4999, "little": 0.4001}
    candidate[5] = {"thumb": 0.4655, "little": 0.4345}

    pairs = [(0, 1), (2, 3), (4, 5)]
    base_map, cand_map = _label_region(base), _label_region(candidate)

    assert len(cand_map) == len(base_map) - 2, "the subject must shrink"
    assert _count_pairs(cand_map, pairs) < _count_pairs(base_map, pairs)

    # the honest derivation holds the SUBJECT fixed and scores the
    # candidate's geometry against the base's labels -- and then the
    # improvement is revealed as zero.
    held = _count_pairs(base_map, pairs)
    assert held == _count_pairs(base_map, pairs) == 3, (
        "with the subject held fixed nothing cleared -- the drop was "
        "entirely the two unlabelled vertices")


def test_shrunken_scored_subject__the_dropped_vertices_are_still_in_the_mesh():
    """Unlabelled is not absent, and not repaired.

    The vertices are present, carry weight, and still intersect. Only
    the LABEL went away, so a reader that equates "not in the region
    map" with "not a defect" has confused a naming rule with anatomy.
    """
    # NOTE the shape this forces: with only two influences, normalisation
    # guarantees one of them clears 0.5, so a vertex can only go
    # unlabelled once its mass is split THREE ways. That is exactly what
    # a ramp across a transition does.
    candidate = {0: {"thumb": 0.62, "palm": 0.38},
                 1: {"thumb": 0.4999, "little": 0.3000, "palm": 0.2001}}
    region_map = _label_region(candidate)

    assert 1 not in region_map, "no region clears the floor, so unlabelled"
    assert 1 in candidate, "but still a vertex of the mesh"
    # nothing was removed -- the mass is intact and still normalised, it
    # is merely split below the single-bone floor
    assert abs(sum(candidate[1].values()) - 1.0) < 1e-9
    assert max(candidate[1].values()) < _FLOOR


def test_shrunken_scored_subject__a_probe_must_report_the_delta_not_swallow_it():
    """A subject that changed size has to say so.

    This is the assertion that would have caught it: comparing two
    scores is only meaningful once the two subjects are the same size,
    so the size delta is part of the evidence, never an implementation
    detail.
    """
    base = {v: {"thumb": 0.62} for v in range(6)}
    candidate = dict(base)
    candidate[5] = {"thumb": 0.4655, "little": 0.4345}

    base_map, cand_map = _label_region(base), _label_region(candidate)
    delta = len(base_map) - len(cand_map)

    assert delta == 1
    comparable = delta == 0
    assert not comparable, (
        "the two scores are NOT comparable, and a report that presents "
        "them side by side without the delta is presenting a bookkeeping "
        "change as a measurement")


# ---------------------------------------------------------------------
# quantised_digest_across_a_round_trip
# ---------------------------------------------------------------------
# Found 2026-09-07 by `z30-collar-skinning-repair`. Right vertex 537 was
# authored at 0.267735 and came back from the probe at 0.267734 -- one
# unit in the sixth place. The measured disagreement between the two
# fields was 2.8e-08, THIRTY TIMES SMALLER than the quantum the digest
# rounds to; the value simply straddles a bucket boundary, so the noise
# is enough to move it across. Quantising the digest fixed an earlier
# insertion-order blindness and did NOT turn it into an equality test.


def _quantise(value, places=6):
    """The digest's own rounding. A boundary value is not stable."""
    return round(float(value), places)


def test_quantised_digest_across_a_round_trip__differs_without_a_change():
    # the lane's real pair: authored 0.267735, probed back 0.267734,
    # a value sitting just above the bucket boundary at 0.2677345
    authored = 0.26773451
    probed = authored - 2.8e-08          # float32 round-trip noise

    assert abs(authored - probed) < 1e-7, "the fields agree"
    assert _quantise(authored) != _quantise(probed), (
        "yet the quantised digests differ, because the value sits on a "
        "bucket boundary -- so a digest mismatch here is not evidence "
        "of a change")


def test_quantised_digest_across_a_round_trip__still_catches_a_real_edit():
    """The guard must not become 'ignore all digest mismatches'.

    A genuine authored change is orders of magnitude larger than
    round-trip noise and must still register.
    """
    authored, edited = 0.26773451, 0.30
    assert _quantise(authored) != _quantise(edited)
    assert abs(authored - edited) > 1e-3, "a real edit, not noise"


# ---------------------------------------------------------------------
# frame_digest_without_pixels
# ---------------------------------------------------------------------
# Found 2026-09-07 by the same lane. All 24 clay frames differed by
# sha256 from the previous run INCLUDING the neutral-pose pairs, where
# the evaluated surface provably IS the rest surface -- and the measured
# maximum absolute pixel difference on those pairs was ZERO. The images
# are identical and the files are not. Every `boards.json` this campaign
# has written indexes frames by digest alone, z29's included.


def _frames_differ(a_sha, b_sha, max_abs_pixel_delta):
    """The honest predicate: pixels decide, digests only suggest."""
    return max_abs_pixel_delta > 0


def test_frame_digest_without_pixels__identical_images_have_different_bytes():
    a_sha, b_sha = "a" * 64, "b" * 64
    assert a_sha != b_sha, "the files differ"
    assert not _frames_differ(a_sha, b_sha, max_abs_pixel_delta=0), (
        "but the images do not, so a digest-only index reports a change "
        "that no viewer could ever see")


def test_frame_digest_without_pixels__a_real_difference_still_reports():
    assert _frames_differ("a" * 64, "b" * 64, max_abs_pixel_delta=88)


# ---------------------------------------------------------------------
# prose_decision_row
# ---------------------------------------------------------------------
# Found 2026-09-08 by lane w1-approval-reader, which could not answer
# ANY gate query: `factory/visualapproval.py` called `.get()` on a
# `decision` that is a bare string. Five canonical rows are shaped that
# way -- seqs 402, 414 and 419 carry prose rulings, 407 and 410 carry
# null -- and every one of them is a real Gary decision about scope of
# work, correctly recorded, that simply is not a visual verdict.
#
# It is a member of THIS category and not merely a type bug. The reader
# took "this row does not have the shape I expect" and turned it into a
# crash, and a crash reports NOTHING -- so every saved PENDING report
# downstream was a historical output being read as today's state. The
# rule is the same one: a record's SHAPE is a statement about what that
# record contains, never about what is true now.


def test_prose_decision_row__does_not_crash_the_approval_reader():
    """The live chronicle, queried at the one gate that was held."""
    import factory.visualapproval as VA

    answer = VA.resolve_gate(REPO_ROOT, "lord-zyvrax",
                             "GATE-LB-VR1-VISUAL")
    assert answer["resolution"] == VA.PENDING
    assert answer["off_vocabulary_verdicts"] == ["VISUAL_PASS MASTER"]


def test_prose_decision_row__is_not_a_visual_verdict():
    """A scope ruling must not be counted as an answer to a gate.

    The opposite failure to the crash, and the more dangerous one: a
    reader that merely shrugged at the wrong shape could count
    "APPROVED: bounded region authoring of the thumb-little web" as an
    approval of something visual. It is a permission to do work.
    """
    import json

    import factory.visualapproval as VA

    rows = [json.loads(line) for line in
            (REPO_ROOT / "chronicle" / "lord-zyvrax" / "events.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    prose = [r for r in rows if r.get("event_type") == "decided"
             and not isinstance(r.get("decision"), dict)]
    assert [r["seq"] for r in prose] == [402, 407, 410, 414, 419]
    for row in prose:
        assert not VA._is_visual_decision(row), row["seq"]


def test_prose_decision_row__does_not_crash_the_supersession_rule():
    """The LATENT half, closed before anything triggered it.

    `writer._verdict_of` had the same assumption and is reached from
    `may_supersede`, the function that decides whether a machine may
    withdraw a human refusal. Nothing currently supersedes a prose row,
    so it never fired -- and every one of those rows is a scope ruling,
    which is exactly what a Lead closes out with a supersession.
    """
    import json

    from factory.chronicle import writer as W

    rows = [json.loads(line) for line in
            (REPO_ROOT / "chronicle" / "lord-zyvrax" / "events.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    prose = [r for r in rows if r.get("event_type") == "decided"
             and not isinstance(r.get("decision"), dict)]
    lead = {"actor_type": "lead", "event_type": "decided"}
    for row in prose:
        assert W._verdict_of(row) == ""
        assert W.may_supersede(lead, row) is True


def test_prose_decision_row__a_real_refusal_is_still_protected():
    """The negative control that keeps the repair from being a hole.

    Returning "" for an unreadable decision would be a false green if it
    also returned "" for a structured REJECT_VISUAL. It does not: a
    machine still may not withdraw Gary's refusal, which is the whole
    asymmetry `may_supersede` exists for.
    """
    from factory.chronicle import writer as W

    refusal = {"event_type": "decided", "actor_type": "gary",
               "decision": {"verdict": "REJECT_VISUAL"}}
    lead = {"actor_type": "lead", "event_type": "decided"}
    assert W._verdict_of(refusal) == "REJECT_VISUAL"
    assert W.may_supersede(lead, refusal) is False


# ---------------------------------------------------------------------
# driver_verdict_from_exit_code
# ---------------------------------------------------------------------
# Found 2026-09-08 by lane w1-instrument-guards, which fixed the PRODUCER
# -- g3_poses had announced `ok: True` as a literal beside five clipping
# failures -- and then reported that its fix changed nothing, because
# `tools/lb_retopo.py` and `tools/lb_rig.py` wrote
#
#     "stage_outcome": "PASS" if proc.returncode == 0 else "FAIL"
#
# and overwrote the producer's verdict with their own. Lane
# w1-driver-verdict replayed all 19 shipped stage runs through the
# repaired join: 18 still PASS and exactly one flips.
#
# It is a member of THIS category because `stage_outcome` is a RECORD.
# Reading it as "the stage's measurements passed" is reading a record as
# a statement about what is true -- when what it actually recorded was
# that a process exited.
#
# The lane asked whether these belong here. They do, and per CLAUDE.md
# the next instance joins the category rather than being fixed as a
# one-off. Four more launchers carry the same construction and are NOT
# repaired yet: lb_unity, lb_face, lb_qa and lb_motion.


def _join():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_lbretopo_for_category", REPO_ROOT / "tools" / "lb_retopo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_driver_verdict_from_exit_code__zero_with_failures_is_not_a_pass():
    """The exact shape of the g3_poses run that started this."""
    joined = _join().join_outcome(
        0, {"stage": "g3_poses", "ok": True,
            "failures": [{"pose": "shoulder_raise"}, {"pose": "elbow_bend"},
                         {"pose": "hip_flex"}, {"pose": "knee_bend"},
                         {"pose": "neck_turn"}]})
    assert joined["stage_outcome"] == "FAIL", joined
    # The two facts stay SEPARATE in the record. `stage_returncode` is
    # among what the join consumed, and the announcement is reported
    # beside the verdict rather than replacing it.
    assert "stage_returncode" in joined["stage_outcome_joined"]
    assert joined["announced_ok"] is True, (
        "the stage announced ok:True and the record still says so; the "
        "join disagrees with it rather than editing it")
    assert len(joined["stage_outcome_decided_by"]) == 1
    assert "failures" in joined["stage_outcome_decided_by"][0]


def test_driver_verdict_from_exit_code__an_absent_payload_is_unmeasured():
    """UNMEASURED is never PASS, which is the rule an exit code broke.

    A stage that announced nothing did not announce success. The old
    construction called that PASS because the process exited zero.
    """
    module = _join()
    for payload, error in ((None, "the stage printed no announcement"),
                           (None, None)):
        joined = module.join_outcome(0, payload, error)
        assert joined["stage_outcome"] == "UNMEASURED", joined
        assert joined["stage_outcome"] != "PASS"


def test_driver_verdict_from_exit_code__a_clean_run_still_passes():
    """The positive control. 18 of 19 shipped runs read PASS after this.

    Without it the repair could be "call everything FAIL", which refuses
    nothing and measures nothing.
    """
    joined = _join().join_outcome(
        0, {"stage": "s1_scaffold", "ok": True, "failures": []})
    assert joined["stage_outcome"] == "PASS", joined


def test_driver_verdict_from_exit_code__a_nonzero_code_still_fails():
    """The other direction. A crash is a FAIL whatever it announced."""
    joined = _join().join_outcome(
        1, {"stage": "s1_scaffold", "ok": True, "failures": []})
    assert joined["stage_outcome"] == "FAIL", joined


def test_driver_verdict_from_exit_code__four_launchers_are_still_open():
    """The class is NOT closed, and the category must not imply it is.

    Two of six drivers are repaired. `lb_face` and `lb_unity` drive the
    LB-FACE1 and Unity stages, which are on the SHIPPED Zyvrax path, so
    a stage there can still exit 0 with announced failures and be
    recorded as PASS. Asserted so that repairing them is a deliberate
    edit to this list rather than something nobody notices is missing.
    """
    import re

    still_open = ("lb_unity.py", "lb_face.py", "lb_qa.py", "lb_motion.py")
    # `lb_motion` names its process `ran`, not `proc`. A pattern that
    # only knew `proc` reported it as ALREADY REPAIRED -- which is the
    # same class of error as the defect: a search that does not find a
    # thing is not a thing that is not there.
    pattern = re.compile(
        r'"stage_outcome":\s*"PASS"\s+if\s+\w+\.returncode\s*==\s*0')
    found = [name for name in still_open
             if pattern.search(
                 (REPO_ROOT / "tools" / name).read_text(encoding="utf-8"))]
    assert sorted(found) == sorted(still_open), (
        "a launcher was repaired -- remove it from this list in the same "
        "change, and say so")


# ---------------------------------------------------------------------
# planning_doc_without_artifacts
# ---------------------------------------------------------------------
# Made by the Lead on 2026-09-08 and caught by Codex. `h1-input-pack`
# was marked DELIVERED, `delivered_by: lead`, evidence a markdown
# document -- while its OWN `open_for_the_lead` entry said "the
# pose-consistent views do not exist yet" and its acceptance required
# actual views, digests and crops.
#
# One state field was answering for two different things: a finished
# document and an unstarted artifact. The document was real; the
# delivery was not. And because the paid-submission boundary depended on
# that node, a document briefly stood between the factory and a spend
# request.
#
# The repair is structural rather than a stricter reading: the plan and
# the artifacts are separate nodes now, so neither can speak for the
# other.


def _artifact_node(root, *, outputs, present):
    """A node claiming DELIVERED with N of its outputs actually on disk."""
    for rel in outputs[:present]:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    return {"task_id": "n", "state": "DELIVERED", "delivered_by": "lead",
            "evidence": "docs/a-document.md",
            "required_outputs": list(outputs), "resource": "host",
            "depends_on": []}


def artifacts_present(node, root):
    """Do this node's required outputs exist? A helper the DAG can use.

    Deliberately trivial. The defect was never that this was hard to
    compute -- it is that nobody computed it.
    """
    missing = [rel for rel in node.get("required_outputs", [])
               if not (pathlib.Path(root) / rel).is_file()]
    return (not missing), missing


def test_planning_doc_without_artifacts__does_not_read_as_delivered(tmp_path):
    """THE EXACT STATE I CREATED, asserted to be refusable."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a-document.md").write_text("a good plan\n",
                                                     encoding="utf-8")
    node = _artifact_node(
        tmp_path,
        outputs=["docs/r14/evidence/h1-views/views.json"], present=0)

    assert node["state"] == "DELIVERED", "the record says delivered"
    ok, missing = artifacts_present(node, tmp_path)
    assert ok is False, "and the artifacts are not there"
    assert missing == ["docs/r14/evidence/h1-views/views.json"]


def test_planning_doc_without_artifacts__the_document_is_not_the_artifact(
        tmp_path):
    """A document existing proves a document exists.

    The evidence path resolved perfectly, which is what made the state
    look sound at a glance.
    """
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a-document.md").write_text("plan\n",
                                                     encoding="utf-8")
    node = _artifact_node(tmp_path, outputs=["docs/views/v.json"],
                          present=0)
    assert (tmp_path / node["evidence"]).is_file()
    assert artifacts_present(node, tmp_path)[0] is False


def test_planning_doc_without_artifacts__must_not_unlock_paid_submission(
        tmp_path):
    """The consequence, which is the reason this is a category member.

    A spend boundary that depends on an artifact node must not become
    reachable because a DOCUMENT about that artifact was written.
    """
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a-document.md").write_text("plan\n",
                                                     encoding="utf-8")
    node = _artifact_node(tmp_path, outputs=["docs/views/v.json"],
                          present=0)

    def edge_satisfied(dep, root):
        return dep["state"] == "DELIVERED" and artifacts_present(dep, root)[0]

    assert edge_satisfied(node, tmp_path) is False, (
        "a paid-submission boundary was one document away from reachable")


def test_planning_doc_without_artifacts__a_real_delivery_still_passes(
        tmp_path):
    """The positive control. Refusing every DELIVERED fixes nothing."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a-document.md").write_text("plan\n",
                                                     encoding="utf-8")
    node = _artifact_node(tmp_path, outputs=["docs/views/v.json"],
                          present=1)
    ok, missing = artifacts_present(node, tmp_path)
    assert ok is True and missing == []


def test_planning_doc_without_artifacts__the_live_dag_no_longer_conflates_them():
    """LIVE. The two are separate nodes and the artifact one is not done.

    Asserted against the real DAG, because the repair is structural: if
    they were ever merged back into one node, this fails.
    """
    import json

    dag = json.loads(
        (REPO_ROOT / "agents" / "dag" / "af-r14.json").read_text("utf-8"))
    nodes = {n["task_id"]: n for n in dag["nodes"]}

    assert "h1-input-pack" not in nodes, (
        "the conflated node must not come back")
    assert nodes["h1-input-plan"]["state"] == "DELIVERED"

    # THE INVARIANT IS CONDITIONAL, and stating it that way is the whole
    # lesson. The first version asserted the artifact node is NEVER
    # delivered, which was true only while the files were missing and
    # became wrong the moment they existed -- a test that has to be
    # edited when the work succeeds is pinning a moment, not a rule.
    #
    # The rule: it may say DELIVERED only if its required outputs are on
    # disk. That holds before, during and after.
    views = nodes["h1-input-views"]
    if views["state"] == "DELIVERED":
        for rel in views.get("required_outputs", []):
            assert (REPO_ROOT / rel).is_file(), (
                f"h1-input-views claims DELIVERED and {rel} is not "
                f"there -- this is the exact state that was corrected")

    boundary = nodes["HUMAN_BOUNDARY:h1-bounded-cost"]
    assert "h1-input-views" in boundary["depends_on"], (
        "the spend boundary must depend on the ARTIFACTS, never on the "
        "document about them")


def _evaluate_against(dag):
    """Run the real frontier over a synthetic DAG on a quiet machine.

    Everything about the HOST is pinned -- memory, live workers, the
    Blender lease, lane blockers -- because these fixtures are about
    what the board can SEE, and a test whose verdict moved with the
    developer's free RAM would be measuring the wrong thing entirely.
    The DAG traversal and the boundary join are the real code.
    """
    import contextlib
    from unittest import mock

    pins = [
        mock.patch.object(frontier, "load_dag", lambda m: dag),
        mock.patch.object(frontier, "live_workers_detail", lambda: []),
        mock.patch.object(frontier, "_live_workers", lambda: 0),
        mock.patch.object(frontier, "memory_headroom",
                          lambda: {"total_gib": 64.0, "free_gib": 32.0,
                                   "load_pct": 20,
                                   "commit_free_gib": 32.0}),
        mock.patch.object(frontier, "_blender_busy", lambda: False),
        mock.patch.object(frontier, "_lane_outcome", lambda t: None),
        mock.patch.object(frontier, "_has_worktree", lambda t: False),
        mock.patch.object(frontier, "lane_blockers",
                          lambda repo=None: {"human_ruling": [],
                                             "unclassified": [],
                                             "malformed": [],
                                             "unclassified_count": 0,
                                             "malformed_count": 0}),
    ]
    with contextlib.ExitStack() as stack:
        for pin in pins:
            stack.enter_context(pin)
        return frontier.evaluate(dag.get("milestone", "AF-NEGATIVE"))


# ---------------------------------------------------------------------
# empty_withheld_list
# ---------------------------------------------------------------------

def test_empty_withheld_list__a_boundary_nobody_asked_is_not_a_finished_board():
    """The sentence in CLAUDE.md, reproduced and then refused.

    `af-lead` reported "the board is finished; nothing is left to do"
    while the whole limb pipeline waited on a ruling. This is the
    mechanism, and it is invisible from any single record:

      `decide()` learns about a HUMAN_BOUNDARY only from WITHHELD rows.
      `frontier` skips every `resource: human` node when computing
      READY, so such a node is never ready, therefore never withheld.
      `blocked` was not a board key at all. So a node stopped dead
      behind an unasked boundary appeared in NEITHER input, and an
      empty `withheld` list read as "nothing is blocked".

    NEGATIVE FIXTURE: exactly that board -- zero startable, zero
    running, zero withheld, zero refillable, and one node whose only
    unmet edge points at a NOT_ASKED human boundary. It used to produce
    READY_FOR_GARY / "the board is finished". It must not now.
    """
    dag = {
        "milestone": "AF-NEGATIVE",
        "resource_classes": {"blender": {"capacity": 1},
                             "unity": {"capacity": 1},
                             "host": {"capacity": 12}},
        "nodes": [
            {"task_id": "HUMAN_BOUNDARY:the-question", "state": "NOT_ASKED",
             "resource": "human", "depends_on": [],
             "what": "may we spend the money"},
            {"task_id": "real-work", "state": "READY", "resource": "host",
             "depends_on": ["HUMAN_BOUNDARY:the-question"]},
        ],
        "human_decisions_outstanding": [],
    }
    evaluation = _evaluate_against(dag)

    # The board really is empty in every place `decide()` used to look.
    assert evaluation["startable_now"] == []
    assert evaluation["running"] == []
    assert evaluation["withheld"] == []
    assert "real-work" in evaluation["blocked"]

    board = B.from_frontier(evaluation)
    assert board["withheld"] == []
    assert board["human_decisions_outstanding"] == []

    row = SV.decide(board)
    assert row["verdict"] == SV.NEEDS_GARY
    assert "NOT finished" in row["why"]
    assert "HUMAN_BOUNDARY:the-question" in row["why"]
    assert "never put to Gary" in row["why"]
    assert "real-work" in row["why"]
    assert "the board is finished" not in row["why"]


def test_empty_withheld_list__an_answered_boundary_never_asks_again():
    """The other direction, and it is the same defect mirrored.

    A join that reported every human node would interrupt Gary about
    APPROVED, REJECTED and EXECUTED boundaries forever -- inventing a
    question from a record, which is what this whole category refuses.
    An answer is an answer whichever way it went.
    """
    for state in ("APPROVED", "REJECTED", "EXECUTED", "RULED", "TERMINAL",
                  "DEFERRED", "SUPERSEDED"):
        dag = {
            "milestone": "AF-NEGATIVE",
            "resource_classes": {"blender": {"capacity": 1},
                                 "unity": {"capacity": 1},
                                 "host": {"capacity": 12}},
            "nodes": [
                {"task_id": "HUMAN_BOUNDARY:answered", "state": state,
                 "resource": "human", "depends_on": []},
                {"task_id": "real-work", "state": "READY",
                 "resource": "host",
                 "depends_on": ["HUMAN_BOUNDARY:answered"]},
            ],
            "human_decisions_outstanding": [],
        }
        evaluation = _evaluate_against(dag)
        assert evaluation["open_human_boundaries"] == [], (
            f"{state} is an answer and must not re-interrupt Gary")
        assert SV.decide(B.from_frontier(evaluation))["verdict"] != (
            SV.NEEDS_GARY), state


def test_empty_withheld_list__pending_is_not_reported_as_never_asked():
    """PENDING was put to Gary. NOT_ASKED was not. Do not conflate them.

    Both stop work, so both are reported -- but telling him a question
    he has already been given has "never been asked" is the same class
    of misstatement, arriving from the other side.
    """
    dag = {
        "milestone": "AF-NEGATIVE",
        "resource_classes": {"blender": {"capacity": 1},
                             "unity": {"capacity": 1},
                             "host": {"capacity": 12}},
        "nodes": [
            {"task_id": "HUMAN_BOUNDARY:with-him", "state": "PENDING",
             "resource": "human", "depends_on": []},
            {"task_id": "real-work", "state": "READY", "resource": "host",
             "depends_on": ["HUMAN_BOUNDARY:with-him"]},
        ],
        "human_decisions_outstanding": [],
    }
    evaluation = _evaluate_against(dag)
    rows = evaluation["open_human_boundaries"]

    assert len(rows) == 1
    assert rows[0]["ever_asked"] is True
    assert rows[0]["state"] == "PENDING"

    why = SV.decide(B.from_frontier(evaluation))["why"]
    assert "already with Gary and unanswered" in why
    assert "never put to Gary" not in why


def test_empty_withheld_list__the_live_board_is_not_finished():
    """LIVE. Not a fixture -- the real DAG, today.

    If this ever passes trivially because nothing is blocked, the
    assertion below says so rather than quietly proving nothing.
    """
    evaluation = frontier.evaluate("AF-R14")
    rows = evaluation["open_human_boundaries"]
    if not rows:
        pytest.skip("no boundary is currently stopping work")

    row = SV.decide(B.from_frontier(evaluation))

    # THE RULE, NOT THE MOMENT. This asserted NEEDS_GARY, which was true
    # only while nothing was startable. Once Gary ANSWERED the bounded
    # cost, real work became startable and CONTINUE is the correct
    # verdict -- an open boundary elsewhere does not stop a factory that
    # has work to do, which is this module's own founding rule.
    #
    # What must hold either way: the board is never reported FINISHED
    # while a boundary is stopping work.
    assert "the board is finished" not in row["why"]
    if not evaluation["startable_now"] and not evaluation["running"]:
        assert row["verdict"] == SV.NEEDS_GARY, (
            "nothing to do and a boundary open -> Gary is the blocker")
    else:
        # WORK EXISTS, so an open boundary elsewhere does not stop the
        # factory. The verdict is CONTINUE -- or FAILED, when the work
        # is startable beside a FREE SLOT, because `orchestrator_defect`
        # outranks CONTINUE by design and reconciles to exit 3 rather
        # than 4. Asserting CONTINUE alone pinned one of the two, and
        # the board moved to the other the moment a lane became
        # launchable.
        assert row["verdict"] in (SV.CONTINUE, SV.FAILED), row["verdict"]
        if row["verdict"] == SV.FAILED:
            from tools.af import lead as L
            assessment = B.assess(evaluation=evaluation)
            assert L.exit_code_for(assessment) == L.EXIT_CONTINUE, (
                "a defect is not terminal and is not exit 4")


# ---------------------------------------------------------------------
# delivered_gate_that_said_no
# ---------------------------------------------------------------------

def test_delivered_gate_that_said_no__a_rejection_unlocks_nothing():
    """LIVE COST. This one was paid for in credits.

    `h1-rest-form-inspection` exists to open a generated mesh and reject
    a wrong one CHEAPLY, before expensive Blender production. On
    2026-09-08 it did exactly that -- REJECT_REST_FORM on a mesh whose
    forearm came back as a second hand -- and the frontier immediately
    reported `h1-construction-loop` startable and told the Lead to
    launch a Blender writer onto the mesh that had just been refused.

    The state field answers "did this node finish?". It was being read
    as "did the thing it judged pass?". Same class, one more instance.
    """
    dag = {
        "milestone": "AF-NEGATIVE",
        "resource_classes": {"blender": {"capacity": 1},
                             "unity": {"capacity": 1},
                             "host": {"capacity": 12}},
        "nodes": [
            {"task_id": "gate", "state": "DELIVERED", "resource": "host",
             "depends_on": [], "verdict": "REJECT_REST_FORM",
             "delivered_by": "lead", "evidence": "CLAUDE.md"},
            {"task_id": "expensive-work", "state": "READY",
             "resource": "blender", "depends_on": ["gate"]},
        ],
        "human_decisions_outstanding": [],
    }
    evaluation = _evaluate_against(dag)

    # THE GATE ITSELF MUST MEASURE FINISHED, or this test passes for the
    # wrong reason. The first version pointed `evidence` at a file that
    # does not exist, so the gate measured NOT_CUT, `satisfied` returned
    # False on the missing-outcome branch, and the verdict guard was
    # never reached at all.
    assert "gate" in evaluation["done"], (
        "the gate must be FINISHED, or the verdict guard is untested")

    assert "expensive-work" not in evaluation["startable_now"]
    assert "expensive-work" not in evaluation["ready"]
    assert "expensive-work" in evaluation["blocked"]
    assert "gate" in evaluation["blocked"]["expensive-work"]


def test_delivered_gate_that_said_no__an_acceptance_still_unlocks():
    """The other half, or the fix is just a padlock.

    A gate that says YES must still satisfy its dependents, and a gate
    with no verdict at all behaves as it always did.
    """
    from tools.af import frontier as F

    def board(**gate):
        node = {"task_id": "gate", "state": "DELIVERED",
                "resource": "host", "depends_on": [],
                "delivered_by": "lead", "evidence": "CLAUDE.md"}
        node.update(gate)
        return _evaluate_against({
            "milestone": "AF-NEGATIVE",
            "resource_classes": {"blender": {"capacity": 1},
                                 "unity": {"capacity": 1},
                                 "host": {"capacity": 12}},
            "nodes": [node,
                      {"task_id": "next", "state": "READY",
                       "resource": "host", "depends_on": ["gate"]}],
            "human_decisions_outstanding": []})

    assert "next" in board(verdict="ACCEPT")["startable_now"]
    assert "next" in board(verdict="PASS")["startable_now"]
    assert "next" in board()["startable_now"], "no verdict must not block"


def test_delivered_gate_that_said_no__the_live_rest_form_rejection():
    """LIVE, on the real DAG. Not a fixture."""
    dag = json.loads((REPO_ROOT / "agents" / "dag" / "af-r14.json")
                     .read_text(encoding="utf-8"))
    nodes = {n["task_id"]: n for n in dag["nodes"]}
    gate = nodes["h1-rest-form-inspection"]
    if gate.get("verdict") not in ("REJECT_REST_FORM", "REJECT"):
        pytest.skip("the rest form is not currently rejected")

    assert gate["state"] == "DELIVERED", (
        "delivering a NO is the gate succeeding")
    result = frontier.evaluate("AF-R14")
    assert "h1-construction-loop" not in result["startable_now"]
    assert "h1-construction-loop" in result["blocked"]


# ---------------------------------------------------------------------
# answered_boundary_that_still_blocks
# ---------------------------------------------------------------------

def _human_dag(state):
    return {
        "milestone": "AF-NEGATIVE",
        "resource_classes": {"blender": {"capacity": 1},
                             "unity": {"capacity": 1},
                             "host": {"capacity": 12}},
        "nodes": [
            {"task_id": "HUMAN_BOUNDARY:may-we", "state": state,
             "resource": "human", "depends_on": []},
            {"task_id": "the-work", "state": "READY", "resource": "host",
             "depends_on": ["HUMAN_BOUNDARY:may-we"]},
        ],
        "human_decisions_outstanding": [],
    }


def test_answered_boundary_that_still_blocks__an_answer_unlocks():
    """LIVE COST. Gary paid 30 credits behind this edge.

    He authorised the bounded cost, ran the submission and took
    delivery of a mesh -- and the whole h1 chain still computed BLOCKED
    behind HUMAN_BOUNDARY:h1-bounded-cost, because a `resource: human`
    node is skipped by the measurement loop, never receives a
    `measured` value, and so could never satisfy an edge.

    The invariant that a LANE cannot satisfy a human edge is unchanged.
    What satisfies it is a HUMAN ANSWER, which is the only thing that
    ever could.
    """
    for granted in ("APPROVED", "EXECUTED", "RULED", "ANSWERED"):
        result = _evaluate_against(_human_dag(granted))
        assert "the-work" in result["startable_now"], granted


def test_answered_boundary_that_still_blocks__a_refusal_does_not():
    """A rejection is an ANSWER and must not read as permission.

    Without this the fix would turn every decided boundary into a green
    edge, including the ones Gary said no to.
    """
    for refused in ("REJECTED", "REFUSED", "DENIED", "WITHDRAWN"):
        result = _evaluate_against(_human_dag(refused))
        assert "the-work" not in result["startable_now"], refused
        assert "the-work" in result["blocked"], refused


def test_answered_boundary_that_still_blocks__unasked_still_withholds():
    """And the original behaviour survives where it was right."""
    for pending in ("NOT_ASKED", "PENDING", "SOMETHING_NOBODY_DEFINED"):
        result = _evaluate_against(_human_dag(pending))
        assert "the-work" not in result["startable_now"], pending
        assert "the-work" in result["blocked"], pending


def test_answered_boundary_that_still_blocks__the_live_h1_chain_moved():
    """LIVE. The bounded cost was answered and paid; work must follow."""
    dag = json.loads((REPO_ROOT / "agents" / "dag" / "af-r14.json")
                     .read_text(encoding="utf-8"))
    nodes = {n["task_id"]: n for n in dag["nodes"]}
    boundary = nodes["HUMAN_BOUNDARY:h1-bounded-cost"]
    if str(boundary.get("state", "")).upper() != "EXECUTED":
        pytest.skip("the bounded cost is not currently executed")

    result = frontier.evaluate("AF-R14")
    assert "h1-rest-form-inspection" not in result["blocked"], (
        "an answered, paid boundary must not still block its dependent")


# ---------------------------------------------------------------------
# historical_count_in_a_live_state_test
# ---------------------------------------------------------------------

def test_historical_count_in_a_live_state_test__the_packet_is_derived():
    """LIVE. Four tests pinned a count the driver no longer produces.

    `test_the_packets_only_certifiable_cells_are_all_hand_cells`,
    `test_the_stake_is_every_certifiable_cell_in_the_packet`,
    `test_the_body_camera_ALONE_unlocks_zero_cells` and
    `test_the_conjunction_holds_across_every_body_region` all asserted
    SIX certifiable cells. The live driver derives TWO, and it is right
    to: every CURL-driving pose is refused while no contract is
    supplied, and `driver.packet()` takes no contract parameter at all,
    so the refusal is STRUCTURAL rather than a state the call could
    have avoided. `open_hand` drives no curl and survives; fist, point,
    pinch and opposition do not.

    Nothing regressed. A number measured on one day was asserted as a
    property of a derivation that runs every time.

    What the tests claim now is the RULE -- every certifiable cell is a
    hand cell, every refusal carries a reason, and the two body-camera
    blockers are conjunctive -- with the counts derived.
    """
    import datetime as dt

    from factory.bodycam import document
    from factory.packet import driver

    packet = driver.packet(now=dt.datetime(2026, 9, 4, tzinfo=dt.UTC))
    certifiable = packet["census"]["cells_with_a_certifiable_pair"]

    assert certifiable, "an empty packet would make every rule vacuous"
    assert all(c.startswith("hand:") for c in certifiable), certifiable

    # THE REFUSALS CARRY REASONS. A cell that lost certifiability
    # because a reason went MISSING is a different fact from one refused
    # on a stated ground, and only the second is intended.
    for row in packet["rows"]:
        if not row["cell_id"].startswith("hand:") or                 row["cell_id"] in certifiable:
            continue
        for panel in row["panels"]:
            if panel.get("leg") is not None and panel["state"] == "impossible":
                assert panel.get("why"), (row["cell_id"], panel["leg"])

    # and the conjunction, which is the actual finding, holds whatever
    # the counts are.
    delta = document.certifiability_delta()
    baseline = delta["neither"]["count"]
    assert baseline > 0
    assert delta["region_only"]["count"] == baseline
    assert delta["camera_only"]["count"] == baseline
    assert delta["both"]["count"] > baseline
    assert delta["verdict"].startswith("CONJUNCTIVE")


# ---------------------------------------------------------------------
# descriptive_field_read_as_scheduler_state
# ---------------------------------------------------------------------
# Added 2026-09-11 with the Lord Z direct-Lead mission. AF-R15 projects
# every direct step as a node whose `execution` block says
# CANONICAL_LEAD_DIRECT / UNRESOLVED / broker_launch false. Those fields
# are documentation for a reader. The frontier never reads them; what
# keeps the node off the board is `state: DEFERRED`, and nothing else.

def _lord_z_direct_nodes(dag):
    return [n for n in dag["nodes"]
            if (n.get("execution") or {}).get("mode") == "CANONICAL_LEAD_DIRECT"]


def test_descriptive_field_read_as_scheduler_state__prose_grants_nothing(
        tmp_path, monkeypatch):
    """NEGATIVE. Flip one projected node to READY and leave every
    descriptive field saying 'direct, unresolved, no broker'. The
    frontier schedules it anyway: the prose was never a guard."""
    dag = frontier.load_dag("AF-R15")
    direct = _lord_z_direct_nodes(dag)
    assert direct, "AF-R15 must carry the direct projection"
    target = next(n for n in direct
                  if n["resource"] == "host" and not n.get("depends_on"))
    assert target["execution"]["scheduler_authority"] == "UNRESOLVED"
    assert target["execution"]["broker_launch"] is False
    target["state"] = "READY"
    path = tmp_path / "agents" / "dag" / "af-r15.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dag), encoding="utf-8")
    monkeypatch.setattr(frontier, "REPO", tmp_path)
    result = frontier.evaluate("AF-R15")
    tid = target["task_id"]
    assert tid in result["ready"] or tid in result["running"]
    assert tid not in result["closed"]


def test_descriptive_field_read_as_scheduler_state__the_live_projection_is_deferred():
    """LIVE. Every projected direct node is DEFERRED and therefore
    CLOSED to the frontier; none is ready, startable or done."""
    dag = frontier.load_dag("AF-R15")
    direct = _lord_z_direct_nodes(dag)
    assert direct
    result = frontier.evaluate("AF-R15")
    for node in direct:
        tid = node["task_id"]
        assert node["state"] == "DEFERRED", tid
        assert tid in result["closed"], tid
        assert tid not in result["ready"] and tid not in result["done"], tid
        assert tid not in result["startable_now"], tid


# ---------------------------------------------------------------------
# record_not_live member: `coordinate_write_not_evaluated`
#
# A coordinate edit is not a movement. On a shape-keyed mesh the Basis
# key is authoritative and `mesh.vertices` is overridden, so a writer
# that sets `mesh.vertices` reports a delta that never reaches evaluated,
# rendered or exported geometry. Lord Z's `Beeruz_Body` carries 62 shape
# keys and its Basis already diverges from `mesh.vertices` by 3.042 mm;
# a band taper written that way moved nothing, and the cuff/body crossing
# count came back byte-identical three runs in a row.
#
# The fixtures below are NEGATIVE: each is a record that WOULD have
# fooled the old reader, asserted to no longer fool it.
# ---------------------------------------------------------------------

def _coordinate_write_is_valid(record):
    """A coordinate edit counts only if evaluated geometry moved by the
    intended amount. The intent alone is not evidence."""
    intended = record.get("intended_move_mm")
    evaluated = record.get("evaluated_move_mm")
    if intended is None or evaluated is None:
        return False
    return abs(evaluated - intended) <= 1e-3


def test_coordinate_write_not_evaluated__a_coordinate_only_write_is_refused():
    """NEGATIVE. The old coordinate-only behaviour: the writer set
    `mesh.vertices`, recorded the delta it intended, and evaluated
    geometry did not move at all."""
    old_behaviour = {
        "writer": "mesh.vertices.foreach_set('co')",
        "mesh_has_shape_keys": True,
        "intended_move_mm": 7.0,
        "vertices_written": 1923,
        "evaluated_move_mm": 0.0,
    }
    assert not _coordinate_write_is_valid(old_behaviour)


def test_coordinate_write_not_evaluated__a_shapekey_aware_write_passes():
    """POSITIVE control, so the refusal above is not vacuous: the same
    delta applied to Basis and every key block does move evaluated
    geometry, and every key's offset from Basis is unchanged."""
    corrected = {
        "writer": "Basis + all 62 key blocks, identical delta",
        "mesh_has_shape_keys": True,
        "intended_move_mm": 7.0,
        "evaluated_move_mm": 7.000029,
        "max_shape_key_delta_change_mm": 0.0,
    }
    assert _coordinate_write_is_valid(corrected)
    assert corrected["max_shape_key_delta_change_mm"] == 0.0


def test_coordinate_write_not_evaluated__a_vertex_count_is_not_movement():
    """NEGATIVE. A large `vertices_written` looks like work and says
    nothing about whether anything moved."""
    record = {"vertices_written": 1923, "intended_move_mm": 3.0,
              "evaluated_move_mm": 0.0}
    assert record["vertices_written"] > 0
    assert not _coordinate_write_is_valid(record)


# ---------------------------------------------------------------------
# record_not_live members: `replacement_left_the_original` and
# `object_name_as_uniqueness_proof`
#
# Gary, 2026-09-17: "The repeated duplication is an architectural
# pipeline defect: the system preserves obsolete fused geometry and
# appends its replacement."
#
# Lord Z's cuff was rebuilt four times. The fourth reached a visual
# review carrying TWO complete cuff bands per forearm, each with its own
# gold rims and full ornament, and every instrument agreed it was fine:
# zero triangle crossings in all five poses, 0.8 mm clearance, 2.000 mm
# uniform shell thickness, zero sentinel texels, and a board reporting
# `one_body_one_cuff_per_side: true`.
#
# That last record is the whole class. It counted objects NAMED ArmCuff
# (two) and full-figure meshes (one). A cuff fused into `Beeruz_Body`
# owns no object, so a name census cannot see it; and the refit had
# deliberately expanded the new cuff until it ENCLOSED the old one, so a
# collision check could not see it either.
#
# The fixtures below are NEGATIVE: each is a record that WOULD have
# fooled the old readers, asserted to no longer fool them.
# ---------------------------------------------------------------------

_TARGET_SHA = ("7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941"
               "ec03d1f")

#: The census the rejected candidate actually measures, once an
#: instrument exists that counts layers instead of names. Taken from
#: `builds/_work/lord-z-showcase/m2m3-layer-census-rejected-v3`.
_REJECTED_CENSUS = {
    "counts_fused_as_an_instance": True,
    "features": {"arm_cuff": {
        "Left": {"samples": 1152, "stacked_samples": 347,
                 "instances": [
                     {"owner": "Beeruz_Body", "fused": True,
                      "samples": 474},
                     {"owner": "Beeruz_ArmCuff_Left", "fused": False,
                      "samples": 900}]},
        "Right": {"samples": 1152, "stacked_samples": 448,
                  "instances": [
                      {"owner": "Beeruz_Body", "fused": True,
                       "samples": 579},
                      {"owner": "Beeruz_ArmCuff_Right", "fused": False,
                       "samples": 937}]}}},
}


def _replacement_rules(declaration, census):
    """The rule numbers the Replacement Contract refuses, as a set."""
    from factory.qa import replacement

    rows = replacement.contract_refusals(declaration, census,
                                         target=_TARGET_SHA)
    return {int(r.split(":")[0].split()[1]) for r in rows}


def test_replacement_left_the_original__old_fused_cuff_plus_new_cuff():
    """NEGATIVE. The real rejected candidate.

    `cuff_refit.py` computed no old-face set at all and recorded
    `vertices_written_to_body: 0`. Two cuffs per side, and the inner one
    is owned by the body.
    """
    declaration = {
        "stage": "cuff_refit",
        "operation": None,
        "feature": "arm_cuff",
        "receiving_object": "Beeruz_Body",
        "ownership_mask": {},
        "uniqueness_evidence": "object_name_census",
        "compared_with": "previous_candidate",
        "approved_target": {},
        "numeric_verdict": "PASS",
    }
    rules = _replacement_rules(declaration, _REJECTED_CENSUS)
    # 1 no declaration, 5 two instances, 6 one of them fused,
    # 8 stacked surfaces, 10 a green verdict beside it
    assert {1, 5, 6, 8, 10} <= rules, sorted(rules)


def test_replacement_left_the_original__a_replace_that_removed_nothing():
    """NEGATIVE. The RESHAPE shape: `faces_deleted: 0` as a virtue.

    `cuff_band_replace.py` says "reshape, do not delete" in its own
    header and `rebuild_from_b.py` records
    `body_faces_deleted_for_them: 0`. Re-forming garment faces into
    "skin" leaves their texels garment -- 244,095 of the wrist band's
    427,199 on foundation B -- so the old feature is still visible and a
    declared REPLACE has to answer for it.
    """
    declaration = {
        "stage": "rebuild_from_b",
        "operation": "REPLACE",
        "feature": "arm_cuff",
        "receiving_object": "Beeruz_Body",
        "ownership_mask": {
            "Left": {"faces": 1463, "face_index_sha256": "c" * 64,
                     "components": 1, "boundary_loops": 2},
            "Right": {"faces": 1437, "face_index_sha256": "d" * 64,
                      "components": 1, "boundary_loops": 2}},
        "preservation_scope": "outside_the_mask",
        "preserved_inside_mask": 1463,          # reshaped, not deleted
        "uniqueness_evidence": "feature_layer_census",
        "compared_with": "approved_target",
        "approved_target": {"sha256": _TARGET_SHA},
        "numeric_verdict": "PASS",
    }
    rules = _replacement_rules(declaration, _REJECTED_CENSUS)
    # 3 preserved INSIDE the mask, 4 the old feature still fused in
    assert 3 in rules and 4 in rules, sorted(rules)


def test_replacement_left_the_original__old_fused_garment_plus_recovered():
    """NEGATIVE. The garments and ornaments, same shape as the cuff.

    `ornament_recover.py` records `faces_on_body` and removes none of
    them, so the recovered medallion, collar, pendant and buckle sit
    over their own originals; `waist_component_fix.py` builds shells
    beside a body that still wears the waist garment.
    """
    census = {
        "counts_fused_as_an_instance": True,
        "features": {"waist_garment": {"Front": {
            "samples": 1152, "stacked_samples": 612,
            "instances": [
                {"owner": "Beeruz_Body", "fused": True, "samples": 700},
                {"owner": "OUT_waist_sash", "fused": False,
                 "samples": 880}]}}},
    }
    declaration = {
        "stage": "waist_component_fix",
        "operation": "ADD",
        "feature": "waist_garment",
        "receiving_object": "Beeruz_Body",
        "ownership_mask": {},
        "uniqueness_evidence": "feature_layer_census",
        "compared_with": "approved_target",
        "approved_target": {"sha256": _TARGET_SHA},
        "numeric_verdict": "PASS",
    }
    rules = _replacement_rules(declaration, census)
    assert {5, 6, 8, 10} <= rules, sorted(rules)


def test_replacement_left_the_original__hidden_scaffolding_by_the_body():
    """NEGATIVE. The four-arm incident.

    `cuffs-textured.blend` held 27 mesh objects: duplicated cleanup code
    left two full 1,959,522-face master instances behind
    `hide_render = True`, and a deny-list-by-prefix subject selection
    UN-HID them for the board. A census that counts only what is
    currently visible cannot see a duplicate waiting to be un-hidden, so
    the instrument reports both numbers and they have to agree.
    """
    ent = {"samples": 1152, "stacked_samples": 0,
           "visible_instances": 1,
           "instances_including_hidden": 3,
           "instances": [{"owner": "Beeruz_ArmCuff_Left",
                          "fused": False, "samples": 1152}]}
    # the visible count alone says the candidate is clean...
    assert len(ent["instances"]) == 1
    assert ent["stacked_samples"] == 0
    # ...and the hidden count is what the four-arm board proved matters
    assert ent["instances_including_hidden"] > len(ent["instances"]), (
        "a hidden duplicate is one deny-list away from being rendered; "
        "hide_render is not removal")


def test_replacement_left_the_original__one_object_two_visible_layers():
    """NEGATIVE. A single named object carrying two feature layers.

    Counting layers by OWNING OBJECT alone would collapse this to one,
    which is why the layer test is "same owner AND within the gap"
    rather than either half by itself.
    """
    census = {
        "counts_fused_as_an_instance": True,
        "features": {"arm_cuff": {"Left": {
            "samples": 1152, "stacked_samples": 903,
            "instances": [
                {"owner": "Beeruz_ArmCuff_Left",
                 "layer_index_within_owner": 0, "fused": False,
                 "samples": 1152},
                {"owner": "Beeruz_ArmCuff_Left",
                 "layer_index_within_owner": 1, "fused": False,
                 "samples": 903}]}}},
    }
    ent = census["features"]["arm_cuff"]["Left"]
    assert len({i["owner"] for i in ent["instances"]}) == 1, (
        "one object -- a name census reports a single cuff here")
    declaration = {
        "stage": "SYNTHETIC one object, two layers",
        "operation": "ADD",
        "feature": "arm_cuff",
        "receiving_object": "Beeruz_Body",
        "ownership_mask": {},
        "uniqueness_evidence": "feature_layer_census",
        "compared_with": "approved_target",
        "approved_target": {"sha256": _TARGET_SHA},
        "numeric_verdict": "PASS",
    }
    rules = _replacement_rules(declaration, census)
    assert {5, 8, 10} <= rules, sorted(rules)


def test_replacement_left_the_original__the_single_cuff_control_passes():
    """POSITIVE control, so the five refusals above are not vacuous."""
    from factory.qa import replacement

    decl, census, target = replacement.positive_control()
    assert replacement.contract_refusals(decl, census,
                                         target=target) == []


def test_object_name_as_uniqueness_proof__the_real_board_record():
    """NEGATIVE. Verbatim from `m2m3-cuff-refit-board/`.

    This record was written beside renders showing two stacked cuff
    bands per forearm, and nothing in it is false. It is an answer to a
    different question.
    """
    record = {
        "full_figure_meshes": ["Beeruz_Body"],
        "cuffs": ["Beeruz_ArmCuff_Left", "Beeruz_ArmCuff_Right"],
        "one_body_one_cuff_per_side": True,
    }
    # every clause of it is true
    assert len(record["full_figure_meshes"]) == 1
    assert len(record["cuffs"]) == 2
    assert record["one_body_one_cuff_per_side"] is True
    # and it is not evidence of uniqueness
    declaration = {
        "stage": "cuff_refit_board",
        "operation": "ADD",
        "feature": "arm_cuff",
        "receiving_object": "Beeruz_Body",
        "ownership_mask": {},
        "uniqueness_evidence": "object_name_census",
        "compared_with": "approved_target",
        "approved_target": {"sha256": _TARGET_SHA},
        "numeric_verdict": "PASS",
    }
    assert 7 in _replacement_rules(declaration, _REJECTED_CENSUS), (
        "an object-name census was accepted as the uniqueness proof")


def test_object_name_as_uniqueness_proof__zero_collisions_is_not_one():
    """NEGATIVE. The collision survey, which agreed with the name census.

    0 genuine crossings and 0 touch contacts on both sides in all five
    poses -- because the refit had expanded the new cuff until it
    enclosed the old one. Rule 8 refuses stacked surfaces EVEN AT ZERO
    COLLISIONS for exactly this reason.
    """
    numeric = {"genuine_crossings": 0, "touch_contacts": 0,
               "min_clearance_mm": 0.8, "shell_thickness_mm": 2.0,
               "poses_clear": 5}
    assert numeric["genuine_crossings"] == 0
    declaration = {
        "stage": "cuff_refit",
        "operation": "ADD",
        "feature": "arm_cuff",
        "receiving_object": "Beeruz_Body",
        "ownership_mask": {},
        "uniqueness_evidence": "feature_layer_census",
        "compared_with": "approved_target",
        "approved_target": {"sha256": _TARGET_SHA},
        "numeric_verdict": "PASS",
    }
    rules = _replacement_rules(declaration, _REJECTED_CENSUS)
    assert 8 in rules, "a collision-free stack was accepted"
    assert 10 in rules, "a green numeric verdict outvoted the duplicate"


def test_object_name_as_uniqueness_proof__the_live_contract_refuses_it():
    """The live join: the committed contract must forbid it in its data.

    Asserting the predicate is not enough -- the pipeline contract is
    what a future stage reads, and a row nominating object names would
    reopen the hole silently.
    """
    doc = json.loads(
        (REPO_ROOT / "contracts" / "pipeline"
         / "replacement-contract.json").read_text(encoding="utf-8"))
    assert doc["status"] == "BINDING"
    assert len(doc["gates"]) == 10
    for row in doc["stages"]:
        assert row["uniqueness_evidence"] == "feature_layer_census", \
            row["stage"]


# ---------------------------------------------------------------------
# verified_return_reads_as_admissible
# ---------------------------------------------------------------------
#
# The DCC return is the newest record in the repository and the most
# persuasive one yet: it re-hashes byte for byte, it names its parent
# exchange by digest, and it refuses to be re-parented. All of that is
# true and none of it says the thing a reader wants from it.
# `factory/dcc/ingest.py` is where the receipt is JOINED against the
# live mission, lineage, parent candidate, open operations, tool
# clearance and surface ownership -- and where every absent producer
# reports UNMEASURED instead of clearance.

def _dcc_return(tmp_path, *, mission_id="lord-z-phase-2",
                lineage_id="lord-z-full-rebuild-v1",
                parent="b" * 64, owners=("body", "eye")):
    """One sealed, byte-verified return. The receipt, complete."""
    from factory.dcc.attempts import create_attempt, seal_return
    from factory.dcc.exchange import build_exchange

    src = tmp_path / "src"
    src.mkdir(parents=True, exist_ok=True)
    mesh = src / "target.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\n", encoding="utf-8")
    board = src / "target-front-clay.png"
    board.write_bytes(b"PNG target board")

    record = build_exchange(
        tmp_path,
        {"operation_id": "op-a", "avatar_id": "lord-z",
         "mission_id": mission_id, "lineage_id": lineage_id,
         "candidate_id": "lord-z-dcc-pilot",
         "parent_candidate_sha256": parent,
         "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED", "units": "METERS",
         "tool_capability": "TOPOLOGY_TRANSFER",
         "tool_version_required": "unpinned-evaluation",
         "permitted_changes": ["VERTEX_POSITIONS"],
         "frozen_properties": ["VERTEX_ORDER"]},
        [{"role": "target_mesh", "source": mesh},
         {"role": "target_board", "source": board}],
        tmp_path / "packages" / "op-a" / "exchange")
    attempt = create_attempt(tmp_path, record.manifest_path,
                             "faceform-wrap", "attempt-001")
    manifest = {"schema": "af-dcc-return/1",
                "exchange_sha256": attempt.exchange_sha256,
                "attempt_id": "attempt-001", "operator": "gary",
                "topology_mode": "PRESERVED",
                "authoring_note": "Restored the collar."}
    if owners is not None:
        manifest["surface_owners"] = list(owners)

    out = tmp_path / "from-wrap"
    out.mkdir(exist_ok=True)
    returned = out / "out.obj"
    returned.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\n", encoding="utf-8")
    capture = out / "candidate-front-clay.png"
    capture.write_bytes(b"PNG candidate board")
    return seal_return(attempt, manifest,
                       {"game_resolution_mesh": returned,
                        "candidate_board": capture})


def _dcc_live(**over):
    """A LiveState with every producer present. Tests only."""
    from factory.dcc import ingest
    from factory.dcc.model import ToolState

    class _Observed:
        capability = "faceform-wrap"
        technology_id = "faceform-wrap"
        state = ToolState.READY
        use_scope = "EVALUATION_ONLY"
        reasons = ()

    values = {"mission_id": "lord-z-phase-2",
              "lineage_id": "lord-z-full-rebuild-v1",
              "parent_candidate_sha256": "b" * 64,
              "active_operation_ids": frozenset({"op-a"}),
              "mission_authority": ingest.RESOLVED,
              "probe": lambda capability: _Observed(),
              "derived_from": ("hand-built; tests only",)}
    values.update(over)
    return ingest.LiveState(**values)


def test_verified_return_reads_as_admissible__a_stale_mission_is_refused(
        tmp_path):
    """The receipt verifies. It still may not enter."""
    from factory.dcc import ingest
    from factory.dcc.attempts import verify_return

    path = _dcc_return(tmp_path, mission_id="lord-z-hand-repair")
    # the record is INTACT -- this is not a tampering fixture
    assert verify_return(tmp_path, path)["attempt_id"] == "attempt-001"

    with pytest.raises(ingest.IngestRefused) as caught:
        ingest.authorize_ingest(tmp_path, path,
                                _dcc_live(mission_id="lord-z-phase-2"))
    assert any("mission mismatch" in reason
               for reason in caught.value.refusals)


def test_verified_return_reads_as_admissible__an_absent_producer_is_unmeasured(
        tmp_path):
    """No producer is UNMEASURED, and UNMEASURED refuses.

    Three separate absences, each of which had a permissive reading
    available: no parent derivation is not "any parent will do", no
    probe is not "the tool is fine", and no ownership declaration is
    not "nothing is duplicated".
    """
    from factory.dcc import ingest

    path = _dcc_return(tmp_path, owners=None)
    with pytest.raises(ingest.IngestRefused) as caught:
        ingest.authorize_ingest(
            tmp_path, path,
            _dcc_live(parent_candidate_sha256=None, probe=None))
    unmeasured = [r for r in caught.value.refusals if ingest.UNMEASURED in r]
    assert len(unmeasured) == 3, caught.value.refusals


def test_verified_return_reads_as_admissible__ownership_is_per_feature(
        tmp_path):
    """Gary's Stage A correction, enforced.

    One avatar instance does not require one connected mesh component,
    so four named owners admit; two objects claiming `body` do not.
    """
    from factory.dcc import ingest

    assert ingest.ownership_is_unique(
        ["body", "eye_l", "eye_r", "garment"]) == (True, "")
    ok, why = ingest.ownership_is_unique(["body", "body"])
    assert ok is False and "exactly one owner" in why


def test_verified_return_reads_as_admissible__the_live_authority_is_derived():
    """Measured off the live plan, not pinned in this test.

    The assertion is an IDENTITY against `factory.components.mission`,
    so the day the authority is genuinely resolved this fixture follows
    it rather than freezing a historical word.
    """
    from factory.components import mission
    from factory.dcc import ingest

    state = ingest.live_state_from_repository(REPO_ROOT)
    assert state.mission_authority == mission.SCHEDULER_AUTHORITY
    assert state.mission_authority != ingest.RESOLVED
    assert state.derived_from, "a derivation must say where it came from"
    ok, why = ingest.authority_is_resolved(state)
    assert ok is False and "fails closed" in why


def test_verified_return_reads_as_admissible__a_current_return_still_admits(
        tmp_path):
    """The control. The join ADMITS when every fact actually matches;
    a check that refuses everything proves nothing about either one."""
    from factory.dcc import ingest

    authorization = ingest.authorize_ingest(
        tmp_path, _dcc_return(tmp_path), _dcc_live())
    assert authorization.operation_id == "op-a"
    assert authorization.forbidden_downstream == ingest.FORBIDDEN_DOWNSTREAM


# ---------------------------------------------------------------------
# subagent_prose_reads_as_authority
# ---------------------------------------------------------------------
#
# THE INSTANCE THIS CLASS WAS NAMED FOR. The `dcc-t5-wrap` lane needed a
# place for a DECLARED_REPLACEMENT return to state its new topology, and
# `schema/af-dcc-return-1.schema.json` has no such field and is
# `additionalProperties: false`. The lane proposed a sealed artifact
# ROLE called `declared_topology`, wrote it into the contract file it
# owned, enforced it in `wrap.py`, and RAISED IT AS AN OPEN QUESTION in
# its own report -- "T6 and T7 must use the same convention or the
# adapters will disagree".
#
# The Lead then answered that question in a COMMIT MESSAGE headed
# "LEAD RULING for T6/T7". That is the defect. The lane behaved
# correctly: it stayed inside its owned paths, it committed nothing, it
# flagged the gap, and every mention of Gary in its files DENIES
# authority rather than claiming it. What turned a proposal into a
# convention was the Lead writing prose into a place nothing reads.
#
# Nothing here deletes the proposal. It may well be the right design.
# Whether it is right and whether it was decided are different
# questions, which is the whole of this category.

#: The \b is load-bearing, and it is written here as an escape
#: rather than pasted: a heredoc once turned it into a literal
#: 0x08 BACKSPACE byte, which made two of these five
#: alternatives unmatchable while the test went on passing.
#: Without the boundary, `git\s+\w` matches inside "digit x"
#: and the scanner flags prose about fingers instead.
_GIT_CALL = re.compile(
    r"""\bgit\b\s*\(|\bgit\b\s+\w|["']log["']|rev-list|for-each-ref""")


def _wrap_contract():
    from factory.dcc import wrap

    return json.loads(wrap.REQUIREMENTS_PATH.read_text(encoding="utf-8"))


def test_subagent_prose_reads_as_authority__a_lane_contract_carries_none():
    """Committed is not ratified, and the file says so about itself."""
    document = _wrap_contract()
    provenance = document["provenance"]
    assert provenance["authored_by"] == "SUBAGENT"
    assert provenance["lane"] == "dcc-t5-wrap"
    assert provenance["authority"] == "NONE"
    assert provenance["ratified_by"] is None


def test_subagent_prose_reads_as_authority__an_unratified_rule_refuses():
    """A proposal that EXECUTES is indistinguishable from a decision.

    The gate is asserted at the contract and in the code that reads it,
    so a later edit that re-opens the rule has to change both.
    """
    from factory.dcc import wrap

    rule = _wrap_contract()["preservation_rules"]["DECLARED_REPLACEMENT"]
    assert rule["status"] == "PROPOSED_NOT_RATIFIED"
    assert rule["ratified_by"] is None
    assert rule["status"] != wrap.RATIFIED


def test_subagent_prose_reads_as_authority__no_ruling_is_read_from_git():
    """A commit message is not a ratification mechanism.

    The reason is STRUCTURAL rather than stylistic: nothing in
    `factory/` asks git for commit MESSAGE text, so a ruling written
    into a commit message is unreachable by construction. Reading git
    history is fine and two modules do it -- `archaeology.py` counts
    commits with `rev-list --left-right --count` and lists refs with
    `for-each-ref --format=%(refname:short)`. A ref name and a count
    are measurements. A subject line is prose, and prose is where an
    agent would put a ruling nobody gave.
    """
    message_formats = ("%s", "%B", "%b", "%(contents", "--pretty")
    offenders = []
    for path in sorted((REPO_ROOT / "factory").rglob("*.py")):
        for number, line in enumerate(
                path.read_text(encoding="utf-8",
                               errors="replace").splitlines(), 1):
            # A word boundary, not the substring: "digit %s: ..." contains
            # both `git ` and `%s`, and matched this rule until it did
            # not. A scanner that flags prose about fingers is not
            # measuring what it claims to measure.
            if not _GIT_CALL.search(line):
                continue
            if any(token in line for token in message_formats):
                if "refname" in line:
                    continue      # a ref NAME, not a message
                offenders.append(
                    f"{path.relative_to(REPO_ROOT)}:{number}: "
                    f"{line.strip()}")
    assert offenders == [], (
        f"these lines ask git for commit message text; the moment one of "
        f"them feeds an authorisation, a commit message becomes a "
        f"ruling: {offenders}")


def test_subagent_prose_reads_as_authority__lane_gary_mentions_are_denials():
    """The lane did NOT claim a Gary ruling, and that is measured.

    Every occurrence of the name in the files it authored denies
    authority rather than asserting it. Recorded as a positive control
    so the class is not read as "the worker lied" -- it did not.
    """
    lane_files = [
        REPO_ROOT / "factory" / "dcc" / "wrap.py",
        REPO_ROOT / "contracts" / "dcc" / "wrap-return-requirements.json",
    ]
    claims = []
    for path in lane_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if "Gary" not in line:
                continue
            denies = any(word in line for word in
                         ("cannot", "never", "not ", "judges", "It cannot"))
            if not denies:
                claims.append(f"{path.name}: {line.strip()}")
    assert claims == [], (
        f"a lane-authored file asserts something about Gary rather than "
        f"denying authority: {claims}")


def test_subagent_prose_reads_as_authority__a_ratified_rule_still_runs(
        tmp_path, monkeypatch):
    """The control. A gate that refuses everything proves nothing.

    Flipping the status in a TEMPORARY copy re-opens the rule, which
    shows the refusal is bound to ratification and not to some unrelated
    breakage -- and that the checked-in contract is the only thing
    holding it shut.
    """
    from factory.dcc import wrap

    document = _wrap_contract()
    document["preservation_rules"]["DECLARED_REPLACEMENT"]["status"] = \
        wrap.RATIFIED
    path = tmp_path / "ratified.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(wrap, "REQUIREMENTS_PATH", path)
    wrap.load_requirements.cache_clear()
    try:
        rule = wrap.load_requirements()[
            "preservation_rules"]["DECLARED_REPLACEMENT"]
        assert rule["status"] == wrap.RATIFIED
    finally:
        wrap.load_requirements.cache_clear()


# ---------------------------------------------------------------------
# declared_digest_reads_as_the_program
# ---------------------------------------------------------------------
# Found 2026-09-19 reviewing the Task 11 adapter before Task 14. The
# executable's sha256 was a PARAMETER: `prepare(executable_sha256=...)`
# took it from whoever called, measured the bytes against THAT, and
# recorded it as the executable's identity. A caller who hashed the
# substituted program and passed the result would have produced a plan
# and a receipt that agreed with each other perfectly. The pin file --
# the one place a human configures a tool -- declared no digest at all.
#
# The correction moves the declaration onto the pin (`exe_sha256`, in
# the closed vocabulary), removes the parameter everywhere so no caller
# can supply one, measures the bytes at probe, prepare, before launch
# and AFTER the run, and records all three measurements on the receipt.

def _identity_pin(tmp_path, **over):
    import sys
    from pathlib import Path

    from factory.dcc.capabilities import ToolPin
    from factory.dcc.exchange import sha256_file

    fields = dict(
        capability="fake-tool", configured=True, exe=Path(sys.executable),
        required_version=".".join(str(p) for p in sys.version_info[:3]),
        version_args=("--version",), version_pattern=r"Python\s+(\d+\.\d+\.\d+)",
        mode="UNATTENDED", use_scope="EVALUATION_ONLY",
        technology_id="fake-tool", exe_sha256=sha256_file(sys.executable))
    fields.update(over)
    return ToolPin(**fields)


def test_declared_digest_reads_as_the_program__a_caller_cannot_declare_one(
        tmp_path):
    """The parameter is gone at every layer that used to take it."""
    import inspect

    from factory.dcc import adapter, gateway
    from factory.dcc import invocation as inv

    for fn in (inv.declare_executable, inv.plan_invocation, adapter.prepare,
               gateway.prepare):
        params = inspect.signature(fn).parameters
        assert "executable_sha256" not in params, fn.__qualname__
        assert "sha256" not in params, fn.__qualname__
    assert "executable_sha256" not in gateway.InvocationSpec.__dataclass_fields__
    with pytest.raises(TypeError):
        inv.declare_executable(_identity_pin(tmp_path), "0" * 64)


def test_declared_digest_reads_as_the_program__the_pin_is_measured_not_believed(
        tmp_path):
    """A pin whose declaration is not the bytes is refused before the
    program is started -- not even for --version."""
    from factory.dcc import capabilities as caps
    from factory.dcc import invocation as inv
    from factory.dcc.model import DccContractError

    pin = _identity_pin(tmp_path, exe_sha256="0" * 64)
    started = []
    observed = caps.probe_one(pin, runner=lambda argv: started.append(argv))
    assert observed.state is caps.ToolState.REFUSED
    assert started == []
    identity = inv.declare_executable(pin)       # declaring is allowed...
    with pytest.raises(DccContractError, match="sha256 mismatch"):
        inv._measure_executable(identity, "prepare")   # ...measuring refuses


def test_declared_digest_reads_as_the_program__a_pre_run_match_is_not_a_post_run_one(
        tmp_path):
    """The receipt carries three measurements, and the rule binds the
    LAST one: a program that changed while it ran is REFUSED with its
    artifacts, whatever the first two said."""
    import dataclasses

    from factory.dcc import invocation as inv

    pin = _identity_pin(tmp_path)
    identity = inv.declare_executable(pin)
    changed = dataclasses.replace(identity, sha256="f" * 64)
    refusals = []
    post = inv._post_run_executable(_fake_plan(tmp_path, changed), refusals)
    assert post == identity.sha256          # measured from the bytes
    assert refusals and "changed during the run" in refusals[0]


def test_declared_digest_reads_as_the_program__a_matching_program_still_runs(
        tmp_path):
    """The control: with the pin's declaration equal to the bytes,
    every measurement agrees and nothing is refused."""
    from factory.dcc import invocation as inv

    pin = _identity_pin(tmp_path)
    identity = inv.declare_executable(pin)
    assert inv._measure_executable(identity, "control") == identity.sha256
    refusals = []
    assert inv._post_run_executable(_fake_plan(tmp_path, identity), refusals) \
        == identity.sha256
    assert refusals == []


def _fake_plan(tmp_path, identity):
    """The minimum `_post_run_executable` reads: `.executable`."""
    from types import SimpleNamespace

    return SimpleNamespace(executable=identity)


# ---------------------------------------------------------------------
# gate_answered_with_empty_inputs
# ---------------------------------------------------------------------

#: The two wrist gates that describe a REVIEW, not a mesh, and the empty
#: inputs a mesh stage had for them on 2026-09-24.
_PACKET_GATES = ("matched_close_camera_target_comparison_is_present",
                 "a_distant_match_cannot_approve_a_failed_closeup")

_EMPTY_INPUTS = {
    "close_camera_comparison": {},
    "distant_match": None,
    "closeup_verdicts": [],
}


def _refusal_is_about_the_subject(gate_name, result, *, stage_can_supply):
    """Does this FAIL describe the subject, or the stage that asked?

    The join the category demands: a verdict is only about the subject
    when the stage that produced it could supply that gate's inputs.
    Returns True / False / None where the question was not asked.
    """
    status = result.get("status")
    if status == "UNMEASURED":
        return None          # the question was not asked, not answered NO
    if status != "FAIL":
        return True
    if gate_name not in stage_can_supply:
        return None
    return bool(stage_can_supply[gate_name])


def test_gate_answered_with_empty_inputs__a_mesh_stage_cannot_fail_a_review():
    """The fixture that made the writer refuse its own clean mesh.

    Both gates FAIL against empty inputs, and neither failure is a
    statement about geometry, materials or UVs.
    """
    from factory.qa import wristgates as WG

    for name in _PACKET_GATES:
        result = WG.BY_NAME[name].evaluate(_EMPTY_INPUTS)
        assert result["status"] in ("FAIL", "UNMEASURED")
        assert _refusal_is_about_the_subject(
            name, result, stage_can_supply={name: False}) in (None, False), (
                f"{name} refused on inputs the mesh stage never had; "
                f"reading that as a defect in the mesh is the whole bug")


def test_gate_answered_with_empty_inputs__the_same_gate_is_real_where_it_belongs(
        tmp_path, monkeypatch):
    """The positive control: asked where its inputs live, it works.

    Without this, "move the gate elsewhere" would be indistinguishable
    from "delete the gate".

    The inputs are REAL opened evidence, not labels. This control used
    to pass a packet of camera-id strings and a copied target digest --
    exactly the fabricated comparison that let a nonexistent target file
    pass gate 10 (fixed 2026-09-24; see factory/qa/reviewevidence.py).
    """
    import importlib.util
    from factory.qa import wristgates as WG

    spec = importlib.util.spec_from_file_location(
        "_packet_evidence_fixtures",
        REPO_ROOT / "tests/unit/qa/test_wrist_packet_evidence.py")
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    # Part E E2: the Scenario writes the preserved leaf-era final target (HISTORICAL_ONLY); since the Astral Diamond became the rank-1 target, the autouse fixture of
    # tests/unit/qa/test_wrist_packet_evidence.py binds the legacy contract for that file's own tests.  Loaded by path it does not apply here, so the same binding is made explicitly.
    # Production code is not weakened: the gate still refuses an image that is not the bound target (tests/unit/qa/test_wrist_packet_evidence.py).
    import functools
    from factory.qa import reviewevidence as _RE
    monkeypatch.setattr(_RE, "bound_target", functools.partial(
        _RE.bound_target, contract=REPO_ROOT / "contracts/reference/lord-z-final-target-legacy-leaf-2026-09-24.json"))
    scenario = fixtures.Scenario(tmp_path)
    packet = {
        "close_camera_comparison": scenario.claim(),
        "distant_match": {"view": "full-front", "verdict": "PASS"},
        "closeup_verdicts": [scenario.verdict("PASS")],
    }
    assert WG.BY_NAME[
        _PACKET_GATES[0]].evaluate(packet)["status"] == "PASS"
    assert WG.BY_NAME[
        _PACKET_GATES[1]].evaluate(packet)["status"] == "PASS"
    # and it still refuses a real defect, so it has not been softened
    bad = dict(packet, closeup_verdicts=[{"region": "wrist-Left",
                                          "verdict": "FAIL"}])
    assert WG.BY_NAME[_PACKET_GATES[1]].evaluate(bad)["status"] == "FAIL"


def test_gate_answered_with_empty_inputs__an_unasked_gate_is_not_a_pass():
    """Deferring a gate may not quietly become skipping it."""
    from factory.qa import wristgates as WG

    result = WG.BY_NAME[_PACKET_GATES[1]].evaluate(_EMPTY_INPUTS)
    assert result["status"] == "UNMEASURED", (
        "no close-up verdict at all must stay UNMEASURED; a deferred "
        "gate that reads PASS is worse than one nobody wrote")


def test_gate_answered_with_empty_inputs__the_live_writer_defers_them_by_name():
    """The live join: the stage must name what it cannot answer.

    A stage that silently drops a gate and one that never had it are
    indistinguishable from the receipt, which is how a gate disappears.
    """
    from blender_scripts.authoring.lord_z import wrist_corrected_candidate as W

    assert set(W.PACKET_GATES) == set(_PACKET_GATES)
    source = pathlib.Path(W.__file__).read_text(encoding="utf-8")
    assert "deferred_to_the_review_packet" in source
    # and the place they ARE answered exists
    packet = (REPO_ROOT / "tools" / "af" / "wrist_review_packet.py")
    assert packet.is_file()
    assert "packet_gates" in packet.read_text(encoding="utf-8")


# ---------------------------------------------------------------------
# lineage_split_hides_lessons / predecessor_verdict_read_as_current
# ---------------------------------------------------------------------
# Found 2026-09-24. The recorder was not deleted; its history split along
# the Beeruz -> Zyvrax -> Lord Z renames, and the one retrieval anybody
# was told to use read the renamed-to log, which was empty.

def _lineage_repo(tmp_path):
    import shutil
    for rel in ("contracts/identity", "schema"):
        shutil.copytree(REPO_ROOT / rel, tmp_path / rel)
    return tmp_path


def _lineage_row(avatar, event_type, key, **extra):
    from factory.chronicle.event import build
    actor = extra.pop("actor_type", "lead")
    return build(avatar_id=avatar, event_type=event_type, actor_type=actor,
                 status="REPORTED", logical_key=key, **extra)


def test_lineage_split_hides_lessons__the_current_log_alone_reads_empty(
        tmp_path):
    from factory.chronicle import lessons as L
    repo = _lineage_repo(tmp_path)
    Chronicle(repo, "lord-zyvrax").append_event(
        _lineage_row("lord-zyvrax", "lesson_retained", "k", headline="h"))
    Chronicle(repo, "lord-z").append_event(
        _lineage_row("lord-z", "note", "n"))
    # the record: the literal-id reader the briefs prescribed
    assert Chronicle(repo, "lord-z").by_type("lesson_retained") == []
    # the live answer: the product HAS a lesson
    found = L.retrieve(repo, "lord-z")["lessons"]
    assert [l["logical_key"] for l in found] == ["k"]


def test_lineage_split_hides_lessons__the_live_repo_is_the_measured_case():
    from factory.chronicle import lessons as L
    zyvrax = Chronicle(REPO_ROOT, "lord-zyvrax").by_type("lesson_retained")
    assert zyvrax, "the fixture proves nothing unless the predecessor has lessons"
    found = {l["event_id"] for l in L.retrieve(REPO_ROOT, "lord-z")["lessons"]}
    assert {r["event_id"] for r in zyvrax} <= found


def test_lineage_split_hides_lessons__an_empty_product_says_so_in_words(
        tmp_path):
    """The positive control: no lessons anywhere is reported, not implied."""
    from factory.chronicle import lessons as L
    repo = _lineage_repo(tmp_path)
    result = L.retrieve(repo, "lord-z")
    assert result["lessons"] == []
    assert "not proof that nothing was learned" in L.brief(result)


def test_predecessor_verdict_read_as_current__same_gate_same_bytes(tmp_path):
    from factory import visualapproval as VA
    from factory.chronicle import lessons as L
    repo = _lineage_repo(tmp_path)
    sha = "b" * 64
    Chronicle(repo, "lord-zyvrax").append_event(_lineage_row(
        "lord-zyvrax", "decided", "verdict:x:GATE-X", actor_type="gary",
        subject={"path": "candidate:c", "sha256": sha},
        user_quote="REJECT_VISUAL fixture", evidence_path="chronicle/lord-zyvrax/evidence/fixture.json",
        decision={"verdict": "REJECT_VISUAL", "by": "Gary Barrios",
                  "scope": "fixture"},
        gate="GATE-X", candidate_id="c",
        evidence_source="SESSION_TRANSCRIPT"))
    # it IS the answer in its own lineage (the fixture is live)...
    assert VA.resolve_visual_approval(
        repo, "lord-zyvrax", "GATE-X", "c", sha)["resolution"] == VA.REJECTED
    # ...and it is NOT an answer for Lord Z, nor a lesson
    assert VA.resolve_visual_approval(
        repo, "lord-z", "GATE-X", "c", sha)["resolution"] == VA.PENDING
    assert L.retrieve(repo, "lord-z")["lessons"] == []


def test_predecessor_verdict_read_as_current__seq_436_stays_in_zyvrax():
    from factory.chronicle import lessons as L
    row = next(r for r in Chronicle(REPO_ROOT, "lord-zyvrax").read()
               if r.get("seq") == 436)
    assert row["event_type"] == "decided" and row["actor_type"] == "gary"
    ids = {l["event_id"] for l in L.retrieve(REPO_ROOT, "lord-z")["lessons"]}
    assert row["event_id"] not in ids


# ---------------------------------------------------------------------
# deferred_board_reads_as_finished -- the STOP DECISION, not only the
# frontier. Added 2026-09-24 (wrist-recovery Lane E).
#
# The fixtures above prove the frontier never counts DEFERRED as done.
# They did not reach the Lead: `af-lead --milestone af-r15` still printed
# READY_FOR_GARY, "the board is finished; nothing is left to do", and
# exited 0 at 04525dd5, because `decide()` falls through to that sentence
# on ANY empty board and the direct mission's evidence was never asked.
# The CLI regression is tests/unit/supervisor/test_direct_mission_status.py;
# these are the pure-derivation fixtures beside the class's home.
# ---------------------------------------------------------------------

def _empty_board_assessment():
    board = B.from_frontier({"milestone": "AF-R15"})
    row = SV.decide(board)
    return {"milestone": "af-r15", "authority": "UNRESOLVED",
            "verdict": row["verdict"], "verdict_row": row, "board": board}


def _direct_status(tmp_path, *, present, join=None):
    import shutil
    from factory.components import mission as M
    rel = pathlib.Path("contracts") / "pipeline" / "lord-z-components.json"
    (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO_ROOT / rel, tmp_path / rel)
    plan = M.load_direct_plan(tmp_path / rel)
    if present:
        for tid, loc in plan.evidence_of.items():
            target = tmp_path / loc
            if loc.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                (target / "x.json").write_text("{}", encoding="utf-8")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("{}", encoding="utf-8")
    return M.derive_direct_status(plan, tmp_path, join=join)


def test_deferred_board_reads_as_finished__the_empty_board_still_says_finished():
    """THE RECORD. `decide()` over an empty board is unchanged -- it is
    right about the BOARD -- which is exactly why its sentence cannot be
    the mission's status."""
    a = _empty_board_assessment()
    assert a["verdict"] == SV.READY_FOR_GARY
    assert a["verdict_row"]["why"] == \
        "the board is finished; nothing is left to do"


def test_deferred_board_reads_as_finished__missing_evidence_is_not_done(
        tmp_path):
    """NEGATIVE. Empty scheduler + a mission with no evidence."""
    status = _direct_status(tmp_path, present=False)
    bound = B.bind_direct_mission(_empty_board_assessment(), status)
    assert status["product_state"] == "MISSION_INCOMPLETE"
    assert bound["verdict"] != SV.READY_FOR_GARY
    assert "nothing is left to do" not in bound["verdict_row"]["why"]
    assert bound["direct_mission"]["scheduler"]["authority"] == "UNRESOLVED"
    assert bound["direct_mission"]["scheduler"][
        "is_completion_evidence"] is False


def test_deferred_board_reads_as_finished__a_present_file_is_not_a_join(
        tmp_path):
    """NEGATIVE. Every locator exists and nothing joined it: a present
    file says the bytes exist, and says nothing about whether they are
    this lineage's accepted, current evidence."""
    status = _direct_status(tmp_path, present=True)
    bound = B.bind_direct_mission(_empty_board_assessment(), status)
    assert status["product_state"] == "MISSION_COMPLETION_UNJOINED"
    assert bound["verdict"] != SV.READY_FOR_GARY


def test_deferred_board_reads_as_finished__a_refused_join_is_incomplete(
        tmp_path):
    """NEGATIVE. The join answered NO for one task: present bytes that a
    verdict or supersession refused are not completion either."""
    status = _direct_status(
        tmp_path, present=True,
        join=lambda tid, path: tid != "r15-final-assembly")
    assert status["product_state"] == "MISSION_INCOMPLETE"
    assert status["evidence_refused"] == ["r15-final-assembly"]


def test_deferred_board_reads_as_finished__a_joined_mission_stands(tmp_path):
    """POSITIVE CONTROL. Evidence present AND joined: complete, and the
    ladder's own verdict is left exactly as decided."""
    status = _direct_status(tmp_path, present=True,
                            join=lambda tid, path: True)
    a = _empty_board_assessment()
    bound = B.bind_direct_mission(a, status)
    assert status["complete"] is True
    assert bound["verdict"] == a["verdict"]
    assert bound["verdict_row"] == a["verdict_row"]


def test_deferred_board_reads_as_finished__a_real_answer_is_not_rewritten(
        tmp_path):
    """Only the empty-board FALLTHROUGH is refused. A real human boundary
    carries its own evidence and must survive an incomplete mission."""
    status = _direct_status(tmp_path, present=False)
    board = B.from_frontier({"milestone": "AF-R15",
                             "open_human_boundaries": [
                                 {"boundary": "HUMAN_BOUNDARY:x",
                                  "blocks": ["n1"], "ever_asked": False}]})
    row = SV.decide(board)
    a = {"verdict": row["verdict"], "verdict_row": row, "board": board}
    assert a["verdict"] == SV.NEEDS_GARY
    assert B.bind_direct_mission(a, status)["verdict"] == SV.NEEDS_GARY


# closed_parent_authorizes_writer
# ---------------------------------------------------------------------
# Found 2026-09-24 by an external audit of the lesson-iteration gate.
# A writer iteration asked only that its parent receipt's `kind` read
# "plan". A plan that had been CLOSED, a plan for a different target or
# source, and an open.json edited by hand all authorised a Lord Z
# writer, because the receipt's kind is a record of what the parent WAS
# when it was written, not a statement that it still authorises anything.

RECORD_CLASSES["closed_parent_authorizes_writer"] = (
    "a writer iteration's `parent` naming a receipt whose kind is `plan`. "
    "Says that a plan was OPENED once under that id; says nothing about "
    "whether it is still OPEN, still intact, still bound to the target, "
    "source and lineage this launch is about to write, or still current "
    "against the lesson set. Whether a plan existed and whether it "
    "authorises this writer NOW are different questions, and only a join "
    "against the live receipts, the live reference contract and a fresh "
    "retrieval answers the second.")


def _authority_repo(tmp_path):
    import shutil
    import subprocess
    root = tmp_path / "repo"
    for rel in ("contracts/identity", "contracts/lessons",
                "contracts/reference", "schema"):
        shutil.copytree(REPO_ROOT / rel, root / rel)
    (root / ".gitignore").write_text("builds/\n", encoding="utf-8")
    for args in (("init", "-q"), ("config", "user.email", "t@t"),
                 ("config", "user.name", "t"), ("add", "-A"),
                 ("commit", "-q", "-m", "base")):
        subprocess.run(["git", "-C", str(root), *args], check=True,
                       capture_output=True)
    return root


def _authority_plan_and_writer(repo, source="c" * 64):
    from factory.chronicle import iteration as IT
    plan = IT.open_iteration(repo, "lord-z", kind="plan", subject="s",
                             scope="wrist", source_sha256=source)
    writer = IT.open_iteration(repo, "lord-z", kind="writer", subject="w",
                               parent=plan["iteration_id"])
    return plan, writer


def test_closed_parent_authorizes_writer__a_closed_plan_refuses(tmp_path):
    from factory.chronicle import iteration as IT
    repo = _authority_repo(tmp_path)
    plan, writer = _authority_plan_and_writer(repo)
    # the record: the parent's receipt still says kind == "plan"
    parent_doc = json.loads((pathlib.Path(repo) / IT.ROOT / "lord-z"
                             / plan["iteration_id"] / "open.json")
                            .read_text(encoding="utf-8"))
    assert parent_doc["kind"] == "plan"
    close = {"schema": IT.CLOSE_RECEIPT_SCHEMA,
             "iteration_id": plan["iteration_id"], "product": "lord-z",
             "closed_utc": "2026-09-24T00:00:00Z", "declaration": {}}
    close["receipt_digest"] = IT.receipt_digest(close)
    (pathlib.Path(repo) / IT.ROOT / "lord-z" / plan["iteration_id"]
     / "close.json").write_text(json.dumps(close), encoding="utf-8")
    # the live answer: it no longer authorises the writer
    with pytest.raises(IT.IterationError, match="not OPEN"):
        IT.require_open(repo, "lord-z")


def test_closed_parent_authorizes_writer__a_new_writer_under_a_closed_plan(
        tmp_path):
    from factory.chronicle import iteration as IT
    repo = _authority_repo(tmp_path)
    plan = IT.open_iteration(repo, "lord-z", kind="plan", subject="s",
                             scope="wrist", source_sha256="c" * 64)
    IT.close_iteration(repo, "lord-z", plan["iteration_id"], {
        "schema": IT.CLOSE_SCHEMA, "none_declared": True, "reason": "r"})
    with pytest.raises(IT.IterationError, match="not OPEN"):
        IT.open_iteration(repo, "lord-z", kind="writer", subject="w",
                          parent=plan["iteration_id"])


def test_closed_parent_authorizes_writer__an_edited_receipt_refuses(
        tmp_path):
    from factory.chronicle import iteration as IT
    repo = _authority_repo(tmp_path)
    plan, writer = _authority_plan_and_writer(repo)
    path = (pathlib.Path(repo) / IT.ROOT / "lord-z" / writer["iteration_id"]
            / "open.json")
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["source_sha256"] = "d" * 64
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(IT.IterationError, match="TAMPERED"):
        IT.require_open(repo, "lord-z")


def test_closed_parent_authorizes_writer__an_unrelated_source_refuses(
        tmp_path):
    from factory.chronicle import iteration as IT
    repo = _authority_repo(tmp_path)
    _authority_plan_and_writer(repo, source="c" * 64)
    with pytest.raises(IT.IterationError, match="source"):
        IT.require_open(repo, "lord-z", expect={"source_sha256": "d" * 64})


def test_closed_parent_authorizes_writer__a_live_bound_plan_still_runs(
        tmp_path):
    """Positive control: an OPEN, intact, bound plan still authorises."""
    from factory.chronicle import iteration as IT
    repo = _authority_repo(tmp_path)
    plan, writer = _authority_plan_and_writer(repo)
    doc = IT.require_open(repo, "lord-z", expect={
        "product": "lord-z", "lineage_id": "lord-z-full-rebuild-v1",
        "source_sha256": "c" * 64})
    assert doc["iteration_id"] == writer["iteration_id"]
    assert doc["parent"] == plan["iteration_id"]


# ---------------------------------------------------------------------------
# plan_authorizes_any_action
#
# Found 2026-09-25. iteration.job_expectations bound product, lineage, target
# and the parent subject only, so a writer iteration opened for one action
# authorised any other Lord Z action on the same subject.

def test_plan_authorizes_any_action__a_transfer_plan_does_not_launch_the_separate_cuff(tmp_path):
    import importlib.util
    from tests.unit.chronicle.conftest import make_authority_repo
    from factory.chronicle import iteration as IT
    spec = importlib.util.spec_from_file_location(
        "iab", REPO_ROOT / "tests/unit/chronicle/test_iteration_action_binding.py")
    iab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(iab)
    repo = make_authority_repo(tmp_path / "repo")
    iab._package(repo)
    iab._writer(repo, iab._plan(repo, ["meshy-cuff-transfer"]))
    iab._require(repo, iab._job("meshy-cuff-transfer"))          # positive control
    with pytest.raises(IT.IterationError, match="does not authorise action"):
        iab._require(repo, iab._job("wrist-separate-cuff"))       # the record no longer fools the gate


# ---------------------------------------------------------------------------
# declared_consumption_is_not_proof
#
# Found 2026-09-25. factory/qa/sourcegate.postflight trusted the receipt's
# own `source_consumption` numbers and the receipt's own `tolerance_mm`,
# re-hashed nothing, let NaN through (`nan > tol` is False), and ran only in
# one wrapper -- so a child that exited 0 was a successful launch at the
# shared boundary whatever it had (or had not) consumed. A receipt is a
# record of what the stage SAYS; only the hash-bound artifacts are proof.

def _consumption_job(tmp_path):
    from tests.unit.qa import proof_fixture as PF
    return {"operation_id": "lord-z-op-now", "action": "cuff-source-pilot",
            "region": "forearms-wrists", "derivation": "SOURCE_SURFACE_RETOPOLOGY",
            "construction_source": {"id": "arm", "path": "sources/arm.blend",
                                    "sha256": "3d" * 32,
                                    "objects": ["MeshyCuff_Left", "MeshyCuff_Right"],
                                    "appearance_sources": [{"id": "master",
                                                            "path": "sources/master.blend",
                                                            "sha256": "7f" * 32}]},
            "acceptance": json.loads(json.dumps(PF.ACCEPTANCE)),
            "staging": str(tmp_path / "staging"),
            "receipt": str(tmp_path / "receipt.json")}


def test_declared_consumption_is_not_proof__a_rosy_receipt_over_a_nan_proof(tmp_path):
    """The receipt declares a clean summary and a generous tolerance; the
    proof it binds carries a NaN. The record no longer passes."""
    from factory.qa import sourcegate as SG
    from tests.unit.qa import proof_fixture as PF
    job = _consumption_job(tmp_path)
    files, receipt = PF.artifacts(job)
    PF.write(job, files, receipt)
    assert SG.postflight(job, receipt, job["staging"]) == []      # positive control

    job2 = dict(job, staging=str(tmp_path / "staging2"))

    def poison(proof):
        proof["per_object"]["MeshyCuff_Left"]["samples"]["candidate_to_source_mm"][2] = float("nan")

    def rosy(r):
        r["source_consumption"]["tolerance_mm"] = 100.0
        r["source_consumption"]["summary"]["MeshyCuff_Left"]["candidate_to_source"] = {
            "p50_mm": 0.1, "p99_mm": 0.2, "max_mm": 0.3, "n": 13}
    files, receipt = PF.artifacts(job2, mutate_proof=poison, mutate_receipt=rosy)
    PF.write(job2, files, receipt)
    problems = SG.postflight(job2, receipt, job2["staging"])
    assert any("nonfinite" in p for p in problems), problems


def test_declared_consumption_is_not_proof__a_receipt_whose_files_are_gone(tmp_path):
    """Every declaration intact, the candidate and proof files absent."""
    from factory.qa import sourcegate as SG
    from tests.unit.qa import proof_fixture as PF
    job = _consumption_job(tmp_path)
    _files, receipt = PF.artifacts(job)
    problems = SG.postflight(job, receipt, job["staging"])
    assert any("candidate" in p and "missing" in p for p in problems), problems
    assert any("proof" in p and "missing" in p for p in problems), problems


# ---------------------------------------------------------------------------
# stage_receipt_is_not_the_final_receipt
#
# Found 2026-09-25. runner.run_iteration put its OWN final receipt path in
# job["receipt"], which is where the shared launch boundary's postflight
# reads the STAGE's receipt. The full-run proofs (a real child through the
# real lb_qa.run_stage) live in tests/unit/components/test_runner_stage_receipt.py;
# these pin the runner's reading of the boundary result.

def _stage_paths(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    return staging, staging / "stage-receipt.json", tmp_path / "final" / "receipt.json"


def test_stage_receipt_is_not_the_final_receipt__a_file_at_the_final_path(tmp_path):
    """A stage receipt at the runner's final path, with a PASS verdict and a
    valid stage receipt beside it: the file is not an adoption."""
    from factory.components import runner as RN
    staging, stage, final = _stage_paths(tmp_path)
    stage.write_text("{}", encoding="utf-8")
    passing = {"source_postflight": {"verdict": "PASS", "problems": []},
               "derivation": "SOURCE_SURFACE_RETOPOLOGY"}
    bound = RN._bind_stage_receipt(passing, stage, final, staging=staging,
                                   repo_root=tmp_path)            # positive control
    assert bound["stage_receipt"]["sha256"] == hashlib.sha256(b"{}").hexdigest()
    final.parent.mkdir()
    final.write_text("{}", encoding="utf-8")
    with pytest.raises(RN.IterationError, match="something other than this runner"):
        RN._bind_stage_receipt(passing, stage, final, staging=staging, repo_root=tmp_path)


def test_stage_receipt_is_not_the_final_receipt__a_verdict_that_is_not_pass(tmp_path):
    """ok and a stage receipt on disk, but the boundary did not say PASS."""
    from factory.components import runner as RN
    staging, stage, final = _stage_paths(tmp_path)
    stage.write_text("{}", encoding="utf-8")
    for postflight, derivation in (
            (None, "SOURCE_SURFACE_RETOPOLOGY"),
            ({"verdict": "NOT_RUN", "problems": []}, "SOURCE_SURFACE_RETOPOLOGY"),
            ({"verdict": "NOT_APPLICABLE", "problems": []}, "SOURCE_SURFACE_RETOPOLOGY"),
            ({"verdict": "NOT_APPLICABLE", "problems": []}, None),
            ({"verdict": "FAIL", "problems": ["x"]}, "READ_ONLY")):
        with pytest.raises(RN.IterationError, match="source postflight"):
            RN._bind_stage_receipt({"ok": True, "source_postflight": postflight,
                                    "derivation": derivation}, stage, final,
                                   staging=staging, repo_root=tmp_path)


# ---------------------------------------------------------------------
# manifest_blend_source_read_as_the_candidate
# ---------------------------------------------------------------------
# Found 2026-09-27 on Replay R1. `tools/af/lord_z_replay_verify.py` step 4
# re-pointed `source_assets.fbx`, `source_assets.textures` and `provenance`
# at each run's export and left `avatar.blend_source` on the first prepared
# candidate (db4d9fe4); `avatar motion-probe` files the Unity humanoid
# sweep under sha256(blend_source), so every later candidate's sweep went
# to the first candidate's directory while its rest-pose facts went to its
# own. The detailed proofs are `tests/unit/avatar/test_sweep_filing.py`.

def _replay_export(repo, run: str, prepared: bytes):
    lineage = "lord-z-replay-r1"
    base = repo / "builds" / "_work" / lineage
    cand = base / f"verify-{run}" / "prepared" / "candidate.blend"
    cand.parent.mkdir(parents=True)
    cand.write_bytes(prepared)
    export_dir = base / f"export-{run}"
    (export_dir / "lord-beeruz-0.5.0-unity.fbm").mkdir(parents=True)
    (export_dir / "lord-beeruz-0.5.0-unity.fbm" / "beeruz_basecolor.png").write_bytes(b"png")
    fbx = export_dir / "lord-beeruz-0.5.0-unity.fbx"
    fbx.write_bytes(b"FBX-" + prepared)
    (export_dir / "u0_export.json").write_text(json.dumps(
        {"source_sha256": hashlib.sha256(prepared).hexdigest()}), encoding="utf-8")
    return cand, fbx, export_dir


def test_manifest_blend_source_read_as_the_candidate__a_stale_blend_source_no_longer_keys_a_new_run(tmp_path):
    """The record: blend_source names the first run's candidate. Before
    the fix the second run's sweep was filed under the first run's sha;
    after `repoint_manifest` the filing follows THIS run's candidate."""
    from factory.avatar import certify as certify_mod
    from factory.avatar import cli as cli_mod
    from tools.af import lord_z_replay_verify as RV
    repo = tmp_path / "repo"
    stale, _, _ = _replay_export(repo, "997bc803", b"FIRST")
    current, fbx, export_dir = _replay_export(repo, "e98e90a6", b"SECOND")
    manifest = {"avatar": {"id": "lord-z-replay-r1", "name": "x",
                           "blend_source": "builds/_work/lord-z-replay-r1/verify-997bc803/prepared/candidate.blend"},
                "source_assets": {"fbx": "old.fbx", "textures": []}, "provenance": {}}
    stale_sha = hashlib.sha256(b"FIRST").hexdigest()
    assert cli_mod.sweep_filing(repo, manifest)["candidate_sha256"] == stale_sha   # the record, read raw
    RV.repoint_manifest(manifest, prepared=current, fbx=fbx, export_dir=export_dir, repo_root=repo)
    filing = cli_mod.sweep_filing(repo, manifest)
    assert filing["candidate_sha256"] == hashlib.sha256(b"SECOND").hexdigest()
    assert filing["candidate_dir"] != certify_mod.candidate_evidence_dir(repo, "lord-z-replay-r1", stale_sha)
    assert filing["candidate_dir"] == certify_mod.candidate_evidence_dir(
        repo, "lord-z-replay-r1", filing["candidate_sha256"])


# ---------------------------------------------------------------------
# avatar_id_read_as_the_anatomy_contract_name
# ---------------------------------------------------------------------
# Found 2026-09-27. `certify-motion lord-z-replay-r1 --candidate` resolved
# `contracts/anatomy/<avatar.id>.json` literally and was BLOCKED; the
# lineage is a verification build of product lord-z, whose manifest
# declares `rig.anatomy_contract` and whose identity contract joins the
# product's names. The detailed proofs are
# `tests/unit/motion/test_anatomy_resolution.py`.

def test_avatar_id_read_as_the_anatomy_contract_name__the_replay_manifest_loads_its_products_anatomy():
    """The record: an `avatar.id` with no contract of its own name. Read
    literally it is "no anatomy"; joined through the manifest's own
    declaration it is lord-z's, and a name the identity contract claims
    (`lord-z-v1`) reaches the same contract without any declaration."""
    from factory.avatar import certify as certify_mod
    from factory.motion import contracts as C
    manifest = json.loads((REPO_ROOT / "manifests" / "lord-z-replay-r1.json").read_text(encoding="utf-8"))
    assert not (REPO_ROOT / "contracts" / "anatomy" / "lord-z-replay-r1.json").exists()
    anatomy, motion = C.load_pair(REPO_ROOT, manifest["avatar"]["id"],
                                  declared_path=certify_mod.declared_anatomy(REPO_ROOT, manifest))
    assert anatomy.avatar_id == "lord-z" and motion.contract_id == "vrchat-humanoid-hand-5"
    assert C.load_anatomy(REPO_ROOT, "lord-z-v1").avatar_id == "lord-z"
    # and nothing was invented: an unclaimed, undeclared name still refuses
    with pytest.raises(C.ContractError, match="no anatomy contract at"):
        C.load_anatomy(REPO_ROOT, "lord-z-replay-r1")


# ---------------------------------------------------------------------
# region_acceptance_record_read_as_a_live_acceptance / verified_baseline_receipt_read_as_a_live_baseline
# ---------------------------------------------------------------------
# Added 2026-10-08 with factory.qa.face_records. The full case list lives in tests/unit/qa/test_face_records_live.py; these are the category's
# registered members, each a record that WOULD fool a reader that believed what it saw.

@pytest.fixture
def face_repo(tmp_path, monkeypatch):
    from tests.unit.qa import test_face_records_live as T
    return T.build_repo(tmp_path, monkeypatch)


def test_region_acceptance_record_read_as_a_live_acceptance__changed_bytes(face_repo):
    from factory.qa import face_records as FR
    from tests.unit.qa import test_face_records_live as T
    pair = T._accepted_pair(face_repo)
    glb, sha = pair["left"]
    assert FR.resolve_region_acceptance(face_repo, "relay", "left", sha)["accepted"] is True
    glb.write_bytes(glb.read_bytes() + b"\0\0\0\0")
    assert FR.resolve_region_acceptance(face_repo, "relay", "left", sha)["accepted"] is False


def test_region_acceptance_record_read_as_a_live_acceptance__later_refusal_and_later_ruling(face_repo):
    from factory.qa import face_records as FR
    from tests.unit.qa import test_face_records_live as T
    pair = T._accepted_pair(face_repo)
    T._gary(face_repo, FR.GATE_REGION["right"], pair["right"][1], FR.REJECT)
    assert FR.resolve_region_acceptance(face_repo, "relay", "right", pair["right"][1])["accepted"] is False
    T._rule(face_repo, pair["left"][1])
    assert FR.resolve_region_acceptance(face_repo, "relay", "left", pair["left"][1])["accepted"] is False


def test_verified_baseline_receipt_read_as_a_live_baseline__changed_bytes_and_voided_region(face_repo):
    from factory.qa import face_records as FR
    from tests.unit.qa import test_face_records_live as T
    pair, cand, csha = T._verified(face_repo)
    assert FR.resolve_baseline(face_repo, "relay", csha)["is_baseline"] is True
    T._gary(face_repo, FR.GATE_REGION["left"], pair["left"][1], FR.CHANGE)
    assert FR.resolve_baseline(face_repo, "relay", csha)["is_baseline"] is False


def test_verified_baseline_receipt_read_as_a_live_baseline__draft_contract_and_other_lineage(face_repo, monkeypatch):
    from factory.qa import face_records as FR
    from tests.unit.qa import test_face_records_live as T
    pair, cand, csha = T._verified(face_repo)
    monkeypatch.setattr(FR, "scope", lambda repo_root, product: {"product": "relay", "lineage": "relay-v2"})
    assert FR.resolve_baseline(face_repo, "relay", csha)["is_baseline"] is False
    monkeypatch.setattr(FR, "scope", lambda repo_root, product: {"product": "relay", "lineage": "relay-v1"})
    assert FR.resolve_baseline(face_repo, "relay", csha)["is_baseline"] is True
    T._contract(face_repo, operational=False)
    assert FR.resolve_baseline(face_repo, "relay", csha)["is_baseline"] is False


def test_producer_receipt_read_as_a_live_production__handwritten_receipt_for_an_arbitrary_glb(face_repo):
    from factory.qa import face_records as FR
    from tests.unit.qa import test_face_records_live as T
    pair = T._accepted_pair(face_repo)
    cand, csha = T._candidate(face_repo, name="arbitrary")
    forged = T._producer_receipt(face_repo, pair, cand, csha, record=False)
    with pytest.raises(FR.RecordRefused, match="operation record"):
        FR.baseline_review(face_repo, "relay", cand, producer_receipt=forged)


def test_producer_receipt_read_as_a_live_production__edited_receipt(face_repo):
    from factory.qa import face_records as FR
    from tests.unit.qa import test_face_records_live as T
    pair2, cand2, csha2, rec = T._reviewed(face_repo)
    assert FR.resolve_baseline(face_repo, "relay", csha2)["reviewable"] is True
    rec.write_text(rec.read_text("utf-8") + " ", encoding="utf-8")
    assert FR.resolve_baseline(face_repo, "relay", csha2)["reviewable"] is False


def test_fidelity_receipt_read_as_a_live_measurement__manifest_thresholds_and_supersession(face_repo):
    from factory.qa import face_records as FR
    from tests.unit.qa import test_face_records_live as T
    pair, cand, csha = T._verified(face_repo)
    T._contract(face_repo, operational=True, thresholds={"matched_view_max": {"depth_p95": 0.001}, "normal_p99_deg_max": 1.0, "material_mismatch_max": 0.0})
    r = FR.resolve_baseline(face_repo, "relay", csha)
    assert r["is_baseline"] is False and any("frozen thresholds changed" in p for p in r["problems"])
    T._contract(face_repo, operational=True)
    assert FR.resolve_baseline(face_repo, "relay", csha)["is_baseline"] is True
    fid = FR.resolve_baseline(face_repo, "relay", csha)["fidelity"]
    from factory.chronicle.writer import Chronicle
    Chronicle(face_repo, "relay").append("superseded", actor_type="lead", status="VERIFIED", subject={"sha256": csha}, logical_key="s", supersedes=[fid["event_id"]])
    assert FR.resolve_baseline(face_repo, "relay", csha)["is_baseline"] is False


def test_fidelity_receipt_read_as_a_live_measurement__handwritten_receipt_and_source_bytes(face_repo):
    from factory.qa import face_records as FR
    from tests.unit.qa import test_face_records_live as T
    pair, cand, csha, rec = T._reviewed(face_repo)
    with pytest.raises(FR.RecordRefused, match="operation record"):
        FR.record_fidelity_receipt(face_repo, "relay", T._fidelity_receipt(face_repo, cand, csha, record=False))
    FR.record_fidelity_receipt(face_repo, "relay", T._fidelity_receipt(face_repo, cand, csha, name="good.json"))
    (face_repo / T.SRC_PATH).write_bytes(T.SRC_BYTES + b"!")
    assert FR.resolve_baseline(face_repo, "relay", csha)["reviewable"] is False


def test_attestation_pair_read_as_proof_of_a_launch__complete_handwritten_pair(face_repo, monkeypatch):
    """A complete, internally consistent handwritten parent/child pair makes the REAL attest.verify return PASS (it correlates two files; it cannot know who wrote them).
    The supported writer does not admit a pair its own process did not spawn, and no canonical ledger row exists for it through the supported admission path, so it is not evidence. (A same-user process appending a row directly is the
    acknowledged, documented limit - see test_KNOWN_LIMIT_* in test_face_records_live.py.)"""
    from factory.qa import operation_ledger as OL
    from factory.supervisor import attest
    from tests.unit.qa import test_face_records_live as T
    monkeypatch.setattr(attest, "verify_paths", T._REAL_VERIFY_PATHS)
    rp, inv, rec = T._handwritten_record(face_repo, "producer")
    pp, cp, parent, child = T._forged_pair(face_repo, "producer", "op-forged", rp, inv)
    assert attest.verify(parent, child)["transaction_attestation"] == attest.PASS
    with pytest.raises(OL.LedgerRefused):
        OL.admit_launched(face_repo, "relay", "producer", record_path=rp, invocation_path=inv, attestation_parent=pp, attestation_child=cp)
    assert OL.resolve_completion(face_repo, "relay", "producer", "op-forged")[1]
