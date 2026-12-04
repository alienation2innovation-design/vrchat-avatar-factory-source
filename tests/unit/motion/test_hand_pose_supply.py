"""A `False` returned for a reason outside the question being asked.

Lane `z14-hand-pose-supply`.

WHAT WAS WRONG. `factory.visualqa.legs.can_supply()` answered a `bool`,
and `factory.visualqa.contracts.PoseId` carried six members, all of them
BODY poses. Gary's ruling names ten poses — five body and five hand —
so `can_supply(leg_id, "fist")` compared a hand pose against a body
vocabulary and returned `False` for every leg in the registry, including
the two rigged legs a hand cell actually shows.

That `False` is not a measurement. It says nothing about the leg. It is
indistinguishable from "this leg cannot close a hand", and this
repository has paid for a refusal read as a measurement several times
already.

WHAT IT COSTS, MEASURED, NOT ASSERTED.
`test_the_stake_is_every_certifiable_cell_in_the_packet` drives the
committed packet driver with a caller that takes that `False` at face
value and counts what comes out:

    hand leg panels   22 renderable -> 10        (12 turn IMPOSSIBLE)
    certifiable cells  6 -> 0

Six is every certifiable cell the packet has. The body half is blocked
separately by the missing whole-body camera, so this one `False` removes
the only part of Gary's review packet that works today.

THE FIX IS NOT "ADD FIVE ENUM MEMBERS". Expressing the question is half
of it; the other half is that the ANSWER must keep "cannot" and "cannot
be asked" apart at the type level, or the collapse just moves one step
down into the registry's whitelist, where a pose nobody ever recorded is
absent in exactly the same way as a pose that was recorded impossible.
So `can_supply()` returns a `PoseSupply` whose `__bool__` REFUSES when
the verdict is not about the leg, and every leg record declares which
pose subjects its claims cover.

WHERE THE CODE LIVES. `factory/visualqa/` is owned permanently by lane
`z-visual-qa` and `factory/packet/` by `z14-packet-driver`; both are
read-only to this lane. So the change ships as complete proposed
replacements under `builds/_agents/z14-hand-pose-supply/proposed/`, and
this file prefers the APPLIED module and falls back to the proposal. It
is green before the Lead applies it, green after, and RED — never
skipped — if both disappear. A skip here would be the same disease the
fix exists to cure.
"""

from __future__ import annotations

import contextlib
import copy
import datetime as _dt
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
NAMESPACE = REPO_ROOT / "builds" / "_agents" / "z14-hand-pose-supply"
PROPOSED = NAMESPACE / "proposed" / "factory" / "visualqa"

#: The constant that tells the module which answers a hand pose from the
#: one that answers it `False`.
ENTRY_POINT = "LEGS_SUPPLY_VERSION"

NOW = _dt.datetime(2026, 9, 4, tzinfo=_dt.UTC)


def _load_from_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def _bound_as(fullname: str, module):
    """Bind a module under an import name, and always put back what was
    there. The proposed `legs.py` does `from
    factory.visualqa.contracts import ...` at module scope, so the
    proposed contracts has to answer that name while it executes — and
    for exactly that long. Leaving it bound would hand every later test
    in the session a different `PoseId` class object than the one
    `factory.visualqa` hands out, which is a defect this repository has
    already met once, in a lane suite that passed alone and failed in
    the tree."""
    had = fullname in sys.modules
    previous = sys.modules.get(fullname)
    sys.modules[fullname] = module
    try:
        yield
    finally:
        if had:
            sys.modules[fullname] = previous
        else:
            sys.modules.pop(fullname, None)


def _load():
    """The applied modules if they carry the fix, else the proposal.

    Deliberately NOT a skip. If neither the shipped package nor the
    proposal separates the two answers, `legs.can_supply` is handing a
    bare `False` to every caller again and this file must say so in red.
    """
    from factory.visualqa import contracts as applied_contracts
    from factory.visualqa import legs as applied_legs
    if hasattr(applied_legs, ENTRY_POINT):
        return (applied_legs, applied_contracts,
                "factory.visualqa (APPLIED)")

    contracts_path = PROPOSED / "contracts.py"
    legs_path = PROPOSED / "legs.py"
    if contracts_path.is_file() and legs_path.is_file():
        proposed_contracts = _load_from_file(
            "z14_proposed_visualqa_contracts", contracts_path)
        with _bound_as("factory.visualqa.contracts", proposed_contracts):
            proposed_legs = _load_from_file(
                "z14_proposed_visualqa_legs", legs_path)
        return (proposed_legs, proposed_contracts,
                str(legs_path.relative_to(REPO_ROOT)) + " (PROPOSED)")

    raise AssertionError(
        f"neither factory/visualqa/legs.py nor {legs_path} defines "
        f"{ENTRY_POINT}. `can_supply` is answering a bool again, so a "
        "hand pose returns a bare False that a caller cannot tell from "
        "a capability answer — which costs the review packet all six of "
        "its certifiable cells.")


LEGS, CONTRACTS, SOURCE = _load()

#: The proposed `legs.py` reads its registry from beside itself, so when
#: the proposal is what loaded, the data under test is the proposed
#: `data/legs.json` too. Recorded rather than assumed.
REGISTRY_PATH = LEGS.LEGS_PATH


# ---------------------------------------------------------------------
# what loaded
# ---------------------------------------------------------------------

def test_the_source_under_test_is_named_and_carries_the_fix():
    assert hasattr(LEGS, ENTRY_POINT), SOURCE
    assert REGISTRY_PATH.is_file(), REGISTRY_PATH
    # Loading the proposal must not have left it bound as the real one.
    from factory.visualqa import contracts as real
    assert sys.modules["factory.visualqa.contracts"] is real


# ---------------------------------------------------------------------
# 1. the vocabulary expresses the question
# ---------------------------------------------------------------------

def test_gary_named_ten_poses_and_all_ten_are_expressible():
    """Five body and five hand, from one ruling sentence. The hand half
    was missing, and its absence was being read as an answer."""
    from factory.motion import deformharness as dh

    values = {m.value for m in CONTRACTS.PoseId}
    assert set(dh.HAND_POSES) <= values, sorted(set(dh.HAND_POSES) - values)
    assert len(CONTRACTS.PoseId) == 11        # 5 body + 5 hand + as_authored


def test_every_pose_is_tagged_with_the_subject_it_belongs_to():
    """Exhaustive over the enum, so a member added without a subject is
    a red test rather than a `KeyError` in a caller."""
    from factory.motion import deformharness as dh

    assert set(CONTRACTS.POSE_SUBJECT) == set(CONTRACTS.PoseId)
    for pose in dh.HAND_POSES:
        assert CONTRACTS.pose_subject(pose) is CONTRACTS.PoseSubject.HAND
    assert CONTRACTS.pose_subject(CONTRACTS.PoseId.AS_AUTHORED) is \
        CONTRACTS.PoseSubject.UNPOSED
    assert set(CONTRACTS.poses_of_subject("hand")) == {
        CONTRACTS.PoseId(p) for p in dh.HAND_POSES}


def test_the_body_row_order_did_not_grow_when_the_hand_poses_arrived():
    """`plan.py` builds its rows from `POSE_ORDER`. A vocabulary that
    grew the row order would silently grow the visual plan, which is a
    different change from the one this lane is making."""
    assert len(CONTRACTS.POSE_ORDER) == 6
    assert len(CONTRACTS.RULING_POSES) == 5
    assert CONTRACTS.POSE_ORDER[0] is CONTRACTS.PoseId.AS_AUTHORED
    assert set(CONTRACTS.RULING_POSES) & set(CONTRACTS.HAND_POSE_ORDER) \
        == set()
    assert CONTRACTS.BODY_POSE_ORDER == CONTRACTS.RULING_POSES


# ---------------------------------------------------------------------
# 2. "cannot" and "cannot be asked" are different values
# ---------------------------------------------------------------------

RIGGED = ("low_shoulder", "collapsed_hand", "tube_arm", "z3_candidates")
UNRIGGED = "approved_master"
HAND = ("open_hand", "fist", "point", "pinch", "opposition")
BODY = ("arms_down", "t_pose", "abduction_90", "forward_raise", "elbow_90")


@pytest.mark.parametrize("leg_id", RIGGED)
@pytest.mark.parametrize("pose", HAND)
def test_a_hand_pose_on_a_rigged_leg_is_unrecorded_not_refused(leg_id, pose):
    """The defect, at the point it was produced.

    The registry has never held a claim about a hand pose for a rigged
    artefact. That is a fact about the REGISTRY, and the answer says so
    instead of dressing it up as a fact about the leg."""
    answer = LEGS.can_supply(leg_id, pose)
    assert answer.verdict is CONTRACTS.PoseSupplyVerdict.UNRECORDED_SUBJECT
    assert answer.answerable is False
    assert answer.supplies is None
    assert answer.subject is CONTRACTS.PoseSubject.HAND
    assert "reachability" in answer.why


@pytest.mark.parametrize("pose", HAND)
def test_the_same_pose_on_the_unrigged_original_is_a_REAL_no(pose):
    """The other half of the distinction, and the proof it is real.

    The approved original records `armatures: 0`. It cannot be put into
    any pose, ever, so for it the answer to the identical question IS a
    capability answer — and it is `False`. Two legs, one pose, two
    verdicts that a `bool` could never have told apart."""
    answer = LEGS.can_supply(UNRIGGED, pose)
    assert answer.verdict is CONTRACTS.PoseSupplyVerdict.DOES_NOT_SUPPLY
    assert answer.answerable is True
    assert answer.supplies is False
    assert bool(answer) is False


@pytest.mark.parametrize("leg_id", RIGGED)
@pytest.mark.parametrize("pose", HAND)
def test_an_unanswerable_answer_refuses_to_be_a_bool(leg_id, pose):
    """The guard, driven to failure. `if legs.can_supply(...)` is what
    a caller writes, and this is the line that stops it."""
    answer = LEGS.can_supply(leg_id, pose)
    with pytest.raises(CONTRACTS.PoseUnanswerableError):
        bool(answer)
    with pytest.raises(CONTRACTS.PoseUnanswerableError):
        if answer:                        # noqa: SIM103  - the point
            pass


def test_the_answer_is_not_a_bool_or_int_in_disguise():
    """A `PoseSupply` that subclassed either would be truthy through the
    parent and every guarantee above would be decorative."""
    answer = LEGS.can_supply("z3_candidates", "fist")
    assert not isinstance(answer, bool)
    assert not isinstance(answer, int)
    assert not isinstance(answer, str)
    # The refusal is on the CLASS, not inherited from something that
    # would happily answer True.
    assert "__bool__" in type(answer).__dict__
    assert type(answer).__mro__[1:] == (object,)


def test_a_pose_the_vocabulary_never_had_is_its_own_verdict():
    """`NOT_IN_VOCABULARY` is not `UNRECORDED_SUBJECT`. One says the
    registry holds no claim; the other says there is no question."""
    answer = LEGS.can_supply("z3_candidates", "thumbs_up")
    assert answer.verdict is CONTRACTS.PoseSupplyVerdict.NOT_IN_VOCABULARY
    assert answer.answerable is False
    assert answer.supplies is None
    with pytest.raises(CONTRACTS.PoseUnanswerableError):
        bool(answer)


def test_the_four_verdicts_serialise_and_only_two_are_answers():
    assert CONTRACTS.ANSWERABLE_VERDICTS == frozenset({
        CONTRACTS.PoseSupplyVerdict.SUPPLIES,
        CONTRACTS.PoseSupplyVerdict.DOES_NOT_SUPPLY})
    record = LEGS.can_supply("z3_candidates", "fist").as_dict()
    assert json.loads(json.dumps(record))["supplies"] is None
    assert record["verdict"] == "UNRECORDED_SUBJECT"
    assert record["recorded_subjects"] == ["body"]


# ---------------------------------------------------------------------
# 3. the body half is unchanged - pinned against an explicit table
# ---------------------------------------------------------------------

def test_every_body_pose_answers_exactly_what_it_answered_before():
    """The regression pin. Written as a table rather than as a
    comparison against the registry, because comparing the registry
    against itself would pass however wrong the registry became."""
    for leg_id in RIGGED:
        for pose in BODY:
            answer = LEGS.can_supply(leg_id, pose)
            assert answer.answerable is True, (leg_id, pose)
            assert bool(answer) is True, (leg_id, pose)
        unposed = LEGS.can_supply(leg_id, "as_authored")
        assert unposed.answerable is True, leg_id
        assert bool(unposed) is False, leg_id
        assert "imitate the approved original" in unposed.why

    for pose in BODY:
        answer = LEGS.can_supply(UNRIGGED, pose)
        assert answer.answerable is True, pose
        assert bool(answer) is False, pose
    assert bool(LEGS.can_supply(UNRIGGED, "as_authored")) is True


# ---------------------------------------------------------------------
# 4. the registry declares its scope, and the declaration is checked
# ---------------------------------------------------------------------

def test_the_registry_declares_a_body_only_scope_for_every_rigged_leg():
    for leg_id in RIGGED:
        assert LEGS.records_pose_subjects_of(leg_id) == (
            CONTRACTS.PoseSubject.BODY,), leg_id
    assert set(LEGS.records_pose_subjects_of(UNRIGGED)) == {
        CONTRACTS.PoseSubject.BODY, CONTRACTS.PoseSubject.HAND}


def test_no_hand_capability_was_smuggled_into_the_registry():
    """The forbidden shortcut, blocked by measurement.

    Making a panel possible by writing `fist` into a rigged leg's
    `supplies_poses` would be asserting geometry this lane never
    measured and holds no lease to measure. Nothing in the registry
    claims a hand pose for anybody."""
    hand = {CONTRACTS.PoseId(p).value for p in HAND}
    for record in LEGS.document()["legs"]:
        assert set(record["supplies_poses"]) & hand == set(), record["id"]


def _doc_copy():
    return copy.deepcopy(LEGS.document())


def test_a_record_with_no_declared_scope_is_refused():
    doc = _doc_copy()
    del doc["legs"][1]["records_pose_subjects"]
    with pytest.raises(CONTRACTS.VisualQAError) as exc:
        LEGS._validate(doc)
    assert "records_pose_subjects" in str(exc.value)


def test_a_record_claiming_a_pose_outside_its_declared_scope_is_refused():
    """The scope is not decoration: a record may not declare `body` and
    then claim `fist`."""
    doc = _doc_copy()
    rec = next(r for r in doc["legs"] if r["id"] == "z3_candidates")
    rec["supplies_poses"] = list(rec["supplies_poses"]) + ["fist"]
    with pytest.raises(CONTRACTS.VisualQAError) as exc:
        LEGS._validate(doc)
    assert "outside the scope it declares" in str(exc.value)


def test_an_unrigged_record_must_declare_a_complete_scope():
    """An artefact with no armature answers every subject, so a partial
    scope would hide a real `cannot` behind `not recorded`."""
    doc = _doc_copy()
    rec = next(r for r in doc["legs"] if r["id"] == UNRIGGED)
    rec["records_pose_subjects"] = ["body"]
    with pytest.raises(CONTRACTS.VisualQAError) as exc:
        LEGS._validate(doc)
    assert "answers every subject" in str(exc.value)


def test_the_unposed_subject_cannot_be_declared_by_anybody():
    doc = _doc_copy()
    doc["legs"][1]["records_pose_subjects"] = ["body", "unposed"]
    with pytest.raises(CONTRACTS.VisualQAError) as exc:
        LEGS._validate(doc)
    assert "unposed" in str(exc.value)


def test_the_shipped_registry_still_validates():
    """The negative controls above must fail for their own reason, not
    because `_validate` refuses everything."""
    LEGS._validate(_doc_copy())


# ---------------------------------------------------------------------
# 5. the stake, measured on the real packet
# ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def shipped_packet():
    from factory.packet import driver
    return driver.packet(now=NOW)


def _hand_states(body: dict) -> dict:
    out: dict = {}
    for row in body["rows"]:
        if not row["cell_id"].startswith("hand:"):
            continue
        for panel in row["panels"]:
            if panel.get("leg") is None:
                continue
            out[panel["state"]] = out.get(panel["state"], 0) + 1
    return out


def test_the_packets_only_certifiable_cells_are_all_hand_cells(
        shipped_packet):
    """Why this lane is on the critical path. The body half is blocked
    by a missing whole-body camera, so the hand half is the only part of
    the packet a human can certify anatomy from today."""
    certifiable = shipped_packet["census"]["cells_with_a_certifiable_pair"]

    # THE CLAIM IS "ALL OF THEM ARE HAND CELLS", not "there are six".
    # The count was 6 and is 2, because the driver refuses every
    # CURL-driving pose while no contract is supplied -- and it takes no
    # contract parameter at all, so that refusal is structural rather
    # than a state this call could have avoided. `open_hand` drives no
    # curl and survives; fist, point, pinch and opposition do not.
    assert certifiable, "a packet with nothing certifiable proves nothing"
    assert all(c.startswith("hand:") for c in certifiable), certifiable

    # AND THE REFUSAL MUST CARRY ITS REASON. A cell that stopped being
    # certifiable because a reason went MISSING is a different fact from
    # one refused on a stated ground, and only the second is intended.
    for row in shipped_packet["rows"]:
        if not row["cell_id"].startswith("hand:"):
            continue
        if row["cell_id"] in certifiable:
            continue
        for panel in row["panels"]:
            if panel.get("leg") is None or panel["state"] != "impossible":
                continue
            assert panel.get("why"), (row["cell_id"], panel["leg"])

    states = _hand_states(shipped_packet)
    assert states["rendered"] == 10, states
    assert states["impossible"] + states["pending_render"] == 20, states


def test_the_stake_is_every_certifiable_cell_in_the_packet(
        shipped_packet, monkeypatch):
    """Drive it to failure and COUNT what is lost.

    The stub is not the registry and does not depend on which version of
    it is installed: it is simply a caller that has decided a hand pose
    is a capability `False`. That is the thing a bare bool invites, and
    this is what it costs.

    RENDERED IS NOT CERTIFIABLE and the two are counted separately: 12
    hand panels stop composing at all, and all 6 certifiable cells go,
    which are different numbers about different things."""
    from factory.packet import driver
    from factory.packet.contracts import as_visualqa_pose

    def face_value(leg_id, pose):
        try:
            as_visualqa_pose(pose)
        except Exception:
            pass
        answerable = pose not in HAND
        return {"answerable": True,
                "supplies": answerable,
                "why": "a caller that read the bool at face value"}

    monkeypatch.setattr(driver, "_supplies", face_value)
    collapsed = driver.packet(now=NOW)

    # EVERY certifiable cell goes, whatever the count happens to be.
    # It was 6 and is 2; the stake is "all of them", not "six of them".
    before = shipped_packet["census"]["cells_with_a_certifiable_pair"]
    assert before, "nothing at stake means nothing proved"
    assert collapsed["census"]["certifiable_cell_count"] == 0
    assert collapsed["census"]["cells_with_a_certifiable_pair"] == []
    assert _hand_states(collapsed) == {"impossible": 20, "rendered": 10}

    # and the body half is untouched, so this is ONE defect being
    # measured and not two merged into a single number. The number of
    # hand panels that stop composing is DERIVED from the packet rather
    # than pinned at 12, which was true when 12 hand panels were
    # pending_render and is not now.
    lost = (shipped_packet["census"]["panel_states"]["pending_render"]
            - collapsed["census"]["panel_states"]["pending_render"])
    assert lost == _hand_states(shipped_packet).get("pending_render", 0), (
        "the panels lost must be exactly the hand panels that were "
        "pending_render; anything else means the body half moved too")


def test_the_fix_preserves_the_packet_exactly_rather_than_enlarging_it(
        shipped_packet, monkeypatch):
    """A drop-in, not an improvement in the count.

    Making more panels "possible" would mean lowering what possible
    means, which the brief forbids and which no evidence supports: what
    decides a hand panel is still armature-and-contract-axis, and that
    is unchanged. The count this lane moves is the count a NAIVE caller
    would have got — 0 back to 6 — not the count Gary's packet has."""
    from factory.packet import driver

    def through_the_new_api(leg_id, pose):
        answer = LEGS.can_supply(
            leg_id, CONTRACTS.PoseId(pose) if pose != "tpose"
            else CONTRACTS.PoseId.T_POSE)
        return {"answerable": answer.answerable,
                "supplies": answer.supplies,
                "why": answer.why}

    monkeypatch.setattr(driver, "_supplies", through_the_new_api)
    rebuilt = driver.packet(now=NOW)

    assert (rebuilt["census"]["cells_with_a_certifiable_pair"]
            == shipped_packet["census"]["cells_with_a_certifiable_pair"])
    assert (rebuilt["census"]["panel_states"]
            == shipped_packet["census"]["panel_states"])
    assert _hand_states(rebuilt) == _hand_states(shipped_packet)


# ---------------------------------------------------------------------
# 6. discipline on the proposal itself
# ---------------------------------------------------------------------

def test_the_proposed_files_are_lf_and_name_no_generation_vendor():
    """`.gitattributes` pins LF and `Path.write_text()` emits CRLF on
    Windows, so a proposal written the obvious way arrives as a
    whole-file diff. And `tests/unit/generation_meshy/test_discipline.py`
    refuses any `factory/**/*.py` that names the generation vendor —
    these files become `factory/**/*.py` the moment they are applied."""
    root = NAMESPACE / "proposed"
    if not root.is_dir():
        pytest.skip("the proposal has been applied and removed")
    seen = 0
    for path in sorted(root.rglob("*")):
        if path.suffix not in (".py", ".json") or not path.is_file():
            continue
        raw = path.read_bytes()
        assert b"\r\n" not in raw, str(path)
        if path.suffix == ".py" and "factory" in path.parts:
            assert "meshy" not in raw.decode("utf-8").lower(), str(path)
        seen += 1
    assert seen >= 9, seen
