"""A stage that showed nothing is not a finished stage.

Gary's tenth binding direction: present actual images inline after every
meaningful authoring stage. That is a Lead obligation and no module can
discharge it -- an agent asserting that Gary saw something is the same
agent whose compliance the assertion would prove. What a module CAN do is
make the precondition checkable: the stage rendered a whole-character
pair, of two separately rendered tiles, of two different images.

So `record` refuses any keyword that smells like a claim about a human.
There is no `shown_to_gary`, no `seen`, no `approved`, and no string a
caller can write that this module will treat as a verdict.

A BOARD IS A PAIR. One tile of the target and one tile of the candidate,
rendered in separate scenes -- see `factory/qa/allowlist.py` for why they
are never in one -- and paired afterwards. A single tile is not a board,
and a ledger row whose board has only a candidate is refused.

TEXTURED IS NOT EVIDENCE UNTIL THE BAKE EXISTS. Before `uv-transfer-bake`
there are no production maps, so a textured board of new topology shows
copied material slots, which is how a mottled-hand board once got
presented as a textured result. Clay and wireframe are valid; textured is
refused until the stage that produces the maps has run.

No `bpy`, no avatar name, no I/O.
"""
from __future__ import annotations

#: The dispatcher actions Phase 2 declares, in order. The ledger knows
#: the ORDER because "before the bake" is a real constraint.
STAGES = (
    "measure-interfaces",
    "author-head",
    "author-hands",
    "author-body",
    "uv-transfer-bake",
    "assemble-whole",
)

#: The stage after which a textured board is legitimate.
BAKE_STAGE = "uv-transfer-bake"

REQUIRED_SUBJECTS = ("meshy-target", "candidate")
WHOLE_CHARACTER = "whole-character"

#: Anything a caller might use to smuggle in a human verdict.
FORBIDDEN_KEYWORD_MARKS = ("shown", "seen", "approv", "verdict", "gary",
                           "signed", "accepted", "reviewed")


class StageError(ValueError):
    """A ledger may not record that a person looked at something."""


def new_ledger() -> dict:
    return {"schema": "af-authoring-ledger/1", "stages": []}


def record(ledger, stage, *, produced, boards, **claims) -> dict:
    """Append one stage. Returns a NEW ledger; the input is not mutated."""
    for key in claims:
        lowered = key.lower()
        if any(mark in lowered for mark in FORBIDDEN_KEYWORD_MARKS):
            raise StageError(
                f"{key!r} is a claim about a person, and a stage may not "
                f"make one. Inline display is a Lead obligation; a durable "
                f"verdict comes from a Gary-authenticated ceremony")
    if stage not in STAGES:
        raise StageError(f"{stage!r} is not a Phase 2 stage; the stages are "
                         f"{list(STAGES)}")
    rows = list(ledger.get("stages") or ())
    rows.append({"stage": stage, "produced": list(produced or ()),
                 "boards": list(boards or ()), **claims})
    return {**ledger, "stages": rows}


def _board_refusals(stage, board, index) -> list:
    label = f"{stage} board {index}"
    problems = []
    if not isinstance(board, dict):
        return [f"{label}: a board is an object"]
    for name in REQUIRED_SUBJECTS:
        if not isinstance(board.get(_key(name)), dict):
            problems.append(
                f"{label}: no {name!r} tile; a board is a PAIR of separately "
                f"rendered tiles, and one tile is not a comparison")
    if problems:
        return problems
    target, candidate = board[_key("meshy-target")], board[_key("candidate")]
    if str(target.get("path") or "") == str(candidate.get("path") or ""):
        problems.append(
            f"{label}: the same image is the target and the candidate")
    if target.get("sha256") and target.get("sha256") == candidate.get("sha256"):
        problems.append(f"{label}: both tiles declare one digest")
    return problems


def _key(subject):
    return "target" if subject == "meshy-target" else "candidate"


def refusals(ledger) -> list:
    """Every reason this ledger does not show finished stages, or []."""
    if not isinstance(ledger, dict):
        return ["the ledger is not an object"]
    rows = ledger.get("stages")
    if not isinstance(rows, list) or not rows:
        return ["the ledger records no stages"]

    problems = []
    baked = False
    for row in rows:
        stage = row.get("stage")
        # The bake stage is where the maps come from, so its OWN boards
        # may be textured. Setting this after the loop refused the one
        # textured board that is always legitimate.
        if stage == BAKE_STAGE:
            baked = True
        boards = row.get("boards") or []
        whole = [b for b in boards
                 if isinstance(b, dict) and b.get("tile") == WHOLE_CHARACTER]
        if not boards:
            problems.append(
                f"{stage}: no whole-character board was rendered; a stage "
                f"that showed nothing is not a finished stage")
        elif not whole:
            problems.append(
                f"{stage}: every board is a detail tile and none is "
                f"whole-character; the whole character is shown at every "
                f"stage, not only the region that changed")
        for index, board in enumerate(boards):
            problems.extend(_board_refusals(stage, board, index))
            if not isinstance(board, dict):
                continue
            treatments = {
                str((board.get(k) or {}).get("treatment") or "")
                for k in ("target", "candidate")}
            if "textured" in treatments and not baked:
                problems.append(
                    f"{stage} board {index}: a textured board before "
                    f"{BAKE_STAGE} shows copied material slots, not the "
                    f"character; clay and wireframe are the valid "
                    f"treatments until the bake exists")
    return problems


def require(ledger) -> dict:
    problems = refusals(ledger)
    if problems:
        raise StageError("; ".join(problems))
    return ledger
