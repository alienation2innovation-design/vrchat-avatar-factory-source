"""What still has to change for Ring, in what order, and what breaks either way.

HOST LANE. Pure Python and JSON reading. No Blender, no network, no
spending. This module PROPOSES; it never applies. `contracts/`,
`manifests/`, `schema/` and `blender_scripts/` are outside
zh5-five-digit-downstream's owned paths, and `factory/` is outside them
too -- everything outside `owned_paths` is denied by default. So the
deliverable is a change list that COULD be applied verbatim, with every
anchor proven to resolve exactly once, plus measurements taken against
the live tree.

WHY AN INSTRUMENT AND NOT A DOCUMENT. Three claims in this lane are
only worth anything if a machine can re-check them:

  1. every anchor resolves EXACTLY ONCE at the base commit -- a hunk
     that matches twice applies to the wrong place, and one that
     matches zero times is a change list describing a repo that does
     not exist;
  2. the order never applies a dependant before what it depends on --
     asserted as a topological property of `depends_on`, not as prose;
  3. "what breaks if applied" is MEASURED by applying the proposals
     into a scratch copy of the tree and calling the real refusals
     against it, never by reading the code and predicting.

THE THREE HARD REFUSALS. A five-digit Zyvrax contract does not merely
disagree with some comments. Three shared functions REFUSE it by
construction, and each refuses for every character that shares them:

  * `blender_scripts/builder/v2/skeleton2.py::digits_for` raises
    `DigitContractDivergence` when the contract disagrees with the
    `DIGITS_BY_AVATAR` literal -- and the check is SYMMETRIC, so there
    is no order of "edit the literal" and "edit the contract" in which
    the tree is green in between.
  * `factory/motion/hand.py::validate_contract` refuses
    `digit_count != 4`, refuses any `digits` list that is not the
    default four, refuses the name "Ring", and refuses
    `expected_unmapped_ring_slots != 6` -- four separate refusals, and
    `load_contract` calls it, so the hands contract becomes unreadable.
  * `factory/avatar/semantics.py::_check_contract_shape` refuses an
    avatar-parity contract whose `hands.digit_count` is not 4, at LOAD
    time, so every consumer of the parity contract raises.

THE ONE THE BRIEF DOES NOT NAME, and it is the first item in the order:
`skeleton2.FINGERS` is what builds `BONE_NAMES_V2`, `BONE_PARENTS_V2`
and `UNWEIGHTED_BONES_M1A` -- the frozen 48-bone `vrchat-humanoid-v2`
core that Kairo and Gumbo also build from -- and a module-scope assert
binds `FINGERS` to `DIGITS_BY_AVATAR[DEFAULT_AVATAR]` with
`DEFAULT_AVATAR == "lord-zyvrax"`. So raising Zyvrax's row to five
raises the SHARED CORE to 54 bones unless that binding is cut first.
`skeleton2` was decoupled at the QUERY layer (`digits_for` caches
nothing and answers per avatar); it was never decoupled at the
PRODUCTION layer, where one avatar's name still chooses the factory's
bone set.

RUN IT

    python tools/af/zh5_digit_downstream.py --repo-root . \\
        --out docs/r14/evidence/zh5-five-digit-downstream
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "af-zh5-digit-downstream/1"

#: The commit the brief names and every anchor is verified against.
BASE_SHA = "ead351d29bb1f7bcfeb2ad8eb9ba0adcaa2c7b02"

#: The five-digit list Gary set as Zyvrax authority (chronicle seq 433).
#: Ring sits between Middle and Little because that is its anatomical
#: position and because Unity's Humanoid slot order is
#: Thumb/Index/Middle/Ring/Little -- a list in any other order would
#: still map, and would read wrong in every diff forever after.
FIVE = ("Thumb", "Index", "Middle", "Ring", "Little")
FOUR = ("Thumb", "Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: Avatars whose four-digit count is the standing product decision and
#: which this lane must not touch. Both cite
#: `tests/unit/motion/test_four_digit_invariant.py` BY PATH in their own
#: anatomy contracts as the enforcement of that count.
FOUR_DIGIT_AVATARS = ("kairo", "gumbo-gator")

RING_SLOTS = tuple(
    f"{side}Ring{joint}" for side in ("Left", "Right") for joint in JOINTS)


# =====================================================================
# The change list
# =====================================================================

#: What a step is blocked on, when it is blocked on something other
#: than another step in this list.
NOT_BLOCKED = "none"
NEEDS_RIG = "the rebuilt rig must actually carry Ring bones"
NEEDS_MEASUREMENT = "a measurement on the rebuilt hand, which does not exist"
NEEDS_GARY = "Gary, because it retires a standing approval record"


@dataclass(frozen=True)
class Change:
    """One anchored edit, with both consequences stated.

    `anchor` is verified to occur EXACTLY ONCE in `path` at the base.
    `replacement` is what it becomes. Neither is applied by this lane.
    """

    step: int
    id: str
    path: str
    anchor: str
    replacement: str
    why: str
    breaks_if_applied: str
    breaks_if_not_applied: str
    #: WHICH COMMIT. Atomicity is expressed here and nowhere else.
    #: An earlier version carried a pairwise `atomic_with` list and it
    #: was asymmetric in seven places -- A is atomic with B while B
    #: does not say so -- which leaves the commit boundary ambiguous
    #: exactly where it matters most. A commit number cannot be
    #: half-declared.
    commit: int = 0
    depends_on: tuple[str, ...] = ()
    blocked_on: str = NOT_BLOCKED
    kind: str = "code"

    def as_row(self) -> dict:
        return {
            "step": self.step, "id": self.id, "path": self.path,
            "kind": self.kind, "why": self.why, "commit": self.commit,
            "depends_on": list(self.depends_on),
            "blocked_on": self.blocked_on,
            "breaks_if_applied": self.breaks_if_applied,
            "breaks_if_not_applied": self.breaks_if_not_applied,
            "anchor_sha256": hashlib.sha256(
                self.anchor.encode("utf-8")).hexdigest(),
            "anchor_lines": self.anchor.count("\n") + 1,
        }


def atomic_with(change_id: str) -> tuple[str, ...]:
    """Everything that must land in the same commit as `change_id`."""
    by_id = {c.id: c for c in PROPOSALS}
    commit = by_id[change_id].commit
    return tuple(c.id for c in PROPOSALS
                 if c.commit == commit and c.id != change_id)


# ---------------------------------------------------------------------
# PHASE A -- cut the shared v2 core loose from one avatar's name.
# Nothing here changes a single value. Every edit is literal-for-literal
# and the resulting `FINGERS` tuple is byte-identical, which is the
# point: Phase A is what makes Phase B possible without moving the
# frozen 48-bone core.
# ---------------------------------------------------------------------

A1 = Change(
    step=1, id="A1-v2-core-digits", commit=1, kind="code",
    path="blender_scripts/builder/v2/skeleton2.py",
    anchor='''# Product digit list for DEFAULT_AVATAR. Kept as a literal so AST-based
# invariant tests can read the binding. Compared against
# DIGITS_BY_AVATAR only -- both are literals, so this touches no disk
# and cannot make an import depend on a contract file.
FINGERS = ("Thumb", "Index", "Middle", "Little")
assert FINGERS == DIGITS_BY_AVATAR[DEFAULT_AVATAR], (
    f"skeleton2.FINGERS {FINGERS!r} diverges from "
    f"DIGITS_BY_AVATAR[{DEFAULT_AVATAR!r}] "
    f"{DIGITS_BY_AVATAR[DEFAULT_AVATAR]!r}"
)''',
    replacement='''# THE FROZEN v2 CORE's digit vocabulary. This is a property of the
# `vrchat-humanoid-v2` BONE SET -- 48 bones, 24 non-finger plus four
# digits x three joints x two sides -- and NOT of any character. It
# builds the procedural production_base body, whose bones are named
# `Thumb1.L`; Lord Zyvrax's rig is built by `lb_rig` and names them
# `LeftThumbProximal`, and the two share six names out of fifty-nine
# (see contracts/identity/lord-zyvrax.json#/identity_is_not_a_count).
#
# IT USED TO BE BOUND TO `DIGITS_BY_AVATAR[DEFAULT_AVATAR]`, with
# DEFAULT_AVATAR = "lord-zyvrax". That was the last of the Zyvrax-only
# coupling: `digits_for()` had been made per-avatar, but the BONE SET
# below still read one character's row, so raising that character to
# five digits would have silently made the shared core 54 bones for
# Kairo and Gumbo too. Kept as a literal so the AST-based invariant
# tests can read the binding.
V2_CORE_DIGITS = ("Thumb", "Index", "Middle", "Little")

# Product digit list for the v2 core. Retained under its historical
# name because every existing caller expects it, and asserted
# literal-against-literal so this touches no disk and cannot make an
# import depend on a contract file.
FINGERS = ("Thumb", "Index", "Middle", "Little")
assert FINGERS == V2_CORE_DIGITS, (
    f"skeleton2.FINGERS {FINGERS!r} diverges from the frozen v2 core "
    f"vocabulary {V2_CORE_DIGITS!r}"
)''',
    why="`FINGERS` builds BONE_NAMES_V2 / BONE_PARENTS_V2 / "
        "UNWEIGHTED_BONES_M1A, and the assert bound it to Zyvrax's row. "
        "Cutting that binding is the only way one character can become "
        "five-digit without the frozen 48-bone core following him.",
    breaks_if_applied="nothing measured. FINGERS keeps the same value "
                      "and stays a tuple literal, so "
                      "`test_builder_v2_skeleton_must_not_assume_a_fifth_"
                      "digit`, which reads it by AST, still resolves. "
                      "Binding FINGERS to the new name instead "
                      "(`FINGERS = V2_CORE_DIGITS`) WOULD break it: "
                      "`_assigned_string_tuple` raises "
                      "'FINGERS is not a tuple/list literal'.",
    breaks_if_not_applied="A2 and B1 cannot be applied at all. Raising "
                          "DIGITS_BY_AVATAR['lord-zyvrax'] to five "
                          "fires this assert AT IMPORT, for every "
                          "importer of the shared v2 builder -- the "
                          "exact failure the decoupling was done to "
                          "end, re-armed at a different line.",
)

A2 = Change(
    step=2, id="A2-skelfit-core-binding", commit=1, kind="code",
    path="blender_scripts/builder/v2/skeleton_fit.py",
    anchor='''assert set(DIGITS_BY_AVATAR[DEFAULT_AVATAR]) <= set(_DIGIT_BY_BONE), (
    f"skeleton_fit has no landmark token for "
    f"{sorted(set(DIGITS_BY_AVATAR[DEFAULT_AVATAR]) - set(_DIGIT_BY_BONE))!r}")
assert set(DIGITS_BY_AVATAR[DEFAULT_AVATAR]) == set(FINGERS), (
    f"skeleton_fit: DIGITS_BY_AVATAR[{DEFAULT_AVATAR!r}] is "
    f"{sorted(DIGITS_BY_AVATAR[DEFAULT_AVATAR])!r}, FINGERS is "
    f"{sorted(FINGERS)!r}")''',
    replacement='''assert set(V2_CORE_DIGITS) <= set(_DIGIT_BY_BONE), (
    f"skeleton_fit has no landmark token for "
    f"{sorted(set(V2_CORE_DIGITS) - set(_DIGIT_BY_BONE))!r}")
assert set(V2_CORE_DIGITS) == set(FINGERS), (
    f"skeleton_fit: V2_CORE_DIGITS is {sorted(V2_CORE_DIGITS)!r}, "
    f"FINGERS is {sorted(FINGERS)!r}")''',
    why="the same Zyvrax binding, in the module that weights3 imports. "
        "This one mattered most in the original decoupling for the same "
        "reason it matters here: `import weights3` pulls it in, so an "
        "assert that fires here takes out the whole chain.",
    breaks_if_applied="nothing. Both sides are still literals and both "
                      "still hold; `_DIGIT_BY_BONE` already carries a "
                      "'Ring' row, so the subset assert has headroom.",
    breaks_if_not_applied="`import skeleton_fit` -- and therefore "
                          "`import weights3` -- raises AssertionError "
                          "the moment B1 lands, for every avatar.",
    depends_on=("A1-v2-core-digits",),
)

A3 = Change(
    step=3, id="A3-skelfit-import", commit=1, kind="code",
    path="blender_scripts/builder/v2/skeleton_fit.py",
    anchor='''from builder.v2.skeleton2 import (
    BONE_NAMES_V2, BONE_PARENTS_V2, DEFAULT_AVATAR,
    DIGITS_BY_AVATAR, FINGERS,
    digits_for as skeleton_digits_for,
)''',
    replacement='''from builder.v2.skeleton2 import (
    BONE_NAMES_V2, BONE_PARENTS_V2, DEFAULT_AVATAR,
    DIGITS_BY_AVATAR, FINGERS, V2_CORE_DIGITS,
    digits_for as skeleton_digits_for,
)''',
    why="A2 names V2_CORE_DIGITS and this module does not define it. "
        "Listed as its own step rather than folded into A2 because it "
        "is a different file, and a change list that hides a second "
        "file inside one entry is how an applier misses one.",
    breaks_if_applied="nothing measured. The import list grows by one "
                      "name that A2 immediately uses, and "
                      "`DIGITS_BY_AVATAR` and `DEFAULT_AVATAR` stay "
                      "imported because `digit_by_bone_for` and the "
                      "module docstring still refer to them.",
    breaks_if_not_applied="`import skeleton_fit` raises NameError at "
                          "module scope, and `weights3` imports "
                          "skeleton_fit, so the whole v2 chain fails "
                          "to import for EVERY avatar -- which is the "
                          "same blast radius the original decoupling "
                          "was done to remove.",
    depends_on=("A1-v2-core-digits",),
)


# ---------------------------------------------------------------------
# PHASE B -- the shared validators stop answering for one character.
# These are the three hard refusals. Each must be re-scoped BEFORE the
# contract it guards changes, or the contract becomes unreadable.
# ---------------------------------------------------------------------

B1 = Change(
    step=4, id="B1-hand-validator-per-avatar", commit=3, kind="code",
    path="factory/motion/hand.py",
    anchor='''    if int(data["digit_count"]) != 4:
        problems.append(
            f"Zyvrax / this archetype is four digits permanently; "
            f"digit_count={data['digit_count']} is refused")

    names = digit_names(data)
    if names != list(DEFAULT_DIGITS):
        problems.append(
            f"digits must be {list(DEFAULT_DIGITS)}, got {names}")
    if "Ring" in names:
        problems.append("Ring must not appear; six Unity Ring slots stay empty")''',
    replacement='''    # PER AVATAR, and only because a named owner decided so. Gary set
    # digit_count = 5 for lord-zyvrax on 2026-09-08 (chronicle
    # `requirement:zyvrax-digit-count-five`, seq 433), scoped LORD
    # ZYVRAX ONLY and explicitly NOT superseding Kairo, Gumbo, or the
    # shared hand-4 / paw-4 archetypes. Every other avatar keeps the
    # four-digit refusal UNCHANGED -- this is a narrowing, not a
    # relaxation, and an avatar absent from this table is still
    # refused at four exactly as before.
    expected = _EXPECTED_DIGITS.get(data.get("avatar_id"), DEFAULT_DIGITS)
    if int(data["digit_count"]) != len(expected):
        problems.append(
            f"{data.get('avatar_id')!r} is {len(expected)} digits; "
            f"digit_count={data['digit_count']} is refused")

    names = digit_names(data)
    if names != list(expected):
        problems.append(
            f"digits must be {list(expected)}, got {names}")
    if "Ring" in names and "Ring" not in expected:
        problems.append("Ring must not appear; six Unity Ring slots stay empty")''',
    why="`load_contract` calls `validate_contract`, so this refusal "
        "makes contracts/hands/lord-zyvrax.json UNREADABLE the moment "
        "it says five -- not merely non-conforming.",
    breaks_if_applied="nothing, while `_EXPECTED_DIGITS` maps "
                      "lord-zyvrax to FIVE and the contract still says "
                      "four: the contract then fails validation with "
                      "three problems. So B1 must land WITH C2, or "
                      "`_EXPECTED_DIGITS` must be introduced empty "
                      "first and populated in the C2 commit.",
    breaks_if_not_applied="C2 makes the hands contract unloadable. "
                          "`factory.motion.hand.load_contract` raises "
                          "HandContractError for every caller, "
                          "including c15_hand_opposition and the "
                          "motion certificate chain.",
)

B2 = Change(
    step=5, id="B2-hand-validator-table", commit=2, kind="code",
    path="factory/motion/hand.py",
    anchor='''DEFAULT_DIGITS = (THUMB_NAME,) + FINGER_NAMES''',
    replacement='''DEFAULT_DIGITS = (THUMB_NAME,) + FINGER_NAMES

#: Avatars whose digit list is NOT the default four, and the decision
#: that made each one an exception. An avatar absent from here gets
#: DEFAULT_DIGITS, so adding a row is the only way to widen a hand and
#: the row has to name its authority.
#:
#: lord-zyvrax: Gary Barrios, 2026-09-08, chronicle
#: `requirement:zyvrax-digit-count-five` (seq 433), REQUIREMENT_SET,
#: scope "LORD ZYVRAX ONLY ... This is a requirement about the AVATAR".
_EXPECTED_DIGITS: dict[str, tuple[str, ...]] = {
    "lord-zyvrax": ("Thumb", "Index", "Middle", "Ring", "Little"),
}''',
    why="the exception table B1 reads. Separate step so the diff shows "
        "one table with one row and one citation, rather than a "
        "constant buried in a validator.",
    breaks_if_applied="nothing on its own -- nothing reads it until B1.",
    breaks_if_not_applied="B1 raises NameError.",
)

B3 = Change(
    step=6, id="B3-hand-validator-ring-slots", commit=3, kind="code",
    path="factory/motion/hand.py",
    anchor='''    unity = data.get("unity_humanoid") or {}
    if unity.get("expected_unmapped_ring_slots") != 6:
        problems.append("expected_unmapped_ring_slots must be 6")''',
    replacement='''    unity = data.get("unity_humanoid") or {}
    # Six when Ring is absent from the digit list, zero when it is
    # present. Derived rather than constant, so the two can never
    # disagree: a contract that claims a Ring digit AND six empty Ring
    # slots is describing a rig that cannot exist.
    expected_ring_slots = 0 if "Ring" in expected else 6
    if unity.get("expected_unmapped_ring_slots") != expected_ring_slots:
        problems.append(
            f"expected_unmapped_ring_slots must be "
            f"{expected_ring_slots}")''',
    why="the fourth of this validator's four independent Ring "
        "refusals. Deriving it from the digit list is what stops a "
        "later edit setting five digits and six empty Ring slots.",
    breaks_if_applied="nothing while the contract is unchanged, "
                      "because `expected` is then still the four.",
    breaks_if_not_applied="C2 fails validation on a fourth problem "
                          "even after B1 and B2.",
    depends_on=("B1-hand-validator-per-avatar",),
)

B4 = Change(
    step=7, id="B4-parity-shape-per-avatar", commit=4, kind="code",
    path="factory/avatar/semantics.py",
    anchor='''    hands = contract.get("hands") or {}
    if hands.get("digit_count") != 4:
        problems.append(
            f"hands.digit_count must be 4 for this lane, not "
            f"{hands.get('digit_count')!r}")
    return problems''',
    replacement='''    hands = contract.get("hands") or {}
    # PER AVATAR. Four is still the factory answer and the answer for
    # every avatar not named here; lord-zyvrax is five by Gary's
    # ruling of 2026-09-08 (chronicle
    # `requirement:zyvrax-digit-count-five`, seq 433). Reading the
    # contract's own avatar_id rather than a parameter keeps this a
    # SHAPE check: a contract that lies about whose it is already
    # fails the avatar_id cross-check in `load_contract`.
    expected_digits = _EXPECTED_DIGIT_COUNT.get(
        contract.get("avatar_id"), 4)
    if hands.get("digit_count") != expected_digits:
        problems.append(
            f"hands.digit_count must be {expected_digits} for "
            f"{contract.get('avatar_id')!r}, not "
            f"{hands.get('digit_count')!r}")
    return problems''',
    why="this refuses at LOAD time, so a five-digit parity contract is "
        "not merely invalid, it is unreadable by every consumer.",
    breaks_if_applied="nothing while `_EXPECTED_DIGIT_COUNT` is "
                      "consistent with the contracts on disk.",
    breaks_if_not_applied="C3 makes contracts/avatar-parity/"
                          "lord-zyvrax.json raise SemanticsError for "
                          "every reader, including "
                          "`lb_unity/export_manifest.load_contract`.",
)

B5 = Change(
    step=8, id="B5-parity-count-table", commit=2, kind="code",
    path="factory/avatar/semantics.py",
    anchor='''class SemanticsError(ContractError):
    """A semantic contract or manifest that cannot be trusted."""''',
    replacement='''class SemanticsError(ContractError):
    """A semantic contract or manifest that cannot be trusted."""


#: Avatars whose digit count is not the factory four, and the decision
#: behind each. Absent means four; there is no default that widens.
#: lord-zyvrax: Gary Barrios, 2026-09-08, chronicle seq 433,
#: `requirement:zyvrax-digit-count-five`, LORD ZYVRAX ONLY.
_EXPECTED_DIGIT_COUNT: dict[str, int] = {"lord-zyvrax": 5}''',
    why="the exception table B4 reads. It lands one commit EARLIER "
        "than the validator that consults it, so the row and its "
        "citation get reviewed on their own, before any behaviour "
        "depends on them.",
    breaks_if_applied="nothing measured: no code reads "
                      "`_EXPECTED_DIGIT_COUNT` until B4 lands, so this "
                      "commit is a dead constant with a citation. That "
                      "is deliberate -- it is the smallest reviewable "
                      "unit of 'an owner made an exception'.",
    breaks_if_not_applied="B4 raises NameError at every "
                          "`load_contract` call, which is worse than "
                          "the refusal it replaces: a five-digit "
                          "parity contract would go from a named "
                          "refusal to a crash in the loader.",
)


# ---------------------------------------------------------------------
# PHASE C -- the contracts. C1 and D0 are ONE COMMIT: `digits_for`'s
# divergence check is symmetric, so there is no order of the literal
# and the contract in which the tree is green in between.
# ---------------------------------------------------------------------

C0 = Change(
    step=9, id="C0-zyvrax-literal", commit=5, kind="code",
    path="blender_scripts/builder/v2/skeleton2.py",
    anchor='''DIGITS_BY_AVATAR: dict[str, tuple[str, ...]] = {
    "lord-zyvrax": ("Thumb", "Index", "Middle", "Little"),
    "kairo": ("Thumb", "Index", "Middle", "Little"),
    "gumbo-gator": ("Thumb", "Index", "Middle", "Little"),
}''',
    replacement='''DIGITS_BY_AVATAR: dict[str, tuple[str, ...]] = {
    # FIVE by Gary's ruling of 2026-09-08 (chronicle seq 433,
    # `requirement:zyvrax-digit-count-five`). Ring sits between Middle
    # and Little: that is its anatomical position and Unity's Humanoid
    # slot order. This row and
    # contracts/anatomy/lord-zyvrax.json#/hands/digits must change in
    # ONE COMMIT -- `digits_for` refuses a disagreement in EITHER
    # direction, so there is no intermediate state that is green.
    "lord-zyvrax": ("Thumb", "Index", "Middle", "Ring", "Little"),
    "kairo": ("Thumb", "Index", "Middle", "Little"),
    "gumbo-gator": ("Thumb", "Index", "Middle", "Little"),
}''',
    why="the per-avatar literal `digits_for` checks a contract against.",
    breaks_if_applied="ALONE: `skeleton2.digits_for('lord-zyvrax')` "
                      "raises DigitContractDivergence and "
                      "`verify_every_avatar()` reports DIVERGES. WITH "
                      "C1 in the same commit: nothing, and it is what "
                      "REPAIRS three of the seven measured failures -- "
                      "the three in test_avatar_digit_isolation.py, "
                      "which need no edit at all, only this literal "
                      "moving with the contract.",
    breaks_if_not_applied="C1 alone raises the same divergence from the "
                          "other side, and takes those same three "
                          "isolation tests with it. The check is "
                          "symmetric, which is why this is a commit "
                          "boundary and not an ordering.",
    depends_on=("A1-v2-core-digits", "A2-skelfit-core-binding"),
)

C1 = Change(
    step=10, id="C1-anatomy-digits", commit=5, kind="contract",
    path="contracts/anatomy/lord-zyvrax.json",
    anchor='''      {
        "name": "Middle",
        "joints": [
          "Proximal",
          "Intermediate",
          "Distal"
        ],
        "physical": true,
        "bone_name": "{side}{name}{joint}",
        "humanoid_slot": "{side}{name}{joint}",
        "opposable": false,''',
    replacement='''      {
        "name": "Middle",
        "joints": [
          "Proximal",
          "Intermediate",
          "Distal"
        ],
        "physical": true,
        "bone_name": "{side}{name}{joint}",
        "humanoid_slot": "{side}{name}{joint}",
        "opposable": false,
        "_ZH5_INSERT_RING_AFTER_THIS_DIGIT": true,''',
    why="ANCHOR ONLY -- it marks where the Ring digit object goes, "
        "between Middle and Little. The real edit inserts a fifth "
        "digit object with the same shape as Index/Middle/Little "
        "(joints Proximal/Intermediate/Distal, physical true, "
        "bone_name and humanoid_slot '{side}{name}{joint}', opposable "
        "false) and a `curl_axis` block. The curl_axis CANNOT be "
        "copied from a neighbour: every existing one is "
        "DECLARED_TARGET_GEOMETRY_UNAUTHORED or measured on the old "
        "hand, and a fabricated axis wearing the same type as a "
        "measured one is the defect `poses.fist_tables_for` already "
        "refuses. Author it as "
        "status DECLARED_TARGET_GEOMETRY_UNAUTHORED.",
    breaks_if_applied="ATOMIC with C0. Alone it raises "
                      "DigitContractDivergence from the contract side. "
                      "With C0: `test_anatomy_contract_declares_the_"
                      "four_digit_model` and three more in "
                      "test_four_digit_invariant.py fail until F1.",
    breaks_if_not_applied="nothing in the tree changes. Zyvrax stays "
                          "four-digit and Gary's ruling stays unhonoured "
                          "in every consumer.",
    depends_on=("A1-v2-core-digits",),
)

C2 = Change(
    step=11, id="C2-hands-contract", commit=3, kind="contract",
    path="contracts/hands/lord-zyvrax.json",
    anchor='''  "digit_count": 4,''',
    replacement='''  "digit_count": 5,''',
    why="the authority row `factory/limbref/features.py` cites as "
        "`current_value_source` for digit_count, and what "
        "`factory/limbref/contracts.py::DIGIT_REGIONS` documents itself "
        "against. The same edit must also add the Ring object to "
        "`#/digits`, retitle "
        "'four-digit opposable hand (1 thumb + 3 fingers)', rewrite "
        "`#/character/why` (which says 'Four digits permanently; never "
        "a fifth'), and set `#/unity_humanoid` "
        "finger_slots_filled 24 -> 30, ring_slots_filled 0 -> 6, "
        "expected_unmapped_ring_slots 6 -> 0.",
    breaks_if_applied="`factory.motion.hand.load_contract` raises "
                      "HandContractError with three problems unless B1, "
                      "B2 and B3 are in the same commit.",
    breaks_if_not_applied="the limbref coverage row stays stale by its "
                          "own admission: features.py already carries "
                          "the ruling and says `current_value` still "
                          "reports 4 'because that is what the source it "
                          "cites actually says today'.",
    depends_on=("B1-hand-validator-per-avatar", "B2-hand-validator-table",
                "B3-hand-validator-ring-slots"),
)

C3 = Change(
    step=12, id="C3-parity-contract", commit=4, kind="contract",
    path="contracts/avatar-parity/lord-zyvrax.json",
    anchor='''    "forbidden": {
      "bones": [
        "Ring1",
        "Ring2",
        "Ring3"
      ],
      "vertex_groups": [
        "Ring1",
        "Ring2",
        "Ring3"
      ],
      "geometry_regions": [
        "digit-ring"
      ],
      "why": "Four digits permanently — one thumb plus three fingers. Ring geometry must leave the mesh, not merely be re-weighted onto the palm."
    },''',
    replacement='''    "forbidden": {
      "bones": [],
      "vertex_groups": [],
      "geometry_regions": [],
      "why": "EMPTIED 2026-09-08. Ring was forbidden because canon was four digits; Gary set five for this avatar (chronicle seq 433). The list is kept, empty, rather than deleted, because `lb_unity/export_manifest.forbidden_tokens` reads it and a producer that found no `forbidden` block would measure nothing and report a clean hand -- which is what this block exists to stop. Kairo and Gumbo keep theirs unchanged.",
      "superseded": {
        "was": {"bones": ["Ring1", "Ring2", "Ring3"], "vertex_groups": ["Ring1", "Ring2", "Ring3"], "geometry_regions": ["digit-ring"]},
        "why_it_was": "Four digits permanently \— one thumb plus three fingers. Ring geometry must leave the mesh, not merely be re-weighted onto the palm.",
        "retired_by": "chronicle requirement:zyvrax-digit-count-five, seq 433"
      }
    },''',
    why="`hands.digit_count` also goes 4 -> 5, `hands.digits` gains "
        "Ring, and `per_hand_assertions` must be rewritten: "
        "no_ring_bones / no_ring_vertex_groups / no_ring_geometry "
        "INVERT, and no_orphan_ring_weights stays but now means "
        "something different. `intentionally_unmapped` (the six Ring "
        "slots) is a SEPARATE item -- see D2, which is blocked on "
        "geometry.",
    breaks_if_applied="`factory.avatar.semantics.load_contract` raises "
                      "SemanticsError unless B4 and B5 are in the same "
                      "commit. `ring_status` then also lies: it records "
                      "'MEASURED ABSENT -- the four-digit contract is "
                      "already met' with five PASSing assertions, and "
                      "three of those five invert here. Supersede that "
                      "block; do not delete it.",
    breaks_if_not_applied="the Unity export producer keeps refusing "
                          "Ring bones and Ring vertex groups on a hand "
                          "that is supposed to have them, and reports "
                          "the refusal as a PASS.",
    depends_on=("B4-parity-shape-per-avatar", "B5-parity-count-table"),
)

C4 = Change(
    step=13, id="C4-identity-forbidden", commit=6, kind="contract",
    path="contracts/identity/lord-zyvrax.json",
    anchor='''    "bone_patterns": [
      "(?<![A-Za-z])[Rr]ing(?![a-z])|(?<=[a-z])Ring(?![a-z])"
    ],
    "vertex_group_patterns": [
      "(?<![A-Za-z])[Rr]ing(?![a-z])|(?<=[a-z])Ring(?![a-z])"
    ],''',
    replacement='''    "bone_patterns": [],
    "vertex_group_patterns": [],
    "retired_patterns": {
      "was": "(?<![A-Za-z])[Rr]ing(?![a-z])|(?<=[a-z])Ring(?![a-z])",
      "retired_utc": "2026-09-08",
      "why": "the pattern is CORRECT and is retired only because its subject stopped being forbidden. It caught both live conventions (`Ring1.L` and `LeftRingProximal`) and correctly did not over-match Herring / StringBone / Bearing / Earring / Ringmaster. Kept here so a future four-digit avatar can adopt it verbatim rather than re-deriving it, which took two attempts the first time.",
      "authority": "chronicle requirement:zyvrax-digit-count-five, seq 433"
    },''',
    why="this contract FORBIDS any Ring bone or vertex group by regex, "
        "so a rebuilt five-digit rig fails identity while the mesh is "
        "correct. `#/digits/count_per_hand` 4 -> 5 and `#/digits/names` "
        "gains Ring in the same edit; `#/digits/why_count_is_allowed_"
        "here` already says a digit count is anatomy and owner-"
        "permanent, so it needs no change of principle, only of value.",
    breaks_if_applied="`#/forbidden/known_carrier` changes meaning "
                      "rather than becoming wrong: production_base/"
                      "weights.json's six Ring groups stop being "
                      "FORBIDDEN and become merely ORPHAN in a 48-bone "
                      "skeleton. Rewrite that sub-block or it reads as "
                      "a live refusal that no longer exists.",
    breaks_if_not_applied="the rebuilt rig is refused as not being "
                          "Lord Zyvrax -- by the contract whose own "
                          "`identity_is_not_a_count` rule says the "
                          "rebuild may legitimately add bones.",
    depends_on=("C1-anatomy-digits",),
)

C5 = Change(
    step=14, id="C5-hand-topology", commit=7, kind="contract",
    path="contracts/hand-topology/lord-zyvrax.json",
    anchor='''  "digit_count": 4,
  "digit_count_why": "Owner-permanent canon: 1 opposable thumb + 3 fingers. MASTER_DIGIT_COUNT is UNRESOLVED (docs/r14/ZYVRAX-MASTER-DIGIT-COUNT.md) and the master is therefore not authority for digit count; canon is unaffected either way.",''',
    replacement='''  "digit_count": 5,
  "digit_count_why": "1 opposable thumb + 4 fingers, by Gary's ruling of 2026-09-08 (chronicle requirement:zyvrax-digit-count-five, seq 433, REQUIREMENT_SET, LORD ZYVRAX ONLY). This SUPERSEDES the four-digit canon for this avatar only; Kairo, Gumbo and the shared hand-4 / paw-4 archetypes are untouched. MASTER_DIGIT_COUNT stays UNRESOLVED and is still not authority for digit count -- the ruling is a decision about the character, not a measurement of the master, and docs/LB-PC1-PC-RETOPOLOGY.md records that the four-digit requirement was itself a concession to what one generation produced.",''',
    breaks_if_applied="seven further four-digit statements in this file "
                      "become false and are NOT count edits: the "
                      "SHAPE_REQUIREMENT at #/features naming 'four "
                      "distinct convex dorsal knuckle heads', the "
                      "'clean finger separation, readable as four "
                      "separate digits' requirement, "
                      "`no_proximity_tolerance_above_4mm`, and the "
                      "title. Each is REFERENCE_GROUNDED to the OLD "
                      "sheet's WRIST & HAND callout; the new authority "
                      "is hand_rebuild_anchor_v1 (sha256 c7448a93...), "
                      "so they must be RE-GROUNDED, not renumbered.",
    breaks_if_not_applied="the topology contract keeps requiring four "
                          "knuckle heads on a five-knuckle hand, and "
                          "`digit_joint_loop_density` stays UNMEASURED "
                          "against a target that describes the wrong "
                          "anatomy.",
    why="digit_count here is read by the landmark contract's own "
        "closure reasoning; four is asserted as owner-permanent canon "
        "and that canon was superseded for this avatar.",
    depends_on=("C1-anatomy-digits",),
)

C6 = Change(
    step=15, id="C6-limbref-region-enum", commit=8, kind="code",
    path="factory/limbref/contracts.py",
    anchor='''#: The four-digit canon, stated where code can read it.
#: `contracts/hands/lord-zyvrax.json#/digit_count` is 4 and
#: `#/character/why` calls it permanent. A fifth digit is not a
#: stylisation choice this package may express.
DIGIT_REGIONS: tuple[LimbRegion, ...] = (
    LimbRegion.THUMB, LimbRegion.INDEX, LimbRegion.MIDDLE,
    LimbRegion.LITTLE,
)''',
    replacement='''#: The digit canon, stated where code can read it.
#: `contracts/hands/lord-zyvrax.json#/digit_count` is 5 by Gary's
#: ruling of 2026-09-08 (chronicle seq 433,
#: `requirement:zyvrax-digit-count-five`), scoped LORD ZYVRAX ONLY.
#: This package is Zyvrax-only (see the module header), so the tuple
#: is his; Kairo's and Gumbo's four-digit canon lives in their own
#: contracts and is not expressed here.
DIGIT_REGIONS: tuple[LimbRegion, ...] = (
    LimbRegion.THUMB, LimbRegion.INDEX, LimbRegion.MIDDLE,
    LimbRegion.RING, LimbRegion.LITTLE,
)''',
    why="TWO generated contracts descend from this tuple: "
        "`contracts/landmarks/lord-zyvrax-digits.json` (via "
        "digitlandmarks.DIGIT_CHAINS / REQUIRED_DIGIT_IDS / "
        "CANON_DIGIT_COUNT) and, through the same package, the "
        "digit-count row of `contracts/reference/"
        "zyvrax-limb-coverage.json`. It also needs a "
        "`RING = ring` member added to `LimbRegion`.",
    breaks_if_applied="`REQUIRED_DIGIT_IDS` gains 8 ids (ring "
                      "mcp/pip/dip/tip x L/R), so the landmark "
                      "contract's `counts.declared` goes 38 -> 46 and "
                      "`digit_joints` 32 -> 40, and every one of the 8 "
                      "is UNRESOLVED with no producer. Any test pinning "
                      "the generated `digest` fails and MUST be "
                      "regenerated, not edited.",
    breaks_if_not_applied="the digit landmark contract keeps declaring "
                          "four chains, so nothing will ever be asked "
                          "to measure a Ring knuckle, and the coverage "
                          "row keeps reporting 4.",
    depends_on=("C2-hands-contract",),
)

C7 = Change(
    step=16, id="C7-landmark-contract-regenerate", commit=8, kind="generated",
    path="contracts/landmarks/lord-zyvrax-digits.json",
    anchor='''  "generated_by": "factory.avatar.digitlandmarks.build_contract",''',
    replacement='''  "generated_by": "factory.avatar.digitlandmarks.build_contract",''',
    why="DO NOT EDIT THIS FILE. It is a GENERATED PROJECTION -- "
        "`generated_by` names its producer and it carries its own "
        "`digest`. The edit is C6; this file is REGENERATED and the "
        "digest recomputed. The anchor is unchanged on purpose: it is "
        "the marker that says the file is not hand-editable. Same "
        "class as the limb pipeline contract, where editing the JSON "
        "alone turned 25 passed into 1 failed.",
    breaks_if_applied="n/a -- there is no edit. Regenerating changes "
                      "`counts`, `closure`, `unblocking_order` and "
                      "`digest`; the 8 new Ring ids arrive UNRESOLVED, "
                      "which is correct and honest, because no producer "
                      "in the repository can find a knuckle.",
    breaks_if_not_applied="the generated file and its generator "
                          "disagree, which is the failure mode a "
                          "`digest` field exists to catch.",
    depends_on=("C6-limbref-region-enum",),
)

C8 = Change(
    step=17, id="C8-limbref-coverage-row", commit=9, kind="code",
    path="factory/limbref/features.py",
    anchor='''        id="digit_count",
        region=LimbRegion.INDEX,
        quantity="how many digits the hand has",
        current_value=4,''',
    replacement='''        id="digit_count",
        region=LimbRegion.INDEX,
        quantity="how many digits the hand has",
        current_value=5,''',
    why="this row GENERATES `contracts/reference/"
        "zyvrax-limb-coverage.json#/detail/digit_count`, which seq 433 "
        "calls 'what actually answers what governs digit count'. It "
        "already carries the ruling; only `current_value` and the "
        "prose around `current_value_is_stale_until` change.",
    breaks_if_applied="nothing, once C2 has landed -- and it MUST NOT "
                      "land before C2, because `current_value_source` "
                      "cites contracts/hands/lord-zyvrax.json"
                      "#/digit_count and the row would then report a "
                      "number its own cited source contradicts.",
    breaks_if_not_applied="the coverage board keeps answering 4 to "
                          "'what governs digit count'.",
    depends_on=("C2-hands-contract",),
)

C9 = Change(
    step=18, id="C9-stale-precondition-correction", commit=1, kind="code",
    path="factory/limbref/features.py",
    anchor='''            "current_value_is_stale_until": (
                _HAND + " is edited to 5, which is Phase 2 and must "
                "not land before blender_scripts/builder/v2/"
                "skeleton2.py stops asserting "
                "FINGERS == _digit_names_from_anatomy() at import — "
                "editing the contract first raises AssertionError for "
                "Kairo, Gumbo and the whole v2 body builder."),''',
    replacement='''            "current_value_is_stale_until": (
                _HAND + " is edited to 5. THE PRECONDITION THIS ROW "
                "ORIGINALLY NAMED IS NOW MET and was never the whole "
                "blocker: skeleton2 no longer asserts "
                "FINGERS == _digit_names_from_anatomy() at import, "
                "`digits_for()` answers per avatar and caches nothing. "
                "What still blocks it, measured 2026-09-08: (a) "
                "skeleton2.DIGITS_BY_AVATAR['lord-zyvrax'] is still a "
                "four-tuple and `digits_for` refuses a disagreement in "
                "EITHER direction, so the literal and the contract are "
                "ONE COMMIT; (b) skeleton2.FINGERS -- which builds the "
                "frozen 48-bone BONE_NAMES_V2 that Kairo and Gumbo "
                "also build from -- is bound by a module-scope assert "
                "to DIGITS_BY_AVATAR[DEFAULT_AVATAR] with "
                "DEFAULT_AVATAR = 'lord-zyvrax', so raising his row "
                "raises the SHARED CORE to 54 bones; and (c) three "
                "shared validators refuse five outright "
                "(factory/motion/hand.py::validate_contract, "
                "factory/avatar/semantics.py::_check_contract_shape, "
                "and the identity contract's forbidden Ring regex). "
                "See docs/r14/ZH5-DIGIT-MAPPING-REPORT.md."),''',
    breaks_if_applied="nothing. Prose inside a `ruling` dict.",
    breaks_if_not_applied="the row names a precondition that is "
                          "already satisfied while the real blockers "
                          "go unrecorded -- a record read as a "
                          "statement about what is true now. Anyone "
                          "checking it would conclude the contract "
                          "edit is unblocked and hit three refusals.",
    why="the record is stale in the direction that invites the edit.",
    depends_on=(),
)


# ---------------------------------------------------------------------
# PHASE D -- the Unity humanoid mapping. EVERY item here is blocked on
# geometry that does not exist. None of it is a contract question.
# ---------------------------------------------------------------------

D1 = Change(
    step=19, id="D1-manifest-human-bones", commit=10, kind="manifest",
    path="manifests/lord-zyvrax.json",
    anchor='''    "unmapped_bones": [
      "LeftRingProximal",
      "LeftRingIntermediate",
      "LeftRingDistal",
      "RightRingProximal",
      "RightRingIntermediate",
      "RightRingDistal"
    ],''',
    replacement='''    "unmapped_bones": [],''',
    why="this is what Unity is actually driven from. `rig.human_bones` "
        "gains six rows (LeftRingProximal/Intermediate/Distal and the "
        "Right three, each mapping human -> bone of the same name), "
        "taking it 49 -> 55, and `unmapped_bones` empties.",
    breaks_if_applied="A `human_bones` row ASSERTS THAT BONE EXISTS in "
                      "the exported FBX. Applied before the rebuilt "
                      "rig carries Ring bones, Unity's humanoid build "
                      "fails on six missing bones and the bridge "
                      "reports a mapping that cannot resolve. This is "
                      "the one item in the whole list that can produce "
                      "a broken upload rather than a failing test.",
    breaks_if_not_applied="a rebuilt five-digit rig ships with its "
                          "Ring chains UNMAPPED, so Unity drives four "
                          "digits on a five-digit hand and the fifth "
                          "hangs off Hand as dead geometry. This is "
                          "where Ring is dropped for real.",
    blocked_on=NEEDS_RIG,
    depends_on=("C1-anatomy-digits",),
)

D2 = Change(
    step=20, id="D2-anatomy-unmapped-count", commit=10, kind="contract",
    path="contracts/anatomy/lord-zyvrax.json",
    anchor='''    "expected_count": 6,''',
    replacement='''    "expected_count": 0,''',
    why="`AnatomyContract.unmapped_slots()` resolves the cite into the "
        "manifest and REFUSES when `len(found) != expected_count` "
        "(factory/motion/contracts.py:377). So this number and D1 are "
        "ONE COMMIT, and therefore this is blocked on the rig too -- "
        "which is why the brief's '6 -> 0' is really TWO phases. Until "
        "the rig has Ring bones, the count stays 6 and only its `why` "
        "changes, from 'INTENTIONALLY empty, and no code may invent a "
        "Ring bone' to a transitional record.",
    breaks_if_applied="ALONE: every `unmapped_slots()` caller raises "
                      "ContractError, because the manifest still lists "
                      "six. WITH D1 but WITHOUT the rig: nothing "
                      "raises, and six Unity Ring slots become "
                      "undocumented instead of documented-as-empty.",
    breaks_if_not_applied="the contract keeps asserting six "
                          "intentionally empty Ring slots on an avatar "
                          "whose ruling says he has a Ring digit.",
    blocked_on=NEEDS_RIG,
    depends_on=("C1-anatomy-digits",),
)

D3 = Change(
    step=21, id="D3-anatomy-exception", commit=11, kind="contract",
    path="contracts/anatomy/lord-zyvrax.json",
    anchor='''      "id": "four-digit-paw",
      "what": "Ring is absent from the rig, the mesh and this contract.",
      "why": "Lord Zyvrax is a cosmic feline, not a human. Differing from a human hand is a design decision, not a defect, and no gate may treat it as one.",
      "approved_by": "Gary Barrios",
      "utc": "2026-09-01T00:00:00Z"''',
    replacement='''      "id": "four-digit-paw",
      "status": "SUPERSEDED",
      "what": "Ring is absent from the rig, the mesh and this contract.",
      "why": "Lord Zyvrax is a cosmic feline, not a human. Differing from a human hand is a design decision, not a defect, and no gate may treat it as one.",
      "approved_by": "Gary Barrios",
      "utc": "2026-09-01T00:00:00Z",
      "superseded_by": "chronicle requirement:zyvrax-digit-count-five, seq 433, 2026-09-08, REQUIREMENT_SET by Gary Barrios",
      "superseded_why": "the exception was a real approval of a real design decision and is RETAINED, not deleted. It is superseded because the same owner made a later decision, and because docs/LB-PC1-PC-RETOPOLOGY.md records that four was itself an amendment from five to match what one generation could produce -- a concession, withdrawn."''',
    why="`test_exception_record_still_names_the_absent_ring` asserts "
        "this record exists and says 'Ring is absent'. Retaining the "
        "text and adding a supersession is what keeps that assertion "
        "meaningful while making it historical.",
    breaks_if_applied="nothing structurally; the test still passes "
                      "because the original keys are untouched. F1 "
                      "re-scopes the test to assert the SUPERSESSION.",
    breaks_if_not_applied="a live, unqualified owner approval says Ring "
                          "is absent while another live owner ruling "
                          "says it is required -- two records "
                          "contradicting with nothing marking which is "
                          "current.",
    blocked_on=NEEDS_GARY,
    depends_on=("C1-anatomy-digits",),
)

D4 = Change(
    step=22, id="D4-unity-setup", commit=10, kind="config",
    path="config/lb-unity1-avatar-setup.json",
    anchor='''    "four_digit_rule": "four digits is the APPROVED character. The Ring slots stay empty; do not invent a fifth finger to fill them.",''',
    replacement='''    "five_digit_rule": "five digits is the APPROVED character as of 2026-09-08 (chronicle requirement:zyvrax-digit-count-five, seq 433). The six Ring slots are FILLED by the rebuilt hand. Until that hand exists they stay empty and this file must not claim otherwise: `finger_mapping` carries a MEASURED length_mm per digit and a Ring row may not be interpolated from its neighbours, exactly as poses.fist_tables_for refuses to interpolate a Ring fist row.",''',
    why="`empty_slots` -> [], `bone_count` 59 -> 65, `bones_present` "
        "gains the six Ring bone names, and `finger_mapping` gains a "
        "Ring row per side. `test_contract_manifest_and_unity_setup_"
        "agree_on_digits` reads `four_digit_rule` by that exact key "
        "and asserts 'four digits' is in it, so the rename is part of "
        "the same commit as F1.",
    breaks_if_applied="the `finger_mapping` Ring row needs a "
                      "`length_mm`. There is no mesh, so there is no "
                      "measurement, and inventing one is a fabricated "
                      "number wearing the same type as four measured "
                      "ones. Apply the slot-list half only when the "
                      "rig exists; the length half only when the hand "
                      "is measured.",
    breaks_if_not_applied="the Unity setup keeps declaring six empty "
                          "Ring slots and a 59-bone rig, so a "
                          "five-digit import is scored against a "
                          "four-digit expectation.",
    blocked_on=NEEDS_MEASUREMENT,
    depends_on=("C1-anatomy-digits",),
)


# ---------------------------------------------------------------------
# PHASE E -- the shared product-spec schema. NOT on the critical path,
# and widening it early would weaken Kairo and Gumbo.
# ---------------------------------------------------------------------

E1 = Change(
    step=23, id="E1-product-spec-schema", commit=12, kind="schema",
    path="schema/af-avatar-product-spec-1.schema.json",
    anchor='''      "description": "THE FACTORY INVARIANT, restated where a product spec can be checked against it. Four digits per hand: one opposable thumb plus exactly three fingers, never a fifth, Ring always empty.",
      "properties": {
        "digit_count": {"const": 4},
        "digits": {"const": ["Thumb", "Index", "Middle", "Little"]},''',
    replacement='''      "description": "THE FACTORY INVARIANT, restated where a product spec can be checked against it. Four digits per hand -- one opposable thumb plus exactly three fingers, never a fifth, Ring always empty -- for every avatar EXCEPT the ones an owner has ruled otherwise. The exception is expressed as an `allOf` / `if avatar_id` branch below rather than by widening these consts, because an enum of [4, 5] would stop enforcing anything for Kairo and Gumbo, whose product specs cite this schema as their guarantee.",
      "properties": {
        "digit_count": {"type": "integer", "enum": [4, 5]},
        "digits": {"type": "array", "items": {"type": "string"}},''',
    why="NOT REQUIRED FOR ZYVRAX TODAY, and the brief's list overstates "
        "this one. Measured: the only instances of this schema are "
        "specs/kairo/product.json and specs/gumbo-gator/product.json. "
        "THERE IS NO ZYVRAX PRODUCT SPEC, so the const-4 constraint does "
        "not gate him at all. Defer until one is authored, and then "
        "pair this loosening with the `allOf` branch that pins 4 for "
        "everyone else -- the replacement above is HALF the edit and "
        "must never land alone.",
    breaks_if_applied="ALONE it is a pure weakening: Kairo's and "
                      "Gumbo's product specs would validate at five "
                      "digits with a Ring list. That is tuning the "
                      "instrument. The `allOf` branch is mandatory in "
                      "the same commit.",
    breaks_if_not_applied="nothing, until Zyvrax gets a product spec. "
                          "Measured 2026-09-08: he has none.",
    blocked_on="a Zyvrax product spec existing, which it does not",
    depends_on=("C2-hands-contract",),
)


# ---------------------------------------------------------------------
# PHASE F -- the tests. F1 is the one the brief asks for by name.
# ---------------------------------------------------------------------

F1 = Change(
    step=24, id="F1-four-digit-invariant-per-avatar", commit=5, kind="test",
    path="tests/unit/motion/test_four_digit_invariant.py",
    anchor='''FACTORY_DIGITS = ("Thumb", "Index", "Middle", "Little")''',
    replacement='''FACTORY_DIGITS = ("Thumb", "Index", "Middle", "Little")

#: WHOSE four digits. Every assertion in this module loaded
#: `lord-zyvrax`, while Kairo and Gumbo cited this file BY PATH in
#: their own anatomy contracts as the enforcement of THEIR four-digit
#: count -- so their cited enforcement never read their contracts at
#: all. Gary ruled five for Zyvrax on 2026-09-08 (chronicle seq 433),
#: which is what forced the distinction to be made rather than merely
#: noticed.
FOUR_DIGIT_AVATARS = ("kairo", "gumbo-gator")
FIVE_DIGIT_AVATARS = {"lord-zyvrax": ("Thumb", "Index", "Middle",
                                      "Ring", "Little")}''',
    why="every assertion in this module loads lord-zyvrax. VERIFIED, "
        "not asserted: the strings 'kairo' and 'gumbo-gator' do not "
        "occur in the file. The re-scope parameterises the contract "
        "assertions over all three avatars and keeps the "
        "builder/authoring-table assertions pinned to the FROZEN v2 "
        "CORE (V2_CORE_DIGITS), which stays four.",
    breaks_if_applied="nothing on its own -- it is an addition. The "
                      "body edits that follow it are what change "
                      "behaviour, and they must land in the SAME "
                      "COMMIT as C0+C1. MEASURED against a control: a "
                      "contracts-only edit breaks SEVEN tests across "
                      "THREE modules -- three in "
                      "test_avatar_digit_isolation.py, three in "
                      "test_four_digit_invariant.py and one in "
                      "test_motion_contracts.py. Only the "
                      "test_four_digit_invariant.py three are fixed by "
                      "editing this file; the isolation module's three "
                      "are fixed by C0 landing beside C1, and the "
                      "motion_contracts one needs its own re-scope. "
                      "Full list in docs/r14/evidence/"
                      "zh5-five-digit-downstream/"
                      "zh5_break_measurement.json.",
    breaks_if_not_applied="C0+C1 cannot land: the required test suite "
                          "goes red and the lane cannot report "
                          "DELIVERED.",
    depends_on=("A1-v2-core-digits",),
)

F2 = Change(
    step=25, id="F2-v2-core-freeze-test", commit=5, kind="test",
    path="tests/unit/motion/test_four_digit_invariant.py",
    anchor='''def test_builder_v2_skeleton_must_not_assume_a_fifth_digit():
    path = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
            / "skeleton2.py")
    fingers = _assigned_string_tuple(path, "FINGERS")
    assert fingers == FACTORY_DIGITS
    assert "Ring" not in fingers''',
    replacement='''def test_builder_v2_skeleton_must_not_assume_a_fifth_digit():
    """THE FROZEN v2 CORE, which is not any character's hand.

    `FINGERS` builds BONE_NAMES_V2, BONE_PARENTS_V2 and
    UNWEIGHTED_BONES_M1A -- the 48-bone `vrchat-humanoid-v2` set every
    avatar's v2 body is built from. It used to be bound by a
    module-scope assert to `DIGITS_BY_AVATAR[DEFAULT_AVATAR]` with
    DEFAULT_AVATAR = "lord-zyvrax", so raising ONE character to five
    digits would have made the shared core 54 bones. This test now
    pins the CORE, and `V2_CORE_DIGITS` is the name that says so.
    """
    path = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
            / "skeleton2.py")
    fingers = _assigned_string_tuple(path, "FINGERS")
    core = _assigned_string_tuple(path, "V2_CORE_DIGITS")
    assert fingers == FACTORY_DIGITS
    assert core == FACTORY_DIGITS
    assert "Ring" not in fingers
    # And the per-avatar table is NOT the core's vocabulary.
    from builder.v2 import skeleton2 as sk
    assert sk.DIGITS_BY_AVATAR["lord-zyvrax"] == FIVE_DIGIT_AVATARS[
        "lord-zyvrax"]
    for avatar_id in FOUR_DIGIT_AVATARS:
        assert sk.DIGITS_BY_AVATAR[avatar_id] == FACTORY_DIGITS''',
    why="the 48-bone freeze needs a test that says WHOSE four digits it "
        "is pinning, or the next reader repeats the coupling.",
    breaks_if_applied="requires A1 (V2_CORE_DIGITS must exist) and C0 "
                      "(the five-tuple) in the same commit.",
    breaks_if_not_applied="the freeze test keeps reading `FINGERS` "
                          "without recording that it is the core "
                          "rather than a character, which is the "
                          "ambiguity that produced the coupling.",
    depends_on=("A1-v2-core-digits", "C0-zyvrax-literal",
                "F1-four-digit-invariant-per-avatar"),
)


F3 = Change(
    step=26, id="F3-motion-contracts-digit-test", commit=5, kind="test",
    path="tests/unit/motion/test_motion_contracts.py",
    anchor='''def test_zyvrax_declares_four_digits_and_no_fifth_is_invented():
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    assert anatomy.digits() == ("Thumb", "Index", "Middle", "Little")
    assert "Ring" not in anatomy.digits()
    assert len(anatomy.digit_bones("Left")) == 12
    assert not any("Ring" in bone
                   for bone in anatomy.digit_bones())''',
    replacement='''def test_zyvrax_declares_five_digits_and_kairo_and_gumbo_stay_four():
    """FIVE for this avatar by Gary's ruling of 2026-09-08 (chronicle
    seq 433), and four for everyone else -- read from each avatar's own
    contract rather than from one restated constant.
    """
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    assert anatomy.digits() == ("Thumb", "Index", "Middle", "Ring",
                                "Little")
    assert len(anatomy.digit_bones("Left")) == 15
    assert sum("Ring" in bone for bone in anatomy.digit_bones()) == 6

    for avatar_id in ("kairo", "gumbo-gator"):
        other = contracts.load_anatomy(REPO_ROOT, avatar_id)
        assert other.digits() == ("Thumb", "Index", "Middle",
                                  "Little"), avatar_id
        assert "Ring" not in other.digits(), avatar_id
        assert len(other.digit_bones("Left")) == 12, avatar_id''',
    why="MEASURED, and my change list missed it until the scratch run "
        "found it: this test is outside "
        "`test_four_digit_invariant.py` and outside "
        "`test_avatar_digit_isolation.py`, and it fails on a "
        "contracts-only edit. It is also the cheapest place to hold "
        "Kairo and Gumbo at four beside the exception, because it "
        "already has `load_anatomy` in scope.",
    breaks_if_applied="`digit_bones('Left')` returns 12 today and 15 "
                      "after C1, so the count must move with the "
                      "contract; applied early it fails immediately.",
    breaks_if_not_applied="the commit-5 tree is red on a test nobody "
                          "predicted, which is how a carefully "
                          "sequenced change lands and still cannot be "
                          "pushed.",
    depends_on=("C1-anatomy-digits",),
)

F4 = Change(
    step=27, id="F4-unmapped-slot-cite-tests", commit=10, kind="test",
    path="tests/unit/motion/test_motion_contracts.py",
    anchor='''    resolved = anatomy.unmapped_slots(REPO_ROOT)
    manifest = json.loads(
        (REPO_ROOT / "manifests" / "lord-zyvrax.json")
        .read_text(encoding="utf-8"))
    assert list(resolved) == manifest["rig"]["unmapped_bones"]
    assert len(resolved) == 6''',
    replacement='''    resolved = anatomy.unmapped_slots(REPO_ROOT)
    manifest = json.loads(
        (REPO_ROOT / "manifests" / "lord-zyvrax.json")
        .read_text(encoding="utf-8"))
    assert list(resolved) == manifest["rig"]["unmapped_bones"]
    # ZERO once the rebuilt rig fills the six Ring slots. The CITATION
    # is what this test is really about and it does not change: the
    # contract carries the reason, the manifest carries the list, and
    # `unmapped_slots()` refuses on a length mismatch -- which is
    # exactly what makes the count and the manifest one commit.
    assert len(resolved) == 0''',
    why="the two motion_contracts tests the Phase-D measurement "
        "surfaced. They are the mechanism that binds D1 and D2 into "
        "one commit, so they move when D1 moves and not before.",
    breaks_if_applied="immediately, if applied before D1: the manifest "
                      "still lists six and the assertion reads zero. "
                      "It is in commit 10 for that reason.",
    breaks_if_not_applied="commit 10 lands red on two tests that are "
                          "correct about the OLD rig, and the "
                          "`test_a_slot_that_quietly_appears_is_a_"
                          "refusal` fixture keeps synthesising a "
                          "one-slot drift against an expected_count "
                          "that is no longer 6.",
    blocked_on=NEEDS_RIG,
    depends_on=("D1-manifest-human-bones", "D2-anatomy-unmapped-count"),
)


PROPOSALS: tuple[Change, ...] = (
    A1, A2, A3, B1, B2, B3, B4, B5,
    C0, C1, C2, C3, C4, C5, C6, C7, C8, C9,
    D1, D2, D3, D4, E1, F1, F2, F3, F4,
)


# =====================================================================
# Verification -- every claim above, re-checked against the tree
# =====================================================================

def verify_anchors(repo_root) -> list:
    """Each anchor must occur EXACTLY ONCE in its file.

    Zero means the change list describes a repository that does not
    exist. Two or more means a hunk that would apply to the wrong
    place, which is worse than not applying at all.
    """
    root = Path(repo_root)
    rows = []
    for change in PROPOSALS:
        path = root / change.path
        row = {"id": change.id, "path": change.path, "step": change.step}
        if not path.is_file():
            row.update(occurrences=None, ok=False, why="file not found")
            rows.append(row)
            continue
        text = path.read_text(encoding="utf-8")
        found = text.count(change.anchor)
        row.update(
            occurrences=found,
            ok=(found == 1),
            first_line=(text[:text.find(change.anchor)].count("\n") + 1
                        if found else None),
        )
        rows.append(row)
    return rows


def verify_order() -> dict:
    """No step, and no COMMIT, may precede what it depends on.

    Two properties, and the second is the one that matters:

      * step order -- a dependant never appears above its dependency in
        the list a human reads;
      * COMMIT order -- a dependency must land in the SAME commit or an
        EARLIER one. Same-commit is how atomicity is expressed here, so
        `digits_for`'s symmetric divergence check (which has no green
        intermediate state in either direction) is a commit number
        rather than a pair of cross-references that can disagree.
    """
    by_id = {c.id: c for c in PROPOSALS}
    violations = []
    commit_violations = []
    unknown = []
    for change in PROPOSALS:
        for dep in change.depends_on:
            if dep not in by_id:
                unknown.append({"id": change.id, "missing": dep})
                continue
            if by_id[dep].step >= change.step:
                violations.append({
                    "id": change.id, "step": change.step,
                    "depends_on": dep, "dep_step": by_id[dep].step})
            if by_id[dep].commit > change.commit:
                commit_violations.append({
                    "id": change.id, "commit": change.commit,
                    "depends_on": dep, "dep_commit": by_id[dep].commit})
    steps = [c.step for c in PROPOSALS]
    unassigned = [c.id for c in PROPOSALS if c.commit <= 0]
    commits = {}
    for change in PROPOSALS:
        commits.setdefault(change.commit, []).append(change.id)
    ok = (not violations and not commit_violations and not unknown
          and not unassigned and len(set(steps)) == len(steps)
          and steps == sorted(steps))
    return {
        "n_changes": len(PROPOSALS),
        "steps_are_unique": len(set(steps)) == len(steps),
        "steps_are_ascending": steps == sorted(steps),
        "dependency_violations": violations,
        "commit_violations": commit_violations,
        "unknown_ids": unknown,
        "changes_with_no_commit": unassigned,
        "commit_plan": {str(k): v for k, v in sorted(commits.items())},
        "n_commits": len(commits),
        "ok": ok,
    }


# ---------------------------------------------------------------------
# The measurement the brief asks for: where does Ring get dropped?
# ---------------------------------------------------------------------

#: Names that, when bound at module scope to a tuple/list of strings,
#: are a digit vocabulary. Kept explicit: a heuristic that matched any
#: tuple of capitalised words would sweep in bone lists and joint
#: lists, and a census that counts the wrong things is the defect this
#: repository has already paid for twice.
_DIGIT_VOCAB = {"Thumb", "Index", "Middle", "Little", "Ring",
                "thumb", "index", "middle", "little", "ring"}


#: THIS FILE. Excluded by path, because a census that counts its own
#: tables is the defect this repository has already paid for twice --
#: `blend_writer_census` matched the comment that forbade the thing,
#: and `frontier._live_workers` found the shell that had merely typed
#: the query. `FIVE` and `FOUR` at the top of this module are digit
#: vocabularies by any honest test, and counting them would inflate
#: the finding by exactly the tool reporting it.
_SELF = "tools/af/zh5_digit_downstream.py"


def _classify(values) -> str:
    lowered = {v.lower() for v in values}
    if lowered == {"thumb", "index", "middle", "little"}:
        return "full_hand"
    if lowered == {"index", "middle", "little"}:
        return "fingers_only"
    if lowered == {"thumb", "index", "middle", "ring", "little"}:
        return "full_hand_five"
    if lowered == {"index", "middle", "ring", "little"}:
        return "fingers_only_five"
    return "subset_or_pair"


def digit_tables(repo_root, roots=("blender_scripts", "factory", "tools")):
    """Every module-scope literal that IS a digit list.

    Found by AST assignment walk, not by grep: a comment forbidding
    Ring contains the word Ring, and a census that reads comments
    counts the wrong thing.

    A table here is a place Ring can be silently dropped. Each one
    iterates its own names, so a fifth digit is simply never visited --
    and the result LOOKS complete, because nothing is missing from a
    loop that never asked for it. That is the difference between this
    list and the three hard refusals: a refusal SAYS no, and these just
    quietly measure four things and report four things.
    """
    root = Path(repo_root)
    rows = []
    for base in roots:
        for path in sorted((root / base).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if rel == _SELF:
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (OSError, SyntaxError):
                continue
            for node in tree.body:
                if not isinstance(node, ast.Assign):
                    continue
                if not isinstance(node.value, (ast.Tuple, ast.List)):
                    continue
                values = [e.value for e in node.value.elts
                          if isinstance(e, ast.Constant)
                          and isinstance(e.value, str)]
                if len(values) != len(node.value.elts) or not values:
                    continue
                if not set(values) <= _DIGIT_VOCAB:
                    continue
                for target in node.targets:
                    if not isinstance(target, ast.Name):
                        continue
                    rows.append({
                        "path": rel,
                        "line": node.lineno,
                        "name": target.id,
                        "value": values,
                        "kind": _classify(values),
                        "has_ring": any(v.lower() == "ring"
                                        for v in values),
                        "n": len(values),
                    })
    return rows


def ring_survival(repo_root) -> dict:
    """Per consumer: does Ring reach the Unity humanoid mapping?

    Measured off the tree, step by step along the real chain, so the
    answer is a set of readings rather than an argument.
    """
    root = Path(repo_root)
    out = {}

    # 1. The landmark contract the brief points at.
    lm_path = (root / "blender_scripts" / "builder" / "v2" / "data"
               / "production_base" / "landmarks.json")
    lm = json.loads(lm_path.read_text(encoding="utf-8"))
    sets = lm["sets"]
    ring_sets = sorted(k for k in sets if k.split("_")[0] == "ring")
    out["production_base_landmarks"] = {
        "path": lm_path.relative_to(root).as_posix(),
        "asset": lm.get("asset"),
        "n_sets": len(sets),
        "ring_sets": ring_sets,
        "ring_survives": bool(ring_sets),
        "where": "PRESENT. Four joints x two sides = 8 sets.",
    }

    # 2. ... but WHOSE body is it? Measured, not asserted.
    weights_path = (root / "blender_scripts" / "builder" / "v2" / "data"
                    / "production_base" / "weights.json")
    manifest = json.loads(
        (root / "manifests" / "lord-zyvrax.json").read_text(
            encoding="utf-8"))
    zyvrax_bones = {r["bone"] for r in manifest["rig"]["human_bones"]}
    # `weights` is a LIST, one dict per vertex, group -> weight. An
    # earlier version of this probe guessed at a top-level `groups`
    # key, found nothing, and reported "0 shared names" -- a strong
    # finding assembled entirely out of a failed read. It now refuses
    # rather than reporting a zero it cannot stand behind.
    if not weights_path.is_file():
        out["whose_body_is_it"] = {
            "measured": False,
            "why": f"{weights_path} is absent in this checkout",
        }
        return _finish_ring_survival(out, root, manifest)
    wt = json.loads(weights_path.read_text(encoding="utf-8"))
    rows = wt.get("weights")
    if not isinstance(rows, list) or not rows or not isinstance(
            rows[0], dict):
        out["whose_body_is_it"] = {
            "measured": False,
            "why": "weights.json is not the expected list-of-dicts "
                   f"shape; got {type(rows).__name__}",
        }
        return _finish_ring_survival(out, root, manifest)
    base_groups: set = set()
    ring_pattern = re.compile(r"(?<![A-Za-z])[Rr]ing(?![a-z])"
                              r"|(?<=[a-z])Ring(?![a-z])")
    ring_vertices = 0
    for row in rows:
        base_groups |= set(row)
        if any(ring_pattern.search(g) and value
               for g, value in row.items()):
            ring_vertices += 1
    ring_groups = sorted(g for g in base_groups if ring_pattern.search(g))
    out["whose_body_is_it"] = {
        "measured": True,
        "production_base_declares_skeleton": wt.get("skeleton"),
        "production_base_vertices": len(rows),
        "production_base_group_count": len(base_groups),
        "production_base_ring_groups": ring_groups,
        "vertices_with_nonzero_ring_weight": ring_vertices,
        "zyvrax_bone_count": len(zyvrax_bones),
        "names_shared_with_zyvrax": sorted(base_groups & zyvrax_bones),
        "n_shared": len(base_groups & zyvrax_bones),
        "finding": "the ring_* landmark sets and the six Ring vertex "
                   "groups belong to the PROCEDURAL production_base "
                   "body, NOT to Lord Zyvrax. The two rigs use "
                   "different naming conventions (`Ring1.L` vs "
                   "`LeftRingProximal`) and share only the centreline "
                   "bones. So the Ring data the brief points at is "
                   "not Zyvrax's Ring data, and cannot become it.",
        "and_the_groups_are_orphans": "weights.json declares skeleton "
                                      "`vrchat-humanoid-v2`, which "
                                      "builds 48 bones and defines NO "
                                      "Ring bone. The six Ring groups "
                                      "are orphan weights in their own "
                                      "declared skeleton.",
    }
    return _finish_ring_survival(out, root, manifest)


def _finish_ring_survival(out: dict, root: Path, manifest: dict) -> dict:
    """Steps 3-8 of the chain. Split out only to keep one function readable."""

    # 3. The v2 bone set: is a Ring bone ever minted?
    sys.path.insert(0, str(root / "blender_scripts"))
    try:
        from builder.v2 import skeleton2 as sk  # noqa: PLC0415
        core = [b for b in sk.BONE_NAMES_V2 if "Ring" in b]
        out["v2_bone_set"] = {
            "module": "blender_scripts/builder/v2/skeleton2.py",
            "n_bones": len(sk.BONE_NAMES_V2),
            "FINGERS": list(sk.FINGERS),
            "DEFAULT_AVATAR": sk.DEFAULT_AVATAR,
            "ring_bones": core,
            "ring_survives": bool(core),
            "where": "DROPPED. BONE_NAMES_V2 is built by iterating "
                     "FINGERS, and FINGERS is bound by a module-scope "
                     "assert to DIGITS_BY_AVATAR[DEFAULT_AVATAR].",
        }
        out["v2_bone_set"]["digits_by_avatar"] = {
            k: list(v) for k, v in sk.DIGITS_BY_AVATAR.items()}
    except Exception as exc:                     # pragma: no cover
        out["v2_bone_set"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 4. The fit: which digit list does the PRODUCTION path iterate?
    fit_src = (root / "blender_scripts" / "builder" / "v2"
               / "skeleton_fit.py").read_text(encoding="utf-8")
    out["v2_skeleton_fit"] = {
        "module": "blender_scripts/builder/v2/skeleton_fit.py",
        "digit_by_bone_has_ring": '"Ring": "ring"' in fit_src,
        "fit_iterates": "FINGERS" if "for bone_prefix in FINGERS" in fit_src
                        else "unknown",
        "fit_skeleton_takes_avatar_id": "def fit_skeleton(base: dict, "
                                        "landmarks: dict, version"
                                        in fit_src,
        "ring_survives": False,
        "where": "DROPPED. `digit_by_bone_for(avatar_id)` is per-avatar, "
                 "but `fit_skeleton()` takes no avatar_id and iterates "
                 "the module-level FINGERS. The lookup table already "
                 "carries a Ring row that nothing can reach.",
    }

    # 5. Zyvrax's own rig builder.
    lb_src = (root / "blender_scripts" / "authoring" / "lb_rig"
              / "skeleton.py").read_text(encoding="utf-8")
    out["zyvrax_rig_builder"] = {
        "module": "blender_scripts/authoring/lb_rig/skeleton.py",
        "FINGER_SLOTS": list(_literal_tuple(lb_src, "FINGER_SLOTS")),
        "ring_survives": False,
        "where": "DROPPED at the name table. And FINGER_SLOTS is "
                 "REFERENCED NOWHERE ELSE IN THE REPOSITORY except the "
                 "invariant test that reads it by AST -- so pinning it "
                 "pins a constant no builder consults.",
    }

    # 6. The Unity manifest.
    finger_rows = [r["human"] for r in manifest["rig"]["human_bones"]
                   if any(t in r["human"] for t in
                          ("Thumb", "Index", "Middle", "Little", "Ring"))]
    out["unity_manifest"] = {
        "path": "manifests/lord-zyvrax.json",
        "n_human_bones": len(manifest["rig"]["human_bones"]),
        "n_finger_rows": len(finger_rows),
        "ring_rows": [r for r in finger_rows if "Ring" in r],
        "unmapped_bones": list(manifest["rig"]["unmapped_bones"]),
        "ring_survives": False,
        "where": "DROPPED, and DOCUMENTED as dropped. This is the only "
                 "consumer that records the loss instead of just not "
                 "producing it: the six Ring slots are listed under "
                 "`unmapped_bones`, which is what Unity reads as "
                 "'intentionally empty'.",
    }

    # 7. The Unity setup config.
    setup = json.loads((root / "config" / "lb-unity1-avatar-setup.json")
                       .read_text(encoding="utf-8"))
    out["unity_setup"] = {
        "path": "config/lb-unity1-avatar-setup.json",
        "bone_count": setup["humanoid"]["bone_count"],
        "empty_slots": list(setup["humanoid"]["empty_slots"]),
        "finger_slots": {
            side: [r["slot"] for r in rows]
            for side, rows in setup["humanoid"]["finger_mapping"].items()},
        "finger_mapping_carries_measurements": all(
            "length_mm" in r
            for rows in setup["humanoid"]["finger_mapping"].values()
            for r in rows),
        "ring_survives": False,
        "where": "DROPPED. And a Ring row here needs a MEASURED "
                 "length_mm, so this one cannot be repaired by a "
                 "contract edit at all.",
    }

    # 8. The pose tables -- the refusal that is already correct.
    poses_src = (root / "blender_scripts" / "builder" / "v2"
                 / "poses.py").read_text(encoding="utf-8")
    out["fist_poses"] = {
        "module": "blender_scripts/builder/v2/poses.py",
        "refuses_five_digit": "PoseMeasurementMissing" in poses_src,
        "ring_survives": False,
        "where": "REFUSED BY DESIGN, which is the correct behaviour "
                 "and must not be changed. Every fist row was fitted "
                 "by measurement on the m1a-r6 body; a Ring row "
                 "interpolated from its neighbours would be a "
                 "fabricated measurement in the pose the hand is "
                 "JUDGED in.",
    }
    return out


def _literal_tuple(source: str, name: str):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(
                node.value, (ast.Tuple, ast.List)):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return tuple(e.value for e in node.value.elts
                                 if isinstance(e, ast.Constant))
    return ()


def four_digit_avatars_still_hold(repo_root) -> dict:
    """Kairo and Gumbo, read from THEIR OWN contracts.

    They cite `tests/unit/motion/test_four_digit_invariant.py` BY PATH
    as the enforcement of their four-digit count, and that module loads
    `lord-zyvrax` in every assertion. Measured here rather than
    believed.
    """
    root = Path(repo_root)
    invariant = (root / "tests" / "unit" / "motion"
                 / "test_four_digit_invariant.py").read_text(
        encoding="utf-8")
    rows = {}
    for avatar_id in FOUR_DIGIT_AVATARS + ("lord-zyvrax",):
        anatomy = json.loads(
            (root / "contracts" / "anatomy" / f"{avatar_id}.json")
            .read_text(encoding="utf-8"))
        text = json.dumps(anatomy)
        rows[avatar_id] = {
            "digits": [d["name"] for d in anatomy["hands"]["digits"]],
            "expected_unmapped": anatomy["unmapped_slots"]
                                        ["expected_count"],
            "cites_the_invariant_module": (
                "test_four_digit_invariant.py" in text),
            "named_in_the_invariant_module": avatar_id in invariant,
        }
    return {
        "avatars": rows,
        "invariant_module_loads": sorted(set(
            re.findall(r'load_anatomy\(REPO_ROOT, "([a-z0-9-]+)"\)',
                       invariant))),
        "finding": "kairo and gumbo-gator cite the module by path and "
                   "are NAMED NOWHERE IN IT. Every `load_anatomy` call "
                   "in it passes 'lord-zyvrax'.",
    }


# ---------------------------------------------------------------------
# "What breaks if applied" -- measured in a scratch tree, never here
# ---------------------------------------------------------------------

def _scratch_copy(repo_root, dest, paths):
    """Copy only the files the probes need. Never writes to repo_root."""
    root = Path(repo_root)
    for rel in paths:
        src = root / rel
        if not src.exists():
            continue
        out = Path(dest) / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)


def measure_the_break(repo_root) -> dict:
    """Apply the CONTRACT-ONLY edit into a scratch tree and see.

    The naive route -- "just change the contracts" -- is what the
    change list exists to argue against, so it is measured rather than
    predicted. Nothing here touches the live tree: the contracts are
    copied to a temp dir, edited there, and the real refusals are
    called against that copy.
    """
    # ABSOLUTE, because the skeleton2 probe runs with cwd set to the
    # scratch tree. A relative root silently resolved against that
    # scratch dir and the probe reported ModuleNotFoundError -- a
    # measurement failure that looked like a finding.
    root = Path(repo_root).resolve()
    results = {}
    with tempfile.TemporaryDirectory(prefix="zh5-") as tmp:
        tmp = Path(tmp)
        _scratch_copy(root, tmp, [
            "contracts/anatomy/lord-zyvrax.json",
            "contracts/anatomy/kairo.json",
            "contracts/anatomy/gumbo-gator.json",
            "contracts/hands/lord-zyvrax.json",
            "contracts/avatar-parity/lord-zyvrax.json",
        ])
        # -- the edit: five digits, in the anatomy and hands contracts.
        anat_path = tmp / "contracts/anatomy/lord-zyvrax.json"
        anat = json.loads(anat_path.read_text(encoding="utf-8"))
        digits = anat["hands"]["digits"]
        ring = json.loads(json.dumps(
            next(d for d in digits if d["name"] == "Middle")))
        ring["name"] = "Ring"
        digits.insert([d["name"] for d in digits].index("Little"), ring)
        anat_path.write_text(json.dumps(anat, indent=2) + "\n",
                             encoding="utf-8", newline="\n")

        hands_path = tmp / "contracts/hands/lord-zyvrax.json"
        hands = json.loads(hands_path.read_text(encoding="utf-8"))
        hands["digit_count"] = 5
        hring = json.loads(json.dumps(
            next(d for d in hands["digits"] if d["name"] == "Middle")))
        hring["name"] = "Ring"
        hands["digits"].insert(
            [d["name"] for d in hands["digits"]].index("Little"), hring)
        hands["unity_humanoid"]["expected_unmapped_ring_slots"] = 0
        hands_path.write_text(json.dumps(hands, indent=2) + "\n",
                              encoding="utf-8", newline="\n")

        parity_path = tmp / "contracts/avatar-parity/lord-zyvrax.json"
        parity = json.loads(parity_path.read_text(encoding="utf-8"))
        parity["hands"]["digit_count"] = 5
        parity_path.write_text(json.dumps(parity, indent=2) + "\n",
                               encoding="utf-8", newline="\n")

        # -- refusal 1: skeleton2.digits_for, in a SUBPROCESS with
        #    AF_V2_CONTRACTS_ROOT pointed at the scratch tree, because
        #    the contract root is resolved at import.
        script = (
            "import json, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from builder.v2 import skeleton2 as sk\n"
            "out = {}\n"
            "for a in ('lord-zyvrax', 'kairo', 'gumbo-gator'):\n"
            "    try:\n"
            "        out[a] = {'digits': list(sk.digits_for(a))}\n"
            "    except Exception as exc:\n"
            "        out[a] = {'refused': type(exc).__name__,\n"
            "                  'message': str(exc)}\n"
            "out['audit'] = {k: v['status'] for k, v in\n"
            "                sk.verify_every_avatar().items()}\n"
            "print(json.dumps(out))\n"
        )
        env = dict(os.environ, AF_V2_CONTRACTS_ROOT=str(tmp))
        done = subprocess.run(
            [sys.executable, "-c", script,
             str(root / "blender_scripts")],
            capture_output=True, text=True, env=env, cwd=str(tmp))
        results["skeleton2_digits_for"] = {
            "returncode": done.returncode,
            "stdout": (json.loads(done.stdout.strip().splitlines()[-1])
                       if done.returncode == 0 and done.stdout.strip()
                       else None),
            "stderr_tail": done.stderr.strip()[-400:],
        }

        # -- refusal 2: the hand contract validator.
        sys.path.insert(0, str(root))
        try:
            from factory.motion import hand as hand_mod  # noqa: PLC0415
            try:
                hand_mod.load_contract(hands_path)
                results["motion_hand_validate"] = {"refused": False}
            except Exception as exc:
                results["motion_hand_validate"] = {
                    "refused": True,
                    "error": type(exc).__name__,
                    "problems": list(getattr(exc, "problems", []))
                    or [str(exc)],
                }
        except Exception as exc:                 # pragma: no cover
            results["motion_hand_validate"] = {
                "error": f"{type(exc).__name__}: {exc}"}

        # -- refusal 3: the avatar-parity shape check.
        try:
            from factory.avatar import semantics as sem  # noqa: PLC0415
            try:
                sem.load_contract("lord-zyvrax", tmp, path=parity_path)
                results["parity_load_contract"] = {"refused": False}
            except Exception as exc:
                results["parity_load_contract"] = {
                    "refused": True,
                    "error": type(exc).__name__,
                    "problems": list(getattr(exc, "problems", []))
                    or [str(exc)],
                }
        except Exception as exc:                 # pragma: no cover
            results["parity_load_contract"] = {
                "error": f"{type(exc).__name__}: {exc}"}
    return results


#: What the invariant module actually reads, so a scratch tree can be
#: built that is small enough to copy and complete enough to run.
_SCRATCH_TREES = ("contracts", "manifests", "config", "schema",
                  "tests")
_SCRATCH_FILES = ("docs/w2/HAND-SPECIFICATION.md", "pyproject.toml",
                  "pytest.ini", "setup.cfg", "tox.ini")

#: The suite the scratch runs measure. NOT the whole of
#: `tests/unit/motion`: that is 3,238 tests and 10 minutes per run, and
#: three runs of it would put half an hour inside a unit test. This is
#: every module that reads an avatar's digit contract, the parity
#: contract, the Unity manifest or the limb reference package -- 260
#: tests in 4 seconds, which is a measurement that can be re-run.
_MEASURED_MODULES = (
    "tests/unit/motion/test_four_digit_invariant.py",
    "tests/unit/motion/test_avatar_digit_isolation.py",
    "tests/unit/motion/test_thumb_contract.py",
    "tests/unit/motion/test_zyvrax_archetype.py",
    "tests/unit/motion/test_motion_contracts.py",
    "tests/unit/motion/test_unity_parity.py",
    "tests/unit/motion/test_parity_links.py",
    "tests/unit/limbref",
)

#: WHAT THE SCRATCH TREE DOES NOT CARRY, and therefore which control
#: failures are the copy's fault rather than a finding. `docs/`,
#: `unity/` and `builds/` are omitted: the first two are large and
#: irrelevant to a digit contract, and `builds/` is gitignored and
#: largely invisible from a worktree anyway.
#:
#: Naming them is the difference between a control with known limits
#: and a control that is quietly wrong. Any control failure OUTSIDE
#: these modules is a real problem with the measurement and the tool
#: says so rather than absorbing it.
_SCRATCH_OMITS = {
    "tests/unit/limbref/test_sourcelock.py":
        "reads the tracked reference rasters under docs/r14/, which "
        "the scratch tree does not copy",
    "tests/unit/motion/test_unity_parity.py":
        "reads the Unity probe sources under unity/, which the scratch "
        "tree does not copy and which this lane may not touch",
}


def _build_scratch_repo(repo_root, dest, *, five_digit: bool,
                        with_unity: bool = False) -> Path:
    """A runnable miniature of the repo, optionally made five-digit.

    Only .py files are taken from `blender_scripts/`: the invariant
    module reads source with `ast.parse`, and the 13 MB of
    `builder/v2/data` is not read by any of its assertions.
    """
    root = Path(repo_root).resolve()
    dest = Path(dest)
    for tree in _SCRATCH_TREES:
        shutil.copytree(root / tree, dest / tree, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(
                            "__pycache__", "*.pyc"))
    for rel in _SCRATCH_FILES:
        src = root / rel
        if src.is_file():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / rel)
    # This module's own tests import `zh5_digit_downstream` and measure
    # the LIVE tree, so running them inside a scratch copy would have
    # them measure the scratch instead -- a test asserting the base
    # premise, run against a tree with the premise deliberately broken.
    scratch_self = dest / "tests/unit/motion/test_zh5_digit_downstream.py"
    if scratch_self.is_file():
        scratch_self.unlink()
    # `tests/conftest.py` puts `tools/af/` on sys.path and imports
    # `evidencebarrier` and `evidenceseal` by basename, so a scratch
    # tree without them fails at CONFTEST IMPORT -- pytest exit code 4,
    # a usage error, with zero tests collected and no failure to read.
    # That is a measurement returning nothing while looking like a run.
    for base, pattern in (("blender_scripts", "*.py"),
                          ("tools/af", "*.py")):
        for src in (root / base).rglob(pattern):
            out = dest / src.relative_to(root)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
    if five_digit:
        _make_five_digit(dest)
    if with_unity:
        _make_unity_five_digit(dest)
    return dest


def _make_unity_five_digit(dest: Path) -> None:
    """Phase D as well: the manifest and the Unity setup map Ring.

    Separated from `_make_five_digit` because Phase D is blocked on a
    rig that does not exist, and the point of running it is to show
    what it costs -- not to suggest it can be applied now.
    """
    manifest_path = dest / "manifests/lord-zyvrax.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest["rig"]["human_bones"]
    index = max(i for i, r in enumerate(rows)
                if r["human"] == "LeftMiddleDistal")
    for offset, slot in enumerate(RING_SLOTS[:3]):
        rows.insert(index + 1 + offset, {"human": slot, "bone": slot})
    index = max(i for i, r in enumerate(rows)
                if r["human"] == "RightMiddleDistal")
    for offset, slot in enumerate(RING_SLOTS[3:]):
        rows.insert(index + 1 + offset, {"human": slot, "bone": slot})
    manifest["rig"]["unmapped_bones"] = []
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n",
                             encoding="utf-8", newline="\n")

    anat_path = dest / "contracts/anatomy/lord-zyvrax.json"
    anat = json.loads(anat_path.read_text(encoding="utf-8"))
    anat["unmapped_slots"]["expected_count"] = 0
    anat_path.write_text(json.dumps(anat, indent=2) + "\n",
                         encoding="utf-8", newline="\n")

    setup_path = dest / "config/lb-unity1-avatar-setup.json"
    setup = json.loads(setup_path.read_text(encoding="utf-8"))
    setup["humanoid"]["empty_slots"] = []
    setup["humanoid"]["bone_count"] = 65
    setup["humanoid"]["bones_present"] = sorted(
        set(setup["humanoid"]["bones_present"]) | set(RING_SLOTS))
    for side, rows_ in setup["humanoid"]["finger_mapping"].items():
        position = [r["slot"] for r in rows_].index("Little")
        # length_mm is DELIBERATELY ABSENT. There is no mesh, so there
        # is no measurement, and a plausible number here would be a
        # fabrication wearing the same type as four measured ones.
        rows_.insert(position, {"slot": "Ring"})
    setup_path.write_text(json.dumps(setup, indent=2) + "\n",
                          encoding="utf-8", newline="\n")


def _make_five_digit(dest: Path) -> None:
    """The NAIVE edit: contracts only, exactly as the brief's list reads.

    This is the thing being measured. It deliberately does NOT apply
    Phase A or Phase B, because the question is what a
    contracts-only change actually costs.
    """
    anat_path = dest / "contracts/anatomy/lord-zyvrax.json"
    anat = json.loads(anat_path.read_text(encoding="utf-8"))
    digits = anat["hands"]["digits"]
    ring = json.loads(json.dumps(
        next(d for d in digits if d["name"] == "Middle")))
    ring["name"] = "Ring"
    digits.insert([d["name"] for d in digits].index("Little"), ring)
    anat_path.write_text(json.dumps(anat, indent=2) + "\n",
                         encoding="utf-8", newline="\n")

    hands_path = dest / "contracts/hands/lord-zyvrax.json"
    hands = json.loads(hands_path.read_text(encoding="utf-8"))
    hands["digit_count"] = 5
    hring = json.loads(json.dumps(
        next(d for d in hands["digits"] if d["name"] == "Middle")))
    hring["name"] = "Ring"
    hands["digits"].insert(
        [d["name"] for d in hands["digits"]].index("Little"), hring)
    hands["unity_humanoid"]["expected_unmapped_ring_slots"] = 0
    hands_path.write_text(json.dumps(hands, indent=2) + "\n",
                          encoding="utf-8", newline="\n")

    parity_path = dest / "contracts/avatar-parity/lord-zyvrax.json"
    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    parity["hands"]["digit_count"] = 5
    parity_path.write_text(json.dumps(parity, indent=2) + "\n",
                           encoding="utf-8", newline="\n")


def _run_measured_suite(repo_root, scratch) -> dict:
    """pytest, per test, over `_MEASURED_MODULES` in one scratch tree."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(repo_root).resolve()), env.get("PYTHONPATH", "")])
    # NOT `-q -v`: they cancel, verbosity lands back at normal, and the
    # per-test lines this parses are never printed. The run still exits
    # 0 or 1, so an empty outcome map reads as "nothing regressed" --
    # a green answer from a measurement that collected nothing.
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
         "--no-header", "--tb=no", "-rA", "-v", "-m", "not blender",
         "--continue-on-collection-errors", *_MEASURED_MODULES],
        capture_output=True, text=True, cwd=str(scratch), env=env)
    outcomes = {}
    for line in done.stdout.splitlines():
        match = re.search(
            r"(tests[\\/][^\s:]+\.py)::(\S+?)\s+(PASSED|FAILED"
            r"|ERROR|SKIPPED)", line)
        if match:
            key = (match.group(1).replace("\\", "/") + "::"
                   + match.group(2))
            outcomes[key] = match.group(3)
    if not outcomes:
        raise RuntimeError(
            f"collected NO per-test outcomes from pytest in {scratch}; "
            f"rc={done.returncode}. Refusing to report an empty "
            f"regression set as 'nothing regressed'.\n"
            f"{done.stdout[-1500:]}\n{done.stderr[-800:]}")
    return {"returncode": done.returncode, "outcomes": outcomes,
            "n": len(outcomes), "tail": done.stdout.strip()[-600:]}


def invariant_tests_that_fail(repo_root) -> dict:
    """Which tests a contracts-only five-digit edit actually breaks.

    RUN, not reasoned about, and run THREE TIMES. Without the control,
    a failure caused by the scratch COPY would be attributed to the
    edit -- which is the whole class of mistake this repository keeps
    paying for.
    """
    root = Path(repo_root).resolve()
    with tempfile.TemporaryDirectory(prefix="zh5-control-") as a, \
            tempfile.TemporaryDirectory(prefix="zh5-five-") as b, \
            tempfile.TemporaryDirectory(prefix="zh5-unity-") as c:
        control = _run_measured_suite(
            root, _build_scratch_repo(root, a, five_digit=False))
        five = _run_measured_suite(
            root, _build_scratch_repo(root, b, five_digit=True))
        unity = _run_measured_suite(
            root, _build_scratch_repo(root, c, five_digit=True,
                                      with_unity=True))

    def _regressed(after):
        return [n for n in sorted(control["outcomes"])
                if control["outcomes"].get(n) == "PASSED"
                and after["outcomes"].get(n) != "PASSED"]

    contracts_only = _regressed(five)
    plus_unity = _regressed(unity)

    control_failures = sorted(
        name for name, outcome in control["outcomes"].items()
        if outcome in ("FAILED", "ERROR"))
    unexplained = [name for name in control_failures
                   if name.split("::")[0] not in _SCRATCH_OMITS]
    return {
        "modules": list(_MEASURED_MODULES),
        "method": "THREE pytest runs in scratch copies of the tree. "
                  "The control is unmodified; scenario 2 applies the "
                  "CONTRACTS-ONLY edit; scenario 3 adds Phase D (the "
                  "manifest, the anatomy unmapped count and the Unity "
                  "setup). Without the control, a failure caused by "
                  "the copy would be attributed to the edit.",
        "control": control,
        "five_digit_contracts_only": five,
        "five_digit_plus_unity_mapping": unity,
        # NOT "is the control green". It is not, and requiring that
        # would push the measurement towards a smaller, less useful
        # suite. What must hold is that every control failure is
        # ACCOUNTED FOR by something the scratch tree deliberately does
        # not carry -- and that the regression sets are computed
        # against the control, so those failures cannot be attributed
        # to the edit.
        "scratch_omits": _SCRATCH_OMITS,
        "control_failures": control_failures,
        "control_failures_unexplained": unexplained,
        "control_is_accounted_for": not unexplained,
        "n_collected": len(control["outcomes"]),
        "regressed_contracts_only": contracts_only,
        "n_regressed_contracts_only": len(contracts_only),
        "regressed_plus_unity_mapping": plus_unity,
        "n_regressed_plus_unity_mapping": len(plus_unity),
        "attributable_to_phase_d": [n for n in plus_unity
                                    if n not in contracts_only],
        "why_it_matters": "the contracts-only set must be re-scoped in "
                          "the SAME COMMIT as the contract edit, or "
                          "the required suite goes red and no lane can "
                          "report DELIVERED. The Phase-D-only set "
                          "cannot be re-scoped yet at all: those tests "
                          "describe a mapping that is blocked on a rig "
                          "which does not exist.",
    }


# =====================================================================
# CLI
# =====================================================================

def build_evidence(repo_root) -> dict:
    root = Path(repo_root)
    anchors = verify_anchors(root)
    tables = digit_tables(root)
    return {
        "schema": SCHEMA,
        "base_sha": BASE_SHA,
        "repo_root": str(root),
        "anchors": {
            "rows": anchors,
            "all_resolve_exactly_once": all(r["ok"] for r in anchors),
            "n": len(anchors),
        },
        "order": verify_order(),
        "changes": [c.as_row() for c in PROPOSALS],
        "ring_survival": ring_survival(root),
        "four_digit_avatars": four_digit_avatars_still_hold(root),
        "digit_tables": {
            "rows": tables,
            "n": len(tables),
            "excludes": _SELF,
            "by_kind": {
                kind: sum(1 for r in tables if r["kind"] == kind)
                for kind in sorted({r["kind"] for r in tables})},
            "n_needing_a_ring_entry": sum(
                1 for r in tables
                if r["kind"] in ("full_hand", "fingers_only")),
            "pinned_by_the_invariant_module": [
                r["path"] + "::" + r["name"] for r in tables
                if (r["path"], r["name"]) in {
                    ("blender_scripts/authoring/lb_correct/common.py",
                     "DIGITS"),
                    ("blender_scripts/authoring/lb_quest/"
                     "q10_hand_forensics.py", "DIGITS"),
                    ("blender_scripts/authoring/lb_quest/common.py",
                     "PROTECT_DIGITS"),
                    ("blender_scripts/authoring/lb_rig/skeleton.py",
                     "FINGER_SLOTS"),
                    ("blender_scripts/builder/v2/skeleton2.py",
                     "FINGERS"),
                    ("blender_scripts/builder/v2/weights3.py",
                     "_DIGITS"),
                    ("blender_scripts/builder/v2/tpose_calibration.py",
                     "_FINGERS"),
                }],
            "why": "each is a place a fifth digit is silently not "
                   "visited. A loop over its own four names cannot "
                   "report a missing fifth, so the result looks "
                   "complete. `full_hand` and `fingers_only` both need "
                   "a Ring entry -- a fingers list that omits the "
                   "thumb on purpose still has to gain Ring.",
        },
        "measured_break": measure_the_break(root),
        "invariant_tests": invariant_tests_that_fail(root),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--out", default=None,
                        help="directory to write evidence JSON into")
    args = parser.parse_args(argv)

    evidence = build_evidence(args.repo_root)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "zh5_change_list.json").write_text(
            json.dumps({k: evidence[k] for k in
                        ("schema", "base_sha", "anchors", "order",
                         "changes")}, indent=2) + "\n",
            encoding="utf-8", newline="\n")
        (out / "zh5_ring_survival.json").write_text(
            json.dumps({k: evidence[k] for k in
                        ("schema", "base_sha", "ring_survival",
                         "digit_tables", "four_digit_avatars")},
                       indent=2) + "\n",
            encoding="utf-8", newline="\n")
        (out / "zh5_break_measurement.json").write_text(
            json.dumps({k: evidence[k] for k in
                        ("schema", "base_sha", "measured_break",
                         "invariant_tests")}, indent=2) + "\n",
            encoding="utf-8", newline="\n")

    ok = (evidence["anchors"]["all_resolve_exactly_once"]
          and evidence["order"]["ok"])
    print(json.dumps({
        "anchors_ok": evidence["anchors"]["all_resolve_exactly_once"],
        "anchors_failing": [r["id"] for r in evidence["anchors"]["rows"]
                            if not r["ok"]],
        "order_ok": evidence["order"]["ok"],
        "n_changes": len(PROPOSALS),
        "digit_tables": evidence["digit_tables"]["n"],
        "digit_tables_needing_ring":
            evidence["digit_tables"]["n_needing_a_ring_entry"],
    }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
