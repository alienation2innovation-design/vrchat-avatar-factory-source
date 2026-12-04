"""Lord Zyvrax's archetype override: it requires the thumb, and it
costs Kairo and Gumbo nothing.

GARY RULED THE ARCHETYPE (docs/r14/ZYVRAX-RULINGS-BUILD-MODE.md §4):
Lord Zyvrax is a FOUR-DIGIT HUMANOID HAND -- one functional opposable
thumb plus three fingers -- `thumb_opposition` is REQUIRED, and the
shared paw-4 waiver must not suppress it. The smallest override that
delivers that is ONE LINE: `contracts/anatomy/lord-zyvrax.json`'s
`motion_archetype` moves from `vrchat-humanoid-paw-4` to the existing
`vrchat-humanoid-hand-4`. No new archetype is minted, and this file
asserts that no new archetype ever is.

WHY THESE TESTS BUILD THEIR OWN TREES INSTEAD OF READING THE LIVE ONE.

The load-bearing edit lives in `contracts/anatomy/`, which lane
z10-archetype-override does not own; the Lead applies it. A test that
asserted the live binding would therefore have to be RED before the
Lead's edit and GREEN after -- and a test that must itself be rewritten
to land a fix is a test that gets rewritten to land anything.

So every claim here is DIFFERENTIAL. Each fixture copies the real
contracts into `tmp_path` twice and forces Zyvrax's archetype each way,
then compares the two trees. The claims are true of the migration
rather than of a moment in it, so this file is green before the Lead's
edit and green after it, and it never had to be touched in between.

THE HALF THAT MATTERS IS THE SECOND ONE. "Zyvrax now requires
thumb_opposition" is the easy half and it is one assertion. "Kairo and
Gumbo are unchanged" is the half a reviewer skips, so it is proved the
expensive way: their contract bindings, their canonical-JSON digests
and their full gate verdicts are computed in BOTH trees and compared
field for field, rather than asserted against a pinned constant that
would rot the first time somebody legitimately edits Kairo.

Pure host-side. No Blender.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from factory.motion import contracts as contracts_mod
from factory.motion.hand import lint_humanoid_thumb_waiver

REPO = Path(__file__).resolve().parents[3]

RULED_ARCHETYPE = "vrchat-humanoid-hand-4"
WAIVED_ARCHETYPE = "vrchat-humanoid-paw-4"

ZYVRAX = "lord-zyvrax"
#: The two characters the override must not touch. Both already bind
#: the ruled archetype; neither has ever consumed the paw.
BYSTANDERS = ("kairo", "gumbo-gator")

#: The gate the whole ruling is about.
GATE = "thumb_opposition"

#: `factory/motion/gates.py` builds `thumb_opposition` as `ge` 30.0
#: degrees out of the digit plane. These drive the gate across its
#: threshold so the suite proves it DISCRIMINATES rather than proving
#: it is merely present -- a gate stuck at FAIL and a gate stuck at
#: PASS both look like a working gate from one sample.
OPPOSITION_SAMPLES = (
    (None, "UNMEASURED"),   # no fact at all
    (0.0, "FAIL"),          # what every Zyvrax generation has measured
    (29.9, "FAIL"),         # just under
    (30.0, "PASS"),         # exactly the limit
    (35.0, "PASS"),         # a working thumb
)

#: Read by the retraction test. `contracts/hands/lord-zyvrax.json`
#: quotes these; this file checks the quote against the source.
SHELL_EVIDENCE = (REPO / "docs" / "r14" / "evidence" / "z-blender-1"
                  / "p1_shell_current.json")


def _load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _facts(degrees):
    """The fact bundle `thumb_opposition` reads, or an empty one."""
    if degrees is None:
        return {}
    return {"hands": {"thumb_opposition_deg": degrees}}


def _build_tree(root: Path, archetype: str) -> Path:
    """A real contract tree with Zyvrax's archetype forced one way.

    Everything except that one field is copied byte for byte from the
    repository, so a difference between two trees can only have come
    from the archetype.
    """
    root.mkdir(parents=True, exist_ok=True)
    for name in ("contracts", "schema", "manifests"):
        source = REPO / name
        if source.is_dir():
            shutil.copytree(source, root / name)

    anatomy = root / "contracts" / "anatomy" / f"{ZYVRAX}.json"
    data = _load(anatomy)
    data["motion_archetype"] = archetype
    anatomy.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    """Both sides of the migration, built once."""
    base = tmp_path_factory.mktemp("z10-archetype")
    return {
        WAIVED_ARCHETYPE: _build_tree(base / "waived", WAIVED_ARCHETYPE),
        RULED_ARCHETYPE: _build_tree(base / "ruled", RULED_ARCHETYPE),
    }


def _survey(root: Path, avatar_id: str) -> dict:
    """Everything about one avatar's binding that a verdict depends on.

    Deliberately includes the DIGESTS. A certificate binds itself to
    the canonical-JSON sha256 of both contracts
    (`factory/motion/contracts.py:binding`), so two surveys that agree
    here are two certificates that would agree.
    """
    anatomy, motion = contracts_mod.load_pair(root, avatar_id)
    gate_set = motion.gate_set()
    return {
        "anatomy_id": anatomy.contract_id,
        "anatomy_version": anatomy.version,
        "anatomy_kind": anatomy.kind,
        "anatomy_digest": anatomy.digest,
        "motion_id": motion.contract_id,
        "motion_version": motion.version,
        "motion_digest": motion.digest,
        "required_gates": tuple(motion.required_gates),
        "required_sweeps": tuple(motion.required_sweeps),
        "not_applicable": tuple(
            row["gate"] for row in (motion.data.get("not_applicable") or ())),
        "tolerated": tuple(
            row["gate"] for row in
            (motion.data.get("tolerated_unmeasured") or ())),
        "lint": tuple(lint_humanoid_thumb_waiver(motion.data)),
        "selected_gates": tuple(sorted(g.name for g in gate_set.gates)),
        "verdicts": {
            str(deg): gate_set.evaluate(_facts(deg)).get(GATE, {}).get("status")
            for deg, _ in OPPOSITION_SAMPLES
        },
    }


# ---------------------------------------------------------------------
# Half one -- Zyvrax REQUIRES the thumb gate under the ruling
# ---------------------------------------------------------------------

def test_the_ruled_archetype_makes_thumb_opposition_live_for_zyvrax(trees):
    """Required, selected, and argued away nowhere."""
    survey = _survey(trees[RULED_ARCHETYPE], ZYVRAX)

    assert survey["motion_id"] == RULED_ARCHETYPE
    assert GATE in survey["required_gates"]
    assert GATE in survey["selected_gates"], (
        "a gate can be named in required_gates and still not be built; "
        "this asserts the GateSet actually carries it")
    assert GATE not in survey["not_applicable"]
    assert GATE not in survey["tolerated"], (
        "tolerating the gate as unmeasured would waive it by a second "
        "route: UNMEASURED that nobody has to answer for")
    assert survey["lint"] == (), (
        "factory/motion/hand.py:lint_humanoid_thumb_waiver must accept "
        f"the archetype Zyvrax binds; it returned {survey['lint']}")


def test_zyvrax_thumb_opposition_discriminates_under_the_ruling(trees):
    """The gate answers differently to different hands.

    A gate that has never failed has never been tested, and a gate that
    can only fail certifies nothing when it passes. This drives the
    real GateSet across the 30-degree limit in both directions and
    checks that absence stays UNMEASURED rather than being promoted.
    """
    gate_set = contracts_mod.load_pair(
        trees[RULED_ARCHETYPE], ZYVRAX)[1].gate_set()

    for degrees, expected in OPPOSITION_SAMPLES:
        row = gate_set.evaluate(_facts(degrees))[GATE]
        assert row["status"] == expected, (
            f"thumb_opposition at {degrees} degrees read "
            f"{row['status']}, expected {expected}")
        if expected in ("PASS", "FAIL"):
            assert row["measured"] == degrees
            assert row["limit"] == 30.0


def test_the_paw_waiver_suppresses_a_WORKING_thumb_too(trees):
    """The waiver is not leniency. It is blindness.

    Under the paw archetype a thumb measured at a fully opposable 35
    degrees still reports NOT_APPLICABLE -- the gate cannot report
    success either. So the waiver could never have been the thing that
    proved Zyvrax's thumb works; no generation has ever scored this
    gate PASS because under paw-4 no generation could.
    """
    gate_set = contracts_mod.load_pair(
        trees[WAIVED_ARCHETYPE], ZYVRAX)[1].gate_set()

    for degrees, _ in OPPOSITION_SAMPLES:
        row = gate_set.evaluate(_facts(degrees))[GATE]
        assert row["status"] == "NOT_APPLICABLE", (
            f"under {WAIVED_ARCHETYPE} the gate answered {row['status']} "
            f"at {degrees} degrees; the waiver silences every input")
        assert "paw" in row["why"]


def test_the_override_moves_exactly_one_gate_for_zyvrax(trees):
    """The blast radius on Zyvrax himself is knowable and is one gate.

    Everything else -- the sweeps, the other 36 gates, the tolerated
    list -- is identical, so nothing was smuggled in beside the ruling.
    """
    waived = _survey(trees[WAIVED_ARCHETYPE], ZYVRAX)
    ruled = _survey(trees[RULED_ARCHETYPE], ZYVRAX)

    assert set(ruled["required_gates"]) - set(waived["required_gates"]) == {GATE}
    assert set(waived["required_gates"]) - set(ruled["required_gates"]) == set()
    assert ruled["required_sweeps"] == waived["required_sweeps"]
    assert ruled["tolerated"] == waived["tolerated"]
    assert waived["not_applicable"] == (GATE,)
    assert ruled["not_applicable"] == ()

    # The verdict flips from a silence to a visible red, and ONLY there.
    assert waived["verdicts"]["0.0"] == "NOT_APPLICABLE"
    assert ruled["verdicts"]["0.0"] == "FAIL"


def test_the_override_converts_a_silence_into_a_red_not_into_progress(trees):
    """Retiring the waiver does not give Zyvrax a working thumb.

    It must never be reported as progress on the hand. At the only
    opposition figure any Zyvrax generation has ever measured, the
    ruled archetype says FAIL -- and the certificate must refuse.
    """
    ruled = contracts_mod.load_pair(trees[RULED_ARCHETYPE], ZYVRAX)[1]
    ruled_set = ruled.gate_set()
    ruled_verdict = ruled_set.verdict(ruled_set.evaluate(_facts(0.0)))

    assert GATE in ruled_verdict["required_failed"], (
        "a failing required gate must reach the verdict's "
        "required_failed list, or the refusal never reaches the "
        "certificate")
    assert GATE not in ruled_verdict["not_applicable"]
    assert ruled_verdict["satisfied"] is False

    # Under the waiver the same measurement refuses NOTHING: the gate
    # is filed as argued-away rather than as red. That is the exact
    # substitution the ruling reverses.
    waived = contracts_mod.load_pair(trees[WAIVED_ARCHETYPE], ZYVRAX)[1]
    waived_set = waived.gate_set()
    waived_verdict = waived_set.verdict(waived_set.evaluate(_facts(0.0)))

    assert GATE not in waived_verdict["required_failed"]
    assert GATE in waived_verdict["not_applicable"]


def test_the_override_makes_the_gate_REQUIRED_not_yet_MEASURABLE(trees):
    """With no thumb facts the gate refuses as UNMEASURED, never PASS.

    This is the distinction the report must not blur.
    `factory/motion/poseproof.py:_resolve_axis` returns
    ``resolved: False`` for the ``OPPOSE`` channel UNCONDITIONALLY --
    it never reads a contract, so declaring an opposable thumb does not
    make the pinch pose drivable. Until some path supplies
    `hands.thumb_opposition_deg`, the override's effect is that the
    certificate refuses on SILENCE rather than on a red number.

    Both refuse. They are not the same statement about the avatar, and
    `gates.py` says so in as many words: "we did not look" and "it does
    not apply here" are different, and only one of them is an argument.
    """
    _, motion = contracts_mod.load_pair(trees[RULED_ARCHETYPE], ZYVRAX)
    gate_set = motion.gate_set()
    verdict = gate_set.verdict(gate_set.evaluate(_facts(None)))

    assert GATE in verdict["required_unmeasured"]
    assert GATE not in verdict["required_failed"]
    assert GATE not in verdict["tolerated_unmeasured"], (
        "an unmeasured thumb must not be excused by the tolerated list; "
        "that would waive the gate by a second route")
    assert verdict["satisfied"] is False


# ---------------------------------------------------------------------
# Half two -- THE ONE THAT MATTERS. Kairo and Gumbo do not move.
# ---------------------------------------------------------------------

@pytest.mark.parametrize("avatar_id", BYSTANDERS)
def test_the_bystanders_are_bit_identical_across_the_override(trees, avatar_id):
    """Every field a verdict depends on, compared field for field.

    Not a pinned digest -- a pin would rot the first time somebody
    legitimately edits Kairo, and it would prove constancy rather than
    INDEPENDENCE. This computes the whole binding in both trees and
    requires them equal, which stays true for as long as the claim
    does.
    """
    waived = _survey(trees[WAIVED_ARCHETYPE], avatar_id)
    ruled = _survey(trees[RULED_ARCHETYPE], avatar_id)

    differing = sorted(k for k in waived if waived[k] != ruled[k])
    assert differing == [], (
        f"the Zyvrax override moved {avatar_id}: {differing}. The "
        f"override may change exactly one character's verdict.")

    # And say out loud what they were unchanged AT.
    assert ruled["motion_id"] == RULED_ARCHETYPE
    assert GATE in ruled["required_gates"]
    assert ruled["not_applicable"] == ()
    assert ruled["lint"] == ()


@pytest.mark.parametrize("avatar_id", BYSTANDERS)
def test_the_bystanders_never_resolve_through_zyvraxs_files(trees, avatar_id):
    """Structural isolation, not just equal outputs.

    Two surveys can agree by luck. This asserts the bystanders' binding
    does not RESOLVE THROUGH either file the override touches, so there
    is no path by which a later Zyvrax edit could reach them.
    """
    anatomy, motion = contracts_mod.load_pair(trees[RULED_ARCHETYPE], avatar_id)

    resolved = {Path(anatomy.path).name, Path(motion.path).name}
    assert f"{ZYVRAX}.json" not in resolved
    assert f"{WAIVED_ARCHETYPE}.json" not in resolved
    assert motion.contract_id != WAIVED_ARCHETYPE


def test_the_bystanders_were_never_consumers_of_the_paw(trees):
    """The stated reason for keeping the waiver is measurably false.

    The waiver says it stays in force because paw-4 "is shared with
    gumbo-gator and kairo, so a removal changes three characters'
    verdicts". Neither has ever bound it. This is asserted in the
    WAIVED tree -- the pre-migration state -- because that is the state
    the claim was made about.
    """
    bound = {}
    anatomy_dir = trees[WAIVED_ARCHETYPE] / "contracts" / "anatomy"
    for path in sorted(anatomy_dir.glob("*.json")):
        data = _load(path)
        bound.setdefault(data["motion_archetype"], []).append(data["avatar_id"])

    assert bound.get(WAIVED_ARCHETYPE) == [ZYVRAX], (
        f"paw-4's consumers are {bound.get(WAIVED_ARCHETYPE)}, so its "
        f"blast radius is not three characters")
    for other in BYSTANDERS:
        assert other in bound[RULED_ARCHETYPE]


# ---------------------------------------------------------------------
# The tree must say ONE thing
# ---------------------------------------------------------------------

def test_no_per_character_archetype_was_minted():
    """An archetype is a SHARED gate list, so it is never named after
    one character.

    This lane owned a path for `contracts/motion/lord-zyvrax-hand-4.json`
    and deliberately did not write it: `vrchat-humanoid-hand-4` already
    is `vrchat-humanoid-paw-4` with this exact gate moved, Kairo and
    Gumbo already bind it, and `contracts/avatar-parity/lord-zyvrax.json`
    already names it. Forking a third gate list would have made the tree
    say a third thing and duplicated 37 gates that must then be kept in
    step by hand.

    The repository already argues this in its own voice, in
    `contracts/hands/gumbo-gator.json#/hand/why_not_a_new_archetype`: a
    new archetype is justified when the sweeps, the gates or the
    thresholds must differ. For Zyvrax none of the three do.
    """
    avatars = {p.stem for p in (REPO / "contracts" / "anatomy").glob("*.json")}
    archetypes = {p.stem for p in (REPO / "contracts" / "motion").glob("*.json")}

    collision = sorted(avatars & archetypes)
    assert collision == [], (
        f"{collision} is a motion archetype named after a character. An "
        f"archetype is a shared gate list; per-character requirements "
        f"belong in contracts/hands/<id>.json, which already exists.")

    for stem in sorted(archetypes):
        for avatar in sorted(avatars):
            assert not stem.startswith(f"{avatar}-"), (
                f"{stem} forks an archetype for {avatar}")


def test_zyvrax_binds_one_of_the_two_known_archetypes_and_never_a_third():
    """The live tree, checked for the one thing that is always wrong.

    PENDING vs WIRED are both permitted here on purpose -- the wiring
    edit is the Lead's, and this file must not need rewriting when it
    lands. What is never permitted is a third answer, which is the
    state a per-character archetype fork would have created.
    """
    anatomy = _load(REPO / "contracts" / "anatomy" / f"{ZYVRAX}.json")
    parity = _load(REPO / "contracts" / "avatar-parity" / f"{ZYVRAX}.json")

    assert parity["motion_archetype"] == RULED_ARCHETYPE, (
        "the parity contract is the file that was right all along; it "
        "must keep naming the ruled archetype")

    assert anatomy["motion_archetype"] in (WAIVED_ARCHETYPE, RULED_ARCHETYPE), (
        f"lord-zyvrax binds {anatomy['motion_archetype']!r}, which is "
        f"neither the waived archetype it is migrating from nor the "
        f"ruled archetype it is migrating to")


def test_the_ruled_archetype_can_legally_bind_zyvrax():
    """The precondition that makes the Lead's one-line edit safe.

    `load_pair` refuses a motion contract whose `applies_to` does not
    cover the anatomy's `kind`. If that refusal were live the migration
    would need a schema change; it does not.
    """
    anatomy = contracts_mod.load_anatomy(REPO, ZYVRAX)
    ruled = contracts_mod.load_motion(REPO, RULED_ARCHETYPE)

    assert anatomy.kind in ruled.data["applies_to"]
    assert ruled.applies_to(anatomy) is True


# ---------------------------------------------------------------------
# The premise the waiver rested on
# ---------------------------------------------------------------------

def test_the_waivers_premise_is_false_against_the_RAW_evidence():
    """Checked against the measurement file, not against a quote of it.

    The paw waiver's entire argument is q10's Thumb 49.34 = Little
    49.34 mm, "so the four digits lie parallel; it is a paw". Every
    other test in this repository checks that retraction against
    `contracts/hands/lord-zyvrax.json`, which is a COPY of the numbers.
    This one opens the shell survey the copy cites, so a contract that
    quoted itself wrongly would be caught.
    """
    if not SHELL_EVIDENCE.is_file():
        pytest.skip(f"{SHELL_EVIDENCE} is absent")

    shell = _load(SHELL_EVIDENCE)
    for side, block in shell["sides"].items():
        digits = block["hand"]["digits"]
        thumb = digits["Thumb"]["bone_total_mm"]
        little = digits["Little"]["bone_total_mm"]

        assert thumb > little, (
            f"{side}: the waiver needs the thumb not to be the longest "
            f"digit; it measures {thumb} against a little of {little}")
        assert round(thumb / little, 3) == 1.957
        assert thumb == max(d["bone_total_mm"] for d in digits.values()), (
            f"{side}: the thumb is the LONGEST digit, which is the "
            f"opposite of the parallel-paw premise")


def test_the_hands_contract_quote_matches_the_raw_evidence():
    """The copy and the source agree.

    `contracts/hands/lord-zyvrax.json` carries the measured lengths so
    that other tests can read them without opening the survey. A copy
    nobody compares is the drift this whole contract layer exists to
    refuse.
    """
    if not SHELL_EVIDENCE.is_file():
        pytest.skip(f"{SHELL_EVIDENCE} is absent")

    shell = _load(SHELL_EVIDENCE)
    left = shell["sides"]["Left"]["hand"]["digits"]
    hands = _load(REPO / "contracts" / "hands" / f"{ZYVRAX}.json")
    targets = hands["anatomy_targets"]

    assert targets["thumb_measured_mm"]["three_bone_total_mm"] == \
        left["Thumb"]["bone_total_mm"]
    for name, quoted in targets["preserve"]["finger_lengths_mm"].items():
        assert quoted == left[name]["bone_total_mm"], (
            f"the hands contract quotes {name} at {quoted}; the survey "
            f"measures {left[name]['bone_total_mm']}")
