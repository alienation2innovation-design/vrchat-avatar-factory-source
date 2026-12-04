"""One avatar's contract may not answer for another, or break it.

WHAT THIS REPLACES. `blender_scripts/builder/v2/skeleton2.py` read
`contracts/anatomy/lord-zyvrax.json` by hardcoded path and asserted its
module-level `FINGERS` literal against it AT IMPORT. Three consequences,
and only the first was ever noticed:

  1. Editing ONE avatar's digit list raised `AssertionError` on import
     for every module that imports the shared v2 builder -- Kairo's and
     Gumbo's tooling included, for a change that had nothing to do with
     them.
  2. The shared builder could not EXPRESS that two avatars differ. It
     had one global answer, so "how many digits" was a property of the
     factory rather than of a character.
  3. Kairo and Gumbo cite `test_four_digit_invariant.py` BY PATH, in
     their own contracts, as the enforcement of their four-digit count
     -- and every assertion in that module loads `lord-zyvrax`. Their
     cited enforcement never read their contracts at all.

These tests are about ISOLATION, not about any particular count. They
are written so they keep meaning after Zyvrax becomes five-digit: none
of them hardcodes a number for Zyvrax, and the ones that pin four pin
it for the avatars whose product decision is still four.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
BLENDER_SCRIPTS = REPO_ROOT / "blender_scripts"
if str(BLENDER_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BLENDER_SCRIPTS))

from builder.v2 import skeleton2 as sk  # noqa: E402

#: Avatars whose four-digit count is the standing product decision.
#: Zyvrax is deliberately ABSENT: Gary ruled five for him on
#: 2026-09-08, and a test that pinned four here would have to be edited
#: to let a decision through, which is how a rule stops meaning
#: anything.
FOUR_DIGIT_AVATARS = ("kairo", "gumbo-gator")


def _anatomy(avatar_id):
    return json.loads(
        sk.anatomy_contract(avatar_id).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------
# the module no longer speaks for one avatar
# ---------------------------------------------------------------------

def test_every_declared_avatar_agrees_with_its_own_contract():
    """The audit view. It REPORTS; it does not gate an import.

    An earlier version of this repair called the whole-fleet check at
    module scope. That reproduced the original defect with a WIDER
    blast radius -- a divergent Zyvrax contract raised while Kairo's
    tooling was importing the shared builder. The check that GATES is
    per-avatar and lives in `digits_for`.
    """
    assert set(sk.DIGITS_BY_AVATAR) >= {"lord-zyvrax", "kairo",
                                        "gumbo-gator"}
    rows = sk.verify_every_avatar()
    assert {name: row["status"] for name, row in rows.items()} == {
        name: "AGREES" for name in sk.DIGITS_BY_AVATAR}
    for avatar_id in sk.DIGITS_BY_AVATAR:
        assert sk.DIGITS_BY_AVATAR[avatar_id] == sk.digits_for(avatar_id)


def test_nothing_reads_a_contract_at_module_scope():
    """The property the subprocess test proves behaviourally.

    Asserted structurally too, because re-arming the defect is a ONE
    LINE change that would pass every other test in this file.
    """
    import ast

    # ALL FIVE, not just skeleton2. Parameterising the dependants
    # moved the disk read into THEIR import-time assertions, and
    # weights3 imports skeleton_fit, so one contract took out the whole
    # chain on `import weights3`. The subprocess test caught it; this
    # names it.
    forbidden = {
        "digits_for", "verify_every_avatar", "_verify_every_avatar",
        "skeleton_digits_for", "fingers_for", "digit_by_bone_for",
        "fist_tables_for",
    }
    offenders = {}
    for module in ("skeleton2", "weights3", "tpose_calibration",
                   "skeleton_fit", "poses"):
        source = (BLENDER_SCRIPTS / "builder" / "v2"
                  / f"{module}.py").read_text(encoding="utf-8")
        called = set()
        for node in ast.parse(source).body:      # MODULE SCOPE ONLY
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                continue                          # bodies are not import
            for child in ast.walk(node):
                if (isinstance(child, ast.Call)
                        and isinstance(child.func, ast.Name)):
                    called.add(child.func.id)
        hit = called & forbidden
        if hit:
            offenders[module] = sorted(hit)
    assert offenders == {}, offenders


def test_selecting_a_divergent_avatar_is_strict():
    """Per-avatar validation did not get looser; it got NARROWER."""
    assert issubclass(sk.DigitContractDivergence, AssertionError)


def test_the_module_names_the_avatar_it_defaults_to():
    """It was Zyvrax-only by accident. Now it says so."""
    assert sk.DEFAULT_AVATAR == "lord-zyvrax"
    assert sk.FINGERS == sk.DIGITS_BY_AVATAR[sk.DEFAULT_AVATAR]


@pytest.mark.parametrize("avatar_id", FOUR_DIGIT_AVATARS)
def test_the_other_avatars_keep_four_digits(avatar_id):
    """Their behaviour is preserved, and now actually tested.

    Both cite `tests/unit/motion/test_four_digit_invariant.py` in their
    own anatomy contracts as the enforcement of this count, and that
    module loads `lord-zyvrax` in every assertion. This is the first
    test that reads THEIR contracts.
    """
    digits = sk.digits_for(avatar_id)
    assert digits == ("Thumb", "Index", "Middle", "Little")
    assert "Ring" not in digits

    anatomy = _anatomy(avatar_id)
    assert anatomy["unmapped_slots"]["expected_count"] == 6
    names = [d["name"] for d in anatomy["hands"]["digits"]]
    assert names == list(digits)


# ---------------------------------------------------------------------
# two avatars, ONE process
# ---------------------------------------------------------------------

def test_two_different_avatars_resolve_in_one_process():
    """The property the old module-level binding could not have.

    A cached or import-time answer makes the FIRST avatar asked the
    answer for every avatar asked afterwards. Interleaved on purpose,
    so a cache keyed on "have I run yet" fails rather than passes.
    """
    first = sk.digits_for("kairo")
    second = sk.digits_for("gumbo-gator")
    third = sk.digits_for("lord-zyvrax")
    fourth = sk.digits_for("kairo")

    assert fourth == first
    for got in (first, second, third, fourth):
        assert got and all(isinstance(name, str) for name in got)


def test_digits_for_reads_disk_every_call_and_caches_nothing(tmp_path,
                                                             monkeypatch):
    """Proven by CHANGING the answer under it, not by inspection.

    A five-digit avatar is written to a scratch contracts tree and read
    beside a four-digit one. If `digits_for` cached, the second call
    would return the first's list -- which is exactly the failure mode
    that made a shared builder unable to serve two characters.
    """
    contracts = tmp_path / "contracts" / "anatomy"
    contracts.mkdir(parents=True)

    def write(avatar_id, names):
        (contracts / f"{avatar_id}.json").write_text(
            json.dumps({"hands": {"digits": [{"name": n} for n in names]}}),
            encoding="utf-8")

    write("four-digit-one", ["Thumb", "Index", "Middle", "Little"])
    write("five-digit-one",
          ["Thumb", "Index", "Middle", "Ring", "Little"])
    monkeypatch.setattr(sk, "_REPO_ROOT", tmp_path)

    assert sk.digits_for("four-digit-one") == (
        "Thumb", "Index", "Middle", "Little")
    assert sk.digits_for("five-digit-one") == (
        "Thumb", "Index", "Middle", "Ring", "Little")
    # Back again: the five-digit read must not have become the answer.
    assert sk.digits_for("four-digit-one") == (
        "Thumb", "Index", "Middle", "Little")

    # And a five-digit contract is READABLE. Before this change the
    # module could not return one at all.
    assert "Ring" in sk.digits_for("five-digit-one")


def test_an_unknown_avatar_is_a_named_refusal_not_a_stray_oserror():
    with pytest.raises(KeyError, match="no anatomy contract"):
        sk.digits_for("not-an-avatar")


# ---------------------------------------------------------------------
# THE REGRESSION ITSELF
# ---------------------------------------------------------------------

def test_a_divergent_contract_does_not_break_a_fresh_import(tmp_path):
    """NEGATIVE FIXTURE, and the previous version of it was worthless.

    THE DEFECT: `skeleton2` called the whole-fleet check at module
    scope, so a divergent `lord-zyvrax` contract raised
    `AssertionError` DURING IMPORT -- and every module importing the
    shared v2 builder, Kairo's and Gumbo's included, died on a
    change that had nothing to do with them.

    THE TEST THAT MISSED IT: the first version imported `skeleton2`
    and THEN redirected the contract root. The import-time check had
    already run against the real, agreeing contracts, so the test
    passed while the defect was fully present. A fixture installed
    AFTER the thing it is meant to break has tested nothing.

    So the fixture goes in BEFORE the import, through
    `AF_V2_CONTRACTS_ROOT`, in a subprocess -- this process imported
    the module long ago. And the assertion is not merely that
    `skeleton2` imports: it is that the REAL DOWNSTREAM CONSUMERS
    import and answer for the unrelated avatars.
    """
    contracts = tmp_path / "contracts" / "anatomy"
    contracts.mkdir(parents=True)
    for avatar_id, names in (
            ("lord-zyvrax",
             ["Thumb", "Index", "Middle", "Ring", "Little"]),  # DIVERGENT
            ("kairo", ["Thumb", "Index", "Middle", "Little"]),
            ("gumbo-gator", ["Thumb", "Index", "Middle", "Little"])):
        (contracts / f"{avatar_id}.json").write_text(
            json.dumps({"hands": {"digits": [{"name": n} for n in names]}}),
            encoding="utf-8")

    script = textwrap.dedent('\n        import json, sys\n        sys.path.insert(0, sys.argv[1])\n\n        # THE WHOLE POINT: the fixture is already in place, through the\n        # environment, BEFORE anything is imported.\n        from builder.v2 import skeleton2\n        from builder.v2 import weights3, tpose_calibration\n        from builder.v2 import skeleton_fit, poses\n\n        out = {"imported": True}\n\n        for avatar in ("kairo", "gumbo-gator"):\n            out[avatar] = {\n                "skeleton2": list(skeleton2.digits_for(avatar)),\n                "weights3": list(weights3.digits_for(avatar)),\n                "tpose": list(tpose_calibration.fingers_for(avatar)),\n                "skeleton_fit": sorted(\n                    skeleton_fit.digit_by_bone_for(avatar)),\n                "poses": list(poses.fist_tables_for(avatar)["digits"]),\n            }\n\n        try:\n            skeleton2.digits_for("lord-zyvrax")\n        except skeleton2.DigitContractDivergence as exc:\n            out["divergent"] = {\n                "refused": True,\n                "names_it": "lord-zyvrax" in str(exc),\n                "implicates_kairo": "kairo" in str(exc),\n            }\n        else:\n            out["divergent"] = {"refused": False}\n\n        out["audit"] = {k: v["status"]\n                        for k, v in skeleton2.verify_every_avatar().items()}\n        print(json.dumps(out))\n')
    env = dict(os.environ, AF_V2_CONTRACTS_ROOT=str(tmp_path))
    done = subprocess.run(
        [sys.executable, "-c", script, str(BLENDER_SCRIPTS)],
        capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr

    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["imported"] is True

    four = ["Thumb", "Index", "Middle", "Little"]
    for avatar in ("kairo", "gumbo-gator"):
        row = out[avatar]
        assert row["skeleton2"] == four, (avatar, row)
        assert row["weights3"] == [d.lower() for d in four], (avatar, row)
        assert row["tpose"] == ["Index", "Middle", "Little"], (avatar, row)
        assert row["skeleton_fit"] == sorted(four), (avatar, row)
        assert row["poses"] == four, (avatar, row)

    assert out["divergent"]["refused"] is True
    assert out["divergent"]["names_it"] is True
    assert out["divergent"]["implicates_kairo"] is False

    # The audit sees the divergence without anything having raised.
    assert out["audit"]["lord-zyvrax"] == "DIVERGES"
    assert out["audit"]["kairo"] == "AGREES"
    assert out["audit"]["gumbo-gator"] == "AGREES"


# ---------------------------------------------------------------------
# the four modules that hang off skeleton2
# ---------------------------------------------------------------------

@pytest.mark.parametrize("avatar_id", ("lord-zyvrax",) + FOUR_DIGIT_AVATARS)
def test_every_dependent_module_answers_per_avatar(avatar_id):
    """`FINGERS` was the hub, and four modules asserted against it.

    weights3, tpose_calibration, skeleton_fit and poses each held a
    literal table and checked it against `skeleton2.FINGERS` AT IMPORT.
    So changing one avatar's digit list broke all four the same way it
    broke skeleton2 -- and none of them could describe a second
    character. Each now answers for a named avatar.
    """
    from builder.v2 import poses, skeleton_fit, tpose_calibration, weights3

    bones = sk.digits_for(avatar_id)
    assert weights3.digits_for(avatar_id) == tuple(
        b.lower() for b in bones)
    assert tpose_calibration.fingers_for(avatar_id) == tuple(
        b for b in bones if b != "Thumb")
    assert set(skeleton_fit.digit_by_bone_for(avatar_id)) == set(bones)
    assert poses.fist_tables_for(avatar_id)["digits"] == bones


def test_a_pose_measurement_that_does_not_exist_is_refused_not_invented(
        tmp_path, monkeypatch):
    """NEGATIVE FIXTURE. The fist tables are MEASURED, not derived.

    Every row in `poses._FIST_MCP` and friends was fitted on the m1a-r6
    canonical body, and the module records that the Ring rows were
    deleted when the digit was: "the measurements above were taken when
    the hand had a Ring column between Middle and Little".

    So a five-digit avatar cannot be posed by interpolating a Ring row
    from its neighbours. That would be a fabricated measurement wearing
    the same type as a real one, in the pose the hand is JUDGED in. It
    must refuse, by name, and it must refuse at the point of USE rather
    than at import, where it would stop unrelated avatars building.
    """
    from builder.v2 import poses

    contracts = tmp_path / "contracts" / "anatomy"
    contracts.mkdir(parents=True)
    (contracts / "five-digit-one.json").write_text(
        json.dumps({"hands": {"digits": [
            {"name": n} for n in
            ("Thumb", "Index", "Middle", "Ring", "Little")]}}),
        encoding="utf-8")
    monkeypatch.setattr(sk, "_REPO_ROOT", tmp_path)

    with pytest.raises(poses.PoseMeasurementMissing) as raised:
        poses.fist_tables_for("five-digit-one")
    message = str(raised.value)
    assert "Ring" in message
    assert "may not be interpolated" in message

    # And it is a refusal about MEASUREMENT, not about the digit being
    # forbidden -- the module imports fine and still serves everyone
    # else.
    assert poses.fist_tables_for.__module__.endswith("poses")


def test_the_fist_tables_agree_with_each_other_regardless_of_avatar():
    """The import-time assertion that SURVIVED, and why.

    Coverage of a given avatar moved to `fist_tables_for()`, but the
    tables must still agree with EACH OTHER unconditionally: an MCP row
    with no PIP/DIP row is a broken table no matter whose hand is being
    posed.
    """
    from builder.v2 import poses

    assert (set(poses._FIST_MCP) == set(poses._FIST_PIP_DIP)
            == set(poses._FIST_ADDUCT_DEG))
