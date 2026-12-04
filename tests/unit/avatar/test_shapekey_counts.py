"""The reconciled Zyvrax shape-key ledger, and the guard that keeps it honest.

WHY THIS EXISTS. `docs/r14/ZYVRAX-PLATFORM-MATRIX.md` §4 recorded the
shape-key counts as UNRESOLVED and said the tree contradicted itself:
61 vs 62 on the body, 36 vs 20 on the mouth. It does not contradict
itself on the body. The tree uses **two conventions for one
measurement**, and both are correct once named:

  BLOCKS  `len(key_blocks)`      -- what Blender holds, Basis INCLUDED
  DELTAS  `len(key_blocks[1:])`  -- what an FBX/Unity consumer sees,
                                    Basis EXCLUDED, because in FBX the
                                    Basis *is* the base mesh

That is not a reading of the prose; it is a slice in the source.
`lb_unity/u0_export.py:105` and `lb_quest/q4_export.py:54` both collect
`key_blocks[1:]`, while `lb_quest/q0_probe.py:66`, `q1_reduce.py:357`,
`q2_merge.py:54` and `q6_good.py:286` collect the whole `key_blocks`.
Every recorded number in every build namespace follows that split.

The mouth was a real disagreement, and the measurement settles it: the
`Beeruz_TeethLower` block names are a strict SUBSET of the
`Beeruz_Tongue` block names (the tongue adds exactly `TongueOut` and
`TongueUp`), so merging them de-duplicates to 20 blocks / 19 deltas.
The `36` in `lb_quest/common.py` is `17 + 19` -- an authoring-time
arithmetic prediction that assumed disjoint names. The merge has
contradicted it in every Quest build ever recorded.

NO BLENDER RAN FOR THIS. The name lists below are transcribed from
`q0_probe.json`, which records `[k.name for k in mesh.shape_keys.key_blocks]`
per source mesh. They are committed here because `builds/` is gitignored
and invisible from a worker worktree, so a guard that read it would be
UNMEASURED in exactly the environment that runs it.

WHAT THIS GUARD FAILS ON. A committed count drifting from the
measurement it claims to describe -- in either direction. An anchor that
no longer matches is a FAILURE, never a skip: a check wired to a name
that stopped existing looks live forever while never running.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

# --- the measurement -------------------------------------------------
#
# Transcribed from `q0_probe.json`, `meshes[*].shape_keys`. The same
# lists appear identically in 0.6.0-quest, 1.9.0-quest-final,
# 2.1.0-quest-master and 3.1.0-quest-rollback.

BODY = (
    "Basis",
    "BrowDownLeft", "BrowDownRight", "BrowInnerUpLeft", "BrowInnerUpRight",
    "CheekPuff", "EyeClosedLeft", "EyeClosedRight",
    "EyeLidFollowDownLeft", "EyeLidFollowDownRight",
    "EyeLidFollowUpLeft", "EyeLidFollowUpRight",
    "EyeSquintLeft", "EyeSquintRight", "EyeWideLeft", "EyeWideRight",
    "JawOpen", "LipBite", "LipFunnel", "LipPucker", "MouthClosed",
    "MouthFrownLeft", "MouthFrownRight", "MouthLowerDown", "MouthPress",
    "MouthSmileLeft", "MouthSmileRight", "MouthStretchLeft",
    "MouthStretchRight", "MouthUpperUp", "NoseSneerLeft", "NoseSneerRight",
    "vrc.v_sil", "vrc.v_pp", "vrc.v_ff", "vrc.v_th", "vrc.v_dd",
    "vrc.v_kk", "vrc.v_ch", "vrc.v_ss", "vrc.v_nn", "vrc.v_rr",
    "vrc.v_aa", "vrc.v_e", "vrc.v_ih", "vrc.v_oh", "vrc.v_ou",
    "Blink", "LookUp", "LookDown",
    "exp_neutral", "exp_happy", "exp_angry", "exp_sad", "exp_surprised",
    "exp_smug", "exp_pout", "exp_sleepy", "exp_stoned", "exp_deity",
    "exp_wink_left", "exp_wink_right",
)

TEETH_LOWER = (
    "Basis",
    "vrc.v_ff", "vrc.v_th", "vrc.v_dd", "vrc.v_kk", "vrc.v_ch",
    "vrc.v_ss", "vrc.v_nn", "vrc.v_rr", "vrc.v_aa", "vrc.v_e",
    "vrc.v_ih", "vrc.v_oh", "vrc.v_ou",
    "exp_surprised", "exp_sleepy", "exp_stoned", "JawOpen",
)

TONGUE = TEETH_LOWER + ("TongueOut", "TongueUp")

TEETH_UPPER: tuple[str, ...] = ()
EYE_L: tuple[str, ...] = ()
EYE_R: tuple[str, ...] = ()

#: The 15 visemes VRChat looks for, in the SDK's own order.
VISEMES = tuple(BODY[BODY.index("vrc.v_sil"):BODY.index("vrc.v_ou") + 1])


class Subject:
    """One artefact, at one stage, with the record that measured it."""

    def __init__(self, key, obj, names, record, pointer, note):
        self.key = key
        self.obj = obj
        self.names = names
        self.record = record
        self.pointer = pointer
        self.note = note

    @property
    def blocks(self) -> int:
        return len(self.names)

    @property
    def deltas(self) -> int:
        return max(len(self.names) - 1, 0)


_Q = "builds/_work/lord-beeruz/3.1.0-quest-rollback"
_U = "builds/_work/lord-beeruz/3.0.0-unity-rollback"

SUBJECTS = {
    s.key: s
    for s in (
        Subject("pc/body", "Beeruz_Body", BODY,
                _Q + "/q0_probe.json", "meshes[0].shape_keys",
                "the PC source body; the only mesh Z5 repaired"),
        Subject("pc/teeth_lower", "Beeruz_TeethLower", TEETH_LOWER,
                _Q + "/q0_probe.json", "meshes[4].shape_keys",
                "identically-named companions of the body's keys"),
        Subject("pc/tongue", "Beeruz_Tongue", TONGUE,
                _Q + "/q0_probe.json", "meshes[5].shape_keys",
                "the teeth set plus TongueOut and TongueUp"),
        Subject("pc/teeth_upper", "Beeruz_TeethUpper", TEETH_UPPER,
                _Q + "/q0_probe.json", "meshes[3].shape_keys", "no keys"),
        Subject("pc/eye_l", "LeftEye", EYE_L,
                _Q + "/q0_probe.json", "meshes[1].shape_keys", "no keys"),
        Subject("pc/eye_r", "RightEye", EYE_R,
                _Q + "/q0_probe.json", "meshes[2].shape_keys", "no keys"),
        Subject("quest-medium/body", "Zyvrax_Body", BODY,
                _Q + "/q2_merge.json", "body.shape_keys",
                "body + both eyes; the eyes contribute no keys"),
        Subject("quest-medium/mouth", "Zyvrax_Mouth", TONGUE,
                _Q + "/q2_merge.json", "mouth.shape_keys",
                "teeth upper + teeth lower + tongue, de-duplicated by name"),
        Subject("quest-good/avatar", "Zyvrax_Avatar",
                BODY + ("TongueOut", "TongueUp"),
                _Q + "/q6_good.json", "shape_key_count",
                "every mesh merged into one; body union mouth"),
    )
}

#: Blocks per subject, as recorded. Written out rather than derived, so
#: that a bad edit to the name lists above cannot quietly agree with
#: itself.
RECORDED_BLOCKS = {
    "pc/body": 62,
    "pc/teeth_lower": 18,
    "pc/tongue": 20,
    "pc/teeth_upper": 0,
    "pc/eye_l": 0,
    "pc/eye_r": 0,
    "quest-medium/body": 62,
    "quest-medium/mouth": 20,
    "quest-good/avatar": 64,
}

#: Deltas per subject, as recorded by the `key_blocks[1:]` collectors.
#: `u0_export.json` for the PC meshes, `q4_export.json` for the Quest
#: medium pair, `q8_good_export.json` for the Good single mesh.
RECORDED_DELTAS = {
    "pc/body": 61,
    "pc/teeth_lower": 17,
    "pc/tongue": 19,
    "pc/teeth_upper": 0,
    "pc/eye_l": 0,
    "pc/eye_r": 0,
    "quest-medium/body": 61,
    "quest-medium/mouth": 19,
    "quest-good/avatar": 63,
}


# --- citation guard --------------------------------------------------

class Citation:
    """A committed statement of a count, and what it is about."""

    def __init__(self, path, tokens, subject, convention, why):
        self.path = path
        self.tokens = tokens
        self.subject = subject
        self.convention = convention
        self.why = why

    @property
    def pattern(self) -> re.Pattern:
        return re.compile(r"\s+".join(re.escape(t) for t in self.tokens))

    def __repr__(self) -> str:
        return "%s :: %s" % (self.path, " ".join(self.tokens))


#: Statements that AGREE with the ledger once their convention is named.
#: Each must still be present, with its number unchanged.
AGREES = [
    # --- corrected by the Lead, moved here from KNOWN_DIVERGENT -----
    Citation("blender_scripts/authoring/lb_quest/common.py",
             ["mesh", "2", "teeth", "+", "tongue", "20", "shape", "keys"],
             "quest-medium/mouth", "blocks",
             "CORRECTED. Was 36, which assumed 17+19 with disjoint names; "
             "the teeth names are a strict subset of the tongue's, so the "
             "merge de-duplicates to 20 blocks / 19 deltas."),
    Citation("blender_scripts/authoring/motion/region_contract.py",
             ["62", "shape-key", "BLOCKS"],
             "pc/body", "blocks",
             "CORRECTED. The number was always right and the noun was "
             "wrong: 62 is blocks, 61 are deltas, and the Basis is carried "
             "as absolute coordinates because it is not a delta."),
    Citation("blender_scripts/authoring/motion/basis_repair.py",
             ["EXPECTED_KEY_BLOCKS", "=", "62"],
             "pc/body", "blocks",
             "the only machine-checked constant in the tree"),
    Citation("tests/unit/motion/test_basis_repair.py",
             ["br.EXPECTED_KEY_BLOCKS", "==", "62"],
             "pc/body", "blocks", "and the test that pins it"),
    Citation("docs/r14/ZYVRAX-BASIS-REPAIR.md",
             ["62", "blocks,", "`use_relative", "=", "true`,"],
             "pc/body", "blocks", "Z5's measurement, this lane's anchor"),
    Citation("docs/LB-QUEST1-ANDROID.md",
             ["Zyvrax_Body", "body", "+", "both", "eyes", "62",
              "shape", "keys"],
             "quest-medium/body", "blocks", "the merged Quest body"),
    Citation("docs/LB-QUEST1-ANDROID.md",
             ["Zyvrax_Mouth", "teeth", "+", "tongue", "20",
              "shape", "keys"],
             "quest-medium/mouth", "blocks",
             "the merged Quest mouth -- the MEASURED figure, not 36"),
    Citation("docs/LB-UNITY1-UNITY-INTEGRATION.md",
             ["Body", "61,", "TeethLower", "17,", "Tongue", "19,",
              "TeethUpper", "0,", "eyes", "0"],
             "pc/body", "deltas",
             "the Unity-side row; all four numbers are Basis-excluded"),
    Citation("docs/LB-FACE1-PC-FACE.md",
             ["61", "(31", "atomic,", "15", "viseme,", "3", "eye-look,",
              "12", "emotion)"],
             "pc/body", "deltas",
             "the decomposition; 31+15+3+12 = 61 and matches the names"),
    Citation("blender_scripts/authoring/motion/shoulder_candidates.py",
             ["all", "61", "shape-key", "deltas", "and", "the", "Basis"],
             "pc/body", "deltas",
             "the clearest statement of the convention in the tree"),
    Citation("blender_scripts/authoring/lb_unity/u0_export.py",
             ['"shape_keys":', "[b.name", "for", "b", "in",
              "keys.key_blocks[1:]]"],
             "pc/body", "deltas", "the slice that DEFINES the FBX side"),
    Citation("blender_scripts/authoring/lb_quest/q4_export.py",
             ['"shape_keys":', "[b.name", "for", "b", "in",
              "keys.key_blocks[1:]]"],
             "quest-medium/body", "deltas", "the same slice on the Quest path"),
    Citation("blender_scripts/authoring/lb_quest/q0_probe.py",
             ["keys", "=", "[k.name", "for", "k", "in",
              "mesh.shape_keys.key_blocks]"],
             "pc/body", "blocks",
             "no slice -- the collector that DEFINES the Blender side"),
]

#: Statements that DIVERGE from the measurement and are recorded as
#: defects. They are pinned deliberately: a silent "fix" to one number
#: without updating this ledger is exactly the drift this file exists to
#: catch. Correcting one of these SHOULD fail this test -- move the
#: citation to AGREES in the same change.
KNOWN_DIVERGENT: list[Citation] = [
    # EMPTY, and that is the result rather than an omission.
    #
    # Both entries were corrected by the Lead in the same change that
    # moved them, which is what the note above requires. They are kept
    # in AGREES below rather than deleted, so the guard still reads the
    # two statements that were wrong and would catch either drifting
    # back.
]


def _read(rel: str) -> str:
    path = REPO / rel
    assert path.is_file(), (
        "citation target is missing: %s -- a guard that cannot find its "
        "subject is UNMEASURED, and UNMEASURED must never read as green"
        % rel)
    return path.read_text(encoding="utf-8", errors="replace")


# --- the ledger is internally consistent -----------------------------

@pytest.mark.parametrize("key", sorted(RECORDED_BLOCKS))
def test_recorded_blocks_match_the_transcribed_names(key):
    """The transcribed name list is the length the record says it is."""
    assert SUBJECTS[key].blocks == RECORDED_BLOCKS[key], (
        "%s: transcribed %d names but %s records %d"
        % (key, SUBJECTS[key].blocks, SUBJECTS[key].record,
           RECORDED_BLOCKS[key]))


@pytest.mark.parametrize("key", sorted(RECORDED_DELTAS))
def test_deltas_are_exactly_blocks_minus_the_basis(key):
    """The whole 61-vs-62 disagreement, as one invariant.

    A mesh with keys has exactly one Basis; a mesh with none has no
    Basis to subtract.
    """
    subject = SUBJECTS[key]
    assert subject.deltas == RECORDED_DELTAS[key], (
        "%s: %d blocks implies %d deltas, but the export record says %d"
        % (key, subject.blocks, subject.deltas, RECORDED_DELTAS[key]))
    if RECORDED_BLOCKS[key]:
        assert subject.names[0] == "Basis", (
            "%s: the first block must be the Basis" % key)
        assert RECORDED_DELTAS[key] == RECORDED_BLOCKS[key] - 1
    else:
        assert RECORDED_DELTAS[key] == 0


def test_the_teeth_names_are_a_strict_subset_of_the_tongue_names():
    """This is what makes the merged mouth 20 and not 36."""
    teeth, tongue = set(TEETH_LOWER), set(TONGUE)
    assert teeth < tongue
    assert sorted(tongue - teeth) == ["TongueOut", "TongueUp"]


def test_the_merged_mouth_is_the_union_and_not_the_sum():
    """The `36` in lb_quest/common.py is the sum. The merge is a union."""
    union = set(TEETH_UPPER) | set(TEETH_LOWER) | set(TONGUE)
    naive_sum = (len(TEETH_LOWER) - 1) + (len(TONGUE) - 1)
    assert naive_sum == 36
    assert len(union) == RECORDED_BLOCKS["quest-medium/mouth"] == 20
    assert len(union) - 1 == RECORDED_DELTAS["quest-medium/mouth"] == 19


def test_the_merged_body_is_the_body_because_the_eyes_carry_nothing():
    union = set(BODY) | set(EYE_L) | set(EYE_R)
    assert len(union) == RECORDED_BLOCKS["quest-medium/body"] == 62


def test_the_good_derivative_is_the_union_of_body_and_mouth():
    """64 blocks / 63 deltas, and the overlap is the whole teeth set."""
    body = set(BODY)
    mouth = set(TEETH_UPPER) | set(TEETH_LOWER) | set(TONGUE)
    union = body | mouth
    assert len(union) == RECORDED_BLOCKS["quest-good/avatar"] == 64
    assert len(union) - 1 == RECORDED_DELTAS["quest-good/avatar"] == 63
    assert body & mouth == set(TEETH_LOWER)


def test_the_body_decomposes_the_way_the_face_document_says():
    """61 deltas = 31 atomic + 15 viseme + 3 eye-look + 12 emotion."""
    deltas = [n for n in BODY if n != "Basis"]
    visemes = [n for n in deltas if n.startswith("vrc.v_")]
    emotion = [n for n in deltas if n.startswith("exp_")]
    eye_look = [n for n in deltas if n in ("Blink", "LookUp", "LookDown")]
    atomic = [n for n in deltas
              if n not in visemes and n not in emotion and n not in eye_look]
    assert (len(atomic), len(visemes), len(eye_look), len(emotion)) == \
        (31, 15, 3, 12)
    assert len(deltas) == 61


def test_all_fifteen_visemes_are_on_the_body_and_survive_every_merge():
    assert len(VISEMES) == 15
    assert set(VISEMES) <= set(BODY)
    assert set(VISEMES) <= set(BODY) | set(TONGUE)          # medium
    assert set(VISEMES) <= set(BODY + ("TongueOut", "TongueUp"))  # good


def test_the_closed_mouth_visemes_are_body_only():
    """sil and pp move no tongue and no teeth. Recorded, not assumed."""
    assert set(VISEMES) - set(TONGUE) == {"vrc.v_sil", "vrc.v_pp"}


# --- the committed tree still says what the ledger says ---------------

@pytest.mark.parametrize("cite", AGREES, ids=repr)
def test_a_committed_count_that_agrees_has_not_drifted(cite):
    text = _read(cite.path)
    assert cite.pattern.search(text), (
        "%s no longer states %r.\n"
        "This citation is the %s count for subject %r (%s).\n"
        "If the statement was corrected, update SUBJECTS/RECORDED_* here "
        "in the same change -- a count may not move without its ledger."
        % (cite.path, " ".join(cite.tokens), cite.convention,
           cite.subject, cite.why))


@pytest.mark.parametrize("cite", KNOWN_DIVERGENT, ids=repr)
def test_a_recorded_divergence_is_still_exactly_where_it_was(cite):
    text = _read(cite.path)
    assert cite.pattern.search(text), (
        "%s no longer states %r, which this ledger records as DIVERGENT:\n"
        "  %s\n"
        "If it has been corrected, that is good -- move this citation into "
        "AGREES with the reconciled number. This test fails on the fix "
        "deliberately, so the correction cannot land without the ledger "
        "being told."
        % (cite.path, " ".join(cite.tokens), cite.why))


def test_every_citation_names_a_subject_the_ledger_actually_carries():
    for cite in AGREES + KNOWN_DIVERGENT:
        assert cite.subject in SUBJECTS, cite
        assert cite.convention in ("blocks", "deltas"), cite


def test_the_report_states_the_reconciled_numbers():
    """The committed report is part of the guard, not a side effect."""
    report = _read("docs/r14/ZYVRAX-SHAPEKEY-COUNTS.md")
    for token in ("62", "61", "20", "19", "18", "17", "64", "63"):
        assert token in report, "the report never states %s" % token
    assert "TongueOut" in report
    assert "key_blocks[1:]" in report
