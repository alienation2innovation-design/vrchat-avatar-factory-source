"""The ledger makes "show images after every stage" checkable.

It can never make it TRUE -- only Gary looking makes it true. So the
tests here are mostly about what the module refuses to say.
"""
from __future__ import annotations

import pytest

from factory.qa import authoring as A


def _pair(tile="whole-character", treatment="clay", **over):
    board = {"tile": tile,
             "target": {"subject": "meshy-target", "path": "r/t.png",
                        "sha256": "a" * 64, "treatment": treatment},
             "candidate": {"subject": "candidate", "path": "r/c.png",
                           "sha256": "b" * 64, "treatment": treatment}}
    board.update(over)
    return board


def _led(stage="author-head", boards=None):
    return A.record(A.new_ledger(), stage, produced=["head"],
                    boards=boards if boards is not None else [_pair()])


# --- a stage that showed nothing -----------------------------------------

def test_a_stage_that_rendered_no_board_refuses():
    assert any("showed nothing" in p for p in A.refusals(_led(boards=[])))


def test_a_stage_with_only_a_detail_board_refuses():
    """The ear close-up is welcome. It is not the whole character."""
    problems = A.refusals(_led(boards=[_pair(tile="ear")]))
    assert any("whole-character" in p for p in problems)


def test_a_stage_with_a_detail_board_BESIDE_the_whole_character_passes():
    assert A.refusals(_led(boards=[_pair(), _pair(tile="ear")])) == []


def test_an_empty_ledger_refuses():
    assert A.refusals(A.new_ledger())


# --- a board is a PAIR ---------------------------------------------------

def test_a_board_that_is_one_tile_and_not_a_pair_refuses():
    board = _pair()
    del board["target"]
    assert any("a PAIR" in p for p in A.refusals(_led(boards=[board])))


def test_a_board_whose_two_tiles_are_the_same_image_refuses():
    board = _pair()
    board["target"]["path"] = board["candidate"]["path"]
    problems = A.refusals(_led(boards=[board]))
    assert any("same image" in p for p in problems)


def test_a_board_whose_two_tiles_declare_one_digest_refuses():
    board = _pair()
    board["target"]["sha256"] = board["candidate"]["sha256"]
    assert any("one digest" in p for p in A.refusals(_led(boards=[board])))


# --- textured is not evidence until the bake exists ----------------------

def test_a_textured_board_before_the_bake_stage_refuses():
    """New topology does not get a valid textured board by copying slots."""
    problems = A.refusals(_led(boards=[_pair(treatment="textured")]))
    assert any("copied material slots" in p for p in problems)


def test_a_textured_board_after_the_bake_stage_passes():
    led = A.record(A.new_ledger(), "uv-transfer-bake", produced=["atlas"],
                   boards=[_pair(treatment="textured")])
    assert A.refusals(led) == []


def test_the_bake_stage_itself_may_render_textured_and_an_earlier_one_may_not():
    led = A.record(A.new_ledger(), "author-body", produced=["body"],
                   boards=[_pair(treatment="textured")])
    led = A.record(led, "uv-transfer-bake", produced=["atlas"],
                   boards=[_pair(treatment="textured")])
    problems = A.refusals(led)
    assert len(problems) == 1 and "author-body" in problems[0]


def test_clay_and_wireframe_are_valid_before_the_bake():
    for treatment in ("clay", "wireframe"):
        assert A.refusals(_led(boards=[_pair(treatment=treatment)])) == []


# --- what the ledger refuses to say --------------------------------------

def test_the_ledger_cannot_record_that_gary_saw_anything():
    for claim in ("shown_to_gary", "seen_by", "approved", "verdict",
                  "reviewed_by", "signed_off"):
        with pytest.raises(A.StageError):
            A.record(A.new_ledger(), "author-head", produced=["head"],
                     boards=[_pair()], **{claim: True})


def test_an_unknown_stage_is_refused():
    with pytest.raises(A.StageError):
        A.record(A.new_ledger(), "polish-the-vibes", produced=[], boards=[])


def test_recording_does_not_mutate_the_ledger_it_was_given():
    first = A.new_ledger()
    second = A.record(first, "author-head", produced=["head"],
                      boards=[_pair()])
    assert first["stages"] == [] and len(second["stages"]) == 1


def test_require_raises_on_a_ledger_that_refusals_rejects():
    with pytest.raises(A.StageError):
        A.require(_led(boards=[]))
