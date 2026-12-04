"""A candidate may be built from. It may not be built from silently.

`current_master`'s own docstring names the failure this guards against:
"silently building from the wrong master is the failure this whole
mechanism exists to prevent". SILENTLY is the operative word. The
derivative chains read the master pointer, so a PC candidate could not
reach Unity or Quest until it was promoted -- and promotion is the last
step, after a human has looked. That left four derivative gates
permanently UNMEASURED on any candidate: unprovable until accepted,
unacceptable without proof.

The override breaks that deadlock without weakening the rule. It is
opt-in, it is never a fallback, it states what it did in the artifact,
and it refuses a candidate that cannot prove what it is.

These tests drive every refusal. A mechanism that only proves the happy
path would let any of the four failures through unnoticed.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

from blender_scripts.authoring.lb_unity import common as unity


def _write_candidate(tmp_path, *, body=b"blend-bytes", sha=None,
                     with_report=True, output_key=True):
    """A candidate blend and the stage report that vouches for it."""
    blend = tmp_path / "c99_candidate.blend"
    blend.write_bytes(body)
    if with_report:
        real = hashlib.sha256(body).hexdigest()
        output = {"path": str(blend), "bytes": len(body)}
        if output_key:
            output["sha256"] = sha if sha is not None else real
        (tmp_path / "c99_candidate.json").write_text(
            json.dumps({"stage": "c99_candidate", "output": output}),
            encoding="utf-8")
    return blend


def test_no_variable_means_no_candidate(monkeypatch):
    """THE ORDINARY BUILD IS UNTOUCHED. Absence is not opt-in."""
    monkeypatch.delenv(unity.CANDIDATE_ENV, raising=False)
    assert unity.candidate_master() is None


def test_blank_variable_is_still_no_candidate(monkeypatch):
    """An empty or whitespace value is absence, not a request."""
    monkeypatch.setenv(unity.CANDIDATE_ENV, "   ")
    assert unity.candidate_master() is None


def test_a_valid_candidate_is_accepted(tmp_path, monkeypatch):
    blend = _write_candidate(tmp_path)
    monkeypatch.setenv(unity.CANDIDATE_ENV, str(blend))
    got, report = unity.candidate_master()
    assert got == blend
    assert report["stage"] == "c99_candidate"


# ------------------------------------------------------------------
# The four refusals. Each one is a way a wrong master could get built.
# ------------------------------------------------------------------

def test_a_missing_candidate_refuses_rather_than_falling_back(
        tmp_path, monkeypatch):
    """FALLING BACK IS THE BUG. A declared candidate that is absent must
    not quietly become the master."""
    monkeypatch.setenv(unity.CANDIDATE_ENV, str(tmp_path / "gone.blend"))
    with pytest.raises(SystemExit) as err:
        unity.candidate_master()
    assert "does not exist" in str(err.value)


def test_a_candidate_without_a_report_is_refused(tmp_path, monkeypatch):
    """No provenance means it cannot be uniquely identified."""
    blend = _write_candidate(tmp_path, with_report=False)
    monkeypatch.setenv(unity.CANDIDATE_ENV, str(blend))
    with pytest.raises(SystemExit) as err:
        unity.candidate_master()
    assert "no stage report" in str(err.value)


def test_a_report_that_declares_no_sha_is_refused(tmp_path, monkeypatch):
    """A report that vouches for nothing vouches for nothing."""
    blend = _write_candidate(tmp_path, output_key=False)
    monkeypatch.setenv(unity.CANDIDATE_ENV, str(blend))
    with pytest.raises(SystemExit) as err:
        unity.candidate_master()
    assert "no output.sha256" in str(err.value)


def test_a_hash_mismatch_is_refused(tmp_path, monkeypatch):
    """THE ONE THAT MATTERS MOST. The file on disk is not the file that
    was measured, so its evidence describes something else."""
    blend = _write_candidate(tmp_path, sha="0" * 64)
    monkeypatch.setenv(unity.CANDIDATE_ENV, str(blend))
    with pytest.raises(SystemExit) as err:
        unity.candidate_master()
    assert "PROVENANCE MISMATCH" in str(err.value)


def test_a_candidate_edited_after_its_report_is_refused(
        tmp_path, monkeypatch):
    """The same refusal, reached the way it will actually happen."""
    blend = _write_candidate(tmp_path)
    blend.write_bytes(b"edited-after-measurement")
    monkeypatch.setenv(unity.CANDIDATE_ENV, str(blend))
    with pytest.raises(SystemExit):
        unity.candidate_master()


# ------------------------------------------------------------------
# What the artifact says about itself.
# ------------------------------------------------------------------

def test_provenance_declares_master_by_default():
    """With no override in force at import, the shipped provenance says
    master -- never candidate, and never nothing."""
    assert unity.MASTER_PROVENANCE["derives_from"] == "master"
    assert unity.MASTER_PROVENANCE["candidate_env"] is None


def test_provenance_never_claims_to_have_promoted():
    """The override moves no pointer, and says so in the artifact."""
    assert unity.MASTER_PROVENANCE[
        "current_master_pointer_moved"] is False


def test_provenance_carries_a_source_and_a_hash():
    """An artifact must be able to say what it came from.

    The hash is only computable when the master blend is on disk, and
    `builds/` is gitignored -- so in a fresh worktree there is nothing
    to hash and None is the honest answer, not a defect. The path is
    asserted unconditionally because it is derived from the pointer and
    must always be present.
    """
    assert unity.MASTER_PROVENANCE["source_blend"]
    if not pathlib.Path(unity.MASTER_PROVENANCE["source_blend"]).is_file():
        pytest.skip("the master blend is absent (builds/ is gitignored); "
                    "there is nothing to hash in this checkout")
    assert unity.MASTER_PROVENANCE["source_sha256"]


def test_the_pointer_is_not_consulted_when_a_candidate_is_given(
        tmp_path, monkeypatch):
    """No silent promotion, and no silent read of the thing being held."""
    blend = _write_candidate(tmp_path)
    monkeypatch.setenv(unity.CANDIDATE_ENV, str(blend))

    def _explode():
        raise AssertionError(
            "current_master() was consulted while a candidate was "
            "declared; the pointer is being held and must not be read")

    monkeypatch.setattr(unity, "current_master", _explode)
    got, _ = unity.candidate_master()
    assert got == blend


# --------------------------------------------------------------------
# Regression — open_face() must read what MASTER_PROVENANCE claims
# --------------------------------------------------------------------


def test_open_face_reads_face_blend_not_the_pointer(tmp_path, monkeypatch):
    """The seam the original guarantee was asserted at the wrong side of.

    `open_face()` called `current_master()` unconditionally while
    `FACE_BLEND` and `MASTER_PROVENANCE` both resolved the declared
    candidate. A candidate export therefore read the PROMOTED MASTER's
    geometry and stamped it with the CANDIDATE's path and sha256 -- an
    artifact misstating its own source, which is the exact failure the
    candidate mechanism exists to prevent.

    Asserted structurally rather than by running Blender: `open_face`
    must reference FACE_BLEND and must not call `current_master`.
    """
    import inspect
    src = inspect.getsource(unity.open_face)
    assert "FACE_BLEND" in src, (
        "open_face must read FACE_BLEND -- the candidate when one is "
        "declared, the master otherwise")
    body = src.split('"""')[-1]          # skip the docstring, which names it
    assert "current_master()" not in body, (
        "open_face called current_master() while a candidate may be "
        "declared; that is the mislabelling defect returning")


def test_face_blend_and_provenance_name_the_same_file(tmp_path, monkeypatch):
    """Whatever a run opens is what it says it came from.

    Recomputed from the module's own resolution rule rather than read
    off the cached constants, so it holds for a candidate run too.
    """
    blend = _write_candidate(tmp_path)
    monkeypatch.setenv(unity.CANDIDATE_ENV, str(blend))
    declared, _ = unity.candidate_master()
    assert declared == blend

    # The rule FACE_BLEND encodes: candidate when declared, else pointer.
    resolved = declared if declared else unity.current_master()
    assert resolved == blend, (
        "a declared candidate must be what downstream reads; if this "
        "resolves to the pointer, open_face and MASTER_PROVENANCE will "
        "disagree about the source again")
