"""open_interactive: a checkpoint is opened only if it is the file its sidecar
describes; a tampered or unrecorded blend is refused before any Blender or lease."""
from __future__ import annotations

import hashlib
import json

import pytest

from tools.af import open_interactive as O


def _make(tmp_path, refusals=None):
    b = tmp_path / "c.blend"
    b.write_bytes(b"BLENDER-fixture")
    sha = hashlib.sha256(b.read_bytes()).hexdigest()
    b.with_suffix(".checkpoint.json").write_text(json.dumps(
        {"candidate": {"sha256": "a" * 64}, "output": {"sha256": sha}, "refusals": refusals or []}), encoding="utf-8")
    return b


def test_a_matching_checkpoint_is_accepted(tmp_path):
    assert O.check_checkpoint(_make(tmp_path))["candidate"]["sha256"] == "a" * 64


def test_a_modified_blend_is_refused(tmp_path):
    b = _make(tmp_path)
    b.write_bytes(b.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="does not match"):
        O.check_checkpoint(b)


def test_a_blend_without_a_sidecar_is_refused(tmp_path):
    b = tmp_path / "x.blend"
    b.write_bytes(b"x")
    with pytest.raises(SystemExit, match="no sidecar"):
        O.check_checkpoint(b)


def test_a_record_that_carries_refusals_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="refusals"):
        O.check_checkpoint(_make(tmp_path, refusals=["scrub drift"]))


def test_the_view_script_never_saves_or_edits_scene_data():
    from pathlib import Path
    src = (Path(O.REPO) / "blender_scripts" / "qa" / "interactive_view.py").read_text(encoding="utf-8")
    for forbidden in ("save_as_mainfile", "save_mainfile", "keyframe_insert", "matrix_basis =", ".co =", "vertex_groups"):
        assert forbidden not in src, forbidden
