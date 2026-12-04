"""webbing_control recorded web_face_index -1 (a bmesh face has no index until the table is refreshed) and its
docstring said the candidate was never saved while it saves a scratch copy. Source-level guards (the script needs
Blender to run)."""
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "blender_scripts/authoring/hand/webbing_control.py"


def test_the_added_face_index_is_refreshed_and_checked_before_it_is_recorded():
    text = SCRIPT.read_text(encoding="utf-8")
    add = text.index("bm.faces.new(")
    refresh = text.index("bm.faces.index_update()", add)
    record = text.index("face_index = face.index", add)
    assert add < refresh < record
    assert "is not the last face" in text            # the recorded index is verified, not assumed


def test_the_docstring_says_only_a_scratch_copy_is_written():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "its own file is NEVER written" in text and "SCRATCH copy" in text
