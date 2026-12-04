"""A live Unity preview runs the review scripts FROM THE PROJECT; publishing must install them first.

Negative fixture: on 2026-11-03 `AFReviewWindow.cs` (the review window Gary asked for) was committed under
unity/review/AFCapture and a preview was published and recorded CURRENT, but only the captures stage ever
copied the scripts into the project, so the preview ran the project's older AFPreview.cs and no window
appeared.  The launch succeeded; the claim was false.  `install_review_scripts` runs before every preview
launch and reports what it installed; the window's own receipt (`<preview>.review_window.json`) is the
evidence that the controls exist on that preview.
"""
from pathlib import Path

from tools.phase import ship_finish_chain as C


def _repo_with_scripts(tmp_path):
    repo = tmp_path / "repo"
    src = repo / "unity" / "review" / "AFCapture"
    src.mkdir(parents=True)
    (src / "AFPreview.cs").write_text("// preview v2 -> AFReviewWindow.Show", encoding="utf-8")
    (src / "AFReviewWindow.cs").write_text("// the review window", encoding="utf-8")
    (src / "AFCapture.cs").write_text("// capture", encoding="utf-8")
    return repo


def test_a_project_missing_the_review_window_gets_it_installed_before_a_preview(tmp_path):
    repo = _repo_with_scripts(tmp_path)
    proj = tmp_path / "proj"
    ed = proj / "Assets" / "AFCapture" / "Editor"
    ed.mkdir(parents=True)
    (ed / "AFPreview.cs").write_text("// preview v1 (no window)", encoding="utf-8")   # the stale copy a captures stage left behind
    (ed / "AFCapture.cs").write_text("// capture", encoding="utf-8")
    report = C.install_review_scripts(repo, proj)
    assert report == {"AFCapture.cs": "unchanged", "AFPreview.cs": "updated", "AFReviewWindow.cs": "installed"}
    assert (ed / "AFReviewWindow.cs").read_text(encoding="utf-8") == "// the review window"
    assert (ed / "AFPreview.cs").read_text(encoding="utf-8") == "// preview v2 -> AFReviewWindow.Show"
    # a NEW script gets a MonoImporter meta so Unity compiles it in the first pass (the preflight reads a first-pass failure as fatal)
    meta = (ed / "AFReviewWindow.cs.meta").read_text(encoding="utf-8")
    assert meta.startswith("fileFormatVersion: 2\nguid: ") and "MonoImporter:" in meta and len(meta.splitlines()[1]) == len("guid: ") + 32
    assert not (ed / "AFPreview.cs.meta").exists()        # an existing script's meta is Unity's business, never rewritten


def test_installing_twice_changes_nothing(tmp_path):
    repo = _repo_with_scripts(tmp_path)
    proj = tmp_path / "proj"
    C.install_review_scripts(repo, proj)
    assert set(C.install_review_scripts(repo, proj).values()) == {"unchanged"}
