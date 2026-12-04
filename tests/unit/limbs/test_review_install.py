"""The tracked AF Review sources and the sync tool (tools.af.unity_review.install)."""
import json
from pathlib import Path

import pytest

from tools.af.unity_review import install

REPO = Path(__file__).resolve().parents[3]
TEMPLATE = REPO / "unity/review/AFReview"


def tiny_template(tmp_path):
    t = tmp_path / "tpl"
    (t / "Runtime").mkdir(parents=True)
    (t / "Data").mkdir()
    (t / "Runtime/A.cs").write_text("// a v1\n", encoding="utf-8")
    (t / "Data/d.json").write_text("{}\n", encoding="utf-8")
    return t


def test_tracked_template_is_clean_source_only():
    files = {p.relative_to(TEMPLATE).as_posix() for p in TEMPLATE.rglob("*") if p.is_file()}
    assert {"Runtime/AFReviewLifecycle.cs", "Runtime/AFReviewRig.cs", "Editor/AFReviewDiagnostic.cs", "Shaders/AFReviewViews.shader", "README.md"} <= files
    assert not any(f.startswith("Variants") or f.endswith(".meta") or f.endswith(".unity") or f.endswith("pending.json") or "receipt" in f for f in files)
    assert not any(p.suffix in (".png", ".jpg", ".fbx", ".prefab", ".asset") for p in TEMPLATE.rglob("*"))


def test_fresh_install_copies_and_records_hashes(tmp_path):
    t = tiny_template(tmp_path)
    proj = tmp_path / "proj"
    code, rows, dest = install.install(t, proj)
    assert code == 0 and sorted(rows["new"]) == ["Data/d.json", "Runtime/A.cs"]
    doc = json.loads((dest / install.MANIFEST).read_text(encoding="utf-8"))
    assert doc["files"]["Runtime/A.cs"] == install.sha(dest / "Runtime/A.cs") == install.sha(t / "Runtime/A.cs")


def test_update_when_the_project_copy_is_untouched_since_install(tmp_path):
    t = tiny_template(tmp_path)
    proj = tmp_path / "proj"
    install.install(t, proj)
    (t / "Runtime/A.cs").write_text("// a v2\n", encoding="utf-8")
    code, rows, dest = install.install(t, proj)
    assert code == 0 and rows["update"] == ["Runtime/A.cs"]
    assert (dest / "Runtime/A.cs").read_text(encoding="utf-8") == "// a v2\n"


def test_local_edit_is_refused_and_nothing_is_written_unless_forced(tmp_path):
    t = tiny_template(tmp_path)
    proj = tmp_path / "proj"
    install.install(t, proj)
    dest = proj / "Assets/AFReview"
    (dest / "Runtime/A.cs").write_text("// EDITED IN THE PROJECT\n", encoding="utf-8")
    (t / "Runtime/A.cs").write_text("// a v2\n", encoding="utf-8")
    (t / "Data/d.json").write_text('{"x": 1}\n', encoding="utf-8")          # an update that must NOT be applied while a conflict exists
    code, rows, _ = install.install(t, proj)
    assert code == 2 and rows["modified_locally"] == ["Runtime/A.cs"]
    assert (dest / "Runtime/A.cs").read_text(encoding="utf-8") == "// EDITED IN THE PROJECT\n"
    assert (dest / "Data/d.json").read_text(encoding="utf-8") == "{}\n"     # all-or-nothing
    code, rows, _ = install.install(t, proj, force=True)
    assert code == 0 and (dest / "Runtime/A.cs").read_text(encoding="utf-8") == "// a v2\n"


def test_check_reports_drift_and_writes_nothing(tmp_path, capsys):
    t = tiny_template(tmp_path)
    proj = tmp_path / "proj"
    assert install.main([str(proj), "--template", str(t), "--check"]) == 1           # everything missing
    install.install(t, proj)
    capsys.readouterr()
    assert install.main([str(proj), "--template", str(t), "--check"]) == 0
    (proj / "Assets/AFReview/Runtime/A.cs").write_text("local\n", encoding="utf-8")
    (proj / "Assets/AFReview/Runtime/Stray.cs").write_text("// not tracked\n", encoding="utf-8")
    assert install.main([str(proj), "--template", str(t), "--check"]) == 1
    out = json.loads(capsys.readouterr().out.split("\n}\n")[-2] + "\n}")
    assert out["drift"]["modified_locally"] == ["Runtime/A.cs"] and out["drift"]["extra_scripts"] == ["Runtime/Stray.cs"]


def test_unmanaged_identical_file_is_adopted_without_overwrite(tmp_path):
    t = tiny_template(tmp_path)
    dest = tmp_path / "proj/Assets/AFReview"
    (dest / "Runtime").mkdir(parents=True)
    (dest / "Runtime/A.cs").write_text("// a v1\n", encoding="utf-8")
    code, rows, _ = install.install(t, tmp_path / "proj")
    assert code == 0 and "Runtime/A.cs" in rows["same"] and "Runtime/A.cs" in json.loads((dest / install.MANIFEST).read_text(encoding="utf-8"))["files"]


def test_install_never_touches_variants_or_metas(tmp_path):
    t = tiny_template(tmp_path)
    proj = tmp_path / "proj"
    v = proj / "Assets/AFReview/Variants/x"
    v.mkdir(parents=True)
    (v / "receipt.json").write_text("{}", encoding="utf-8")
    (proj / "Assets/AFReview/Runtime").mkdir(parents=True)
    (proj / "Assets/AFReview/Runtime/A.cs.meta").write_text("guid: 1\n", encoding="utf-8")
    install.install(t, proj)
    assert (v / "receipt.json").read_text(encoding="utf-8") == "{}" and (proj / "Assets/AFReview/Runtime/A.cs.meta").read_text(encoding="utf-8") == "guid: 1\n"


def test_live_project_matches_the_tracked_template_when_present():
    live = REPO / "builds/_unity/lord-z-replay-r1"
    if not (live / "Assets/AFReview").is_dir():
        pytest.skip("no live review project (untracked, machine-local)")
    dest, files, rec, rows = install.plan(TEMPLATE, live)
    drift = {kind: paths for kind, paths in rows.items() if kind != "same" and paths}
    assert not drift, "live review project does not match the tracked template: %s" % drift
