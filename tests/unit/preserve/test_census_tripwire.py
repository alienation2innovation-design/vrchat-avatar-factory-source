# tests/unit/preserve/test_census_tripwire.py
"""The census over the REAL preserve packages, plus its negative control."""
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCOPE = sorted(list((REPO_ROOT / "blender_scripts" / "authoring" / "preserve").glob("*.py"))
               + list((REPO_ROOT / "blender_scripts" / "authoring").glob("preserve_*_stage.py"))
               + list((REPO_ROOT / "factory" / "preserve").glob("*.py")))


def test_scope_is_not_empty():
    assert len(SCOPE) >= 12


def test_the_preserve_packages_have_no_unauthorised_vertex_writer():
    from factory.preserve import census
    report = census.census_vertex_writers(SCOPE, repo_root=REPO_ROOT)
    assert report.ok, [f.__dict__ for f in report.findings]
    census.require_clean(report)


def test_allowlist_is_exactly_the_three_declared_modules():
    from factory.preserve import census
    assert set(census.ALLOWLIST) == {
        "blender_scripts/authoring/preserve/project_after.py",
        "blender_scripts/authoring/preserve/probe.py",
        "blender_scripts/authoring/preserve/remesh.py"}
    for reason in census.ALLOWLIST.values():
        assert "spec" in reason


def test_negative_control_a_planted_write_is_caught(tmp_path: Path):
    from factory.preserve import census, refusals
    planted = tmp_path / "blender_scripts" / "authoring" / "preserve" / "rogue.py"
    planted.parent.mkdir(parents=True)
    planted.write_text("def f(mesh, arr):\n    mesh.vertices.foreach_set('co', arr)\n",
                       encoding="utf-8", newline="\n")
    report = census.census_vertex_writers(SCOPE + [planted], repo_root=REPO_ROOT)
    assert not report.ok
    with pytest.raises(refusals.Refused) as info:
        census.require_clean(report)
    assert info.value.code == "UNAUTHORISED_VERTEX_WRITER"
    assert info.value.evidence["path"].endswith("rogue.py")
