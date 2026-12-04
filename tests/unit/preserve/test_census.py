# tests/unit/preserve/test_census.py
from pathlib import Path

import pytest

SNIPPETS = {
    "co_assign.py": "def f(v):\n    v.co = (0, 0, 0)\n",
    "co_component.py": "def f(v):\n    v.co.x = 1.0\n",
    "foreach.py": "def f(mesh, arr):\n    mesh.vertices.foreach_set('co', arr)\n",
    "modifier.py": "import bpy\ndef f(m):\n    bpy.ops.object.modifier_apply(modifier=m)\n",
    "quadriflow.py": "import bpy\ndef f():\n    bpy.ops.object.quadriflow_remesh(target_faces=10)\n",
    "bmesh_smooth.py": "import bmesh\ndef f(bm):\n    bmesh.ops.smooth_vert(bm, verts=bm.verts)\n",
    "remove_doubles.py": "import bmesh\ndef f(bm):\n    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)\n",
}
CLEAN = {
    "reads.py": "def f(v):\n    x = v.co.x\n    rows = []\n    rows.append(x)\n    return rows\n",
    "foreach_get.py": "def f(mesh, arr):\n    mesh.vertices.foreach_get('co', arr)\n",
    "triangulate.py": "import bmesh\ndef f(bm):\n    bmesh.ops.triangulate(bm, faces=bm.faces)\n",
    "foreach_other.py": "def f(mesh, arr):\n    mesh.polygons.foreach_set('material_index', arr)\n",
}


def _write(tmp_path: Path, files: dict) -> list[Path]:
    out = []
    for name, text in files.items():
        p = tmp_path / name
        p.write_text(text, encoding="utf-8", newline="\n")
        out.append(p)
    return out


@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_each_write_kind_is_found(tmp_path: Path, name):
    from factory.preserve import census
    paths = _write(tmp_path, {name: SNIPPETS[name]})
    report = census.census_vertex_writers(paths, repo_root=tmp_path)
    assert not report.ok
    assert report.findings[0].path == name
    assert report.findings[0].line >= 2


def test_clean_modules_pass(tmp_path: Path):
    from factory.preserve import census
    report = census.census_vertex_writers(_write(tmp_path, CLEAN), repo_root=tmp_path)
    assert report.ok and report.findings == ()
    assert len(report.digest) == 64


def test_allowlisted_writer_is_exempt(tmp_path: Path):
    from factory.preserve import census
    p = tmp_path / "blender_scripts" / "authoring" / "preserve" / "project_after.py"
    p.parent.mkdir(parents=True)
    p.write_text(SNIPPETS["co_assign.py"], encoding="utf-8", newline="\n")
    report = census.census_vertex_writers([p], repo_root=tmp_path)
    assert report.ok


def test_require_clean_refuses_with_the_first_finding(tmp_path: Path):
    from factory.preserve import census, refusals
    paths = _write(tmp_path, {"w.py": SNIPPETS["co_assign.py"]})
    report = census.census_vertex_writers(paths, repo_root=tmp_path)
    with pytest.raises(refusals.Refused) as info:
        census.require_clean(report)
    assert info.value.code == "UNAUTHORISED_VERTEX_WRITER"
    assert info.value.evidence["path"] == "w.py" and info.value.evidence["line"] == 2
