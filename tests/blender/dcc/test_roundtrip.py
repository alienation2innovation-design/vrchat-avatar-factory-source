"""The DCC ingest round trip, under the real pinned Blender.

ONE POSITIVE FIXTURE AND NINE ADVERSARIAL ONES. The positive fixture
builds an asymmetric scene -- a body with UVs, two materials, vertex
groups and a shape key, plus an eye, a garment, a set of teeth that the
ingest must leave alone, an armature, and a 100 mm scale bar -- exports
the three replaceable meshes, hands them straight back as a simulated
DCC return, and ingests them into a fresh candidate.

EVERY ADVERSARIAL FIXTURE MUST EXIT NONZERO AND WRITE NO CANDIDATE.
Both halves are asserted, because the two are different claims: Blender
exits 0 on an uncaught exception, and a refusal that has already
written the file has refused nothing.

The builder script is written into `tmp_path` at run time rather than
committed. A committed script that calls `save_as_mainfile` is a blend
writer and would owe the write-path census a classification; a fixture
that exists only for the length of one test owes it nothing.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from factory.blender_locator import BlenderLocatorError, locate_blender

REPO_ROOT = Path(__file__).resolve().parents[3]
INGEST = REPO_ROOT / "blender_scripts" / "authoring" / "dcc_ingest.py"

pytestmark = pytest.mark.blender

try:
    BLENDER = locate_blender().exe
except (BlenderLocatorError, Exception):       # pragma: no cover
    BLENDER = None

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(BLENDER is None,
                       reason="the pinned Blender is absent; a skip is "
                              "never counted as a pass"),
]

OWNERS = ["body", "eye", "garment"]

# --------------------------------------------------------------- builder

BUILDER = r'''
import bpy, sys, pathlib

out = pathlib.Path(sys.argv[sys.argv.index("--") + 1])
out.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)

def mesh(name, verts, faces, *, uv=True, materials=(), groups=(),
         shape_key=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    if uv:
        data.uv_layers.new(name="UVMap")
        for i, loop in enumerate(data.uv_layers[0].data):
            loop.uv = (0.1 * (i % 5), 0.1 * (i % 3))
    for material_name in materials:
        material = bpy.data.materials.get(material_name) or \
            bpy.data.materials.new(material_name)
        obj.data.materials.append(material)
    for group_name in groups:
        group = obj.vertex_groups.new(name=group_name)
        group.add([0, 1], 1.0, "REPLACE")
    if shape_key:
        obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name="jaw_open")
        key.data[2].co.z += 0.017
    return obj

# ASYMMETRIC ON PURPOSE. A symmetric fixture cannot tell a mirrored
# export from a correct one, which is one of the things under test.
body = mesh("body",
            [(0, 0, 0), (1, 0, 0), (1.31, 1, 0.07), (-0.2, 1.1, 0.03)],
            [(0, 1, 2), (0, 2, 3)],
            materials=["skin", "trim"], groups=["Head", "Chest"],
            shape_key=True)
mesh("eye", [(0.2, 0.9, 0.2), (0.3, 0.9, 0.2), (0.25, 0.97, 0.26)],
     [(0, 1, 2)], materials=["eye_mat"])
mesh("garment", [(0, 0.1, 0), (1, 0.1, 0), (0.9, 0.6, 0.04)],
     [(0, 1, 2)], materials=["cloth"])
# NOT replaced by the return. The ingest must leave it exactly as it is.
mesh("teeth", [(0.4, 0.8, 0.1), (0.5, 0.8, 0.1), (0.45, 0.85, 0.13)],
     [(0, 1, 2)], materials=["enamel"], groups=["Jaw"])
# a 100 mm scale bar, so a unit change is measurable rather than assumed
mesh("scale_bar_100mm", [(0, -1, 0), (0.1, -1, 0), (0.05, -0.99, 0)],
     [(0, 1, 2)], uv=False)

armature = bpy.data.armatures.new("rig")
rig = bpy.data.objects.new("rig", armature)
bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for bone_name, head, tail in (("Hips", (0, 0, 0), (0, 0, 0.2)),
                              ("Spine", (0, 0, 0.2), (0, 0, 0.5)),
                              ("Head", (0, 0, 0.5), (0, 0, 0.7))):
    bone = armature.edit_bones.new(bone_name)
    bone.head, bone.tail = head, tail
bpy.ops.object.mode_set(mode="OBJECT")

for name in ("body", "eye", "garment"):
    for other in bpy.data.objects:
        other.select_set(other.name == name)
    bpy.context.view_layer.objects.active = bpy.data.objects[name]
    bpy.ops.wm.obj_export(filepath=str(out.parent / (name + ".obj")),
                          export_selected_objects=True,
                          export_materials=False)

bpy.ops.wm.save_as_mainfile(filepath=str(out))
'''


def _run_blender(script: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(BLENDER), "--background", "--factory-startup",
         "--python", str(script), "--", *[str(a) for a in args]],
        capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The source .blend and the three exported meshes."""
    root = tmp_path_factory.mktemp("dcc-roundtrip")
    builder = root / "build_fixture.py"
    builder.write_text(BUILDER, encoding="utf-8", newline="\n")
    source = root / "scene" / "source.blend"
    done = _run_blender(builder, source)
    assert done.returncode == 0, done.stderr[-3000:]
    assert source.is_file(), done.stderr[-3000:]
    for name in OWNERS:
        assert (source.parent / f"{name}.obj").is_file(), done.stderr[-2000:]
    return root


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _authorization(work: Path, built_root: Path, *, owners=None,
                   topology_mode="PRESERVED", meshes=None) -> Path:
    """An IngestAuthorization as `factory.dcc.ingest` serializes one."""
    meshes = meshes if meshes is not None else {
        name: built_root / "scene" / f"{name}.obj" for name in OWNERS}
    artifacts = []
    for role, path in sorted(meshes.items()):
        local = work / path.name
        if path.resolve() != local.resolve():
            local.write_bytes(path.read_bytes())
        artifacts.append({"role": role,
                          "path": local.relative_to(REPO_ROOT).as_posix()
                          if str(local).startswith(str(REPO_ROOT))
                          else str(local),
                          "sha256": _sha256(local),
                          "bytes": local.stat().st_size})
    document = {
        "operation_id": "op-roundtrip",
        "attempt_id": "attempt-001",
        "return_sha256": "a" * 64,
        "source_candidate_sha256": "b" * 64,
        "topology_mode": topology_mode,
        "use_scope": "EVALUATION_ONLY",
        "technology_id": "faceform-wrap",
        "forbidden_downstream": ["unity", "publish", "human_test"],
        "expected_artifacts": artifacts,
        "surface_owners": list(owners if owners is not None else OWNERS),
    }
    path = work / "authorization.json"
    path.write_text(json.dumps(document, indent=2), encoding="utf-8",
                    newline="\n")
    return path


def _ingest(work: Path, built_root: Path, **kwargs):
    """Run the real writer. Returns (process, output_blend, receipt)."""
    authorization = kwargs.pop("authorization", None) or _authorization(
        work, built_root, **kwargs)
    out = work / "candidate.blend"
    receipt = work / "receipt.json"
    done = subprocess.run(
        [str(BLENDER), "--background", "--factory-startup",
         "--python", str(INGEST), "--",
         "--authorization", str(authorization),
         "--source-blend", str(built_root / "scene" / "source.blend"),
         "--output-blend", str(out), "--receipt", str(receipt)],
        capture_output=True, text=True, timeout=600,
        env={**_env(), "AF_REPO_ROOT": str(REPO_ROOT)})
    return done, out, receipt


def _env() -> dict:
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return env


def _mutate(built_root: Path, work: Path, name: str, change) -> Path:
    """A copy of one exported mesh, altered."""
    source = built_root / "scene" / f"{name}.obj"
    out = work / f"{name}.obj"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(change(source.read_text(encoding="utf-8")),
                   encoding="utf-8", newline="\n")
    return out


# --------------------------------------------------- the positive flow

def test_roundtrip_preserves_declared_properties(built, tmp_path):
    done, out, receipt_path = _ingest(tmp_path, built)
    assert done.returncode == 0, done.stderr[-4000:]
    assert out.is_file()

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["vertex_order_preserved"] is True
    assert receipt["uv_digest_preserved"] is True
    assert receipt["material_slots_preserved"] is True
    assert receipt["vertex_groups_preserved"] is True
    assert receipt["shape_key_deltas_preserved"] is True
    assert receipt["visible_instances"] == {"body": 1, "eye": 1,
                                            "garment": 1}
    assert receipt["refusals"] == []


def test_the_receipt_declares_what_it_removed(built, tmp_path):
    """Replacement is not addition, and the removal is a FIELD."""
    done, _out, receipt_path = _ingest(tmp_path, built)
    assert done.returncode == 0, done.stderr[-3000:]
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert sorted(receipt["superseded"]) == ["body", "eye", "garment"]
    for owner in OWNERS:
        assert receipt["owners_assigned"][owner]["superseded"]


def test_the_untouched_object_and_the_rig_survive(built, tmp_path):
    done, _out, receipt_path = _ingest(tmp_path, built)
    assert done.returncode == 0, done.stderr[-3000:]
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["bones"] == ["Head", "Hips", "Spine"]
    assert "teeth" not in receipt["superseded"]


def test_the_evaluation_boundary_travels_on_the_receipt(built, tmp_path):
    done, _out, receipt_path = _ingest(tmp_path, built)
    assert done.returncode == 0, done.stderr[-3000:]
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["use_scope"] == "EVALUATION_ONLY"
    assert sorted(receipt["forbidden_downstream"]) == [
        "human_test", "publish", "unity"]
    assert "Gary" in receipt["what_this_receipt_is_not"]


def test_the_receipt_cannot_be_rewritten(built, tmp_path):
    done, _out, receipt_path = _ingest(tmp_path, built)
    assert done.returncode == 0
    again = _ingest(tmp_path, built)[0]
    assert again.returncode != 0
    assert receipt_path.is_file()


# ------------------------------------------------ the adversarial nine

def _refuses(done, out, why: str):
    assert done.returncode != 0, f"{why}: exited 0\n{done.stdout[-2000:]}"
    assert not out.is_file(), f"{why}: wrote a candidate anyway"


def test_a_stale_authorization_is_refused(built, tmp_path):
    """The permission names its bytes by digest."""
    authorization = _authorization(tmp_path, built)
    document = json.loads(authorization.read_text(encoding="utf-8"))
    victim = Path(document["expected_artifacts"][0]["path"])
    victim = victim if victim.is_absolute() else REPO_ROOT / victim
    victim.write_text(victim.read_text(encoding="utf-8") + "v 9 9 9\n",
                      encoding="utf-8", newline="\n")
    done, out, _ = _ingest(tmp_path, built, authorization=authorization)
    _refuses(done, out, "stale authorization")
    assert "different bytes" in done.stderr or "changed" in done.stderr


def test_a_duplicated_owner_is_refused(built, tmp_path):
    done, out, _ = _ingest(tmp_path, built, owners=["body", "body", "eye",
                                                    "garment"])
    _refuses(done, out, "duplicated owner")
    assert "exactly one owner" in done.stderr


def test_an_owner_nothing_delivers_is_refused(built, tmp_path):
    """A feature promised and not delivered."""
    done, out, _ = _ingest(tmp_path, built,
                           owners=["body", "eye", "garment", "tail"])
    _refuses(done, out, "undelivered owner")
    assert "tail" in done.stderr


def test_an_extra_eye_is_refused(built, tmp_path):
    extra = _mutate(built, tmp_path / "extra", "eye",
                    lambda text: text.replace("o eye", "o eye_second"))
    meshes = {name: built / "scene" / f"{name}.obj" for name in OWNERS}
    meshes["eye_second"] = extra
    done, out, _ = _ingest(tmp_path, built, meshes=meshes)
    _refuses(done, out, "extra eye")


def test_a_mirrored_return_is_refused(built, tmp_path):
    """A flipped winding is a mirrored export, not a sculpt."""
    def flip(text: str) -> str:
        rows = []
        for line in text.splitlines():
            if line.startswith("f "):
                parts = line.split()
                rows.append(" ".join([parts[0]] + parts[1:][::-1]))
            else:
                rows.append(line)
        return "\n".join(rows) + "\n"

    meshes = {name: built / "scene" / f"{name}.obj" for name in OWNERS}
    meshes["body"] = _mutate(built, tmp_path / "mirror", "body", flip)
    done, out, _ = _ingest(tmp_path, built, meshes=meshes)
    _refuses(done, out, "mirrored return")


def test_obj_import_normalises_vertex_numbering(built, tmp_path):
    """THE MEASURED FACT that decides where the vertex-order gate lives.

    Blender's OBJ importer renumbers vertices by FIRST-USE ORDER in the
    face stream. This builds two files with identical geometry and
    different vertex numbering -- `v` lines swapped, every face
    reference remapped -- and proves they import to the same polygon
    index stream.

    So a post-import comparison cannot see a reorder that arrived
    through OBJ, and `dcc_ingest` does not claim it does. The real gate
    is host-side, in `factory/dcc/wrap.py` and `factory/dcc/zbrush.py`,
    which read the returned FILE before anything imports it.

    An earlier version of this file asserted the ingest REFUSED a
    renumbered mesh. It did not, and it could not; the fixture was
    testing a check the format had already erased.
    """
    def renumber(text: str) -> str:
        lines = text.splitlines()
        vertex_rows = [i for i, line in enumerate(lines)
                       if line.startswith("v ")]
        assert len(vertex_rows) >= 2
        last, second_last = vertex_rows[-1], vertex_rows[-2]
        lines[last], lines[second_last] = lines[second_last], lines[last]
        high, low = len(vertex_rows), len(vertex_rows) - 1
        swap = {str(high): str(low), str(low): str(high)}
        rows = []
        for line in lines:
            if line.startswith("f "):
                parts = line.split()
                rows.append(" ".join(
                    [parts[0]] + [swap.get(p, p) for p in parts[1:]]))
            else:
                rows.append(line)
        return "\n".join(rows) + "\n"

    original = built / "scene" / "body.obj"
    renumbered = _mutate(built, tmp_path / "reorder", "body", renumber)
    assert renumbered.read_text(encoding="utf-8") != \
        original.read_text(encoding="utf-8"), "the fixture changed nothing"

    probe = tmp_path / "probe.py"
    probe.write_text(
        "import bpy, sys, json, hashlib\n"
        "out = []\n"
        "for path in sys.argv[sys.argv.index('--') + 1:]:\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    bpy.ops.wm.obj_import(filepath=path)\n"
        "    for o in bpy.data.objects:\n"
        "        if o.type != 'MESH':\n"
        "            continue\n"
        "        rows = ['vertices %d' % len(o.data.vertices)]\n"
        "        rows += [' '.join(str(i) for i in p.vertices)\n"
        "                 for p in o.data.polygons]\n"
        "        out.append(hashlib.sha256(\n"
        "            '\\n'.join(rows).encode()).hexdigest())\n"
        "print('DIGESTS' + json.dumps(out))\n",
        encoding="utf-8", newline="\n")
    done = _run_blender(probe, original, renumbered)
    assert done.returncode == 0, done.stderr[-2000:]
    line = [l for l in done.stdout.splitlines() if l.startswith("DIGESTS")]
    assert line, done.stdout[-2000:]
    digests = json.loads(line[0][len("DIGESTS"):])
    assert len(digests) == 2
    assert digests[0] == digests[1], (
        "the importer did NOT normalise numbering; if this ever fails, "
        "the vertex-order check can move back into the Blender stage")


def test_a_changed_vertex_count_under_preserved_is_refused(built, tmp_path):
    """What DOES survive an OBJ import, and is therefore checkable."""
    def drop_a_face(text: str) -> str:
        lines = [l for l in text.splitlines()]
        faces = [i for i, l in enumerate(lines) if l.startswith("f ")]
        assert len(faces) >= 2, "need two faces to drop one"
        del lines[faces[-1]]
        return "\n".join(lines) + "\n"

    meshes = {name: built / "scene" / f"{name}.obj" for name in OWNERS}
    meshes["body"] = _mutate(built, tmp_path / "fewer", "body", drop_a_face)
    done, out, _ = _ingest(tmp_path, built, meshes=meshes)
    _refuses(done, out, "changed vertex or polygon count")
    assert "PRESERVED" in done.stderr


def test_an_authorization_that_does_not_forbid_unity_is_refused(
        built, tmp_path):
    """EVALUATION_ONLY output may not reach Unity, publishing or the
    headset, and the authorization has to SAY so."""
    authorization = _authorization(tmp_path, built)
    document = json.loads(authorization.read_text(encoding="utf-8"))
    document["forbidden_downstream"] = ["publish"]
    authorization.write_text(json.dumps(document), encoding="utf-8",
                             newline="\n")
    done, out, _ = _ingest(tmp_path, built, authorization=authorization)
    _refuses(done, out, "evaluation scope not carried")
    assert "unity" in done.stderr


def test_an_authorization_from_somewhere_else_is_refused(built, tmp_path):
    """Not produced by authorize_ingest."""
    authorization = tmp_path / "hand-written.json"
    authorization.write_text(json.dumps({"operation_id": "op-x"}),
                             encoding="utf-8", newline="\n")
    done, out, _ = _ingest(tmp_path, built, authorization=authorization)
    _refuses(done, out, "hand-written authorization")


def test_an_import_of_nothing_is_a_refusal_not_a_success(built, tmp_path):
    authorization = _authorization(tmp_path, built)
    document = json.loads(authorization.read_text(encoding="utf-8"))
    for row in document["expected_artifacts"]:
        row["path"] = row["path"].replace(".obj", ".png")
    authorization.write_text(json.dumps(document), encoding="utf-8",
                             newline="\n")
    done, out, _ = _ingest(tmp_path, built, authorization=authorization)
    _refuses(done, out, "imported nothing")
