"""The render itself.

Everything that can be checked without launching Blender is checked
without launching Blender: the analytic projection, the alpha-versus-
projection comparison, the framing report, and the fact that the
ACCEPTED cameras are the only ones consulted.

The end-to-end test needs the real pinned executable and is marked
`blender`. It SKIPS when that executable is absent -- never faked,
never forced.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from afgen_render_support import uv_sphere

needs_blender = pytest.mark.blender


def _blender_missing(module) -> bool:
    return not module.blender_available()


# ---------------------------------------------------------------------
# Cameras: ACCEPTED only, never refitted, never rejected
# ---------------------------------------------------------------------


def test_all_four_accepted_cameras_are_available(module):
    from factory.rc1g import posecamera
    data = posecamera.load_pose_cameras()
    for view in module.VIEW_ORDER:
        record = posecamera.pose_camera_for(view, data)
        assert record["status"] != "EXCLUDED_FROM_METRIC_GATE"


def test_the_module_never_fits_a_camera(module):
    """This lane consumes cameras. A call into the fitting machinery
    would be refitting a camera by another name.

    Read as CODE, not as text: this module's own docstring names the
    things it must not do, and a substring search cannot tell a call
    from an explanation of why the call is not made.
    """
    from afgen_render_support import attribute_chains, code_strings

    called = {chain.rsplit(".", 1)[-1]
              for chain in attribute_chains(module)}
    assert not called & {"fit_pose", "calibrate_view", "calibrate_all",
                         "write_pose_cameras"}
    assert "reference_cameras.json" not in code_strings(module)
    assert "factory/rc1g/data/pose_cameras.json" in " ".join(
        code_strings(module))


def test_the_module_does_not_call_the_wave_g_renderer(module):
    """`rc1g_challenger_render.build_boards` carries a live off-by-one
    path join that blocks every Wave-G lane's boards. The idiom was
    taken; the code was not."""
    from afgen_render_support import code_strings, imported_modules

    imported = imported_modules(module)
    assert not any(name.startswith(("rc1g_challenger_render",
                                    "rc1g_ear_evidence",
                                    "rc1g_render_review"))
                   for name in imported)
    # nor does it drive the procedural head's region set
    assert "AF_RC1_FELINE_REGION_DIR" not in code_strings(module)


def test_no_board_path_is_built_by_walking_up_from_the_output(module):
    """The defect this lane must not inherit is a path built by
    climbing out of the output directory. Ours are absolute or resolved
    against an explicit root."""
    from afgen_render_support import attribute_chains

    for chain in attribute_chains(module):
        assert not chain.endswith("parent.parent"), chain


def test_the_blender_child_never_imports_the_procedural_pipeline(
        module):
    """Blender is handed plain verts and faces. If the child imported
    the procedural head, the renderer would be hard-wired to it exactly
    the way Wave G's was."""
    import ast

    source = Path(module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    child = [node for node in ast.walk(tree)
             if isinstance(node, ast.FunctionDef)
             and node.name == "_render_in_blender"][0]
    imported = set()
    for node in ast.walk(child):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert imported == {"bpy", "mathutils", "factory.rc1.camera"}


# ---------------------------------------------------------------------
# The analytic projection, with no Blender at all
# ---------------------------------------------------------------------


def test_the_analytic_mask_takes_plain_verts_and_faces(module,
                                                       fixture_mesh,
                                                       fixture_placement):
    """The seam that makes this possible: an imported neural mesh feeds
    the projection with zero coupling to the procedural parameter
    space."""
    from factory.rc1g import posecamera

    record = posecamera.pose_camera_for("sheet_front")
    world = module.apply_transform(fixture_mesh["verts"],
                                   fixture_placement["matrix"])
    mask = module.analytic_mask(record, world, fixture_mesh["faces"])
    assert mask.dtype == bool
    assert mask.shape == tuple(record["frame"]["grid"])
    assert mask.any()


def test_the_framing_report_states_overflow_rather_than_fixing_it(
        module, fixture_mesh, fixture_placement):
    from factory.rc1g import posecamera

    record = posecamera.pose_camera_for("sheet_front")
    world = module.apply_transform(fixture_mesh["verts"],
                                   fixture_placement["matrix"])
    report = module.framing_report(record, world)
    assert 0.0 <= report["vertices_in_frame_fraction"] <= 1.0
    assert isinstance(report["fits_in_frame"], bool)
    assert "never scaled to fit" in report["note"]


def test_a_mirrored_candidate_projects_to_a_different_mask(module,
                                                           fixture_mesh):
    """Proof that the mirror is VISIBLE and not merely recorded: the
    front-view silhouette itself changes."""
    from afgen_render_support import mirrored
    from factory.rc1g import posecamera

    record = posecamera.pose_camera_for("sheet_front")
    upright = module.normalize(fixture_mesh["verts"],
                               fixture_mesh["faces"])
    flipped = mirrored(fixture_mesh)
    reversed_ = module.normalize(flipped["verts"], flipped["faces"])
    a = module.analytic_mask(
        record, module.apply_transform(fixture_mesh["verts"],
                                       upright["matrix"]),
        fixture_mesh["faces"])
    b = module.analytic_mask(
        record, module.apply_transform(flipped["verts"],
                                       reversed_["matrix"]),
        flipped["faces"])
    assert not np.array_equal(a, b)


def test_downsample_matches_the_frozen_area_rule(module):
    from factory.rc1g import refcamera
    mask = np.zeros((16, 16), dtype=bool)
    mask[2:11, 3:14] = True
    assert np.array_equal(module._downsample(mask, 4, 4),
                          refcamera._downsample(mask, 4, 4))


def test_an_rgb_png_is_refused_as_silhouette_evidence(module,
                                                      tmp_path):
    """The silhouette comes from ALPHA. The Workbench background is a
    vertical GRADIENT, so an RGB render carries no usable cut."""
    from factory.rc1 import pngio
    from factory.rc1g import posecamera

    path = tmp_path / "rgb.png"
    pngio.write_png(path, np.zeros((8, 8, 3), dtype=np.uint8))
    record = posecamera.pose_camera_for("sheet_front")
    verts, faces = uv_sphere()
    with pytest.raises(module.RenderRefused) as excinfo:
        module.render_agreement(path, record, verts, faces)
    assert "ALPHA" in str(excinfo.value)


def test_render_agreement_is_named_as_a_self_check_not_a_score(module,
                                                               tmp_path):
    from factory.rc1g import posecamera

    record = posecamera.pose_camera_for("sheet_front")
    grid_h, grid_w = record["frame"]["grid"]
    image = np.zeros((grid_h, grid_w, 4), dtype=np.uint8)
    path = tmp_path / "empty.png"
    # write RGBA by hand: pngio.write_png only emits RGB
    _write_rgba(path, image)
    verts, faces = uv_sphere(radius=0.01,
                             centre=(0.0, 0.0, 1.63))
    check = module.render_agreement(path, record, verts, faces)
    assert "NOT a similarity score" in check["what_it_means"]


def _write_rgba(path: Path, image: np.ndarray) -> Path:
    import struct
    import zlib

    height, width = image.shape[:2]
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    rows = np.zeros((height, width * 4 + 1), dtype=np.uint8)
    rows[:, 1:] = image.reshape(height, width * 4)

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload)
                              & 0xFFFFFFFF))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
                     + chunk(b"IEND", b""))
    return path


# ---------------------------------------------------------------------
# End to end, with the real pinned Blender
# ---------------------------------------------------------------------


@needs_blender
def test_the_fixture_renders_to_four_non_empty_pngs(module, tmp_path,
                                                    fixture_path):
    if _blender_missing(module):
        pytest.skip("the pinned Blender executable is absent")

    from factory.rc1 import pngio

    candidate = module.prepare_candidate(
        fixture_path, key="candidate_a", title="CANDIDATE A",
        expect_heavier_side="LEFT")
    manifest = module.render_candidates(
        [candidate], tmp_path, prefix="t_",
        model_id="fixture", weights_digest="NONE", seed="NONE",
        include_reference=False, include_procedural=False)

    assert set(manifest["boards"]) == set(module.VIEW_ORDER)
    for view in module.VIEW_ORDER:
        board = tmp_path / manifest["boards"][view]["path"]
        assert board.exists() and board.stat().st_size > 0
        image = pngio.read_png(board)
        assert image.ndim == 3 and image.shape[2] >= 3
        # not a flat field of background
        assert len(np.unique(image.reshape(-1, image.shape[2])
                             [:, :3])) > 8


@needs_blender
def test_the_rendered_alpha_reproduces_the_analytic_projection(
        module, tmp_path, fixture_path):
    """A render that does not reproduce its own measurement is
    reported, never quietly shown."""
    if _blender_missing(module):
        pytest.skip("the pinned Blender executable is absent")

    candidate = module.prepare_candidate(
        fixture_path, key="candidate_a", title="CANDIDATE A",
        expect_heavier_side="LEFT")
    manifest = module.render_candidates(
        [candidate], tmp_path, prefix="t_", model_id="fixture",
        weights_digest="NONE", seed="NONE",
        include_reference=False, include_procedural=False)
    for view in module.VIEW_ORDER:
        iou = manifest["render_agreement"]["candidate_a"][view][
            "iou_vs_analytic"]
        assert iou > 0.98, f"{view} render disagrees with its own " \
                           f"projection at IoU {iou}"


@needs_blender
def test_blender_and_the_pure_reader_agree_on_the_fixture(module,
                                                          tmp_path,
                                                          fixture_path):
    """Two importers is two chances to be wrong. The pure reader exists
    so this suite runs without Blender, so it must be checked against
    the real one rather than trusted."""
    if _blender_missing(module):
        pytest.skip("the pinned Blender executable is absent")

    script = tmp_path / "probe.py"
    out = tmp_path / "bpy_verts.npy"
    script.write_text(
        "import bpy, numpy as np\n"
        "for o in list(bpy.data.objects):\n"
        "    bpy.data.objects.remove(o, do_unlink=True)\n"
        f"bpy.ops.import_scene.gltf(filepath=r'{fixture_path}')\n"
        "rows = []\n"
        "for o in bpy.data.objects:\n"
        "    if o.type == 'MESH':\n"
        "        for v in o.data.vertices:\n"
        "            rows.append(tuple(o.matrix_world @ v.co))\n"
        f"np.save(r'{out}', np.asarray(rows, dtype=np.float64))\n",
        encoding="utf-8")
    import subprocess
    proc = subprocess.run(
        [module._blender_exe(), "--background", "--factory-startup",
         "--python", str(script)],
        capture_output=True, text=True, timeout=600)
    assert out.exists(), proc.stderr[-2000:]

    from_bpy = np.load(out)
    from_reader = module.read_glb(fixture_path)["verts"]
    assert from_bpy.shape == from_reader.shape
    assert np.allclose(np.sort(from_bpy, axis=0),
                       np.sort(from_reader, axis=0), atol=1e-6)


@needs_blender
def test_boards_carry_every_column_supplied(module, tmp_path,
                                            fixture_path):
    """Two candidates plus the reference and the procedural baseline is
    four columns, and all four must survive to the board."""
    if _blender_missing(module):
        pytest.skip("the pinned Blender executable is absent")

    first = module.prepare_candidate(
        fixture_path, key="candidate_a", title="CANDIDATE A")
    second = module.prepare_candidate(
        fixture_path, key="candidate_b", title="CANDIDATE B")
    manifest = module.render_candidates(
        [first, second], tmp_path, prefix="t_", model_id="fixture",
        weights_digest="NONE", seed="NONE",
        include_reference=True, include_procedural=True)
    columns = manifest["boards"]["sheet_front"]["columns"]
    assert columns == ["REFERENCE", "CURRENT PROCEDURAL BEERUZ",
                       "CANDIDATE A", "CANDIDATE B"]


@needs_blender
def test_the_manifest_proves_the_excluded_image_was_not_an_input(
        module, tmp_path, fixture_path):
    if _blender_missing(module):
        pytest.skip("the pinned Blender executable is absent")

    candidate = module.prepare_candidate(
        fixture_path, key="candidate_a", title="CANDIDATE A")
    manifest = module.render_candidates(
        [candidate], tmp_path, prefix="t_", model_id="fixture",
        weights_digest="NONE", seed="NONE")
    proof = manifest["reference"]
    assert proof["excluded_was_an_input"] is False
    assert module.EXCLUDED_REFERENCE_SHA256 not in proof[
        "design_target_sha256"]
    assert manifest["rejected_cameras_used"] is False
    assert manifest["refitted_cameras_used"] is False
    assert manifest["beautified"] is False
    assert manifest["approves"].startswith("NOTHING")


@needs_blender
def test_the_manifest_holds_no_absolute_path(module, tmp_path,
                                             fixture_path):
    """A manifest whose digest changes because someone chose a
    different --out is not replayable evidence. The broker resolves
    required_outputs against the MAIN repo root while a worker renders
    inside its worktree, so the same run genuinely does happen at two
    roots -- and both must produce the same manifest bytes."""
    if _blender_missing(module):
        pytest.skip("the pinned Blender executable is absent")

    candidate = module.prepare_candidate(
        fixture_path, key="candidate_a", title="CANDIDATE A")
    first = tmp_path / "root_one"
    second = tmp_path / "root_two"
    for out in (first, second):
        module.render_candidates(
            [candidate], out, prefix="t_", model_id="fixture",
            weights_digest="NONE", seed="NONE",
            include_reference=False, include_procedural=False)

    a = (first / "render_manifest.json").read_bytes()
    b = (second / "render_manifest.json").read_bytes()
    assert a == b, "the manifest is not independent of its output root"

    text = a.decode("utf-8")
    for fragment in (str(tmp_path).replace("\\", "\\\\"),
                     str(tmp_path).replace("\\", "/"), "root_one"):
        assert fragment not in text, fragment


@needs_blender
def test_every_candidate_records_usable_as_training_data(
        module, tmp_path, fixture_path):
    """It is recorded at generation time because it cannot be
    reconstructed later, so it belongs on the candidate and not only on
    the run."""
    if _blender_missing(module):
        pytest.skip("the pinned Blender executable is absent")

    candidate = module.prepare_candidate(
        fixture_path, key="candidate_a", title="CANDIDATE A")
    manifest = module.render_candidates(
        [candidate], tmp_path, prefix="t_", model_id="fixture",
        weights_digest="NONE", seed="NONE",
        usable_as_training_data=False,
        include_reference=False, include_procedural=False)
    for record in manifest["candidates"]:
        assert record["usable_as_training_data"] is False
    assert manifest["generator"]["usable_as_training_data"] is False
    assert "NOT DETERMINISTIC" in manifest["generator"]["determinism"]


# ---------------------------------------------------------------------
# The committed evidence in this lane's own namespace
# ---------------------------------------------------------------------


NAMESPACE = Path(__file__).resolve().parents[3] / "builds" / \
    "_agents" / "afgen-blender-render"


def test_the_required_boards_exist_in_the_output_namespace(module):
    """`builds/` is gitignored, so this is a check on the working
    tree the broker inspects, not on the commit."""
    if not (NAMESPACE / "render_manifest.json").exists():
        pytest.skip("this lane's render has not been run in this tree")
    manifest = json.loads(
        (NAMESPACE / "render_manifest.json").read_text(
            encoding="utf-8"))
    for view in module.VIEW_ORDER:
        board = NAMESPACE / f"fixture_{view}.png"
        assert board.exists()
        assert manifest["boards"][view]["path"] == board.name
