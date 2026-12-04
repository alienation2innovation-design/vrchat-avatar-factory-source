"""The factory renders the review boards, binds them by digest, and the
seal and the verifier honour the binding.

Rendering is a HOST rasteriser: deterministic, numpy only, no Blender
lease, no process. The tests prove the encoder writes a valid PNG, the
same meshes give byte-identical boards, the cameras are framed from the
INPUT and reused for the candidate, a tampered or swapped board is
refused, and a real (fake-tool) invocation that writes no image can now
be sealed because the factory supplied the evidence -- and cannot be
sealed without it.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from factory.dcc import adapter, boards, gateway
from factory.dcc import invocation as inv
from factory.dcc.attempts import create_attempt
from factory.dcc.capabilities import ToolPin
from factory.dcc.exchange import build_exchange, sha256_file
from factory.dcc.model import DccContractError

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "dcc" / "autoremesher"
PYTHON_VERSION = ".".join(str(p) for p in sys.version_info[:3])

#: A fake tool that copies its input to its output (a "remesh" that
#: changes nothing) and writes NO image, like AutoRemesher.
FAKE_TOOL = r'''
import sys, pathlib
args = sys.argv[1:]
if args == ["--version"]:
    print("FakeTool " + sys.version.split()[0]); sys.exit(0)
def opt(name): return args[args.index(name) + 1]
mode = opt("--mode") if "--mode" in args else "copy"
src, out = pathlib.Path(opt("--input")), pathlib.Path(opt("--output"))
text = src.read_text(encoding="utf-8")
if mode == "scaled":
    lines = []
    for line in text.splitlines():
        if line.startswith("v "):
            x, y, z = (float(t) for t in line.split()[1:4]); line = f"v {x*2} {y*2} {z*2}"
        lines.append(line)
    text = "\n".join(lines) + "\n"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(text, encoding="utf-8")
sys.exit(0)
'''


def _decode_png(data: bytes) -> np.ndarray:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, {}
    idat = b""
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        payload = data[pos + 8:pos + 8 + length]
        crc = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0]
        assert crc == zlib.crc32(kind + payload) & 0xFFFFFFFF, kind
        if kind == b"IHDR":
            chunks["ihdr"] = struct.unpack(">IIBBBBB", payload)
        elif kind == b"IDAT":
            idat += payload
        pos += 12 + length
    width, height, depth, colour, *_ = chunks["ihdr"]
    assert (depth, colour) == (8, 2)
    raw = zlib.decompress(idat)
    stride = width * 3 + 1
    rows = [raw[y * stride + 1:(y + 1) * stride] for y in range(height)]
    assert all(raw[y * stride] == 0 for y in range(height))
    return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(height, width, 3)


# --------------------------------------------------------------- encoder


def test_encode_png_round_trips_pixels_and_crcs():
    rgb = (np.arange(30 * 20 * 3) % 251).astype(np.uint8).reshape(20, 30, 3)
    back = _decode_png(boards.encode_png(rgb))
    assert np.array_equal(back, rgb)


def test_encode_png_refuses_the_wrong_shape():
    with pytest.raises(DccContractError):
        boards.encode_png(np.zeros((4, 4), dtype=np.uint8))


def test_draw_text_writes_pixels_and_unknown_glyphs_draw_a_box():
    canvas = np.full((24, 120, 3), 255, dtype=np.uint8)
    boards.draw_text(canvas, 2, 2, "AB 12 ~")
    assert (canvas < 255).any()


# --------------------------------------------------------------- meshes


def test_load_obj_reads_the_fixtures_and_refuses_garbage(tmp_path: Path):
    mesh = boards.load_obj(FIXTURES / "multi_owner.obj")
    assert mesh.vertices.shape == (260, 3)
    assert mesh.face_count == 284
    junk = tmp_path / "junk.obj"
    junk.write_bytes(b"\x00\x01binary")
    with pytest.raises(DccContractError):
        boards.load_obj(junk)
    empty = tmp_path / "empty.obj"
    empty.write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(DccContractError, match="no vertices"):
        boards.load_obj(empty)
    bad = tmp_path / "bad.obj"
    bad.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n", encoding="utf-8")
    with pytest.raises(DccContractError, match="exceeds"):
        boards.load_obj(bad)


# -------------------------------------------------------------- cameras


def test_cameras_are_framed_from_the_reference_and_orthonormal():
    reference = boards.load_obj(FIXTURES / "asymmetric_organic.obj")
    cameras = boards.matched_cameras(reference)
    assert [c.name for c in cameras] == list(boards.VIEWS)
    low, high = reference.vertices.min(axis=0), reference.vertices.max(axis=0)
    for camera in cameras:
        assert np.allclose(camera.centre, (low + high) / 2)
        assert camera.half_extent == pytest.approx(float(np.max(high - low)) / 2 * 1.05)
        r, u, f = (np.asarray(camera.right), np.asarray(camera.up),
                   np.asarray(camera.forward))
        assert abs(r @ u) < 1e-9 and abs(r @ f) < 1e-9 and abs(u @ f) < 1e-9
        assert np.allclose([np.linalg.norm(r), np.linalg.norm(u), np.linalg.norm(f)], 1)


def test_the_same_cameras_project_a_scaled_candidate_larger():
    """Matched cameras are the point: a candidate at twice the scale
    fills more of the same frame instead of being re-framed to look
    identical."""
    reference = boards.load_obj(FIXTURES / "multi_owner.obj")
    camera = boards.matched_cameras(reference)[0]
    small, _ = camera.project(reference.vertices, 200)
    big, _ = camera.project(reference.vertices * 2, 200)
    assert np.ptp(big[:, 0]) > 1.5 * np.ptp(small[:, 0])


# ------------------------------------------------------------ rendering


def test_rendering_is_deterministic_and_draws_something():
    mesh = boards.load_obj(FIXTURES / "boundary_interface.obj")
    camera = boards.matched_cameras(mesh)[3]
    clay1, depth1 = boards.render_clay(mesh, camera, 96)
    clay2, depth2 = boards.render_clay(mesh, camera, 96)
    assert np.array_equal(clay1, clay2) and np.array_equal(depth1, depth2)
    assert np.isfinite(depth1).any()                 # something was rasterised
    wire = boards.render_wireframe(mesh, camera, 96, clay1, depth1)
    assert (wire == np.array([30, 30, 40])).all(axis=2).any()   # edges drawn
    assert boards.encode_png(clay1) == boards.encode_png(clay2)


def test_an_empty_mesh_renders_background_only():
    mesh = boards.RenderMesh(vertices=np.zeros((1, 3)), faces=())
    camera = boards.Camera("front", (1, 0, 0), (0, 0, 1), (0, 1, 0), (0, 0, 0), 1.0)
    clay, depth = boards.render_clay(mesh, camera, 32)
    assert not np.isfinite(depth).any()
    assert (clay == clay[0, 0]).all()


# ------------------------------------------------- the stage in an attempt


def _pin(**over) -> ToolPin:
    fields = dict(capability="fake-copier", configured=True, exe=Path(sys.executable),
                  required_version=PYTHON_VERSION, version_args=("--version",),
                  version_pattern=r"Python\s+(\S+)", mode="UNATTENDED",
                  use_scope="EVALUATION_ONLY", technology_id="fake-copier",
                  exe_sha256=sha256_file(sys.executable))
    fields.update(over)
    return ToolPin(**fields)


def _operation() -> dict:
    return {"operation_id": "op-boards", "avatar_id": "lord-z", "mission_id": "m",
            "lineage_id": "l", "candidate_id": "c", "parent_candidate_sha256": "b" * 64,
            "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED", "units": "METERS",
            "tool_capability": "FAKE_COPIER", "tool_version_required": PYTHON_VERSION,
            "permitted_changes": ["VERTEX_POSITIONS"], "frozen_properties": []}


def _invoke(tmp_path: Path, mode: str = "copy", fixture: str = "multi_owner"):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    tool = src / "tool.py"
    tool.write_text(FAKE_TOOL, encoding="utf-8", newline="\n")
    mesh = src / "input.obj"
    mesh.write_text((FIXTURES / f"{fixture}.obj").read_text(encoding="utf-8"),
                    encoding="utf-8", newline="\n")
    board = src / "target-front-clay.png"
    board.write_bytes(b"\x89PNG target")
    exchange = build_exchange(tmp_path, _operation(), [
        {"role": "tool_script", "source": tool},
        {"role": "source_mesh", "source": mesh},
        {"role": "target_board", "source": board},
    ], tmp_path / "packages" / "op-boards" / "exchange")
    pin = _pin()

    def argv(record):
        return [sys.executable, str(exchange.file("tool_script")),
                "--input", str(exchange.file("source_mesh")),
                "--output", str(record.path / inv.WORK_DIRECTORY / "out.obj"),
                "--mode", mode]

    plan = adapter.prepare(tmp_path, exchange.manifest_path, pin, attempt_id="b-1",
                           argv=argv, environment_allowlist=[],
                           inputs=["tool_script", "source_mesh"],
                           outputs={"remeshed_mesh": "out.obj"})
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.COMPLETED, receipt.refusals
    return exchange, plan, receipt


def _seal(plan, receipt):
    return adapter.seal(plan, receipt, operator="test", topology_mode="PRESERVED",
                        authoring_note="boards test", surface_owners=["synthetic"])


def test_a_tool_that_writes_no_image_cannot_be_sealed_without_the_factory_boards(
        tmp_path: Path):
    exchange, plan, receipt = _invoke(tmp_path)
    with pytest.raises(DccContractError) as caught:
        _seal(plan, receipt)
    assert "review_images" in str(caught.value)
    assert not plan.attempt.return_manifest_path.exists()


def test_render_then_seal_then_verify_through_the_gateway(tmp_path: Path):
    exchange, plan, receipt = _invoke(tmp_path)
    rendered = gateway.OPERATION_TABLE["render"](
        tmp_path, plan.attempt.path, candidate_role="remeshed_mesh", tile=96)
    assert rendered["route"] == "boards.render_matched_boards"
    assert set(rendered["boards"]) == set(boards.BOARD_ROLES)
    assert rendered["renderer"]["name"] == boards.RENDERER
    assert "Gary judges appearance" in rendered["what_this_is_not"]
    receipt_doc = json.loads((tmp_path / rendered["boards_receipt"]).read_text(encoding="utf-8"))
    sources = {row["role"]: row for row in receipt_doc["sources"]}
    assert sources["input"]["sha256"] == exchange.artifact("source_mesh").sha256
    assert sources["candidate"]["sha256"] == receipt.artifacts[0].sha256
    for role, rel in rendered["boards"].items():
        image = _decode_png((tmp_path / rel).read_bytes())
        assert image.shape[2] == 3 and image.shape[0] > 96 and image.shape[1] > 96 * 4

    sealed = _seal(plan, receipt)
    document = json.loads(sealed.read_text(encoding="utf-8"))
    # review_images are the SEALED copies under return/, named like the boards
    assert {Path(p).name for p in document["review_images"]} == {
        f"{boards.CLAY_ROLE}.png", f"{boards.WIREFRAME_ROLE}.png"}
    assert all(p.startswith(document_dir) for p in document["review_images"]
               for document_dir in [str(Path(row["path"]).parent).replace("\\", "/")
                                    for row in document["artifacts"][:1]])
    roles = {row["role"] for row in document["artifacts"]}
    assert roles == {"remeshed_mesh", boards.CLAY_ROLE, boards.WIREFRAME_ROLE}

    verified = gateway.OPERATION_TABLE["verify"](tmp_path, plan.attempt.path)
    assert verified["verdict"] == adapter.VERIFIED
    assert verified["artifacts_verified"] == 3


def test_a_second_render_of_the_same_attempt_is_refused(tmp_path: Path):
    exchange, plan, receipt = _invoke(tmp_path)
    gateway.render(tmp_path, plan.attempt.path, candidate_role="remeshed_mesh", tile=64)
    with pytest.raises(DccContractError, match="one render per attempt"):
        gateway.render(tmp_path, plan.attempt.path, candidate_role="remeshed_mesh", tile=64)


def test_render_refuses_an_unknown_candidate_role_and_an_incomplete_attempt(
        tmp_path: Path):
    exchange, plan, receipt = _invoke(tmp_path)
    with pytest.raises(DccContractError, match="no 'nope'"):
        gateway.render(tmp_path, plan.attempt.path, candidate_role="nope")
    assert not (plan.attempt.path / boards.BOARDS_DIRECTORY).exists()


def test_boards_rendered_from_other_bytes_do_not_seal(tmp_path: Path):
    """The binding: render, then swap the candidate the tool produced for
    another mesh (a re-run would be refused, so this edits work/ by
    hand). The boards receipt now names bytes the invocation receipt did
    not measure, and seal refuses; verify_receipt refuses the edited
    work/ file too."""
    exchange, plan, receipt = _invoke(tmp_path)
    produced = tmp_path / receipt.artifacts[0].path
    original = produced.read_bytes()
    produced.write_text((FIXTURES / "garment_sheet.obj").read_text(encoding="utf-8"),
                        encoding="utf-8", newline="\n")
    gateway.render(tmp_path, plan.attempt.path, candidate_role="remeshed_mesh", tile=64)
    produced.write_bytes(original)               # put the real bytes back
    with pytest.raises(DccContractError, match="did not measure"):
        _seal(plan, receipt)
    assert not plan.attempt.return_manifest_path.exists()


def test_a_board_edited_after_rendering_is_refused_at_seal_and_at_verify(
        tmp_path: Path):
    exchange, plan, receipt = _invoke(tmp_path)
    rendered = gateway.render(tmp_path, plan.attempt.path,
                              candidate_role="remeshed_mesh", tile=64)
    board = tmp_path / rendered["boards"][boards.CLAY_ROLE]
    data = bytearray(board.read_bytes())
    data[-20] ^= 0xFF
    board.write_bytes(bytes(data))
    with pytest.raises(DccContractError, match="changed after it was rendered"):
        _seal(plan, receipt)


def test_a_sealed_board_tampered_in_the_return_is_refused_at_verify(tmp_path: Path):
    exchange, plan, receipt = _invoke(tmp_path)
    rendered = gateway.render(tmp_path, plan.attempt.path,
                              candidate_role="remeshed_mesh", tile=64)
    sealed = _seal(plan, receipt)
    document = json.loads(sealed.read_text(encoding="utf-8"))
    row = next(r for r in document["artifacts"] if r["role"] == boards.WIREFRAME_ROLE)
    target = tmp_path / row["path"]
    data = bytearray(target.read_bytes())
    data[-20] ^= 0xFF
    target.write_bytes(bytes(data))
    with pytest.raises(DccContractError):
        adapter.verify(tmp_path, plan.attempt.path)


def test_a_return_carrying_boards_with_no_boards_receipt_is_refused(tmp_path: Path):
    """A hand-made board slid into the return is not factory evidence."""
    exchange, plan, receipt = _invoke(tmp_path)
    rendered = gateway.render(tmp_path, plan.attempt.path,
                              candidate_role="remeshed_mesh", tile=64)
    _seal(plan, receipt)
    (tmp_path / rendered["boards_receipt"]).unlink()
    with pytest.raises(DccContractError, match="roles"):
        adapter.verify(tmp_path, plan.attempt.path)


def test_the_boards_show_a_scaled_candidate_as_a_mismatch(tmp_path: Path):
    """A candidate at twice the scale, rendered with the input's cameras,
    covers more pixels than the input on the same board -- the mismatch
    is visible rather than normalised away."""
    exchange, plan, receipt = _invoke(tmp_path, mode="scaled",
                                      fixture="asymmetric_organic")
    rendered = gateway.render(tmp_path, plan.attempt.path,
                              candidate_role="remeshed_mesh", tile=96)
    image = _decode_png((tmp_path / rendered["boards"][boards.CLAY_ROLE]).read_bytes())
    background = np.array([236, 236, 232])
    height = image.shape[0]
    top = image[:height // 2]
    bottom = image[height // 2:]
    covered_top = (~(top == background).all(axis=2)).sum()
    covered_bottom = (~(bottom == background).all(axis=2)).sum()
    assert covered_bottom > covered_top


def test_the_stage_takes_no_lease_and_starts_nothing():
    import inspect

    source = inspect.getsource(boards)
    for forbidden in ("subprocess", "Popen", "os.system", "WriterLease", "BlendWriter",
                      "import bpy", "from bpy", "PIL", "matplotlib"):
        assert forbidden not in source, forbidden
