"""Matched review boards, rendered by the FACTORY from an attempt's meshes.

WHY THIS EXISTS. `schema/af-dcc-return-1` requires `review_images` and
`adapter.seal` seals exactly what an invocation's receipt measured. An
unattended tool such as AutoRemesher writes a mesh and a report and no
image, so a real run could not be sealed -- and the fix is not a weaker
schema. A return without something a human can LOOK AT is not
reviewable, and the tool is not the one to supply that evidence: a tool
that renders its own review board is a tool grading its own work. So
the factory renders the boards, from the INPUT the exchange sealed and
the CANDIDATE the receipt measured, with the SAME cameras for both, and
writes a boards receipt that binds every board to the digests it was
rendered from. `adapter.seal` then includes the boards only when that
receipt agrees with the invocation receipt, and `adapter.verify`
re-checks the binding.

WHAT A BOARD IS AND IS NOT. Clay (flat-shaded, two lights) shows form;
wireframe shows edge flow and density; both are drawn with identical
orthographic cameras framed from the INPUT's bounding box, so a scale,
a shift or an axis swap in the candidate is visible as a mismatch. They
are evidence for a person. Nothing here scores them, and a board that
exists is not an approval.

THE RENDERER IS A HOST-SIDE RASTERISER, not Blender. numpy only, a
z-buffer, flat Lambert shading, hidden-line wireframe by depth test, and
a hand-written PNG encoder and 5x7 caption font so no new dependency is
introduced and no Blender lease is taken for a picture of a synthetic
fixture. It is deterministic: the same meshes and the same size yield
byte-identical boards, asserted by test. The boards receipt names it, so
a reader never mistakes these for BRIGHT_VIVID_REVIEW renders.
"""
from __future__ import annotations

import json
import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from factory.dcc.attempts import AttemptRecord, read_attempt
from factory.dcc.exchange import repo_relative, sha256_file, write_json_exclusive
from factory.dcc.invocation import contained, utc_now
from factory.dcc.model import DccContractError

BOARDS_DIRECTORY = "boards"
BOARDS_RECEIPT_NAME = "boards-receipt.json"
BOARDS_RECEIPT_SCHEMA = "af-dcc-boards-receipt/1"
RENDERER = "factory.dcc.boards host rasteriser"
RENDERER_VERSION = 1

#: Roles end in `_board` so `attempts.seal_return` lists them as
#: review_images, the same rule the Wrap and ZBrush captures follow.
CLAY_ROLE = "clay_board"
WIREFRAME_ROLE = "wireframe_board"
BOARD_ROLES = (CLAY_ROLE, WIREFRAME_ROLE)

#: The matched views. Each is (name, right axis, up axis) in world space;
#: the depth axis is right x up. Three-quarter is built by rotation.
VIEWS = ("front", "side", "top", "three_quarter")
DEFAULT_TILE = 320

WHAT_THIS_IS_NOT = (
    "a visual approval or a score. These boards are evidence for a person "
    "to look at; Gary judges appearance by looking, and a board that "
    "exists is not an approval of what it shows")


# ------------------------------------------------------------------ png


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(
        ">I", zlib.crc32(body) & 0xFFFFFFFF)


def encode_png(rgb: np.ndarray) -> bytes:
    """RGB uint8 HxWx3 -> PNG bytes. Deterministic (fixed zlib level)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise DccContractError("encode_png takes an HxWx3 uint8 array")
    height, width = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))
    return (b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + _png_chunk(b"IDAT", zlib.compress(raw, 6))
            + _png_chunk(b"IEND", b""))


# ----------------------------------------------------------------- font

#: 5x7 glyphs, rows top to bottom, 5 bits each (MSB = left). Enough for
#: captions: A-Z, 0-9, space and a few marks. Anything else draws as a box.
_GLYPHS = {
    "A": "0E 11 11 1F 11 11 11", "B": "1E 11 11 1E 11 11 1E", "C": "0E 11 10 10 10 11 0E",
    "D": "1E 11 11 11 11 11 1E", "E": "1F 10 10 1E 10 10 1F", "F": "1F 10 10 1E 10 10 10",
    "G": "0E 11 10 17 11 11 0F", "H": "11 11 11 1F 11 11 11", "I": "0E 04 04 04 04 04 0E",
    "J": "07 02 02 02 02 12 0C", "K": "11 12 14 18 14 12 11", "L": "10 10 10 10 10 10 1F",
    "M": "11 1B 15 15 11 11 11", "N": "11 11 19 15 13 11 11", "O": "0E 11 11 11 11 11 0E",
    "P": "1E 11 11 1E 10 10 10", "Q": "0E 11 11 11 15 12 0D", "R": "1E 11 11 1E 14 12 11",
    "S": "0F 10 10 0E 01 01 1E", "T": "1F 04 04 04 04 04 04", "U": "11 11 11 11 11 11 0E",
    "V": "11 11 11 11 11 0A 04", "W": "11 11 11 15 15 15 0A", "X": "11 11 0A 04 0A 11 11",
    "Y": "11 11 11 0A 04 04 04", "Z": "1F 01 02 04 08 10 1F",
    "0": "0E 11 13 15 19 11 0E", "1": "04 0C 04 04 04 04 0E", "2": "0E 11 01 02 04 08 1F",
    "3": "1F 02 04 02 01 11 0E", "4": "02 06 0A 12 1F 02 02", "5": "1F 10 1E 01 01 11 0E",
    "6": "06 08 10 1E 11 11 0E", "7": "1F 01 02 04 08 08 08", "8": "0E 11 11 0E 11 11 0E",
    "9": "0E 11 11 0F 01 02 0C",
    " ": "00 00 00 00 00 00 00", "-": "00 00 00 1F 00 00 00", "_": "00 00 00 00 00 00 1F",
    ":": "00 04 00 00 00 04 00", ".": "00 00 00 00 00 0C 0C", "/": "01 01 02 04 08 10 10",
    "+": "00 04 04 1F 04 04 00", "=": "00 00 1F 00 1F 00 00", "(": "02 04 08 08 08 04 02",
    ")": "08 04 02 02 02 04 08", "%": "18 19 02 04 08 13 03", ",": "00 00 00 00 0C 04 08",
}
_BOX = "1F 11 11 11 11 11 1F"


def draw_text(canvas: np.ndarray, x: int, y: int, text: str, colour=(20, 20, 20),
              scale: int = 2) -> None:
    """Draw upper-cased text at (x, y) with the 5x7 font, in place."""
    height, width = canvas.shape[:2]
    cursor = x
    for char in text.upper():
        rows = (_GLYPHS.get(char) or _BOX).split()
        for r, row in enumerate(rows):
            bits = int(row, 16)
            for c in range(5):
                if bits & (0x10 >> c):
                    y0, x0 = y + r * scale, cursor + c * scale
                    y1, x1 = min(height, y0 + scale), min(width, x0 + scale)
                    if y0 < height and x0 < width:
                        canvas[y0:y1, x0:x1] = colour
        cursor += 6 * scale


# --------------------------------------------------------------- meshes


@dataclass(frozen=True)
class RenderMesh:
    vertices: np.ndarray            # (n, 3) float64
    faces: tuple[tuple[int, ...], ...]

    @property
    def face_count(self) -> int:
        return len(self.faces)


def load_mesh(path) -> RenderMesh:
    """A mesh to render, by suffix: `.obj` through `load_obj`, `.glb` /
    `.gltf` through `factory.dcc.gltf.read_gltf` with every primitive's
    WORLD-space triangles concatenated (node transforms applied, so the
    board shows the scene as placed)."""
    source = Path(path)
    if source.suffix.lower() in (".glb", ".gltf"):
        from factory.dcc import gltf as gltf_mod

        scene = gltf_mod.read_gltf(source)
        vertices, faces, base = [], [], 0
        for primitive in scene.primitives:
            vertices.append(np.asarray(primitive.positions, dtype=np.float64))
            faces.extend(tuple(int(i) + base for i in tri) for tri in primitive.triangles)
            base += len(primitive.positions)
        if not vertices:
            raise DccContractError(f"{source} has no primitives to render")
        return RenderMesh(vertices=np.concatenate(vertices, axis=0), faces=tuple(faces))
    return load_obj(source)


def load_obj(path) -> RenderMesh:
    """`v` and `f` lines only; everything else is ignored. A file with
    no vertices or a face index out of range is refused."""
    source = Path(path)
    if not source.is_file():
        raise DccContractError(f"mesh to render does not exist: {source}")
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    try:
        text = source.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise DccContractError(f"{source} is not a text OBJ") from None
    for number, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            if len(parts) < 4:
                raise DccContractError(f"{source}:{number}: short v line")
            try:
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                raise DccContractError(f"{source}:{number}: non-numeric v line") from None
        elif parts[0] == "f":
            indices = []
            for token in parts[1:]:
                head = token.split("/")[0]
                try:
                    index = int(head)
                except ValueError:
                    raise DccContractError(f"{source}:{number}: bad face index {token!r}") from None
                if index < 0:
                    raise DccContractError(f"{source}:{number}: negative face index")
                indices.append(index - 1)
            if len(indices) < 3:
                raise DccContractError(f"{source}:{number}: face with fewer than 3 vertices")
            faces.append(tuple(indices))
    if not vertices:
        raise DccContractError(f"{source} has no vertices; nothing to render")
    array = np.asarray(vertices, dtype=np.float64)
    for face in faces:
        if max(face) >= len(vertices):
            raise DccContractError(f"{source}: face index {max(face) + 1} exceeds "
                                   f"{len(vertices)} vertices")
    return RenderMesh(vertices=array, faces=tuple(faces))


# -------------------------------------------------------------- cameras


@dataclass(frozen=True)
class Camera:
    """Orthographic. `right`, `up`, `forward` are world unit vectors; the
    frame (centre, half-extent) is shared by every mesh on a board."""

    name: str
    right: tuple[float, float, float]
    up: tuple[float, float, float]
    forward: tuple[float, float, float]
    centre: tuple[float, float, float]
    half_extent: float

    def project(self, points: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
        """World (n,3) -> pixel (n,2) float and depth (n,) float."""
        rel = points - np.asarray(self.centre)
        u = rel @ np.asarray(self.right)
        v = rel @ np.asarray(self.up)
        d = rel @ np.asarray(self.forward)
        scale = (size * 0.5 - 8) / self.half_extent
        px = size * 0.5 + u * scale
        py = size * 0.5 - v * scale
        return np.stack([px, py], axis=1), d


def _unit(v) -> tuple[float, float, float]:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n == 0:
        raise DccContractError("zero-length camera axis")
    a = a / n
    return (float(a[0]), float(a[1]), float(a[2]))


def matched_cameras(reference: RenderMesh, views: Iterable[str] = VIEWS) -> tuple[Camera, ...]:
    """Cameras framed from ONE mesh's bounding box (the input), reused
    unchanged for every mesh on the board -- that is what makes the
    boards matched."""
    low = reference.vertices.min(axis=0)
    high = reference.vertices.max(axis=0)
    centre = tuple(float(x) for x in (low + high) * 0.5)
    half = float(np.max(high - low)) * 0.5
    if not math.isfinite(half) or half <= 0:
        raise DccContractError("the reference mesh has no extent to frame")
    half *= 1.05
    bases = {
        "front": ((1, 0, 0), (0, 0, 1)),
        "side": ((0, 1, 0), (0, 0, 1)),
        "top": ((1, 0, 0), (0, 1, 0)),
    }
    cameras = []
    for view in views:
        if view == "three_quarter":
            yaw, pitch = math.radians(45.0), math.radians(30.0)
            forward = (math.cos(pitch) * math.sin(yaw), math.cos(pitch) * math.cos(yaw),
                       -math.sin(pitch))
            right = _unit(np.cross(forward, (0, 0, 1)))
            up = _unit(np.cross(right, forward))
            fwd = _unit(forward)
        elif view in bases:
            right = _unit(bases[view][0])
            up = _unit(bases[view][1])
            fwd = _unit(np.cross(right, up))
        else:
            raise DccContractError(f"unknown view {view!r}; views are {VIEWS}")
        cameras.append(Camera(name=view, right=right, up=up, forward=fwd,
                              centre=centre, half_extent=half))
    return tuple(cameras)


# ------------------------------------------------------------ rendering

_BACKGROUND = np.array([236, 236, 232], dtype=np.uint8)
_CLAY = np.array([200, 186, 168], dtype=np.float64)


def _lights(camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Key and fill directions in WORLD space, placed relative to the
    camera (from the viewer's upper left and lower right), so every view
    is lit the same way and a form reads the same on both rows."""
    right, up, forward = (np.asarray(camera.right), np.asarray(camera.up),
                          np.asarray(camera.forward))
    key = _unit(-forward * 0.75 + up * 0.55 - right * 0.4)
    fill = _unit(-forward * 0.6 - up * 0.2 + right * 0.75)
    return np.asarray(key), np.asarray(fill)


def _triangles(mesh: RenderMesh) -> np.ndarray:
    """Fan triangulation, (t, 3) int."""
    out = []
    for face in mesh.faces:
        for i in range(1, len(face) - 1):
            out.append((face[0], face[i], face[i + 1]))
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


def render_clay(mesh: RenderMesh, camera: Camera, size: int
                ) -> tuple[np.ndarray, np.ndarray]:
    """Flat-shaded clay tile and its depth buffer (smaller = nearer)."""
    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:] = _BACKGROUND
    depth = np.full((size, size), np.inf)
    if not mesh.faces:
        return canvas, depth
    tris = _triangles(mesh)
    screen, d = camera.project(mesh.vertices, size)
    a, b, c = mesh.vertices[tris[:, 0]], mesh.vertices[tris[:, 1]], mesh.vertices[tris[:, 2]]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 0
    normals[keep] /= lengths[keep][:, None]
    # two-sided: a normal facing away from the camera is flipped, so an
    # inconsistently wound fixture still reads as a solid
    facing = normals @ np.asarray(camera.forward)
    normals[facing > 0] *= -1
    key, fill = _lights(camera)
    shade = 0.30 + 0.55 * np.clip(normals @ key, 0, 1) + 0.25 * np.clip(normals @ fill, 0, 1)
    colours = np.clip(_CLAY[None, :] * shade[:, None], 0, 255)
    ys, xs = np.mgrid[0:size, 0:size]
    for t in range(len(tris)):
        if not keep[t]:
            continue
        p0, p1, p2 = screen[tris[t, 0]], screen[tris[t, 1]], screen[tris[t, 2]]
        x_min = max(int(math.floor(min(p0[0], p1[0], p2[0]))), 0)
        x_max = min(int(math.ceil(max(p0[0], p1[0], p2[0]))), size - 1)
        y_min = max(int(math.floor(min(p0[1], p1[1], p2[1]))), 0)
        y_max = min(int(math.ceil(max(p0[1], p1[1], p2[1]))), size - 1)
        if x_min > x_max or y_min > y_max:
            continue
        area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])
        if abs(area) < 1e-12:
            continue
        px = xs[y_min:y_max + 1, x_min:x_max + 1] + 0.5
        py = ys[y_min:y_max + 1, x_min:x_max + 1] + 0.5
        w0 = ((p1[0] - px) * (p2[1] - py) - (p2[0] - px) * (p1[1] - py)) / area
        w1 = ((p2[0] - px) * (p0[1] - py) - (p0[0] - px) * (p2[1] - py)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        z = w0 * d[tris[t, 0]] + w1 * d[tris[t, 1]] + w2 * d[tris[t, 2]]
        window = depth[y_min:y_max + 1, x_min:x_max + 1]
        nearer = inside & (z < window)
        window[nearer] = z[nearer]
        canvas[y_min:y_max + 1, x_min:x_max + 1][nearer] = colours[t].astype(np.uint8)
    return canvas, depth


def render_wireframe(mesh: RenderMesh, camera: Camera, size: int,
                     clay: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Polygon edges (not triangulation diagonals) over a dimmed clay,
    hidden-line by depth test against the clay pass."""
    canvas = (clay.astype(np.float64) * 0.55 + 255 * 0.45).astype(np.uint8)
    if not mesh.faces:
        return canvas
    screen, d = camera.project(mesh.vertices, size)
    edges = set()
    for face in mesh.faces:
        n = len(face)
        for i in range(n):
            a, b = face[i], face[(i + 1) % n]
            edges.add((a, b) if a < b else (b, a))
    line = np.array([30, 30, 40], dtype=np.uint8)
    tol = camera.half_extent * 0.01
    for a, b in sorted(edges):
        pa, pb = screen[a], screen[b]
        steps = int(max(abs(pb[0] - pa[0]), abs(pb[1] - pa[1]))) + 1
        ts = np.linspace(0.0, 1.0, steps + 1)
        xs = pa[0] + (pb[0] - pa[0]) * ts
        ys = pa[1] + (pb[1] - pa[1]) * ts
        zs = d[a] + (d[b] - d[a]) * ts
        ix = np.clip(xs.astype(int), 0, size - 1)
        iy = np.clip(ys.astype(int), 0, size - 1)
        visible = zs <= depth[iy, ix] + tol
        canvas[iy[visible], ix[visible]] = line
    return canvas


def _caption_strip(width: int, text: str, height: int = 22) -> np.ndarray:
    strip = np.empty((height, width, 3), dtype=np.uint8)
    strip[:] = (250, 250, 248)
    draw_text(strip, 4, 4, text, scale=2)
    return strip


def compose_board(tiles: list[list[np.ndarray]], row_labels: list[str],
                  column_labels: list[str], title: str) -> np.ndarray:
    """Rows x columns of equal tiles with captions and a title strip."""
    tile = tiles[0][0].shape[0]
    gutter = 6
    label_h = 22
    cols = len(column_labels)
    width = cols * (tile + gutter) + gutter
    rows_h = len(tiles) * (tile + label_h + gutter)
    board = np.empty((label_h * 2 + rows_h + gutter, width, 3), dtype=np.uint8)
    board[:] = (250, 250, 248)
    draw_text(board, 6, 4, title, scale=2)
    y = label_h * 2
    for r, row in enumerate(tiles):
        draw_text(board, 6, y + 4, row_labels[r], scale=2)
        y += label_h
        x = gutter
        for c, image in enumerate(row):
            board[y:y + tile, x:x + tile] = image
            if r == 0:
                pass
            x += tile + gutter
        y += tile + gutter
    # column labels under the title
    x = gutter
    for c, label in enumerate(column_labels):
        draw_text(board, x + 4, label_h + 2, label, scale=2)
        x += tile + gutter
    return board


# ------------------------------------------------------------ the stage


@dataclass(frozen=True)
class BoardsReceipt:
    path: Path
    document: dict

    @property
    def boards(self) -> dict[str, dict]:
        return {row["role"]: row for row in self.document["boards"]}

    @property
    def sources(self) -> dict[str, dict]:
        return {row["role"]: row for row in self.document["sources"]}


def boards_receipt_path(attempt: AttemptRecord) -> Path:
    return attempt.path / BOARDS_DIRECTORY / BOARDS_RECEIPT_NAME


def read_boards_receipt(repo_root, attempt: AttemptRecord) -> BoardsReceipt | None:
    """The boards receipt, re-hashing every board it names, or None
    when the attempt was never rendered. A receipt whose boards do not
    hash to it raises."""
    target = boards_receipt_path(attempt)
    if not target.is_file():
        return None
    root = Path(repo_root).resolve()
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as problem:
        raise DccContractError(f"{target} is not valid JSON: {problem}") from None
    if document.get("schema") != BOARDS_RECEIPT_SCHEMA \
            or document.get("attempt_id") != attempt.attempt_id:
        raise DccContractError(
            f"{target} is not this attempt's {BOARDS_RECEIPT_SCHEMA} record")
    for row in document.get("boards", []):
        board = contained(attempt.path / BOARDS_DIRECTORY, root / row["path"],
                          f"board {row.get('role')!r}")
        if not board.is_file():
            raise DccContractError(f"board {row['role']!r} is missing at {board}")
        found = sha256_file(board)
        if found != row["sha256"]:
            raise DccContractError(
                f"board {row['role']!r} hashes to {found} and the boards receipt "
                f"recorded {row['sha256']}; a board that changed after it was "
                f"rendered is not evidence of anything")
    return BoardsReceipt(path=target, document=document)


def render_matched_boards(repo_root, attempt_path, *, input_mesh, candidate_mesh,
                          tile: int = DEFAULT_TILE, views: Iterable[str] = VIEWS,
                          labels: tuple[str, str] = ("INPUT", "CANDIDATE")
                          ) -> BoardsReceipt:
    """Render clay and wireframe boards of `input_mesh` and
    `candidate_mesh` with cameras framed from the INPUT, write them under
    `<attempt>/boards/` with a receipt binding them to both files'
    digests. One render per attempt; a second call refuses.

    Both meshes must be contained in the repository. The input is
    normally the exchange artifact the tool was given and the candidate
    the artifact its receipt measured; this function binds by digest and
    the seal checks the binding, so a board cannot be rendered from one
    file and sealed beside another.
    """
    root = Path(repo_root).resolve()
    attempt_root = contained(root, attempt_path, "attempt root")
    attempt = read_attempt(root, attempt_root)
    input_path = contained(root, input_mesh, "input mesh")
    candidate_path = contained(root, candidate_mesh, "candidate mesh")
    out_dir = attempt_root / BOARDS_DIRECTORY
    if out_dir.exists():
        raise DccContractError(
            f"attempt {attempt.attempt_id!r} already has boards at {out_dir}; "
            f"one render per attempt, and a different render is a new attempt")
    if not isinstance(tile, int) or isinstance(tile, bool) or not 64 <= tile <= 2048:
        raise DccContractError(f"tile must be an int in [64, 2048], not {tile!r}")

    source_digest = {"input": sha256_file(input_path), "candidate": sha256_file(candidate_path)}
    reference = load_mesh(input_path)
    candidate = load_mesh(candidate_path)
    cameras = matched_cameras(reference, views)

    clay_rows, wire_rows = [], []
    for mesh in (reference, candidate):
        clay_row, wire_row = [], []
        for camera in cameras:
            clay, depth = render_clay(mesh, camera, tile)
            clay_row.append(clay)
            wire_row.append(render_wireframe(mesh, camera, tile, clay, depth))
        clay_rows.append(clay_row)
        wire_rows.append(wire_row)

    row_labels = [f"{labels[0]}  V {len(reference.vertices)}  F {reference.face_count}",
                  f"{labels[1]}  V {len(candidate.vertices)}  F {candidate.face_count}"]
    column_labels = [camera.name.replace("_", " ") for camera in cameras]
    title_tail = f"ATTEMPT {attempt.attempt_id}  MATCHED CAMERAS FROM INPUT BBOX"
    clay_board = compose_board(clay_rows, row_labels, column_labels, "CLAY  " + title_tail)
    wire_board = compose_board(wire_rows, row_labels, column_labels, "WIREFRAME  " + title_tail)

    # the digests are re-read AFTER rendering: a mesh swapped under the
    # renderer while it ran would bind the receipt to the wrong bytes
    for label, path in (("input", input_path), ("candidate", candidate_path)):
        if sha256_file(path) != source_digest[label]:
            raise DccContractError(f"the {label} mesh changed while it was being rendered")

    out_dir.mkdir(parents=True, exist_ok=False)
    written = []
    for role, board in ((CLAY_ROLE, clay_board), (WIREFRAME_ROLE, wire_board)):
        target = out_dir / f"{role}.png"
        with open(target, "xb") as handle:
            handle.write(encode_png(board))
        written.append({"role": role, "path": repo_relative(root, target),
                        "sha256": sha256_file(target), "bytes": target.stat().st_size,
                        "width": int(board.shape[1]), "height": int(board.shape[0])})
    document = {
        "schema": BOARDS_RECEIPT_SCHEMA,
        "attempt_id": attempt.attempt_id,
        "exchange_sha256": attempt.exchange_sha256,
        "renderer": {"name": RENDERER, "version": RENDERER_VERSION,
                     "numpy": np.__version__, "tile": tile,
                     "not": "Blender; not BRIGHT_VIVID_REVIEW; a host rasteriser"},
        "cameras": [{"name": c.name, "right": list(c.right), "up": list(c.up),
                     "forward": list(c.forward), "centre": list(c.centre),
                     "half_extent": c.half_extent} for c in cameras],
        "framed_from": "input",
        "sources": [
            {"role": "input", "path": repo_relative(root, input_path),
             "sha256": source_digest["input"], "vertices": int(len(reference.vertices)),
             "faces": reference.face_count},
            {"role": "candidate", "path": repo_relative(root, candidate_path),
             "sha256": source_digest["candidate"], "vertices": int(len(candidate.vertices)),
             "faces": candidate.face_count},
        ],
        "boards": written,
        "rendered_utc": utc_now(),
        "what_this_is_not": WHAT_THIS_IS_NOT,
    }
    path = write_json_exclusive(out_dir / BOARDS_RECEIPT_NAME, document)
    return BoardsReceipt(path=path, document=document)


def check_boards_bound_to(receipt: BoardsReceipt, *, candidate_digests: Iterable[str],
                          input_digests: Iterable[str]) -> None:
    """The boards receipt's candidate source must be bytes the invocation
    receipt measured, and its input source must be bytes the exchange
    sealed. Otherwise the boards show something other than the return."""
    sources = receipt.sources
    if set(sources) != {"input", "candidate"}:
        raise DccContractError(
            f"the boards receipt names sources {sorted(sources)}; it must name "
            f"exactly input and candidate")
    if sources["candidate"]["sha256"] not in set(candidate_digests):
        raise DccContractError(
            f"the boards were rendered from a candidate with sha256 "
            f"{sources['candidate']['sha256']}, which the invocation receipt did "
            f"not measure; a board of other bytes is not evidence for this return")
    if sources["input"]["sha256"] not in set(input_digests):
        raise DccContractError(
            f"the boards were rendered from an input with sha256 "
            f"{sources['input']['sha256']}, which is not an artifact of the sealed "
            f"exchange")
    roles = set(receipt.boards)
    if roles != set(BOARD_ROLES):
        raise DccContractError(
            f"the boards receipt lists {sorted(roles)}; the stage writes exactly "
            f"{list(BOARD_ROLES)}")


__all__ = [
    "BOARDS_DIRECTORY", "BOARDS_RECEIPT_NAME", "BOARDS_RECEIPT_SCHEMA", "BOARD_ROLES",
    "BoardsReceipt", "CLAY_ROLE", "Camera", "RENDERER", "RenderMesh", "VIEWS",
    "WHAT_THIS_IS_NOT", "WIREFRAME_ROLE", "boards_receipt_path", "check_boards_bound_to",
    "compose_board", "draw_text", "encode_png", "load_mesh", "load_obj", "matched_cameras",
    "read_boards_receipt", "render_clay", "render_matched_boards", "render_wireframe",
]
