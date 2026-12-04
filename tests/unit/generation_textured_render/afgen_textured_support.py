"""Shared scaffolding for the AF-C1 lane E textured-render tests.

WHY THIS IS NOT `conftest.py`. Several test directories in this repo
each have one, and `from conftest import ...` resolves to whichever was
imported first when more than one directory is collected in the same
run. That is invisible while this directory is run alone and breaks the
moment the whole suite runs, so the helpers live under a name nothing
else can claim and `conftest.py` next door holds only fixtures. The
frozen lane-C suite records the same lesson; it is followed here rather
than rediscovered.

Everything that does not need Blender is exercised with no Blender
executable present. The tests that genuinely need the pinned
executable are marked `blender` and SKIP when it is absent -- never
faked, never forced. The root `conftest.py` owns that skip and this
module does not defeat it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
AUTHORING = REPO_ROOT / "blender_scripts" / "authoring"
for _path in (str(REPO_ROOT), str(AUTHORING)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import afgen_candidate_render as AR         # noqa: E402
import afgen_review_board as ARB            # noqa: E402
import afgen_textured_render as TR          # noqa: E402

FIXTURE_GLB = REPO_ROOT / "tests" / "fixtures" / "afgen" / \
    "fixture_head.glb"


def blender_available() -> bool:
    return AR.blender_available(REPO_ROOT)


def synthetic_glb(namespace: Path) -> Path:
    """The lane's synthetic textured GLB, inside a namespace."""
    target = ARB.guard_write(
        Path(namespace) / "fixtures" / "synthetic_textured.glb",
        namespace)
    TR.build_synthetic_textured_glb(target, namespace)
    return target


def synthetic_column(namespace: Path) -> dict:
    """One column, planned, with no Blender involved."""
    path = synthetic_glb(namespace)
    column = TR.glb_column(
        path, key="synthetic", letter="A",
        title="A  SYNTHETIC TEXTURED FIXTURE",
        candidate_id="afgen-synthetic-textured-1.0.0",
        policy_id="local-fixture",
        policy_version=TR.SYNTHETIC_GLB_VERSION)
    column["shots"] = TR.plan_shots(column, TR.camera_records(REPO_ROOT))
    return column


def untextured_column(namespace: Path) -> dict:
    """The committed stand-in head: a GLB carrying NO material."""
    loaded = AR.read_glb(FIXTURE_GLB)
    placement = TR.datum_placement(
        loaded["verts"], rotation=TR.rotation_x(-90.0),
        anchor_z=float(AR.WORLD_HEAD_DATUM["neck_plane_z"]),
        centre_xy=(0.0, float(
            AR.WORLD_HEAD_DATUM["sagittal_centroid_y"])))
    column = TR.glb_column(
        FIXTURE_GLB, key="fixture_head", letter="B",
        title="B  COMMITTED STAND-IN HEAD (UNTEXTURED)",
        candidate_id="afgen-fixture-head-1.0.0",
        placement=placement["matrix"])
    column["shots"] = TR.plan_shots(column, TR.camera_records(REPO_ROOT))
    return column


def run_job(namespace: Path, columns=None) -> dict:
    """A full run into a throwaway namespace. Needs Blender."""
    return TR.run(namespace, columns=columns, root=REPO_ROOT)


def render_once(namespace: Path, columns: list) -> dict:
    """One textured render pass, for the determinism comparison."""
    return TR.render_textured(columns, namespace, namespace,
                              root=REPO_ROOT)


def read_png(path) -> np.ndarray:
    from factory.rc1 import pngio

    return pngio.read_png(path)


def png_size(path) -> tuple:
    from factory.rc1 import pngio

    info = pngio.read_png_info(path)
    return int(info["width"]), int(info["height"])


def reencode_same_picture(source, target) -> Path:
    """The SAME picture written as DIFFERENT bytes.

    The IDAT payload is split across two IDAT chunks, which PNG
    explicitly allows and every decoder concatenates. The result
    decodes to a bit-identical array from a file with a different
    SHA-256 -- which is the whole point: a file hash answers "are these
    the same bytes" and never "are these the same picture".
    """
    from factory.rc1 import pngio

    data = Path(source).read_bytes()
    head, idat, tail = b"", bytearray(), b""
    for kind, payload in pngio._chunks(data):
        if kind == b"IDAT":
            idat += payload
        elif kind == b"IEND":
            tail += pngio._chunk(kind, payload)
        else:
            head += pngio._chunk(kind, payload)
    middle = len(idat) // 2
    rebuilt = (pngio._SIGNATURE + head
               + pngio._chunk(b"IDAT", bytes(idat[:middle]))
               + pngio._chunk(b"IDAT", bytes(idat[middle:]))
               + tail)
    target = Path(target)
    target.write_bytes(rebuilt)
    return target


def drawn_lines(lines: list) -> list:
    """The TEXT that a card actually draws, wrapped as it is drawn."""
    return [text for _colour, text in
            ARB.wrap_card_lines(lines, 512, letter=True)]
