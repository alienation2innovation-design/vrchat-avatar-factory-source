"""Shared scaffolding for the AFGEN lane-B review-board suite.

Everything here is pure Python. The camera derivation, the framing
arithmetic, the ID cards and the whole layout are exercised with no
Blender executable present; the one test that genuinely needs the
pinned executable is marked `blender` and SKIPS when it is absent --
never faked, never forced.

WHY THIS IS NOT `conftest.py`. Several test directories in this repo
each have one, and `from conftest import ...` resolves to whichever was
imported first when more than one directory is collected in the same
run. That is invisible while this directory is run alone and breaks the
moment the whole suite runs, so the helpers live under a name nothing
else can claim.
"""

from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
AUTHORING = REPO_ROOT / "blender_scripts" / "authoring"
NEUTRALITY_DIR = REPO_ROOT / "tests" / "unit" / "generation"
for _p in (str(REPO_ROOT), str(AUTHORING), str(NEUTRALITY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import afgen_candidate_render as AR            # noqa: E402
import afgen_review_board as RB                # noqa: E402

FIXTURE_GLB = RB.FIXTURE_GLB
ACCEPTED_CAMERA_PATH = RB.ACCEPTED_CAMERA_PATH


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accepted() -> dict:
    return RB.accepted_camera_records()


def fixture_column(letter: str = RB.FIXTURE_LETTER) -> dict:
    return RB.fixture_column(letter)


def candidate_manifest(entries: list, *, set_id: str = "test-set",
                       description: str | None = None) -> dict:
    """A well-formed candidate manifest around `entries`."""
    payload = {"schema_version": RB.CANDIDATE_MANIFEST_SCHEMA_VERSION,
               "set_id": set_id, "candidates": list(entries)}
    if description is not None:
        payload["description"] = description
    return payload


#: The tracked fixture's OWN frame, as the frozen normalizer measures
#: it. Not the N1/N2 candidates' `-Y`/`+Z`: the fixture is authored
#: differently, and `normalize` REFUSES when a stated frame contradicts
#: what it measures rather than quietly rotating the mesh to match. So
#: a test manifest has to state the truth about the mesh it points at.
FIXTURE_STATED_FRONT = "-Z"
FIXTURE_STATED_UP = "-Y"


def candidate_entry(glb, *, id: str = "C1", letter: str = "A",
                    **overrides) -> dict:
    """One valid candidate entry pointing at `glb`, hash measured.

    The hash is measured only when the file is there: an absent
    candidate is one of the cases under test, and a helper that could
    not describe one would make that case untestable.
    """
    glb = Path(glb).resolve()
    entry = {
        "id": id,
        "letter": letter,
        "title": f"CANDIDATE {id}",
        "glb": str(glb),
        "sha256": sha256(glb) if glb.is_file() else "0" * 64,
        "conditioning_id": "test-conditioning",
        "recipe_id": "R-TEST",
        "seed": 20260829,
        "generator_params_digest": "a" * 64,
        "stated_front": FIXTURE_STATED_FRONT,
        "stated_up": FIXTURE_STATED_UP,
    }
    entry.update(overrides)
    return entry


def write_manifest(path, entries: list, **kwargs) -> Path:
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(candidate_manifest(entries, **kwargs), indent=2),
        encoding="utf-8")
    return path


def append_png_text_chunk(source, target, *, keyword: str = "afgen",
                          value: str = "provenance") -> Path:
    """A byte-DIFFERENT copy of a PNG that decodes to the SAME pixels.

    A `tEXt` chunk is ancillary: a decoder skips it and the picture is
    unchanged, while the file's bytes and therefore its sha256 are not.
    This constructs the exact trap the Lead measured at N2 integration
    -- panels whose files hash differently and whose pixels do not --
    so the claim "a PNG file hash is not picture identity" is tested
    against a real file rather than asserted in prose.
    """
    import struct
    import zlib

    raw = Path(source).read_bytes()
    end = raw.rindex(b"IEND") - 4          # back up over the length
    payload = keyword.encode("latin-1") + b"\x00" + value.encode(
        "latin-1")
    chunk = (struct.pack(">I", len(payload)) + b"tEXt" + payload
             + struct.pack(">I", zlib.crc32(b"tEXt" + payload)
                           & 0xFFFFFFFF))
    target = Path(target)
    target.write_bytes(raw[:end] + chunk + raw[end:])
    return target


def shrunken(column: dict, factor: float = 0.72,
             key: str = "shrunk", letter: str = "B") -> dict:
    """The same mesh, smaller, about its own centre.

    A second column whose bounds genuinely differ, so `common fit is
    one camera` and `per-candidate fit is not` are distinguishable
    claims rather than the same claim twice.
    """
    verts = np.asarray(column["verts"], dtype=np.float64)
    centre = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    return {**column,
            "key": key,
            "letter": letter,
            "title": f"SHRUNKEN STAND-IN X{factor}",
            "verts": centre + (verts - centre) * factor}


def two_columns() -> list:
    base = fixture_column("A")
    return [base, shrunken(base)]


def parsed_module(module) -> ast.Module:
    return ast.parse(Path(module.__file__).read_text(encoding="utf-8"))


def source_lines(module) -> list:
    return Path(module.__file__).read_text(
        encoding="utf-8").splitlines()


def assignment_line_span(module, name: str) -> tuple:
    """First and last source line of a module-level assignment."""
    for node in parsed_module(module).body:
        targets = getattr(node, "targets", [])
        for target in targets:
            if isinstance(target, ast.Name) and target.id == name:
                return node.lineno, node.end_lineno
    raise AssertionError(f"{name} is not a module-level assignment")


#: Calls that put CONTENT on disk. `mkdir` is deliberately absent: a
#: directory is not content, and `guard_write` makes the parent
#: directory *after* it has cleared the path.
CONTENT_WRITERS = {"write_text", "write_bytes", "savez",
                   "savez_compressed", "save", "write_png"}


def _opens_for_writing(call: ast.Call) -> bool:
    if not isinstance(call.func, ast.Name) or call.func.id != "open":
        return False
    mode = None
    if len(call.args) > 1 and isinstance(call.args[1], ast.Constant):
        mode = call.args[1].value
    for keyword in call.keywords:
        if keyword.arg == "mode" and isinstance(keyword.value,
                                                ast.Constant):
            mode = keyword.value.value
    if mode is None:
        return False                      # `open(p)` is read-only
    return any(flag in str(mode) for flag in "wax+")


def functions_containing_writes(module) -> set:
    """Every function that puts content on disk WITHOUT the jail.

    Only ATTRIBUTE-style calls count -- `target.write_text(...)`,
    `np.savez(...)`, `pngio.write_png(...)` -- because those are the raw
    library writes. The module's own guarded wrappers are bare names
    (`write_png(path, image, namespace)`), and a caller that reaches one
    of them has already been through `guard_write`. So this finds the
    wrappers themselves and anything that bypassed them, which is
    exactly the question.

    Reads the module as CODE, not as text: a substring search cannot
    tell a call from a comment explaining why the call is not made, and
    this module's docstring names the very file it must never write.
    """
    found = set()
    for node in ast.walk(parsed_module(module)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for inner in ast.walk(node):
            if not isinstance(inner, ast.Call):
                continue
            raw = (isinstance(inner.func, ast.Attribute)
                   and inner.func.attr in CONTENT_WRITERS)
            if raw or _opens_for_writing(inner):
                found.add(node.name)
    return found


def label_probe(panel: np.ndarray, text: str, colour, *,
                index: int, letter: bool,
                border_width: int = 4) -> tuple:
    """The pixels `text` WOULD occupy in `panel`, drawn identically.

    Returns `(mask, probe)`. A test that only checked the caller's list
    of strings would pass on a panel that drew none of them; this reads
    the actual pixels.
    """
    x, y = RB.card_line_origin(index, letter=letter)
    probe = np.zeros_like(panel)
    probe[:, :] = RB._BG
    AR._draw_text(probe, x + border_width, y + border_width, text,
                  colour)
    mask = np.any(probe != np.asarray(RB._BG, dtype=np.uint8), axis=2)
    return mask, probe


def grey(height: int, width: int, value: int = 90) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def walk_keys(payload, prefix: str = "") -> list:
    """Every dict key in a nested structure, with its path.

    Keys are coerced to `str`: `inspect_mesh` returns an
    `edge_multiplicity_histogram` keyed by INTEGER multiplicity, and a
    scan that assumed string keys would crash on real evidence.
    """
    found = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            found.append((f"{prefix}/{key}", str(key)))
            found += walk_keys(value, f"{prefix}/{key}")
    elif isinstance(payload, (list, tuple)):
        for order, value in enumerate(payload):
            found += walk_keys(value, f"{prefix}[{order}]")
    return found
