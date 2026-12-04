"""Deterministic board composition — the pictures, host-side, no Blender.

One board per (region, pose): the panels of that row, side by side, each
under a labelled header band whose colour encodes what may be concluded
from it. A PENDING_RENDER panel is drawn as a labelled placeholder
rather than omitted, so the board's shape is the plan's shape today and
filling it in later changes pixels, not structure.

NOT `rc1g_challenger_render.build_boards`

That function carries a live unconditional off-by-one path join —
`out.parent.parent` where the manifest step uses `out.parent` — so the
board is written and then the manifest indexing it raises, and it is
hard-wired to a procedural head through an environment variable. Six
documents already tell lanes to route around it. This module does not
import it, does not call it, and `tests/unit/visualqa/test_discipline.py`
asserts that on the PARSED module rather than by grepping text, because
a text grep cannot tell a docstring naming a function from a call to it.

EVERY PATH IS ABSOLUTE

The off-by-one above is what a relative path does to a two-step write.
`compose()` refuses a relative output path.

DETERMINISM

Pixels come from `factory.rc1.pngio`, whose `WRITE_COMPRESS_LEVEL` is
pinned so identical pixels produce identical file bytes. Resampling is
nearest-neighbour by integer index arithmetic — no interpolation, no
library, no float accumulation — so a board recomposed from the same
inputs is byte-identical and its sha256 means something.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from factory.rc1 import pngio
from factory.visualqa.contracts import (
    Comparability,
    PanelKind,
    PanelState,
    VisualQAError,
    canonical_json,
    digest,
)

BOARDS_VERSION = "af-visualqa-boards-0.1.0"

#: Panel height every board is composed at. Chosen, not measured: the
#: Z2-R frames are 2560, 2048 and 1536 px tall and 1024 is an exact
#: integer divisor of the first two and the only value under 2048 that
#: divides 1536 evenly is 768 — so 1024 keeps the two hand/shoulder
#: families exact and takes one nearest-neighbour step on the 1536
#: family. Recorded per panel as `resample`.
PANEL_HEIGHT = 1024

HEADER_HEIGHT = 96
TITLE_HEIGHT = 72
GUTTER = 8

#: Verdict -> header colour. Deliberately not red/green: this package
#: issues no verdicts and a green header would read as approval.
#: Blue-grey = comparable, amber = confounded, slate = not comparable,
#: dark = nothing rendered yet.
HEADER_COLOURS: dict = {
    Comparability.MATCHED_COMPARABLE.value: (70, 96, 130),
    Comparability.POSE_CONFOUNDED.value: (150, 112, 40),
    Comparability.FRAMING_INVALID.value: (130, 70, 70),
    Comparability.NOT_COMPARABLE.value: (80, 80, 88),
}
TITLE_COLOUR = (34, 34, 40)
PLACEHOLDER_COLOUR = (26, 26, 30)
GAP_STRIPE_COLOUR = (150, 112, 40)
TEXT_COLOUR = (236, 236, 240)
BACKDROP = (18, 18, 20)

__all__ = ["BOARDS_VERSION", "PANEL_HEIGHT", "HEADER_COLOURS", "compose",
           "compose_all", "board_id", "draw_text", "text_width",
           "FONT_5X7"]


# ---------------------------------------------------------------------
# a 5x7 bitmap font, so a board says what it is without a sidecar
# ---------------------------------------------------------------------

#: Each glyph is seven 5-bit rows, most significant bit leftmost. A
#: board whose panels are only distinguishable by reading a JSON file
#: beside it is a board that will be misread the first time somebody
#: opens it in an image viewer, which is how every board is opened.
FONT_5X7: dict = {
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x1F),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C),
    ":": (0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00),
    "/": (0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    "?": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04),
}

_GLYPH_W, _GLYPH_H, _SPACING = 5, 7, 1


def _normalise(text: str) -> str:
    return "".join(c if c in FONT_5X7 else "?" for c in str(text).upper())


def text_width(text: str, scale: int) -> int:
    return len(_normalise(text)) * (_GLYPH_W + _SPACING) * scale


def draw_text(canvas: np.ndarray, text: str, top: int, left: int,
              scale: int = 3, colour=TEXT_COLOUR) -> int:
    """Draw `text` into `canvas` in place. Returns the x cursor after it.

    Clips at the canvas edge instead of raising: a label that runs long
    is a cosmetic problem, and a board that refuses to exist because a
    region name grew is a real one.
    """
    height, width = canvas.shape[:2]
    x = left
    for char in _normalise(text):
        rows = FONT_5X7[char]
        for row_index, bits in enumerate(rows):
            for col in range(_GLYPH_W):
                if not (bits >> (_GLYPH_W - 1 - col)) & 1:
                    continue
                y0 = top + row_index * scale
                x0 = x + col * scale
                y1, x1 = min(y0 + scale, height), min(x0 + scale, width)
                if y0 >= height or x0 >= width or y0 < 0 or x0 < 0:
                    continue
                canvas[y0:y1, x0:x1] = colour
        x += (_GLYPH_W + _SPACING) * scale
    return x


# ---------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------

def _to_rgb(image: np.ndarray) -> np.ndarray:
    """Any pngio array to 8-bit RGB, compositing alpha over the backdrop.

    Compositing rather than discarding alpha: the Z2-R frames are
    film-transparent, so dropping alpha would paint the subject onto
    whatever the RGB channels happen to hold outside it, which on a
    transparent render is black-on-black and looks like an empty panel.
    """
    array = np.asarray(image)
    if array.dtype != np.uint8:
        scale = 65535.0 if array.dtype == np.uint16 else 1.0
        array = np.clip(array / scale * 255.0, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return np.repeat(array[:, :, None], 3, axis=2)
    channels = array.shape[2]
    if channels == 1:
        return np.repeat(array, 3, axis=2)
    if channels == 3:
        return array
    if channels == 2:
        rgb = np.repeat(array[:, :, :1], 3, axis=2)
        alpha = array[:, :, 1:2].astype(np.uint16)
    else:
        rgb = array[:, :, :3]
        alpha = array[:, :, 3:4].astype(np.uint16)
    back = np.array(BACKDROP, dtype=np.uint16)
    out = (rgb.astype(np.uint16) * alpha + back * (255 - alpha)) // 255
    return out.astype(np.uint8)


def _nearest_resize(image: np.ndarray, height: int) -> tuple[np.ndarray, str]:
    """Scale to `height` by integer index arithmetic. No interpolation.

    Returns the array and a description of what was done, because a
    resample nobody recorded is a silhouette measurement nobody can
    reproduce. Nothing in this package measures a board — but somebody
    downstream will try, and they should be able to see the step.
    """
    src_h, src_w = image.shape[:2]
    if src_h == height:
        return image, "none"
    width = max(1, (src_w * height) // src_h)
    rows = (np.arange(height) * src_h) // height
    cols = (np.arange(width) * src_w) // width
    kind = "integer downsample" if src_h % height == 0 else "nearest"
    return image[rows][:, cols], (
        f"{kind} {src_w}x{src_h} -> {width}x{height}")


def _authority_image(panel: dict, repo_root: Path) -> tuple[Path | None, dict]:
    """Resolve the drawn AUTHORITY panel to a sheet crop.

    The panel's `source` is a source-lock ID, not a path, and its pixels
    are a CROP of the tracked concept sheet — every limb view in
    `factory.limbref.views` is a crop of that one file, derived from the
    sheet datum rather than eyeballed. Resolving it here keeps the
    packet's governing authority a picture instead of a filename.
    """
    from factory.limbref import sourcelock, views as limbviews
    from factory.limbref.contracts import LimbViewId

    sheet_views = panel.get("sheet_views") or []
    if not sheet_views:
        return None, {"why": "no drawn view grants this region PRIMARY"}
    view = LimbViewId(sheet_views[0])
    path = (repo_root / sourcelock.path_of("sheet_primary")).resolve()
    return path, {"sheet_view": view.value,
                  "crop": limbviews.limb_view_crop(view),
                  "other_granting_views": sheet_views[1:]}


def _panel_image(panel: dict, repo_root: Path) -> tuple[np.ndarray, dict]:
    state = panel["state"]
    note = {"state": state, "resample": None, "source": None,
            "source_sha256": None}
    crop_box = None

    if panel["kind"] == PanelKind.AUTHORITY.value and \
            state == PanelState.RENDERED.value:
        resolved, extra = _authority_image(panel, repo_root)
        note.update(extra)
        if resolved is None:
            panel = dict(panel, state=PanelState.IMPOSSIBLE.value,
                         source=None)
            state = panel["state"]
        else:
            panel = dict(panel, source=str(resolved))
            crop_box = extra["crop"]

    if state != PanelState.RENDERED.value or not panel.get("source"):
        width = PANEL_HEIGHT // 2
        tile = np.zeros((PANEL_HEIGHT, width, 3), dtype=np.uint8)
        tile[:, :] = PLACEHOLDER_COLOUR
        label = ("PENDING RENDER" if state == PanelState.PENDING_RENDER.value
                 else "NOT AVAILABLE")
        draw_text(tile, label, PANEL_HEIGHT // 2 - 12,
                  max(4, (width - text_width(label, 3)) // 2), scale=3)
        note["placeholder"] = label
        return tile, note

    source = panel["source"]
    path = Path(source)
    if not path.is_absolute():
        path = (repo_root / source).resolve()
    if not path.exists():
        width = PANEL_HEIGHT // 2
        tile = np.zeros((PANEL_HEIGHT, width, 3), dtype=np.uint8)
        tile[:, :] = PLACEHOLDER_COLOUR
        draw_text(tile, "SOURCE ABSENT", PANEL_HEIGHT // 2 - 12, 8, scale=3)
        note["placeholder"] = "SOURCE ABSENT"
        note["source"] = str(path)
        note["why"] = ("builds/ is gitignored and absent from a worktree; "
                       "this is the expected state off the main repo")
        return tile, note

    image = _to_rgb(pngio.read_png(path))
    if crop_box is not None:
        image = image[crop_box["y0"]:crop_box["y1"],
                      crop_box["x0"]:crop_box["x1"]]
    scaled, how = _nearest_resize(image, PANEL_HEIGHT)
    note.update({"resample": how, "source": str(path),
                 "source_sha256": panel.get("frame_sha256")
                 or panel.get("artefact_sha256")})
    return scaled, note


def _panel_comparability(panel: dict, pairs: list[dict]) -> str:
    """The BEST claim any pair involving this panel supports.

    "Best" is deliberate and is the conservative direction here: a panel
    that participates in one matched comparison and three confounded
    ones is still a panel a human may judge something from, and
    colouring it by its worst pair would hide that.
    """
    mine = [p for p in pairs if panel.get("leg_id") in p.get("between", ())]
    if not mine:
        return Comparability.NOT_COMPARABLE.value
    order = [Comparability.MATCHED_COMPARABLE.value,
             Comparability.POSE_CONFOUNDED.value,
             Comparability.FRAMING_INVALID.value,
             Comparability.NOT_COMPARABLE.value]
    states = {p["intended_comparability"] for p in mine}
    for candidate in order:
        if candidate in states:
            return candidate
    return Comparability.NOT_COMPARABLE.value


def board_id(row: dict) -> str:
    return f"{row['region']}__{row['pose']}"


def compose(row: dict, out_dir, *, repo_root=None) -> dict:
    """Compose one board and write it. `out_dir` MUST be absolute."""
    out = Path(out_dir)
    if not out.is_absolute():
        raise VisualQAError(
            f"pass an ABSOLUTE output directory; got {out!r}. A relative "
            "path is what makes a board get written into one directory "
            "and indexed from another.")
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    out.mkdir(parents=True, exist_ok=True)

    tiles, notes = [], []
    for panel in row["panels"]:
        tile, note = _panel_image(panel, root)
        note.update({
            "leg": panel.get("leg"),
            "leg_id": panel.get("leg_id"),
            "kind": panel["kind"],
            "pose": panel.get("pose"),
            "pose_mismatch": panel.get("pose_mismatch", False),
            "comparability": _panel_comparability(panel, row["pairs"]),
            "width": tile.shape[1],
        })
        tiles.append(tile)
        notes.append(note)

    body_w = sum(t.shape[1] for t in tiles) + GUTTER * (len(tiles) + 1)
    body_h = TITLE_HEIGHT + HEADER_HEIGHT + PANEL_HEIGHT + GUTTER * 3
    canvas = np.zeros((body_h, body_w, 3), dtype=np.uint8)
    canvas[:, :] = BACKDROP

    canvas[0:TITLE_HEIGHT, :] = TITLE_COLOUR
    title = f"{row['region']} / {row['pose']} / {row['view'] or 'no view'}"
    draw_text(canvas, title, 18, GUTTER + 4, scale=4)
    if row.get("reference_gap"):
        stripe = f"REFERENCE GAP: {row['reference_gap']['id']}"
        draw_text(canvas, stripe, 18,
                  max(GUTTER + 4, body_w - text_width(stripe, 3) - GUTTER),
                  scale=3, colour=GAP_STRIPE_COLOUR)

    x = GUTTER
    head_top = TITLE_HEIGHT + GUTTER
    panel_top = head_top + HEADER_HEIGHT + GUTTER
    for tile, note in zip(tiles, notes):
        width = tile.shape[1]
        colour = HEADER_COLOURS.get(note["comparability"], TITLE_COLOUR)
        canvas[head_top:head_top + HEADER_HEIGHT, x:x + width] = colour
        label = (note["leg"] or note["kind"]).upper()
        draw_text(canvas, label, head_top + 10, x + 8, scale=3)
        sub = note["comparability"]
        if note["pose_mismatch"]:
            sub = f"{sub} POSE {note['pose']}"
        draw_text(canvas, sub, head_top + 52, x + 8, scale=2)
        canvas[panel_top:panel_top + PANEL_HEIGHT, x:x + width] = tile
        x += width + GUTTER

    png_path = out / f"{board_id(row)}.png"
    pngio.write_png(png_path, canvas)
    sha = _sha256(png_path)

    manifest = {
        "schema": "af-visualqa-board/1",
        "version": BOARDS_VERSION,
        "board_id": board_id(row),
        "path": str(png_path),
        "sha256": sha,
        "bytes": png_path.stat().st_size,
        "resolution": [int(canvas.shape[1]), int(canvas.shape[0])],
        "panel_height": PANEL_HEIGHT,
        "region": row["region"],
        "pose": row["pose"],
        "view": row["view"],
        "camera_anchor": row["camera_anchor"],
        "grounding": row["grounding"],
        "reference_gap": row.get("reference_gap"),
        "panels": notes,
        "pairs": row["pairs"],
        "reading_order": [n["leg_id"] for n in notes],
        "colour_key": {k: list(v) for k, v in HEADER_COLOURS.items()},
        "this_board_approves_nothing": (
            "Gary is the visual gate. A board is evidence for a human "
            "decision and is not itself one."),
    }
    manifest_path = out / f"{board_id(row)}.json"
    manifest_path.write_text(canonical_json(manifest) + "\n",
                             encoding="utf-8", newline="\n")
    return manifest


def compose_all(plan_body: dict, out_dir, *, repo_root=None,
                limit: int | None = None) -> dict:
    out = Path(out_dir)
    rows = plan_body["rows"] if limit is None else plan_body["rows"][:limit]
    boards = [compose(row, out, repo_root=repo_root) for row in rows]
    body = {
        "schema": "af-visualqa-board-index/1",
        "version": BOARDS_VERSION,
        "plan_digest": plan_body["plan_digest"],
        "board_count": len(boards),
        "boards": boards,
    }
    body["index_digest"] = digest(
        {k: v for k, v in body.items() if k != "index_digest"})
    (out / "board-index.json").write_text(
        canonical_json(body) + "\n", encoding="utf-8", newline="\n")
    return body


def _sha256(path: Path) -> str:
    import hashlib
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()
