"""Contact-sheet assembly for review packets, with labels that do not overlap.

Gary 2026-09-22: "the combined hand and crossing sheets have overlapping labels.
Fix wrapping/layout before the final review packet". A caption is wrapped to the
tile width at the measured font, every caption block is given the height its own
wrapped lines need, and a caption that still would not fit is TRUNCATED WITH AN
ELLIPSIS rather than drawn over its neighbour. Host-side; no Blender.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf")
TITLE_SIZE = 28
LABEL_SIZE = 22
PAD = 6


def _font(size):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def wrap(draw, text, font, width, max_lines=3):
    """Greedy wrap to `width` px; the last line is ellipsised if text remains."""
    words = str(text).split()
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= width or not cur:
            cur = trial
        else:
            lines.append(cur); cur = w
            if len(lines) == max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    used = len(" ".join(lines).split())
    if used < len(words) and lines:
        last = lines[-1]
        while draw.textlength(last + " ...", font=font) > width and " " in last:
            last = last.rsplit(" ", 1)[0]
        lines[-1] = last + " ..."
    return lines or [""]


def sheet(tiles, out_path, title, columns=4, tile=440, max_label_lines=3):
    """`tiles` is a list of (caption, image path). Missing images are drawn as a
    labelled gap, never silently skipped."""
    label_font = _font(LABEL_SIZE); title_font = _font(TITLE_SIZE)
    probe = Image.new("RGB", (8, 8)); pd = ImageDraw.Draw(probe)
    wrapped = [wrap(pd, c, label_font, tile - 2 * PAD, max_label_lines) for c, _ in tiles]
    rows = [wrapped[i:i + columns] for i in range(0, len(wrapped), columns)]
    line_h = LABEL_SIZE + 4
    row_label_h = [max((len(w) for w in r), default=1) * line_h + 2 * PAD for r in rows]
    title_h = TITLE_SIZE + 3 * PAD
    height = title_h + sum(tile + h for h in row_label_h)
    out = Image.new("RGB", (columns * tile, height), (22, 22, 24))
    d = ImageDraw.Draw(out)
    for ln, line in enumerate(wrap(d, title, title_font, columns * tile - 2 * PAD, 2)):
        d.text((PAD, PAD + ln * (TITLE_SIZE + 2)), line, fill=(255, 255, 255), font=title_font)
    y = title_h
    for ri, row in enumerate(rows):
        for ci in range(len(row)):
            i = ri * columns + ci; caption, path = tiles[i]
            x = ci * tile
            for li, line in enumerate(wrapped[i]):
                d.text((x + PAD, y + PAD + li * line_h), line, fill=(255, 226, 120), font=label_font)
            box = (x, y + row_label_h[ri], x + tile, y + row_label_h[ri] + tile)
            p = Path(path)
            if p.is_file():
                out.paste(Image.open(p).convert("RGB").resize((tile, tile), Image.LANCZOS), (box[0], box[1]))
            else:
                d.rectangle(box, outline=(120, 60, 60), width=2)
                d.text((box[0] + PAD, box[1] + tile // 2), "MISSING", fill=(220, 120, 120), font=label_font)
        y += row_label_h[ri] + tile
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    return {"path": str(out_path), "tiles": len(tiles), "columns": columns, "size": list(out.size)}


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="review-sheet", description="assemble a labelled contact sheet")
    p.add_argument("--spec", required=True, help="JSON: {title, columns, tile, out, tiles: [[caption, path], ...]}")
    a = p.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    rec = sheet([tuple(t) for t in spec["tiles"]], spec["out"], spec["title"], columns=int(spec.get("columns", 4)), tile=int(spec.get("tile", 440)))
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
