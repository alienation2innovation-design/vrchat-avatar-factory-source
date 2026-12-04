"""Compose labelled MESHY / CURRENT / CANDIDATE sheets and the record table for the skin material review.

The CURRENT and CANDIDATE panels are live renders from the AF Review editor (same FBX bytes, matched camera, matched
lighting, one editor pose). The MESHY panel is NOT live in that renderer: it is Codex's captured Meshy render
(`v2-final-*_0.png`), shown as a reference plane and labelled as such with its sha256. Cameras differ slightly from Codex's
because the review editor frames each view from its own bookmarks.

    python -m tools.af.skin_compare_sheet --run <run dir> --shots <dir with <view>.png atlases> --codex <captures dir>

Observations in the table are the author's, never Gary's, and no appearance is approved here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

VIEWS = {  # our view id -> Codex capture stem
    "front": "v2-final-front", "back": "v2-back", "profile": "v2-side", "face": "v2-face",
    "torso-quarter": "v2-torso-quarter", "hands": "v2-hands", "feet": "v2-feet",
}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def banner(img: Image.Image, lines: list[str], fill=(20, 20, 30)) -> Image.Image:
    h = 15 * len(lines) + 8
    out = Image.new("RGB", (img.width, img.height + h), fill)
    out.paste(img, (0, h))
    d = ImageDraw.Draw(out)
    for i, ln in enumerate(lines):
        d.text((6, 4 + 15 * i), ln[: max(10, img.width // 6)], fill=(235, 235, 235), font=ImageFont.load_default())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--shots", required=True)
    ap.add_argument("--codex", required=True)
    ap.add_argument("--variant", default="skin")
    ap.add_argument("--identity", default="")
    a = ap.parse_args(argv)
    run, shots, codex = Path(a.run), Path(a.shots), Path(a.codex)
    out = run / "compare"
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    rows = []
    for view, stem in VIEWS.items():
        atlas_path = shots / f"skin_{view}.png"
        if not atlas_path.exists():
            continue
        atlas = Image.open(atlas_path).convert("RGB")
        w = atlas.width // 2
        cur, cand = atlas.crop((0, 0, w, atlas.height)), atlas.crop((w, 0, 2 * w, atlas.height))
        ref_path = codex / f"{stem}_0.png"
        ref = Image.open(ref_path).convert("RGB").resize((w, atlas.height))
        panels = [
            (ref, ["MESHY source - Codex capture, NOT live in this renderer", f"{ref_path.name} sha256 {sha(ref_path)[:16]}"], "meshy"),
            (cur, ["CURRENT 28fc7569 (assembled candidate, original materials) - live", a.identity or "identity per review banner"], "current"),
            (cand, [f"CANDIDATE '{a.variant}' skin lift + PBR maps + normal fix - live, UNAPPROVED DIAGNOSTIC", "same FBX bytes a931fda9; materials only"], a.variant),
        ]
        tiles = [banner(im, [f"{view.upper()} | " + ls[0], ls[1]]) for im, ls, _ in panels]
        sheet = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height))
        x = 0
        for t in tiles:
            sheet.paste(t, (x, 0))
            x += t.width
        sp = out / "sheets" / f"{view}.png"
        sheet.save(sp)
        for (_, _, cid), name in zip(panels, ("meshy", "current", a.variant)):
            rows.append({"candidate": cid, "view": view, "sheet": str(sp), "observation": ""})
    (out / "compare.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"sheets": sorted(str(p) for p in (out / "sheets").glob("*.png"))}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
