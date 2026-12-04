"""Contact sheet of matched renders: one row per view id, one column per file tag (read-only evidence, PNG only).

    python -m tools.lordz_contact_sheet <matched_dir> <out.png> <tag1,tag2,...> <view1,view2,...>
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

d, out, tags, views = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(",")
S = 520
sheet = Image.new("RGB", (S * len(tags) + 130, S * len(views) + 34), (24, 24, 26))
dr = ImageDraw.Draw(sheet)
for j, t in enumerate(tags):
    dr.text((130 + j * S + 8, 8), t, fill=(240, 240, 120))
for i, v in enumerate(views):
    dr.text((6, 34 + i * S + S // 2), v, fill=(200, 230, 255))
    for j, t in enumerate(tags):
        f = d / f"{t}__{v}.png"
        if f.is_file():
            sheet.paste(Image.open(f).convert("RGB").resize((S, S)), (130 + j * S, 34 + i * S))
sheet.save(out)
print(out)
