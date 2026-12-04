"""Final-material review boards of the baked successor (PRODUCTION_FULL_MATERIAL renders of the exact trousers.npz).

python -B docs/r14/evidence/f4/support-trace/compose_material_boards.py <prefit_dir> <final_dir> <out_dir>
  materials_four_views.png   per view: approved reference | prefit clay on the body | FINAL materials alone | FINAL materials on the body
  materials_context.png      waist close-up, sash context front/back/three-quarter (the sash is the existing pieces-ac3-current asset, read only)"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import coarse_review as CR

pre, fin, out = Path(sys.argv[1]) / "coarse-review", Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)


def tile(path, title, h):
    im = Image.open(path).convert("RGB")
    im = im.resize((max(1, int(im.width * h / im.height)), h))
    t = Image.new("RGB", (im.width, h + 20), (24, 24, 24))
    t.paste(im, (0, 20))
    ImageDraw.Draw(t).text((5, 4), title, fill=(255, 255, 255))
    return t


def board(rows, h, name):
    rows_ = [[tile(p, t, h) for p, t in r] for r in rows]
    W = max(sum(t.width for t in r) for r in rows_)
    sheet = Image.new("RGB", (W, sum(r[0].height for r in rows_)), (24, 24, 24))
    y = 0
    for r in rows_:
        x = 0
        for t in r:
            sheet.paste(t, (x, y))
            x += t.width
        y += r[0].height
    sheet.save(out / name)
    print(out / name, sheet.size)


onbody = {"front": fin / "boards-full/full_front.png", "side": fin / "boards-full/full_side.png", "back": fin / "boards-full/full_back.png", "threeq": fin / "boards/threeq.png"}
board([[(str(REPO / CR.REFERENCES[v]), "approved reference " + v), (str(pre / "full" / ("full_%s.DIAGNOSTIC.png" % v)), "PREFIT clay on the body"), (str(fin / "boards-alone" / ("alone_%s.png" % v)), "FINAL materials alone"),
        (str(onbody[v]), "FINAL materials on the body")] for v in ("front", "side", "back", "threeq")], 620, "materials_four_views.png")
board([[(str(fin / "boards/waist.png"), "FINAL waist close-up (on body)"), (str(fin / "boards-sash/sash_front.png"), "sash context front (existing sash, read-only)"), (str(fin / "boards-sash/sash_back.png"), "sash context back"),
        (str(fin / "boards-sash/sash_threeq.png"), "sash context three-quarter")]], 760, "materials_context.png")
