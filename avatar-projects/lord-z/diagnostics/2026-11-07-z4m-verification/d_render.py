import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from factory.avatar import blender_lock as BL
repo = Path(".").resolve(); R = Path(r"C:/Projects/vrchat-avatar-factory/builds/_missions/lord-z/repairs/lz-trouser-silhouette")
OUT = Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4i-fxdiag/depth-prototype"); OUT.mkdir(parents=True, exist_ok=True)
p = repo / "tools/phase/garment_review_render.py"; s = p.read_text("utf-8"); s = s.replace('shade.background_type = "WORLD" if False else shade.background_type\n', ""); p.write_text(s, encoding="utf-8", newline="\n")
g = repo / "contracts/pipeline/writer-gate.json"; raw = g.read_text("utf-8")
if "garment_review_render" not in raw:
    a = '''  "tools/phase/component_snapshot.py": {'''
    n = '''  "tools/phase/garment_review_render.py": {
   "class": "read_only",
   "why": "textured whole-garment rest views of a blend before any export (Workbench); opens the file, never saves it"
  },
''' + a
    assert raw.count(a) == 1; g.write_text(raw.replace(a, n), encoding="utf-8", newline="\n")
exe = r"C:\Tools\Blender\4.5.12\blender.exe"
for tag, blend in (("z4i", R / "attempt-11.blend"), ("sub", R / "attempt-12.blend")):
    r = BL.run_registered([exe, "-b", str(blend), "--python-exit-code", "1", "--python", str(p), "--", str(OUT / tag)], "garment-review-%s" % tag, repo_root=repo, wait=True, stdout=__import__("subprocess").PIPE, stderr=__import__("subprocess").PIPE, text=True)
    print(tag, r.returncode, (r.stdout or "")[-160:].strip(), (r.stderr or "")[-200:])
F = ImageFont.truetype("arialbd.ttf", 24)
PACK = repo / "assets/reference/lord-z/outfit-packs/void-pharaoh-v1"
def crop(i, box): return i.crop(box)
cols = []
views = ["side", "threeq", "front", "back"]
c = 460; h = 720
im = Image.new("RGB", (c * 4, (h + 34) * 2), "white"); d = ImageDraw.Draw(im)
for row, tag in enumerate(("z4i", "sub")):
    for i, v in enumerate(views):
        t = Image.open(OUT / f"{tag}_{v}.png").convert("RGB").resize((c, h), Image.LANCZOS); x = i * c; y = row * (h + 34); im.paste(t, (x, y + 34)); d.text((x + 6, y + 4), ("z4i" if tag == "z4i" else "new sub-candidate") + " " + v, font=F, fill="black")
im.save(OUT / "whole-garment.png"); im.resize((im.width * 2 // 3, im.height * 2 // 3)).save(OUT / "whole-garment-small.jpg", quality=90)
