"""S6-M inputs: the Meshy input images of every garment piece, cropped from the refined B-pack sheets (the clothing authority, order S6).

    python -m tools.s6_garment_inputs [--out docs/r14/evidence/s6/inputs]

Each piece has one to four crops (front/back views of that piece alone) as fractional boxes of its sheet; the crops, their source sheet sha256 and their own sha256 are written to <out>/inputs.json.  Nothing here calls Meshy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
PACK = REPO / "assets/reference/lord-z/outfit-packs/void-pharaoh-v1"

#: piece -> (sheet, [(view name, (x0, y0, x1, y1) as fractions of the sheet)], what it stands for)
PIECES = {
    "trousers": ("refined/B2_trousers.jpg", [("front", (0.0, 0.0, 0.5, 1.0)), ("back", (0.5, 0.0, 1.0, 1.0))], "harem trousers with the sash wrap, side flap and cuff gather"),
    "collar": ("refined/B1_collar.jpg", [("front", (0.0, 0.0, 0.5, 1.0)), ("under", (0.5, 0.0, 1.0, 1.0))], "gold gorget collar with tier ridges and diamond emeralds"),
    "vest": ("refined/B6_vest.jpg", [("front", (0.5, 0.0, 1.0, 1.0)), ("back", (0.0, 0.0, 0.5, 1.0))], "open green vest with gold diamond trim"),
    "panel": ("refined/B3_sash.jpg", [("front", (0.34, 0.0, 0.60, 1.0))], "black front panel with the gold trident sigil and border"),
    "sash": ("refined/B3_sash.jpg", [("knot", (0.60, 0.0, 1.0, 1.0))], "black waist sash with the knot and the gold braided rope"),
    "armband": ("refined/B4_bands.jpg", [("front", (0.04, 0.12, 0.34, 0.46))], "gold armband with a green emerald (also the anklet design)"),
    "cuff": ("refined/B4_bands.jpg", [("front", (0.04, 0.52, 0.34, 0.88))], "open gold wrist cuff with a green emerald"),
    "hoop": ("refined/B5_jewelry.jpg", [("front", (0.04, 0.18, 0.32, 0.82))], "gold ear hoop"),
    "forehead": ("refined/B5_jewelry.jpg", [("front", (0.62, 0.10, 0.96, 0.90))], "gold-framed marquise emerald forehead jewel"),
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rec = {"schema": "af-s6-garment-inputs/1", "pack": "void-pharaoh-v1", "pieces": {}}
    for piece, (sheet, views, what) in PIECES.items():
        sp = PACK / sheet
        im = Image.open(sp).convert("RGB")
        w, h = im.size
        crops = []
        for name, (x0, y0, x1, y1) in views:
            c = im.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))
            p = out / ("%s_%s.jpg" % (piece, name))
            c.save(p, "JPEG", quality=95)
            crops.append({"view": name, "path": p.relative_to(REPO).as_posix(), "size": list(c.size), "sha256": sha(p.read_bytes()), "box": [x0, y0, x1, y1]})
        rec["pieces"][piece] = {"sheet": "assets/reference/lord-z/outfit-packs/void-pharaoh-v1/" + sheet, "sheet_sha256": sha(sp.read_bytes()), "stands_for": what, "images": crops}
    (out / "inputs.json").write_text(json.dumps(rec, indent=1), encoding="utf-8", newline="\n")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "docs/r14/evidence/s6/inputs"))
    a = ap.parse_args(argv)
    r = build(Path(a.out))
    print(json.dumps({k: [i["size"] for i in v["images"]] for k, v in r["pieces"].items()}))


if __name__ == "__main__":
    main()
