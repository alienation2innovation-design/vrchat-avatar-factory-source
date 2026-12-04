"""Compose labelled review sheets from wrist_assembly_board renders of several
subjects shot with ONE camera set. Read-only on the renders; writes PNG sheets
and a sheets.json naming every panel's source image and its sha256.

    python -m tools.af.replay_review_sheets --out <dir> \
        --column "Meshy body (source)=<board dir>" --column "58429048=<board dir>" ... \
        [--reference "Final target (rank 1)=<png>"]

Rows per sheet: left front/side/oblique, right front/side/oblique, the pair of
hands, and the context views; clay and textured are separate sheets. A panel a
column did not render is left blank and named MISSING in sheets.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

SHEETS = {
    "left": ["left_front", "left_side", "left_oblique"],
    "right": ["right_front", "right_side", "right_oblique"],
    "hands_pair": ["hands_pair_front"],
    "context": ["context_front", "context_oblique"],
}
PANEL = 520
LABEL_H = 34


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--column", action="append", required=True)
    ap.add_argument("--reference", action="append", default=[])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = [c.split("=", 1) for c in a.column]
    refs = [r.split("=", 1) for r in a.reference]
    record = {"schema": "af-review-sheets/1", "columns": [c[0] for c in cols], "sheets": {}}
    for treatment in ("clay", "textured"):
        for sheet, views in SHEETS.items():
            extra = refs if sheet == "context" else []
            ncol = len(cols) + len(extra)
            W, H = ncol * PANEL, LABEL_H + len(views) * PANEL
            img = Image.new("RGB", (W, H), (235, 235, 238))
            dr = ImageDraw.Draw(img)
            panels = []
            for j, (label, d) in enumerate(cols):
                dr.text((j * PANEL + 8, 10), label, fill=(20, 20, 20))
                for i, v in enumerate(views):
                    src = Path(d) / ("%s_%s.png" % (v, treatment))
                    if src.is_file():
                        img.paste(Image.open(src).convert("RGB").resize((PANEL, PANEL)),
                                  (j * PANEL, LABEL_H + i * PANEL))
                        panels.append({"column": label, "view": v, "path": src.as_posix(), "sha256": _sha(src)})
                    else:
                        panels.append({"column": label, "view": v, "path": src.as_posix(), "sha256": "MISSING"})
            for k, (label, p) in enumerate(extra):
                j = len(cols) + k
                dr.text((j * PANEL + 8, 10), label, fill=(20, 20, 20))
                ref = Image.open(p).convert("RGB")
                ref.thumbnail((PANEL, PANEL * len(views)))
                img.paste(ref, (j * PANEL, LABEL_H))
                panels.append({"column": label, "view": "reference image", "path": Path(p).as_posix(), "sha256": _sha(p)})
            name = "sheet_%s_%s.png" % (sheet, treatment)
            img.save(out / name)
            record["sheets"][name] = {"sha256": _sha(out / name), "panels": panels}
    (out / "sheets.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print("\n".join("%s %s" % (k, v["sha256"][:12]) for k, v in record["sheets"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
