"""H6: anchors drawn on the front and right Meshy plates (and the candidate silhouette), judged by judge-a.   python -m tools.phase.h6_panel <anchors.json> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import prescreen_rule as PR, reference_images as RI  # noqa: E402

HEADER = ("Each file shows the approved Meshy design image of a character with coloured markers: red = ear lobe (earring), yellow = neck ring, cyan = wrist ring, green = ankle ring, each with a 10 mm clearance circle. "
          "Do the markers sit where jewelry for that body part would sit on the DESIGN (earrings at the ear base, a neck ring around the neck, cuffs around the wrists just above the hands, anklets around the ankles above the feet)? "
          "Answer PASS if every visible marker sits on its body part; answer FAIL and name the marker in <what> if one floats off the body or sits on the wrong part. Ignore pose differences.")
COL = {"ear": (255, 40, 40), "neck": (255, 220, 0), "wrist": (0, 220, 255), "ankle": (60, 230, 90)}


def main(anchors, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    A = json.loads(Path(anchors).read_text("utf-8"))["anchors"]
    bind = RI.binding()
    cams = bind["cameras"]
    panels = {}
    for view in ("front", "right"):
        im = Image.open(bind["plates"][view]["path"]).convert("RGB")
        dr = ImageDraw.Draw(im)
        mm = cams["views"][view]["millimetres_per_pixel"]
        for a in A:
            px = RI.project(np.asarray(a["origin_m"]), view, cams)[0]
            col = next(c for k, c in COL.items() if a["name"].startswith(k))
            r = max(6.0, a["clearance_ring_radius_mm"] / mm)
            dr.ellipse([px[0] - r, px[1] - r, px[0] + r, px[1] + r], outline=col, width=5)
            dr.ellipse([px[0] - 7, px[1] - 7, px[0] + 7, px[1] + 7], fill=col)
        bb = im.crop((300, 150, 1750, 2950)).resize((725, 1400))
        p = out / f"anchors_{view}.png"
        bb.save(p)
        panels[f"anchors_{view}"] = {"image": p, "render": p}
    store_p = out / "anchors-panels.json"
    store = PR.load_store(store_p)
    judge = PR.claude_panel_judge(HEADER, {k: str(v["image"]) for k, v in panels.items()}, cwd=out, add_dir=out)
    rule = PR.apply_rule(panels, store, judge, candidate="anchors-v1")
    PR.save_store(store_p, store)
    res = {k: {"verdict": v["verdict"], "says": str((v.get("judgements") or [{}])[0].get("reason"))[:300]} for k, v in rule["panels"].items()}
    (out / "anchors-judge.json").write_text(json.dumps(res, indent=1), "utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
