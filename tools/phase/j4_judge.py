"""v5i J4: judge-a panels for the garments against the final-target image (harem trousers) and the generation preview (shorts).  python -m tools.phase.j4_judge <out_dir>"""
import json, shutil, sys
from pathlib import Path
from PIL import Image
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import prescreen_rule as PR, reference_panel as RP  # noqa: E402
B = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/garments")
out = Path([a for a in sys.argv[1:] if not a.startswith('--')][0]); out.mkdir(parents=True, exist_ok=True)
FT = Image.open(REPO / "assets/reference/lord-beeruz/lord-z-final-target-2026-09-24.png").convert("RGB")
legs = FT.crop((250, 430, 650, 900)).resize((560, 658))
harem = Image.open(B / ("j4d" if "--d" in sys.argv else ("j4c" if "--c" in sys.argv else "j4")) / "renders/front.png").convert("RGB")
panels = {}
for nm, des, ren in (("harem_front", legs, harem),):
    p = out / f"ref_{nm}.png"
    RP.pair_image(des.resize((int(des.size[0] * 900 / des.size[1]), 900)), ren, f"{nm}: final-target image vs candidate", height=900).save(p)
    panels[f"ref_{nm}"] = {"image": p, "render": p}
HEADER = ("LEFT: the designer's final-target image of the character's trousers, RIGHT: a clay render of a 3D trousers shell on the body (the right view is cropped differently, and the body is bare and grey). Compare the TROUSERS ONLY: "
          "are they loose and baggy through the thigh and knee, gathered tight into a cuff above the ankle, and waist-high with a fitted waist? Ignore the leaf pattern, colours, belt, tail, any ornaments and the body. "
          "Answer PASS if the baggy-then-gathered shape matches; FAIL and say what differs in <what> (for example still fitted like tights, no gathered cuff, wrong length).")
store_p = REPO / "docs/r14/evidence/base-v1/candidate5/v5i/garment-panels.json"
store = PR.load_store(store_p)
judge = PR.claude_panel_judge(HEADER, {k: str(v["image"]) for k, v in panels.items()}, cwd=out, add_dir=out)
rule = PR.apply_rule(panels, store, judge, candidate="harem-v2")
PR.save_store(store_p, store)
res = {k: {"verdict": v["verdict"], "says": str((v.get("judgements") or [{}])[0].get("reason"))[:300]} for k, v in rule["panels"].items()}
(out / "garment-judge.json").write_text(json.dumps(res, indent=1), "utf-8")
print(json.dumps(res))
