"""v5i J5: judge-a panel for the belt medallion against the final-target image.  python -m tools.phase.j5_judge <out_dir>"""
import json, sys
from pathlib import Path
from PIL import Image
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import prescreen_rule as PR, reference_panel as RP  # noqa: E402
B = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/garments")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
FT = Image.open(REPO / "assets/reference/lord-beeruz/lord-z-final-target-2026-09-24.png").convert("RGB")
des = FT.crop((360, 425, 540, 515)).resize((900, 450))
ren = Image.open(B / "j5/renders/belt_front.png").convert("RGB").crop((150, 250, 750, 650)).resize((675, 450))
p = out / "ref_medallion.png"
RP.pair_image(des, ren, "belt medallion: final-target crop vs candidate", height=450).save(p)
panels = {"ref_medallion": {"image": p, "render": p}}
HEADER = ("LEFT: the designer's image of a belt with a round green-gem medallion in the middle. RIGHT: a clay/gold render of a 3D round medallion piece sitting on a grey 3D body (the belt itself is not modelled yet, the trousers are the green shape). "
          "Judge ONLY the medallion piece: is it a round gold bezel with a domed gem in the centre, sitting at the centre front of the waist? Ignore the missing belt band, the colour of the gem and the pattern. "
          "Answer PASS if the medallion's form and placement match; FAIL and say what is wrong in <what> (wrong place, not round, no gem dome, wrong size).")
store_p = REPO / "docs/r14/evidence/base-v1/candidate5/v5i/jewelry-panels.json"
store = PR.load_store(store_p)
judge = PR.claude_panel_judge(HEADER, {k: str(v["image"]) for k, v in panels.items()}, cwd=out, add_dir=out)
rule = PR.apply_rule(panels, store, judge, candidate="belt-medallion-v1")
PR.save_store(store_p, store)
res = {k: {"verdict": v["verdict"], "says": str((v.get("judgements") or [{}])[0].get("reason"))[:300]} for k, v in rule["panels"].items()}
(out / "jewelry-judge.json").write_text(json.dumps(res, indent=1), "utf-8")
print(json.dumps(res))
