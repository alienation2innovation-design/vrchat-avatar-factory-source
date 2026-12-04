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
des = FT.resize((900, 900))
ren = Image.open(B / "j5b/renders/all_front.png").convert("RGB").resize((675, 900))
p = out / "ref_jewelry_set.png"
RP.pair_image(des, ren, "belt medallion: final-target crop vs candidate", height=900).save(p)
panels = {"ref_jewelry_set": {"image": p, "render": p}}
HEADER = ("LEFT: the designer's image of the character wearing gold jewelry. RIGHT: a clay render of the same kind of character with ONLY simple gold bands placed on a bare grey body (the green shape is trousers; the real outfit, vest, belt, ear rings and forehead jewel are not modelled yet). "
          "Judge ONLY the gold bands: is there a neck collar under the chin, an armband on each upper arm, a cuff on each wrist just above the hand, an anklet on each ankle, and a round medallion at the waist centre, each sitting on the right body part? "
          "Ignore missing pieces that are not bands (vest, ear rings, forehead jewel), colours, patterns and band design detail. Answer PASS if every band sits on the right part; FAIL and name the misplaced one in <what>.")
store_p = REPO / "docs/r14/evidence/base-v1/candidate5/v5i/jewelry-set-panels.json"
store = PR.load_store(store_p)
judge = PR.claude_panel_judge(HEADER, {k: str(v["image"]) for k, v in panels.items()}, cwd=out, add_dir=out)
rule = PR.apply_rule(panels, store, judge, candidate="jewelry-set-v1")
PR.save_store(store_p, store)
res = {k: {"verdict": v["verdict"], "says": str((v.get("judgements") or [{}])[0].get("reason"))[:300]} for k, v in rule["panels"].items()}
(out / "jewelry-set-judge.json").write_text(json.dumps(res, indent=1), "utf-8")
print(json.dumps(res))
