"""I0 (c): judge-a plate-vs-render on head_front (and the nose crop) for each attempt.  python -m tools.phase.i0_judge <renders_dir>... """
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import prescreen_rule as PR, reference_images as RI, reference_panel as RP  # noqa: E402
HEADER = ("Each file: LEFT the approved Meshy design image of a character's face, RIGHT a clay render of a 3D model of the same place. Is there a bump, nub, bulb or lump under the nose (between the nose and the mouth) "
          "in the RIGHT image that the LEFT image does not have? Answer PASS if there is no such bump on the right; answer FAIL and say what it is in <what> if there is one. Ignore colour, shading and eye state.")
bind = RI.binding(); cams = bind["cameras"]
plate = Image.open(bind["plates"]["front"]["path"]).convert("RGB")
panels = {}
for d in [a for a in sys.argv[1:] if not a.startswith('--')]:
    d = Path(d)
    for nm, at, ortho in (("head_front", [0, 0, 1.62], 0.5), ("nose_front", [0.0, -0.15, 1.535], 0.09)):
        td = Path("C:/Users/developer/AppData/Local/Temp/j1") / f"{nm}.png"
        design = Image.open(td).convert("RGB").resize((800, 800)) if "--textured" in sys.argv and td.exists() else RP._window("front", np.asarray(at), ortho, (800, 800), cams, plate)
        pair = RP.pair_image(design, Image.open(d / f"{nm}.png"), f"{d.name} {nm}", height=560)
        p = d / f"pair_{nm}.png"
        pair.save(p)
        panels[f"{d.name}__{nm}"] = {"image": p, "render": p}
store_p = REPO / ("docs/r14/evidence/base-v1/candidate5/v5i/nose-j1-panels.json" if "--textured" in sys.argv else "docs/r14/evidence/base-v1/candidate5/nose-i0-panels.json")
store = PR.load_store(store_p)
judge = PR.claude_panel_judge(HEADER, {k: str(v["image"]) for k, v in panels.items()}, cwd=Path([a for a in sys.argv[1:] if not a.startswith('--')][0]).parent, add_dir=Path([a for a in sys.argv[1:] if not a.startswith('--')][0]).parent)
rule = PR.apply_rule(panels, store, judge, candidate="i0-nose")
PR.save_store(store_p, store)
res = {k: {"verdict": v["verdict"], "says": str((v.get("judgements") or [{}])[0].get("reason"))[:300]} for k, v in rule["panels"].items()}
print(json.dumps(res, indent=1))
