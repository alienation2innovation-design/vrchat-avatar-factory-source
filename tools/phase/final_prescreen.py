"""Judge-a prescreen of the clothing-ready body on its on-body panels (six panels, geometry only), recorded; judge-b is UNAVAILABLE (xAI team has no credits) and is not run."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import prescreen_rule as PR  # noqa: E402

it = sys.argv[1]
bd = REPO / f"docs/r14/evidence/base-v1/candidate5/assembly/clothing-ready/{it}/board"
keys = ["full_front", "full_back", "left_side", "head_front", "hand_left", "hand_right"]
header = ("You are a strict visual QA prescreen for the GEOMETRY of a clean nude 3D avatar body (the WHOLE assembled body, hands attached from a previously built accepted hand design). Each image (use the Read tool on every file) is a view panel with TWO "
          "identical-camera rows from top to bottom: SOURCE clay of the exact extracted source surface (the hands and the pelvis are not in the source row: they are neutral fill or absent there, that is expected), CANDIDATE clay (geometry only), then a silhouette-difference strip. "
          "Judge the CANDIDATE row: is the anatomy right (a body, a head with ears, two arms with five-digit hands, a tail, legs and feet), nothing missing, no torn or creased bands, hard steps, folds, spikes or crumpled geometry, and no visible seam or gap at the wrists? "
          "Surface roughness alone and softness are notes; 'anatomy does not match the source' (a wrong shape or a missing part) is the only FAIL class that matters here.")
panels = {k: {"render": bd / "rows" / f"{k}__cand_geo.png", "image": bd / f"{k}.png"} for k in keys}
missing = [str(v["render"]) for v in panels.values() if not v["render"].is_file()]
if missing:
    raise SystemExit("missing renders: " + ", ".join(missing[:3]))
store_p = REPO / "docs/r14/evidence/base-v1/candidate5/prescreen-panels.json"
store = PR.load_store(store_p)
rule = PR.apply_rule(panels, store, PR.claude_panel_judge(header, {k: str(v["image"]) for k, v in panels.items()}, cwd=bd, add_dir=bd), candidate=f"assembly:{it}")
PR.save_store(store_p, store)
res = {"candidate": it, "judge": "judge-a (claude cli panel judge, prescreen_rule)", "verdict": rule["verdict"], "panels": rule["panels"], "changed": rule["changed"], "inherited": rule["inherited"], "blocking": rule["blocking"], "judge_noise": rule["judge_noise"],
       "judge_b": "UNAVAILABLE: xAI HTTP 403 (team has no credits); waived by Gary's seq-299 ruling"}
(bd.parent / "prescreen.json").write_text(json.dumps(res, indent=1, default=str), "utf-8")
print(json.dumps({k: res[k] for k in ("verdict", "changed", "blocking", "judge_noise")}, default=str))
for k, v in rule["panels"].items():
    print(k, v.get("verdict"), "|", (v.get("judgements") or [{}])[0].get("reason", "")[:200])
