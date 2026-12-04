"""Run judge-a on the reference-image panels of a board and write reference-panels.json beside it (Meshy-images order R1)."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import reference_panel as RP  # noqa: E402

bd = Path(sys.argv[1])
cand = sys.argv[2]
store = REPO / "docs/r14/evidence/base-v1/candidate5/reference-panels.json"
res = RP.run(bd, candidate=cand, store_path=store, cwd=bd)
out = {"candidate": cand, "verdict": res["verdict"], "blocking_anatomy": res["blocking_anatomy"], "advisory_fails": res["advisory_fails"], "changed": res.get("changed"), "inherited": res.get("inherited"),
       "panels": {k: {"verdict": v["verdict"], "source": v.get("source"), "judgements": [{x: j.get(x) for x in ("verdict", "where", "reason")} for j in v.get("judgements", [])]} for k, v in res["panels"].items()}}
(bd.parent / "reference-panels.json").write_text(json.dumps(out, indent=1, default=str), "utf-8")
print(res["verdict"], "anatomy:", res["blocking_anatomy"], "advisory:", res["advisory_fails"])
for k, v in out["panels"].items():
    j = v["judgements"][0] if v["judgements"] else {}
    print(k, v["verdict"], "|", str(j.get("where"))[:90], "|", str(j.get("reason"))[:160])
