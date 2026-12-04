"""python make_env.py <step.py> -> writes FOREARM_TARGET_R5/env_<step>.json (af-diagnostic-envelope/1) for the current bytes of that step"""
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
D = OUT.parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
step = Path(sys.argv[1]).resolve()
CAND = "2039ce4ac232e1edf621383945b31dd11b3e87a1b8f34220eb3e5b9cc6f435b8"
copy = D / "z4m_COPY_DIAGNOSTIC.blend"
env = {"schema": "af-diagnostic-envelope/1", "product_id": "lord-z", "candidate_sha256": CAND, "region": "forearm-left", "operation": "target_development",
       "recipe_id": "forearm-own-surface-correction-r5", "step_sha256": sha(step), "output_dir": str(OUT), "outputs": [], "protected": [{"path": str(copy), "sha256": CAND}]}
p = OUT / ("env_%s.json" % step.stem)
p.write_text(json.dumps(env, indent=1), encoding="utf-8")
print(p)
