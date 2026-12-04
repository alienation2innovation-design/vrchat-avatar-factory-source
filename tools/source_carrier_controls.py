"""NEGATIVE AND POSITIVE CONTROLS for the shared source-preserving carrier tool.

    python -m tools.source_carrier_controls --product P --source S.glb --sha256 H --work-dir D --out evidence.json \
        --control SUCC1=path.glb=FAIL --control WHOLEBODY=path.glb=PASS

Each control runs the GENERIC verification (tools.source_preserving_carrier.verify, with the product's own measured parameters and baseline) on a candidate and compares the outcome with what it must be: rejected carriers must FAIL, a
verified carrier must PASS.  The evidence records every control's hash, outcome, violated checks and keys; a control that behaves unexpectedly makes the run exit nonzero.  A passing held-out source is run through ``verify`` directly."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tools import source_preserving_carrier as SC  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--control", action="append", required=True, help="label=glb=PASS|FAIL")
    ap.add_argument("--face-island")
    ap.add_argument("--baseline")
    a = ap.parse_args(argv)
    spec = SC.Spec(a.product, a.source, a.sha256, a.work_dir, face_island_path=a.face_island, baseline_path=a.baseline)
    results, ok = [], True
    for c in a.control:
        label, path, expect = c.split("=")
        r = SC.verify(spec, path)
        pf = r["preflight_from_file"]
        outcome = "PASS" if r["ok"] else "FAIL"
        behaved = outcome == expect
        ok &= behaved
        results.append({"label": label, "candidate_sha256": r["candidate_sha256"], "expected": expect, "outcome": outcome, "behaved_as_required": behaved, "violated": pf["violated"], "warnings": pf["warnings"],
                        "keys": {k: v for k, v in pf["keys"].items() if not isinstance(v, (list, dict))}})
        print(json.dumps({k: results[-1][k] for k in ("label", "expected", "outcome", "violated")}), flush=True)
    doc = {"schema": "af-source-carrier-controls/1", "product": a.product, "source_sha256": a.sha256, "recipe_version": SC.RECIPE_VERSION, "all_controls_behaved": ok, "controls": results}
    Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
