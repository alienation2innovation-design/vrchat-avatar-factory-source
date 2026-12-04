"""Writes PHASE5-AMENDMENT-2.json (hashes of the declared checks and their code) BEFORE FW1 is measured with them and before the successor is built."""
import hashlib
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
from factory.qa import face_carrier_defects as D  # noqa: E402


def h(f):
    return hashlib.sha256((WT / f).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest()


d = {"schema": "relay-phase5-amendment-2/1", "status": "DECLARED before FW1 is measured with these checks and before any successor is built", "checks": D.declaration(),
     "code_sha256": {f: h(f) for f in ("factory/qa/face_carrier_defects.py", "tests/unit/qa/test_carrier_defects.py", "docs/afgen/relay-false-green/phase5/PHASE5-AMENDMENT-2.md")},
     "fw1_sha256": "d35f0fa9e373a3469a040a8e9048f788ff8df194dbc14f37c92369aa5812e09d", "source_sha256": "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140",
     "preview_id": "pv-ca2d1de1acd1", "captures": [1, 2, 50, 51, 54, 55, 64, 65],
     "successor": {"count": 1, "base": "FW1 recipe: profile fw-a, seed 11, FW1 base cell", "refine_cell_ratio": 0.35, "canthus_ball_radius_m": 0.014, "canthus_offset_m": 0.017, "cluster_merge_m": 0.012,
                   "ball_margin_m": 0.008, "ball_min_radius_m": 0.010, "max_vertices": 80000, "untouched_identical_fraction_required": 1.0, "untouched_pad": "ball radius + two base cells"}}
d["amendment_sha256"] = hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
(WT / "docs/afgen/relay-false-green/phase5/PHASE5-AMENDMENT-2.json").write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(d["amendment_sha256"])
