"""Writes PHASE5-AMENDMENT-3.json: hashes of the FW1 evidence record and of the code that implements refinement rule v3, BEFORE the refinement list exists and before the successor is built."""
import hashlib
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
from tools import relay_fidelity_successor as T  # noqa: E402


def h(f):
    return hashlib.sha256((WT / f).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest()


d = {"schema": "relay-phase5-amendment-3/1", "status": "DECLARED before the refinement list is generated and before the successor is built",
     "supersedes_section": "PHASE5-AMENDMENT-2.md section 3 'Refinement set R' (single-link clusters; chained into a 182 mm ball)",
     "rule_v3": {"canthus_radius_m": T.CANTHUS_RADIUS_M, "canthus_offset_m": T.CANTHUS_OFFSET_M, "cover_radius_m": T.COVER_RADIUS_M, "refine_radius_m": T.REFINE_RADIUS_M, "cell_ratio": T.REFINE_RATIO,
                 "max_vertices": T.MAX_VERTICES, "collar_boxes": "half 0.035 m about each of the S3 collar centres", "untouched_pad": "14 mm + two base cells", "untouched_identical_fraction_required": 1.0},
     "fw1_evidence_sha256": h("docs/afgen/relay-false-green/phase5/fw1-evidence.json"), "amendment2_sha256": json.loads((WT / "docs/afgen/relay-false-green/phase5/PHASE5-AMENDMENT-2.json").read_text("utf-8"))["amendment_sha256"],
     "code_sha256": {f: h(f) for f in ("tools/relay_fidelity_successor.py", "factory/qa/face_carrier_defects.py", "docs/afgen/relay-false-green/phase5/PHASE5-AMENDMENT-3.md")}}
d["amendment_sha256"] = hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
(WT / "docs/afgen/relay-false-green/phase5/PHASE5-AMENDMENT-3.json").write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(d["amendment_sha256"])
