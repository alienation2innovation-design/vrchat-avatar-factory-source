"""Writes PHASE5-AMENDMENT-5.json (supersedes amendment 4's JSON for the build / verify guard): the declared graft checks and the hashes of the code, fixtures, plan evidence and amendment text, BEFORE SUCC2 is built."""
import hashlib
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
from factory.qa import face_graft_checks as G  # noqa: E402
from tools import relay_fidelity_graft as GR  # noqa: E402


def h(f):
    b = (WT / f).read_bytes()
    return hashlib.sha256(b if f.endswith(".npz") else b.replace(bytes([13, 10]), bytes([10]))).hexdigest()


files = ("factory/qa/face_graft_checks.py", "tools/relay_fidelity_graft.py", "tests/unit/qa/test_graft_checks.py", "tests/unit/qa/test_graft_regressions.py", "tests/unit/qa/test_graft_cluster.py",
         "tests/fixtures/phase5_succ1_defects.npz", "tools/relay_fidelity_successor.py", "factory/qa/face_carrier_defects.py", "docs/afgen/relay-false-green/phase5/PHASE5-AMENDMENT-5.md",
         "docs/afgen/relay-false-green/phase5/successor-refine-list.json", "docs/afgen/relay-false-green/phase5/succ2-preflight1.json", "docs/afgen/relay-false-green/phase5/succ2-preflight2.json")
d = {"schema": "relay-phase5-amendment-5/1", "status": "DECLARED before SUCC2 is built", "supersedes": "PHASE5-AMENDMENT-4.json (guard hashes)", "checks": G.declaration(), "max_triangles": GR.MAX_TRIANGLES,
     "fw1_base_cell_m": GR.FW1_BASE_CELL_M, "parent": {"succ1_sha256": "dfc690fe18abd9c91053b3f79cf41dfcb8fa1c8ec80aeb52ceb19d9c9d60ba2a", "source_sha256": "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140"},
     "standing_records": {"paired_gate_run2_commit": "f0957167", "run1": "INSTRUMENT_DEFECT preserved", "amendment4_commit": "6bcea522"}, "code_sha256": {f: h(f) for f in files}}
d["amendment_sha256"] = hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
(WT / "docs/afgen/relay-false-green/phase5/PHASE5-AMENDMENT-5.json").write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(d["amendment_sha256"])
