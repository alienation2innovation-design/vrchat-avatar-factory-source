"""Writes PHASE5-AMENDMENT-6.json: the declared whole-avatar method + preflight and the hashes of the code, fixtures and text, BEFORE the first whole-avatar build."""
import hashlib
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
from factory.qa import face_preflight as PF  # noqa: E402
from tools import relay_fidelity_wholebody as WB  # noqa: E402

d = {"schema": "relay-phase5-amendment-6/1", "status": "DECLARED before the first whole-avatar build", "supersedes": "PHASE5-AMENDMENT-5.json (carrier method)",
     "preflight": PF.declaration(), "whole_avatar": WB.declaration(), "max_correction_iterations": 3,
     "parent": {"source_sha256": "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140", "rejected": {"succ1": "dfc690fe18abd9c91053b3f79cf41dfcb8fa1c8ec80aeb52ceb19d9c9d60ba2a", "succ2_b1": "9c368e449ed897af7720eb1337dde04706dd357d99e087e079c8fed3bd26c729", "fw1": "d35f0fa9e373a3469a040a8e9048f788ff8df194dbc14f37c92369aa5812e09d"}},
     "standing_records": {"rejection_ruling_commit": "6df0be19", "paired_gate_run2_commit": "f0957167"},
     "code_sha256": {f: WB.file_sha(f) for f in WB.HASHED if not f.endswith("AMENDMENT-6.json")}}
d["amendment_sha256"] = hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
(WT / WB.AMENDMENT).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(d["amendment_sha256"])
