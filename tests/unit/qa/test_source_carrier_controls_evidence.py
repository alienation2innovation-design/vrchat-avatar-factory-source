"""The committed controls evidence for the generic carrier tool on Relay: the three rejected carriers FAIL, the verified WHOLEBODY-1 and the generic carrier PASS, bound to the exact hashes.  Evidence of a past run, not a re-run."""
import json
from pathlib import Path

DOC = Path(__file__).resolve().parents[3] / "docs/afgen/source-carrier/relay/negative-controls.json"
REJECTED = {"SUCC1": "dfc690fe18abd9c91053b3f79cf41dfcb8fa1c8ec80aeb52ceb19d9c9d60ba2a", "SUCC2_build1": "9c368e449ed897af7720eb1337dde04706dd357d99e087e079c8fed3bd26c729",
            "FW1": "d35f0fa9e373a3469a040a8e9048f788ff8df194dbc14f37c92369aa5812e09d"}
PASSING = {"WHOLEBODY-1": "5e4b435e41f60c7019957ad458e5fa5ad91ed58e81f30e675df2edaadc0442c9", "GENERIC-1": "b9614684b7adbe50ecc94b24b383bed7d8a69d924202f1bca12bb74d4984a1fc"}


def test_rejected_carriers_fail_and_verified_carriers_pass_on_their_exact_hashes():
    doc = json.loads(DOC.read_text("utf-8"))
    by = {c["label"]: c for c in doc["controls"]}
    assert doc["all_controls_behaved"] and doc["source_sha256"] == "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140"
    for label, sha in REJECTED.items():
        assert by[label]["candidate_sha256"] == sha and by[label]["outcome"] == "FAIL" and by[label]["violated"]
    for label, sha in PASSING.items():
        assert by[label]["candidate_sha256"] == sha and by[label]["outcome"] == "PASS" and not by[label]["violated"]
