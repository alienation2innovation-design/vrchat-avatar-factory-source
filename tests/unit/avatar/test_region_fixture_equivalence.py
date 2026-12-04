import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PROOF = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/region-generic-fixture-equivalence.json"


def test_committed_region_generic_fixture_table_is_complete_and_equivalent():
    proof = json.loads(PROOF.read_text("utf-8"))
    ids = {row["id"] for row in proof["rows"]}
    assert proof["parameter_files"]["byte_identical"] is True
    assert proof["all_equivalent"] is True
    assert proof["row_count"] >= 12
    assert {"c-flat-001", "v2-c001", "v2-c002", "v2-c003", "v2-c004", "v2-c005"} <= ids
    assert any(name.startswith("rendered-") for name in ids)
    assert any(name.startswith("c006-plan-") for name in ids)
    assert all(row["byte_identical_problems"] for row in proof["rows"])
