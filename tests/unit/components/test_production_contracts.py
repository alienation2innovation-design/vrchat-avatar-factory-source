"""The COMMITTED contracts/components/lord-z/ tree, not a fixture.

The synthetic suites prove the rules; this module proves the generated
production documents obey them: twelve plans pinned to the committed
foundation's loader-computed digest, a topological order that respects
every dependency, bidirectional interfaces, and a measurement receipt
that still hashes to what the foundation binds -- when the gitignored
receipt is present. Its absence in a worktree is a skip, never a pass.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.components import catalog
from factory.components.contracts import (
    interface_mismatches,
    load_assembly,
    load_component_plans,
    load_foundation,
    topological_order,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
TREE = REPO_ROOT / "contracts" / "components" / "lord-z"

pytestmark = pytest.mark.skipif(
    not (TREE / "foundation.json").is_file(),
    reason="the production foundation has not been generated in this checkout")


@pytest.fixture(scope="module")
def foundation():
    return load_foundation(REPO_ROOT)


@pytest.fixture(scope="module")
def plans(foundation):
    return load_component_plans(REPO_ROOT, foundation)


def test_the_twelve_plans_exist_and_pin_the_committed_foundation(foundation, plans):
    assert set(plans) == set(catalog.COMPONENT_IDS)
    for plan in plans.values():
        assert plan.foundation_sha256 == foundation.sha256


def test_the_committed_foundation_digest_is_recomputed_not_stored(foundation):
    doc = json.loads((TREE / "foundation.json").read_text("utf-8"))
    assert "sha256" not in doc
    assert catalog.foundation_digest_of(doc) == foundation.sha256


def test_the_committed_foundation_discloses_its_superseded_source(foundation):
    doc = foundation.document
    assert doc["source_status"] == "SUPERSEDED_SOURCE_NOT_FOR_ASSEMBLY"
    assert doc["source_supersession_event_id"] == (
        "13d123f1-a247-5b32-838c-b797587b5056")


def test_the_order_is_topological_and_the_interfaces_are_bidirectional(
        foundation, plans):
    order = topological_order(foundation)
    seen = set()
    for cid in order:
        assert set(foundation.dependencies[cid]) <= seen, cid
        seen.add(cid)
    assert interface_mismatches(plans) == ()


def test_the_assembly_pins_the_same_foundation_and_all_twelve(foundation):
    assembly = load_assembly(REPO_ROOT, foundation)
    assert assembly["foundation_sha256"] == foundation.sha256
    assert tuple(assembly["inputs"]) == catalog.COMPONENT_IDS


def test_unmeasured_values_are_declared_not_numbered(foundation):
    doc = foundation.document
    for iid, row in doc["interfaces"].items():
        st = row["station"]
        if st["z_m"] == "UNMEASURED":
            assert st["confidence"] == "UNMEASURED", iid
            assert row["plane_normal"] == "UNMEASURED", iid
            assert row["local_frame"] == "UNMEASURED", iid
        else:
            assert st["confidence"] in ("HIGH", "MEDIUM", "LOW"), iid
            assert isinstance(row["perimeter_m"], float), iid
    # the fused trousers hide the hips and knees; nothing invented them
    for iid in ("hip-left", "hip-right", "knee-left", "knee-right"):
        assert doc["interfaces"][iid]["station"]["z_m"] == "UNMEASURED"


def test_both_p8k_wrist_loops_are_measured_separately(foundation):
    doc = foundation.document
    left = doc["interfaces"]["wrist-left"]["measured"]["p8k_seam_ring"]
    right = doc["interfaces"]["wrist-right"]["measured"]["p8k_seam_ring"]
    assert left["confidence"] == "HIGH" and right["confidence"] == "HIGH"
    assert left["vertices"] == 61 and right["vertices"] == 55
    assert left["perimeter_m"] != right["perimeter_m"]
    assert left["frame"]["origin_m"][0] > 0 > right["frame"]["origin_m"][0]
    assert doc["chirality"]["character_left_is"] == "+X"


def test_the_measurement_receipt_still_hashes_to_the_foundation(foundation):
    measurement = foundation.document["measurement"]
    receipt = REPO_ROOT / Path(*measurement["receipt_path"].split("/"))
    if not receipt.is_file():
        pytest.skip("the measurement receipt lives under gitignored builds/")
    actual = hashlib.sha256(receipt.read_bytes()).hexdigest()
    assert actual == measurement["receipt_sha256"]
    doc = json.loads(receipt.read_text("utf-8"))
    bound = {s["source_id"]: s["sha256"] for s in measurement["sources"]}
    for row in doc["snapshots"]:
        assert bound[row["source_id"]] == row["sha256"]
    launch = json.loads(
        receipt.with_name(receipt.name + ".launch.json").read_text("utf-8"))
    assert launch["result"] == "MEASURED"
    assert launch["run_stage"]["transaction_attestation"] == "PASS"


def test_the_sources_are_the_census_anchors(foundation):
    bound = {s["source_id"]: s["sha256"]
             for s in foundation.document["measurement"]["sources"]}
    assert bound["meshy-full-body/model.glb"] == (
        "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037")
    assert bound["meshy-hand4a-right/model.glb"] == (
        "4dfb9985181c00bc8fd10c04b56407b0a777f6167ad9fd283d261e9765805aa0")
    assert bound["p1-ladder-v4-p-8k/left/candidate.blend"] == (
        "7f17bd6a49b5c01be8762153a3f473b3e8c8166f28cc5ca167138a5ee95d27f9")
    assert bound["p1-ladder-v4-p-8k/right/candidate.blend"] == (
        "d2b008d50254111be3a74e97e0253407933a1dbc1ba4ab427529b994955296c7")
