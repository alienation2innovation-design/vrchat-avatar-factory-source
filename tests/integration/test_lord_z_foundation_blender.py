"""The foundation probe, run for real through the guarded launcher.

Launches the pinned Blender through `tools.lb_qa.run_stage` on the
closed dispatcher with the four census-resolved snapshots, exactly as
`tools.af.lord_z_components measure-foundation` does, into a temporary
staging namespace. Proves the receipt binds the snapshot digests, that
the probe measured what it claims (201 body slices, hand slices, both
P-8k rigs), that it mutated nothing, and that the parent/child
attestation derives PASS.

Skipped, never faked, when the pinned Blender or the gitignored vault
is absent.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af")):
    if p not in sys.path:
        sys.path.insert(0, p)

from factory.components import sourcecensus as SC  # noqa: E402
import lord_z_components as CLI  # noqa: E402

pytestmark = pytest.mark.blender

CENSUS = REPO_ROOT / "contracts" / "source" / "lord-z-full-rebuild-v1.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    if not (REPO_ROOT / "builds" / "_vault").is_dir() or not CENSUS.is_file():
        pytest.skip("the vault is gitignored and absent here")
    staging = tmp_path_factory.mktemp("lord-z-foundation")
    receipt = staging / "measurement-receipt.json"
    rc = CLI.main(["measure-foundation", "--census", str(CENSUS),
                   "--evidence-root", str(REPO_ROOT),
                   "--staging", str(staging / "stage"),
                   "--receipt", str(receipt)])
    launch = json.loads(
        receipt.with_name(receipt.name + ".launch.json").read_text("utf-8"))
    return rc, receipt, launch


def test_the_probe_ran_inside_an_attested_transaction(measured):
    rc, receipt, launch = measured
    assert rc == 0, launch.get("why")
    assert launch["result"] == "MEASURED"
    assert launch["run_stage"]["transaction_attestation"] == "PASS"
    assert launch["run_stage"]["lease_held_across_subprocess"] is True
    assert launch["run_stage"]["stage"] == "lord_z_component_stage"
    assert all(l["enforced"] for l in launch["leases"])
    assert launch["receipt_sha256"] == _sha(receipt)


def test_the_receipt_binds_the_census_digests_and_mutated_nothing(measured):
    _, receipt, _ = measured
    doc = json.loads(receipt.read_text("utf-8"))
    assert doc["schema"] == "af-lord-z-foundation-measurement/1"
    assert doc["mutated_sources"] is False and doc["wrote_blend"] is False
    census = SC.load_census(CENSUS)
    for row in doc["snapshots"]:
        pkg, member = row["source_id"].split("/", 1)
        assert census.packages[pkg].members[member].sha256 == row["sha256"]
    roles = {row["role"] for row in doc["snapshots"]}
    assert roles == {"full_body", "hand4a_right", "p8k_left", "p8k_right"}


def test_the_body_was_sliced_and_the_hand_and_rigs_were_read(measured):
    _, receipt, _ = measured
    doc = json.loads(receipt.read_text("utf-8"))
    body = doc["measured"]["full_body"]["measurement"]
    assert body["slices_z"]["count"] == 201
    assert len(body["slices_z"]["rows"]) == 201
    assert body["triangles"] > 10000
    assert body["whole"]["extent"][2] > 0
    hand = doc["measured"]["hand4a_right"]["measurement"]
    assert len(hand["slices_principal"]["rows"]) == 61
    for side in ("p8k_left", "p8k_right"):
        rig = doc["measured"][side]["measurement"]
        assert rig["armatures"], side
        assert rig["meshes"], side
        assert any(m["vertex_groups"] for m in rig["meshes"]), side


def test_the_snapshots_were_immutable_digest_addressed_copies(measured):
    _, receipt, launch = measured
    job = json.loads(Path(launch["job_path"]).read_text("utf-8"))
    for row in job["snapshots"]:
        path = Path(row["path"])
        assert path.parent.name == row["sha256"]
        assert _sha(path) == row["sha256"]
