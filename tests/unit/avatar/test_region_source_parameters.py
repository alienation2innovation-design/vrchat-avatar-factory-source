import hashlib
from pathlib import Path

import pytest

from factory.avatar import region_source_parameters as R


ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "contracts/source/lord-z-torso-parameters.json"
NEW = ROOT / "contracts/source/lord-z/regions/torso-back-pelvis.json"


def test_torso_region_parameter_move_is_byte_identical():
    assert NEW.read_bytes() == OLD.read_bytes()
    assert hashlib.sha256(NEW.read_bytes()).hexdigest() == hashlib.sha256(
        OLD.read_bytes()).hexdigest()


def test_generic_loader_preserves_torso_contract_and_binding():
    source = "353afadc323becfbd671e53d70c58a1fee49f2ca9733c610413e10ae08513973"
    document = R.load(
        repo_root=ROOT, product="lord-z", region="torso-back-pelvis",
        authority={"glb_sha256": source})
    assert document["source_sha256"] == source
    assert document["sha256"] == hashlib.sha256(OLD.read_bytes()).hexdigest()
    assert document["region"] == "torso-back-pelvis"


def test_generic_loader_refuses_unknown_region():
    with pytest.raises(R.RegionSourceParameterRefused, match="no parameter set"):
        R.load(repo_root=ROOT, product="lord-z", region="hands",
               authority={"glb_sha256": "x" * 64})
