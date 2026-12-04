"""Y0: a ship master pointer cites only recorded links and must carry a PER_REGION source_authority (a single vault claim is false provenance)."""
import json
import hashlib

import pytest

from tools.phase import master_pointer as MP


def make(tmp_path, content=b"x"):
    p = tmp_path / "a.blend"
    p.write_bytes(content)
    return p, hashlib.sha256(content).hexdigest()


def test_a_chain_link_must_hash_to_its_record(tmp_path):
    p, h = make(tmp_path)
    MP.link("a", str(p), h, "rec.json")
    with pytest.raises(MP.PointerRefused):
        MP.link("a", str(p), "0" * 64, "rec.json")


def test_pointer_carries_per_region_authority_and_the_measured_sha(tmp_path):
    p, h = make(tmp_path)
    doc = MP.build(str(p), [MP.link("ship", str(p), h, "rec.json")], "test")
    assert doc["current_sha256"] == h and doc["promoted_utc"] is None
    sa = doc["source_authority"]
    assert sa["mode"] == "PER_REGION"
    assert {r["source"][:8] for r in sa["regions"]} == {"353afadc", "54cde75e"}
    assert "torso-back-pelvis lineage" in sa["regions"][0]["binds"]


def test_single_vault_claim_is_refused(tmp_path):
    p, h = make(tmp_path)
    single = {"mode": "SINGLE", "record": "x", "regions": [{"source": "3" * 64, "binds": ["everything"]}]}
    with pytest.raises(MP.PointerRefused):
        MP.build(str(p), [MP.link("ship", str(p), h, "rec.json")], "t", source_authority=single)
    one_region = {"mode": "PER_REGION", "record": "x", "regions": [{"source": "3" * 64, "binds": ["everything"]}]}
    with pytest.raises(MP.PointerRefused):
        MP.build(str(p), [MP.link("ship", str(p), h, "rec.json")], "t", source_authority=one_region)


def test_current_must_be_a_link_of_the_chain(tmp_path):
    p, h = make(tmp_path)
    q, h2 = make(tmp_path / ".", b"y") if False else (tmp_path / "b.blend", None)
    q.write_bytes(b"other")
    with pytest.raises(MP.PointerRefused):
        MP.build(str(q), [MP.link("ship", str(p), h, "rec.json")], "t")


def test_the_committed_ship_pointer_reads_for_the_source_link():
    from pathlib import Path
    repo = Path(__file__).resolve().parents[3]
    d = json.loads((repo / "avatar-projects" / "lord-z" / "ship" / "CURRENT-SHIP-MASTER.json").read_text("utf-8"))
    assert d["source_authority"]["mode"] == "PER_REGION" and len(d["chain"]) >= 3 and d["current_sha256"] in {l["sha256"] for l in d["chain"]}
