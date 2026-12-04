"""S6: the Beeruz master is not a Lord Z source (Gary, lord-z seq 395) -- refused by the writer gate, in every place a source can be named."""
import json
from pathlib import Path

import pytest

from tools.phase import writer_gate as WG

REPO = Path(__file__).resolve().parents[3]
BEERUZ_SHA = "7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941ec03d1f"
BEERUZ_GLB = "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037"


@pytest.mark.parametrize("blob", [{"s": BEERUZ_SHA}, {"s": BEERUZ_GLB}, {"p": "builds/_vault/generation/meshy/01a051c4-38f2-7539-a87d-8887d2bd5ded/model.glb"},
                                  {"p": "C:/x/lord-beeruz-0.1.0-meshy-master.blend"}, {"p": "meshy-full-body/model.glb"}])
def test_beeruz_master_is_named_as_a_source_and_refused(blob):
    assert WG.banned_source_problems(blob)


def test_the_ship_body_generation_is_not_banned():
    assert WG.banned_source_problems({"p": "meshy task 01a133db-31ef-776d-b04b-4ed603efae84"}) == []


def test_begin_refuses_a_derivation_from_the_master():
    with pytest.raises(WG.GateRefused, match="Beeruz"):
        WG.begin("tools/phase/s4_rig.py", region="garments-lower", candidate="x", derivation={"kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": BEERUZ_GLB})


def test_grant_refuses_a_spec_naming_the_master(tmp_path):
    spec = tmp_path / "lord-z-spec.json"
    spec.write_text(json.dumps({"out": "lord-z-x", "blend": "builds/_work/lord-beeruz/0.1.0-meshy-master/x.blend"}), encoding="utf-8")
    with pytest.raises(WG.GateRefused, match="Beeruz"):
        WG.grant(["blender", "--python", str(REPO / "tools/phase/s4_rig.py"), "--", str(spec)])


def test_a_receipt_from_the_master_never_verifies(tmp_path):
    import hashlib
    import numpy as np
    npz = tmp_path / "p.npz"
    np.savez(npz, V=np.zeros((3, 3), np.float32), F=np.array([0, 1, 2], np.int32))
    r = {"schema": "af-derivation-receipt/1", "kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": BEERUZ_GLB, "npz_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
         "correspondence": {"p95_mm": 0.1, "tolerance_mm": 1.5}}
    (tmp_path / "p.derivation.json").write_text(json.dumps(r), encoding="utf-8")
    assert any("Beeruz" in x for x in WG.verify_piece(npz))


def test_the_master_derivation_tool_is_retired():
    reg = json.loads((REPO / "contracts/pipeline/writer-gate.json").read_text(encoding="utf-8"))
    assert reg["scripts"]["tools/phase/s2_garment_derive.py"]["class"] == "retired_proxy"


def test_the_ruling_governs_every_region_by_scope_phrase():
    """The seq-55 lesson: a recorded ruling whose scope is not a universal phrase governs nothing.  The Beeruz ruling's scope is 'every Lord Z writer'."""
    from factory.chronicle.run_record import decisions_for
    rows = [json.loads(l) for l in (REPO / "chronicle/lord-z/events.jsonl").read_text(encoding="utf-8").splitlines() if "beeruz-master-is-not-a-lord-z-source" in l]
    assert rows and rows[0]["user_quote"]
    seq = int(rows[0]["seq"])
    for region in ("garments-lower", "garments-upper", "items-jewellery", "trousers", "a-region-nobody-named"):
        assert seq in {int(d["seq"]) for d in decisions_for(REPO, "lord-z", region)}, region


def test_s6_requests_validate_and_run_is_refused_in_an_assistant_session(monkeypatch, tmp_path):
    from tools import s6_meshy_garments as S6
    monkeypatch.setattr(S6, "REQUESTS", tmp_path / "requests.json")   # SR-13 F1.2: plan must never rewrite the tracked evidence file
    assert S6.main(["plan"]) == 0
    assert S6.main(["run"]) == 2                              # no --yes: nothing is spent


def test_garment_component_plans_do_not_list_the_beeruz_generation():
    for cid in ("trousers-sash-panels", "upper-garments", "accessories"):
        doc = json.loads((REPO / ("contracts/components/lord-z/plans/%s.json" % cid)).read_text(encoding="utf-8"))
        assert doc["kind"] == "garment" or cid == "accessories"
        assert WG.banned_source_problems(doc["source_ids"]) == [], cid
        assert any("void-pharaoh-v1/refined/" in s for s in doc["source_ids"]), cid
