"""AMEND-ASM-DELIVERY-1: the explicit source-to-delivery mapping in the assembly contract, and its acceptance gate."""
import copy
import hashlib
import json
from pathlib import Path

import jsonschema
import pytest

from factory.components import catalog

from factory.components import contracts as C
from tools.phase import delivery_acceptance as DA

REPO = Path(__file__).resolve().parents[3]
DOC = json.loads((REPO / "contracts/components/lord-z/assembly.json").read_text(encoding="utf-8"))
SCHEMA = json.loads((REPO / "schema/af-avatar-assembly-1.schema.json").read_text(encoding="utf-8"))


def _doc():
    return copy.deepcopy(DOC)


def test_the_committed_contract_validates_and_maps_every_source_exactly_once():
    jsonschema.validate(DOC, SCHEMA)
    assert C.delivery_problems(DOC) == []
    d = DOC["delivery"]
    assert [m["id"] for m in d["meshes"]] == ["Lord_Z_Base_Body", "Lord_Z_Garments"]
    assert DOC["separate_meshes"] == ["upper-garments", "trousers-sash-panels", "accessories"]   # still SOURCES
    assert all(a["status"] == "REQUIRED_UNPROVEN" for a in d["acceptance"])


def test_a_contract_without_a_delivery_block_still_validates():
    d = _doc()
    del d["delivery"]
    jsonschema.validate(d, SCHEMA)
    assert C.delivery_problems(d) == []


def test_sash_and_banner_are_separate_required_toggles_and_the_vest_is_parked():
    t = {x["id"]: x for x in DOC["delivery"]["toggles"]}
    assert t["sash"]["key"] != t["banner"]["key"]
    assert t["vest"]["status"] == "PARKED" and not t["vest"]["required"]
    assert all(t[i]["status"] == "REQUIRED" for i in ("trousers", "sash", "banner", "rear_panel", "side_flap", "collar", "armbands", "cuffs", "ear_hoops", "forehead_bezel", "trim"))


def test_a_source_in_two_delivery_meshes_is_refused():
    d = _doc()
    d["delivery"]["meshes"][0]["sources"].append("accessories")
    assert any("mapped to both" in p for p in C.delivery_problems(d))


def test_an_unmapped_source_is_refused():
    d = _doc()
    d["delivery"]["meshes"][1]["sources"].remove("accessories")
    assert any("not mapped" in p for p in C.delivery_problems(d))


def test_an_anatomical_source_in_the_garment_mesh_is_refused():
    d = _doc()
    d["delivery"]["meshes"][0]["sources"].remove("tail")
    d["delivery"]["meshes"][1]["sources"].append("tail")
    assert any("body mesh" in p for p in C.delivery_problems(d))


def test_welding_distinct_layers_is_refused_by_the_schema_and_the_validator():
    d = _doc()
    d["delivery"]["meshes"][1]["weld_between_sources"] = True
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(d, SCHEMA)
    assert any("welded" in p for p in C.delivery_problems(d))


def test_a_third_skinned_mesh_a_duplicate_toggle_and_a_toggle_on_the_body_are_refused():
    d = _doc()
    d["delivery"]["meshes"].append({"id": "Extra_Mesh", "kind": "garment", "skinned": True, "sources": [], "weld_between_sources": False, "source_identity": "retained"})
    assert any("skinned" in p for p in C.delivery_problems(d))
    d = _doc()
    d["delivery"]["toggles"].append(copy.deepcopy(d["delivery"]["toggles"][0]))
    assert any("not unique" in p for p in C.delivery_problems(d))
    d = _doc()
    d["delivery"]["toggles"][0]["source"] = "tail"
    assert any("not on a garment mesh" in p for p in C.delivery_problems(d))


def test_dropping_a_required_acceptance_entry_is_refused():
    d = _doc()
    d["delivery"]["acceptance"] = [a for a in d["delivery"]["acceptance"] if a["id"] != "unity_parity"]
    assert any("unity_parity" in p for p in C.delivery_problems(d))


def test_an_accepted_status_in_the_contract_is_refused_by_the_schema():
    d = _doc()
    d["delivery"]["acceptance"][0]["status"] = "PASS"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(d, SCHEMA)


def test_acceptance_is_unproven_today_names_the_missing_identity_and_every_verification():
    probs = DA.acceptance_problems(REPO)
    text = " | ".join(probs)
    assert "no final assembled delivery candidate is registered" in text
    for i in C.DELIVERY_ACCEPTANCE_IDS:
        assert i in text


@pytest.mark.record_not_live
@pytest.mark.parametrize("removed", C.DELIVERY_ACCEPTANCE_IDS)
def test_record_not_live_removing_any_one_of_the_eight_acceptance_entries_is_refused(removed):
    d = _doc()
    d["delivery"]["acceptance"] = [a for a in d["delivery"]["acceptance"] if a["id"] != removed]
    with pytest.raises(jsonschema.ValidationError):                                   # the schema fixes eight
        jsonschema.validate(d, SCHEMA)
    assert any(removed in p for p in C.delivery_problems(d))                          # and so does the semantic validator


@pytest.mark.record_not_live
def test_record_not_live_a_required_toggle_cannot_be_dropped_or_demoted():
    d = _doc()
    d["delivery"]["toggles"] = [t for t in d["delivery"]["toggles"] if t["id"] != "banner"]
    assert any("banner is missing" in p for p in C.delivery_problems(d))
    d = _doc()
    for t in d["delivery"]["toggles"]:
        if t["id"] == "sash":
            t["required"], t["status"] = False, "PARKED"
    assert any("sash must stay required" in p for p in C.delivery_problems(d))


# --- a tmp repo with a registered final delivery candidate and typed evidence -------------------------------------

def _evidence(cand, sources, cid):
    items = {t: {"verdict": "PASS"} for t in C.DELIVERY_REQUIRED_TOGGLES}
    return {"schema": "af-evidence/1", "type": "MEASUREMENT", "tool": "t", "run_utc": "2026-10-23T00:00:00Z",
            "subject": {"candidate_sha256": cand, "sources": dict(sources)},
            "covers": {cid: {"verdict": "PASS", "measured": {"n": 1}, "items": items}}}


def _repo(tmp_path, mutate=None, ident_mutate=None):
    (tmp_path / "contracts/components/lord-z").mkdir(parents=True)
    ctr = tmp_path / DA.CONTRACT
    ctr.write_text(json.dumps(DOC), encoding="utf-8")
    cand_file = tmp_path / "builds/final.fbx"
    cand_file.parent.mkdir(parents=True)
    cand_file.write_bytes(b"final assembled delivery")
    cand = hashlib.sha256(cand_file.read_bytes()).hexdigest()
    sources = {c: hashlib.sha256(c.encode()).hexdigest() for c in catalog.COMPONENT_IDS}
    ident = {"schema": DA.IDENTITY_SCHEMA, "delivery_candidate_sha256": cand, "path": "builds/final.fbx",
             "meshes": [m["id"] for m in DOC["delivery"]["meshes"]], "sources": sources,
             "assembly_contract_sha256": hashlib.sha256(ctr.read_bytes()).hexdigest()}
    if ident_mutate:
        ident_mutate(ident)
    (tmp_path / DA.IDENTITY).parent.mkdir(parents=True)
    (tmp_path / DA.IDENTITY).write_text(json.dumps(ident), encoding="utf-8")
    checks = {}
    for cid in C.DELIVERY_ACCEPTANCE_IDS:
        doc = _evidence(cand, sources, cid)
        if mutate:
            mutate(cid, doc)
        f = tmp_path / ("docs/r14/evidence/ac5/ev-%s.json" % cid)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(doc), encoding="utf-8")
        checks[cid] = {"verdict": "PASS", "evidence": f.relative_to(tmp_path).as_posix(), "evidence_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    (tmp_path / DA.RECORD).write_text(json.dumps({"schema": DA.RECORD_SCHEMA, "candidate_sha256": cand, "checks": checks}), encoding="utf-8")
    return tmp_path


def _rec(r):
    return json.loads((r / DA.RECORD).read_text(encoding="utf-8"))


def test_a_complete_record_with_typed_evidence_for_the_registered_final_candidate_is_accepted(tmp_path):
    assert DA.acceptance_problems(_repo(tmp_path)) == []


def test_one_comprehensive_report_may_cover_several_checks(tmp_path):
    r = _repo(tmp_path)
    rec = _rec(r)
    ident = json.loads((r / DA.IDENTITY).read_text(encoding="utf-8"))
    cov = {cid: _evidence("", {}, cid)["covers"][cid] for cid in C.DELIVERY_ACCEPTANCE_IDS}
    one = {"schema": "af-evidence/1", "type": "MEASUREMENT",
           "subject": {"candidate_sha256": ident["delivery_candidate_sha256"], "sources": ident["sources"]}, "covers": cov}
    f = r / "docs/r14/evidence/ac5/one.json"
    f.write_text(json.dumps(one), encoding="utf-8")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    for cid in rec["checks"]:
        rec["checks"][cid].update(evidence="docs/r14/evidence/ac5/one.json", evidence_sha256=sha)
    (r / DA.RECORD).write_text(json.dumps(rec), encoding="utf-8")
    assert DA.acceptance_problems(r) == []


@pytest.mark.record_not_live
def test_record_not_live_codex_finding_1_the_feasibility_demonstration_cannot_satisfy_any_check(tmp_path):
    """The reproduced false acceptance: every check names toggle-demonstration.json with its correct hash, 11 toggle ids declared, no evidence_kind."""
    r = _repo(tmp_path)
    demo = REPO / "docs/r14/evidence/ac5/toggle-demonstration.json"
    (r / "demo.json").write_bytes(demo.read_bytes())
    rec = _rec(r)
    sha = hashlib.sha256(demo.read_bytes()).hexdigest()
    for cid in rec["checks"]:
        rec["checks"][cid].update(evidence="demo.json", evidence_sha256=sha)
    rec["checks"]["independent_toggles"]["toggles_verified"] = list(C.DELIVERY_REQUIRED_TOGGLES)
    (r / DA.RECORD).write_text(json.dumps(rec), encoding="utf-8")
    probs = DA.acceptance_problems(r)
    assert len([p for p in probs if "not a typed af-evidence/1" in p]) == 8


def _set(**kw):
    def f(cid, d):
        for k, v in kw.items():
            d[k] = v
    return f


def _sub(**kw):
    return lambda cid, d: d["subject"].update(kw)


def _cov(**kw):
    return lambda cid, d: d["covers"][cid].update(kw)


def _only(cid_only, fn):
    return lambda cid, d: fn(cid, d) if cid == cid_only else None


@pytest.mark.record_not_live
@pytest.mark.parametrize("mutate,expect", [
    (_set(type="FEASIBILITY"), "not a MEASUREMENT"),
    (_sub(candidate_sha256="e" * 64), "not the candidate being certified"),
    (_sub(sources={"tail": "0" * 64}), "not the registered source manifest"),
    (lambda cid, d: d.update(covers={"unrelated": d["covers"][cid]}), "does not cover this check"),
    (_cov(verdict="FAIL"), "verdict for this check"),
    (_cov(measured={}), "no measurements"),
    (_only("independent_toggles", lambda cid, d: d["covers"][cid]["items"].pop("banner")), "banner"),
    (_only("independent_toggles", lambda cid, d: d["covers"][cid]["items"].update(sash={"verdict": "FAIL"})), "sash"),
])
def test_record_not_live_hashing_evidence_that_does_not_establish_the_check_is_refused(tmp_path, mutate, expect):
    probs = DA.acceptance_problems(_repo(tmp_path, mutate=mutate))
    assert any(expect in p for p in probs), probs


@pytest.mark.record_not_live
def test_record_not_live_codex_finding_2_a_fabricated_candidate_and_a_missing_registration_are_refused(tmp_path):
    r = _repo(tmp_path / "a")
    rec = _rec(r)
    rec["candidate_sha256"] = "f" * 64
    (r / DA.RECORD).write_text(json.dumps(rec), encoding="utf-8")
    assert any("not for the registered final delivery candidate" in p for p in DA.acceptance_problems(r))
    r2 = _repo(tmp_path / "b")
    (r2 / DA.IDENTITY).unlink()
    probs = DA.acceptance_problems(r2)
    assert any("no final assembled delivery candidate is registered" in p for p in probs)
    assert any("no valid final delivery identity" in p for p in probs)
    with pytest.raises(TypeError):                                                    # no argument can disable the identity check
        DA.acceptance_problems(r, registered=None)


@pytest.mark.record_not_live
def test_record_not_live_a_fitted_piece_hash_is_not_the_assembled_delivery_identity(tmp_path):
    from tools.phase import batch_gate as BG
    piece = sorted(v for v in BG.registered_candidates(REPO).values() if v)[0]
    r = _repo(tmp_path, ident_mutate=lambda i: i.update(delivery_candidate_sha256=piece))
    assert any("do not hash to delivery_candidate_sha256" in p for p in DA.acceptance_problems(r))


@pytest.mark.record_not_live
def test_record_not_live_a_stale_or_incomplete_registration_is_refused(tmp_path):
    def probs(name, fn):
        return DA.acceptance_problems(_repo(tmp_path / name, ident_mutate=fn))
    assert any("different assembly contract" in p for p in probs("a", lambda i: i.update(assembly_contract_sha256="0" * 64)))
    assert any("twelve components" in p for p in probs("b", lambda i: i["sources"].pop("tail")))
    assert any("do not hash" in p for p in probs("c", lambda i: i.update(delivery_candidate_sha256="1" * 64)))
    assert any("not the contract's delivery meshes" in p for p in probs("d", lambda i: i.update(meshes=["Lord_Z_Base_Body"])))
    assert any("does not resolve" in p for p in probs("e", lambda i: i.update(path="builds/missing.fbx")))


@pytest.mark.record_not_live
def test_record_not_live_all_eight_checks_are_required_even_if_the_record_omits_or_the_contract_drops_them(tmp_path):
    r = _repo(tmp_path / "a")
    rec = _rec(r)
    del rec["checks"]["materials"]
    del rec["checks"]["assembly_budget"]
    (r / DA.RECORD).write_text(json.dumps(rec), encoding="utf-8")
    probs = DA.acceptance_problems(r)
    assert any("'materials': missing" in p for p in probs) and any("'assembly_budget': missing" in p for p in probs)
    r2 = _repo(tmp_path / "b")                                                         # contract drops two entries: the checker still demands all eight
    ctr = json.loads((r2 / DA.CONTRACT).read_text(encoding="utf-8"))
    ctr["delivery"]["acceptance"] = [a for a in ctr["delivery"]["acceptance"] if a["id"] not in ("materials", "assembly_budget")]
    (r2 / DA.CONTRACT).write_text(json.dumps(ctr), encoding="utf-8")
    probs2 = DA.acceptance_problems(r2)
    assert any("delivery acceptance lacks materials" in p for p in probs2)
    assert any("delivery acceptance lacks assembly_budget" in p for p in probs2)


def test_batch_gate_uses_the_same_delivery_checker_and_identity():
    from tools.phase import batch_gate as BG
    assert BG.delivery_problems(REPO) == DA.acceptance_problems(REPO)
    assert any("delivery identity" in p for p in BG.batch_problems(run_fixtures=False))
