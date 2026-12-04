"""Z2c / SR-16 (AC-2.1): the queue refuses without a reference comparison and with any listed deviation, AND its evidence must resolve, bind hashes and cover the candidate's whole piece inventory.
Astra P1 (docs/reviews/CODEX-ASTRA-GARMENT-REVIEW-2026-10-22.md) is a PERMANENT failing fixture: a fabricated-shaped record whose files do not exist, and an empty garment list, must both refuse."""
import hashlib

import pytest

from tools.phase import pack_fidelity as PF

CAND = "c" * 64


def _file(tmp_path, name, data=b"x"):
    p = tmp_path / name
    p.write_bytes(data + name.encode())
    return str(p), hashlib.sha256(p.read_bytes()).hexdigest()


def clean(tmp_path, pieces=("trousers",)):
    aut, aut_sha = _file(tmp_path, "authority.glb")
    ev, ev_sha = _file(tmp_path, "anatomy.json")
    gs = []
    for pc in pieces:
        sheet, sheet_sha = _file(tmp_path, "sheet_%s.jpg" % pc)
        evid, evid_sha = _file(tmp_path, "board_%s.png" % pc)
        pc_sha = hashlib.sha256(pc.encode()).hexdigest()
        ident = {"mode": "PRODUCTION_FULL_MATERIAL", "satisfies_production_evidence": True, "body": {"blend_sha256": "b" * 64}, "components": [{"npz_sha256": pc_sha}], "views": [{"name": "front", "sha256": evid_sha}]}
        idp = tmp_path / ("identity_%s.json" % pc)
        idp.write_text(__import__("json").dumps(ident))
        gs.append({"board_identity": str(idp), "piece": pc, "sheet": sheet, "sheet_sha256": sheet_sha, "views": ["full", "closeup"], "resolution": "inspection", "verdict": "PASS", "evidence": evid, "evidence_sha256": evid_sha,
                   "piece_sha256": pc_sha, "judge": "Lead (not Gary)", "deviations": []})
    return {"schema": "af-reference-comparison/1", "candidate": "x", "candidate_sha256": CAND,
            "anatomy": {"authority_path": aut, "authority_sha256": aut_sha, "instrument": "arm_proportions", "verdict": "PASS", "evidence": ev, "evidence_sha256": ev_sha},
            "garments": gs}


def test_a_clean_bound_comparison_covering_the_inventory_opens_the_queue(tmp_path):
    assert PF.queue_problems(clean(tmp_path, ("trousers", "sash")), tmp_path, ["trousers", "sash"], CAND) == []


def test_no_comparison_refuses():
    assert PF.queue_problems(None)
    assert PF.queue_problems({})


def test_P1_fabricated_shaped_record_with_files_that_do_not_exist_refuses():
    r = {"schema": "af-reference-comparison/1", "anatomy": {"authority": "NONEXISTENT", "evidence": "NONEXISTENT", "verdict": "PASS"}, "garments": []}
    assert PF.queue_problems(r)                                                       # observed [] before AC-2
    r["garments"] = [{"piece": "trousers", "sheet": "NONEXISTENT", "evidence": "NONEXISTENT", "resolution": "inspection", "verdict": "PASS"}]
    probs = PF.queue_problems(r, expected_pieces=["trousers"])
    assert any("does not resolve" in p for p in probs) and any("not bound to a candidate" in p for p in probs) and any("no judge" in p for p in probs)


def test_P1_an_empty_garment_list_refuses_when_the_candidate_contains_pieces(tmp_path):
    r = clean(tmp_path)
    r["garments"] = []
    probs = PF.queue_problems(r, tmp_path, ["trousers", "sash", "panel"], CAND)
    assert [p for p in probs if "has no comparison for it" in p] and len([p for p in probs if "has no comparison for it" in p]) == 3
    assert any("completeness cannot be confirmed" in p for p in PF.queue_problems(r, tmp_path, None, CAND))


def test_an_omitted_extra_or_duplicated_piece_refuses(tmp_path):
    r = clean(tmp_path, ("trousers", "sash"))
    assert any("no comparison for it" in p for p in PF.queue_problems(r, tmp_path, ["trousers", "sash", "panel"], CAND))
    assert any("not in the candidate's piece inventory" in p for p in PF.queue_problems(r, tmp_path, ["trousers"], CAND))
    r["garments"].append(dict(r["garments"][0]))
    assert any("compared twice" in p for p in PF.queue_problems(r, tmp_path, ["trousers", "sash"], CAND))


def test_a_changed_evidence_file_or_another_candidate_hash_refuses(tmp_path):
    r = clean(tmp_path)
    (tmp_path / "board_trousers.png").write_bytes(b"edited after the comparison")
    assert any("sha256 does not match" in p for p in PF.queue_problems(r, tmp_path, ["trousers"], CAND))
    r2 = clean(tmp_path)
    assert any("is not the candidate being queued" in p for p in PF.queue_problems(r2, tmp_path, ["trousers"], "d" * 64))
    r3 = clean(tmp_path)
    del r3["garments"][0]["evidence_sha256"]
    assert any("names no sha256" in p for p in PF.queue_problems(r3, tmp_path, ["trousers"], CAND))


def test_one_listed_deviation_refuses_even_if_the_verdict_says_pass(tmp_path):
    r = clean(tmp_path)
    r["garments"][0]["deviations"] = [{"aspect": "silhouette", "note": "hip lobe"}]
    probs = PF.queue_problems(r, tmp_path, ["trousers"], CAND)
    assert any("DEVIATION" in p for p in probs) and any("failed gate" in p for p in probs)


def test_low_resolution_one_view_or_missing_anatomy_refuses(tmp_path):
    r = clean(tmp_path)
    r["garments"][0]["resolution"] = "thumbnail"
    r["garments"][0]["views"] = ["full"]
    r["anatomy"] = None
    probs = PF.queue_problems(r, tmp_path, ["trousers"], CAND)
    assert any("inspection resolution" in p for p in probs) and any("OUTPUT" in p for p in probs) and any("fewer than two" in p for p in probs)


def test_an_anatomy_deviation_refuses(tmp_path):
    r = clean(tmp_path)
    r["anatomy"]["deviations"] = [{"aspect": "silhouette", "note": "fused digits"}]
    assert any("anatomy: DEVIATION" in p for p in PF.queue_problems(r, tmp_path, ["trousers"], CAND))


def test_a_diagnostic_board_cannot_satisfy_a_production_evidence_slot(tmp_path):
    r = clean(tmp_path)
    idp = tmp_path / "identity_trousers.json"
    ident = __import__("json").loads(idp.read_text())
    ident["mode"], ident["satisfies_production_evidence"] = "DIAGNOSTIC", False
    idp.write_text(__import__("json").dumps(ident))
    assert any("a diagnostic cannot satisfy a production evidence slot" in p for p in PF.queue_problems(r, tmp_path, ["trousers"], CAND))
    r2 = clean(tmp_path)
    del r2["garments"][0]["board_identity"]
    assert any("no render identity" in p for p in PF.queue_problems(r2, tmp_path, ["trousers"], CAND))
