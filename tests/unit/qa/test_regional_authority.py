"""Regional-authority composition gate (Gary rejected a whole-avatar preview that carried candidate04's clothing on legacy hands, 2026-10-11).  Mutations of the REAL combined composition must each be refused; the unmutated one passes.
Needs the coordinating checkout's builds/ (the combined candidate record); skipped where it is absent."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import appearance_authority as AA
from factory.avatar import regional_authority as RA

REPO = Path(__file__).resolve().parents[3]
DATA = Path("C:/Projects/vrchat-avatar-factory")
COMBINED = DATA / "builds/_work/lord-z-sale/c04-on-b328-20261011b"
pytestmark = pytest.mark.skipif(not (COMBINED / "combined.blend").is_file() or not (DATA / "builds/_vault/appearance/lord-z/astral-diamond-candidate04").is_dir(), reason="needs the coordinating checkout's builds/")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def composition(tmp_path, digest_edit=None, replay_edit=None):
    pol = RA.policy(DATA, "lord-z")
    dg = json.loads((COMBINED / "geometry-digest-combined.json").read_text("utf-8"))
    if digest_edit:
        digest_edit(dg)
    dp = tmp_path / "digest.json"
    dp.write_text(json.dumps(dg), "utf-8")
    rp = COMBINED / "replay.json"
    if replay_edit:
        rd = json.loads(rp.read_text("utf-8"))
        replay_edit(rd)
        rp = tmp_path / "replay.json"
        rp.write_text(json.dumps(rd), "utf-8")
        for f in COMBINED.glob("*.png"):
            (tmp_path / f.name).write_bytes(f.read_bytes()) if False else None
    return {"schema": RA.SCHEMA, "kind": "WHOLE_AVATAR", "label": "t", "approval": "NOT_APPROVED", "geometry_base": {"sha256": pol["geometry_base"]["sha256"]},
            "hand_wrist_provenance": {"sha256": pol["hand_wrist_provenance"]["sha256"]},
            "regions": {"hands_wrists": "geometry_base", "cuffs": "geometry_base", "non_body_objects": "geometry_base", "clothing": "exact_appearance_candidate"},
            "digest_record": {"path": str(dp), "sha256": sha(dp)}, "appearance": {"binding": AA.exact_binding(DATA, "lord-z"), "replay": {"path": str(rp), "sha256": sha(rp)}}}


def problems(comp, cand=None):
    return RA.composition_problems(DATA, "lord-z", comp, candidate_sha256=cand or sha(COMBINED / "combined.blend"))


def test_the_real_combined_composition_is_now_refused_only_for_its_rejected_garments(tmp_path):
    """pv-cc51980bebfd: composition, hands and appearance proofs all hold; the legacy clothing and cuffs themselves were rejected by Gary (2026-10-11)."""
    probs = problems(composition(tmp_path))
    assert len(probs) == 1 and "REJECTED" in probs[0] and "COMPLETED_GARMENT" in probs[0]


def test_the_policy_pins_the_approved_base_and_scopes_candidate04_to_material_only():
    pol = RA.policy(REPO, "lord-z")
    assert pol["geometry_base"]["sha256"] == "b328e3823647d664a506a498e42eacf83237ebe5536e0608994bd9a02f170293"
    assert pol["hand_wrist_provenance"]["sha256"] == "e98e90a69157eabbfebbd82a99294da4d5b5f3eb5e778d3277337a7c1d99101d"
    sc = pol["appearance_scopes"]["astral-diamond-candidate04"]
    assert sc["scope"] == "MATERIAL_APPEARANCE_ONLY" and sc["geometry_authority"] is False
    assert set(pol["required_for_whole_avatar"]) == {"hands_wrists", "cuffs", "non_body_objects", "clothing"}


def test_the_hand_materials_and_hand_geometry_are_identical_to_the_geometry_base():
    pin = json.loads((REPO / RA.policy(REPO, "lord-z")["geometry_base"]["geometry_digest"]["path"]).read_text("utf-8"))
    dg = json.loads((COMBINED / "geometry-digest-combined.json").read_text("utf-8"))
    assert dg["hands_wrists"] == pin["hands_wrists"] and dg["hands_wrists"]["faces"] == 7638
    assert dg["cuffs"] == pin["cuffs"] and dg["whole_geometry_sha256"] == pin["whole_geometry_sha256"]
    assert dg["materials"]["Material_0"] == pin["materials"]["Material_0"] and dg["materials"]["Material_0.001"] == pin["materials"]["Material_0.001"]


def test_must_fail__no_composition_or_an_unknown_kind(tmp_path):
    assert any("no `composition`" in p for p in problems(None))
    c = composition(tmp_path)
    c["kind"] = "ALMOST"
    assert problems(c)


@pytest.mark.parametrize("kw,why", [
    (dict(label="whole avatar"), "label beginning 'PARTIAL'"),
    (dict(partial_reasons=[]), "say why"),
    (dict(approval="NOT_APPROVED"), "approval REFUSED"),
])
def test_must_fail__a_partial_composition_must_label_itself_explain_and_refuse_approval(kw, why):
    c = RA.partial_composition(["legacy hands"])
    c.update(kw)
    assert any(why in p for p in RA.composition_problems(DATA, "lord-z", c))
    assert RA.composition_problems(DATA, "lord-z", RA.partial_composition(["legacy hands"])) == []


def test_must_fail__a_missing_region_or_the_wrong_authority_for_a_region(tmp_path):
    c = composition(tmp_path)
    del c["regions"]["cuffs"]
    assert any("cuffs is not resolved" in p for p in problems(c))
    c = composition(tmp_path)
    c["regions"]["hands_wrists"] = "exact_appearance_candidate"
    assert any("hands_wrists resolves to" in p for p in problems(c))
    c = composition(tmp_path)
    c["regions"]["clothing"] = "geometry_base"
    assert any("clothing resolves to" in p for p in problems(c))


def test_must_fail__wrong_geometry_base_or_wrong_hand_provenance(tmp_path):
    c = composition(tmp_path)
    c["geometry_base"]["sha256"] = "0" * 64
    assert any("geometry_base is not the declared" in p for p in problems(c))
    c = composition(tmp_path)
    c["hand_wrist_provenance"]["sha256"] = "1" * 64
    assert any("hand_wrist_provenance" in p for p in problems(c))


@pytest.mark.parametrize("edit,why", [
    (lambda d: d["hands_wrists"].__setitem__("vertices", "f" * 64), "region hands_wrists"),
    (lambda d: d["hands_wrists"].__setitem__("uv", "e" * 64), "region hands_wrists"),
    (lambda d: d["cuffs"].__setitem__("LeftForearmCuff", {}), "region cuffs"),
    (lambda d: d["non_body_objects"].pop("LeftEye"), "region non_body_objects"),
    (lambda d: d.__setitem__("whole_geometry_sha256", "d" * 64), "replaced geometry"),
    (lambda d: d["materials"].__setitem__("Material_0", ["Image_0_armskin|packed:" + "c" * 64 + "|(4096, 4096)"]), "Material_0"),
    (lambda d: d["materials"].__setitem__("LB_Beeruz_Teeth", ["x|file:" + "b" * 64 + "|(1, 1)"]), "outside every authorized"),
    (lambda d: d.__setitem__("digest_script_sha256", "a" * 64), "current digest tool"),
    (lambda d: d.__setitem__("blend_file_sha256", "9" * 64), "previewed candidate's bytes"),
])
def test_must_fail__geometry_or_unauthorized_material_replaced_by_the_appearance_authority(tmp_path, edit, why):
    assert any(why in p for p in problems(composition(tmp_path, digest_edit=edit))), problems(composition(tmp_path, digest_edit=edit))


def test_must_fail__the_appearance_candidates_own_blend_is_not_whole_avatar_geometry(tmp_path):
    cand = AA.exact_binding(DATA, "lord-z")["candidate_blend_sha256"]
    c = composition(tmp_path, digest_edit=lambda d: d.__setitem__("blend_file_sha256", cand))
    assert any("MATERIAL_APPEARANCE_ONLY" in p for p in RA.composition_problems(DATA, "lord-z", c, candidate_sha256=cand))


def test_must_fail__a_binding_that_is_not_the_exact_candidate_or_a_replay_that_is_not_its_authoring(tmp_path):
    c = composition(tmp_path)
    c["appearance"]["binding"]["material_maps"]["diamond_base"] = "0" * 64
    assert any("appearance_binding" in p for p in problems(c))
    c = composition(tmp_path, replay_edit=lambda r: r["authority"].__setitem__("projection_json", "0" * 64))
    assert any("projection_json" in p for p in problems(c))
    c = composition(tmp_path, replay_edit=lambda r: r["authority"].__setitem__("manifest_sha256", "0" * 64))
    assert any("live exact appearance candidate manifest" in p for p in problems(c))


def test_a_product_without_regional_authority_is_not_gated(tmp_path):
    (tmp_path / "avatar-projects/relay").mkdir(parents=True)
    (tmp_path / "avatar-projects/relay/PROJECT.json").write_text("{}", "utf-8")
    assert RA.composition_problems(tmp_path, "relay", None) == [] and RA.approval_problems(tmp_path, "relay", "a" * 64) == []


def test_the_hooks_are_wired_into_publish_designation_and_the_gary_verdict():
    assert "_RA.require_preview(repo_root, product, ident)" in (REPO / "factory/avatar/livepreview.py").read_text("utf-8")
    assert "_RA.approval_problems(repo_root, product, candidate_sha256)" in (REPO / "factory/avatar/livepreview.py").read_text("utf-8")
    assert "_RA.approval_problems(repo_root, product, sha)" in (REPO / "factory/qa/face_records.py").read_text("utf-8")


def test_must_fail__a_previewed_as_partial_candidate_cannot_be_approved_or_designated(tmp_path, monkeypatch):
    from factory.avatar import livepreview as lp
    monkeypatch.setattr(lp, "previews", lambda r, p: [{"preview_id": "pv-x", "identity": {"candidate_sha256": "a" * 64, "composition": RA.partial_composition(["legacy hands"])}}])
    assert RA.approval_problems(DATA, "lord-z", "a" * 64) and not RA.approval_problems(DATA, "lord-z", "b" * 64)
    with pytest.raises(lp.PreviewRefused, match="PARTIAL"):
        lp.designate_production(DATA, "lord-z", "a" * 64, by="x", reason="y")
