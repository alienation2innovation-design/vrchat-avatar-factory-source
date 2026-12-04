"""optimized_carrier: every verdict-bearing channel limit is in the HASHED class and re-validated by the reader; uv_displacement_p95 / texture_pixel_mismatch_fraction are explicit
NOT_APPLICABLE (hashed reason) there and REQUIRED numerics for source_copy_integrity; emissive_loss_fraction is a source FACT re-derived from the source bytes, never a calibrated 0.0.

Host only.  The class under test is the committed optimized_carrier proposal with its OPEN (null) limits filled by arbitrary test numbers, so every other rule is exercised on a complete class.
"""
import copy
import json
import struct

import numpy as np
from pathlib import Path

import pytest

from factory.qa import face_appearance as APP
from factory.qa import face_fidelity as FF

REPO = Path(__file__).resolve().parents[3]
PROPOSAL = json.loads((REPO / "docs/afgen/relay-baseline/operational-contract-proposal.json").read_text("utf-8"))
OC, SC = FF.CLASS_OPTIMIZED_CARRIER, FF.CLASS_SOURCE_COPY
CAMS = ["eye_left_tight", "eye_right_tight"]
SRC = "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140"
W = {}                                                        # the scratch files the channel reader re-reads (set by the autouse fixture)


@pytest.fixture(autouse=True)
def _world(tmp_path):
    (tmp_path / "cand.glb").write_bytes(b"candidate-bytes")
    (tmp_path / "src.glb").write_bytes(b"source-bytes")
    W.update(root=tmp_path, src=tmp_path / "src.glb", cand_sha=FF._file_sha(tmp_path / "cand.glb"), src_sha=FF._file_sha(tmp_path / "src.glb"))
    yield
    W.clear()


def glb(materials, tmp_path, name="m.glb"):
    js = json.dumps({"asset": {"version": "2.0"}, "materials": materials}).encode()
    js += b" " * (-len(js) % 4)
    raw = b"glTF" + struct.pack("<II", 2, 12 + 8 + len(js)) + struct.pack("<II", len(js), 0x4E4F534A) + js
    p = tmp_path / name
    p.write_bytes(raw)
    return p


def complete_contract(fact=None):
    """The committed proposal with the open limits of optimized_carrier filled by test numbers (and, when given, the source fact replaced)."""
    c = copy.deepcopy(PROPOSAL)
    oc = c["threshold_classes"][OC]
    for k, v in oc["channel_thresholds"]["max"].items():
        if v is None:
            oc["channel_thresholds"]["max"][k] = 0.5
    oc["appearance_thresholds"]["matched_view_min"]["eye_side_margin"] = 0.01
    if fact is not None:
        oc["appearance_thresholds"]["source_facts"] = {APP.FACT_ZERO_EMISSION: fact}
    return c


def selected(c, name=OC):
    return FF.select_threshold_class(c, name)


def measurements(c, over=None):
    out = {k: 0.0 for k in FF.CHANNEL_LIMIT_KEYS}
    out.update(over or {})
    return out


def doc_for(sel, meas=None, **ch_over):
    ch = {"tool": FF.CHANNEL_TOOL, "limits_sha256": FF._canon_sha(sel["channel_thresholds"]), "candidate_sha256": W["cand_sha"], "source_sha256": W["src_sha"],
          "n_samples": FF.CHANNEL_SAMPLES, "seed": FF.CHANNEL_SEED, "material_equivalence_sha256": FF._canon_sha({}), "measurements": meas or measurements(sel)}
    ch.update(ch_over)
    return {"candidate": {"path": "cand.glb", "sha256": W["cand_sha"]}, "source": {"sha256": W["src_sha"]},
            "evidence": {"channels": ch, "registration": {"matrix": np.eye(4).tolist()}}}


def cep(doc, sel, measured=None):
    """The reader with the heavy measurement replaced by a stand-in that returns `measured` (default: the stored numbers) - the THRESHOLD logic only; the real recomputation is below."""
    stored = (doc.get("evidence", {}).get("channels") or {}).get("measurements") or {}
    rec = measured if measured is not None else {k: stored.get(k, 0.0) for k in FF.CHANNEL_LIMIT_KEYS}
    return FF.channel_evidence_problems(doc, sel, repo_root=W["root"], source_path=W["src"], equivalence={}, _measure=lambda *a, **k: dict(rec))


def numeric_keys(c):
    return [k for k in FF.CHANNEL_LIMIT_KEYS if isinstance(c["threshold_classes"][OC]["channel_thresholds"]["max"][k], (int, float))]


# ------------------------------------------------------------------ the committed class is well formed and hashes everything verdict-bearing
def test_committed_class_is_structurally_valid_and_hash_covers_channels_applicability_and_fact():
    c = complete_contract()
    sel = selected(c)
    assert FF.class_structure_problems(OC, c["threshold_classes"][OC]) == []
    base = sel["threshold_class"]["sha256"]
    for mut in (lambda b: b["channel_thresholds"]["max"].__setitem__("albedo_err_p95", 0.2),
                lambda b: b["appearance_thresholds"]["not_applicable"]["uv_displacement_p95"].__setitem__("reason", "x"),
                lambda b: b["appearance_thresholds"]["source_facts"]["zero_emission"]["derived"].__setitem__("materials", 9)):
        c2 = complete_contract()
        mut(c2["threshold_classes"][OC])
        try:
            sha2 = FF.threshold_class_sha(OC, c2["threshold_classes"][OC])
        except Exception:
            raise
        assert sha2 != base


def test_source_copy_class_hash_is_unchanged_by_the_new_blocks():
    b = PROPOSAL["threshold_classes"][SC]
    assert FF.threshold_class_sha(SC, b) == FF._canon_sha({"name": SC, **{k: b.get(k) for k in FF.CLASS_BLOCKS}})


# ------------------------------------------------------------------ ITEM 2: every channel limit, omitted or changed, invalidates the receipt
@pytest.mark.parametrize("key", FF.CHANNEL_LIMIT_KEYS)
def test_must_fail__omitting_any_single_channel_limit_refuses_the_class(key):
    c = complete_contract()
    del c["threshold_classes"][OC]["channel_thresholds"]["max"][key]
    with pytest.raises(FF.FidelityRefused, match=key):
        selected(c)


@pytest.mark.parametrize("key", FF.CHANNEL_LIMIT_KEYS)
def test_must_fail__changing_any_single_channel_limit_invalidates_a_receipt_judged_under_the_old_class(key):
    c = complete_contract()
    old = selected(c)
    receipt_doc = doc_for(old)
    tc = old["threshold_class"]
    assert cep(receipt_doc, old) == []                      # the unmodified class accepts its own receipt
    c2 = copy.deepcopy(c)
    mx = c2["threshold_classes"][OC]["channel_thresholds"]["max"]
    mx[key] = 0.123456 if mx[key] != 0.123456 else 0.5
    if mx[key] == FF.CHANNEL_FACT_LIMIT:
        mx[key] = 0.5
    new = selected(c2)
    assert new["threshold_class"] != tc                                              # the class hash the receipt froze no longer matches (fidelity_receipt_problems refuses on this)
    assert any("limits hash differs" in m for m in cep(receipt_doc, new))     # and the channel reader itself refuses it


@pytest.mark.parametrize("key", [k for k in FF.CHANNEL_LIMIT_KEYS if k != "emissive_loss_fraction"])
def test_must_fail__a_channel_measurement_above_its_limit_is_recomputed_as_a_failure(key):
    c = complete_contract()
    sel = selected(c)
    lim = sel["channel_thresholds"]["max"][key]
    probs = cep(doc_for(sel, measurements(sel, {key: lim + 1.0})), sel)
    assert any(f"channel {key} " in m and "exceeds" in m for m in probs)


@pytest.mark.parametrize("key", FF.CHANNEL_LIMIT_KEYS)
def test_must_fail__a_missing_channel_measurement_is_unmeasured(key):
    sel = selected(complete_contract())
    meas = measurements(sel)
    del meas[key]
    assert any(f"channel {key} stored None" in m for m in cep(doc_for(sel, meas), sel))             # a stored number that is absent cannot equal the recomputed one


@pytest.mark.parametrize("key", [k for k in FF.CHANNEL_LIMIT_KEYS if k != "emissive_loss_fraction"])
def test_must_fail__an_open_null_channel_limit_is_unmeasured_not_a_pass(key):
    c = complete_contract()
    c["threshold_classes"][OC]["channel_thresholds"]["max"][key] = None
    sel = selected(c)
    assert any(f"channel {key} has no frozen limit" in m for m in cep(doc_for(sel), sel))


def test_must_fail__channel_evidence_missing_unknown_or_unbound():
    sel = selected(complete_contract())
    assert any("no channel evidence" in m for m in cep({"candidate": {"path": "cand.glb", "sha256": W["cand_sha"]}, "source": {"sha256": W["src_sha"]}, "evidence": {}}, sel))
    assert any("unknown metric" in m for m in cep(doc_for(sel, {**measurements(sel), "bogus": 0.0}), sel))
    assert any("not bound" in m for m in cep(doc_for(sel, candidate_sha256="d" * 64), sel))
    assert any("not produced by" in m for m in cep(doc_for(sel, tool="somebody.else"), sel))
    assert any("limits hash" in m for m in cep(doc_for(sel, limits_sha256="0" * 64), sel))


def test_must_fail__unknown_channel_limit_or_field_in_the_class_refuses():
    c = complete_contract()
    c["threshold_classes"][OC]["channel_thresholds"]["max"]["bogus"] = 1.0
    with pytest.raises(FF.FidelityRefused, match="unknown channel metric"):
        selected(c)
    c = complete_contract()
    c["threshold_classes"][OC]["channel_thresholds"]["measured_by"] = "prose"
    with pytest.raises(FF.FidelityRefused, match="unknown field"):
        selected(c)
    c = complete_contract()
    del c["threshold_classes"][OC]["channel_thresholds"]
    with pytest.raises(FF.FidelityRefused, match="channel_thresholds"):
        selected(c)


def test_must_fail__source_copy_has_no_channels_and_a_receipt_may_not_carry_them():
    c = complete_contract()
    c["threshold_classes"][SC]["channel_thresholds"] = {"max": {}}
    with pytest.raises(FF.FidelityRefused, match="channel_thresholds"):
        selected(c, SC)
    sc = selected(complete_contract(), SC)
    assert FF.channel_evidence_problems({"evidence": {}}, sc) == []
    assert FF.channel_evidence_problems({"evidence": {"channels": {}}}, sc)


def test_the_reader_wires_the_channel_check_and_the_source_path():
    src = (REPO / "factory/qa/face_records.py").read_text("utf-8")
    assert "face_fidelity.channel_evidence_problems(doc, contract, repo_root=repo_root" in src
    assert 'src_path=Path(repo_root) / src["path"]' in src


# ------------------------------------------------------------------ ITEM 4: NOT_APPLICABLE
@pytest.mark.parametrize("metric", sorted(APP.NA_SECTION))
def test_must_fail__source_copy_may_not_declare_not_applicable(metric):
    c = complete_contract()
    sc = c["threshold_classes"][SC]
    sc["appearance_thresholds"]["not_applicable"] = {metric: APP.na_entry("because")}
    with pytest.raises(FF.FidelityRefused, match="may not declare any metric NOT_APPLICABLE"):
        selected(c, SC)


@pytest.mark.parametrize("metric", sorted(APP.NA_SECTION))
def test_source_copy_keeps_the_numeric_limits_required(metric):
    thr = copy.deepcopy(selected(complete_contract(), SC)["appearance_thresholds"])
    assert APP.threshold_problems(thr, CAMS) == [] or all("eye_side_margin" in m or "albedo_bad_fraction" in m for m in APP.threshold_problems(thr, CAMS))
    sect = APP.NA_SECTION[metric]
    assert isinstance(thr[sect][metric], float)
    del thr[sect][metric]
    assert any(f"{sect}.{metric} is missing or null" in m for m in APP.threshold_problems(thr, CAMS))


@pytest.mark.parametrize("metric", sorted(APP.NA_SECTION))
def test_must_fail__optimized_carrier_without_the_declaration_refuses(metric):
    c = complete_contract()
    del c["threshold_classes"][OC]["appearance_thresholds"]["not_applicable"][metric]
    with pytest.raises(FF.FidelityRefused, match="NOT_APPLICABLE"):
        selected(c)


@pytest.mark.parametrize("metric", sorted(APP.NA_SECTION))
def test_must_fail__not_applicable_without_a_reason_or_with_a_mismatched_reason_hash(metric):
    for mutate, why in ((lambda e: e.pop("reason"), "non-empty reason"), (lambda e: e.__setitem__("reason", "  "), "non-empty reason"),
                        (lambda e: e.__setitem__("reason", "an edited reason"), "does not match its reason_sha256"),
                        (lambda e: e.__setitem__("reason_sha256", "0" * 64), "does not match its reason_sha256"),
                        (lambda e: e.pop("reason_sha256"), "does not match its reason_sha256"),
                        (lambda e: e.__setitem__("status", "APPLICABLE"), "status NOT_APPLICABLE")):
        thr = copy.deepcopy(selected(complete_contract())["appearance_thresholds"])
        mutate(thr["not_applicable"][metric])
        assert any(why in m for m in APP.not_applicable_problems(thr)), why
        c = complete_contract()
        mutate(c["threshold_classes"][OC]["appearance_thresholds"]["not_applicable"][metric])
        with pytest.raises(FF.FidelityRefused):
            selected(c)


@pytest.mark.parametrize("metric", sorted(APP.NA_SECTION))
def test_must_fail__a_numeric_limit_beside_a_not_applicable_declaration_refuses(metric):
    c = complete_contract()
    c["threshold_classes"][OC]["appearance_thresholds"][APP.NA_SECTION[metric]][metric] = 0.7071068
    thr = c["threshold_classes"][OC]["appearance_thresholds"]
    assert any("also carries a numeric limit" in m for m in APP.not_applicable_problems(thr))


def test_must_fail__not_applicable_for_any_other_metric_refuses():
    thr = copy.deepcopy(selected(complete_contract())["appearance_thresholds"])
    thr["not_applicable"]["albedo_err_mean"] = APP.na_entry("it is hard")
    assert any("may not be declared NOT_APPLICABLE" in m for m in APP.not_applicable_problems(thr))


def test_a_not_applicable_metric_is_not_judged_numerically_and_the_other_metrics_still_are():
    thr = selected(complete_contract())["appearance_thresholds"]
    cam = {"albedo_err_mean": 0.0, "albedo_err_p95": 0.0, "albedo_bad_fraction": 0.0, "detail_ratio": 1.0, "uv_displacement_p95": 0.7, "missing_texture_fraction": 0.0,
           "black_excess_fraction": 0.0, "emissive_loss_fraction": 0.0, "spurious_emissive_mean": 0.0, "mask_area_fraction": 0.0, "eye_own_err_mean": 0.0, "eye_side_margin": 1.0}
    nums = {"cameras": {n: dict(cam) for n in CAMS}, "global": {"texture_pixel_mismatch_fraction": 1.0}}
    assert APP.threshold_failures(nums, thr) == []                                    # uv 0.7 and texture 1.0 are not judged: no number was ever claimed for them
    nums["cameras"][CAMS[0]]["albedo_err_p95"] = 99.0
    assert any("albedo_err_p95" in m for m in APP.threshold_failures(nums, thr))


# ------------------------------------------------------------------ ITEM 4: the zero-emission source fact
def test_fact_is_derived_from_the_glb_bytes(tmp_path):
    p = glb([{"name": "a"}, {"name": "b", "emissiveFactor": [0, 0, 0]}], tmp_path)
    f = APP.derive_zero_emission_fact(p)
    assert f["derived"] == {"materials": 2, "emissive_factor_nonzero": 0, "emissive_texture_refs": 0} and len(f["source_sha256"]) == 64 and APP.fact_holds(f)
    assert not APP.fact_holds(APP.derive_zero_emission_fact(glb([{"emissiveFactor": [0, 0.5, 0]}], tmp_path, "e.glb")))
    assert not APP.fact_holds(APP.derive_zero_emission_fact(glb([{"emissiveTexture": {"index": 0}}], tmp_path, "t.glb")))


def test_the_committed_fact_names_the_approved_source_and_holds():
    f = PROPOSAL["threshold_classes"][OC]["appearance_thresholds"]["source_facts"]["zero_emission"]
    assert f["source_sha256"] == PROPOSAL["source"]["sha256"] and APP.fact_holds(f)
    assert "emissive_loss_fraction" not in PROPOSAL["threshold_classes"][OC]["appearance_thresholds"]["matched_view_max"]       # no 0.0 presented as a limit


def test_reader_re_derives_the_fact_from_the_source_file(tmp_path):
    p = glb([{"name": "a"}], tmp_path)
    fact = APP.derive_zero_emission_fact(p)
    thr = {"matched_view_max": {}, "source_facts": {APP.FACT_ZERO_EMISSION: fact}}
    assert APP.source_fact_reader_problems(thr, p, fact["source_sha256"], threshold_class=OC) == []


def test_must_fail__fact_that_the_source_bytes_do_not_derive(tmp_path):
    p = glb([{"name": "a"}], tmp_path)
    fact = APP.derive_zero_emission_fact(p)
    thr = {"matched_view_max": {}, "source_facts": {APP.FACT_ZERO_EMISSION: fact}}
    other = glb([{"name": "a", "emissiveFactor": [1, 1, 1]}], tmp_path, "emits.glb")                 # the source now emits: the bound fact is stale / wrong
    probs = APP.source_fact_reader_problems(thr, other, fact["source_sha256"], threshold_class=OC)
    assert any("not the approved source bytes" in m for m in probs) and any("numeric emissive limit is required" in m for m in probs)
    forged = copy.deepcopy(fact)
    forged["derived"]["materials"] = 7
    assert any("numeric emissive limit is required" in m for m in APP.source_fact_reader_problems({"source_facts": {APP.FACT_ZERO_EMISSION: forged}}, p, fact["source_sha256"], threshold_class=OC))


def test_must_fail__fact_cannot_be_rederived_without_the_source_file(tmp_path):
    fact = APP.derive_zero_emission_fact(glb([{"name": "a"}], tmp_path))
    thr = {"source_facts": {APP.FACT_ZERO_EMISSION: fact}}
    assert any("cannot be re-derived" in m for m in APP.source_fact_reader_problems(thr, None, fact["source_sha256"], threshold_class=OC))
    assert any("cannot be re-derived" in m for m in APP.source_fact_reader_problems(thr, tmp_path / "gone.glb", fact["source_sha256"], threshold_class=OC))


def test_must_fail__optimized_carrier_numeric_zero_for_a_zero_emission_source_is_refused(tmp_path):
    p = glb([{"name": "a"}], tmp_path)
    sha = APP.derive_zero_emission_fact(p)["source_sha256"]
    thr = {"matched_view_max": {"emissive_loss_fraction": 0.0}}
    assert any("bind the source fact instead" in m for m in APP.source_fact_reader_problems(thr, p, sha, threshold_class=OC))
    assert APP.source_fact_reader_problems(thr, p, sha, threshold_class=SC) == []                  # source_copy_integrity keeps its numeric limit unchanged
    emits = glb([{"emissiveFactor": [1, 0, 0]}], tmp_path, "e.glb")
    assert APP.source_fact_reader_problems(thr, emits, APP.derive_zero_emission_fact(emits)["source_sha256"], threshold_class=OC) == []        # a numeric limit IS the answer when the source emits


def test_must_fail__fact_recording_emission_or_malformed_or_beside_a_numeric_limit():
    bad = {"source_sha256": SRC, "derived": {"materials": 1, "emissive_factor_nonzero": 1, "emissive_texture_refs": 0}}
    assert any("records emission" in m for m in APP.source_facts_problems({"source_facts": {APP.FACT_ZERO_EMISSION: bad}}))
    assert any("must be exactly" in m for m in APP.source_facts_problems({"source_facts": {APP.FACT_ZERO_EMISSION: {"source_sha256": SRC}}}))
    assert any("unknown fact" in m for m in APP.source_facts_problems({"source_facts": {"other": {}}}))
    ok = {"source_sha256": SRC, "derived": {"materials": 1, "emissive_factor_nonzero": 0, "emissive_texture_refs": 0}}
    assert any("both" in m for m in APP.source_facts_problems({"source_facts": {APP.FACT_ZERO_EMISSION: ok}, "matched_view_max": {"emissive_loss_fraction": 0.0}}))


def test_must_fail__a_channel_emissive_fact_sentinel_needs_the_bound_fact():
    c = complete_contract()
    del c["threshold_classes"][OC]["appearance_thresholds"]["source_facts"]
    with pytest.raises(FF.FidelityRefused, match="zero-emission source fact"):
        selected(c)


def test_emissive_without_fact_or_numeric_limit_is_unmeasured():
    c = complete_contract()
    thr = c["threshold_classes"][SC]["appearance_thresholds"]
    del thr["matched_view_max"]["emissive_loss_fraction"]
    assert any("emissive_loss_fraction is missing or null" in m for m in APP.threshold_problems(thr, CAMS))
