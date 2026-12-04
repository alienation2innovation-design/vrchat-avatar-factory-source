"""Hashed per-key DISPOSITIONS (face_key_dispositions) of the optimized_carrier class and the STRUCTURAL zero-missing-samples channel limit.

Host only.  The class under test is the committed optimized_carrier proposal with its OPEN (null) limits filled by arbitrary test numbers (as in test_class_hashed_limits), then one
key per block re-opened and DIAGNOSTIC-dispositioned.  Must-fail negatives first: a disposition can never turn a missing measurement or an undispositioned null into a pass."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from factory.qa import face_appearance as APP
from factory.qa import face_fidelity as FF
from factory.qa import face_key_dispositions as KD
from factory.qa import face_local_defects as LD
from factory.qa import face_records as FR

REPO = Path(__file__).resolve().parents[3]
PROPOSAL = json.loads((REPO / "docs/afgen/relay-baseline/operational-contract-proposal.json").read_text("utf-8"))
OC, SC = FF.CLASS_OPTIMIZED_CARRIER, FF.CLASS_SOURCE_COPY
SC_SHA_BEFORE = "d6d293d965ebf7da7249a1acaf94da98974a7f687d60f55a485dc49dc06e526c"     # threshold_class_sha of the committed source_copy_integrity at base 4730194d
CAMS = ("eye_left_tight", "eye_right_tight")
# one DIAGNOSTIC key per block: key -> (where its limit lives, replacement)
DIAG = {"normal_p99_deg": (("thresholds", "matched_view_max"), "ch.normal_angle_p99_deg"),
        "albedo_err_mean": (("appearance_thresholds", "matched_view_max"), "albedo_err_p95"),
        "depth_tile_mean_x1": (("local_defect_thresholds", "max"), "depth_tile_mean_x2"),
        "ch.albedo_err_mean": (("channel_thresholds", "max"), "ch.albedo_err_p95")}
W = {}


@pytest.fixture(autouse=True)
def _world(tmp_path):
    (tmp_path / "cand.glb").write_bytes(b"candidate-bytes")
    (tmp_path / "src.glb").write_bytes(b"source-bytes")
    W.update(root=tmp_path, src=tmp_path / "src.glb", cand_sha=FF._file_sha(tmp_path / "cand.glb"), src_sha=FF._file_sha(tmp_path / "src.glb"))
    yield
    W.clear()


def _sect(block, where, key):
    d = block
    for w in where:
        d = d[w]
    return d, (key[3:] if key.startswith("ch.") else key)


def complete():
    """The committed proposal with every open limit of optimized_carrier filled by a test number (no dispositions)."""
    c = copy.deepcopy(PROPOSAL)
    oc = c["threshold_classes"][OC]
    for k, v in oc["channel_thresholds"]["max"].items():
        if v is None:
            oc["channel_thresholds"]["max"][k] = 0.5
    oc["appearance_thresholds"]["matched_view_min"]["eye_side_margin"] = 0.01
    for k, v in oc["local_defect_thresholds"]["max"].items():
        if v is None:
            oc["local_defect_thresholds"]["max"][k] = 1.0
    for k, v in oc["local_defect_thresholds"]["min"].items():
        if v is None:
            oc["local_defect_thresholds"]["min"][k] = 0.1
    return c


def with_diag(keys=tuple(DIAG), **over):
    """complete() with `keys` re-opened (null) and dispositioned DIAGNOSTIC; `over` replaces fields of a disposition: key=dict."""
    c = complete()
    oc = c["threshold_classes"][OC]
    kd = {}
    for k in keys:
        where, rep = DIAG[k]
        d, kk = _sect(oc, where, k)
        d[kk] = None
        kd[k] = {"status": "DIAGNOSTIC", "covers": f"what {k} covered", "replaced_by": [rep], "coverage": {"N99_declared": [rep]}}
    for k, v in over.items():
        kd[k.replace("__", ".")] = v
    oc[KD.BLOCK] = kd
    return c


def problems(c):
    return FF.class_structure_problems(OC, c["threshold_classes"][OC])


# ------------------------------------------------------------------ the validator: must-fail negatives
def test_must_fail__diagnostic_with_a_null_replacement_limit():
    c = with_diag(("albedo_err_mean",))
    c["threshold_classes"][OC]["appearance_thresholds"]["matched_view_max"]["albedo_err_p95"] = None
    assert any("has no numeric frozen limit" in m for m in problems(c))
    with pytest.raises(FF.FidelityRefused, match="UNMEASURED$"):
        FF.select_threshold_class(c, OC)


def test_must_fail__replacement_that_is_itself_diagnostic_and_a_cycle():
    c = with_diag(("depth_tile_mean_x1",))
    oc = c["threshold_classes"][OC]
    oc["local_defect_thresholds"]["max"]["depth_tile_mean_x2"] = None
    oc[KD.BLOCK]["depth_tile_mean_x2"] = {"status": "DIAGNOSTIC", "covers": "x2", "replaced_by": ["depth_tile_mean_x4"], "coverage": {"N1": ["depth_tile_mean_x4"]}}
    assert any("itself dispositioned" in m for m in problems(c))                                     # chain
    oc[KD.BLOCK]["depth_tile_mean_x2"]["replaced_by"] = ["depth_tile_mean_x1"]
    oc[KD.BLOCK]["depth_tile_mean_x2"]["coverage"] = {"N1": ["depth_tile_mean_x1"]}
    assert sum("itself dispositioned" in m for m in problems(c)) == 2                                # cycle: both directions refused
    oc[KD.BLOCK]["depth_tile_mean_x2"]["replaced_by"] = ["depth_tile_mean_x2"]
    assert any("replaces itself" in m for m in problems(c))
    with pytest.raises(FF.FidelityRefused, match="UNMEASURED$"):
        FF.select_threshold_class(c, OC)


def test_must_fail__coverage_naming_a_key_outside_replaced_by_or_empty_coverage():
    c = with_diag(("albedo_err_mean",), albedo_err_mean={"status": "DIAGNOSTIC", "covers": "x", "replaced_by": ["albedo_err_p95"], "coverage": {"N1": ["albedo_bad_fraction"]}})
    assert any("not in replaced_by" in m for m in problems(c))
    for cov in ({}, {"N1": []}, None):
        c = with_diag(("albedo_err_mean",), albedo_err_mean={"status": "DIAGNOSTIC", "covers": "x", "replaced_by": ["albedo_err_p95"], "coverage": cov})
        assert problems(c), cov
    c = with_diag(("albedo_err_mean",), albedo_err_mean={"status": "DIAGNOSTIC", "covers": "x", "replaced_by": [], "coverage": {"N1": ["albedo_err_p95"]}})
    assert any("replaced_by must be a non-empty" in m for m in problems(c))


def test_must_fail__key_both_limited_and_diagnostic():
    c = with_diag(("albedo_err_mean",))
    c["threshold_classes"][OC]["appearance_thresholds"]["matched_view_max"]["albedo_err_mean"] = 0.03
    assert any("both limited and DIAGNOSTIC" in m for m in problems(c))


def test_must_fail__unknown_status_unknown_key_unknown_field_continuity_and_not_applicable():
    c = with_diag(("albedo_err_mean",))
    kd = c["threshold_classes"][OC][KD.BLOCK]
    kd["albedo_err_mean"]["status"] = "WAIVED"
    assert any("status 'WAIVED' is unknown" in m for m in problems(c))
    c = with_diag(("albedo_err_mean",), no_such_key={"status": "DIAGNOSTIC", "covers": "x", "replaced_by": ["albedo_err_p95"], "coverage": {"N1": ["albedo_err_p95"]}})
    assert any("exists in no block" in m for m in problems(c))
    c = with_diag(("albedo_err_mean",))
    c["threshold_classes"][OC][KD.BLOCK]["albedo_err_mean"]["extra"] = 1
    assert any("unknown field" in m for m in problems(c))
    c = with_diag(("albedo_err_mean",))
    c["threshold_classes"][OC][KD.BLOCK]["albedo_err_mean"]["replaced_by"] = ["albedo_err_p95", "nope"]
    assert any("'nope', which exists in no block" in m for m in problems(c))
    c = with_diag(("albedo_err_mean",), uv_displacement_p95={"status": "DIAGNOSTIC", "covers": "x", "replaced_by": ["albedo_err_p95"], "coverage": {"N1": ["albedo_err_p95"]}})
    assert any("NOT_APPLICABLE" in m for m in problems(c))
    c = complete()
    c["threshold_classes"][OC][KD.BLOCK] = {}
    assert any("non-empty object" in m for m in problems(c))
    c = with_diag(("albedo_err_mean",), normal_continuity_p99_deg={"status": "DIAGNOSTIC", "covers": "x", "replaced_by": ["albedo_err_p95"], "coverage": {"N1": ["albedo_err_p95"]}})
    assert any("cannot be DIAGNOSTIC" in m for m in problems(c))


def test_must_fail__source_copy_integrity_refuses_key_dispositions_and_keeps_its_hash():
    c = copy.deepcopy(PROPOSAL)
    sc = c["threshold_classes"][SC]
    assert FF.threshold_class_sha(SC, sc) == SC_SHA_BEFORE                                          # byte-identical to the base commit
    assert FF.select_threshold_class(c, SC)["threshold_class"]["sha256"] == SC_SHA_BEFORE
    sc[KD.BLOCK] = {"albedo_err_mean": {"status": "DIAGNOSTIC", "covers": "x", "replaced_by": ["albedo_err_p95"], "coverage": {"N1": ["albedo_err_p95"]}}}
    assert any("source_copy_integrity carries no key_dispositions" in m for m in FF.class_structure_problems(SC, sc))
    with pytest.raises(FF.FidelityRefused, match="UNMEASURED$"):
        FF.select_threshold_class(c, SC)


def test_class_hash_changes_when_a_disposition_changes():
    a = with_diag()
    b = with_diag()
    b["threshold_classes"][OC][KD.BLOCK]["albedo_err_mean"]["covers"] = "something else"
    ha, hb = (FF.select_threshold_class(x, OC)["threshold_class"]["sha256"] for x in (a, b))
    assert ha != hb
    assert ha != FF.select_threshold_class(complete(), OC)["threshold_class"]["sha256"]


# ------------------------------------------------------------------ STRUCTURAL zero-missing-samples
def _chan_doc(sel, meas):
    ch = {"tool": FF.CHANNEL_TOOL, "limits_sha256": FF._canon_sha(sel["channel_thresholds"]), "candidate_sha256": W["cand_sha"], "source_sha256": W["src_sha"],
          "n_samples": FF.CHANNEL_SAMPLES, "seed": FF.CHANNEL_SEED, "material_equivalence_sha256": FF._canon_sha({}), "measurements": meas}
    return {"candidate": {"path": "cand.glb", "sha256": W["cand_sha"]}, "source": {"sha256": W["src_sha"]}, "evidence": {"channels": ch, "registration": {"matrix": np.eye(4).tolist()}}}


def cep(sel, meas, recomputed=None):
    rec = dict(recomputed if recomputed is not None else meas)
    return FF.channel_evidence_problems(_chan_doc(sel, meas), sel, repo_root=W["root"], source_path=W["src"], equivalence={}, _measure=lambda *a, **k: dict(rec))


def zeros():
    return {k: 0.0 for k in FF.CHANNEL_LIMIT_KEYS}


@pytest.mark.parametrize("key", [k for k in FF.CHANNEL_LIMIT_KEYS if k != "miss_fraction"])
def test_must_fail__structural_limit_on_any_key_other_than_miss_fraction(key):
    c = complete()
    c["threshold_classes"][OC]["channel_thresholds"]["max"][key] = FF.CHANNEL_STRUCTURAL_LIMIT
    with pytest.raises(FF.FidelityRefused, match="UNMEASURED$"):
        FF.select_threshold_class(c, OC)
    sel = FF.select_threshold_class(complete(), OC)                                                  # and a reader handed it anyway never treats it as a pass
    sel = {**sel, "channel_thresholds": {"max": {**sel["channel_thresholds"]["max"], key: FF.CHANNEL_STRUCTURAL_LIMIT}}}
    assert any(f"channel {key} has no frozen limit" in m for m in cep(sel, zeros())) or key == "emissive_loss_fraction"


def test_structural_miss_fraction_is_judged_exactly_zero():
    c = complete()
    c["threshold_classes"][OC]["channel_thresholds"]["max"]["miss_fraction"] = FF.CHANNEL_STRUCTURAL_LIMIT
    sel = FF.select_threshold_class(c, OC)
    assert cep(sel, zeros()) == []
    probs = cep(sel, {**zeros(), "miss_fraction": 1e-6})
    assert any("miss_fraction 1e-06 is not exactly 0.0" in m for m in probs)
    m = zeros()
    del m["miss_fraction"]
    assert any("miss_fraction has no numeric measurement" in p for p in cep(sel, m, recomputed=m))


# ------------------------------------------------------------------ readers: a null with NO disposition still fails; a DIAGNOSTIC measurement must still exist
def app_numbers(thr):
    cams = {n: {**{k: 0.0 for k in APP.CORE_MAX + APP.EYE_MAX}, "detail_ratio": 1.0, "eye_side_margin": 1.0, "mask_area_fraction": 0.0} for n in CAMS}
    return {"cameras": cams, "global": {k: 0.0 for k in APP.GLOBAL_MAX}}


def loc_numbers(thr):
    mx, mn = LD.required_keys(thr["spec"])
    return {"cameras": {n: {**{k: 0.0 for k in mx}, **{k: 1.0 for k in mn}} for n in CAMS}}


def test_must_fail__undispositioned_null_fails_in_every_reader():
    c = complete()
    oc = c["threshold_classes"][OC]
    for k in DIAG:
        d, kk = _sect(oc, DIAG[k][0], k)
        d[kk] = None
    sel = FF.select_threshold_class(c, OC)                                                           # nulls are structurally allowed; the readers fail them
    assert KD.diagnostic_keys(sel) == frozenset()
    meas = {"normal_p99_deg": 1.0, "depth_p95_norm": 0.0, "silhouette_mismatch": 0.0, "material_mismatch": 0.0}
    assert any("normal_p99_deg has no frozen limit" in m for m in FR.view_limit_problems("cam", meas, sel["thresholds"]["matched_view_max"], KD.diagnostic_keys(sel)))
    at = sel["appearance_thresholds"]
    assert any("albedo_err_mean is missing or null" in m for m in APP.threshold_problems(at, CAMS, KD.diagnostic_keys(sel)))
    assert any("albedo_err_mean is unmeasured or has no frozen limit" in m for m in APP.threshold_failures(app_numbers(at), at, KD.diagnostic_keys(sel)))
    lt = sel["local_defect_thresholds"]
    assert any("depth_tile_mean_x1 is missing or null" in m for m in LD.threshold_problems(lt, CAMS, KD.diagnostic_keys(sel)))
    assert LD.threshold_failures(loc_numbers(lt), lt, KD.diagnostic_keys(sel))
    assert any("channel albedo_err_mean has no frozen limit" in m for m in cep(sel, zeros()))


def test_must_fail__a_malformed_disposition_block_dispositions_nothing():
    c = with_diag()
    c["threshold_classes"][OC][KD.BLOCK]["albedo_err_mean"]["coverage"] = {}
    assert KD.diagnostic_keys(c["threshold_classes"][OC]) == frozenset()                             # fail closed even for a reader handed an unvalidated class


def test_diagnostic_keys_pass_the_class_and_every_reader():
    sel = FF.select_threshold_class(with_diag(), OC)
    diag = KD.diagnostic_keys(sel)
    assert diag == frozenset(DIAG)
    meas = {"normal_p99_deg": 1e9, "depth_p95_norm": 0.0, "silhouette_mismatch": 0.0, "material_mismatch": 0.0}       # a DIAGNOSTIC key is not judged, whatever it measures
    assert FR.view_limit_problems("cam", meas, sel["thresholds"]["matched_view_max"], diag) == []
    at, lt = sel["appearance_thresholds"], sel["local_defect_thresholds"]
    assert APP.threshold_problems(at, CAMS, diag) == []
    assert APP.threshold_failures(app_numbers(at), at, diag) == []
    assert LD.threshold_problems(lt, CAMS, diag) == []
    assert LD.threshold_failures(loc_numbers(lt), lt, diag) == []
    assert cep(sel, {**zeros(), "albedo_err_mean": 99.0}) == []


def test_must_fail__a_diagnostic_key_whose_measurement_is_missing_still_fails():
    sel = FF.select_threshold_class(with_diag(), OC)
    diag = KD.diagnostic_keys(sel)
    assert any("no numeric measurement 'normal_p99_deg'" in m for m in FR.view_limit_problems("cam", {"depth_p95_norm": 0.0, "silhouette_mismatch": 0.0, "material_mismatch": 0.0},
                                                                                                 sel["thresholds"]["matched_view_max"], diag))
    at, lt = sel["appearance_thresholds"], sel["local_defect_thresholds"]
    n = app_numbers(at)
    del n["cameras"][CAMS[0]]["albedo_err_mean"]
    assert any("albedo_err_mean is unmeasured" in m for m in APP.threshold_failures(n, at, diag))
    n = loc_numbers(lt)
    n["cameras"][CAMS[1]]["depth_tile_mean_x1"] = float("nan")
    assert any("depth_tile_mean_x1 is unmeasured" in m for m in LD.threshold_failures(n, lt, diag))
    m = zeros()
    del m["albedo_err_mean"]
    assert any("channel albedo_err_mean has no numeric measurement" in p for p in cep(sel, m, recomputed=m))


def test_a_diagnostic_replacement_still_judges():
    sel = FF.select_threshold_class(with_diag(), OC)
    assert any("channel albedo_err_p95" in m and "exceeds" in m for m in cep(sel, {**zeros(), "albedo_err_p95": 5.0}))


# ------------------------------------------------------------------ the derivation-side classifier
DECL = {"diagnostic_replacements": {"k_diag": {"covers": "c", "replaced_by": ["r1", "r2"]}, "k_min": {"covers": "m", "replaced_by": ["rmin"]}},
        "required_keys": {"k_req": "N9"}, "structural_keys": {"ch.miss_fraction": {"rule": "zero", "control": "N32"}}}


def test_classifier_diagnostic_only_with_full_per_negative_coverage():
    lim = {"k_diag": None, "r1": 1.0, "r2": 2.0}
    out = KD.classify_open_keys(lim, {"k_diag": ["Na", "Nb"]}, {"Na": {"r1": 1.5}, "Nb": {"r2": 3.0, "r1": 0.5}}, DECL)
    assert out["k_diag"]["class"] == "DIAGNOSTIC"
    assert out["k_diag"]["disposition"]["coverage"] == {"Na": ["r1"], "Nb": ["r2"]}
    out = KD.classify_open_keys(lim, {"k_diag": ["Na", "Nb"]}, {"Na": {"r1": 1.5}, "Nb": {"r2": 1.0}}, DECL)
    assert out["k_diag"]["class"] == "OPEN" and out["k_diag"]["uncovered"] == ["Nb"]


def test_must_fail__classifier_open_on_null_replacement_no_negatives_required_or_undeclared():
    out = KD.classify_open_keys({"k_diag": None, "r1": 1.0, "r2": None, "k_req": None, "k_x": None, "k_lim": 0.3}, {"k_diag": ["Na"]}, {"Na": {"r1": 9.0}}, DECL)
    assert out["k_diag"]["class"] == "OPEN" and "r2" in out["k_diag"]["reason"]
    assert out["k_req"]["class"] == "OPEN" and out["k_x"]["class"] == "OPEN"
    assert "k_lim" not in out                                                                         # a limited key is not classified, never altered
    out = KD.classify_open_keys({"k_diag": None, "r1": 1.0, "r2": 2.0}, {}, {}, DECL)
    assert out["k_diag"]["class"] == "OPEN"                                                         # coverage of nothing is not proof


def test_classifier_min_direction_and_structural():
    out = KD.classify_open_keys({"k_min": None, "rmin": 0.5}, {"k_min": ["Na"]}, {"Na": {"rmin": 0.6}}, DECL, directions={"rmin": "min"})
    assert out["k_min"]["class"] == "OPEN"
    out = KD.classify_open_keys({"k_min": None, "rmin": 0.5}, {"k_min": ["Na"]}, {"Na": {"rmin": 0.4}}, DECL, directions={"rmin": "min"})
    assert out["k_min"]["class"] == "DIAGNOSTIC"
    assert KD.classify_open_keys({"ch.miss_fraction": None}, {}, {"N32": {"ch.miss_fraction": 0.02}}, DECL)["ch.miss_fraction"]["class"] == "STRUCTURAL"
    assert KD.classify_open_keys({"ch.miss_fraction": None}, {}, {"N32": {"ch.miss_fraction": 0.0}}, DECL)["ch.miss_fraction"]["class"] == "OPEN"
    assert KD.classify_open_keys({"ch.miss_fraction": None}, {}, {}, DECL)["ch.miss_fraction"]["class"] == "OPEN"


def test_classifier_output_validates_as_a_class_disposition():
    """A DIAGNOSTIC result is directly the key_dispositions shape the validator accepts (with the real phase-4 declaration's replacement list)."""
    from tools import relay_fidelity_phase4 as P4
    decl = P4.declaration()
    c = complete()
    oc = c["threshold_classes"][OC]
    oc["local_defect_thresholds"]["max"]["depth_largest_component_fraction"] = None
    oc["thresholds"]["matched_view_max"]["resid_inward_component_mm2"] = 4.0
    lim = {k: v[0] for k, v in KD.limit_index(oc).items()}
    out = KD.classify_open_keys(lim, {"depth_largest_component_fraction": ["N28"]}, {"N28": {"resid_inward_component_mm2": 40.0}}, decl)
    assert out["depth_largest_component_fraction"]["class"] == "DIAGNOSTIC"
    oc[KD.BLOCK] = {"depth_largest_component_fraction": out["depth_largest_component_fraction"]["disposition"]}
    assert problems(c) == []
