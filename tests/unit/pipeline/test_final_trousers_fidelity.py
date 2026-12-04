"""A stale prefit PASS must never certify a subsequently displaced final mesh."""
import hashlib
import json

import numpy as np
import pytest

from tools.phase import s6t_checks as CK
from tools.phase import visual_review as VR


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    vertices = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], dtype=float)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    source = tmp_path / "trousers.fitted_source.npz"
    np.savez(source, V=vertices, F=faces)
    np.savez(tmp_path / "trousers.npz", V=vertices + [0, 0, 0.010], F=faces)
    receipt = {"fit": {"tail_rim": {}, "required_push_max_mm": 0, "displacement": {"pass": True}},
               "correspondence": {"pass": True, "p95_mm": 0, "max_mm": 0},
               "geometry_sources": {"fitted_source": {"path": str(source), "role": "EDITED_FITTED_SOURCE",
                                                          "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}}}
    body = tmp_path / "body.npz"
    np.savez(body, V=vertices, F=faces)
    monkeypatch.setattr(CK, "BODY", str(body))
    monkeypatch.setattr(CK.T, "body_parts", lambda: {"tail": np.ones(3, bool)})
    monkeypatch.setattr(CK, "cuffs", lambda *args: {})
    monkeypatch.setattr(CK.SH, "census", lambda *args, **kwargs: {"pass": True})
    monkeypatch.setattr(CK.DT, "clearance_map", lambda *args: {"pass": True, "min_clearance_mm": 3, "samples_inside_body": 0, "samples_under_2mm": 0})
    gate_names = ("T3_tail_rim", "T7_fitted_standoff", "T8_outer_envelope", "T6_waistband_placement", "T10_silhouette_excess", "T10b_sample_excess", "T11_profile_slope", "T12_crotch_profile", "T13_sash_overlap", "T14_billow_sheet_profile", "T14b_billow_depth", "T15_transition_defects")
    measured = {name: {"pass": True} for name in gate_names}
    measured["T7_fitted_standoff"].update(max_mm=0, p95_mm=0, median_mm=0, worst_at=None)
    measured["T14b_billow_depth"].update(problem="unmeasured fixture depth")
    measured.update(landmarks={}, declared_zones=None, _billow_table={}, _ratio_info={}, _profile={})
    # Other detectors require the full body and render set. Keep T5 and all disk IO real.
    monkeypatch.setattr(CK.TI, "gate_set", lambda *args, **kwargs: measured)
    monkeypatch.setattr(VR, "status", lambda *args, **kwargs: {"status": "UNVERIFIED"})
    return tmp_path, receipt


def measure(candidate):
    directory, receipt = candidate
    (directory / "trousers.derivation.json").write_text(json.dumps(receipt), encoding="utf-8")
    return CK.main([str(directory)])


def test_final_movement_fails_even_when_receipt_contains_a_prefit_pass(candidate):
    record = measure(candidate)
    assert record["T5_fidelity"]["pass"] is False
    assert record["gates"]["T5_fidelity"] is False
    assert record["T5_fidelity"]["p95_mm"] == pytest.approx(10)
    assert record["T5_fidelity"]["max_mm"] == pytest.approx(10)


def test_final_geometry_on_bound_edited_reference_passes_only_that_scope(candidate):
    directory, receipt = candidate
    (directory / "trousers.npz").write_bytes((directory / "trousers.fitted_source.npz").read_bytes())
    record = measure(candidate)
    fidelity = record["T5_fidelity"]
    assert fidelity["pass"] is True and record["gates"]["T5_fidelity"] is True
    assert fidelity["reference"]["role"] == "EDITED_FITTED_SOURCE"
    assert fidelity["candidate"]["sha256"] == record["candidate"]["npz_sha256"]
    assert fidelity["max_mm"] == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize("bad_reference", ["missing_binding", "hash_mismatch", "missing_file", "wrong_role"])
def test_unbound_fitted_reference_is_unmeasured_and_fails(candidate, bad_reference):
    directory, receipt = candidate
    binding = receipt["geometry_sources"]["fitted_source"]
    if bad_reference == "missing_binding":
        receipt.pop("geometry_sources")
    elif bad_reference == "hash_mismatch":
        binding["sha256"] = "f" * 64
    elif bad_reference == "missing_file":
        binding["path"] = str(directory / "absent.npz")
    else:
        binding["role"] = "ORIGINAL_GENERATION"
    record = measure(candidate)
    assert record["T5_fidelity"]["status"] == "UNMEASURED"
    assert record["gates"]["T5_fidelity"] is False


@pytest.mark.record_not_live
def test_candidate_replaced_during_checks_cannot_relabel_the_mesh_measured(candidate, monkeypatch):
    directory, receipt = candidate
    path = directory / "trousers.npz"
    measured_sha = hashlib.sha256(path.read_bytes()).hexdigest()

    def replace_after_initial_load(*args):
        path.write_bytes((directory / "trousers.fitted_source.npz").read_bytes())
        return {"pass": True, "min_clearance_mm": 3, "samples_inside_body": 0, "samples_under_2mm": 0}

    monkeypatch.setattr(CK.DT, "clearance_map", replace_after_initial_load)
    record = measure(candidate)
    assert record["candidate"]["npz_sha256"] == measured_sha
    assert record["T5_fidelity"]["candidate"]["sha256"] == measured_sha
    assert record["gates"]["T5_fidelity"] is False
    assert record["T5_fidelity"]["max_mm"] == pytest.approx(10)
