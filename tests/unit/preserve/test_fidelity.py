# tests/unit/preserve/test_fidelity.py
import numpy as np
import pytest

from tests.fixtures.preserve.synthetic import gen
from tests.unit.preserve.test_calibration import POLICY, _setup


def _contracts():
    from factory.preserve import calibration
    src, srs, feature, cams = _setup()
    cal = calibration.calibrate_source(src, srs, feature, cams, samples=1500,
                                       certificate_digest="c" * 64, source_normals=None)
    return src, srs, feature, cams, calibration.derive_gate_contracts(cal, POLICY)


def _history(n):
    from factory.preserve import correspondence as C
    h = C.History()
    h.append(0, np.arange(n), np.zeros(n, int), np.tile([1, 0, 0], (n, 1)), np.zeros(n, int), np.zeros(n), np.zeros(n))
    return h


def test_identity_passes_every_gate():
    from factory.preserve import fidelity, instruments
    src, srs, feature, cams, gc = _contracts()
    cand = instruments.Surface(src.V.copy(), src.F.copy(), np.arange(len(src.F)))
    rep = fidelity.evaluate_local_fidelity(
        src, cand, source_sha256=gen.SOURCE_SHA, candidate_sha256="b" * 64,
        candidate_face_class=np.full(len(src.F), "VISIBLE_SOURCE_PROJECTED"),
        preserved_index_map=np.full(len(src.F), -1), projected_vertices=np.arange(len(src.V)),
        history=_history(len(src.V)), classification_digest="e" * 64, subregions=srs,
        feature=feature, cameras=cams, contracts=gc, samples=1500)
    assert rep.failing == () and any(r["measure"] == "distance" for r in rep.rows)
    assert any(r["measure"] == "hits" for r in rep.not_applicable)     # no bake: UNMEASURED, not PASS


def test_provenance_refuses_before_any_measure():
    from factory.preserve import fidelity, instruments, refusals, correspondence as C
    src, srs, feature, cams, gc = _contracts()
    Vr, Fr = gen.resampled_rings(src.V, src.F)
    cand = instruments.Surface(Vr, Fr, np.zeros(len(Fr), int))
    with pytest.raises(refusals.Refused) as info:
        fidelity.evaluate_local_fidelity(
            src, cand, source_sha256=gen.SOURCE_SHA, candidate_sha256="b" * 64,
            candidate_face_class=np.full(len(Fr), "VISIBLE_SOURCE_PROJECTED"),
            preserved_index_map=np.full(len(Fr), -1), projected_vertices=np.arange(len(Vr)),
            history=C.History(), classification_digest="e" * 64, subregions=srs,
            feature=feature, cameras=cams, contracts=gc, samples=1500)
    assert info.value.code == "CORRESPONDENCE_MISSING"


def test_local_loss_fails_only_its_region_and_names_it():
    from factory.preserve import fidelity, instruments, refusals
    src, srs, feature, cams, gc = _contracts()
    Vl = gen.local_loss(src.V, src.F, feature["landmarks"]["bump_a"], 0.12, 0.025)
    cand = instruments.Surface(Vl, src.F, np.arange(len(src.F)))
    with pytest.raises(refusals.Refused) as info:
        fidelity.evaluate_local_fidelity(
            src, cand, source_sha256=gen.SOURCE_SHA, candidate_sha256="b" * 64,
            candidate_face_class=np.full(len(src.F), "VISIBLE_SOURCE_PROJECTED"),
            preserved_index_map=np.full(len(src.F), -1), projected_vertices=np.arange(len(src.V)),
            history=_history(len(src.V)), classification_digest="e" * 64, subregions=srs,
            feature=feature, cameras=cams, contracts=gc, samples=1500)
    assert info.value.code == "FIDELITY_REFUSED"
    regions = {row["region_id"] for row in info.value.evidence["failing"]}
    assert regions == {"bump_a"}


def test_missing_contract_is_uncalibrated_not_pass():
    from factory.preserve import fidelity, instruments, refusals, calibration
    src, srs, feature, cams, gc = _contracts()
    partial = calibration.GateContracts(gc.source_sha256, gc.calibration_digest,
                                        tuple(t for t in gc.thresholds if t.measure != "normals"), "x" * 64)
    cand = instruments.Surface(src.V.copy(), src.F.copy(), np.arange(len(src.F)))
    with pytest.raises(refusals.Refused) as info:
        fidelity.evaluate_local_fidelity(
            src, cand, source_sha256=gen.SOURCE_SHA, candidate_sha256="b" * 64,
            candidate_face_class=np.full(len(src.F), "VISIBLE_SOURCE_PROJECTED"),
            preserved_index_map=np.full(len(src.F), -1), projected_vertices=np.arange(len(src.V)),
            history=_history(len(src.V)), classification_digest="e" * 64, subregions=srs,
            feature=feature, cameras=cams, contracts=partial, samples=1500)
    assert info.value.code == "GATE_UNCALIBRATED"
