"""The seam between GAP-3 and GAP-5: the registration the producer writes into the candidate GLB is exactly what the fidelity tool's resolve_registration accepts, and the
frame it implies is the registration of the packets (synthetic world; nothing here is Relay evidence)."""
from __future__ import annotations

import numpy as np
import pytest

from factory.qa import face_fidelity as FF
from factory.qa import face_producer as FP
from tests.unit.qa import face_fixtures as FX


@pytest.fixture()
def produced(tmp_path):
    w = FX.build_world(tmp_path)
    res = FP.produce(tmp_path, **FX.produce_kwargs(w))
    return w, res


def test_the_producers_registration_is_resolved_by_the_fidelity_tool_and_recomputes(produced, monkeypatch):
    w, res = produced
    cand = res["candidate_path"]
    # the candidate is a SYNTHETIC producer control, which a real measurement refuses by design; here only the registration seam is asserted
    meta = FF.candidate_metadata(cand)
    assert meta["synthetic_control"] is True
    monkeypatch.setattr(FF, "candidate_metadata", lambda p: {**meta, "synthetic_control": False})
    got = FF.resolve_registration(w["root"], cand, source_sha=res["source"]["sha256"], cand_sha=res["candidate_sha256"])
    assert got["registration_id"] == res["registration"]["registration_id"]
    assert np.allclose(np.asarray(got["matrix"]), np.asarray(FX.MATRIX))
    assert FF.REGISTRATION_ROLE == FP.REGISTRATION_ROLE


def test_a_tampered_matrix_in_the_candidate_metadata_is_refused_by_the_fidelity_tool(produced, monkeypatch):
    w, res = produced
    meta = FF.candidate_metadata(res["candidate_path"])
    bad = {**meta, "synthetic_control": False}
    reg = {**bad["registration"], "transform": {**bad["registration"]["transform"], "target_to_source_gltf": [[*row[:3], row[3] + (0.01 if i == 0 else 0.0)] for i, row in enumerate(FX.MATRIX)]}}
    bad["registration"] = reg
    monkeypatch.setattr(FF, "candidate_metadata", lambda p: bad)
    with pytest.raises(FF.FidelityRefused, match="not the hash of the transform"):
        FF.resolve_registration(w["root"], res["candidate_path"], source_sha=res["source"]["sha256"], cand_sha=res["candidate_sha256"])
