# tests/unit/preserve/test_certify.py
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_every_measure_has_a_contract():
    from factory.preserve import instruments
    from factory.motion import instrument
    for name in instruments.MEASURES:
        c = instrument.load_contract(f"preserve.{name}", REPO_ROOT)
        assert c["criticality"] == "CRITICAL"
        assert {k["kind"] for k in c["controls"]} >= {"positive", "sensitivity", "discrimination"}
        assert c["known_limitations"]


def test_observations_have_the_runner_shapes():
    from factory.preserve import certify
    obs = certify.observe("distance", REPO_ROOT)
    pos = obs["preserve.distance.positive"]; sens = obs["preserve.distance.sensitivity"]
    disc = obs["preserve.distance.discrimination"]
    assert isinstance(pos["measured"], list) and "measured" in pos["measured"][0]
    assert "baseline" in sens and all({"fraction", "value"} <= set(p) for p in sens["points"])
    assert len(disc["outputs"]) == 3


def test_certify_all_certifies_every_measure(tmp_path: Path):
    from factory.preserve import certify
    from factory.motion import instrument
    certs = certify.certify_all(REPO_ROOT, write_root=tmp_path)
    assert set(certs) == {f"preserve.{n}" for n in ("distance", "normals", "curvature", "ridges",
                                                     "silhouette", "landmarks", "boundary", "hits",
                                                     "ownership", "protected")}
    for cert in certs.values():
        # the certificate's verdict field is `result` (instrument.evaluate)
        assert cert["result"] == instrument.CERTIFIED, cert.get("refusals")


def test_a_measure_that_ignores_its_input_is_refused(tmp_path: Path):
    """Mutation: a constant instrument cannot pass sensitivity."""
    from factory.preserve import certify, instruments, refusals
    real = instruments.MEASURES["normals"]
    instruments.MEASURES["normals"] = lambda s, c, r, ctx: instruments.MeasureResult(
        "normals", r.region_id, {"median_deg": 0.0, "p95_deg": 0.0, "max_deg": 0.0}, {})
    try:
        with pytest.raises(refusals.Refused) as info:
            certify.certify_all(REPO_ROOT, write_root=tmp_path, only=("normals",))
        assert info.value.code == "GATE_UNCALIBRATED"
    finally:
        instruments.MEASURES["normals"] = real
