"""Linear blend skinning: a skin FRACTION is not the same fraction of
ROTATION. A forearm ring split (1 - t) helper / t LowerArm by the
production rule (factory.limbs.twist.split), skinned by the two bone
matrices from the dump, rolls atan2(t sin tau, 1 - t + t cos tau) and keeps
|(1 - t) + t e^{i tau}| of its radius -- not t * tau and not all of it.
These are MEASUREMENTS; no retention or roll limit is gated."""
from __future__ import annotations

import copy
import math

import pytest

from factory.limbs import mechfixtures as F
from factory.limbs import mechoracle as O

H = "ZLeftLowerArmTwist"


def _stations(r, sweep, bone=H):
    h = next(h for h in r["helpers"] if h["bone"] == bone)
    return {s["t"]: s for s in next(p for p in h["poses"] if p["sweep"] == sweep)["lbs"]["stations"]}


@pytest.fixture(scope="module")
def run():
    names = ["rest.play", "forearm_twist_+30", "forearm_twist_+90", "forearm_twist_+150", "forearm_twist_+170",
             "combined_bend90_twist60_dev20", "heading+90.combined"]
    doc = F.build_dump([F.pose(n) for n in names], helpers=("forearm",))
    return O.evaluate(doc, F.declarations(), F.SPEC, mesh=F.build_mesh())


@pytest.mark.parametrize("t,tau", [(0.25, 90.0), (0.25, 150.0), (0.75, 170.0), (0.5, 30.0), (0.5, 170.0)])
def test_the_analytic_ring(t, tau):
    roll, ret = O.lbs_ring_analytic(t, tau)
    z = (1 - t) + t * complex(math.cos(math.radians(tau)), math.sin(math.radians(tau)))
    assert roll == pytest.approx(math.degrees(math.atan2(z.imag, z.real))) and ret == pytest.approx(abs(z))


def test_the_ring_collapses_at_half_split_and_180():
    roll, ret = O.lbs_ring_analytic(0.5, 180.0)
    assert roll is None and ret == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("sweep,tau", [("forearm_twist_+30", 30.0), ("forearm_twist_+90", 90.0),
                                       ("forearm_twist_+150", 150.0), ("forearm_twist_+170", 170.0),
                                       ("combined_bend90_twist60_dev20", 60.0), ("heading+90.combined", 60.0)])
def test_measured_surface_roll_matches_lbs_not_the_naive_fraction(run, sweep, tau):
    st = _stations(run, sweep)
    assert st[0.0]["surface_roll_deg"] == pytest.approx(0.0, abs=1e-2)     # the helper keeps the upper arm's roll
    assert st[1.0]["surface_roll_deg"] == pytest.approx(tau, abs=1e-2)
    for t in (0.25, 0.5, 0.75):
        s = st[t]
        want_roll, want_ret = O.lbs_ring_analytic(t, tau)
        assert s["driven_weight"] == pytest.approx(t) and s["helper_weight"] == pytest.approx(1 - t)
        assert s["surface_roll_deg"] == pytest.approx(want_roll, abs=1e-2)
        assert s["radius_retention"] == pytest.approx(want_ret, abs=1e-4)
        assert s["area_retention"] == pytest.approx(want_ret ** 2, abs=1e-4)
        assert s["naive_fraction_roll_deg"] == pytest.approx(t * tau, abs=1e-2)


def test_the_naive_fraction_is_wrong_by_a_known_amount(run):
    s = _stations(run, "forearm_twist_+90")[0.25]
    assert s["surface_roll_deg"] == pytest.approx(18.4349, abs=1e-2) and s["naive_fraction_roll_deg"] == pytest.approx(
        22.5, abs=1e-2)
    s = _stations(run, "forearm_twist_+170")[0.25]
    assert s["surface_roll_deg"] == pytest.approx(4.925, abs=1e-2)       # naive says 42.5
    assert _stations(run, "forearm_twist_+170")[0.75]["surface_roll_deg"] == pytest.approx(165.075, abs=1e-2)


def test_retention_is_reported_never_gated(run):
    s = _stations(run, "forearm_twist_+170")[0.5]
    assert s["area_retention"] < 0.01 and s["validity"] == "VALID"
    assert run["verdict"] == "PASS"                # no invented 85 % area limit fails it
    lbs = next(h for h in run["helpers"] if h["bone"] == H)["lbs"]
    assert lbs["max_influence_mm"] > 1.0 and lbs["max_influences_per_vertex"] == 2


def test_a_collapsed_ring_has_an_undefined_roll():
    doc = F.build_dump([{"name": "twist_180", "motions": {"LowerArm": [["f", 180.0]]}, "heading_deg": 0.0}],
                       helpers=("forearm",))
    r = O.evaluate(doc, F.declarations(), F.SPEC, mesh=F.build_mesh())
    s = _stations(r, "twist_180")[0.5]
    assert s["validity"] == "UNDEFINED" and s["surface_roll_deg"] is None and s["radius_retention"] < 0.05


def test_unnormalised_weights_are_refused():
    mesh = F.build_mesh()
    mesh = copy.deepcopy(mesh)
    mesh["weights"][5][H] += 0.1
    r = O.evaluate(F.build_dump([F.pose("forearm_twist_+30")]), F.declarations(), F.SPEC, mesh=mesh)
    assert [x["code"] for x in r["refusals"]] == ["WEIGHTS_NOT_NORMALIZED"]


def test_weights_on_a_bone_the_dump_lacks_are_refused():
    mesh = copy.deepcopy(F.build_mesh())
    mesh["weights"][0] = {"NoSuchBone": 1.0}
    r = O.evaluate(F.build_dump([F.pose("forearm_twist_+30")]), F.declarations(), F.SPEC, mesh=mesh)
    assert [x["code"] for x in r["refusals"]] == ["MESH_BONE_UNKNOWN"]
