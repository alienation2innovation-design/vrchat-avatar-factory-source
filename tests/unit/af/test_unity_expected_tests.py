"""unity/tests/EXPECTED-TESTS.txt is what `tools.af.unity_tests.judge` demands
of a run, so it must be exactly the tests the sources declare -- a stale list
either demands a test that no longer exists (a FAIL nobody can fix in Unity)
or silently drops one (a PASS that covers less than it says)."""
from __future__ import annotations

from tools.af import unity_expected_tests as X


def test_the_expected_list_is_generated_from_the_current_sources():
    assert X.main(["--check"]) == 0, "stale: python -m tools.af.unity_expected_tests"


def test_every_ported_harness_and_the_route_probe_are_listed():
    names = X.fullnames()
    assert "RouteProbeTests.ChiralityFollowsTheMeasuredLeftSign" in names
    for ns, at_least in (("AfBridgeTests.TPoseReference.", 77), ("AfBridgeTests.PinchControls.", 58),
                         ("AfBridgeTests.RuntimeSurface.", 39), ("AfBridgeTests.TwistHelpers.", 21),
                         ("AfBridgeTests.HumanoidRoundTrip.", 24), ("AfBridgeTests.HumanoidTwistLimits.", 26)):
        assert sum(n.startswith(ns) for n in names) >= at_least, ns
