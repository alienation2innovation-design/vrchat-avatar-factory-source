"""limb-runtime-1: the runtime-surface dump's PURE members of the LIVE
unity/bridge/MotionProbe.cs (LimbSlotNames, DominantVertexSet, LinearBlend,
PositionsJson/Q, HelperRow, LimbSweepSteps, RestCaseRow).

tests/csharp/runtime_surface/run.sh (a standalone executable, never wrapped
by pytest and now blocked by Windows Smart App Control) is superseded by
unity/tests/RuntimeSurface/, run inside the signed Unity editor by
`python -m tools.af.unity_tests lord-z-replay-r1`. This wrapper NEVER launches
anything: it reads that run's evidence and FAILS with PENDING when there is
none, or when it predates the code."""
from __future__ import annotations

import unity_port_evidence as E


def test_the_runtime_surface_members_hold_every_expectation_in_unity():
    E.require_passed("runtime_surface")
    assert len(E.expected_for("runtime_surface")) == 39
