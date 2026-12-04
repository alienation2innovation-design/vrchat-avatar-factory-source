"""The pinch probe's known-answer contact controls: the LIVE
unity/bridge/MotionProbe.cs pinch path on Unity's own Vector3 semantics.

The regression used to be tests/csharp/pinch_controls/run.sh, a standalone
executable Windows Smart App Control blocks (CodeIntegrity 3077/3118,
pinch_controls.exe 2026-09-28 20:34). It now runs inside the signed Unity
editor: unity/tests/PinchControls/, via `python -m tools.af.unity_tests
lord-z-replay-r1`. This wrapper NEVER launches anything: it reads that run's
evidence and FAILS with PENDING when there is none, or when it predates the
code.

The negative regression (2026-09-29): on 365a8304's control pose the Right
pad's triangle 1144 sent its 2.0 mm control out through a NON-pad boundary
triangle; the pad-only fold test called the answer known and the controls
failed 133/134 in Unity. The frozen pre-fix code must still fail exactly
that control, and the live code must pass."""
from __future__ import annotations

import unity_port_evidence as E

NS = "AfBridgeTests.PinchControls.PinchControlsTests."


def test_the_pad_only_fold_test_fails_the_unity_control_and_the_fan_test_passes():
    E.require_passed("pinch_controls")
    names = E.expected_for("pinch_controls")
    # the two lines the old wrapper asserted, as the ported tests that replace them
    assert NS + "NegativeThePreFixFoldTestFailsExactlyOneRightControl" in names
    assert NS + 'LivePassesOnTheControlPose("Right")' in names
    assert NS + "LiveInjMirrorsTheLiveMotionProbe" in names


def test_the_committed_frozen_and_mirror_sources_are_current():
    """Frozen/PinchBefore*.g.cs and Mirror/PinchLiveInj.g.cs are exactly what
    extract.py's cut produces from the fixtures and the live MotionProbe.cs
    (python-only; nothing is launched)."""
    from tools.af import unity_frozen_sources as G
    assert G.main(["--check"]) == 0, "stale: python -m tools.af.unity_frozen_sources"
