"""twist-helpers-1: the achieved-angle geometry the probe BISECTS against is
the geometry factory.motion.achieved READS -- the LIVE unity/bridge/
MotionProbe.cs checked on the shared fixture -- and the aim axes
HelperConstraints.cs gives a VRCAimConstraint come from the rest pose and
refuse a degenerate frame.

The regression used to be tests/csharp/twist_helpers/run.sh, a standalone
executable Windows Smart App Control blocks. It now runs inside the signed
Unity editor (unity/tests/TwistHelpers/, `python -m tools.af.unity_tests
lord-z-replay-r1`) against tests/fixtures/twist_helpers/achieved-cases.txt,
which is make_cases.py's output committed. This wrapper NEVER launches an
executable: it reads the Unity run's evidence and FAILS with PENDING when
there is none, or when it predates the code."""
from __future__ import annotations

import runpy
import sys

import unity_port_evidence as E

REPO = E.REPO
NS = "AfBridgeTests.TwistHelpers.TwistHelpersTests."
CASES = REPO / "tests" / "fixtures" / "twist_helpers" / "achieved-cases.txt"


def test_the_csharp_angles_are_the_python_angles_and_the_aim_axes_refuse_degenerate_frames():
    E.require_passed("twist_helpers")
    names = E.expected_for("twist_helpers")
    # the lines the old wrapper asserted, as the ported tests that replace them
    for n in ("EveryCaseMatchesPythonWithin1e6Deg", "ASourceOnTheHelperIsRefusedDegenerateAim",
              "ATargetPastTheMuscleRangeIsUnreachedNeverClamped"):
        assert NS + n in names, n


def test_the_committed_cases_are_exactly_what_make_cases_writes(tmp_path, monkeypatch):
    """The Unity test compares the C# against THIS file, so it must still be
    factory.motion.achieved's own output (python-only, in process)."""
    out = tmp_path / "cases.txt"
    monkeypatch.setattr(sys, "argv", ["make_cases.py", str(out)])
    try:
        runpy.run_path(str(REPO / "tests" / "csharp" / "twist_helpers" / "make_cases.py"), run_name="__main__")
    except SystemExit as exc:
        assert exc.code in (0, None), exc.code
    norm = lambda p: p.read_text(encoding="utf-8").replace("\r\n", "\n")  # noqa: E731
    assert norm(out) == norm(CASES), \
        "stale: python tests/csharp/twist_helpers/make_cases.py tests/fixtures/twist_helpers/achieved-cases.txt"


def test_the_probe_declares_every_angle_step_the_plan_names():
    from factory.motion import handprobe as H
    code = (REPO / "unity" / "bridge" / "MotionProbe.cs").read_text(encoding="utf-8")
    # the C# table builds the names from these fragments
    for name, targets in H.ANGLE_STEPS:
        for muscle, output, deg in targets:
            assert '"%s"' % muscle in code and '"%s"' % output in code, (name, muscle, output)
    names = [n for n, _ in H.ANGLE_STEPS]
    assert len(names) == 14 and len(set(names)) == 14
    for fragment in ('"angle.elbow_"', '"angle.pronate_"', '"angle.supinate_"', '"angle.elbow_90+pronate_90"',
                     '"angle.elbow_90+supinate_90"', '"angle.wrist_flex_60"', '"angle.wrist_extend_60"',
                     '"angle.upperarm_twist_in_45"', '"angle.upperarm_twist_out_45"'):
        assert fragment in code, fragment
    assert "new[] { 30, 60, 90, 120 }" in code and code.count("new[] { 45, 90 }") == 2
    assert 'ResetAfterSweep = "%s"' % H.RESET_AFTER_SWEEP in code
    assert "steps.AddRange(AngleSweepSteps());" in code
    # B13 ladder: declared identically on both sides
    assert "new[] { %s }" % ", ".join(str(d) for d in H.ELBOW_LADDER_DEGREES) in code
    assert '"angle.elbow_ladder_" + deg' in code
    # the reset is the LAST step, after the hand steps
    build = code[code.index("private static SweepStep[] BuildSweep"):]
    build = build[:build.index("return steps.ToArray();")]
    assert build.rindex("ResetAfterSweep") > build.rindex("hand.curl.")
    # never clamped: an unreached target leaves the muscle at REST
    assert "rec.Value = rec.Drive ? rec.Solve.Muscle : restMuscles[rec.Index];" in code
    assert "AngleMaxIter = 24" in code
