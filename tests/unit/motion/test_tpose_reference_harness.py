"""The T-pose reference solver, the LIVE unity/bridge/TPoseSolver.cs.

`rig.humanoid_reference: computed_tpose` hands BuildHumanAvatar a skeleton
whose arm and leg rotations are computed from the modelled bone directions.
The known-answer regression (the e98e90a6 A-pose, the mirrored facing, the
real 365a8304 rig, the refusals, and the NEGATIVE: the frozen reference-1
solver folds both arms of the real rig) used to be tests/csharp/
tpose_reference/run.sh, a standalone executable Windows Smart App Control
blocks. It now runs inside the signed Unity editor:
unity/tests/TPoseReference/TPoseReferenceTests.cs, via
`python -m tools.af.unity_tests lord-z-replay-r1`. This wrapper NEVER launches
anything: it reads that run's evidence (unity_port_evidence) and FAILS with
PENDING when there is none, or when it predates the code.

The solver's facts JSON the Unity run emitted (AF_UNITY_TEST_OUT) is then read
back through the Python reader and compared with the committed fixtures the
Python unit tests run on, so the fixtures cannot drift from what the C# writes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.avatar import humanoid_reference as hr

import unity_port_evidence as E

FIXTURE = E.REPO / "tests" / "fixtures" / "humanoid_reference" / "a-pose.solver.json"
NEGATIVE = ("AfBridgeTests.TPoseReference.TPoseReferenceTests."
            "NegativeFrozenReference1SolverFoldsBothArmsOfTheRealRig")


def _close(a, b, path=""):
    """Same keys, numbers within 1e-6, strings equal."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), f"{path}: keys {sorted(set(a) ^ set(b))}"
        for k in a:
            _close(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        assert isinstance(b, (int, float)), path
        assert abs(float(a) - float(b)) <= 1e-6, f"{path}: {a} vs {b}"
    else:
        assert a == b, f"{path}: {a!r} vs {b!r}"


def test_the_live_solver_holds_every_expectation_in_unity_and_its_output_reads_back():
    receipt = E.require_passed("tpose_reference")
    # the negative regression is one of the ported tests: it ran and passed,
    # i.e. the frozen reference-1 solver DID fold both arms
    assert NEGATIVE in E.expected_for("tpose_reference")

    out = Path(receipt.get("out_dir") or "") / "tpose_reference"
    if not out.is_dir():
        pytest.fail(E.PENDING + " (the latest run emitted no solver facts: %s)" % out)

    def facts(name):
        path = out / (name + ".solver.json")
        assert path.is_file(), "the Unity run did not emit %s" % path
        return json.loads(path.read_text(encoding="utf-8"))

    emitted = facts("a-pose")
    verdict = hr.verify_tpose_geometry({"solver": emitted})
    assert verdict["ok"], verdict["failures"]
    # the committed fixture IS this output; regenerate it when the solver changes
    _close(emitted, json.loads(FIXTURE.read_text(encoding="utf-8")))

    refused = facts("refused-one-digit")
    assert refused["ok"] is False and refused["refusals"]
    tposed = facts("t-pose")
    assert tposed["ok"] is True
    assert tposed["tpose_worst_arm_from_lateral_deg"] < 1e-3

    # reference-2: which way is left is MEASURED. The mirrored synthetic rig
    # and the real 365a8304 rig both import with the avatar's left at -X
    for name in ("a-pose-mirrored", "lord-z-365a8304"):
        f = facts(name)
        assert f["ok"] is True and f["left_sign"] == -1, name
        verdict = hr.verify_tpose_geometry({"solver": f})
        assert verdict["ok"], (name, verdict["failures"])
        _close(f, json.loads((FIXTURE.parent / (name + ".solver.json")).read_text(encoding="utf-8")))


def test_the_frozen_negative_regression_is_the_harness_fixture_renamed():
    """Frozen/TPoseSolverBeforeLateral.g.cs is exactly run.sh's sed of the
    fixture (python-only; nothing is launched)."""
    from tools.af import unity_frozen_sources as G
    path = E.REPO / "unity" / "tests" / "Frozen" / "TPoseSolverBeforeLateral.g.cs"
    assert path.read_text(encoding="utf-8").replace("\r\n", "\n") == G.tpose_before(), \
        "stale: python -m tools.af.unity_frozen_sources"
