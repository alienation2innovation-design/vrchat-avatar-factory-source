"""Compile unity/review/AFCapture/AFAngleSolver.cs with Unity's bundled Mono compiler and run tests/unity_solver/SolverTests.cs (increasing, decreasing, unreachable, non-monotonic, discontinuous, NaN)."""
import glob
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _mono():
    for base in glob.glob("C:/Program Files/Unity/Hub/Editor/*/Editor/Data/MonoBleedingEdge"):
        mono, mcs = Path(base) / "bin/mono.exe", Path(base) / "lib/mono/4.5/mcs.exe"
        if mono.exists() and mcs.exists():
            return mono, mcs
    return None


@pytest.mark.skipif(_mono() is None, reason="no Unity Mono compiler on this host")
def test_angle_solver_cases(tmp_path):
    mono, mcs = _mono()
    exe = tmp_path / "solver_tests.exe"
    c = subprocess.run([str(mono), str(mcs), "-out:" + str(exe), str(ROOT / "unity/review/AFCapture/AFAngleSolver.cs"), str(ROOT / "tests/unity_solver/SolverTests.cs")], capture_output=True, text=True)
    assert c.returncode == 0, c.stdout + c.stderr
    r = subprocess.run([str(mono), str(exe)], capture_output=True, text=True)
    assert r.returncode == 0 and "ALL PASSED" in r.stdout, r.stdout + r.stderr
