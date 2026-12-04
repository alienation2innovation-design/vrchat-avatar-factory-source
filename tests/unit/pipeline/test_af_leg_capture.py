"""Host helper proof of production CaptureLegMotion, not Unity qualification.

Extract the actual method and compile with minimal bone/math stubs using Unity's
bundled Mono. This does not compile AFLegs as a Unity application, launch an
Editor, exercise Humanoid solving, or prove a candidate's visual/runtime motion.
"""
import glob
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _mono():
    for base in sorted(glob.glob("C:/Program Files/Unity/Hub/Editor/*/Editor/Data/MonoBleedingEdge")):
        mono, mcs = Path(base) / "bin/mono.exe", Path(base) / "lib/mono/4.5/mcs.exe"
        if mono.exists() and mcs.exists():
            return mono, mcs
    return None


def _capture_method():
    source = (ROOT / "unity/review/AFCapture/AFLegs.cs").read_text(encoding="utf-8")
    match = re.search(
        r"(    public static Dictionary<string, object> CaptureLegMotion\(Animator anim\)"
        r"\s*\{[\s\S]*?\n    \})(?=\s*\n\s*public static void Run\(\))",
        source,
    )
    assert match, "Production CaptureLegMotion extraction boundary changed"
    return match.group(1)


def _compile_and_run(tmp_path, method):
    mono, mcs = _mono()
    wrapper = tmp_path / "AFLegsCapture.cs"
    wrapper.write_text(
        "using System;\nusing System.Collections.Generic;\nusing UnityEngine;\n"
        "public static class AFLegs {\n" + method + "\n}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "leg_capture_tests.exe"
    compiled = subprocess.run(
        [str(mono), str(mcs), "-out:" + str(exe), str(wrapper),
         str(ROOT / "tests/unity_solver/LegCaptureTests.cs")],
        capture_output=True, text=True, timeout=60,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    return subprocess.run([str(mono), str(exe)], capture_output=True, text=True, timeout=30)


@pytest.mark.skipif(_mono() is None, reason="no Unity Mono compiler on this host")
def test_leg_capture_cases(tmp_path):
    result = _compile_and_run(tmp_path, _capture_method())
    assert result.returncode == 0 and "ALL PASSED" in result.stdout, result.stdout + result.stderr


@pytest.mark.skipif(_mono() is None, reason="no Unity Mono compiler on this host")
def test_leg_capture_detects_thigh_frame_regression(tmp_path):
    method = _capture_method()
    assert method.count("Quaternion.Inverse(pelvis.rotation)") == 1
    # Mutate only the temporary wrapper; never touch the shared production source.
    mutant = method.replace("Quaternion.Inverse(pelvis.rotation)", "Quaternion.Inverse(upper.rotation)")
    result = _compile_and_run(tmp_path, mutant)
    assert result.returncode != 0, "Harness accepted the twist-cancelling live thigh frame"
    assert "axial twist Left shin" in result.stdout + result.stderr, result.stdout + result.stderr
