"""The garment thickness / rim instruments are proven on synthetic garments of KNOWN construction before any measurement of a real candidate is trusted (Codex 2026-10-11: the census had reported 0.00 mm thickness)."""
import json
import subprocess

import pytest

from tests.conftest import REPO_ROOT, _pinned_blender_exe

pytestmark = pytest.mark.blender


@pytest.fixture(scope="module")
def selftest():
    r = subprocess.run([str(_pinned_blender_exe()), "-b", "--factory-startup", "--python", str(REPO_ROOT / "blender_scripts/qa/garment_instrument_selftest.py")], capture_output=True, text=True, timeout=300)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("SELFTEST ")), None)
    assert line, r.stdout[-1500:] + r.stderr[-1500:]
    return json.loads(line[len("SELFTEST "):])


def test_positive_garment_measures_its_known_thickness_and_bevel(selftest):
    c = selftest["thick_bevelled"]
    assert c["ok"] and abs(c["min_mm"] - 3.0) < 0.1 and c["no_wall_fraction"] == 0.0
    assert c["rim_bevel_segments"] == 3 and c["boundary_edges"] == 0


def test_zero_thickness_shell_fails(selftest):
    c = selftest["zero_thickness"]
    assert not c["ok"] and c["min_mm"] == 0.0 and c["no_wall_fraction"] == 1.0


def test_open_rim_is_reported_as_boundary_edges(selftest):
    assert selftest["open_rim"]["boundary_edges"] > 0


def test_unbevelled_rim_measures_one_segment(selftest):
    assert selftest["thick_unbevelled"]["rim_bevel_segments"] == 1 and abs(selftest["thick_unbevelled"]["min_mm"] - 3.0) < 0.1
