"""Eye rest-fix evidence checks (new lane files only).

The Blender stage cannot run in the unit suite, so these pin what can be pinned: the script never
touches descriptor-dependent facts, and, when the lane's report exists, the recorded frozen proof and
gate arithmetic. The evidence checks SKIP when the lane output is absent (never faked).
"""
import hashlib
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "blender_scripts" / "authoring" / "eyes" / "eye_rest_fix.py"
RUN = REPO / "builds" / "_work" / "arm-v4-lanes" / "eye-fix" / "run1"
REPORT = RUN / "candidate.blend.report.json"
SOURCE_SHA = "28fc7569a314e16fefdb48747e3c7fd2647c1349f6edfea3103b2b03685f20c9"


def test_script_is_lf_and_never_writes_descriptor_facts():
    raw = SCRIPT.read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")
    # c7's descriptor half and lid-margin rescale are deliberately absent.
    assert "write_text(json.dumps(manifest" not in text
    assert "key_blocks" not in text.replace("kb in me.shape_keys.key_blocks", "")
    assert "LookUp" in text  # named only in the not_done list


@pytest.mark.skipif(not REPORT.is_file(), reason="eye-fix lane output absent")
def test_recorded_report_passes_every_geometry_gate_and_freezes_the_rest():
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    assert rep["problems"] == []
    assert rep["source"]["sha256"] == SOURCE_SHA
    g = rep["gates_after"]
    assert g["eye_rest_divergence"] <= 8.5
    assert g["eye_pivot_on_centre"] <= 0.1
    assert g["bone_head_mirror_mm"] <= 0.01 and g["rest_outward_delta_deg"] <= 0.01
    assert rep["notes"]["non_eye_bones_max_abs_diff_m"] == 0.0
    for name, row in rep["evaluated_rest"].items():
        if name.endswith("Eye"):
            assert row["residual_vs_rigid_shift_mm"] < 5e-4
        else:
            assert row["max_delta_mm"] == 0.0, name


@pytest.mark.skipif(not (RUN / "candidate.blend").is_file(), reason="eye-fix lane output absent")
def test_recorded_output_hash_matches_the_file():
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    assert hashlib.sha256((RUN / "candidate.blend").read_bytes()).hexdigest() == rep["output"]["sha256"]
