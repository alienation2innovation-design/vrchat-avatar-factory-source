"""Regression: an eye-author live preview opens candidate-only, face-framed, with working Blink controls."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from factory.avatar import preview_controls as pc

REPO = Path(__file__).resolve().parents[3]
REGIONS = [{"name": "Authored left eye"}, {"name": "Authored right eye"}, {"name": "Authored face"}]


def test_default_state_is_candidate_only_and_face_framed():
    st = pc.default_state("eye_author", REGIONS)
    assert st["source_visible"] is False and st["candidate_visible"] is True
    assert st["frame_region"] == "Authored face" and st["shading"] == "MATERIAL"
    for control in ("Left Eye", "Right Eye", "Material", "Clay", "Wireframe", "Compare Source", "Blink 100"):
        assert control in st["controls"]


def test_controls_list_only_the_sides_present():
    st = pc.default_state("eye_author", [{"name": "Authored left eye"}], sides=["left"])
    assert "Left Eye" in st["controls"] and "Right Eye" not in st["controls"]
    assert st["frame_region"] == "Authored left eye"  # no face region: falls back to the first region


def test_final_view_is_the_right_eye_when_declared():
    assert pc.default_state("eye_author", REGIONS, "Authored right eye")["frame_region"] == "Authored right eye"


def test_banner_reports_capability_accurately():
    assert "functional Blink shape keys" in pc.banner_mode_line("eye_author")
    assert "no Blink deformation" in pc.banner_mode_line("eye_mapping3")


@pytest.mark.parametrize("pct", [0, 10, 25, 37.5, 50, 75, 90, 100])
def test_blink_mix_is_exact_at_declared_frames_and_bounded(pct):
    mix = pc.blink_mix(pct)
    assert all(0.0 <= v <= 1.0 for v in mix.values())
    if pct in pc.FRAME_KEYS:
        assert mix[pc.FRAME_KEYS[pct]] == 1.0 and sum(mix.values()) == 1.0
    if pct == 0:
        assert sum(mix.values()) == 0.0


def test_blink_mix_falls_back_to_blink_key_when_helpers_missing():
    assert pc.blink_mix(50, {"Blink"}) == {"Blink": 0.5}


def test_compare_matrix_inverts_the_registration_and_keeps_scale():
    M = np.eye(4)
    M[:3, :3] *= 0.9519
    m = np.array(pc.compare_matrix_blender(M.tolist()))
    assert abs(np.cbrt(abs(np.linalg.det(m[:3, :3]))) - 1 / 0.9519) < 1e-9
    with pytest.raises(ValueError):
        pc.compare_matrix_blender(np.zeros((4, 4)).tolist())


def test_labels_are_permanent_and_distinguish_source_from_candidate():
    assert pc.label_text(True, "pv-1", "c" * 64, "s" * 64).startswith("SOURCE")
    assert pc.label_text(False, "pv-1", "c" * 64, "s" * 64).startswith("CANDIDATE")


def test_viewer_script_wires_the_controls():
    """The Blender script is not runnable on the host; assert it implements the contract."""
    src = (REPO / "blender_scripts/qa/live_preview_view.py").read_text("utf-8")
    for needle in ("_set_compare(False)", "_final_state", "af_blink_pct", "blink_mix", "_draw_label",
                   '"Material", "Clay", "Wireframe"', "Compare Source", "matrix_blender"):
        assert needle in src, needle
    # candidate-only on load: the glb prep hides the source before anything is drawn
    assert re.search(r'mode"\) == "eye_author":\s+_set_compare\(False\)', src)


def test_publisher_binds_registration_matrix_and_right_eye_final_view(tmp_path, monkeypatch):
    from tools import relay_eye_author_preview as pub
    from tests.unit.chronicle.region_glb import NODES_COMPLETE, make_glb
    glb = tmp_path / "x.glb"
    make_glb(glb, NODES_COMPLETE)  # a COMPLETE assembly: the publisher now reads the real GLB inventory
    eye = lambda s: {"pivot": [s * .03, .82, .03], "forward": [0, 0, 1], "up": [0, 1, 0],
                     "opening_centre": [s * .036, .82, .045], "axis": [s * 1.0, 0, 0],
                     "look_limits_deg": {"up": 15, "down": 10, "inward": 20, "outward": 20}}
    (tmp_path / "eye-author-views.json").write_text(json.dumps({"eyes": {"left": eye(1), "right": eye(-1)}}))
    seen = {}
    monkeypatch.setattr(pub.lp, "publish", lambda repo, ident: seen.update(ident=ident) or {"preview_id": "pv-test"})
    if not (pub.REPO / ".local/relay-normal-surface-20261004T020643Z/body-point.json").is_file():
        pytest.skip("registration artefact absent on this host")
    assert pub.main([str(tmp_path), "--glb", "x.glb"]) == 0
    ident = seen["ident"]
    assert ident["mode"] == "eye_author" and ident["final_view"] == "Authored right eye"
    assert len(ident["compare"]["matrix_blender"]) == 4
    assert not any(r["name"].startswith("Source") for r in ident["region"])
    closeups = [r["name"] for r in ident["region"] if r.get("closeup")]
    assert {"Authored left eye - inner canthus", "Authored right eye - outer canthus",
            "Authored right eye - iris and pupil"} <= set(closeups)
