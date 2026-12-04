"""A render-diagnostic receipt is a source of camera specs only when it is
attested, made on THIS candidate against THIS target under V2 at +1.5 EV,
and carries the approved jewellery close-up. Forged, stale and off-profile
receipts refuse."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.qa import camerareceipt as CR

CAND = "c" * 64; TARGET = "5" * 64; OBJ = "af_pendant_interactive"


def _camera(exposure=1.5):
    return {"location": [0, -4.18, 0], "rotation_euler": [1.5708, 0, 0], "target": [0, 0, 0], "direction": [0, 1, 0],
            "framing": "full", "shading": "textured", "ortho_scale": 50.0, "resolution": [900, 900],
            "colour_management": {"exposure": exposure, "view_transform": "Khronos PBR Neutral"}}


def _receipt(**over):
    jew = {"bones": ["UpperChest", "Chest"], "focal_mm": 85.0, "reach": 3.4, "position_m": [0, -0.77, 0.5], "look_at_m": [0, -0.1, 0.43]}
    doc = {"schema": CR.RECEIPT_SCHEMA, "action": "render-diagnostic", "instrument": "whole_character_render", "instrument_version": "2",
           "operation_id": "diag-1",
           "manifest": {"kind": "diagnostic", "candidate_sha256": CAND, "approved_visual_authority": {"sha256": TARGET},
                        "lighting": {"setup": CR.PROFILE, "profile": CR.PROFILE, "exposure_ev": 1.5},
                        "subject_selection": {"candidate": {"allow_list": [OBJ]}},
                        "rows": [{"camera_id": "front", "treatment": "textured",
                                  "subjects": {"candidate": {"camera": _camera()}, "meshy-target": {"camera": _camera()}}}],
                        "diagnostic_only_views": {"canonical": False, "specs": {"jewellery": jew},
                                                  "rows": [{"camera_id": "jewellery", "treatment": "textured",
                                                            "subjects": {"candidate": {"camera": _camera()}, "meshy-target": {"camera": _camera()}}}]}}}
    for k, v in over.items():
        cur = doc
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur[p]
        cur[parts[-1]] = v
    return doc


def _write(tmp_path: Path, doc: dict, *, attest=True, attestation="PASS") -> Path:
    r = tmp_path / "receipt.json"
    data = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8"); r.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    (tmp_path / "receipt.json.launch.json").write_text(json.dumps({"schema": CR.LAUNCH_SCHEMA, "receipt_sha256": sha if attest else "0" * 64,
                                                                    "attestation": attestation}), encoding="utf-8")
    return r


def _ok(path):
    return CR.validate_diagnostic_receipt(path, candidate_sha256=CAND, target_sha256=TARGET, candidate_object=OBJ)


def test_a_valid_attested_v2_receipt_yields_the_jewellery_spec(tmp_path):
    got = _ok(_write(tmp_path, _receipt()))
    assert got["specs"]["jewellery"]["focal_mm"] == 85.0 and got["operation_id"] == "diag-1"


def test_a_receipt_edited_after_its_launch_record_is_forged(tmp_path):
    r = _write(tmp_path, _receipt())
    r.write_bytes(r.read_bytes().replace(b'"diag-1"', b'"diag-2"'))
    with pytest.raises(CR.CameraReceiptError, match="launch record"):
        _ok(r)


def test_an_unattested_or_failed_launch_refuses(tmp_path):
    with pytest.raises(CR.CameraReceiptError):
        _ok(_write(tmp_path, _receipt(), attest=False))
    with pytest.raises(CR.CameraReceiptError, match="attestation"):
        _ok(_write(tmp_path, _receipt(), attestation="FAIL"))


def test_a_stale_receipt_made_on_another_candidate_refuses(tmp_path):
    with pytest.raises(CR.CameraReceiptError, match="STALE"):
        _ok(_write(tmp_path, _receipt(**{"manifest.candidate_sha256": "e" * 64})))


@pytest.mark.parametrize("over,needle", [
    ({"manifest.lighting.profile": "BRIGHT_VIVID_REVIEW"}, "BRIGHT_VIVID_REVIEW_V2"),
    ({"manifest.lighting.exposure_ev": 0.0}, "exposure_ev"),
    ({"manifest.kind": "checkpoint"}, "diagnostic"),
    ({"action": "render-checkpoint"}, "action"),
    ({"instrument_version": "1"}, "instrument"),
    ({"manifest.approved_visual_authority.sha256": "9" * 64}, "authority"),
    ({"manifest.subject_selection.candidate.allow_list": ["af_candidate"]}, "allow-list"),
    ({"manifest.diagnostic_only_views.specs.jewellery.reach": 2.0}, "approved close-up"),
    ({"manifest.diagnostic_only_views.specs.jewellery.bones": ["Hips"]}, "approved close-up"),
    ({"manifest.diagnostic_only_views.specs": {}}, "no diagnostic-only spec"),
])
def test_off_profile_or_altered_receipts_refuse(tmp_path, over, needle):
    with pytest.raises(CR.CameraReceiptError) as err:
        _ok(_write(tmp_path, _receipt(**over)))
    assert needle in str(err.value)


def test_a_single_row_rendered_at_the_wrong_exposure_refuses(tmp_path):
    doc = _receipt()
    doc["manifest"]["rows"][0]["subjects"]["candidate"]["camera"] = _camera(exposure=0.0)
    with pytest.raises(CR.CameraReceiptError, match="exposure 0.0"):
        _ok(_write(tmp_path, doc))
