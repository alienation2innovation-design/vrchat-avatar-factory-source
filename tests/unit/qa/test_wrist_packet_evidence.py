"""The wrist review packet may not claim target evidence it never opened.

CONFIRMED DEFECT, 2026-09-24. `tools/af/wrist_review_packet.packet_gates`
answered `matched_close_camera_target_comparison_is_present` from
METADATA: any sheet whose FILE NAME contained "target" produced a
comparison with the bound digest copied from a module constant and three
identical camera labels written by the packet itself. No image was
opened. A target file that did not exist passed.

These five are the false greens, run through the REAL producer.

WRITTEN FIRST. Against 04525dd5, with `_run` calling the producer's
then-signature `packet_gates(sheets, closeup_verdicts)` on these same
on-disk scenarios, all five FAILED their assertions because gate 10
returned PASS -- including for a target file that did not exist
(`pytest tests/unit/qa/test_wrist_packet_evidence.py`: exit 1, 5 failed).
`_run` now hands the producer the claim of PATHS it verifies.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import shutil

import numpy as np
import pytest

from factory.rc1.pngio import read_png, write_png
from tools.af import wrist_review_packet as P

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

TARGET = (REPO_ROOT / "assets" / "reference" / "lord-beeruz"
          / "lord-z-final-target-2026-09-24.png")
BOUND_TARGET_SHA = ("df1d92626aad7b7632c6ae08aee363d217cc171b"
                    "c97a0ff1a83e5c5b8e34f3c1")
GEOMETRY = (REPO_ROOT / "contracts" / "components" / "lord-z"
            / "pre-authoring-geometry.json")

GATE_10 = "matched_close_camera_target_comparison_is_present"
GATE_11 = "a_distant_match_cannot_approve_a_failed_closeup"

#: 900 px square, as the wrist boards render.
RES = 900
LENS_MM = 85.0
SENSOR_MM = 36.0



@pytest.fixture(autouse=True)
def _legacy_leaf_target_contract(monkeypatch):
    """These tests exercise the LEGACY wrist-review machinery against the preserved leaf-era contract (HISTORICAL_ONLY, a negative control).  The current rank-1 target is the Astral Diamond; production code is not weakened."""
    import functools
    from factory.qa import reviewevidence as _RE
    from pathlib import Path
    legacy = Path(__file__).resolve().parents[3] / "contracts/reference/lord-z-final-target-legacy-leaf-2026-09-24.json"
    monkeypatch.setattr(_RE, "bound_target", functools.partial(_RE.bound_target, contract=legacy))

def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _wrist_region(side="Left"):
    """The wrist centre in the CANDIDATE frame and its bound radius,
    read from the reference-derived contract, never restated here."""
    doc = json.loads(GEOMETRY.read_text(encoding="utf-8"))
    loop = doc["interfaces"]["wrist-%s" % side.lower()]["loop"]
    off = doc["interfaces"]["frame"]["candidate_to_master_offset_m"]
    centre = [float(c) + float(o) for c, o in zip(loop["centroid_m"], off)]
    return np.asarray(centre), float(loop["radius_max_m"])


def _euler_from_basis(right, up, back):
    """XYZ euler (Blender default) whose matrix has these columns."""
    r = np.column_stack([right, up, back])
    ry = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    rx = math.atan2(r[2, 1], r[2, 2])
    rz = math.atan2(r[1, 0], r[0, 0])
    return [rx, ry, rz]


def _camera(aim, eye_dir, frame_width_m):
    """A Blender-convention perspective camera framing `frame_width_m`
    across at `aim`, exactly as `render_common.place_camera` does."""
    eye = np.asarray(eye_dir, dtype=float)
    eye /= np.linalg.norm(eye)
    distance = frame_width_m * LENS_MM / SENSOR_MM
    location = np.asarray(aim) + eye * distance
    forward = -eye
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    euler = _euler_from_basis(right, up, -forward)
    return {
        "location": [round(float(v), 9) for v in location],
        "rotation_euler": [round(float(v), 9) for v in euler],
        "direction": [round(float(v), 9) for v in forward],
        "target": [round(float(v), 9) for v in aim],
        "projection": "PERSP",
        "lens_mm": LENS_MM,
        "sensor_width_mm": SENSOR_MM,
        "sensor_fit": "AUTO",
        "resolution": [RES, RES],
        "shading": "textured",
    }


def _render(path, disc_fraction, *, seed=7):
    """A synthetic board: grey background and a shaded disc of the given
    DIAMETER fraction at the frame centre. Textured so it has form."""
    rng = np.random.default_rng(seed)
    img = np.full((RES, RES, 3), 63, dtype=np.uint8)
    yy, xx = np.mgrid[0:RES, 0:RES]
    r = 0.5 * disc_fraction * RES
    inside = (xx - RES / 2) ** 2 + (yy - RES / 2) ** 2 <= r * r
    shade = (80 + 150 * (xx / RES)).astype(np.uint8)
    img[inside] = np.stack([shade, shade // 2, 200 - shade // 3],
                           axis=-1)[inside]
    img[inside] = np.clip(img[inside].astype(int)
                          + rng.integers(-6, 6, img[inside].shape), 0, 255)
    write_png(path, img)
    return path


class Scenario:
    """Real files on disk: a candidate .blend, a close-up render of it,
    the render receipt that binds them, and a copy of the bound target."""

    def __init__(self, root, *, side="Left", frame_width_m=0.24,
                 disc_fraction=0.42, blend_bytes=b"CANDIDATE-A" * 64,
                 receipt_candidate_sha=None, target_bytes=None,
                 target_exists=True):
        self.root = pathlib.Path(root)
        self.side = side
        self.blend = self.root / "stage" / "candidate.blend"
        self.blend.parent.mkdir(parents=True, exist_ok=True)
        self.blend.write_bytes(blend_bytes)
        self.candidate_sha256 = _sha(self.blend)
        aim, _ = _wrist_region(side)
        view = "wrist-%s-dorsal" % side
        cam = _camera(aim, (0.0, -0.55, 0.84), frame_width_m)
        boards = self.root / "stage" / "boards"
        self.image = _render(boards / ("corrected-%s-textured.png" % view),
                             disc_fraction)
        self.receipt = self.root / "stage" / "receipt.json"
        receipt = {
            "schema": "af-render-receipt/1",
            "candidate": {"path": str(self.blend),
                          "sha256": (receipt_candidate_sha
                                     or self.candidate_sha256)},
            "images": {self.image.name: {"sha256": _sha(self.image),
                                         "camera": cam,
                                         "view": view}},
        }
        self.receipt.write_text(json.dumps(receipt, indent=1),
                                encoding="utf-8")
        self.target = self.root / "target" / TARGET.name
        if target_exists:
            self.target.parent.mkdir(parents=True, exist_ok=True)
            if target_bytes is None:
                shutil.copyfile(TARGET, self.target)
            else:
                self.target.write_bytes(target_bytes)
        self.region = "wrist-%s" % side
        # the sheet the OLD producer composed; only its name was read
        self.sheet = self.root / "packet" / "target-beside-corrected-front.png"

    def claim(self, **over):
        claim = {
            "schema": "af-review-evidence/1",
            "target_image": str(self.target),
            "target_presentation": "REFERENCE_ONLY_APPEARANCE_AUTHORITY",
            "candidate_sha256": self.candidate_sha256,
            "candidate_blend": str(self.blend),
            "candidate_image": str(self.image),
            "candidate_receipt": str(self.receipt),
            "region": self.region,
        }
        claim.update(over)
        return claim

    def verdict(self, verdict="PASS", **over):
        evidence = {"candidate_blend": str(self.blend),
                    "candidate_image": str(self.image),
                    "candidate_receipt": str(self.receipt),
                    "candidate_sha256": self.candidate_sha256}
        evidence.update(over)
        return {"region": self.region, "verdict": verdict,
                "evidence": evidence}


def _run(scenario, claim=None, verdicts=()):
    """Through the REAL producer, exactly as `main()` calls it."""
    return P.packet_gates(claim, list(verdicts))


# ---------------------------------------------------------------------
# the five false greens
# ---------------------------------------------------------------------

@pytest.mark.record_not_live
def test_nonexistent_target_image_refuses(tmp_path):
    s = Scenario(tmp_path, target_exists=False)
    assert not s.target.exists()
    r = _run(s, s.claim())[GATE_10]
    assert r["status"] == "FAIL", r
    assert any("does not exist" in x for x in r["measured"]["refusals"])


@pytest.mark.record_not_live
def test_changed_target_bytes_refuse(tmp_path):
    """A perfectly decodable image, one pixel different, same name."""
    pixels = read_png(TARGET).copy()
    pixels[0, 0] = 255 - pixels[0, 0]
    changed = tmp_path / "changed.png"
    write_png(changed, pixels)
    s = Scenario(tmp_path, target_bytes=changed.read_bytes())
    assert _sha(s.target) != BOUND_TARGET_SHA
    r = _run(s, s.claim())[GATE_10]
    assert r["status"] == "FAIL", r
    assert r["measured"]["target"]["sha256"] == _sha(s.target)
    assert r["measured"]["target"]["width"] == 900     # it WAS opened
    assert any("not the bound rank-1 target" in x
               for x in r["measured"]["refusals"])


@pytest.mark.record_not_live
def test_wrong_candidate_render_refuses(tmp_path):
    """The render's receipt names candidate B; the packet reviews A."""
    other = hashlib.sha256(b"CANDIDATE-B").hexdigest()
    s = Scenario(tmp_path, receipt_candidate_sha=other)
    r = _run(s, s.claim())[GATE_10]
    assert r["status"] == "FAIL", r
    assert any("DIFFERENT candidate" in x for x in r["measured"]["refusals"])
    # and a close-up verdict on that render cannot carry a PASS either
    g11 = _run(s, s.claim(), [s.verdict("PASS")])[GATE_11]
    assert g11["status"] == "FAIL", g11


@pytest.mark.record_not_live
def test_distant_only_wrist_image_refuses(tmp_path):
    """A full-character framing (1.95 m across) with the wrist in it."""
    s = Scenario(tmp_path, frame_width_m=1.95, disc_fraction=0.05)
    r = _run(s, s.claim(), [s.verdict("PASS")])
    assert r[GATE_10]["status"] == "FAIL", r[GATE_10]
    assert any("DISTANT view" in x
               for x in r[GATE_10]["measured"]["refusals"])
    assert r[GATE_10]["measured"]["candidate"]["coverage"][
        "frame_fraction"] < 0.25
    assert r[GATE_11]["status"] == "FAIL", r[GATE_11]


@pytest.mark.record_not_live
def test_fabricated_equal_camera_labels_do_not_prove_matching(tmp_path):
    """Three identical labels, written by whoever wrote the packet.

    The final target is ONE GENERATED IMAGE. It has no camera, so a
    target camera id is fabricated by construction, and equal labels
    are text, not a measurement.
    """
    s = Scenario(tmp_path, target_exists=False)
    labels = {"camera_id": "full-front-85mm",
              "candidate_camera_id": "full-front-85mm",
              "target_camera_id": "full-front-85mm",
              "target_sha256": BOUND_TARGET_SHA,
              "candidate_view": "corrected-full-front-textured.png",
              "target_view": TARGET.name,
              "region": "whole-character-front"}
    r = _run(s, labels)[GATE_10]
    assert r["status"] == "FAIL", r
    assert "target_image" in r["measured"]["missing"]
    # the SAME labels beside otherwise complete, real evidence still
    # refuse: a camera for the generated target is fabricated
    real = Scenario(tmp_path / "real")
    over = dict(labels, region="wrist-Left")
    r = _run(real, real.claim(**over))[GATE_10]
    assert r["status"] == "FAIL", r
    assert r["measured"]["missing"] == []
    assert any("ONE GENERATED IMAGE" in x for x in r["measured"]["refusals"])


# ---------------------------------------------------------------------
# the positive control, and the refusals it must not hide
# ---------------------------------------------------------------------

def test_positive_control__opened_bound_closeup_passes(tmp_path):
    """Without this, five refusals would look the same from a gate that
    refuses everything."""
    s = Scenario(tmp_path)
    r = _run(s, s.claim(), [s.verdict("PASS")])
    g10, g11 = r[GATE_10], r[GATE_11]
    assert g10["status"] == "PASS", g10["measured"]["refusals"]
    m = g10["measured"]
    assert m["target"]["sha256"] == BOUND_TARGET_SHA
    assert m["target"]["presentation"] == \
        "REFERENCE_ONLY_APPEARANCE_AUTHORITY"
    assert (m["target"]["width"], m["target"]["height"]) == (900, 900)
    assert m["candidate"]["candidate_blend"]["sha256"] == s.candidate_sha256
    assert m["candidate"]["candidate_image"]["sha256"] == _sha(s.image)
    assert m["candidate"]["coverage"]["frame_fraction"] >= 0.25
    assert m["candidate"]["coverage"]["region_subject_fraction"] >= 0.25
    assert g11["status"] == "PASS", g11


def test_right_wrist_positive_control(tmp_path):
    s = Scenario(tmp_path, side="Right")
    r = _run(s, s.claim(), [s.verdict("PASS")])
    assert r[GATE_10]["status"] == "PASS", r[GATE_10]["measured"]["refusals"]
    assert r[GATE_11]["status"] == "PASS"


def test_a_failed_closeup_still_fails_with_bound_evidence(tmp_path):
    s = Scenario(tmp_path)
    r = _run(s, s.claim(), [s.verdict("PASS"), s.verdict("FAIL")])
    assert r[GATE_11]["status"] == "FAIL"


def test_an_unbound_pass_verdict_is_unmeasured_not_pass(tmp_path):
    s = Scenario(tmp_path)
    r = _run(s, s.claim(), [{"region": "wrist-Left", "verdict": "PASS"}])
    assert r[GATE_11]["status"] == "UNMEASURED"


def test_a_render_whose_bytes_changed_after_its_receipt_refuses(tmp_path):
    s = Scenario(tmp_path)
    _render(s.image, 0.42, seed=99)          # same scene, other bytes
    r = _run(s, s.claim())[GATE_10]
    assert r["status"] == "FAIL"
    assert any("not the bytes the receipt rendered" in x
               for x in r["measured"]["refusals"])


def test_a_legacy_receipt_without_image_hash_or_lens_refuses(tmp_path):
    """The wrist-corrected stage's receipt shape as of 04525dd5: the
    candidate sha256 is there, the image bytes and the lens are not
    (the lens is written under `ortho_scale`)."""
    s = Scenario(tmp_path)
    doc = json.loads(s.receipt.read_text(encoding="utf-8"))
    cam = doc["images"][s.image.name]["camera"]
    legacy = {k: cam[k] for k in ("location", "rotation_euler", "direction",
                                  "target", "resolution", "shading")}
    legacy.update(framing="full", ortho_scale=85.0)
    s.receipt.write_text(json.dumps({
        "schema": "af-lord-z-wrist-corrected-receipt/1",
        "ledger": {"candidate": {"sha256": s.candidate_sha256},
                   "boards": {"rows": {s.image.name: legacy}}}}),
        encoding="utf-8")
    r = _run(s, s.claim())[GATE_10]
    assert r["status"] == "FAIL"
    text = " ".join(r["measured"]["refusals"])
    assert "records no sha256 of the image bytes" in text
    assert "lens_mm" in text


def test_a_blank_closeup_refuses(tmp_path):
    s = Scenario(tmp_path, disc_fraction=0.0)
    r = _run(s, s.claim())[GATE_10]
    assert r["status"] == "FAIL"


def test_an_unbound_region_name_refuses(tmp_path):
    s = Scenario(tmp_path)
    r = _run(s, s.claim(region="whole-character-front"))[GATE_10]
    assert r["status"] == "FAIL"
    assert any("no bound centre" in x for x in r["measured"]["refusals"])


def test_the_packet_cli_does_not_pass_a_missing_target(tmp_path):
    """The CLI entrypoint end to end: it writes the packet, and a target
    path that does not exist is not PASS."""
    s = Scenario(tmp_path)
    doc = {"schema": "af-lord-z-wrist-corrected-receipt/1",
           "ledger": {"candidate": {"sha256": s.candidate_sha256},
                      "boards": {"rows": {}}}}
    s.receipt.write_text(json.dumps(doc), encoding="utf-8")
    out = tmp_path / "packet"
    code = P.main(["--corrected", str(tmp_path / "stage"),
                   "--out", str(out), "--target",
                   str(tmp_path / "missing-target.png")])
    assert code == 0
    packet = json.loads((out / "packet.json").read_text(encoding="utf-8"))
    assert packet["packet_gates"][GATE_10]["status"] == "FAIL"
    assert packet["comparison_claim"]["target_presentation"] == \
        "REFERENCE_ONLY_APPEARANCE_AUTHORITY"
    assert packet["comparison_claim"]["region"] == "wrist-Left"
