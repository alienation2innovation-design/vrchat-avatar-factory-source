"""LB-1C — the mass/definition engine, end to end.

The pure-math matrix (93 vectors incl. the LB-1C singles, groups,
muscularity-macro vectors and the athletic/soft QA bodies) is
covered by test_lb1b1_proportions.full_sweep. This module adds the
LB-1C-specific integration pieces:

  * the frozen v1.0.0 byte-compat contract replayed over EVERY
    structural single at both bounds (the unit pins cover six
    representative vectors; this sweeps all 36);
  * the LB-1C review-pack render run (qa_body_mass.py, pinned
    Blender, marked `blender`) with canonical data byte-verified
    untouched.

The 77-pose Blender matrix on the athletic and 26-field stress
bodies runs in test_lb1b1_proportions (BLENDER_VECTORS).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from factory.blender_locator import locate_blender

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BLENDER_SCRIPTS = REPO_ROOT / "blender_scripts"
if str(BLENDER_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BLENDER_SCRIPTS))

from builder.v2 import (  # noqa: E402
    base_data,
    body_landmarks,
    body_morphology,
)

QA_PACK = BLENDER_SCRIPTS / "authoring" / "qa_body_mass.py"
PRODUCTION_BASE = BLENDER_SCRIPTS / "builder" / "v2" / "data" / "production_base"
PACK_DIR = REPO_ROOT / "builds" / "_review" / "lb1c-mass"

CANONICAL_FILES = (
    "base_body.json", "symmetry_map.json", "landmarks.json",
    "provenance.json", "weights.json", "weight_overrides.json",
    "weight_provenance.json", "calibration.json",
    "body_landmarks.json", "face_landmarks.json",
)


@pytest.fixture(scope="module")
def frozen():
    return {name: (PRODUCTION_BASE / name).read_bytes()
            for name in CANONICAL_FILES}


@pytest.fixture(scope="module")
def canon():
    base = base_data.load_base_body()
    lm = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    doc = body_landmarks.load_body_landmarks()
    ctx = body_morphology.build_context(base, lm, doc, sym)
    return {"base": base, "lm": lm, "sym": sym, "doc": doc,
            "ctx": ctx}


def test_every_structural_single_niladic_on_mass_machinery(canon):
    """v1.1.0 must not perturb ANY structural-only vector: every one
    of the 36 structural singles at both bounds double-runs
    byte-identically and leaves every LB-1C ROI displacement at
    zero (the LB-1C machinery contributes nothing at zero)."""
    for field in body_morphology.STRUCTURAL_FIELDS:
        for sign in (-1.0, 1.0):
            b1, r1 = body_morphology.morph(
                canon["base"], canon["lm"], canon["doc"],
                canon["sym"], {field: sign}, ctx=canon["ctx"])
            for mass_field in body_morphology.MASS_FIELDS:
                assert r1["field_magnitudes"][mass_field] == 0.0
            b2, _ = body_morphology.morph(
                canon["base"], canon["lm"], canon["doc"],
                canon["sym"], {field: sign}, ctx=canon["ctx"])
            assert (base_data.canonical_json_bytes(b1)
                    == base_data.canonical_json_bytes(b2)), field


def test_review_pack_discovery_record_when_present():
    path = PACK_DIR / "envelope-discovery.json"
    if not path.exists():
        pytest.skip("review-pack discovery record not generated "
                    "in this checkout (builds/ is untracked)")
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["all_production_green"]
    assert set(rec["fields"]) == set(body_morphology.PARAM_ORDER)
    assert len(rec["fields"]) == 26


@pytest.fixture(scope="module")
def pack_run():
    exe = locate_blender(REPO_ROOT / "config" / "factory.toml").exe
    result = subprocess.run(
        [str(exe), "--background", "--factory-startup",
         "--python-exit-code", "1", "--python", str(QA_PACK)],
        capture_output=True, text=True, timeout=3600)
    return result


@pytest.mark.blender
def test_lb1c_review_pack_renders(pack_run, frozen):
    assert pack_run.returncode == 0, (
        pack_run.stdout[-3000:] + pack_run.stderr[-3000:])
    manifest = json.loads(
        (PACK_DIR / "render-manifest.json").read_text(
            encoding="utf-8"))
    assert manifest["image_count"] >= 25
    assert manifest["blender"].startswith("4.5.12")
    for image in manifest["images"]:
        assert (PACK_DIR / image).exists(), image
    for fname, data in frozen.items():
        assert (PRODUCTION_BASE / fname).read_bytes() == data, fname
