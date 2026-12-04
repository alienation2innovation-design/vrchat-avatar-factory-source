"""LB-1B1 — the body-proportion morphology engine, end to end.

Pure-math (host) coverage:
  * the COMPLETE deterministic interaction matrix (singles at both
    bounds + risk groups + the 18-field stress vector + the
    generalized QA presentation vectors), every vector through the
    full gate set INCLUDING weight regeneration;
  * the envelope-discovery instrument replayed ladder-only (the full
    weighted record with beyond-envelope probes is generated into
    the review pack by `body_envelopes.main`).

Blender coverage (marked `blender`; skipped only when the pinned
executable is absent — never faked):
  * the frozen 77-pose deformation matrix (qa_deform --lite --base)
    on the three worst relevant derived bodies: the masculine QA
    compound, the 18-field stress vector, and the stature-max
    compound — zero FAIL under the frozen thresholds;
  * the LB-1B1 review-pack render run (qa_body_morphology.py);
  * canonical production data byte-verified untouched throughout.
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
    body_envelopes,
    body_landmarks,
    body_morphology,
    weights3,
)

QA_DEFORM = BLENDER_SCRIPTS / "authoring" / "qa_deform.py"
QA_PACK = BLENDER_SCRIPTS / "authoring" / "qa_body_morphology.py"
PRODUCTION_BASE = BLENDER_SCRIPTS / "builder" / "v2" / "data" / "production_base"
PACK_DIR = REPO_ROOT / "builds" / "_review" / "lb1b1-proportions"

CANONICAL_FILES = (
    "base_body.json", "symmetry_map.json", "landmarks.json",
    "provenance.json", "weights.json", "weight_overrides.json",
    "weight_provenance.json", "calibration.json",
    "body_landmarks.json", "face_landmarks.json",
)

# The Blender-validated worst relevant vectors. "stress" is the
# full 26-field stress vector since LB-1C; "athletic" adds the
# masc frame + masses presentation.
BLENDER_VECTORS = {
    "masculine": "qa_masculine_frame",
    "athletic": "qa_masculine_athletic",
    "stress": None,
    "stature-max": None,
}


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


# ---------------------------------------------------------------------------
# The complete pure-math interaction matrix (weights included)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def full_sweep(canon):
    return body_morphology.run_sweep(
        canon["base"], canon["lm"], canon["doc"], canon["sym"],
        ctx=canon["ctx"], with_weights=True)


def test_sweep_covers_the_required_matrix(full_sweep):
    names = set(full_sweep)
    # singles at both bounds
    for f in body_morphology.PARAM_ORDER:
        assert {f + "_neg", f + "_pos"} <= names
    # the approved core interaction groups
    for g in ("grp_v_taper", "grp_narrow_pelvis", "grp_barrel",
              "grp_long_torso", "grp_short_torso", "grp_long_arms",
              "grp_long_legs", "grp_long_thigh_shin",
              "grp_big_hands_feet", "grp_small_hands_feet",
              "grp_long_thick_neck", "grp_chest_resorb_wide_cage",
              "grp_chest_resorb_proj", "grp_chest_resorb_shoulders",
              "grp_chest_resorb_waist", "grp_masculine_compound",
              "grp_feminine_compound", "grp_androgynous_compound",
              "grp_stature_max", "grp_stature_min", "stress"):
        assert g in names
    # the LB-1C mass groups + the muscularity macro vectors
    for g in ("grp_mass_pos", "grp_mass_neg",
              "grp_pec_on_resorbed_chest",
              "grp_thigh_mass_narrow_hips",
              "grp_limb_mass_long_limbs",
              "grp_lean_definition_narrow_waist", "grp_soft_round",
              "grp_muscularity_max", "grp_muscularity_min"):
        assert g in names
    # the generalized QA presentation vectors
    for q in body_morphology.QA_VECTORS:
        assert q in names
    assert len(names) >= 93


def test_every_matrix_vector_passes_the_full_battery(full_sweep):
    bad = {n: e["failed"] for n, e in full_sweep.items()
           if not e["ok"]}
    assert bad == {}


def test_neutral_is_byte_identical(full_sweep):
    assert full_sweep["neutral"]["byte_identical_to_canonical"]


def test_qa_bodies_are_structurally_distinct(full_sweep):
    d = {n: full_sweep[n]["descriptors"] for n in
         ("qa_source", "qa_masculine_frame", "qa_feminine_frame",
          "qa_androgynous_frame")}
    c = {n: full_sweep[n]["chest"] for n in d}
    # shoulder/hip ordering: fem < source < andro < masc
    assert (d["qa_feminine_frame"]["shoulder/hip"]
            < d["qa_source"]["shoulder/hip"]
            < d["qa_androgynous_frame"]["shoulder/hip"]
            < d["qa_masculine_frame"]["shoulder/hip"])
    assert d["qa_masculine_frame"]["shoulder/hip"] >= 1.40
    assert d["qa_feminine_frame"]["shoulder/hip"] <= 1.28
    # chest reads: masc flat, fem fuller than source, andro between
    assert c["qa_masculine_frame"]["breast_projection_core_m"] < 0.010
    assert (c["qa_feminine_frame"]["breast_projection_core_m"]
            > c["qa_source"]["breast_projection_core_m"])
    assert (0.010
            < c["qa_androgynous_frame"]["breast_projection_core_m"]
            < c["qa_source"]["breast_projection_core_m"])


def test_masculine_structural_direction_for_beeruz(full_sweep):
    m = full_sweep["qa_masculine_frame"]["measurements"]
    src = full_sweep["qa_source"]["measurements"]
    assert m["torso"]["hip_width_m"] < src["torso"]["hip_width_m"] - 0.03
    assert (m["torso"]["shoulder_surface_width_m"]
            > src["torso"]["shoulder_surface_width_m"] + 0.02)
    assert m["torso"]["waist_width_m"] < src["torso"]["waist_width_m"]
    assert (m["legs"]["full_leg_length_m"]
            > src["legs"]["full_leg_length_m"] + 0.02)
    assert (m["global"]["standing_height_m"]
            > src["global"]["standing_height_m"])


# ---------------------------------------------------------------------------
# Envelope discovery (ladder replay; full record in the review pack)
# ---------------------------------------------------------------------------


def test_envelope_ladders_production_green_ladder_replay(canon):
    # ladder-only replay without weight regeneration (the weighted
    # record incl. beyond-envelope probes is the review-pack file)
    rec = body_envelopes.discover(with_weights=False)
    assert rec["all_production_green"]
    for field, frec in rec["fields"].items():
        for d, info in frec["directions"].items():
            # any observed cliff sits BEYOND the production envelope
            if info["first_cliff_mult"] is not None:
                assert info["first_cliff_mult"] > 1.0, (field, d)


def test_review_pack_discovery_record_when_present():
    # The LB-1B1 pack is the GATE-LB-BODY-STRUCTURE-approved
    # evidence: an 18-field-era record (the current-engine 26-field
    # record lives in the LB-1C pack and has its own test).
    path = PACK_DIR / "envelope-discovery.json"
    if not path.exists():
        pytest.skip("review-pack discovery record not generated "
                    "in this checkout (builds/ is untracked)")
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["all_production_green"]
    assert set(rec["fields"]) <= set(body_morphology.PARAM_ORDER)
    assert set(body_morphology.STRUCTURAL_FIELDS) <= set(
        rec["fields"])


# ---------------------------------------------------------------------------
# Blender: the 77-pose matrix on the worst relevant derived bodies
# ---------------------------------------------------------------------------


def _derived_dir(canon, tmp_path_factory, name, params):
    body, report = body_morphology.morph(
        canon["base"], canon["lm"], canon["doc"], canon["sym"],
        params, ctx=canon["ctx"])
    overrides = weights3.load_overrides()
    gen = weights3.generate(body, canon["lm"], canon["sym"],
                            overrides)
    out = tmp_path_factory.mktemp(f"lb1b1-{name}")
    body_morphology.write_derived_base_dir(
        out, body, canon["lm"], canon["sym"], gen, report)
    return out


def _run_matrix(exe, base_dir, out_dir):
    return subprocess.run(
        [str(exe), "--background", "--factory-startup",
         "--python", str(QA_DEFORM), "--",
         "--base", str(base_dir), "--out", str(out_dir), "--lite"],
        capture_output=True, text=True, timeout=3600)


def _vector_params(name):
    if name == "masculine":
        return dict(body_morphology.QA_VECTORS["qa_masculine_frame"])
    if name == "athletic":
        return dict(
            body_morphology.QA_VECTORS["qa_masculine_athletic"])
    if name == "stress":
        return dict(body_morphology.STRESS_VECTOR)
    if name == "stature-max":
        return {f: 1.0 for f in body_morphology.STATURE_FIELDS}
    raise AssertionError(name)


@pytest.fixture(scope="module", params=sorted(BLENDER_VECTORS))
def matrix_result(request, canon, tmp_path_factory):
    pytest.importorskip("factory")
    exe = locate_blender(REPO_ROOT / "config" / "factory.toml").exe
    name = request.param
    base_dir = _derived_dir(canon, tmp_path_factory, name,
                            _vector_params(name))
    out_dir = tmp_path_factory.mktemp(f"lb1b1-deform-{name}")
    result = _run_matrix(exe, base_dir, out_dir)
    return name, out_dir, result


pytestmark_blender = pytest.mark.blender


@pytest.mark.blender
def test_full_pose_matrix_zero_fail_on_derived_body(matrix_result,
                                                    frozen):
    name, out_dir, result = matrix_result
    assert result.returncode == 0, (
        name + ": " + result.stdout[-3000:] + result.stderr[-3000:])
    summary = json.loads((out_dir / "deform-summary.json")
                         .read_text(encoding="utf-8"))
    assert summary["pose_count"] == 77, name
    assert summary["overall_counts"]["FAIL"] == 0, name
    failed = sorted(p["name"] for p in summary["poses"]
                    if p["classification"]["overall"] == "FAIL")
    assert failed == [], (name, failed)
    assert summary["blender"]["version"].startswith("4.5.12")
    assert summary["skeleton_fit_revision"]["stale"] is False
    assert (summary["worst_blender_vs_reference_m"]
            <= summary["blender_match_tolerance_m"])
    # canonical untouched by the run
    for fname, data in frozen.items():
        assert (PRODUCTION_BASE / fname).read_bytes() == data, fname


# ---------------------------------------------------------------------------
# Blender: the LB-1B1 review pack renders
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pack_run():
    exe = locate_blender(REPO_ROOT / "config" / "factory.toml").exe
    result = subprocess.run(
        [str(exe), "--background", "--factory-startup",
         "--python", str(QA_PACK)],
        capture_output=True, text=True, timeout=3600)
    return result


@pytest.mark.blender
def test_review_pack_renders(pack_run, frozen):
    assert pack_run.returncode == 0, (
        pack_run.stdout[-3000:] + pack_run.stderr[-3000:])
    manifest = json.loads(
        (PACK_DIR / "render-manifest.json").read_text(encoding="utf-8"))
    assert manifest["image_count"] >= 40
    assert manifest["blender"].startswith("4.5.12")
    for image in manifest["images"]:
        assert (PACK_DIR / image).exists(), image
    for fname, data in frozen.items():
        assert (PRODUCTION_BASE / fname).read_bytes() == data, fname
