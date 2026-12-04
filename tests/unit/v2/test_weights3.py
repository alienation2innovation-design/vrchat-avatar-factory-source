"""S2 slice 1 — deterministic production weighting + provenance.

Proves the full weighting contract on the frozen S1 canonical body:
coverage, exact-decimal normalization, <= 4 influences, frozen-bone
vocabulary, exact bilateral symmetry under the frozen map with .L/.R
swapping, centerline balance, no cross-limb / cross-finger bleed,
byte-identical regeneration (double-run AND committed-artifact
identity), provenance completeness with a working --explain path, and
the reviewed-override contract (deterministic, mirror-safe, refusing
unjustified one-sided or malformed data).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from builder.v2 import base_data, symmetry, weights3
from builder.v2.skeleton2 import BONE_NAMES_V2, FINGERS

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
PROPOSE = REPO_ROOT / "blender_scripts" / "authoring" / "propose_weights.py"


@pytest.fixture(scope="module")
def canon():
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    return base, landmarks, sym


@pytest.fixture(scope="module")
def overrides():
    return weights3.load_overrides()


@pytest.fixture(scope="module")
def generated(canon, overrides):
    base, landmarks, sym = canon
    return weights3.generate(base, landmarks, sym, overrides)


@pytest.fixture(scope="module")
def committed():
    weights_doc = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text(encoding="utf-8")
    )
    provenance_doc = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weight_provenance.json").read_text(
            encoding="utf-8"
        )
    )
    return weights_doc, provenance_doc


def _empty_overrides(entries=()):
    return {
        "schema_version": weights3.OVERRIDES_SCHEMA_VERSION,
        "asset": "production-base-body weight overrides",
        "skeleton": weights3.SKELETON_NAME,
        "entries": list(entries),
    }


def _entry(**kw):
    entry = {
        "id": "test-entry",
        "status": "reviewed",
        "reviewed_date": "2026-08-25",
        "reason": "unit-test correction",
        "authored_by": "unit-test",
        "discovered_by": "test-round:1",
        "symmetry": "mirror",
        "selector": {"type": "landmark_set", "set": "shoulder.L"},
        "operation": {"type": "blend_toward_bone", "bone": "Shoulder.L", "factor": 0.2},
    }
    entry.update(kw)
    return entry


# ---- weight contract battery ----------------------------------------

def test_contract_battery_all_pass(canon, generated):
    base, _, sym = canon
    checks = weights3.validate_weights(base, sym, generated["weights_doc"])
    assert [c["name"] for c in checks if not c["ok"]] == []


def test_every_canonical_vertex_is_weighted(canon, generated):
    base, _, _ = canon
    weights = generated["weights_doc"]["weights"]
    assert len(weights) == len(base["verts"]) == base_data.EXPECTED_VERTS
    assert all(w for w in weights)


def test_weights_sum_to_one_exactly_in_micro_units(generated):
    for w in generated["weights_doc"]["weights"]:
        assert sum(round(x * weights3.MICRO_UNITS) for x in w.values()) \
            == weights3.MICRO_UNITS
        assert abs(sum(w.values()) - 1.0) <= 1e-6


def test_no_negative_weights_and_no_unknown_bones(generated):
    known = set(BONE_NAMES_V2)
    for w in generated["weights_doc"]["weights"]:
        assert all(x > 0.0 for x in w.values())
        assert set(w) <= known


def test_max_four_influences(generated):
    assert max(len(w) for w in generated["weights_doc"]["weights"]) \
        <= weights3.MAX_INFLUENCES


def test_exact_symmetry_under_frozen_map(canon, generated):
    _, _, sym = canon
    weights = generated["weights_doc"]["weights"]
    for v, p in enumerate(sym["partner"]):
        mirrored = {weights3.mirror_bone(n): w for n, w in weights[p].items()}
        assert mirrored == weights[v]


def test_centerline_vertices_carry_balanced_lr_weights(canon, generated):
    _, _, sym = canon
    weights = generated["weights_doc"]["weights"]
    center = [v for v, p in enumerate(sym["partner"]) if p == v]
    # 168 proven S1 centerline self-pairs + the 3 self-paired r8
    # centerline partial-loop midpoints + the 8 self-paired r9 torso
    # ring centreline midpoints (4 rings x front+back columns)
    assert len(center) == 179
    for v in center:
        for name, w in weights[v].items():
            assert weights[v].get(weights3.mirror_bone(name), 0.0) == w


def test_no_cross_limb_bleed(canon, generated):
    base, _, _ = canon
    weights = generated["weights_doc"]["weights"]
    arm, leg = set(weights3.ARM_BONES), set(weights3.LEG_BONES)
    limb = arm | leg
    for v, w in enumerate(weights):
        bones = set(w)
        assert not ((bones & arm) and (bones & leg)), f"vertex {v} mixes arm+leg"
        sides = {n[-2:] for n in bones if n in limb}
        if len(sides) == 2:
            assert abs(base["verts"][v][0]) <= weights3.BOTH_SIDE_LIMB_MAX_ABS_X


def test_no_cross_finger_bleed(canon, generated):
    base, _, _ = canon
    verts = [tuple(v) for v in base["verts"]]
    adjacency = symmetry.vertex_adjacency(len(verts), [tuple(f) for f in base["faces"]])
    tips = symmetry.find_fingertips(verts, adjacency)
    weights = generated["weights_doc"]["weights"]
    # The mesh has FIVE sculpted digit columns; the rig has four. The
    # bleed invariant is about BONES, so it applies to the four digits
    # that own bones. The sculpted ring column owns none -- it is not a
    # digit any more, it is part of the hand -- so there is no
    # exclusivity there to protect, and asserting one would be
    # asserting a Ring bone back into existence.
    prefix = {"thumb": "Thumb", "index": "Index", "middle": "Middle",
              "little": "Little"}
    assert tuple(prefix[d] for d in prefix) == FINGERS
    for side_key, side in (("left", ".L"), ("right", ".R")):
        for digit, bone in prefix.items():
            ball = symmetry.bfs_ball(
                adjacency, tips[side_key][digit], symmetry.DIGIT_BALL_RINGS
            )
            own = {f"{bone}{i}{side}" for i in (1, 2, 3)} | {"Hand" + side}
            for v in ball:
                assert set(weights[v]) <= own, (
                    f"{digit}{side} vertex {v} bleeds to "
                    f"{sorted(set(weights[v]) - own)}"
                )
        # No vertex anywhere may reach a fifth digit's bone.
        ring_ball = symmetry.bfs_ball(
            adjacency, tips[side_key]["ring"], symmetry.DIGIT_BALL_RINGS
        )
        for v in ring_ball:
            assert not [b for b in weights[v] if "Ring" in b], v


def test_fingers_and_toes_are_weighted(generated):
    usage: dict[str, int] = {}
    for w in generated["weights_doc"]["weights"]:
        for name in w:
            usage[name] = usage.get(name, 0) + 1
    for side in (".L", ".R"):
        for finger in FINGERS:
            for i in (1, 2, 3):
                assert usage.get(f"{finger}{i}{side}", 0) > 0
        assert usage.get("Toe" + side, 0) > 0
    # Eye bones are the ONLY unweighted bones (eye geometry not ingested)
    assert sorted(set(BONE_NAMES_V2) - set(usage)) == ["Eye.L", "Eye.R"]


# ---- determinism + regeneration -------------------------------------

def test_double_generation_is_identical(canon, overrides, generated):
    base, landmarks, sym = canon
    again = weights3.generate(base, landmarks, sym, overrides)
    assert base_data.canonical_json_bytes(again["weights_doc"]) \
        == base_data.canonical_json_bytes(generated["weights_doc"])
    assert base_data.canonical_json_bytes(again["provenance_doc"]) \
        == base_data.canonical_json_bytes(generated["provenance_doc"])


def test_committed_artifacts_regenerate_byte_identically(generated):
    for name, doc in (
        ("weights.json", generated["weights_doc"]),
        ("weight_provenance.json", generated["provenance_doc"]),
    ):
        committed = (base_data.PRODUCTION_BASE_DIR / name).read_bytes()
        regenerated = base_data.canonical_json_bytes(doc) + b"\n"
        assert regenerated == committed, f"{name} drifted from a clean regeneration"


def test_committed_inputs_hashes_are_current(canon, overrides, committed):
    base, landmarks, sym = canon
    weights_doc, provenance_doc = committed
    inputs = weights_doc["inputs"]
    assert inputs["canonical_mesh_hash"] == base_data.canonical_mesh_hash(base)
    assert inputs["landmark_hash"] == base_data.landmark_hash(landmarks)
    assert inputs["symmetry_map_hash"] == base_data.symmetry_map_hash(sym)
    assert inputs["overrides_hash"] == base_data.sha256_of_canonical(overrides)
    assert provenance_doc["inputs"] == inputs
    prov = base_data.load_provenance()
    from builder.v2 import skeleton_fit
    # R2: the weights are generated against the Gary-approved
    # production fit skelfit-2.0.0 recorded in provenance.json.
    assert weights3.WEIGHTS_FIT_VERSION == skeleton_fit.SKELETON_FIT_VERSION
    layout = skeleton_fit.fit_skeleton(
        base, landmarks, weights3.WEIGHTS_FIT_VERSION
    )
    assert inputs["skeleton_fit_hash"] == skeleton_fit.fit_hash(layout)
    assert inputs["skeleton_fit_hash"] == prov["skeleton_fit"]["fit_hash"]


# ---- provenance -----------------------------------------------------

def test_provenance_battery_all_pass(committed):
    weights_doc, provenance_doc = committed
    checks = weights3.validate_provenance(provenance_doc, weights_doc)
    assert [c["name"] for c in checks if not c["ok"]] == []


def test_provenance_explains_every_vertex(committed):
    weights_doc, provenance_doc = committed
    assert len(provenance_doc["vertices"]) == len(weights_doc["weights"])
    for rec in provenance_doc["vertices"]:
        assert rec["region"]
        assert rec["rules"]
        assert all(r in weights3.MASK_RULES for r in rec["rules"])
        assert rec["allowed"]
        assert rec["seed"]
        assert rec["sym"] == "center" or isinstance(rec["sym"], int)


def test_explain_representative_vertices(canon, committed):
    _, landmarks, sym = canon
    weights_doc, provenance_doc = committed
    fingertip = landmarks["sets"]["index_tip.L"][0]
    knee = landmarks["sets"]["knee.L"][0]
    center = next(v for v, p in enumerate(sym["partner"]) if p == v)
    for index in (fingertip, knee, center, 0):
        text = weights3.explain_vertex(weights_doc, provenance_doc, index)
        assert f"vertex {index}" in text
        assert "region:" in text and "seed" in text and "symmetry:" in text
        for bone in weights_doc["weights"][index]:
            assert bone in text
    with pytest.raises(ValueError, match="out of range"):
        weights3.explain_vertex(weights_doc, provenance_doc, 10 ** 6)


def test_explain_cli_runs_from_committed_artifacts():
    result = subprocess.run(
        [sys.executable, str(PROPOSE), "--explain", "5133"],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "vertex 5133" in result.stdout
    assert "region:" in result.stdout


# ---- overrides contract ---------------------------------------------

def test_empty_committed_overrides_are_valid(overrides):
    assert overrides["entries"] == []
    assert overrides["schema_version"] == weights3.OVERRIDES_SCHEMA_VERSION


def test_override_application_is_deterministic_and_mirror_safe(canon, generated):
    base, landmarks, sym = canon
    doc = _empty_overrides([_entry()])
    one = weights3.generate(base, landmarks, sym, doc)
    two = weights3.generate(base, landmarks, sym, doc)
    assert base_data.canonical_json_bytes(one["weights_doc"]) \
        == base_data.canonical_json_bytes(two["weights_doc"])

    weights = one["weights_doc"]["weights"]
    baseline = generated["weights_doc"]["weights"]
    # the correction actually moved weight toward Shoulder.L on the
    # selector, and the mirrored selector moved toward Shoulder.R
    left = landmarks["sets"]["shoulder.L"]
    assert any(
        weights[v].get("Shoulder.L", 0.0) > baseline[v].get("Shoulder.L", 0.0)
        for v in left
    )
    assert any(
        weights[sym["partner"][v]].get("Shoulder.R", 0.0)
        > baseline[sym["partner"][v]].get("Shoulder.R", 0.0)
        for v in left
    )
    # and the full result is still exactly mirrored
    for v, p in enumerate(sym["partner"]):
        mirrored = {weights3.mirror_bone(n): w for n, w in weights[p].items()}
        assert mirrored == weights[v]
    # provenance records the override on both sides
    prov = one["provenance_doc"]["vertices"]
    assert "test-entry" in prov[left[0]]["overrides"]
    assert "mirror:test-entry" in prov[sym["partner"][left[0]]]["overrides"]


def test_unjustified_one_sided_override_is_refused(canon):
    _, landmarks, _ = canon
    doc = _empty_overrides([_entry(symmetry="one_sided")])
    with pytest.raises(ValueError, match="one-sided override is refused"):
        weights3.validate_overrides(doc, landmarks, base_data.EXPECTED_VERTS)


def test_justified_one_sided_override_still_yields_exact_symmetry(canon):
    base, landmarks, sym = canon
    doc = _empty_overrides([
        _entry(
            symmetry="one_sided",
            justification_one_sided="unit-test: prove the symmetry stage "
                                    "mirror-averages a one-sided correction",
        )
    ])
    result = weights3.generate(base, landmarks, sym, doc)
    weights = result["weights_doc"]["weights"]
    for v in landmarks["sets"]["shoulder.L"]:
        p = sym["partner"][v]
        mirrored = {weights3.mirror_bone(n): w for n, w in weights[p].items()}
        assert mirrored == weights[v]


@pytest.mark.parametrize("mutate, match", [
    (lambda d: d.update(schema_version="weight-overrides-9.9.9"), "schema_version"),
    (lambda d: d.update(extra_key=1), "unknown top-level keys"),
    (lambda d: d.update(skeleton="other-skeleton"), "skeleton"),
    (lambda d: d["entries"].append(_entry(status="draft")), "status"),
    (lambda d: d["entries"].append(_entry(reason="  ")), "reason"),
    (lambda d: d["entries"].append(_entry(operation={
        "type": "blend_toward_bone", "bone": "NotABone", "factor": 0.2})), "known bone"),
    (lambda d: d["entries"].append(_entry(operation={
        "type": "blend_toward_bone", "bone": "Shoulder.L", "factor": -0.2})), "factor"),
    (lambda d: d["entries"].append(_entry(operation={
        "type": "warp", "bone": "Shoulder.L"})), "operation.type"),
    (lambda d: d["entries"].append(_entry(selector={
        "type": "landmark_set", "set": "no-such-set"})), "landmark set"),
    (lambda d: d["entries"].append(_entry(selector={
        "type": "teleport"})), "selector.type"),
    (lambda d: d["entries"].append(_entry(selector={
        "type": "vertices", "indices": [5, 3]})), "sorted unique"),
    (lambda d: d["entries"].append(_entry(operation={
        "type": "set_weights", "weights": {"Hand.L": 0.4}})), "summing to 1"),
    (lambda d: d["entries"].append(_entry(operation={
        "type": "set_weights",
        "weights": {"Hand.L": 0.5, "Hand.R": 0.5},
    }, selector={"type": "landmark_set", "set": "pelvis"})),
     "self-mirrored selector"),
    (lambda d: d["entries"].extend([_entry(), _entry()]), "unique"),
    (lambda d: d["entries"].append(_entry(unknown_field=1)), "unknown keys"),
    (lambda d: d["entries"].append(_entry(
        symmetry="mirror",
        justification_one_sided="not applicable")), "only meaningful"),
])
def test_malformed_overrides_are_refused(canon, mutate, match):
    _, landmarks, _ = canon
    doc = _empty_overrides()
    mutate(doc)
    with pytest.raises(ValueError, match=match):
        weights3.validate_overrides(doc, landmarks, base_data.EXPECTED_VERTS)


def test_override_selecting_no_vertices_is_refused(canon):
    base, landmarks, sym = canon
    # structurally valid but dead: a region selector that matches a known
    # region cannot be empty on this body, so use vertices via a valid
    # entry then strip them through apply — simulate by monkey selector.
    doc = _empty_overrides([_entry(selector={"type": "vertices", "indices": [0]})])
    weights3.validate_overrides(doc, landmarks, base_data.EXPECTED_VERTS)
    # empty resolution is only reachable through a bug or hand-edited
    # region list; prove apply_overrides refuses it.
    with pytest.raises(ValueError, match="selects no vertices"):
        weights3.apply_overrides(
            [{"Head": 1.0}] * 3,
            _empty_overrides([_entry(selector={"type": "region", "region": "head"})]),
            landmarks,
            ["torso", "torso", "torso"],  # no vertex is in the selected region
            [0, 1, 2],
        )


def test_generate_rejects_stale_or_invalid_override_docs(canon):
    base, landmarks, sym = canon
    bad = _empty_overrides()
    bad["schema_version"] = "weight-overrides-0.0.1"
    with pytest.raises(ValueError, match="refused"):
        weights3.generate(base, landmarks, sym, bad)


# ---- generator internals worth pinning ------------------------------

def test_masks_mirror_exactly_and_cover_every_vertex(canon, generated):
    _, _, sym = canon
    prov = generated["provenance_doc"]["vertices"]
    partner = sym["partner"]
    for v, rec in enumerate(prov):
        twin = prov[partner[v]]
        assert sorted(weights3.mirror_bone(b) for b in rec["allowed"]) \
            == twin["allowed"]
        assert rec["allowed"], f"vertex {v} has an empty mask"


def test_quantization_micro_units_shapes(generated):
    # every serialized weight is an exact multiple of 1e-6
    for w in generated["weights_doc"]["weights"]:
        for value in w.values():
            units = value * weights3.MICRO_UNITS
            assert abs(units - round(units)) < 1e-6


# ---- R2 batteries: knee hinge profile + thenar metacarpal -----------

def _fit_layout(canon):
    base, landmarks, _ = canon
    from builder.v2 import skeleton_fit
    return skeleton_fit.fit_skeleton(base, landmarks, weights3.WEIGHTS_FIT_VERSION)


def test_knee_blend_is_a_designed_hinge(canon, committed):
    """The anterior UpperLeg 0.8->0.2 transition must stay a tight
    anatomical hinge (the pre-R2 distance falloff measured 114 mm)."""
    base, _, _ = canon
    weights_doc, _ = committed
    weights = weights_doc["weights"]
    layout = _fit_layout(canon)
    pivot = layout["bones"]["LowerLeg.L"]["head"]
    rows = []
    for i, v in enumerate(base["verts"]):
        x, y, z = v
        if abs(x - pivot[0]) < 0.03 and 0.30 <= z <= 0.65 and y < pivot[1]:
            rows.append((z, weights[i].get("UpperLeg.L", 0.0)))
    rows.sort(reverse=True)
    z80 = z20 = None
    for z, ul in rows:
        if ul >= 0.8:
            z80 = z
        if ul >= 0.2:
            z20 = z
    span_mm = (z80 - z20) * 1000.0
    assert span_mm <= 60.0, span_mm


def test_patellar_front_stays_upperleg_dominant(canon, committed):
    """The kneecap/front-knee band rides the femur: anterior vertices
    around the pivot height keep strong UpperLeg influence, while the
    posterior band at the same height is already LowerLeg-dominant
    (compression freedom)."""
    base, _, _ = canon
    weights_doc, _ = committed
    weights = weights_doc["weights"]
    layout = _fit_layout(canon)
    pivot = layout["bones"]["LowerLeg.L"]["head"]
    anterior, posterior = [], []
    for i, v in enumerate(base["verts"]):
        x, y, z = v
        if abs(x - pivot[0]) < 0.04 and pivot[2] - 0.02 <= z <= pivot[2] + 0.015:
            ul = weights[i].get("UpperLeg.L", 0.0)
            if y < pivot[1] - 0.03:
                anterior.append(ul)
            elif y > pivot[1] + 0.02:
                posterior.append(ul)
    assert anterior and posterior
    assert min(anterior) >= 0.50, min(anterior)
    assert sum(anterior) / len(anterior) >= 0.65
    assert max(posterior) <= 0.50, max(posterior)


def test_thumb_metacarpal_articulates_the_thenar(canon, committed, generated):
    """CMC opposition must move the thenar mass: hand-region vertices
    near the Thumb1 metacarpal carry real Thumb1 weight (not just the
    free thumb's digit ball)."""
    weights_doc, provenance_doc = committed
    weights = weights_doc["weights"]
    thenar = [
        v for v, rec in enumerate(provenance_doc["vertices"])
        if "thenar-metacarpal" in rec["rules"]
    ]
    assert len(thenar) >= 30
    strong = [v for v in thenar if weights[v].get("Thumb1.L", 0.0) >= 0.15
              or weights[v].get("Thumb1.R", 0.0) >= 0.15]
    assert len(strong) >= 10, len(strong)
    peak = max(
        max(weights[v].get("Thumb1.L", 0.0), weights[v].get("Thumb1.R", 0.0))
        for v in thenar
    )
    assert peak >= 0.5, peak


def test_knee_hinge_is_recorded_in_provenance(committed):
    _, provenance_doc = committed
    tagged = [
        v for v, rec in enumerate(provenance_doc["vertices"])
        if "knee-hinge-profile" in rec["rules"]
    ]
    assert len(tagged) >= 200  # both knees' blend zones
    constants = provenance_doc["generator"]["constants"]
    assert constants["knee_hinge_halfwidth_m"] == weights3.KNEE_HINGE_HALFWIDTH_M
    assert constants["knee_patellar_drop_m"] == weights3.KNEE_PATELLAR_DROP_M
    assert constants["thenar_radius_m"] == weights3.THENAR_RADIUS_M
    assert "knee-hinge-profile" in provenance_doc["generator"]["stages"]


def test_weights_doc_metadata_is_frozen_contract(committed):
    weights_doc, provenance_doc = committed
    assert weights_doc["version"] == weights3.WEIGHTS_VERSION
    assert weights_doc["skeleton"] == weights3.SKELETON_NAME
    assert weights_doc["max_influences"] == weights3.MAX_INFLUENCES
    assert provenance_doc["version"] == weights3.WEIGHTS_VERSION
    stages = provenance_doc["generator"]["stages"]
    assert stages[0] == "region-masks" and stages[-1] == "micro-quantize-sum-exact"
