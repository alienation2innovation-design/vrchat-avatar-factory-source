# tests/unit/fidelity/test_false_green_geometry.py
"""FALSE GREEN GEOMETRY: a candidate that satisfied a global or absent check
while the local surface was gone. Every member is a NEGATIVE fixture on a
committed synthetic mesh, with a positive control beside it."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.fixtures.preserve.synthetic import gen

pytestmark = pytest.mark.false_green_geometry

RECORD_CLASSES = {
    "unmeasured_pass_string":
        "a technical receipt row whose status is the string PASS. Says the "
        "producer wrote the word; says nothing about whether anything was "
        "measured.",
    "resampled_surface_with_good_distance":
        "a candidate whose faces are none of the source's and whose global "
        "distance to it is small. Says the replacement sits near the source; "
        "says nothing about whether the source's form survived -- a different "
        "question, answered by provenance first.",
    "global_distance_hides_local_loss":
        "a whole-region p95 within threshold. Says most of the surface is "
        "close; says nothing about the one sub-region that lost its form.",
    "decimated_region_without_projection":
        "a decimated region whose vertex count is within budget. Says the "
        "budget held; says nothing about the surface between the survivors, "
        "which was never projected back.",
    "global_projection_crosses_domain":
        "a projected vertex whose nearest surface point is on another "
        "ownership domain. Says the vertex is near a surface; says nothing "
        "about whether it is the surface it belongs to.",
}


def _all_region(V, F):
    from factory.preserve import subregions
    return subregions.resolve({"schema": subregions.SUBREGIONS_SCHEMA, "source_sha256": gen.SOURCE_SHA,
                               "regions": [{"id": "all", "side": "centre",
                                            "rule": {"kind": "box", "min": [-1, -1, -1], "max": [2, 2, 2]}}]},
                              V, F)


def test_every_class_has_a_negative_fixture():
    names = [n for n in globals() if n.startswith("test_")]
    for record_class in RECORD_CLASSES:
        assert any(n.startswith(f"test_{record_class}__") for n in names), record_class


def test_every_class_says_what_the_record_does_and_does_not_mean():
    for record_class, text in RECORD_CLASSES.items():
        assert "says nothing about" in text or "different question" in text, record_class


# --- unmeasured_pass_string -------------------------------------------------

def test_unmeasured_pass_string__eligibility_refuses_the_word(tmp_path: Path):
    from factory.components import contracts
    root = Path(__file__).resolve().parents[3]
    plan = contracts.load_component_plan("torso-back-pelvis", root, contracts.load_foundation(root))
    rows = {s: {"stage": s, "status": "PASS"} for s in contracts.catalog.TECHNICAL_STAGES}
    e = contracts.assembly_eligibility(plan, rows, {"resolution": "VERIFIED_APPROVAL", "event_id": "x"})
    assert not e.eligible and any(r.startswith("RECEIPT_ROW_WITHOUT_EVIDENCE") for r in e.reasons)
    # positive control: the repair is not "refuse everything"
    ok = contracts.evidenced_receipts_for_tests(plan, tmp_path)
    assert contracts.assembly_eligibility(plan, ok, {"resolution": "VERIFIED_APPROVAL", "event_id": "x"}).eligible


# --- resampled_surface_with_good_distance -----------------------------------

def test_resampled_surface_with_good_distance__provenance_refuses_before_distance(monkeypatch):
    from factory.preserve import fidelity, instruments, correspondence as C, refusals, calibration
    from tests.unit.preserve.test_calibration import POLICY, _setup
    src, srs, feature, cams = _setup()
    cal = calibration.calibrate_source(src, srs, feature, cams, samples=1000, certificate_digest="c" * 64, source_normals=None)
    gc = calibration.derive_gate_contracts(cal, POLICY)
    Vr, Fr = gen.resampled_rings(src.V, src.F)
    calls = []
    real = instruments.MEASURES["distance"]
    monkeypatch.setitem(instruments.MEASURES, "distance", lambda *a, **k: calls.append(1) or real(*a, **k))
    with pytest.raises(refusals.Refused) as info:
        fidelity.evaluate_local_fidelity(
            src, instruments.Surface(Vr, Fr, np.zeros(len(Fr), int)), source_sha256=gen.SOURCE_SHA,
            candidate_sha256="b" * 64, candidate_face_class=np.full(len(Fr), "VISIBLE_SOURCE_PROJECTED"),
            preserved_index_map=np.full(len(Fr), -1), projected_vertices=np.arange(len(Vr)),
            history=C.History(), classification_digest="e" * 64, subregions=srs, feature=feature,
            cameras=cams, contracts=gc, samples=1000)
    assert info.value.code == "CORRESPONDENCE_MISSING"
    assert calls == []                      # no distance was measured


# --- global_distance_hides_local_loss --------------------------------------

def test_global_distance_hides_local_loss__the_region_is_named():
    from factory.preserve import instruments as I, subregions
    V, F, fc, feats = gen.featured_sheet()
    Vl = gen.local_loss(V, F, feats["landmarks"]["bump_a"], 0.12, 0.025)
    src = I.Surface(V, F, None); cand = I.Surface(Vl, F, np.arange(len(F)))
    ctx = I.MeasureContext(4000, 0, {}, ())
    whole = I.measure_distance(src, cand, _all_region(V, F).regions[0], ctx)
    decl = {"schema": subregions.SUBREGIONS_SCHEMA, "source_sha256": gen.SOURCE_SHA,
            "regions": [{"id": "bump_a", "side": "left", "rule": {"kind": "box", "min": [0.16, 0.18, -1], "max": [0.40, 0.42, 1]}}]}
    local = I.measure_distance(src, cand, subregions.resolve(decl, V, F).regions[0], ctx)
    # the false green: the whole-sheet median is 0.0 (the instrument's
    # closest-point projection returns ~1e-16 mm of float noise for a point
    # on its own triangle; a nanometre is the exactness bound) and its p95
    # is a few mm
    assert abs(whole.values["src_to_cand_median_mm"]) < 1e-9
    assert local.values["src_to_cand_p95_mm"] > 5 * max(whole.values["src_to_cand_p95_mm"], 1.0)
    # positive control: an untouched region reads zero locally too
    decl_b = {"schema": subregions.SUBREGIONS_SCHEMA, "source_sha256": gen.SOURCE_SHA,
              "regions": [{"id": "bump_b", "side": "right", "rule": {"kind": "box", "min": [0.60, 0.18, -1], "max": [0.84, 0.42, 1]}}]}
    other = I.measure_distance(src, cand, subregions.resolve(decl_b, V, F).regions[0], ctx)
    assert other.values["src_to_cand_max_mm"] < 1e-6


# --- decimated_region_without_projection -----------------------------------

def test_decimated_region_without_projection__no_provenance_and_holes():
    from factory.preserve import correspondence as C, refusals, instruments as I
    V, F, fc, feats = gen.featured_sheet()
    Vd, Fd = gen.decimated_no_projection(V, F, 0.3)
    with pytest.raises(refusals.Refused) as info:
        C.correspond_protected(gen.SOURCE_SHA, "b" * 64, np.full(len(Fd), "VISIBLE_SOURCE_PROJECTED"),
                               np.full(len(Fd), -1), np.arange(len(Vd)), C.History())
    assert info.value.code == "CORRESPONDENCE_MISSING"
    own = I.measure_ownership(I.Surface(V, F, None), I.Surface(Vd, Fd, np.zeros(len(Fd), int)),
                              _all_region(V, F).regions[0], I.MeasureContext(100, 0, {}, ()))
    assert own.values["boundary_edges"] > 4 * (int(np.sqrt(len(V))) - 1)      # more than the sheet's perimeter: holes


# --- global_projection_crosses_domain --------------------------------------

def test_global_projection_crosses_domain__domain_constrained_refuses_the_jump():
    from factory.preserve import partition, domainindex, refusals, mesh
    from blender_scripts.authoring.preserve import project_after as PA
    V, F, fc = gen.two_domain_strip()
    rules = {"schema": "af-preserve-ownership-rules/1",
             "domains": {"skin": {"classes": [0], "kind": "body"}, "garment": {"classes": [1], "kind": "garment"}}}
    part = partition.partition_domains(gen.SOURCE_SHA, V, F, fc, rules)
    # domain indices are by SORTED name ('garment', 'skin'), never by class number
    skin, garment = part.domain_names.index("skin"), part.domain_names.index("garment")
    idx = domainindex.DomainIndex(V, F, part)
    skin_faces = partition.faces_of(part, skin)
    used = np.unique(F[skin_faces]); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    Vq = V[used] + [0, 0, 0.003]; Fq = remap[F[skin_faces]]
    # a GLOBAL nearest query snaps the lifted skin vertices onto the garment (gap 4 mm, lift 3 mm)
    d_all, f_all, _, _ = idx._index.closest(Vq)
    assert (part.owner_domain[f_all] == garment).mean() > 0.5
    # operation zero against the patch keeps every vertex on skin
    state = PA.operation_zero(Vq, Fq, skin_faces, skin, idx, name="skin")
    assert (part.owner_domain[state.origin_face] == skin).all()
    # and a later op that pushes skin toward the garment is refused, not re-snapped

    def push(Vc):
        Vc[:, 2] += 0.0035
        return Vc
    with pytest.raises(refusals.Refused) as info:
        PA.project_after(state, "push", push, idx, radius_m=0.05, min_normal_dot=0.0,
                         ambiguity_margin_m=0.0005, tolerance_m=1e-9)
    assert info.value.code == "PROJECTION_DOMAIN_AMBIGUOUS"


# --- unmeasured_state_reads_as_occluded ------------------------------------

RECORD_CLASSES["unmeasured_state_reads_as_occluded"] = (
    "a draft face covered in every state that was EVALUATED. Says the evaluated "
    "states cover it; says nothing about the declared state this rig could not pose.")


def test_unmeasured_state_reads_as_occluded__a_state_the_rig_cannot_pose_blocks_promotion(tmp_path):
    from factory.preserve import coverage
    from tests.unit.preserve.test_coverage import REST, _draft_under_shell, _final_kwargs, _states
    V, F, d = _draft_under_shell()
    env = coverage.evaluate_final_product_visibility(
        product_states=_states(tmp_path, [REST], physbones=[{"id": "tail", "chain": ["Tail1", "Tail2"], "max_swing_deg": 45.0,
                                                             "max_stretch": 0.0, "applies_to": ["*"]}]),
        **_final_kwargs(V, F, d))
    assert (env.per_face[len(F):] == "UNRESOLVED").all() and env.states_unresolved == ("physbone:tail",)
    # positive control: with every applicable state evaluated the same draft IS covered
    ok = coverage.evaluate_final_product_visibility(product_states=_states(tmp_path, [REST]), **_final_kwargs(V, F, d))
    assert (ok.per_face[len(F):] == "COVERED_IN_ALL_PRODUCT_STATES").all()
