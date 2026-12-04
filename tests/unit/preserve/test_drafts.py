# tests/unit/preserve/test_drafts.py
import numpy as np
import pytest

from tests.fixtures.preserve.synthetic import gen


def _exterior():
    from factory.preserve import partition, exterior
    V, F, fc, feats = gen.featured_sheet()
    rules = {"schema": "af-preserve-ownership-rules/2",
             "domains": {"skin": {"classes": [0], "kind": "body"}, "vest": {"classes": [1], "kind": "garment"}},
             "unresolved_classes": []}
    part = partition.partition_domains(gen.SOURCE_SHA, V, F, fc, rules)
    reach = np.ones(len(F), bool)
    return V, F, part, exterior.classify_source_exterior(gen.SOURCE_SHA, V, F, part, reach)


def _need(kind="authored_interior", mask="m" * 64):
    from factory.preserve.drafts import FunctionalNeed
    return FunctionalNeed(kind, "hidden-body", mask, np.array([], dtype=np.int64), "under the vest")


def test_draft_is_appended_with_state_and_provenance():
    from factory.preserve import drafts
    V, F, part, ext = _exterior()
    Vs, Fs = gen.covered_patch(V, F, -0.02)            # a patch BELOW the sheet (no source surface there)
    d = drafts.construct_missing_surface_draft(
        V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), np.arange(len(V)), ext, V, F, _need(),
        draft_V=Vs, draft_F=Fs + len(V), absence_region_ids=("absence:skin|vest|0",), transition_mask_sha256="m" * 64,
        kind="authored_interior", tolerance_m=0.002)
    assert (d.face_state[:len(F)] == "VISIBLE_SOURCE_PRESERVED").all()
    assert (d.face_state[len(F):] == drafts.DRAFT).all()
    assert d.provenance["kind"] == "authored_interior" and len(d.digest) == 64
    assert np.array_equal(d.V[:len(V)], V)


@pytest.mark.parametrize("kind", ["ring_sweep", "harmonic_fill", "radial_inference", "displacement_field", "mirror"])
def test_inference_kinds_are_refused(kind):
    from factory.preserve import drafts, refusals
    V, F, part, ext = _exterior()
    Vs, Fs = gen.covered_patch(V, F, -0.02)
    with pytest.raises(refusals.Refused) as info:
        drafts.construct_missing_surface_draft(
            V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), np.arange(len(V)), ext, V, F, _need(kind),
            draft_V=Vs, draft_F=Fs + len(V), absence_region_ids=(), transition_mask_sha256="m" * 64, kind=kind, tolerance_m=0.002)
    assert info.value.code == "MISSING_SOURCE_INFERRED_FROM_NEIGHBOURS"


def test_draft_on_existing_source_surface_is_refused():
    from factory.preserve import drafts, refusals
    V, F, part, ext = _exterior()
    Vs, Fs = gen.covered_patch(V, F, 0.0)              # exactly ON the sheet: the source has surface here
    with pytest.raises(refusals.Refused) as info:
        drafts.construct_missing_surface_draft(
            V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), np.arange(len(V)), ext, V, F, _need(),
            draft_V=Vs, draft_F=Fs + len(V), absence_region_ids=(), transition_mask_sha256="m" * 64,
            kind="authored_interior", tolerance_m=0.002)
    assert info.value.code == "SOURCE_HAS_SURFACE_HERE"


def test_undeclared_mask_is_refused():
    from factory.preserve import drafts, refusals
    V, F, part, ext = _exterior()
    Vs, Fs = gen.covered_patch(V, F, -0.02)
    with pytest.raises(refusals.Refused) as info:
        drafts.construct_missing_surface_draft(
            V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), np.arange(len(V)), ext, V, F, _need(),
            draft_V=Vs, draft_F=Fs + len(V), absence_region_ids=(), transition_mask_sha256="not-a-digest",
            kind="authored_interior", tolerance_m=0.002)
    assert info.value.code == "MASK_NOT_DECLARED"


def test_a_template_fit_draft_needs_the_resolver_answer(tmp_path):
    """A FunctionalNeed labelled template_fit, a fit with no approval, and a fit
    approved under another digest all refuse; the ceremony-approved fit passes."""
    from pathlib import Path
    from factory.preserve import drafts, refusals, template, instruments
    from tests.unit.components.lordz_synthetic import write_contract_tree
    from tests.unit.preserve.test_template import _cylinder
    from tests.unit.preserve.test_templatereview import open_request, decide
    V, F, part, ext = _exterior()
    Vs, Fs = gen.covered_patch(V, F, -0.02)
    common = dict(draft_V=Vs, draft_F=Fs + len(V), absence_region_ids=(), transition_mask_sha256="m" * 64,
                  kind="template_fit", tolerance_m=0.002)
    with pytest.raises(refusals.Refused) as info0:
        drafts.construct_missing_surface_draft(V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), np.arange(len(V)),
                                               ext, V, F, _need("template_fit"), **common)
    assert info0.value.code == "TEMPLATE_NOT_APPROVED"
    write_contract_tree(tmp_path)
    src = Path(__file__).resolve().parents[3] / "contracts/pipeline/lord-z-components.json"
    (tmp_path / "contracts/pipeline").mkdir(parents=True)
    (tmp_path / "contracts/pipeline/lord-z-components.json").write_bytes(src.read_bytes())
    manifest, out = open_request(tmp_path)
    t = template.load_template(manifest, tmp_path)
    exposed = {n: t.V[t.loops[f"loop_{n}"]] * [1.2, 1.2, 1.0] for n in ("chest", "waist")}
    Ve, Fe, _ = _cylinder(r=0.16, z0=-0.1, z1=0.6)
    fit = template.fit_hidden_anatomy(t, exposed, instruments.Surface(Ve, Fe, None), (), subdomain="torso", ease_m=0.005)
    with pytest.raises(refusals.Refused) as info1:                       # a fit, but no approval yet
        drafts.construct_missing_surface_draft(V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), np.arange(len(V)),
                                               ext, V, F, fit, **common)
    assert info1.value.code == "TEMPLATE_NOT_APPROVED"
    decide(tmp_path, out)                                                # Gary, at the console (Tty fixture)
    answer = template.require_approved(t, tmp_path)
    d = drafts.construct_missing_surface_draft(V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), np.arange(len(V)),
                                               ext, V, F, fit, template_approval=answer, **common)
    assert d.provenance["template_digest"] == t.digest
    assert d.provenance["template_approval_event_id"] == answer["event_id"]
    forged = dict(answer); forged["candidate_sha256"] = "f" * 64
    with pytest.raises(refusals.Refused):
        drafts.construct_missing_surface_draft(V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), np.arange(len(V)),
                                               ext, V, F, fit, template_approval=forged, **common)
