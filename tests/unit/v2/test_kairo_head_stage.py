"""AF-R9 K-HEADSTAGE — the head stage, and the pole-key defect closed.

K-ASSEMBLE made `kairo-head-1.0.0` selectable BY NAME and stopped at
three blockers. Blocker 1 (the optional `head` field) was applied by
the Lead. These tests cover the other two.

**Blocker 3 — `KeyError('crown_index')` on the WEIGHTED path.** The
root cause is a NAMING divergence, not a missing concept: the feline
heads publish the skull-cap pole as `crown_index` and `kairo_head`
publishes the same vertex as `apex_index`, because for Kairo "crown"
already names the asymmetric bone growths. `beeruz_assembly` now reads
the pole through `head_presets.head_pole_index()`. It is NOT papered
over with a default: a head module that publishes neither key gets a
refusal, because a missing pole is a fact about the data.

**Blocker 2 — no head stage in `build_v2()`.** `builder.v2.entry` is
that stage. It turns out to be more than a branch: a welded avatar's
weights belong to a DIFFERENT armature than `spec["body"]` produces,
and `spec["body"]` does not drive a welded mesh at all. The stage
refuses rather than shipping a silently mis-rigged avatar.

Host-side only — this lane holds no Blender lease, so the bpy shell is
deliberately not exercised.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from builder.v2 import (
    beeruz_assembly,
    entry as head_stage,
    feline_head,
    feline_head2,
    head_presets,
    kairo_head,
    skeleton2,
)

KAIRO = head_presets.KAIRO_HEAD_NAME
REPO_ROOT = Path(__file__).resolve().parents[3]


def _spec(**head):
    spec = json.loads(
        (REPO_ROOT / "specs" / "kairo" / "blockout.json").read_text(
            encoding="utf-8"))
    if head:
        spec["head"] = dict(head)
    return spec


@pytest.fixture(scope="module")
def interface():
    from builder.v2 import (
        base_data,
        body_landmarks,
        body_morphology as bm,
        body_presets,
    )
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    doc = body_landmarks.load_body_landmarks()
    ctx = bm.build_context(base, landmarks, doc, sym)
    body, _ = bm.morph(base, landmarks, doc, sym,
                       body_presets.resolve_approved_body(), ctx=ctx)
    return bm.derived_neck_interface(doc, body, ctx)


@pytest.fixture(scope="module")
def kairo_request():
    return head_stage.head_request(
        _spec(module=KAIRO, crown_rung="K-CROWN-C"))


@pytest.fixture(scope="module")
def kairo_weighted(kairo_request):
    """The WEIGHTED welded Kairo — the build that used to raise."""
    return head_stage.build_head_avatar(kairo_request)


# ---------------------------------------------------------------------------
# BLOCKER 3 — the pole key
# ---------------------------------------------------------------------------

def test_the_weighted_kairo_path_no_longer_raises(kairo_weighted):
    """The defect itself: `build_beeruz_avatar(head_module=kairo_head)`
    with weights — the PRODUCTION default — raised KeyError."""
    assert len(kairo_weighted["weights"]) == len(kairo_weighted["verts"])


def test_the_pole_is_pinned_to_a_pure_head_weight(kairo_weighted):
    """The pole must actually be found and pinned, not merely not
    crash: a fix that skipped the pole would also stop raising."""
    head = kairo_weighted["head"]
    pole = head_presets.head_pole_index(head)
    assert pole is not None
    # locate the pole in the assembled mesh by its unique position
    point = tuple(round(c + 0.0, 6) for c in head["verts"][pole])
    matches = [i for i, v in enumerate(kairo_weighted["verts"])
               if v == point]
    assert len(matches) == 1, "the pole must be exactly one vertex"
    assert kairo_weighted["weights"][matches[0]] == {"Head": 1.0}


def test_kairo_publishes_the_pole_under_a_different_name(interface):
    """The evidence that this is a naming divergence and not a bug in
    the head module: Kairo HAS the concept, under its own name, and
    the two names denote the same centreline pole of the skull cap."""
    kairo = kairo_head.build_head(interface)
    feline = feline_head.build_head(interface)
    assert "apex_index" in kairo and "crown_index" not in kairo
    assert "crown_index" in feline and "apex_index" not in feline
    assert head_presets.POLE_KEYS == ("crown_index", "apex_index")
    # Both are the single x==0 pole of the SKULL CAP: the highest
    # vertex of the cap's OWN region (`skin` for the felines,
    # `cranium` for Kairo). Deliberately NOT "the highest vertex of
    # the head" — every one of these modules grows something above the
    # cap (feline ears, Kairo's crown), which is the whole reason
    # `crown` could not keep meaning the skull pole for Kairo.
    for head, key in ((kairo, "apex_index"), (feline, "crown_index")):
        pole = head[key]
        point = head["verts"][pole]
        region = head["regions"][pole]
        assert point[0] == 0.0
        assert point[2] == max(z for (_x, _y, z), r
                               in zip(head["verts"], head["regions"])
                               if r == region)
        assert max(v[2] for v in head["verts"]) > point[2]


def test_every_head_module_publishes_a_readable_pole(interface):
    for module in (feline_head, feline_head2, kairo_head):
        head = module.build_head(interface)
        pole = head_presets.head_pole_index(head)
        assert pole is not None, module.__name__
        assert head["verts"][pole][0] == 0.0     # on the centreline


def _poleless_head_module():
    """A head module that publishes NEITHER pole key. Real modules all
    do; this exists to prove the refusal is reachable.

    A real ModuleType, not a class: `build_beeruz_avatar` takes a
    duck-typed MODULE, and a stub of the wrong kind would test the
    stub rather than the contract."""
    module = types.ModuleType("poleless_head")
    module.MERIDIANS = kairo_head.MERIDIANS
    module.PARAMS = kairo_head.PARAMS
    module.k_to_j = kairo_head.k_to_j
    module._smoothstep = kairo_head._smoothstep

    def build_head(interface, params=None):
        head = dict(kairo_head.build_head(interface, params))
        for key in head_presets.POLE_KEYS:
            head.pop(key, None)
        return head

    module.build_head = build_head
    return module


def test_a_head_with_no_pole_is_refused_not_defaulted():
    """THE POINT OF THE FIX. A missing pole on a head whose crown is
    its signature feature is a fact about the data; swallowing it with
    a `.get()` default would hide exactly the asymmetry GD-K-4 is
    about. The refusal must be explicit and must name the keys."""
    with pytest.raises(beeruz_assembly.AssemblyError) as excinfo:
        beeruz_assembly.build_beeruz_avatar(
            head_module=_poleless_head_module())
    message = str(excinfo.value)
    assert "poleless_head" in message
    assert "crown_index" in message and "apex_index" in message
    assert "NOT a default to substitute" in message


def test_the_unweighted_path_was_never_the_one_that_broke():
    """Guards the reason nobody saw this for a whole milestone: the
    unweighted weld is perfect, and 63 green head tests never built
    weights."""
    unweighted = beeruz_assembly.build_beeruz_avatar(
        head_module=kairo_head, with_weights=False)
    assert "weights" not in unweighted


# ---------------------------------------------------------------------------
# BLOCKER 2 — reading the selection out of the spec
# ---------------------------------------------------------------------------

def test_a_spec_with_no_head_selects_nothing():
    """Absent `head` must behave EXACTLY as today. This is the whole
    backwards-compatibility contract in one assertion."""
    assert head_stage.head_request(_spec()) is None


def test_every_existing_0_2_0_spec_still_takes_the_generic_path():
    """All five 0.2.0 specs in the repo carry no head, so none of them
    changes behaviour."""
    specs = sorted((REPO_ROOT / "specs").rglob("*.json"))
    checked = 0
    for path in specs:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("spec_version") != "0.2.0":
            continue
        checked += 1
        assert head_stage.head_request(doc) is None, path.name
    assert checked == 5


def test_a_head_selection_resolves_through_the_registry(kairo_request):
    assert kairo_request["module"] == KAIRO
    assert kairo_request["crown_rung"] == "K-CROWN-C"
    assert kairo_request["params"]["crown_asymmetry"] == 0.45
    assert kairo_request["selection"]["crown_decision"] == "GD-K-4"


def test_the_request_digest_is_stable():
    a = head_stage.head_request(_spec(module=KAIRO, crown_rung="K-CROWN-C"))
    b = head_stage.head_request(_spec(module=KAIRO, crown_rung="K-CROWN-C"))
    assert a["selection_digest"] == b["selection_digest"]


def test_every_rung_is_selectable_from_a_spec():
    """GD-K-4 stays Gary's: all five rungs must be reachable through
    the spec, and the stage must not prefer one."""
    digests = set()
    for rung in head_presets.crown_rung_ids(KAIRO):
        request = head_stage.head_request(_spec(module=KAIRO,
                                                crown_rung=rung))
        assert request["crown_rung"] == rung
        assert request["selection"]["crown_decision_decided"] is False
        digests.add(request["selection_digest"])
    assert len(digests) == 5


def test_an_unregistered_module_is_refused_at_build_time():
    """The schema enum and the registry are two lists that can drift.
    The registry is the one that decides whether a build can happen."""
    with pytest.raises(head_presets.HeadModuleError):
        head_stage.head_request(_spec(module="gator-head-9.9.9"))


def test_an_unknown_rung_is_refused():
    with pytest.raises(head_presets.HeadModuleError):
        head_stage.head_request(_spec(module=KAIRO, crown_rung="K-CROWN-Z"))


def test_a_malformed_head_block_is_refused():
    spec = _spec()
    spec["head"] = {"crown_rung": "K-CROWN-C"}      # no module
    with pytest.raises(head_stage.HeadStageError):
        head_stage.head_request(spec)


# ---------------------------------------------------------------------------
# BLOCKER 2 — the reconciliation gate
# ---------------------------------------------------------------------------

def test_the_structural_claims_all_hold(kairo_weighted):
    """Everything about the WELD and the RIG is sound; only the two
    spec-vs-mesh claims below are unreconciled."""
    spec = _spec(module=KAIRO, crown_rung="K-CROWN-C")
    checks = {c["name"]: c for c in
              head_stage.reconcile_spec_with_avatar(spec, kairo_weighted)}
    structural = [name for name in checks
                  if name not in ("spec_body_vector_drives_the_mesh",
                                  "declared_height_is_honoured")]
    assert structural, "the gate must actually check something"
    for name in structural:
        assert checks[name]["ok"], (name, checks[name])


def test_the_weld_is_exact_and_the_core_is_48_bones(kairo_weighted):
    weld = beeruz_assembly.weld_report(kairo_weighted)
    assert weld["worst_ring_delta_m"] == 0.0
    assert weld["duplicated_vertices"] == 0
    assert weld["ring_vertex_count"] == 54          # the MESH ring
    assert len(skeleton2.BONE_NAMES_V2) == 48       # the BONE core
    assert sorted(kairo_weighted["skeleton_layout"]["bones"]) == \
        sorted(skeleton2.BONE_NAMES_V2)


def test_the_stage_refuses_the_kairo_blockout_today(kairo_weighted):
    """The honest end-to-end answer: a spec-driven Kairo does NOT
    build yet, and the reason is two product questions, not a bug."""
    spec = _spec(module=KAIRO, crown_rung="K-CROWN-C")
    verdict = head_stage.head_stage_preflight(spec, kairo_weighted)
    assert verdict["status"] == "REFUSED"
    assert set(verdict["unreconciled"]) == {
        "spec_body_vector_drives_the_mesh",
        "declared_height_is_honoured"}


def test_the_refusal_names_both_reasons(kairo_weighted):
    spec = _spec(module=KAIRO, crown_rung="K-CROWN-C")
    with pytest.raises(head_stage.HeadStageError) as excinfo:
        head_stage.head_stage_layout(spec, kairo_weighted)
    message = str(excinfo.value)
    assert "spec_body_vector_drives_the_mesh" in message
    assert "declared_height_is_honoured" in message


def test_the_spec_body_vector_really_is_ignored(kairo_weighted):
    """Not an opinion: the welded mesh is the APPROVED Beeruz body.
    A spec selecting a Kairo head today would get Lord Beeruz's BODY
    with Kairo's head, whatever its own `body` block said."""
    from builder.v2 import body_presets
    assert kairo_weighted["body_vector"] == \
        body_presets.resolve_approved_body()


def test_the_welded_mesh_needs_its_own_armature(kairo_weighted):
    """Why the head branch cannot sit between `armature` and `body`:
    the armature `build_v2` builds today is nowhere near the one these
    weights belong to."""
    spec = _spec(module=KAIRO, crown_rung="K-CROWN-C")
    spec_layout = skeleton2.compute_layout_v2(spec["body"])
    fitted = kairo_weighted["skeleton_layout"]
    worst = max(
        abs(fitted["bones"][b]["head"][i] - spec_layout["bones"][b]["head"][i])
        for b in skeleton2.BONE_NAMES_V2 for i in range(3))
    assert worst > 0.5, (
        "if these two armatures ever agree, this test is the stale side "
        "and the head stage's layout choice must be re-derived")


# ---------------------------------------------------------------------------
# The crown and the declared height are COUPLED
# ---------------------------------------------------------------------------

def test_the_undecided_rung_moves_the_measured_height():
    """`inspect2.body_height_exact` measures max(v.z). For a character
    whose signature feature grows ABOVE the skull, that is the crown
    tip — so it moves with the rung Gary has not picked yet. One
    `height_m` cannot satisfy all five, which means pinning it would
    answer GD-K-4 through the back door."""
    tops, skulls = [], []
    for rung in head_presets.crown_rung_ids(KAIRO):
        avatar = beeruz_assembly.build_beeruz_avatar(
            head_module=head_presets.resolve_head_module(KAIRO),
            head_params=head_presets.resolve_head_params(KAIRO, rung),
            with_weights=False)
        tops.append(max(v[2] for v in avatar["verts"]))
        skulls.append(max(z for (_x, _y, z), region
                          in zip(avatar["verts"], avatar["regions"])
                          if region != "crown_growth"))
    assert len(set(round(t, 6) for t in tops)) == 5, "each rung differs"
    assert tops == sorted(tops)
    assert len(set(round(s, 6) for s in skulls)) == 1, \
        "the SKULL top is constant — only the crown moves"
    assert (max(tops) - min(tops)) * 1000 > 15.0


# ---------------------------------------------------------------------------
# The report may never lose the open decision
# ---------------------------------------------------------------------------

def test_the_report_carries_the_open_decision(kairo_weighted, kairo_request):
    spec = _spec(module=KAIRO, crown_rung="K-CROWN-C")
    report = head_stage.head_stage_report(spec, kairo_weighted,
                                          kairo_request)
    assert report["crown_decision"] == "GD-K-4"
    assert report["crown_decision_decided"] is False
    assert report["crown_rung"] == "K-CROWN-C"
    assert report["preflight"]["status"] == "REFUSED"
    assert report["head_vertex_count"] > 1000
    assert report["skull_top_m"] < report["mesh_top_m"]


def test_the_report_records_the_finger_weighting_divergence(
        kairo_weighted, kairo_request):
    """`inspect2` checks `finger_bones_unweighted` against the M1A
    generic-body policy; the Beeruz weighting engine weights fingers.
    The report must SAY so rather than let inspect2 fail opaquely."""
    spec = _spec(module=KAIRO, crown_rung="K-CROWN-C")
    report = head_stage.head_stage_report(spec, kairo_weighted,
                                          kairo_request)
    assert report["finger_bones_weighted"], (
        "if this is ever empty, the inspect2 patch in "
        "docs/r9/KAIRO-HEAD-STAGE.md is no longer needed")
    assert set(report["finger_bones_weighted"]) <= \
        set(skeleton2.UNWEIGHTED_BONES_M1A)


# ---------------------------------------------------------------------------
# The feline heads must not have moved
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("module,mesh_hash,weights_hash", [
    (feline_head,
     "719f6bdf1f50941d766a9b3ca8b80f2e7fcb43922686e963614171aa7bd62456",
     "5b6f3ddff9f4a496034985a9bd3167a48168c85c0a3c7ba9204e401895b48204"),
    (feline_head2,
     "0023f660397dcf29b2cdb52a0cef26b00c43d91bc6eb4cc0ce64a645fe2f42a0",
     "25190cf33d193b8ed6b10bad586552b5500d528f385761a344799ec16a6e141c"),
])
def test_the_feline_weighted_paths_are_byte_identical(
        module, mesh_hash, weights_hash):
    """The pole accessor must be a pure refactor for every head that
    already worked. These digests were captured on the base commit,
    BEFORE the fix — see builds/_agents/k-headstage/fingerprints-BEFORE.json.

    WEIGHTS_HASH IS THE ONE THAT MATTERS. The pole fix touches only
    the weighted branch, so a mesh_hash alone would pass no matter
    what the fix did to the weights; both are asserted so the test
    cannot be satisfied by the half it does not exercise."""
    avatar = beeruz_assembly.build_beeruz_avatar(head_module=module)
    fingerprint = beeruz_assembly.fingerprint(avatar)
    assert fingerprint["weights_hash"] == weights_hash
    assert fingerprint["mesh_hash"] == mesh_hash
