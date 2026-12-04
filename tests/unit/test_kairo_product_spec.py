"""K2 battery: KAIRO product and build specification.

Proves: the product spec validates against the schema K2 added; it
cites the K1 reference GENERATION and the citation still matches the
manifest, so a re-rendered sheet makes the spec visibly stale rather
than quietly wrong; the FOUR-DIGIT invariant holds across all three
structures K2 authored and they agree with each other rather than
with one restated constant; the digit count is recorded as coming
from the FACTORY INVARIANT and not from a reference sheet, because
Kairo's canon says nothing about hands; every ``blocked_on`` names a
decision that exists and every open decision blocks something, so no
section can look finished while it waits on the owner; every feature
sits in exactly one bucket and no identity-critical feature was
demoted out of v1; every platform budget row cites a rule that is
really in the current snapshot AT THE CONFIDENCE CLASS THE SPEC
CLAIMS, and only OFFICIAL rows are marked citable as a VRChat limit;
the build DAG is a real graph; and K1's ingestion and every Zyvrax
contract were left alone.

There is no geometry assertion here because K2 produced no geometry.
A test that pretended otherwise would be asserting a property this
slice does not have.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

SPEC = REPO_ROOT / "specs" / "kairo" / "product.json"
SPEC_SCHEMA = REPO_ROOT / "schema" / "af-avatar-product-spec-1.schema.json"
BLOCKOUT = REPO_ROOT / "specs" / "kairo" / "blockout.json"
ANATOMY = REPO_ROOT / "contracts" / "anatomy" / "kairo.json"
HAND = REPO_ROOT / "contracts" / "hands" / "kairo.json"
MOTION = REPO_ROOT / "contracts" / "motion" / "vrchat-humanoid-hand-4.json"
PAW = REPO_ROOT / "contracts" / "motion" / "vrchat-humanoid-paw-4.json"
REF_MANIFEST = (REPO_ROOT / "assets" / "reference" / "kairo"
                / "MANIFEST.json")
BRIEF = REPO_ROOT / "briefs" / "kairo.md"
DOC_SPEC = REPO_ROOT / "docs" / "k2" / "KAIRO-PRODUCT-SPEC.md"
DOC_NIX = REPO_ROOT / "docs" / "k2" / "KAIRO-NIX-SUBSYSTEM.md"

#: The K1 pin. Restated here so a silent re-point of the spec at a
#: different generation is a failure, and cross-checked against the
#: manifest below so this constant cannot drift on its own either.
GENERATION_ID = "kairo-ref-f282bfcbb5d452b9"
GENERATION_DIGEST = ("f282bfcbb5d452b91abf9946300cbc051ee6ec27bf25"
                     "234a218618a69a9189a2")

#: The factory-wide product decision. Same tuple
#: tests/unit/motion/test_four_digit_invariant.py names.
FACTORY_DIGITS = ("Thumb", "Index", "Middle", "Little")
FACTORY_JOINTS = ("Proximal", "Intermediate", "Distal")
RING_SLOTS = tuple(
    f"{side}Ring{joint}"
    for side in ("Left", "Right")
    for joint in FACTORY_JOINTS
)

#: The five decisions K1 recorded and refused to resolve. K2 must not
#: have resolved any of them either.
K1_DECISIONS = ("GD-K-1", "GD-K-2", "GD-K-3", "GD-K-4", "GD-K-5")

BUCKETS = ("SHIP_V1", "POST_LAUNCH_V1_1", "FUTURE")

PALETTE_HEX = ("#0A0B0F", "#20222A", "#777C89", "#E6E1D7", "#B7FF2A")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def spec() -> dict:
    return _load(SPEC)


def _walk(node, key: str):
    """Every value stored under `key`, anywhere in the document."""
    found = []
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key:
                found.append(value)
            found.extend(_walk(value, key))
    elif isinstance(node, list):
        for item in node:
            found.extend(_walk(item, key))
    return found


# --------------------------------------------------------------------
# The spec is a real document against a real schema
# --------------------------------------------------------------------

def test_spec_validates_against_its_schema(spec):
    import jsonschema
    schema = _load(SPEC_SCHEMA)
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(spec, schema)


def test_blockout_validates_through_the_factory_validator():
    """The body blockout is an ordinary avatar-spec/0.2.0 input, not a
    second parallel format."""
    from factory.validate import validate_spec_data
    data = _load(BLOCKOUT)
    assert data["spec_version"] == "0.2.0"
    assert validate_spec_data(data) == []


def test_blockout_declares_itself_provisional_in_its_own_name():
    """The provisional status has to travel with the artifact. A
    generator input whose caveat lives only in a doc is a number
    somebody will run."""
    data = _load(BLOCKOUT)
    assert "PROVISIONAL" in data["avatar"]["name"]
    assert "GD-K-2" in data["avatar"]["name"]


def test_blockout_invents_no_proportion_multiplier():
    """Canon establishes slim, masculine and tall -- which `build`,
    `figure` and `height_m` already carry. Every other multiplier
    staying at 1.0 is a refusal to invent a number nobody drew."""
    body = _load(BLOCKOUT)["body"]
    assert body["build"] == "slim"
    assert body["figure"] == "masculine"
    assert body["height_m"] == 1.875
    for key in ("head_scale", "shoulder_width", "chest", "waist",
                "hip_width", "arm_length", "leg_length"):
        assert body[key] == 1.0, key


# --------------------------------------------------------------------
# Provenance: the spec is bound to K1's reference generation
# --------------------------------------------------------------------

def test_spec_cites_the_reference_generation_and_it_still_matches(spec):
    """An id nobody can check against the source proves nothing."""
    gen = spec["canon"]["reference_generation"]
    assert gen["id"] == GENERATION_ID
    assert gen["digest"] == GENERATION_DIGEST
    assert gen["file_count"] == 7

    manifest = _load(REF_MANIFEST)["generation"]
    assert gen["id"] == manifest["id"]
    assert gen["digest"] == manifest["digest"]
    assert gen["file_count"] == manifest["file_count"]


def test_spec_carries_the_canon_authority_and_the_barred_sheet(spec):
    canon = spec["canon"]
    assert canon["brief"] == "briefs/kairo.md"
    assert "Kairo5.png" in canon["authority"]["proportions_and_silhouette"]
    assert "Kairo6.png" in canon["authority"][
        "costume_construction_and_materials"]
    assert "Kairo7.png" in canon["authority"]["product_targets_and_rig"]
    barred = " ".join(canon["barred_from_geometry"])
    assert "Kairo3.png" in barred
    assert "SECONDARY" in barred


def test_palette_is_the_canon_palette_and_the_signature_is_pinned(spec):
    palette = spec["identity"]["palette"]
    assert tuple(row["hex"] for row in palette) == PALETTE_HEX
    signature = [row for row in palette if row["hex"] == "#B7FF2A"]
    assert len(signature) == 1
    assert signature[0]["name"] == "Acid Green"
    assert signature[0]["may_vary"] is False, (
        "a SIGNATURE colour a recolour menu can change is not a "
        "signature")
    assert all(row["may_vary"] is True for row in palette
               if row["hex"] != "#B7FF2A")


def test_the_docs_exist_and_cite_the_generation():
    for path in (DOC_SPEC, DOC_NIX):
        text = path.read_text(encoding="utf-8")
        assert GENERATION_ID in text, path.name
    text = DOC_SPEC.read_text(encoding="utf-8")
    assert GENERATION_DIGEST in text.replace("\n", "")


# --------------------------------------------------------------------
# FOUR DIGITS -- the invariant, across everything K2 authored
# --------------------------------------------------------------------

def test_product_spec_declares_exactly_four_digits(spec):
    hands = spec["hands"]
    assert hands["digit_count"] == 4
    assert tuple(hands["digits"]) == FACTORY_DIGITS
    assert tuple(hands["joints"]) == FACTORY_JOINTS
    assert "Ring" not in hands["digits"]
    assert hands["thumb_opposable"] is True
    assert tuple(hands["unmapped_humanoid_slots"]) == RING_SLOTS


def test_the_digit_count_is_recorded_as_the_factory_invariant(spec):
    """THE POINT OF THIS TEST. Kairo's canon says nothing about hands:
    the turnaround shows them relaxed and partly pocketed, the costume
    sheet has no hand flat, and the only sheet drawing an open hand is
    the SECONDARY effects render. So the spec must say the count came
    from the factory decision and NOT from a drawing, or a later
    reader will assume somebody drew it."""
    source = spec["hands"]["source_of_truth"]
    assert "test_four_digit_invariant" in source
    assert "HAND-SPECIFICATION" in source
    assert "Kairo3.png" in source
    lowered = source.lower()
    assert "not a reference sheet" in lowered
    assert "never a fifth" in lowered


def test_anatomy_hand_and_product_spec_agree_on_the_digits(spec):
    """Divergence across the three is the silent-five-finger failure.
    These compare the LIVE structures to each other."""
    from factory.motion import contracts, hand

    anatomy = contracts.load_anatomy(REPO_ROOT, "kairo")
    hand_contract = hand.load_contract(HAND)

    assert anatomy.digits() == FACTORY_DIGITS
    assert tuple(hand.digit_names(hand_contract)) == FACTORY_DIGITS
    assert tuple(spec["hands"]["digits"]) == anatomy.digits()

    for digit in FACTORY_DIGITS:
        assert anatomy.joints(digit) == FACTORY_JOINTS, digit

    assert len(anatomy.humanoid_slots()) == 24
    assert not any("Ring" in slot for slot in anatomy.humanoid_slots())
    assert hand_contract["unity_humanoid"]["finger_slots_filled"] == 24
    assert hand_contract["unity_humanoid"]["ring_slots_filled"] == 0
    assert hand_contract["unity_humanoid"][
        "expected_unmapped_ring_slots"] == 6


def test_the_unmapped_slots_are_cited_not_copied(spec):
    """The contract carries the reason; another file carries the list.
    Kairo has no build manifest yet, so the cite points at the hand
    contract -- and the contract says so, and says the cite moves to
    manifests/kairo.json the moment one exists."""
    from factory.motion import contracts

    raw = _load(ANATOMY)["unmapped_slots"]
    assert "LeftRingProximal" not in json.dumps(raw), (
        "the contract has copied the slot list instead of citing it")
    assert raw["cite"].startswith("contracts/hands/kairo.json#/")
    assert "manifests/kairo.json" in raw["why"], (
        "the temporary cite target must name what replaces it")
    assert raw["expected_count"] == 6

    anatomy = contracts.load_anatomy(REPO_ROOT, "kairo")
    resolved = anatomy.unmapped_slots(REPO_ROOT)
    assert resolved == RING_SLOTS
    assert tuple(spec["hands"]["unmapped_humanoid_slots"]) == resolved


def test_kairo_does_not_inherit_the_zyvrax_paw():
    """Four digits is the FACTORY's identity. The non-opposable paw is
    Zyvrax's anatomy, and inheriting his NOT_APPLICABLE would exempt
    Kairo from the one gate that proves a hand can hold something."""
    from factory.motion import contracts, hand

    anatomy = contracts.load_anatomy(REPO_ROOT, "kairo")
    assert anatomy.motion_archetype == "vrchat-humanoid-hand-4"
    assert anatomy.motion_archetype != "vrchat-humanoid-paw-4"
    assert anatomy.digit_spec("Thumb")["opposable"] is True
    for finger in ("Index", "Middle", "Little"):
        assert anatomy.digit_spec(finger)["opposable"] is False

    hand_contract = hand.load_contract(HAND)
    assert hand_contract["thumb"]["opposable"] is True
    # Zyvrax's millimetres are HIS. Kairo states proportions instead.
    targets = hand_contract["anatomy_targets"]
    assert targets["palm_length_mm_reference"] is None
    assert "fraction_of_palm" in json.dumps(targets)


def test_the_new_motion_archetype_requires_thumb_opposition():
    from factory.motion import contracts, hand

    motion = contracts.load_motion(REPO_ROOT, "vrchat-humanoid-hand-4")
    data = _load(MOTION)
    assert "thumb_opposition" in data["required_gates"]
    assert data["not_applicable"] == [], (
        "an empty not_applicable list is the whole point of this "
        "archetype")
    # The gate set builds, which is what proves every gate id exists.
    gate_set = motion.gate_set()
    assert "thumb_opposition" in gate_set.required
    assert "thumb_opposition" not in gate_set.not_applicable
    # And the humanoid waiver lint has nothing to complain about.
    assert hand.lint_humanoid_thumb_waiver(data) == []


def test_the_archetype_is_the_paw_list_plus_exactly_one_gate():
    """A new archetype is a new contract, not a new set of opinions.
    Deviating further would be inventing differences between two
    four-digit hands on no evidence."""
    new = _load(MOTION)
    paw = _load(PAW)
    assert set(new["required_sweeps"]) == set(paw["required_sweeps"])
    added = set(new["required_gates"]) - set(paw["required_gates"])
    removed = set(paw["required_gates"]) - set(new["required_gates"])
    assert added == {"thumb_opposition"}, added
    assert removed == set(), removed


def test_anatomy_and_motion_contracts_load_as_a_pair():
    from factory.motion import contracts
    anatomy, motion = contracts.load_pair(REPO_ROOT, "kairo")
    assert anatomy.avatar_id == "kairo"
    assert motion.contract_id == "vrchat-humanoid-hand-4"


def test_stature_is_declared_but_honestly_unmeasured():
    """Declared before the mesh exists so nothing measures Kairo to
    his ornament by default -- and NOT filled with a plausible number,
    because there is nothing to measure yet."""
    from factory.motion import contracts
    anatomy = contracts.load_anatomy(REPO_ROOT, "kairo")
    stature = anatomy.stature()
    assert stature["declared"] is True
    assert stature["datum"] == "crown"
    assert set(stature["excludes"]) == {"Crown", "Hair"}
    assert anatomy.stature_m() is None
    assert anatomy.viewpoint(REPO_ROOT) == {"declared": False}


# --------------------------------------------------------------------
# Open owner decisions are named, never defaulted
# --------------------------------------------------------------------

def test_every_blocked_on_names_a_decision_that_exists(spec):
    known = {row["id"] for row in spec["blocked_decisions"]}
    referenced = set()
    for block in _walk(spec, "blocked_on"):
        assert isinstance(block, list) and block, block
        referenced.update(block)
    assert referenced, "the spec claims nothing is blocked"
    assert referenced <= known, sorted(referenced - known)


def test_every_open_decision_actually_blocks_something(spec):
    """A decision that blocks nothing is a question, not a blocker."""
    referenced = set()
    for block in _walk(spec, "blocked_on"):
        referenced.update(block)
    for row in spec["blocked_decisions"]:
        assert row["blocks"], row["id"]
        assert row["id"] in referenced, (
            f"{row['id']} is declared blocking but no section names it")


def test_the_five_k1_decisions_are_present_and_still_open(spec):
    """K1 recorded five and refused to resolve them. K2 must not have
    resolved one by picking a plausible default."""
    rows = {row["id"]: row for row in spec["blocked_decisions"]}
    for decision in K1_DECISIONS:
        assert decision in rows, decision
        assert rows[decision]["status"] == "OPEN", decision
        assert rows[decision]["owner"] == "Gary Barrios", decision
        assert "decision" not in rows[decision], decision
        assert len(rows[decision]["why_not_defaulted"]) >= 20


def test_the_new_quest_rank_decision_is_flagged_as_new(spec):
    """Constraint: a signature visual is never silently demoted to
    make a budget. Kairo cannot reach mobile Good, so the deviation
    from the standing 10k policy is escalated rather than absorbed."""
    rows = {row["id"]: row for row in spec["blocked_decisions"]}
    assert "GD-KQ-1" in rows
    row = rows["GD-KQ-1"]
    assert row["status"] == "OPEN"
    assert "RAISED BY K2" in row["question"]
    assert any("mobile.bones.good" in e for e in row["evidence"])
    assert "platform_profiles.quest.rank_target" in row["blocks"]


def test_the_open_decisions_the_brief_named_block_the_right_things(spec):
    """Each of Gary's five holds up the section it actually decides."""
    rows = {row["id"]: " ".join(row["blocks"])
            for row in spec["blocked_decisions"]}
    assert "tail" in rows["GD-K-1"]
    assert "boots.platform_height_mm" in rows["GD-K-2"]
    assert "base_layer" in rows["GD-K-3"]
    assert "crown" in rows["GD-K-4"]
    assert "ingest_reference" in rows["GD-K-5"]


def test_the_ambiguities_found_here_are_recorded_with_a_reading(spec):
    ambiguities = {row["id"]: row for row in spec["ambiguities"]}
    assert len(ambiguities) >= 7
    for row in ambiguities.values():
        assert row["working_reading"], row["id"]
        assert row["found_by"] == "K2"
    # The stature reading is the one with a known precedent behind it.
    assert "187.5" in ambiguities["K2-A1"]["what"]


# --------------------------------------------------------------------
# Features: one bucket each, identity never demoted
# --------------------------------------------------------------------

def test_every_feature_is_in_exactly_one_known_bucket(spec):
    ids = [row["feature_id"] for row in spec["features"]]
    assert len(ids) == len(set(ids)), "duplicate feature_id"
    for row in spec["features"]:
        assert row["bucket"] in BUCKETS, row["feature_id"]
        assert row["platforms"], row["feature_id"]
        assert set(row["platforms"]) <= {"pc", "quest"}


def test_no_identity_critical_feature_was_demoted_out_of_v1(spec):
    """The visual identity is never downgraded. If shipping one in v1
    were infeasible it would be an owner decision, not a quiet move to
    a later bucket -- so a non-v1 identity-critical feature fails."""
    demoted = [row["feature_id"] for row in spec["features"]
               if row.get("identity_critical") and row["bucket"] != "SHIP_V1"]
    assert demoted == [], demoted


def test_the_identity_critical_features_are_the_canon_ones(spec):
    critical = {row["feature_id"] for row in spec["features"]
                if row.get("identity_critical")}
    # MASTER MODEL on Kairo7.png: silhouette, face identity, crown,
    # coat, tail, Nix. The features carrying those must be marked.
    assert {"TAIL-PHYSICS", "HAIR-COAT-PHYSICS", "NIX-TOGGLE",
            "VOID-FISSURE-EMISSIVE", "VOID-AWAKENING-STATE"} <= critical


def test_every_feature_dependency_names_a_real_feature(spec):
    ids = {row["feature_id"] for row in spec["features"]}
    for row in spec["features"]:
        for dep in row.get("depends_on") or []:
            assert dep in ids, (row["feature_id"], dep)


def test_quest_only_omissions_are_argued_not_silent(spec):
    """A v1 feature that is PC-only must say why in its own `why`, and
    the Quest profile must carry a by-design difference covering it."""
    quest_differences = json.dumps(
        spec["platform_profiles"]["quest"]["by_design_differences"])
    for row in spec["features"]:
        if row["bucket"] != "SHIP_V1":
            continue
        if row["platforms"] == ["pc"]:
            assert len(row["why"]) >= 40, row["feature_id"]
    assert "Q-FX-1" in quest_differences
    assert "Q-NIX-1" in quest_differences


# --------------------------------------------------------------------
# Platform numbers come from the snapshot, with their class attached
# --------------------------------------------------------------------

def _budget_rows(spec):
    for platform, profile in spec["platform_profiles"].items():
        for row in profile["budgets"]:
            yield platform, row


def test_every_cited_rule_exists_in_the_current_snapshot(spec):
    """PLATFORM NUMBERS COME FROM THE SNAPSHOT, NOT FROM MEMORY."""
    from factory.vrchat import rules as R
    snapshot = R.latest(REPO_ROOT)
    for platform, row in _budget_rows(spec):
        rule = R.rule(snapshot, row["rule_id"])
        assert rule.confidence == row["confidence"], (
            platform, row["rule_id"], rule.confidence, row["confidence"])


def test_every_cited_bound_matches_the_snapshot_value(spec):
    from factory.vrchat import rules as R
    snapshot = R.latest(REPO_ROOT)
    for platform, row in _budget_rows(spec):
        rule = R.rule(snapshot, row["rule_id"])
        if not rule.is_bound or rule.unbounded:
            continue
        assert float(row["target"]) == float(rule.maximum), (
            platform, row["rule_id"], row["target"], rule.maximum)


def test_only_official_rows_are_marked_citable(spec):
    """`compliance_claim` refuses to let a DERIVED or
    ENGINEERING_POLICY row be reported as a published VRChat limit.
    The spec must not claim otherwise on its own paper."""
    for platform, row in _budget_rows(spec):
        expected = row["confidence"] == "OFFICIAL"
        assert row["citable_as_vrchat_limit"] is expected, (
            platform, row["rule_id"])


def test_a_rank_target_is_always_our_policy_never_a_vrchat_limit(spec):
    for name, profile in spec["platform_profiles"].items():
        assert profile["rank_target_class"] == "ENGINEERING_POLICY", name
        claim = profile["rank_is_not_an_upload_block"]
        assert claim["rule_id"] == "enforcement.mobile.rank_blocks_upload"
        assert claim["confidence"] == "DERIVED"
        assert len(claim["what_it_actually_costs"]) >= 20


def test_the_quest_profile_states_the_visibility_consequence(spec):
    """A rank is NOT an upload block. What mobile has is a minimum
    displayed rank of Medium that cannot be disabled, so a Poor avatar
    uploads fine and is invisible to default mobile viewers. The spec
    must say that, in those terms, or it will be read as enforcement."""
    from factory.vrchat import rules as R
    snapshot = R.latest(REPO_ROOT)
    assert R.rule(snapshot, "mobile.min_displayed_rank.default").value \
        == "Medium"
    assert R.rule(
        snapshot, "mobile.min_displayed_rank.can_be_disabled").value is False
    assert R.rule(
        snapshot, "enforcement.mobile.rank_blocks_upload").value is False

    quest = spec["platform_profiles"]["quest"]
    cost = quest["rank_is_not_an_upload_block"]["what_it_actually_costs"]
    assert "not an upload block" in cost
    assert "Medium" in cost
    assert quest["rank_target"] == "Medium"


def test_the_derived_and_policy_triangle_rows_are_not_laundered(spec):
    """Two rows exist precisely to be reported as ours: the DERIVED
    visibility ceiling and the ENGINEERING_POLICY factory target."""
    rows = {row["rule_id"]: row
            for _, row in _budget_rows(spec)}
    derived = rows["mobile.design_target.triangles"]
    assert derived["confidence"] == "DERIVED"
    assert derived["citable_as_vrchat_limit"] is False

    policy = rows["policy.quest.commercial_target.triangles"]
    assert policy["confidence"] == "ENGINEERING_POLICY"
    assert policy["citable_as_vrchat_limit"] is False
    assert "GD-KQ-1" in policy["why"], (
        "the standing policy Kairo does not meet must point at the "
        "owner decision, not be quietly dropped")


def test_the_quest_budget_module_agrees_the_packs_are_not_citable():
    """Not a restatement: the runtime module is asked, so a future
    snapshot that reclassified a row would break this."""
    from factory.vrchat import quest_budget as Q
    from factory.vrchat import rules as R
    snapshot = R.latest(REPO_ROOT)

    commercial = Q.commercial_target(snapshot)
    assert Q.compliance_claim(commercial)["citable_as_vrchat_limit"] \
        is False

    visibility = Q.visibility_ceiling(snapshot)
    assert Q.compliance_claim(visibility)["citable_as_vrchat_limit"] \
        is False

    # And Poor is refused as a build target outright.
    with pytest.raises(Q.QuestBudgetError):
        Q.assert_usable_build_target(Q.rank_budget(snapshot, "poor"))


def test_quest_is_designed_not_subtracted(spec):
    """Every by-design difference must say how the character still
    reads. A difference with no answer there is a subtraction wearing
    a design word."""
    quest = spec["platform_profiles"]["quest"]
    diffs = quest["by_design_differences"]
    assert len(diffs) >= 5
    ids = [row["id"] for row in diffs]
    assert len(ids) == len(set(ids))
    for row in diffs:
        assert len(row["identity_preserved_by"]) >= 40, row["id"]
        assert len(row["why"]) >= 20, row["id"]
    assert "DESIGNED, NOT SUBTRACTED" in quest["edition"].upper()


def test_the_forbidden_android_components_are_cited_and_answered(spec):
    from factory.vrchat import rules as R
    snapshot = R.latest(REPO_ROOT)
    forbidden = spec["platform_profiles"]["quest"]["forbidden_components"]
    assert len(forbidden) >= 6
    for row in forbidden:
        rule = R.rule(snapshot, row["rule_id"])
        assert rule.value is False, row["rule_id"]
        assert row["kairo_consequence"], row["component"]


def test_cross_platform_identity_rules_are_carried_on_both_profiles(spec):
    for name, profile in spec["platform_profiles"].items():
        cited = {row["rule_id"] for row in profile["cross_platform_rules"]}
        assert "android.cross_platform.same_blueprint_id" in cited, name
        assert "avatar.missing_platform_build.shows_impostor" in cited, name
    quest = {row["rule_id"] for row in
             spec["platform_profiles"]["quest"]["cross_platform_rules"]}
    assert "android.cross_platform.armature_path_identical" in quest, (
        "the rule that forces the mobile rig to be a component "
        "decimation rather than a smaller skeleton")


def test_no_parameter_memory_number_is_quoted_as_a_limit(spec):
    """The snapshot carries no expression-parameter-memory row, so the
    spec states the parameter LIST and no bit budget. Quoting a
    remembered figure is the folklore rules.py exists to replace."""
    from factory.vrchat import rules as R
    snapshot = R.latest(REPO_ROOT)
    with pytest.raises(R.RulesError):
        R.rule(snapshot, "avatar.expression_parameters.memory")
    note = spec["void_systems"]["parameters"]["budget_note"]
    assert "NOT in contracts/vrchat" in note
    assert "SDK build report" in note


# --------------------------------------------------------------------
# The Void systems are machinery before they are effects
# --------------------------------------------------------------------

def test_the_awakening_is_a_state_machine_with_a_reset(spec):
    awakening = spec["void_systems"]["void_awakening"]
    states = [row["state"] for row in awakening["states"]]
    assert states == ["SEALED", "FRACTURING", "AWAKENED", "SEALING"]
    assert "SEALED" in awakening["reset_rule"]
    assert awakening["kind"].startswith("animator-driven state")
    order = spec["void_systems"]["authoring_order"]
    assert "FUNCTIONAL FIRST" in order


def test_the_continuous_ramp_is_not_synced(spec):
    params = spec["void_systems"]["parameters"]
    synced = {row["name"] for row in params["synced"]}
    local = {row["name"] for row in params["local_only"]}
    assert "Kairo/Void/Awaken" in synced
    assert "Kairo/Void/Intensity" in local
    assert "Kairo/Void/Intensity" not in synced


def test_void_link_ships_the_reading_the_canon_actually_states(spec):
    link = spec["void_systems"]["void_link"]
    assert "Kairo-to-Nix" in link["v1_reading"]
    p2p = [row for row in spec["features"]
           if row["feature_id"] == "VOID-LINK-P2P"]
    assert p2p and p2p[0]["bucket"] == "FUTURE"


# --------------------------------------------------------------------
# Nix
# --------------------------------------------------------------------

def test_nix_is_specified_as_a_reusable_subsystem(spec):
    nix = spec["companion"]
    assert nix["name"] == "Nix"
    assert nix["scale"]["height_cm"] == 40
    assert nix["embedded_for_v1"] is True
    boundary = nix["subsystem_boundary"]
    assert len(boundary["what_makes_it_reusable"]) >= 5
    assert boundary["extraction_is"].startswith("POST_LAUNCH_V1_1")


def test_nix_ships_the_flagship_behaviour_set(spec):
    states = {row["state"] for row in spec["companion"]["behaviour_states"]}
    assert {"DISMISSED", "SHOULDER", "FOLLOW", "ORBIT", "PERCH",
            "SLEEP", "MERGED"} <= states
    interactions = {row["interaction"]
                    for row in spec["companion"]["interactions"]}
    assert any("POKE" in name for name in interactions)
    assert any("PET" in name for name in interactions)
    assert any("SUMMON" in name for name in interactions)
    assert any("MERGE" in name for name in interactions)
    assert spec["companion"]["idle_personality"]["pool_size_v1"] == 4


def test_nix_never_gates_the_base_body(spec):
    """A companion that delays the avatar is a scheduling defect."""
    nodes = {row["node_id"]: row for row in spec["build_dag"]["nodes"]}
    assert nodes["nix_mesh"]["depends_on"] == ["product_spec"]
    for node_id in ("blockout_body", "retopo", "skeleton_core", "weights"):
        assert "nix_mesh" not in nodes[node_id]["depends_on"], node_id
        assert "nix_rig" not in nodes[node_id]["depends_on"], node_id


# --------------------------------------------------------------------
# The build DAG is a graph, and effects come after behaviour
# --------------------------------------------------------------------

def test_the_build_dag_is_a_real_graph(spec):
    nodes = {row["node_id"]: row for row in spec["build_dag"]["nodes"]}
    assert len(nodes) == len(spec["build_dag"]["nodes"])
    for row in spec["build_dag"]["nodes"]:
        for dep in row["depends_on"]:
            assert dep in nodes, (row["node_id"], dep)

    # Topological sort: a cycle means no build order exists.
    ordered, remaining = [], dict(nodes)
    while remaining:
        ready = [n for n, row in remaining.items()
                 if all(d in ordered for d in row["depends_on"])]
        assert ready, f"cycle among {sorted(remaining)}"
        for name in sorted(ready):
            ordered.append(name)
            del remaining[name]
    assert ordered[0] == "ingest_reference"
    assert ordered[-1] == "release_gate"


def test_effects_branch_after_functional_behaviour(spec):
    """Do not start with expensive VFX."""
    nodes = {row["node_id"]: row for row in spec["build_dag"]["nodes"]}
    assert "animator_void" in nodes["fx_pc"]["depends_on"]
    assert "fx_pc" not in nodes["animator_void"]["depends_on"]


def test_the_release_gate_waits_on_both_certificates(spec):
    nodes = {row["node_id"]: row for row in spec["build_dag"]["nodes"]}
    gate = nodes["release_gate"]
    assert {"qa_pc", "qa_quest", "rank_measurement",
            "motion_certificate", "hand_certificate"} <= set(
                gate["depends_on"])


# --------------------------------------------------------------------
# QA matrix
# --------------------------------------------------------------------

def test_the_seven_director_qa_rows_are_all_present_and_blocking(spec):
    director = [row for row in spec["qa_matrix"]
                if row.get("from_director_qa")]
    assert len(director) == 7
    ids = {row["check_id"] for row in director}
    assert ids == {"QA-VIEWPOINT", "QA-HANDS", "QA-VISEMES",
                   "QA-CONTACTS", "QA-MENU-RESET", "QA-CLIPPING",
                   "QA-RANK"}
    for row in director:
        assert row["blocking"] is True, row["check_id"]


def test_the_derived_qa_rows_cover_the_failures_that_have_happened(spec):
    ids = {row["check_id"] for row in spec["qa_matrix"]}
    assert {"QA-FOUR-DIGIT", "QA-SILHOUETTE", "QA-ARMATURE-PARITY",
            "QA-STATURE-DATUM", "QA-IMPOSTOR"} <= ids


def test_qa_rows_are_unique_and_name_a_method(spec):
    ids = [row["check_id"] for row in spec["qa_matrix"]]
    assert len(ids) == len(set(ids))
    for row in spec["qa_matrix"]:
        assert len(row["method"]) >= 5, row["check_id"]
        assert set(row["platforms"]) <= {"pc", "quest"}


# --------------------------------------------------------------------
# K2 disturbed nothing it does not own
# --------------------------------------------------------------------

def test_the_k1_ingestion_was_not_disturbed():
    manifest = _load(REF_MANIFEST)
    assert len(manifest["files"]) == 7
    assert manifest["generation"]["id"] == GENERATION_ID
    assert manifest["files"]["Kairo3.png"]["classification"] == "SECONDARY"
    brief = BRIEF.read_text(encoding="utf-8")
    assert "NO GEOMETRY, NO RIG, NO SPEC" in brief
    assert "GARY DECIDES" in brief


def test_zyvrax_left_the_paw_archetype_and_kairo_did_not_follow():
    """INVERTED by Gary's ruling 4 of 2026-09-04, deliberately.

    This asserted `zyvrax.motion_archetype == "vrchat-humanoid-paw-4"`,
    to catch K2 silently giving Zyvrax a gate "he was argued out of on
    measured evidence". Gary then argued him back INTO it: Zyvrax is a
    FOUR-DIGIT HUMANOID HAND -- one functional opposable thumb and
    three fingers -- and `thumb_opposition` is REQUIRED and must not be
    suppressed by the shared paw waiver.

    So the test's subject changed and its PURPOSE did not. It exists to
    stop one character's archetype decision leaking into another's, and
    the leak it now has to prevent runs the other way: Zyvrax moved, and
    the shared paw contract and every other character on it must NOT
    have moved with him. That is exactly the "smallest override without
    changing Kairo/Gumbo" the ruling asked for, asserted rather than
    assumed.
    """
    paw = _load(PAW)
    waived = [row["gate"] for row in paw["not_applicable"]]
    assert waived == ["thumb_opposition"], (
        "the SHARED paw archetype keeps its waiver; Zyvrax leaving it "
        "must not rewrite it for the characters still on it")
    assert paw["contract_id"] == "vrchat-humanoid-paw-4"

    from factory.motion import contracts
    zyvrax = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    assert zyvrax.motion_archetype == "vrchat-humanoid-hand-4", (
        "ruling 4 makes Zyvrax a four-digit humanoid HAND with "
        "thumb_opposition required")
    assert zyvrax.digits() == FACTORY_DIGITS, (
        "the archetype changed; the DIGIT COUNT did not, and four is "
        "four either way")


def test_the_spec_claims_nothing_about_a_build_that_does_not_exist(spec):
    assert spec["status"] == "AUTHORED_NOT_BUILT"
    out_of_scope = " ".join(spec["out_of_scope"])
    assert "implements nothing" in out_of_scope
    assert "NOT YET CLEARED" in out_of_scope
    assert "Marketing claims" in out_of_scope
