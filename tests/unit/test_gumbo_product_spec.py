"""G2 battery: DETECTIVE GUMBO GATOR product and build specification.

Proves: both specs validate -- the blockout through the factory
validator that will actually build it, the product spec against the
schema K2 added; the spec cites G1's reference GENERATION and the
citation still recomputes from the manifest, so a re-rendered sheet
makes the spec visibly stale rather than quietly wrong; NO PALETTE WAS
INVENTED, because neither reference file states a hex value and the one
hex this spec contains is a plainly-labelled provisional blockout grey;
all NINE of the owner decisions G1 recorded are present, OPEN and
UNDEFAULTED, and the fields they block are null rather than filled in;
the FOUR-DIGIT invariant holds across all three structures G2 authored
and they agree with each other rather than with one restated constant;
the hand is certified under the OPPOSABLE archetype and never under the
waived paw, because being an alligator is not evidence of a paw; the
stature is carried as a TARGET with measured false and no measurement
anywhere; every platform budget row cites a rule that is really in the
current snapshot AT THE CONFIDENCE CLASS THE SPEC CLAIMS, at the value
the snapshot states, and only OFFICIAL rows are marked citable; and
nothing in this lane asserts the sheet's QUEST: Good claim is reachable.

There is no geometry assertion here because G2 produced no geometry. A
test that pretended otherwise would be asserting a property this slice
does not have.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

SPEC = REPO_ROOT / "specs" / "gumbo-gator" / "product.json"
SPEC_SCHEMA = REPO_ROOT / "schema" / "af-avatar-product-spec-1.schema.json"
BLOCKOUT = REPO_ROOT / "specs" / "gumbo-gator" / "blockout.json"
ANATOMY = REPO_ROOT / "contracts" / "anatomy" / "gumbo-gator.json"
ANATOMY_SCHEMA = (REPO_ROOT / "schema"
                  / "af-anatomy-contract-1.schema.json")
HAND = REPO_ROOT / "contracts" / "hands" / "gumbo-gator.json"
MOTION = (REPO_ROOT / "contracts" / "motion"
          / "vrchat-humanoid-hand-4.json")
PAW = REPO_ROOT / "contracts" / "motion" / "vrchat-humanoid-paw-4.json"
REF_MANIFEST = (REPO_ROOT / "assets" / "reference" / "gumbo-gator"
                / "MANIFEST.json")
BRIEF = REPO_ROOT / "briefs" / "gumbo-gator.md"
DOC = REPO_ROOT / "docs" / "g2" / "GUMBO-PRODUCT-SPEC.md"

#: The G1 pin. Restated here so a silent re-point of the spec at a
#: different generation is a failure, and recomputed from the manifest
#: below so this constant cannot drift on its own either.
GENERATION_ID = "gumbo-gator-ref-2238c3147373e811"
GENERATION_DIGEST = ("2238c3147373e8115d92c4aad7a38cf535789949d068"
                     "25d78fe9c694f9a613dc")
PRIMARY_SHEET_SHA = ("4a78346245d312d4e6d5c3bd1064cd8c8d0f687f80bb"
                     "b8f24aec941c8827edc9")

#: The factory-wide product decision. Same tuple
#: tests/unit/motion/test_four_digit_invariant.py names.
FACTORY_DIGITS = ("Thumb", "Index", "Middle", "Little")
FACTORY_JOINTS = ("Proximal", "Intermediate", "Distal")
RING_SLOTS = tuple(
    f"{side}Ring{joint}"
    for side in ("Left", "Right")
    for joint in FACTORY_JOINTS
)

#: The nine decisions G1 recorded and refused to resolve, in the order
#: briefs/gumbo-gator.md lists them. G2 must not have resolved any.
G1_DECISIONS = (
    "GD-G-1",  # coat hue
    "GD-G-2",  # neckwear: cravat or bow tie
    "GD-G-3",  # footwear: open-toed or closed -> toes and toe bones
    "GD-G-4",  # tail dorsal spines
    "GD-G-5",  # the domino mask
    "GD-G-6",  # the 2.2 m stature
    "GD-G-7",  # tail segment count and reach
    "GD-G-8",  # bundle scope for the first build
    "GD-G-9",  # the illegible sash lettering
)

BUCKETS = ("SHIP_V1", "POST_LAUNCH_V1_1", "FUTURE")

HEX_RE = re.compile(r"#[0-9A-Fa-f]{6}\b")

#: The ONE hex this lane is allowed to contain: a neutral grey that is
#: the blockout material's colour and is not a Gumbo colour.
PROVISIONAL_GREY = "#808080"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def spec() -> dict:
    return _load(SPEC)


@pytest.fixture(scope="module")
def anatomy() -> dict:
    return _load(ANATOMY)


@pytest.fixture(scope="module")
def hand() -> dict:
    return _load(HAND)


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
# Both specs are real documents against real schemas
# --------------------------------------------------------------------

def test_product_spec_validates_against_its_schema(spec):
    import jsonschema
    schema = _load(SPEC_SCHEMA)
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(spec, schema)


def test_blockout_validates_through_the_factory_validator():
    """The body blockout is an ordinary avatar-spec/0.2.0 input, not a
    second parallel format. This is the same call `factory validate`
    makes, so a green here is the CLI's exit 0."""
    from factory.validate import validate_spec_data
    data = _load(BLOCKOUT)
    assert data["spec_version"] == "0.2.0"
    assert data["skeleton"] == "vrchat-humanoid-v2"
    assert validate_spec_data(data) == []


def test_the_product_spec_is_not_an_avatar_spec():
    """A product spec is deliberately NOT feedable to the body builder,
    and saying so mechanically stops somebody 'fixing' it by adding a
    spec_version until the CLI stops complaining."""
    from factory.validate import validate_spec_data
    assert "spec_version" not in _load(SPEC)
    assert validate_spec_data(_load(SPEC)) != []


def test_anatomy_contract_validates_against_its_schema(anatomy):
    import jsonschema
    jsonschema.validate(anatomy, _load(ANATOMY_SCHEMA))


def test_blockout_declares_itself_provisional_in_its_own_name():
    """The provisional status has to travel with the artifact. A
    generator input whose caveat lives only in a doc is a number
    somebody will run."""
    name = _load(BLOCKOUT)["avatar"]["name"]
    assert "PROVISIONAL" in name
    assert "GD-G-6" in name


def test_blockout_invents_no_proportion_multiplier():
    """Canon establishes heavy, masculine and tall -- which `build`,
    `figure` and `height_m` already carry. Every other multiplier
    staying at 1.0 is a refusal to invent a number nobody drew."""
    body = _load(BLOCKOUT)["body"]
    assert body["build"] == "broad"
    assert body["figure"] == "masculine"
    assert body["height_m"] == 2.2
    for key in ("head_scale", "shoulder_width", "chest", "waist",
                "hip_width", "arm_length", "leg_length"):
        assert body[key] == 1.0, key


# --------------------------------------------------------------------
# Provenance: the spec is bound to G1's reference generation
# --------------------------------------------------------------------

def test_spec_cites_the_reference_generation_and_it_still_matches(spec):
    manifest = _load(REF_MANIFEST)
    cited = spec["canon"]["reference_generation"]
    assert cited["id"] == GENERATION_ID
    assert cited["digest"] == GENERATION_DIGEST
    assert cited["file_count"] == 2
    assert cited["id"] == manifest["generation"]["id"]
    assert cited["digest"] == manifest["generation"]["digest"]
    assert cited["file_count"] == manifest["generation"]["file_count"]


def test_the_cited_generation_still_recomputes_from_the_file_hashes():
    """Not a restatement of the manifest: the id is recomputed from the
    two stored hashes by G1's own recipe, so re-rendering, adding or
    removing a sheet makes this spec's citation visibly stale."""
    manifest = _load(REF_MANIFEST)
    recipe = "".join(
        f"{name} {record['sha256']}\n"
        for name, record in sorted(manifest["files"].items())
    )
    digest = hashlib.sha256(recipe.encode("ascii")).hexdigest()
    assert digest == GENERATION_DIGEST
    assert f"gumbo-gator-ref-{digest[:16]}" == GENERATION_ID


def test_the_primary_sheet_is_the_authority_and_the_render_is_barred(spec):
    canon = spec["canon"]
    assert canon["brief"] == "briefs/gumbo-gator.md"
    assert canon["reference_manifest"] == (
        "assets/reference/gumbo-gator/MANIFEST.json")
    for question, answer in canon["authority"].items():
        assert "GumboGator" in answer, question
    barred = " ".join(canon["barred_from_geometry"])
    assert "GumboGator1.png" in barred
    assert "SECONDARY" in barred
    # the sheet's OWN hero illustration is barred too, which is the
    # trap peculiar to a set where one file carries everything
    assert "illustration" in barred
    # and the world he stands in is not part of him
    assert "MUDDY LANTERN" in barred


def test_the_doc_exists_and_cites_the_generation_and_the_sheet_hash():
    text = DOC.read_text(encoding="utf-8")
    assert GENERATION_ID in text
    assert PRIMARY_SHEET_SHA in text


# --------------------------------------------------------------------
# NO PALETTE WAS INVENTED
# --------------------------------------------------------------------

def test_neither_reference_states_a_colour_and_the_spec_says_so(spec):
    """The premise. G1 pinned it on the manifest and the brief; this
    asserts it independently so the premise cannot rot underneath the
    spec that depends on it."""
    assert HEX_RE.findall(REF_MANIFEST.read_text(encoding="utf-8")) == []
    assert HEX_RE.findall(BRIEF.read_text(encoding="utf-8")) == []
    colour_authority = spec["canon"]["authority"]["colour"]
    assert "NO NUMERIC PALETTE EXISTS" in colour_authority


def test_the_spec_contains_exactly_one_hex_and_it_is_labelled_provisional(spec):
    """A test asserts zero invented hex canon. The schema requires at
    least one palette row with a hex, so the ONE hex present is a
    neutral blockout grey that says in its own name that it is not a
    Gumbo colour."""
    found = HEX_RE.findall(SPEC.read_text(encoding="utf-8"))
    assert found == [PROVISIONAL_GREY], found

    palette = spec["identity"]["palette"]
    assert len(palette) == 1
    row = palette[0]
    assert row["hex"] == PROVISIONAL_GREY
    assert "PROVISIONAL" in row["name"]
    assert "NOT A GUMBO CANON COLOUR" in row["name"]
    assert "NO PALETTE" in row["role"] or "no palette" in row["role"]


def test_the_one_hex_is_a_neutral_grey_and_not_a_character_colour(spec):
    """Wine, violet, green, amber and gold are all things a lane could
    have guessed. A grey with equal channels is provably none of them,
    and it matches the blockout material byte for byte."""
    value = spec["identity"]["palette"][0]["hex"].lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    assert r == g == b, "the placeholder must be achromatic"

    material = _load(BLOCKOUT)["materials"][0]
    assert material["name"] == "blockout-grey"
    cr, cg, cb, alpha = material["base_color"]
    assert cr == cg == cb, "the blockout material must be achromatic too"
    assert alpha == 1.0
    assert round(cr * 255) == r


def test_the_doc_invents_no_palette_either():
    """Prose is where a derived colour would first be presented as
    canon; the ladder exists because prose outran evidence once."""
    found = HEX_RE.findall(DOC.read_text(encoding="utf-8"))
    assert found in ([], [PROVISIONAL_GREY]), found


def test_no_colour_value_hides_in_the_contracts():
    for path in (ANATOMY, HAND):
        assert HEX_RE.findall(path.read_text(encoding="utf-8")) == [], path


# --------------------------------------------------------------------
# The nine owner decisions are ABSENT, not defaulted
# --------------------------------------------------------------------

def test_all_nine_g1_decisions_are_present_and_still_open(spec):
    by_id = {d["id"]: d for d in spec["blocked_decisions"]}
    for gd in G1_DECISIONS:
        assert gd in by_id, f"{gd} is missing from the decision register"
        decision = by_id[gd]
        assert decision["status"] == "OPEN", gd
        assert decision["owner"] == "Gary Barrios", gd
        assert "decision" not in decision, (
            f"{gd} carries a decision key; this lane does not answer "
            f"the owner's questions")
        assert "decided_utc" not in decision, gd
        assert len(decision["why_not_defaulted"]) >= 20, gd
        assert decision["blocks"], gd


def test_no_blocked_decision_anywhere_was_quietly_answered(spec):
    """Not just the nine: NOTHING in this register is DECIDED. G2 is a
    specification lane and has no authority to close an owner item."""
    for decision in spec["blocked_decisions"]:
        assert decision["status"] == "OPEN", decision["id"]
        assert "decision" not in decision, decision["id"]


def test_the_fields_the_nine_decisions_block_are_null_not_filled(spec):
    """The real test of 'undefaulted': a decision can be marked OPEN
    while somebody quietly wrote a plausible value beside it."""
    assert spec["garments"]["outer_coat"]["hue"] is None          # GD-G-1
    assert spec["garments"]["neckwear"]["base_mesh"] is None      # GD-G-2
    assert spec["boots"]["construction"] is None                  # GD-G-3
    assert spec["boots"]["toes_modelled"] is None                 # GD-G-3
    assert spec["tail"]["dorsal_spines"] is None                  # GD-G-4
    assert spec["head"]["mask"]["geometry"] is None               # GD-G-5
    assert spec["head"]["mask"]["toggle"] is None                 # GD-G-5
    assert spec["rig"]["stature"]["measured"] is False            # GD-G-6
    assert spec["tail"]["segment_count"] is None                  # GD-G-7
    assert spec["tail"]["length_m"] is None                       # GD-G-7
    assert spec["accessories"]["held_props"] is None              # GD-G-8
    assert spec["companion"]["embedded_for_v1"] is None           # GD-G-8
    assert spec["garments"]["outer_coat"]["back_sash"]["text"] is None
    assert spec["materials"]["derivation"] is None                # GD-G-1
    assert spec["materials"]["slot_allocation"] is None           # GD-GP-1


def test_no_auxiliary_chain_guesses_a_bone_count(spec):
    """A plausible number written here becomes the budget nobody
    re-derived, and the tail count is an owner decision."""
    for chain in spec["rig"]["auxiliary_chains"]:
        assert chain["bone_count_pc"] is None, chain["chain_id"]
        assert chain["bone_count_quest"] is None, chain["chain_id"]


def test_both_footwear_branches_are_stated_rather_than_one_chosen(spec):
    """GD-G-3 decides whether toes exist. The spec parameterises it: a
    reader gets both branches and no default."""
    posture = spec["body"]["foot_posture"]
    assert "GD-G-3" in posture["blocked_on"]
    assert posture["branch_plantigrade"]
    assert posture["branch_digitigrade"]
    anatomy_notes = _load(ANATOMY)["notes"]
    assert "PLANTIGRADE" in anatomy_notes
    assert "DIGITIGRADE" in anatomy_notes
    assert "GD-G-3" in anatomy_notes


def test_every_blocked_on_names_a_decision_that_exists(spec):
    known = {d["id"] for d in spec["blocked_decisions"]}
    for value in _walk(spec, "blocked_on"):
        assert isinstance(value, list), value
        for gd in value:
            assert gd in known, f"{gd} is referenced but not registered"


def test_every_open_decision_actually_blocks_something(spec):
    """A decision that blocks nothing is a question, not a blocker --
    and a section that waits on nothing looks finished."""
    referenced = {gd for value in _walk(spec, "blocked_on") for gd in value}
    for decision in spec["blocked_decisions"]:
        assert decision["id"] in referenced, (
            f"{decision['id']} is registered but nothing in the spec "
            f"says it is waiting on it")


def test_the_lane_found_decision_is_flagged_as_new_and_argued(spec):
    """G2 added exactly one owner decision the SHEET forced on itself:
    the PC target bar is not satisfiable as a set. It is separated from
    G1's nine by its id prefix so nobody mistakes it for canon."""
    by_id = {d["id"]: d for d in spec["blocked_decisions"]}
    extra = sorted(set(by_id) - set(G1_DECISIONS))
    assert extra == ["GD-GP-1"], extra
    new = by_id["GD-GP-1"]
    assert new["status"] == "OPEN"
    assert "Excellent" in new["question"]
    assert any("pc.triangles" in line for line in new["evidence"])


def test_the_ambiguities_this_lane_found_carry_a_working_reading(spec):
    ids = {a["id"] for a in spec["ambiguities"]}
    assert {"G2-A1", "G2-A2", "G2-A3", "G2-A4", "G2-A5"} <= ids
    for item in spec["ambiguities"]:
        assert item["found_by"] == "G2", item["id"]
        assert len(item["working_reading"]) >= 5, item["id"]
        assert len(item["why_it_matters"]) >= 10, item["id"]


# --------------------------------------------------------------------
# The four-digit invariant, across all three structures
# --------------------------------------------------------------------

def test_product_spec_declares_exactly_four_digits(spec):
    hands = spec["hands"]
    assert hands["digit_count"] == 4
    assert tuple(hands["digits"]) == FACTORY_DIGITS
    assert tuple(hands["joints"]) == FACTORY_JOINTS
    assert hands["thumb_opposable"] is True
    assert set(hands["unmapped_humanoid_slots"]) == set(RING_SLOTS)
    assert "Ring" not in hands["digits"]


def test_the_digit_count_is_recorded_as_the_factory_invariant(spec):
    """Gumbo's canon shows hands ONLY in the barred SECONDARY render,
    so the count cannot be attributed to a drawing. If a later reader
    thinks it came from a sheet, they will 'correct' it from one."""
    source = spec["hands"]["source_of_truth"]
    assert "FACTORY INVARIANT" in source
    assert "docs/w2/HAND-SPECIFICATION.md" in source
    assert "test_four_digit_invariant.py" in source
    assert "GumboGator1.png" in source and "barred" in source


def test_anatomy_hand_and_product_spec_agree_on_the_digits(
        spec, anatomy, hand):
    """Three structures, read independently and compared -- not one
    constant restated three times."""
    for document, where in ((anatomy["hands"], "anatomy"),
                            (hand, "hand contract")):
        names = tuple(d["name"] for d in document["digits"])
        assert names == FACTORY_DIGITS, where
        for digit in document["digits"]:
            assert tuple(digit["joints"]) == FACTORY_JOINTS, where
            assert digit["physical"] is True, where
        assert "Ring" not in names, where

    assert hand["digit_count"] == spec["hands"]["digit_count"]
    assert hand["thumb"]["opposable"] is True
    thumbs = [d for d in anatomy["hands"]["digits"] if d["name"] == "Thumb"]
    assert thumbs[0]["opposable"] is True


def test_the_hand_contract_loads_through_the_factory_loader():
    """The loader is the thing that will actually read this file at
    certification time; a contract that only satisfies a test is not a
    contract."""
    from factory.motion import hand as hand_mod
    contract = hand_mod.load_contract(str(HAND))
    assert contract["contract_id"] == "gumbo-gator-hand"
    assert contract["digit_count"] == 4


def test_the_unmapped_slots_are_cited_not_copied(anatomy, hand):
    """Two copies of one list drift. The anatomy contract cites the
    hand contract because no build manifest exists yet, and says so."""
    cite = anatomy["unmapped_slots"]["cite"]
    assert cite == ("contracts/hands/gumbo-gator.json"
                    "#/unity_humanoid/unmapped_humanoid_slots")
    assert anatomy["unmapped_slots"]["expected_count"] == 6
    slots = hand["unity_humanoid"]["unmapped_humanoid_slots"]
    assert set(slots) == set(RING_SLOTS)
    assert len(slots) == anatomy["unmapped_slots"]["expected_count"]
    assert hand["unity_humanoid"]["ring_slots_filled"] == 0
    assert hand["unity_humanoid"]["finger_slots_filled"] == 24


# --------------------------------------------------------------------
# The hand archetype decision: reuse hand-4, never inherit the paw
# --------------------------------------------------------------------

def test_gumbo_is_certified_under_the_opposable_archetype(anatomy, hand):
    assert anatomy["motion_archetype"] == "vrchat-humanoid-hand-4"
    assert hand["motion_archetype"]["archetype"] == "vrchat-humanoid-hand-4"
    assert "REUSED" in hand["motion_archetype"]["decision"]


def test_the_archetype_actually_requires_thumb_opposition():
    """The whole reason the paw cannot be inherited: this archetype's
    not_applicable list is empty and thumb_opposition is required."""
    motion = _load(MOTION)
    assert "thumb_opposition" in motion["required_gates"]
    assert motion["not_applicable"] == []


def test_the_paw_archetype_is_refused_and_the_refusal_is_argued(hand):
    paw = _load(PAW)
    waived = {entry["gate"] for entry in paw["not_applicable"]}
    assert "thumb_opposition" in waived, (
        "the premise of the refusal must still be true of the paw")
    why = hand["motion_archetype"]["why_not_the_paw"]
    assert "NOT_APPLICABLE" in why
    assert "MEASUREMENT" in why or "measured" in why.lower()
    assert "49.34" in why, (
        "the paw waiver was earned by a measurement; the refusal must "
        "name it rather than gesture at species")
    regression = hand["permanent_regression"]
    assert regression["status_must_not_be"] == "NOT_APPLICABLE"
    assert "alligator" in regression["species_is_not_a_waiver"]


def test_the_anatomy_and_motion_contracts_load_as_a_pair():
    """Asked of the real loaders, so a contract that reads well and
    does not resolve is still a failure."""
    from factory.motion import contracts as C
    anatomy = C.load_anatomy(REPO_ROOT, "gumbo-gator")
    motion = C.load_motion(REPO_ROOT, anatomy.motion_archetype)
    assert motion.applies_to(anatomy) is True
    assert anatomy.avatar_id == "gumbo-gator"


def test_the_claw_is_ornament_and_never_closes_a_pinch(hand):
    """A claw projects past the pad. A gap measured tip to tip would
    score a pinch this character cannot make -- the same shape of error
    as measuring a feline's stature to his ear tips."""
    pinch = hand["opposition_thresholds"]["thumb_pinch_gap_mm"]
    assert pinch["limit"] == 5.0
    assert pinch["measured_between"] == (
        "the thumb PAD surface and the finger PAD surface")
    assert "EXCLUDED" in pinch["claw_rule"]
    assert hand["bone_mapping"]["claw_has_no_bone"] is True
    assert "claw_is_not_a_phalanx" in hand["anatomy_targets"]


def test_the_hand_that_must_hold_something_is_named_as_such(spec, hand):
    """Three bundle items are holdables and the signature feature is a
    magnifier. The object_hold probe is what makes that a promise the
    factory can keep."""
    probes = hand["gesture_matrix"]["opposition_probes"]
    assert set(probes) == {"grip", "pinch", "object_hold"}
    holdables = {f["feature_id"] for f in spec["features"]}
    assert {"DETECTIVE-CANE", "CALLING-CARDS",
            "MYSTERY-REVEAL"} <= holdables


# --------------------------------------------------------------------
# Stature is a TARGET, never a measurement
# --------------------------------------------------------------------

def test_stature_is_a_target_and_is_not_recorded_as_measured(spec):
    stature = spec["rig"]["stature"]
    assert stature["target_m"] == 2.2
    assert stature["measured"] is False
    assert "GD-G-6" in stature["blocked_on"]
    assert stature["datum"] == "crown"
    assert "Hat" in stature["excludes"]
    assert "TARGET" in stature["why"]
    body = spec["body"]
    assert body["stature_concept_target_m"] == 2.2
    assert body["heads_tall_stated"] is None, (
        "no head-height count is stated anywhere; an estimate here "
        "would be a second measurement nobody took")
    assert "TARGET" in body["stature_concept_target_note"]


def test_the_anatomy_contract_measures_nothing_and_says_so(anatomy):
    stature = anatomy["stature"]
    assert "crown_m" not in stature
    assert "mesh_top_m" not in stature
    assert "DECLARED, NOT MEASURED" in stature["measured_by"]
    assert "GD-G-6" in stature["measured_by"]


def test_the_declared_stature_resolves_to_none_not_to_a_number():
    """Asked of the loader rather than the file: an avatar with no mesh
    has no stature, and None is the honest answer."""
    from factory.motion import contracts as C
    contract = C.load_anatomy(REPO_ROOT, "gumbo-gator")
    assert contract.stature_m() is None


def test_the_uncorroborated_stature_is_flagged_in_the_register(spec):
    by_id = {d["id"]: d for d in spec["blocked_decisions"]}
    question = by_id["GD-G-6"]["question"]
    assert "2.2m" in question or "2.2 m" in question
    assert "nothing corroborates it" in question


# --------------------------------------------------------------------
# Features: one bucket each, nothing identity-critical demoted
# --------------------------------------------------------------------

def test_every_feature_is_in_exactly_one_known_bucket(spec):
    seen = set()
    for feature in spec["features"]:
        assert feature["bucket"] in BUCKETS, feature["feature_id"]
        assert feature["feature_id"] not in seen, feature["feature_id"]
        seen.add(feature["feature_id"])
        assert feature["platforms"], feature["feature_id"]


def test_no_identity_critical_feature_was_demoted_out_of_v1(spec):
    for feature in spec["features"]:
        if feature.get("identity_critical"):
            assert feature["bucket"] == "SHIP_V1", feature["feature_id"]


def test_the_identity_critical_features_are_the_canon_ones(spec):
    critical = {f["feature_id"] for f in spec["features"]
                if f.get("identity_critical")}
    assert critical == {
        "EXPRESSIONS-8", "VISEMES-15", "TAIL-PHYSICS",
        "BAYOU-BUG-COMPANION",
    }, critical


def test_every_feature_dependency_names_a_real_feature(spec):
    known = {f["feature_id"] for f in spec["features"]}
    for feature in spec["features"]:
        for dep in feature.get("depends_on", []):
            assert dep in known, (feature["feature_id"], dep)


def test_the_eight_bundle_items_wait_on_the_scope_decision(spec):
    """G1 refused to decide which of the eight ship. Their buckets are
    placeholders, and every one of them says it is waiting."""
    bundle = {
        "DETECTIVE-CANE", "CASE-FILE-BOOK", "BAYOU-LANTERN",
        "GUMBO-BOWL", "CALLING-CARDS", "BAYOU-BUG-COMPANION",
        "TAIL-SWISH-EMOTE", "DETECTIVE-POSE-EMOTE",
    }
    by_id = {f["feature_id"]: f for f in spec["features"]}
    assert bundle <= set(by_id)
    for feature_id in bundle:
        assert "GD-G-8" in by_id[feature_id].get("blocked_on", []), feature_id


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
    uploads fine and is invisible to default mobile viewers."""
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


def test_nothing_asserts_the_quest_good_claim_is_reachable(spec):
    """THE RULE THIS LANE WAS GIVEN. 'QUEST: Good' is a TARGET the
    sheet states; whether Gumbo can reach it is a measurement this lane
    did not take, and no downstream document may cite this file as
    evidence either way."""
    quest = spec["platform_profiles"]["quest"]
    assert quest["rank_target"] == "Good"
    assert quest["rank_target_class"] == "ENGINEERING_POLICY"
    notes = quest["notes"]
    assert "TARGET" in notes
    assert "DOES NOT ASSERT" in notes
    assert "UNMEASURED" in notes or "measurement" in notes
    # and the QA row that will settle it insists on a measured rank
    rows = {row["check_id"]: row for row in spec["qa_matrix"]}
    rank_row = rows["QA-RANK-MEASURED"]
    assert rank_row["blocking"] is True
    assert "UNMEASURED is never a pass" in rank_row["evidence"]
    assert "TARGETS" in rank_row["evidence"]


def test_the_bone_cap_is_carried_because_it_is_what_bound_kairo(spec):
    """Kairo failed the identical claim on BONES, not triangles, and
    bones cannot be deleted because the armature paths must match."""
    from factory.vrchat import rules as R
    snapshot = R.latest(REPO_ROOT)
    assert R.rule(snapshot, "mobile.bones.good").maximum == 90
    assert R.rule(
        snapshot, "android.cross_platform.armature_path_identical").value \
        is True

    rows = {row["rule_id"]: row
            for _, row in _budget_rows(spec)}
    assert rows["mobile.bones.good"]["target"] == 90
    assert "armature_path_identical" in rows["mobile.bones.good"]["why"]
    assert spec["rig"]["core_bone_count"] == 48, (
        "docs/skeleton-v2.md freezes the core at 48 since the Ring "
        "column was removed; starting from 54 loses six bones of "
        "mobile headroom before anything is authored")


def test_the_derived_and_policy_triangle_rows_are_not_laundered(spec):
    rows = {row["rule_id"]: row for _, row in _budget_rows(spec)}
    derived = rows["mobile.design_target.triangles"]
    assert derived["confidence"] == "DERIVED"
    assert derived["citable_as_vrchat_limit"] is False
    policy = rows["policy.quest.commercial_target.triangles"]
    assert policy["confidence"] == "ENGINEERING_POLICY"
    assert policy["citable_as_vrchat_limit"] is False


def test_the_pc_target_bar_contradiction_is_shown_as_both_branches(spec):
    """GD-GP-1 is not a paragraph of worry: both readings are written
    as budget rows citing real ladder rungs, so the owner chooses
    between two specified options."""
    from factory.vrchat import rules as R
    snapshot = R.latest(REPO_ROOT)
    # the arithmetic that makes the bar unsatisfiable
    assert R.rule(snapshot, "pc.triangles.excellent").maximum == 32000
    assert R.rule(snapshot, "pc.triangles.good").maximum == 70000
    assert R.rule(snapshot, "pc.material_slots.excellent").maximum == 4
    assert R.rule(snapshot, "pc.physbones_components.excellent").maximum == 4
    assert R.rule(snapshot, "pc.physbones_transforms.excellent").maximum == 16

    pc = spec["platform_profiles"]["pc"]
    assert pc["rank_target"] == "Excellent"
    assert "GD-GP-1" in pc["blocked_on"]
    cited = {row["rule_id"] for row in pc["budgets"]}
    assert {"pc.triangles.excellent", "pc.triangles.good"} <= cited
    assert {"pc.material_slots.excellent",
            "pc.material_slots.medium"} <= cited
    assert {"pc.physbones_transforms.excellent",
            "pc.physbones_components.poor"} <= cited


def test_quest_is_designed_not_subtracted(spec):
    quest = spec["platform_profiles"]["quest"]
    assert "DESIGNED, NOT SUBTRACTED" in quest["edition"]
    assert quest["by_design_differences"]
    for difference in quest["by_design_differences"]:
        assert len(difference["identity_preserved_by"]) >= 10, difference["id"]
        assert difference["rule_ids"], difference["id"]


def test_every_quest_difference_cites_a_rule_that_exists(spec):
    from factory.vrchat import rules as R
    snapshot = R.latest(REPO_ROOT)
    quest = spec["platform_profiles"]["quest"]
    for difference in quest["by_design_differences"]:
        for rule_id in difference["rule_ids"]:
            R.rule(snapshot, rule_id)
    for forbidden in quest["forbidden_components"]:
        rule = R.rule(snapshot, forbidden["rule_id"])
        assert rule.confidence == forbidden["confidence"], forbidden


def test_the_particle_promise_is_recorded_as_a_contradiction(spec):
    """'Lightweight Particles' beside 'QUEST: Good' is not achievable
    as a ParticleSystem: the component is unsupported on Android and
    the budget is 0. Recorded, and translated in the open."""
    from factory.vrchat import rules as R
    snapshot = R.latest(REPO_ROOT)
    assert R.rule(snapshot, "android.components.particle_systems").value \
        is False
    assert R.rule(snapshot, "mobile.particle_systems.good").maximum == 0
    ambiguity = {a["id"]: a for a in spec["ambiguities"]}["G2-A3"]
    assert "Lightweight Particles" in ambiguity["what"]
    assert "emissive" in ambiguity["working_reading"]


def test_cross_platform_identity_rules_are_carried_on_both_profiles(spec):
    for name, profile in spec["platform_profiles"].items():
        cited = {row["rule_id"] for row in profile["cross_platform_rules"]}
        assert "android.cross_platform.same_blueprint_id" in cited, name
        assert "avatar.missing_platform_build.shows_impostor" in cited, name


# --------------------------------------------------------------------
# The build DAG and the QA matrix
# --------------------------------------------------------------------

def test_the_build_dag_is_a_real_graph(spec):
    nodes = {node["node_id"]: node for node in spec["build_dag"]["nodes"]}
    for node in nodes.values():
        for dep in node["depends_on"]:
            assert dep in nodes, (node["node_id"], dep)

    # acyclic, by topological peel
    remaining = {k: set(v["depends_on"]) for k, v in nodes.items()}
    while remaining:
        ready = [k for k, deps in remaining.items() if not deps]
        assert ready, f"cycle among {sorted(remaining)}"
        for node_id in ready:
            del remaining[node_id]
        for deps in remaining.values():
            deps.difference_update(ready)

    assert nodes["release_gate"]["depends_on"] == ["build_pc", "build_quest"]


def test_the_release_gate_waits_on_both_editions(spec):
    """An avatar with no build for the viewer's platform shows an
    impostor, so the mobile edition is a release requirement."""
    nodes = {node["node_id"]: node for node in spec["build_dag"]["nodes"]}
    gate = nodes["release_gate"]["gate"]
    assert "both builds" in gate
    assert "licensing" in gate


def test_no_qa_row_claims_to_come_from_a_director_qa_list(spec):
    """Kairo7.png published a seven-item QA list. The Gumbo sheet
    publishes none, so every row here is this lane's, and claiming
    otherwise would invent an authority."""
    for row in spec["qa_matrix"]:
        assert row.get("from_director_qa") is not True, row["check_id"]


def test_the_qa_matrix_covers_the_failures_that_have_happened(spec):
    rows = {row["check_id"]: row for row in spec["qa_matrix"]}
    required = {
        "QA-HANDS",              # a hand that cannot hold
        "QA-THUMB-NOT-WAIVED",   # a waiver inherited from another species
        "QA-FLOOR",              # standing through the floor
        "QA-VIEWPOINT",          # a Blender triple read as Unity
        "QA-STATURE",            # measuring a character to his hat
        "QA-ARMATURE-PARITY",    # a mobile armature that drifted
        "QA-RANK-MEASURED",      # a rank reported without measuring it
        "QA-PALETTE-PROVENANCE", # a derived colour presented as canon
        "QA-ONE-BLUEPRINT",      # one avatar, two platform builds
        "QA-NO-SET-DRESSING",    # the world becoming part of the avatar
    }
    assert required <= set(rows)
    for check_id in required:
        assert rows[check_id]["blocking"] is True, check_id
        assert rows[check_id]["platforms"], check_id


def test_the_out_of_scope_list_refuses_the_three_forbidden_moves(spec):
    text = " ".join(spec["out_of_scope"])
    assert "palette" in text
    assert "QUEST: Good" in text
    assert "owner decisions" in text


# --------------------------------------------------------------------
# G1's ingestion and the other lanes' files were left alone
# --------------------------------------------------------------------

def test_g1s_canon_still_records_nine_owner_decisions():
    """If the brief ever grows a tenth, this spec's register is stale
    rather than complete, and that must be a failure here."""
    text = BRIEF.read_text(encoding="utf-8")
    assert text.count("**GARY DECIDES.**") == 9
    assert GENERATION_ID in text


def test_the_archetype_was_reused_rather_than_forked_in_place():
    """'Reuse' has a mechanical meaning: no gumbo-specific motion
    contract exists, and the shared one still belongs to everybody. A
    lane that 'reused' a contract by editing it has forked it in place,
    and a lane that quietly minted its own has skipped the argument."""
    motion_dir = REPO_ROOT / "contracts" / "motion"
    minted = sorted(p.name for p in motion_dir.glob("*gumbo*"))
    assert minted == [], minted
    shared = _load(MOTION)
    assert shared["contract_id"] == "vrchat-humanoid-hand-4"
    assert "Kairo" in shared["notes"], (
        "the shared archetype still records its first consumer; if "
        "that changed, this lane rewrote somebody else's contract")


def test_the_hand_contract_names_the_holdables_that_forced_the_gate(hand):
    """Reuse is only defensible because the gate list is right for this
    character. The reason has to be in the file, not only in a lane
    report nobody reads next year."""
    why = hand["motion_archetype"]["why_not_a_new_archetype"]
    assert "gate list" in why
    assert "claw" in why
    assert "DETECTIVE CANE" in hand["thumb"]["why"]
    assert "magnifier" in hand["thumb"]["why"]
