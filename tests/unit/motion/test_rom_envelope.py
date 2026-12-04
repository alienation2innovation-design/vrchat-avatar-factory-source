"""The joint-ROM envelope, and the hand-proportion prior that may never gate.

THREE THINGS THIS FILE EXISTS TO STOP.

1. A ROM band drifting away from the poses it was derived from. Every
   `authored_span_deg` in the envelope is recomputed here from the live
   `factory.motion.pinchboards` tables, so editing one without the other
   is a red test rather than a stale record.

2. THE EXTENDED PROFILE BEING COMMITTED WITHOUT ITS SCHEMA. `envelope.load_all`
   globs `contracts/bodies/*.json` and validates EVERY file it finds against
   `af-body-profile-1`. The four digit ratio keys the prior needs are not in
   that schema's twelve, so the extended record and the schema extension must
   land TOGETHER. The coupling test below is what says so out loud. It is
   written as an INVARIANT over both worlds -- extension absent, extension
   landed -- rather than as "the digit keys are refused today", so that it
   stays meaningful after the Lead applies the proposal instead of turning
   red on a legitimate change. It fails on one thing: the halves being out
   of step.

3. A PRIOR BECOMING A GATE. Not asserted in prose -- the bar is exercised
   through `factory.limbref.contracts.gate_eligible`, in the most favourable
   case it could possibly be given, and it still refuses.

WHY THE SCHEMA EXTENSION IS DEFINED HERE rather than read from the proposal:
`builds/` is gitignored, so a test that read
`builds/_agents/zhr-rom-envelope/proposed/` would pass on this worktree and
fail in a fresh checkout. The transform is committed here instead, which makes
this file the durable spec for it. The ready-to-apply files and their APPLY.md
live in the namespace, and the exact hunks are in docs/r14/ZYVRAX-ROM-ENVELOPE.md.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import jsonschema
import pytest

from factory.limbref.contracts import (
    Authority, CameraStatus, Confidence, Origin, gate_eligible,
)
from factory.motion import envelope, pinchboards

REPO_ROOT = Path(__file__).resolve().parents[3]
ENVELOPE_PATH = (REPO_ROOT / "contracts" / "hand-reference"
                 / "joint-rom-envelope.json")
SURVEY_PATH = (REPO_ROOT / "contracts" / "bodies"
               / "hand-proportion-survey.json")
SCHEMA_PATH = REPO_ROOT / "schema" / "af-body-profile-1.schema.json"
HAND_CONTRACT = REPO_ROOT / "contracts" / "hands" / "lord-zyvrax.json"

#: The four human means this profile carries. UNVERIFIED_SECONDARY: they come
#: from the lane brief, which states them without naming a survey. They are
#: pinned here so they cannot drift silently, and
#: `test_the_survey_citation_carries_the_four_priors` binds them to the record.
HUMAN_PRIOR_TARGETS = {
    "thumb_over_index": 0.7746,
    "thumb_over_little": 0.9287,
    "index_over_little": 1.1989,
    "middle_over_index": 1.1064,
}
DIGIT_RATIO_KEYS = tuple(sorted(HUMAN_PRIOR_TARGETS))

#: The one ratio that agrees with the prior, and it agrees BY COINCIDENCE.
THE_COINCIDENCE = "thumb_over_little"


def _load(path: Path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def rom():
    return _load(ENVELOPE_PATH)


@pytest.fixture(scope="module")
def survey():
    return _load(SURVEY_PATH)


@pytest.fixture(scope="module")
def current_schema():
    return _load(SCHEMA_PATH)


@pytest.fixture(scope="module")
def zyvrax_digits():
    """Visible digit lengths, measured, from the hand contract itself.

    The thumb EXCLUDES its metacarpal because `ThumbProximal` IS the
    metacarpal -- the contract says so in `ThumbProximal_role`, and the
    comparable quantity is the free length.
    """
    doc = _load(HAND_CONTRACT)["anatomy_targets"]
    lengths = dict(doc["preserve"]["finger_lengths_mm"])
    free = None
    for rule in doc["anatomy_target_rules"]["rules"]:
        if rule["target"] == "free_length_mm":
            free = float(rule["measured_now"])
    assert free is not None, (
        "the hand contract no longer records a measured thumb free length; "
        "every ratio in this file is derived from it")
    lengths["Thumb"] = free
    return lengths


# ------------------------------------------------------------------
# 1. The ROM record cannot drift from the poses it was derived from
# ------------------------------------------------------------------

JOINT_TO_TABLE = {
    "finger_mcp_flexion": ("Proximal", "finger"),
    "finger_pip_flexion": ("Intermediate", "finger"),
    "finger_dip_flexion": ("Distal", "finger"),
    "thumb_cmc_flexion": ("Proximal", "thumb"),
    "thumb_mcp_flexion": ("Intermediate", "thumb"),
    "thumb_ip_flexion": ("Distal", "thumb"),
}


def _authored_pair(segment: str, side: str):
    """(pinch, grip) commanded magnitudes, read live from pinchboards."""
    tables = pinchboards.PROBE_CURL_TABLES
    return (float(tables["pinch"][side][segment]),
            float(tables["grip"][side][segment]))


def test_every_authored_span_is_recomputed_from_the_live_pose_tables(rom):
    """The record is a reading of pinchboards, not a transcription of it."""
    assert set(rom["joints"]) == set(JOINT_TO_TABLE), (
        "the envelope's joint set drifted from the table this test maps")
    for joint_id, (segment, side) in JOINT_TO_TABLE.items():
        pinch, grip = _authored_pair(segment, side)
        span = rom["joints"][joint_id]["authored_span_deg"]
        assert (span["low"], span["high"]) == (min(pinch, grip),
                                               max(pinch, grip)), (
            f"{joint_id} records span {span['low']}-{span['high']} but "
            f"pinchboards commands pinch={pinch} grip={grip}")


def test_the_required_minimum_is_the_largest_demand_and_is_a_floor(rom):
    """A floor is the MAXIMUM demand. Recording the minimum would invert it."""
    for joint_id, (segment, side) in JOINT_TO_TABLE.items():
        row = rom["joints"][joint_id]
        pinch, grip = _authored_pair(segment, side)
        assert row["required_min_deg"] == max(pinch, grip), joint_id
        assert row["required_min_is_a_floor"] is True, joint_id


def test_object_hold_reuses_the_grip_table_so_there_are_two_not_three():
    """The record claims two distinct tables. Proved, not asserted."""
    tables = pinchboards.PROBE_CURL_TABLES
    assert tables["object_hold"] == tables["grip"]
    distinct = {json.dumps(t, sort_keys=True) for t in tables.values()}
    assert len(distinct) == 2


def test_no_joint_row_claims_an_upper_bound(rom):
    """The envelope states floors. A ceiling would be a measurement nobody
    took: no joint here has been driven to where it binds."""
    for joint_id, row in rom["joints"].items():
        for key in row:
            assert "max_deg" not in key and "limit_deg" not in key, (
                f"{joint_id} grew {key!r}; this record has no ceiling to give")


# ------------------------------------------------------------------
# 2. Nothing here gates, and the bar is a mechanism
# ------------------------------------------------------------------

def test_nothing_in_the_rom_envelope_may_gate(rom):
    found = []

    def walk(node, path):
        if isinstance(node, dict):
            if "may_gate" in node:
                found.append((path, node["may_gate"]))
            for key, value in node.items():
                walk(value, f"{path}/{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{path}/{i}")

    walk(rom, "")
    assert found, "the envelope declares no may_gate flag anywhere"
    offenders = [path for path, value in found if value is not False]
    assert offenders == [], f"these claim gate authority: {offenders}"


def test_an_anatomy_prior_is_refused_gate_eligibility_by_mechanism():
    """The bar is exercised, not quoted -- and in the BEST case it could get.

    PRIMARY authority, MEASURED confidence, a USABLE camera: everything
    favourable except the origin. It still refuses, and the refusal names the
    origin, so a prior cannot be laundered into a gate by improving the other
    three fields.
    """
    ok, reasons = gate_eligible(
        origin=Origin.ANATOMY_PRIOR,
        authority=Authority.PRIMARY,
        confidence=Confidence.MEASURED,
        camera_status=CameraStatus.USABLE.value,
    )
    assert ok is False
    assert any("prior" in reason for reason in reasons), reasons

    # The negative control for the control: the same call with the one
    # eligible origin passes, so the refusal above is about the ORIGIN and
    # not about the call being malformed.
    ok_ref, _ = gate_eligible(
        origin=Origin.REFERENCE_PIXEL,
        authority=Authority.PRIMARY,
        confidence=Confidence.MEASURED,
        camera_status=CameraStatus.USABLE.value,
    )
    assert ok_ref is True


def test_the_provisional_flags_carry_a_why_and_an_expires_when(rom, survey):
    """Provisional demands both. A bare `provisional: true` is a shrug."""
    assert rom["provisional"] is True
    assert survey["provisional"] is True
    for key in ("provisional_why", "provisional_expires_when"):
        assert len(rom[key]) >= 20, key
    # The survey's pair lives in the EXTENDED form; today the committed record
    # carries the reason in `notes`, because the schema has nowhere to put it.
    assert "provisional" in survey["citation"]


def test_the_unfilled_human_rom_priors_are_declared_absent_not_invented(rom):
    """An absent prior is honest. An invented one is the thing c8_reach
    refused to do, one abstraction layer further from anyone who could
    check it."""
    priors = rom["human_priors"]["joint_rom_priors"]
    assert priors["status"] == "DELIBERATELY NOT FILLED"
    assert len(priors["expires_when"]) >= 20
    blob = json.dumps(priors)
    assert not any(ch.isdigit() for ch in blob.replace("c8_reach", "")), (
        "a degree figure appeared in a prior block declared unfilled")


# ------------------------------------------------------------------
# 3. The tree stays green: the committed survey validates TODAY
# ------------------------------------------------------------------

def test_the_committed_survey_validates_under_the_current_schema(
        survey, current_schema):
    jsonschema.validate(survey, current_schema)


def test_load_all_survives_and_returns_the_survey():
    """`contracts/bodies/` is globbed and every file in it is validated, so an
    invalid record here is not a local problem -- it raises for
    `factory/avatar/certify.py` and for every reach test."""
    profiles = envelope.load_all(REPO_ROOT)
    assert "hand-proportion-survey" in profiles
    profile = profiles["hand-proportion-survey"]
    assert profile.provisional is True
    assert profile.source == "anthropometric_survey"


def test_the_reserved_slot_is_the_one_the_schema_already_declared(
        survey, current_schema):
    """`anthropometric_survey` was declared and never used. This fills that
    slot rather than inventing a parallel priors mechanism."""
    assert survey["source"] in current_schema["properties"]["source"]["enum"]
    others = [p for p in envelope.load_all(REPO_ROOT).values()
              if p.profile_id != "hand-proportion-survey"]
    assert all(p.source != "anthropometric_survey" for p in others), (
        "another profile now claims this source; the slot is no longer the "
        "unused one this record was written to fill")


def test_the_survey_carries_no_ratio_it_cannot_legally_hold(
        survey, current_schema):
    """The digit ratios are NOT smuggled into a permitted key.

    Hiding them in `directions`, or as numbers inside a string, would be the
    `transverse_arch_mm` anti-pattern -- one key carrying two roles -- which
    the hand contract still records as UNRESOLVED.
    """
    assert survey["directions"] == {}, (
        "digit proportions appeared in `directions`, which exists for reach "
        "requirements; that is one key carrying two roles")
    if not extension_has_landed(current_schema):
        assert survey["ratios"] == {}


def test_the_survey_citation_carries_the_four_priors(survey):
    """Binds the pinned constants to the committed record, so the two cannot
    drift apart while both look right."""
    citation = survey["citation"]
    for name, value in HUMAN_PRIOR_TARGETS.items():
        assert str(value) in citation, f"{name} ({value}) left the citation"
    assert "NOT BEEN READ" in citation.upper()


# ------------------------------------------------------------------
# 4. THE COUPLING. The negative control that keeps the pair together.
# ------------------------------------------------------------------

def extend(schema: dict) -> dict:
    """The minimal ADDITIVE extension. Committed here so it is durable.

    Four digit ratio keys, one new `$defs` entry for a value carried from a
    prior, and the provisional `why` / `expires_when` pair. No existing key,
    band, enum or constraint is widened, relaxed or removed.
    """
    out = copy.deepcopy(schema)
    # setdefault, not assignment: once the Lead lands the proposal the schema
    # on disk carries richer descriptions than this minimal transform, and
    # overwriting them would make the additivity proof below compare this
    # function's output against itself rather than against the real schema.
    out["$defs"].setdefault("prior_ratio", {
        "type": "object",
        "additionalProperties": False,
        "required": ["target", "derivation", "provenance_grade"],
        "properties": {
            "target": {"type": "number"},
            "low": {"type": "number"},
            "high": {"type": "number"},
            "derivation": {"type": "string", "minLength": 20},
            "provenance_grade": {
                "enum": ["PRIMARY_SOURCE", "UNVERIFIED_SECONDARY"]},
        },
        "dependentRequired": {"low": ["high"], "high": ["low"]},
    })
    for name in DIGIT_RATIO_KEYS:
        out["properties"]["ratios"]["properties"].setdefault(
            name, {"$ref": "#/$defs/prior_ratio"})
    for name in ("provisional_why", "provisional_expires_when"):
        out["properties"].setdefault(
            name, {"type": "string", "minLength": 20})
    return out


def extended_survey(survey: dict) -> dict:
    out = copy.deepcopy(survey)
    out["ratios"] = {
        name: {"target": value,
               "derivation": "carried from the lane brief; unsourced " * 2,
               "provenance_grade": "UNVERIFIED_SECONDARY"}
        for name, value in HUMAN_PRIOR_TARGETS.items()}
    out["provisional_why"] = "no primary anthropometric source was read " * 2
    out["provisional_expires_when"] = "a primary source is opened and cited " * 2
    return out


def extension_has_landed(current_schema) -> bool:
    """Is the schema half of the coupled pair present on disk?"""
    props = current_schema["properties"]["ratios"]["properties"]
    present = [name for name in DIGIT_RATIO_KEYS if name in props]
    assert present in ([], list(DIGIT_RATIO_KEYS)), (
        f"the schema carries only part of the digit ratio set: {present}. "
        f"The four keys land together or not at all.")
    return bool(present)


def test_THE_COUPLING_the_schema_and_the_record_move_together(
        survey, current_schema):
    """THE TEST THAT KEEPS THE PAIR TOGETHER, in whichever world it runs.

    `envelope.load_all` globs `contracts/bodies/*.json` and validates every
    file against this schema, so the extended record committed WITHOUT the
    schema raises `ContractError` for `factory/avatar/certify.py` and four
    test modules. Landing the schema without the record is harmless but
    leaves the slot empty for no reason.

    Written as an invariant rather than as "the digit keys are refused
    today", so that it stays meaningful after the Lead applies the proposal
    instead of turning red on a legitimate change. It fails on exactly one
    thing: the two halves being out of step.
    """
    if extension_has_landed(current_schema):
        assert set(survey["ratios"]) == set(DIGIT_RATIO_KEYS), (
            "the schema extension landed but the record was not extended "
            "with it; the reserved slot is still empty for no reason")
        jsonschema.validate(survey, current_schema)
        for name in DIGIT_RATIO_KEYS:
            row = survey["ratios"][name]
            assert row["provenance_grade"] == "UNVERIFIED_SECONDARY", (
                f"{name} was promoted without a primary source being read")
        return

    # The world at the time of writing: the slot exists and is empty.
    assert survey["ratios"] == {}, (
        "the extended record landed WITHOUT its schema. envelope.load_all "
        "validates every file in contracts/bodies/, so this breaks "
        "factory/avatar/certify.py and four test modules, not just this one")
    errors = sorted(
        jsonschema.Draft202012Validator(current_schema).iter_errors(
            extended_survey(survey)),
        key=lambda e: list(e.path))
    messages = {"/" + "/".join(map(str, e.path)): e.message for e in errors}
    ratio_error = messages.get("/ratios")
    assert ratio_error is not None, messages
    for name in DIGIT_RATIO_KEYS:
        assert name in ratio_error, (name, ratio_error)


def test_the_digit_keys_are_refused_on_their_own_merits(
        survey, current_schema):
    """Isolated: with the provisional pair removed, `ratios` STILL refuses.

    Without this, the coupling control above could be passing entirely
    because of the two top-level keys, and the claim that the digit ratios
    have nowhere to live would be untested.
    """
    if extension_has_landed(current_schema):
        pytest.skip("the extension has landed; there is nothing left to refuse")
    doc = extended_survey(survey)
    for key in ("provisional_why", "provisional_expires_when"):
        doc.pop(key)
    errors = list(
        jsonschema.Draft202012Validator(current_schema).iter_errors(doc))
    assert len(errors) == 1, [e.message for e in errors]
    assert list(errors[0].path) == ["ratios"]


def test_the_extension_admits_the_record_it_was_written_for(
        survey, current_schema):
    jsonschema.validate(extended_survey(survey), extend(current_schema))


def test_the_extension_is_additive_so_every_existing_profile_survives(
        current_schema):
    """Additive means every profile valid before is valid after. Measured
    across the whole directory, not argued."""
    extended = extend(current_schema)
    directory = REPO_ROOT / "contracts" / "bodies"
    seen = 0
    for path in sorted(directory.glob("*.json")):
        jsonschema.validate(_load(path), extended)
        seen += 1
    assert seen >= 3, f"only {seen} profiles found; the sweep proved little"


def test_the_extension_removes_and_loosens_nothing(current_schema):
    """Structural proof of additivity, independent of the sample above."""
    extended = extend(current_schema)
    assert extended["required"] == current_schema["required"]
    assert (extended["properties"]["source"]["enum"]
            == current_schema["properties"]["source"]["enum"])
    assert extended["additionalProperties"] is False
    assert extended["properties"]["ratios"]["additionalProperties"] is False
    # every existing $defs entry is byte-identical
    for name, body in current_schema["$defs"].items():
        assert extended["$defs"][name] == body, name
    # every existing property is byte-identical
    for name, body in current_schema["properties"].items():
        if name == "ratios":
            continue
        assert extended["properties"][name] == body, name
    # every original ratio key is untouched, and the only additions are the
    # four digit keys. Counted rather than assumed: the schema's twelve are
    # all arm, shoulder or eye-height, which is why a digit key needed one.
    old = current_schema["properties"]["ratios"]["properties"]
    new = extended["properties"]["ratios"]["properties"]
    assert len(set(old) - set(DIGIT_RATIO_KEYS)) == 12
    for name, body in old.items():
        assert new[name] == body, name
    assert set(new) - set(old) <= set(DIGIT_RATIO_KEYS)


# ------------------------------------------------------------------
# 5. The measurement that proves the priors must stay soft
# ------------------------------------------------------------------

def _measured_ratios(digits):
    return {
        "thumb_over_index": digits["Thumb"] / digits["Index"],
        "thumb_over_little": digits["Thumb"] / digits["Little"],
        "index_over_little": digits["Index"] / digits["Little"],
        "middle_over_index": digits["Middle"] / digits["Index"],
    }


def test_this_subject_disagrees_with_three_of_the_four_priors(zyvrax_digits):
    """Three failures and one coincidence is not a hand that needs
    correcting; it is a prior that does not apply."""
    measured = _measured_ratios(zyvrax_digits)
    within_10_percent = {
        name for name, value in measured.items()
        if abs(value / HUMAN_PRIOR_TARGETS[name] - 1.0) <= 0.10}
    assert within_10_percent == {THE_COINCIDENCE}, (
        f"agreement pattern changed: {measured}")
    assert abs(measured[THE_COINCIDENCE]
               / HUMAN_PRIOR_TARGETS[THE_COINCIDENCE] - 1.0) < 0.03


def test_the_index_little_ratio_is_inverted_not_merely_outside(zyvrax_digits):
    """The prior says the index is the LONGER of the two; this hand has it
    the other way round. An inverted ratio cannot be reached by widening a
    band, which is exactly why widening one would be the wrong repair."""
    measured = _measured_ratios(zyvrax_digits)
    assert HUMAN_PRIOR_TARGETS["index_over_little"] > 1.0
    assert measured["index_over_little"] < 1.0


def test_the_thumb_is_longer_than_the_index_and_the_index_is_shortest(
        zyvrax_digits):
    """The style fact underneath all four rows."""
    assert zyvrax_digits["Thumb"] > zyvrax_digits["Index"]
    assert min(zyvrax_digits, key=zyvrax_digits.get) == "Index"


def test_the_conflict_is_recorded_and_forbids_midpointing(rom):
    conflicts = {row["id"]: row for row in rom["authority_conflicts"]}
    row = conflicts["prior_vs_measured_digit_proportion"]
    for key in ("a_says", "b_appears_to_say", "how_to_settle_it", "never"):
        assert row[key], key
    assert "midpoint" in row["never"].lower()
    assert "lord-zyvrax.json" in row["artefact_b"]


# ------------------------------------------------------------------
# 6. Two different numbers on purpose
# ------------------------------------------------------------------

def test_the_authoring_target_and_the_release_gate_stay_separate(rom):
    """The `transverse_arch_mm` anti-pattern is one key carrying two roles.
    Opposition is the precedent that does it right."""
    row = rom["recorded_from_owners"]["thumb_opposition"]
    band = row["authoring_band_deg"]
    assert row["authoring_deg"] == 50.0
    assert (band["low"], band["high"]) == (45.0, 60.0)
    assert row["gate_deg"] == 30.0
    assert row["gate_deg"] != row["authoring_deg"]
    assert len({row["authoring_deg"], band["low"], row["gate_deg"]}) == 3
    assert "on purpose" in row["two_different_numbers_on_purpose"].lower()


def test_the_recorded_gate_values_match_the_contract_that_owns_them(rom):
    """Recorded, not re-derived. If the owner moves, this red-lights rather
    than quietly disagreeing."""
    doc = _load(HAND_CONTRACT)
    thresholds = doc["opposition_thresholds"]
    targets = doc["anatomy_targets"]
    opp = rom["recorded_from_owners"]["thumb_opposition"]
    assert opp["gate_deg"] == thresholds["thumb_opposition"]["limit"]
    assert opp["gate_deg"] == targets["opposition_gate_deg"]
    assert opp["authoring_deg"] == targets["opposition_authoring_deg"]
    assert [opp["authoring_band_deg"]["low"],
            opp["authoring_band_deg"]["high"]] == \
        targets["opposition_authoring_band_deg"]
    plane = rom["recorded_from_owners"]["thumb_flexion_plane"]
    assert plane["gate_deg"] == thresholds["thumb_flexion_plane"]["limit"]
    assert plane["bound"] == "lower_only"


def test_every_json_pointer_these_records_cite_actually_resolves(rom, survey):
    """A citation that does not resolve is worse than no citation.

    It reads as provenance and is not. The first draft of these two records
    cited `#/preserve/finger_lengths_mm` and `#/thumb/anatomy_target_rules`;
    both keys live under `anatomy_targets` and neither pointer resolved. That
    was caught by a test rather than by a reader, which is the only reason it
    is not still in the file.
    """
    documents = {
        "contracts/hands/lord-zyvrax.json": _load(HAND_CONTRACT),
        "contracts/hand-reference/joint-rom-envelope.json": rom,
    }

    def resolves(pointer, doc):
        node = doc
        for raw in pointer.lstrip("#/").split("/"):
            if isinstance(node, list):
                if not raw.isdigit() or int(raw) >= len(node):
                    return False
                node = node[int(raw)]
            elif isinstance(node, dict):
                if raw not in node:
                    return False
                node = node[raw]
            else:
                return False
        return True

    pointers = set()
    for blob in (json.dumps(rom), json.dumps(survey)):
        for match in re.finditer(r"#/[A-Za-z0-9_./-]*[A-Za-z0-9_]", blob):
            pointers.add(match.group(0).rstrip("."))

    assert pointers, "these records cite no JSON pointer at all"
    unresolved = [p for p in sorted(pointers)
                  if not any(resolves(p, d) for d in documents.values())]
    assert unresolved == [], (
        f"these pointers resolve against none of {sorted(documents)}: "
        f"{unresolved}")


def test_this_lane_widened_no_threshold(rom):
    """The 5 mm pinch limit is untouched, and this record does not restate it
    as a number of its own."""
    owner = _load(HAND_CONTRACT)
    assert owner["opposition_thresholds"]["thumb_pinch_gap_mm"]["limit"] == 5.0
    blob = json.dumps(rom)
    assert "thumb_pinch_gap_mm" not in blob, (
        "the ROM envelope started carrying the pinch gate; that gate belongs "
        "to the hand contract and a second copy is a second thing to widen")
