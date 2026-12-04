"""Which character is this? — locked so the answer cannot go anonymous.

Every case here carries a known-good and a known-bad control, because a
check that has only ever seen a passing rig has not been tested.

Two of the fixtures are NOT hand-written. `docs/r14/evidence/*/
p0_inventory.json` are real captures of real blends, so the Zyvrax
cases assert against the actual rig rather than against my idea of it,
and the two captures cross-check each other: they are five stage-
versions apart, differ by up to 113.024 mm in rest position, and must
still be the same character.

The `production_base` fixture is the rig that caused the incident. It
is read from `blender_scripts/builder/v2/data/production_base/
weights.json` -- the file whose `KeyError: 'Ring1.R'` was read as proof
that Zyvrax had a fifth finger and nearly deleted 150 vertices per
hand. It must FAIL, and the assertion that matters is that it fails
NAMING RING, not naming a count.
"""
import json
import re
import sys
from pathlib import Path

import pytest

from factory.avatar import identity as I

REPO = Path(__file__).resolve().parents[3]

# `blender_scripts` is not an installed package -- it runs inside
# Blender -- so it goes on sys.path the way entry.py and the v2/rc1g
# conftests do it. Done here rather than in a conftest because
# tests/unit/avatar/conftest.py is not this lane's to create.
for _candidate in (str(REPO), str(REPO / "blender_scripts")):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

CONTRACT = REPO / "contracts" / "identity" / "lord-zyvrax.json"
EVIDENCE = REPO / "docs" / "r14" / "evidence"
PRODUCTION_BASE = (REPO / "blender_scripts" / "builder" / "v2" / "data"
                   / "production_base" / "weights.json")

#: The two independent captures, and the key each keeps its armature
#: under -- the shapes genuinely differ and both are real evidence.
CAPTURES = [
    "z-blender-1/p0_inventory.json",
    "z-shoulder-1/p0_inventory.json",
]


@pytest.fixture(scope="module")
def contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


def _capture(rel):
    path = EVIDENCE / rel
    if not path.is_file():
        pytest.skip(f"evidence capture absent: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def zyvrax():
    """The real Zyvrax objects, from the chainrepair capture."""
    return I.from_inventory(_capture(CAPTURES[0]))


def _armature(objects):
    return next(o for o in objects if o["type"] == "ARMATURE")


def _codes(result):
    return [f["code"] for f in result["findings"]]


# --- the contract itself ---------------------------------------------

def test_the_identity_contract_is_coherent(contract):
    assert I._check_contract_shape(contract) == []
    assert contract["schema"] == I.SCHEMA
    assert contract["avatar_id"] == "lord-zyvrax"


def test_the_contract_never_keys_identity_to_a_bone_count(contract):
    """The binding design constraint, asserted rather than trusted.

    A total-count field anywhere in `core_bones` would refuse the limb
    rebuild this campaign exists to ship.
    """
    blob = json.dumps(contract["core_bones"])
    assert "core_bone_count" not in blob
    assert "bone_count" not in blob
    # The one count that IS legal is the DIGIT count -- anatomy, and
    # owner-permanent.
    assert contract["digits"]["count_per_hand"] == 4


# --- the real rig passes ---------------------------------------------

@pytest.mark.parametrize("rel", CAPTURES)
def test_the_real_zyvrax_bone_set_passes(rel, contract):
    result = I.assert_avatar(
        I.from_inventory(_capture(rel)), "lord-zyvrax", contract=contract)
    assert result["ok"], result["findings"]
    assert result["findings"] == []
    assert result["bone_count"] == 59


@pytest.mark.parametrize("rel", CAPTURES)
def test_the_result_names_what_it_actually_inspected(rel, contract):
    """A result that cannot say what it looked at is how this started."""
    result = I.assert_avatar(
        I.from_inventory(_capture(rel)), "lord-zyvrax", contract=contract)
    assert result["inspected"]["armature"] == "Beeruz_Armature"
    assert result["inspected"]["body_mesh"] == "Beeruz_Body"
    assert "matched a contract" in result["inspected"]["armature_chosen_by"]
    assert "matched a contract" in result["inspected"]["body_mesh_chosen_by"]


def test_the_two_captures_are_the_same_character_despite_the_geometry():
    """Identity digests agree; the rest-geometry digest does not.

    This is the whole argument for separating them, and it is measured
    from two files on disk rather than asserted.
    """
    a, b = (_armature(I.from_inventory(_capture(r)))["bones"]
            for r in CAPTURES)
    assert I.skeleton_topology_digest(a) == I.skeleton_topology_digest(b)
    assert I.armature_rest_digest(a) != I.armature_rest_digest(b)

    worst = max(
        abs(x - y) * 1000.0
        for name in a
        for key in ("head", "tail")
        for x, y in zip(a[name][key], b[name][key])
    )
    assert worst > 100.0, (
        "the two captures were supposed to be far apart in geometry; "
        f"largest bone displacement is only {worst:.3f} mm")


# --- the production_base control: must FAIL, and must name Ring ------

@pytest.fixture(scope="module")
def production_base():
    """The wrong character's rig, from the file that caused the incident.

    Vertex-group names only -- that is all `weights.json` carries -- so
    it is presented as a mesh, which is exactly how the Ring names
    actually reached a Zyvrax stage.
    """
    if not PRODUCTION_BASE.is_file():
        pytest.skip(f"production_base weights absent: {PRODUCTION_BASE}")
    data = json.loads(PRODUCTION_BASE.read_text(encoding="utf-8"))
    groups = sorted({name for row in data["weights"] for name in row})
    return data, groups


def test_production_base_really_does_carry_ring(production_base):
    """The premise of the incident, verified before it is relied on."""
    data, groups = production_base
    assert data["skeleton"] == "vrchat-humanoid-v2"
    assert [g for g in groups if "Ring" in g] == [
        "Ring1.L", "Ring1.R", "Ring2.L", "Ring2.R", "Ring3.L", "Ring3.R"]


def test_the_production_base_bone_set_fails(production_base, contract):
    data, groups = production_base
    objects = [
        {"name": "production_base_body", "type": "MESH",
         "vertices": 11211, "vertex_groups": groups},
        {"name": "Beeruz_Armature", "type": "ARMATURE",
         "bones": {g: {"parent": None} for g in groups}},
    ]
    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)
    assert not result["ok"]
    assert result["findings"]


def test_production_base_fails_NAMING_RING_not_naming_a_count(
        production_base, contract):
    """The specific regression: a refusal that says 'wrong count' sends
    the next person to delete geometry. A refusal that says 'Ring' sends
    them to the right file."""
    data, groups = production_base
    objects = [
        {"name": "production_base_body", "type": "MESH",
         "vertices": 11211, "vertex_groups": groups},
        {"name": "Beeruz_Armature", "type": "ARMATURE",
         "bones": {g: {"parent": None} for g in groups}},
    ]
    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)

    ring_bones = [f for f in result["findings"]
                  if f["code"] == I.FORBIDDEN_BONE]
    ring_groups = [f for f in result["findings"]
                   if f["code"] == I.FORBIDDEN_VERTEX_GROUP]
    assert len(ring_bones) == 6, result["findings"]
    assert len(ring_groups) == 6, result["findings"]
    assert {f["bone"] for f in ring_bones} == {
        "Ring1.L", "Ring1.R", "Ring2.L", "Ring2.R", "Ring3.L", "Ring3.R"}

    # Every Ring finding must SAY Ring, in text a human reads.
    for finding in ring_bones + ring_groups:
        assert "Ring" in finding["message"]

    # And nothing in this refusal may be phrased as a total count.
    for finding in result["findings"]:
        assert not re.search(r"\b\d+\s+bones\b", finding["message"]), finding
        assert "bone_count" not in finding["message"]


def test_production_base_is_a_different_rig_not_a_broken_zyvrax(
        production_base, contract):
    """Six shared names out of fifty-nine.

    Worth locking, because 'Zyvrax is missing bones' and 'this is not
    Zyvrax' lead to opposite actions.
    """
    data, groups = production_base
    zy = set(_armature(I.from_inventory(_capture(CAPTURES[0])))["bones"])
    assert sorted(set(groups) & zy) == [
        "Chest", "Head", "Hips", "Neck", "Spine", "UpperChest"]


# --- twist bones: the correction-3 case ------------------------------

def test_a_zyvrax_rig_with_two_extra_twist_bones_still_passes(
        zyvrax, contract):
    """The reason count-based identity is banned.

    The twist bones are INSERTED into the chain -- LowerArm is
    re-parented onto the twist -- because that is what a real twist
    bone does. A direct-parent assertion would refuse this; ancestry
    does not.
    """
    objects = [dict(o) for o in zyvrax]
    arm = next(o for o in objects if o["type"] == "ARMATURE")
    bones = {k: dict(v) for k, v in arm["bones"].items()}
    for side in ("Left", "Right"):
        twist = f"{side}UpperArmTwist1"
        bones[twist] = {"parent": f"{side}UpperArm",
                        "head": [0, 0, 0], "tail": [0, 0, 0.1]}
        bones[f"{side}LowerArm"]["parent"] = twist
    arm["bones"] = bones

    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)
    assert result["ok"], result["findings"]
    assert result["bone_count"] == 61
    # Accepted in SILENCE -- a recognised twist bone is not even an
    # observation.
    assert result["observations"] == []


def test_an_unrecognised_extra_bone_is_reported_but_not_refused(
        zyvrax, contract):
    """Report, never refuse. Blocking an unnamed bone is how a check
    starts obstructing legitimate work."""
    objects = [dict(o) for o in zyvrax]
    arm = next(o for o in objects if o["type"] == "ARMATURE")
    arm["bones"] = dict(arm["bones"],
                        WingFlap3=({"parent": "UpperChest"}))
    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)
    assert result["ok"], result["findings"]
    assert [o["bone"] for o in result["observations"]] == ["WingFlap3"]
    assert result["observations"][0]["code"] == I.UNRECOGNISED_BONE


def test_the_core_bone_set_digest_survives_added_twist_bones(zyvrax,
                                                             contract):
    """The digest that is meant to be stable across the rebuild, is."""
    arm = _armature(zyvrax)
    before = I.core_bone_set_digest(set(arm["bones"]), contract)
    grown = set(arm["bones"]) | {"LeftUpperArmTwist1", "RightUpperArmTwist1"}
    assert I.core_bone_set_digest(grown, contract) == before
    # ...while the topology digest deliberately is NOT.
    topo = I.skeleton_topology_digest(arm["bones"])
    added = dict(arm["bones"], LeftUpperArmTwist1={"parent": "LeftUpperArm"})
    assert I.skeleton_topology_digest(added) != topo


# --- a missing core bone ---------------------------------------------

def test_a_zyvrax_rig_missing_a_required_core_bone_fails(zyvrax, contract):
    objects = [dict(o) for o in zyvrax]
    arm = next(o for o in objects if o["type"] == "ARMATURE")
    bones = {k: dict(v) for k, v in arm["bones"].items()}
    del bones["LeftHand"]
    arm["bones"] = bones

    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)
    assert not result["ok"]
    missing = [f for f in result["findings"]
               if f["code"] == I.MISSING_CORE_BONE]
    assert [f["bone"] for f in missing] == ["LeftHand"]
    assert "LeftHand" in missing[0]["message"]
    # The armature it inspected is named, so the finding is actionable.
    assert missing[0]["armature"] == "Beeruz_Armature"


def test_a_missing_character_bone_fails_too(zyvrax, contract):
    """A Zyvrax with no tail is not Zyvrax -- but it is named, not
    counted."""
    objects = [dict(o) for o in zyvrax]
    arm = next(o for o in objects if o["type"] == "ARMATURE")
    arm["bones"] = {k: v for k, v in arm["bones"].items() if k != "Tail6"}
    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)
    assert not result["ok"]
    assert ["Tail6"] == [f["bone"] for f in result["findings"]
                         if f["code"] == I.MISSING_CORE_BONE]


def test_a_broken_ancestry_fails_even_with_every_bone_present(zyvrax,
                                                              contract):
    """Same names, wrong skeleton. The count is unchanged."""
    objects = [dict(o) for o in zyvrax]
    arm = next(o for o in objects if o["type"] == "ARMATURE")
    bones = {k: dict(v) for k, v in arm["bones"].items()}
    bones["LeftHand"]["parent"] = "Hips"       # hand off the pelvis
    arm["bones"] = bones

    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)
    assert not result["ok"]
    broken = [f for f in result["findings"]
              if f["code"] == I.BROKEN_CORE_ANCESTRY]
    assert "LeftHand" in [f["bone"] for f in broken]
    assert result["bone_count"] == 59


def test_a_removed_digit_is_a_digit_finding_not_only_a_missing_bone(
        zyvrax, contract):
    objects = [dict(o) for o in zyvrax]
    arm = next(o for o in objects if o["type"] == "ARMATURE")
    arm["bones"] = {k: v for k, v in arm["bones"].items()
                    if not k.startswith("LeftMiddle")}
    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)
    assert not result["ok"]
    digit = [f for f in result["findings"]
             if f["code"] == I.DIGIT_STRUCTURE_WRONG]
    assert len(digit) == 1
    assert digit[0]["side"] == "Left"
    assert digit[0]["complete_digits"] == ["Thumb", "Index", "Little"]


# --- aliases ---------------------------------------------------------

def test_both_historical_aliases_resolve_to_one_identity(zyvrax, contract):
    """`lord-beeruz` is still the live name of builds/_work,
    assets/reference and every campaign ledger key. Both names are one
    character."""
    results = [
        I.assert_avatar(zyvrax, alias, contract=contract)
        for alias in ("lord-zyvrax", "lord-beeruz")
    ]
    for result in results:
        assert result["ok"], result["findings"]
        assert result["resolved_to"] == "lord-zyvrax"
    assert results[0]["digests"] == results[1]["digests"]


@pytest.mark.parametrize("alias", [
    "lord-zyvrax", "lord-beeruz", "zyvrax", "beeruz",
    "Lord Zyvrax", "Lord Beeruz", "LORD-ZYVRAX", "lord_beeruz",
])
def test_the_alias_inventory_actually_found_in_the_repo_resolves(alias,
                                                                 contract):
    """Case and -/_/space are formatting, not identity."""
    assert I.resolve_alias(contract, alias) == "lord-zyvrax"


@pytest.mark.parametrize("alias", [
    "gumbo-gator", "kairo", "lord-zyvrex", "beeru", "", None,
    "production-base-body",
])
def test_an_unknown_alias_fails_closed(alias, contract):
    assert I.resolve_alias(contract, alias) is None


@pytest.mark.parametrize("token", [
    "lord-beeruz-references",
    "beeruz-meshy-7-live1",
    "lord-zyvrax-avatar",
    "lb1d-beeruz-body",
])
def test_a_token_that_merely_contains_an_alias_does_not_resolve(token,
                                                                contract):
    """These are registry keys, campaign ids and Unity project names.

    Each contains a live alias. None of them names a character, and a
    resolver loose enough to accept them would let a ledger key select
    a rig.
    """
    assert I.resolve_alias(contract, token) is None


def test_an_unresolved_alias_is_a_finding_not_a_silent_pass(zyvrax,
                                                            contract):
    result = I.assert_avatar(zyvrax, "gumbo-gator", contract=contract)
    assert not result["ok"]
    assert I.ALIAS_UNRESOLVED in _codes(result)
    assert result["resolved_to"] is None


def test_find_contract_keeps_the_direct_historical_id_and_refuses_the_shared_alias():
    """CHANGED 2026-09-11 with the Lord Z rebuild. `lord-beeruz` used to
    resolve here to the one contract that claimed it. It is now claimed
    by BOTH `lord-zyvrax.json` (version 1, the historical four-digit rig)
    and `lord-z.json` (version 2, the current five-digit lineage), and a
    first-match would let a free alias reinterpret old evidence -- so it
    is ambiguous and refuses. The direct historical id still resolves
    its version-1 file, exactly as before."""
    with pytest.raises(I.IdentityError, match="ambiguous"):
        I.find_contract(REPO, "lord-beeruz")
    assert I.find_contract(REPO, "lord-zyvrax")["avatar_id"] == "lord-zyvrax"
    assert I.find_contract(REPO, "lord-zyvrax")["schema"] == I.SCHEMA_V1


def test_find_contract_fails_closed_on_an_unknown_character():
    with pytest.raises(I.IdentityError):
        I.find_contract(REPO, "not-a-character")


# --- subject selection -----------------------------------------------

def test_two_armatures_refuse_rather_than_taking_the_first(zyvrax,
                                                           contract):
    """`armature_of` returns the FIRST armature. That is the defect."""
    objects = list(zyvrax) + [
        {"name": "SomeOtherRig", "type": "ARMATURE",
         "bones": {"Hips": {"parent": None}}},
    ]
    # The contract name still disambiguates, so this one is fine...
    assert I.assert_avatar(objects, "lord-zyvrax", contract=contract)["ok"]

    # ...but two UNRECOGNISED armatures must refuse, not guess.
    anonymous = [
        {"name": "RigA", "type": "ARMATURE", "bones": {"Hips": {"parent": None}}},
        {"name": "RigB", "type": "ARMATURE", "bones": {"Hips": {"parent": None}}},
    ]
    result = I.assert_avatar(anonymous, "lord-zyvrax", contract=contract)
    assert not result["ok"]
    assert I.AMBIGUOUS_ARMATURE in _codes(result)


def test_no_armature_at_all_is_a_finding_not_a_crash(contract):
    """`armature_of` raises SystemExit here, which kills the process and
    loses every other finding."""
    result = I.assert_avatar(
        [{"name": "Beeruz_Body", "type": "MESH", "vertices": 10}],
        "lord-zyvrax", contract=contract)
    assert not result["ok"]
    assert I.NO_ARMATURE in _codes(result)


def test_the_biggest_mesh_fallback_is_labelled_as_a_fallback(contract):
    """`_shell` takes the biggest mesh and calls it a virtue. Keeping the
    rule is fine; keeping it SILENT is not."""
    objects = [
        {"name": "Unknown_Small", "type": "MESH", "vertices": 10},
        {"name": "Unknown_Big", "type": "MESH", "vertices": 900},
        {"name": "Beeruz_Armature", "type": "ARMATURE", "bones": {}},
    ]
    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)
    assert result["inspected"]["body_mesh"] == "Unknown_Big"
    assert result["inspected"]["body_mesh_chosen_by"].startswith("FALLBACK")


def test_the_eye_name_collision_is_recorded_in_the_contract(contract):
    """`LeftEye` is both a bone and a mesh. Any resolver that ignores
    datablock type picks the wrong one."""
    collision = contract["objects"]["name_collision"]
    assert collision["names"] == ["LeftEye", "RightEye"]
    objects = I.from_inventory(_capture(CAPTURES[0]))
    meshes = {o["name"] for o in objects if o["type"] == "MESH"}
    bones = set(_armature(objects)["bones"])
    assert {"LeftEye", "RightEye"} <= meshes & bones


# --- refusals are complete -------------------------------------------

def test_every_violation_is_reported_at_once(zyvrax, contract):
    """All-errors-at-once, the discipline `factory validate` uses.

    A gate that stops at the first finding makes a human run it N times
    to learn N things.
    """
    objects = [dict(o) for o in zyvrax]
    arm = next(o for o in objects if o["type"] == "ARMATURE")
    bones = {k: dict(v) for k, v in arm["bones"].items()}
    del bones["LeftHand"]
    del bones["LeftMiddleProximal"]
    bones["Ring1.L"] = {"parent": "LeftLowerArm"}
    arm["bones"] = bones

    result = I.assert_avatar(objects, "not-a-character", contract=contract)
    codes = set(_codes(result))
    assert {I.ALIAS_UNRESOLVED, I.MISSING_CORE_BONE, I.FORBIDDEN_BONE,
            I.DIGIT_STRUCTURE_WRONG} <= codes


def test_ring_is_named_even_when_the_rig_is_otherwise_unrecognisable(
        contract):
    """The incident in one test.

    A rig missing almost every core bone must still say RING. If the
    Ring check sat behind a core-bone gate, the one finding that
    identifies the file would never print.
    """
    result = I.assert_avatar(
        [{"name": "Beeruz_Armature", "type": "ARMATURE",
          "bones": {"Ring1.R": {"parent": None}}}],
        "lord-zyvrax", contract=contract)
    assert not result["ok"]
    ring = [f for f in result["findings"] if f["code"] == I.FORBIDDEN_BONE]
    assert [f["bone"] for f in ring] == ["Ring1.R"]


@pytest.mark.parametrize("name", [
    "Ring1.L", "Ring2.R", "LeftRingProximal", "RightRingDistal", "ring3.l",
])
def test_ring_is_caught_in_every_naming_convention(name, contract):
    """Two conventions are live in this repo -- `Ring1.L` in the v2
    builder and `LeftRingProximal` in Unity Humanoid. Both are Ring."""
    result = I.assert_avatar(
        [{"name": "Beeruz_Armature", "type": "ARMATURE",
          "bones": {name: {"parent": None}}}],
        "lord-zyvrax", contract=contract)
    assert [f["bone"] for f in result["findings"]
            if f["code"] == I.FORBIDDEN_BONE] == [name]


@pytest.mark.parametrize("name", [
    "Ringmaster", "Herring", "StringBone", "Bearing", "Earring", "Spring",
])
def test_the_ring_pattern_does_not_eat_innocent_names(name, contract):
    """A forbidden pattern that over-matches is how a legitimate bone
    gets deleted. `Herring` is not a digit."""
    result = I.assert_avatar(
        [{"name": "Beeruz_Armature", "type": "ARMATURE",
          "bones": {name: {"parent": None}}}],
        "lord-zyvrax", contract=contract)
    assert [f["bone"] for f in result["findings"]
            if f["code"] == I.FORBIDDEN_BONE] == []


# --- the digests do what the contract says they do -------------------

def test_the_contract_pins_the_measured_identity_digests(zyvrax, contract):
    """The values written into the contract are the values the code
    produces -- so the contract cannot quietly go stale."""
    arm = _armature(zyvrax)
    hashes = contract["hashes"]
    assert (hashes["skeleton_topology_digest"]["value"]
            == I.skeleton_topology_digest(arm["bones"]))
    assert (hashes["core_bone_set_digest"]["value"]
            == I.core_bone_set_digest(set(arm["bones"]), contract))


def test_the_provenance_digests_are_labelled_as_provenance(contract):
    """The point of the hashes block: which hash may answer which
    question."""
    hashes = contract["hashes"]
    for name in ("skeleton_topology_digest", "core_bone_set_digest"):
        assert hashes[name]["identity_grade"].startswith("IDENTITY")
        assert hashes[name]["value_status"] == "MEASURED"
    for name in ("armature_rest_digest", "source_blend_sha256",
                 "generation_digest"):
        assert hashes[name]["identity_grade"].startswith("PROVENANCE")
        assert hashes[name]["value"] is None


def test_the_rest_digest_is_stable_for_one_rig_and_moves_for_another(
        zyvrax):
    """It is a version pin, and a version pin must at least be a
    function."""
    arm = _armature(zyvrax)
    assert (I.armature_rest_digest(arm["bones"])
            == I.armature_rest_digest(arm["bones"]))
    moved = {k: dict(v) for k, v in arm["bones"].items()}
    moved["Hips"] = dict(moved["Hips"],
                         head=[c + 0.001 for c in moved["Hips"]["head"]])
    assert I.armature_rest_digest(moved) != I.armature_rest_digest(
        arm["bones"])


@pytest.mark.parametrize("nudge_m", [1e-9, 1e-8, 1e-7, 1e-6])
def test_quantisation_does_NOT_make_the_rest_digest_noise_proof(nudge_m,
                                                                zyvrax):
    """The claim I had to withdraw, locked so nobody re-makes it.

    I first wrote that a 0.01 mm quantum "absorbs float32 noise". It
    does not. A nudge of one NANOMETRE — five orders of magnitude below
    the quantum — already moves the digest, because some coordinate is
    always sitting near a bucket boundary and 354 components give that
    plenty of chances.

    This is the third independent reason `armature_rest_digest` is
    PROVENANCE ONLY. If it were ever promoted to an identity or even an
    equality test, this test is what says why it cannot be.
    """
    arm = _armature(zyvrax)
    nudged = {
        k: dict(v,
                head=[c + nudge_m for c in v["head"]],
                tail=[c + nudge_m for c in v["tail"]])
        for k, v in arm["bones"].items()
    }
    assert I.armature_rest_digest(nudged) != I.armature_rest_digest(
        arm["bones"])
    # ...while the identity digests are completely unmoved by it.
    assert I.skeleton_topology_digest(nudged) == I.skeleton_topology_digest(
        arm["bones"])


# --- the disagreements this lane found, locked so they are not lost --

def test_the_parity_contract_disagreements_are_still_true(contract):
    """Each recorded disagreement is re-derived from the files.

    STATUS-DRIVEN IN BOTH DIRECTIONS. For every item marked OPEN this
    asserts the DEFECT is still present; for every item marked RESOLVED
    it asserts the FIX is present. So the block turns red when a finding
    is repaired without being recorded AND when a recorded repair
    regresses. A finding nobody re-checks becomes folklore -- and so
    does a fix.

    Originally this asserted the broken state unconditionally. Z1-D then
    repaired two of the five, which is exactly the collision it was
    written to cause; the assertions below are the resolution, not a
    relaxation.
    """
    parity = json.loads(
        (REPO / "contracts" / "avatar-parity" / "lord-zyvrax.json")
        .read_text(encoding="utf-8"))
    manifest = json.loads(
        (REPO / "manifests" / "lord-zyvrax.json").read_text(encoding="utf-8"))

    items = {d["id"]: d for d in contract["disagreements_for_the_lead"]["items"]}
    assert {"parity-core-bone-count-48",
            "parity-humanoid-mapping-cite-unresolvable",
            "parity-required-mappings-omits-two",
            "parity-measurements-have-no-values",
            "production-base-orphan-ring-weights"} <= set(items)
    for rec in items.values():
        assert rec["status"] in ("OPEN", "RESOLVED", "RESOLVED_IN_CONTRACT"), rec
        assert rec.get("status_why"), rec["id"]

    # The rig this contract describes has 59 bones, always.
    assert len(_armature(I.from_inventory(_capture(CAPTURES[0])))["bones"]) == 59

    # 1. core_bone_count: withdrawn to null, NOT corrected to 59.
    count = parity["skeleton"]["core_bone_count"]
    if items["parity-core-bone-count-48"]["status"] == "OPEN":
        assert count == 48
    else:
        assert count is None, (
            "resolution was a WITHDRAWAL; a count here would re-make a "
            "count into identity, which the limb rebuild breaks")

    # 2. the humanoid mapping cite resolves.
    cite = parity["skeleton"]["humanoid_mapping_cite"]
    assert "humanoid" not in manifest["rig"]
    assert "human_bones" in manifest["rig"]
    if items["parity-humanoid-mapping-cite-unresolvable"]["status"] == "OPEN":
        assert cite.endswith("/rig/humanoid")
    else:
        assert cite.endswith("/rig/human_bones")
        assert cite.split("#")[-1].lstrip("/").split("/")[-1] in manifest["rig"]

    # 3. Jaw and UpperChest.
    mapped = {e["bone"] for e in manifest["rig"]["human_bones"]}
    required = set(parity["unity_humanoid"]["required_mappings"])
    if items["parity-required-mappings-omits-two"]["status"] == "OPEN":
        assert required < mapped
        assert sorted(mapped - required) == ["Jaw", "UpperChest"]
        # ...and identity refuses their absence even while parity does not.
        assert {"Jaw", "UpperChest"} <= set(contract["core_bones"]["required"])
    else:
        assert mapped == required

    # 4. the measurements block carries values, bands and evidence.
    measurements = {k: v for k, v in parity["measurements"].items()
                    if not k.startswith("_")}
    with_values = [k for k, v in measurements.items() if "value_mm" in v]
    if items["parity-measurements-have-no-values"]["status"] == "OPEN":
        assert not with_values
    else:
        assert sorted(with_values) == sorted(measurements)
        for name, row in measurements.items():
            assert row.get("status"), name
        # The resolution is explicitly CONTRACT-ONLY: enforcement is unwired.
        assert "_producer_requirements" in parity["measurements"]


def test_production_base_carries_orphan_ring_weights(production_base):
    """It declares `vrchat-humanoid-v2`, and that skeleton defines no
    Ring bone. The six Ring groups are orphans in their own declared
    skeleton -- exactly the `no_orphan_ring_weights` assertion the
    parity contract names and nothing evaluates.
    """
    data, groups = production_base
    from builder.v2 import skeleton2

    v2 = set(skeleton2.BONE_NAMES_V2)
    assert len(v2) == 48
    assert not [b for b in v2 if "Ring" in b]
    assert sorted(set(groups) - v2) == [
        "Ring1.L", "Ring1.R", "Ring2.L", "Ring2.R", "Ring3.L", "Ring3.R"]
