"""Lord Z's identity: version 2, five digits, lineage-bound.

WHY VERSION 2 AND NOT AN EDIT. `contracts/identity/lord-zyvrax.json`
is TRUE of the historical rig -- four digits, no Ring -- and every
consumer of it stays byte-compatible. The rebuilt character is the same
character with the approved five-digit hands, so it gets a new contract
under a new schema version and the old one is preserved to the byte.

WHY A BINDING AND NOT AN ALIAS. `lord-beeruz` and `lord-zyvrax` are
aliases of Lord Z, and they are ALSO the exact ids of the historical
four-digit contract. A free alias therefore cannot select a current
contract: a candidate names its contract by path and full sha256, and
`find_contract` refuses an alias two contracts claim. A direct
historical id keeps resolving its version-1 file, because historical
evidence is never reinterpreted.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from factory.avatar import identity as I
from factory.avatar.identity import (
    IdentityBinding,
    IdentityError,
    binding_from_manifest,
    current_lord_z_binding,
    find_contract,
    load_bound_contract,
    load_contract,
)

REPO = Path(__file__).resolve().parents[3]

PREDECESSOR_PINS = {
    "contracts/identity/lord-zyvrax.json":
        "e6ca33e6f4f89cd816ba9099a098730e01168b37b3c4624dd20b2e3216eb4494",
    "manifests/lord-zyvrax.json":
        "be356cb4bb36c2def785efcfd424a346409c5a1bcebfa8f46a57c35b69d24303",
    "briefs/lord-beeruz.md":
        "8d12ed9f469c708130d2af9555871928acfc97c43bf97b06dfc23beb86ce7466",
}

FIVE = ["Thumb", "Index", "Middle", "Ring", "Little"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def repo_root():
    return REPO


@pytest.fixture(scope="module")
def contract(repo_root):
    return load_contract("lord-z", repo_root)


def synthetic_manifest(identity: IdentityBinding) -> dict:
    return {
        "manifest_version": "0.2.0",
        "avatar": {"id": identity.avatar_id, "name": "Lord Z"},
        "identity": {
            "avatar_id": identity.avatar_id,
            "lineage_id": identity.lineage_id,
            "contract_path": identity.contract_path,
            "contract_sha256": identity.contract_sha256,
        },
    }


# --- dispatch ----------------------------------------------------------

def test_new_lineage_requires_the_bound_v2_contract(repo_root):
    manifest = synthetic_manifest(identity=current_lord_z_binding(repo_root))
    contract = load_bound_contract(manifest, repo_root)
    assert contract["schema"] == "af-identity-contract/2"
    assert contract["digits"]["names"] == FIVE


def test_historical_exact_id_keeps_the_v1_contract(repo_root):
    assert load_contract("lord-zyvrax", repo_root)["schema"] == (
        "af-identity-contract/1")
    assert load_contract("lord-zyvrax", repo_root)["digits"][
        "count_per_hand"] == 4


def test_unbound_historical_alias_is_ambiguous(repo_root):
    with pytest.raises(IdentityError, match="ambiguous"):
        find_contract(repo_root, "lord-beeruz")


def test_direct_ids_still_resolve_by_filename(repo_root):
    assert find_contract(repo_root, "lord-z")["avatar_id"] == "lord-z"
    assert find_contract(repo_root, "lord-zyvrax")["avatar_id"] == (
        "lord-zyvrax")


def test_v1_and_v2_do_not_share_a_validator(repo_root):
    assert {I.SCHEMA_V1, I.SCHEMA_V2} <= set(I.VALIDATORS)
    assert I.VALIDATORS[I.SCHEMA_V1] is not I.VALIDATORS[I.SCHEMA_V2]


def test_an_unknown_schema_version_is_refused(tmp_path, repo_root):
    doc = dict(load_contract("lord-z", repo_root))
    doc["schema"] = "af-identity-contract/999"
    path = tmp_path / "x.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(IdentityError, match="schema"):
        load_contract("lord-z", repo_root, path=path)


# --- the binding --------------------------------------------------------

def test_the_current_binding_names_the_committed_contract_by_full_hash(
        repo_root):
    binding = current_lord_z_binding(repo_root)
    assert binding == IdentityBinding(
        avatar_id="lord-z",
        lineage_id="lord-z-full-rebuild-v1",
        contract_path="contracts/identity/lord-z.json",
        contract_sha256=_sha(repo_root / "contracts/identity/lord-z.json"))


def test_binding_from_manifest_requires_every_field(repo_root):
    good = synthetic_manifest(current_lord_z_binding(repo_root))
    assert binding_from_manifest(good) == current_lord_z_binding(repo_root)
    for key in ("avatar_id", "lineage_id", "contract_path",
                "contract_sha256"):
        broken = json.loads(json.dumps(good))
        del broken["identity"][key]
        with pytest.raises(IdentityError, match=key):
            binding_from_manifest(broken)
    with pytest.raises(IdentityError, match="identity"):
        binding_from_manifest({"avatar": {"id": "lord-z"}})


def test_a_stale_contract_hash_refuses_adoption(repo_root):
    binding = current_lord_z_binding(repo_root)
    stale = IdentityBinding(binding.avatar_id, binding.lineage_id,
                            binding.contract_path, "0" * 64)
    with pytest.raises(IdentityError, match="sha256"):
        load_bound_contract(synthetic_manifest(stale), repo_root)


def test_a_binding_may_not_point_the_new_lineage_at_the_old_contract(
        repo_root):
    old = repo_root / "contracts/identity/lord-zyvrax.json"
    wrong = IdentityBinding("lord-z", "lord-z-full-rebuild-v1",
                            "contracts/identity/lord-zyvrax.json", _sha(old))
    with pytest.raises(IdentityError, match="avatar_id"):
        load_bound_contract(synthetic_manifest(wrong), repo_root)


def test_a_binding_cannot_escape_the_contract_directory(repo_root):
    wrong = IdentityBinding("lord-z", "lord-z-full-rebuild-v1",
                            "../manifests/lord-zyvrax.json", "0" * 64)
    with pytest.raises(IdentityError, match="contract_path"):
        load_bound_contract(synthetic_manifest(wrong), repo_root)


def test_a_free_alias_cannot_upgrade_old_evidence(repo_root):
    """A manifest naming only `lord-beeruz` binds nothing: adoption goes
    through `load_bound_contract`, and there is no alias route."""
    with pytest.raises(IdentityError, match="identity"):
        load_bound_contract({"avatar": {"id": "lord-beeruz"}}, repo_root)


# --- what version 2 asserts ---------------------------------------------

def test_the_contract_is_lord_z_in_its_current_lineage(contract):
    assert contract["avatar_id"] == "lord-z"
    assert contract["display_name"] == "Lord Z"
    assert contract["lineage_id"] == "lord-z-full-rebuild-v1"


def test_five_digits_with_one_chain_per_digit_per_side(contract):
    digits = contract["digits"]
    assert digits["count_per_hand"] == 5
    assert digits["names"] == FIVE
    assert digits["joints"] == ["Proximal", "Intermediate", "Distal"]
    assert digits["sides"] == ["Left", "Right"]
    required = set(contract["core_bones"]["required"])
    chains = {f"{s}{d}{j}" for s in digits["sides"] for d in FIVE
              for j in digits["joints"]}
    assert len(chains) == 30
    assert chains <= required
    ancestry = contract["core_bones"]["ancestry"]["descendant_of"]
    for side in ("Left", "Right"):
        for digit in FIVE:
            assert ancestry[f"{side}{digit}Proximal"] == f"{side}Hand"


def test_ring_is_required_not_forbidden(contract):
    patterns = [re.compile(p) for p in
                contract["forbidden"]["bone_patterns"]
                + contract["forbidden"]["vertex_group_patterns"]]
    for name in ("LeftRingProximal", "RightRingDistal", "Ring1.L"):
        assert not any(p.search(name) for p in patterns), name


def test_a_contradictory_forbidden_ring_pattern_is_refused(tmp_path,
                                                          repo_root):
    doc = json.loads(
        (repo_root / "contracts/identity/lord-z.json").read_text(encoding="utf-8"))
    doc["forbidden"]["bone_patterns"] = ["(?<=[a-z])Ring(?![a-z])"]
    path = tmp_path / "lord-z.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(IdentityError, match="Ring"):
        load_contract("lord-z", repo_root, path=path)


@pytest.mark.parametrize("mutation", [
    ("digits.count_per_hand", 4),
    ("digits.names", ["Thumb", "Index", "Middle", "Little"]),
    ("avatar_id", "lord-zyvrax"),
    ("lineage_id", None),
])
def test_version_two_refuses_a_four_digit_or_unbound_edit(tmp_path,
                                                          repo_root,
                                                          mutation):
    key, value = mutation
    doc = json.loads(
        (repo_root / "contracts/identity/lord-z.json").read_text(encoding="utf-8"))
    node = doc
    parts = key.split(".")
    for part in parts[:-1]:
        node = node[part]
    if value is None:
        del node[parts[-1]]
    else:
        node[parts[-1]] = value
    path = tmp_path / "lord-z.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(IdentityError):
        load_contract("lord-z", repo_root, path=path)


def test_version_two_has_no_character_name_count_assertion():
    """The v1 loader hard-coded `count_per_hand must be 4 for this
    character`. v2 validates the count against the enumerated digit
    names; there is no literal number in the validator."""
    import inspect
    source = inspect.getsource(I._check_contract_v2)
    assert "== 4" not in source and "== 5" not in source


def test_the_five_digit_rig_passes_and_a_four_digit_one_is_a_finding(
        contract):
    def rig(digits):
        bones = {}
        for name in contract["core_bones"]["required"]:
            bones[name] = {"parent": None}
        for name in contract["core_bones"]["character_bones"]["required"]:
            bones[name] = {"parent": None}
        for child, parent in contract["core_bones"]["ancestry"][
                "descendant_of"].items():
            bones[child] = {"parent": parent}
        for side in ("Left", "Right"):
            for digit in FIVE:
                if digit not in digits:
                    for joint in ("Proximal", "Intermediate", "Distal"):
                        bones.pop(f"{side}{digit}{joint}", None)
        return [{"name": "LordZ_Armature", "type": "ARMATURE",
                 "bones": bones},
                {"name": "LordZ_Body", "type": "MESH", "vertices": 10,
                 "vertex_groups": list(bones)}]

    ok = I.assert_avatar(rig(FIVE), "lord-z", contract=contract)
    assert ok["ok"], ok["findings"]
    four = I.assert_avatar(rig(["Thumb", "Index", "Middle", "Little"]),
                           "lord-z", contract=contract)
    codes = {f["code"] for f in four["findings"]}
    assert I.DIGIT_STRUCTURE_WRONG in codes
    assert I.MISSING_CORE_BONE in codes


# --- aliases are provenance -------------------------------------------

def test_both_predecessor_names_resolve_to_lord_z(contract):
    for alias in ("lord-beeruz", "Lord Beeruz", "beeruz", "lord-zyvrax",
                  "Lord Zyvrax", "zyvrax", "lord-z", "Lord Z"):
        assert I.resolve_alias(contract, alias) == "lord-z", alias


@pytest.mark.parametrize("token", [
    "lord-beeruz-references", "beeruz-meshy-7-live2", "lord-zyvrax-avatar",
    "lord-z-full-rebuild-v1", "lord-z-avatar", "lb1d-beeruz-body",
    "zyvrax-hand-4", "lord-zz",
])
def test_a_token_that_merely_contains_an_alias_is_not_an_id(contract, token):
    assert I.resolve_alias(contract, token) is None


def test_no_campaign_alias_was_added_for_lord_z():
    """No new paid-generation route is authorised."""
    import importlib
    import sys
    sys.path.insert(0, str(REPO / "tools" / "af"))
    campaign = importlib.import_module("campaign")
    assert "lord-z" not in campaign.CAMPAIGN_ALIASES


# --- the predecessors are untouched ------------------------------------

@pytest.mark.parametrize("rel,sha", sorted(PREDECESSOR_PINS.items()))
def test_predecessor_bytes_are_untouched(repo_root, rel, sha):
    assert _sha(repo_root / rel) == sha


def test_the_contract_records_its_predecessor_by_hash(contract):
    sup = contract["supersedes"]
    assert sup["contract_path"] == "contracts/identity/lord-zyvrax.json"
    assert sup["sha256"] == PREDECESSOR_PINS[
        "contracts/identity/lord-zyvrax.json"]
    assert sup["scope"] == "NEW_WORK_ONLY"


def test_the_old_blueprint_id_is_named_as_never_copied(contract, repo_root):
    old = json.loads(
        (repo_root / "manifests/lord-zyvrax.json").read_text(encoding="utf-8"))
    old_id = old["publish"]["blueprint_id"]
    assert contract["publish"]["blueprint_id_reuse"] == "FORBIDDEN"
    assert old_id not in json.dumps(contract)


def test_the_migration_record_and_brief_exist_without_the_old_framing(
        repo_root):
    brief = (repo_root / "briefs/lord-z.md").read_text(encoding="utf-8")
    migration = (repo_root / "docs/IDENTITY-MIGRATION-LORD-Z.md").read_text(encoding="utf-8")
    assert "stoner" not in brief.lower()
    assert "Lord Beeruz -> Lord Zyvrax -> Lord Z" in migration
    for rel in PREDECESSOR_PINS:
        assert rel in migration, rel
    assert "blueprint" in migration.lower()
    # the brief binds the same approved sources the census binds
    assert "a3fe17f08a18e0435b25213ff3daea7a81093d00acb8f43e66d8055406add27d" in brief
    assert "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037" in brief
    assert "4dfb9985181c00bc8fd10c04b56407b0a777f6167ad9fd283d261e9765805aa0" in brief


def test_sellable_export_forbids_the_predecessor_names(contract):
    tokens = contract["sellable_export"]["forbidden_name_tokens"]
    for tok in ("Beeruz", "Zyvrax", "beeruz", "zyvrax"):
        assert tok in tokens
    assert contract["sellable_export"]["allowlist_cite"].startswith(
        "docs/IDENTITY-MIGRATION-LORD-Z.md")
