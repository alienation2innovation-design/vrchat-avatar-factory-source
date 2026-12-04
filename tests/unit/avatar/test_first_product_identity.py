"""First products must not borrow a predecessor's identity or verdicts."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from factory.avatar import identity as I

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def first_product():
    core = ["Hips", "Spine", "Chest", "UpperChest", "Neck", "Head", "Jaw",
            "LeftEye", "RightEye"]
    ancestry = {"Spine": "Hips", "Chest": "Spine", "UpperChest": "Chest",
                "Neck": "UpperChest", "Head": "Neck", "Jaw": "Head",
                "LeftEye": "Head", "RightEye": "Head"}
    for side in ("Left", "Right"):
        for chain, parent in ((("Shoulder", "UpperArm", "LowerArm", "Hand"), "UpperChest"),
                              (("UpperLeg", "LowerLeg", "Foot", "Toes"), "Hips")):
            for part in chain:
                name = side + part
                core.append(name)
                ancestry[name] = parent
                parent = name
        for digit in ("Thumb", "Index", "Middle", "Ring", "Little"):
            parent = side + "Hand"
            for joint in ("Proximal", "Intermediate", "Distal"):
                name = side + digit + joint
                core.append(name)
                ancestry[name] = parent
                parent = name
    return {
        "schema": "af-identity-contract/3", "contract_id": "relay-identity",
        "version": "3.0.0", "avatar_id": "relay", "display_name": "Relay",
        "lineage_id": "relay-v1", "origin": "FIRST_PRODUCT",
        "why": "Intended identity; no generated model or measured evidence exists.",
        "identity_is_not_a_count": {"rule": "No total bone count.", "instead": "Names and ancestry."},
        "aliases": {"why": "Original product.", "canonical_slug": "relay",
                    "slugs": ["relay"], "bare_stems": [], "display_names": ["Relay"],
                    "datablock_prefixes": ["Relay_"],
                    "not_an_avatar_id": {"why": "Lineage is not product.", "tokens": ["relay-v1"]}},
        "objects": {"why": "Intended names only.", "armature_names": ["Relay_Armature"],
                    "body_mesh_names": ["Relay_Body"], "companion_mesh_names": []},
        "core_bones": {"why": "Intended Humanoid requirements.", "required": core,
                       "character_bones": {"why": "No additional required bones.", "required": []},
                       "ancestry": {"why": "Helper insertion allowed.", "descendant_of": ancestry}},
        "forbidden": {"why": "No inherited four-digit exclusions.",
                      "bone_patterns": [], "vertex_group_patterns": []},
        "digits": {"why": "Five-digit design.", "count_per_hand": 5,
                   "names": ["Thumb", "Index", "Middle", "Ring", "Little"],
                   "joints": ["Proximal", "Intermediate", "Distal"],
                   "bone_name": "{side}{digit}{joint}", "sides": ["Left", "Right"]},
        "optional_deformation_bones": {"why": "Helper bones are permitted.",
                                       "patterns": ["^(Left|Right).*Helper[0-9]*$"],
                                       "unmatched_extra_bones": {"policy": "report_not_refuse", "why": "Review extras."}},
        "publish": {"why": "A future separately authorized first upload.", "blueprint_id_reuse": "FORBIDDEN"},
    }


def _load(tmp_path, doc):
    path = tmp_path / "subject.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return I.load_contract(None, REPO, path=path)


def _rig(doc):
    parents = doc["core_bones"]["ancestry"]["descendant_of"]
    bones = {name: {"parent": parents.get(name)} for name in doc["core_bones"]["required"]}
    return [{"name": "Relay_Armature", "type": "ARMATURE", "bones": bones},
            {"name": "Relay_Body", "type": "MESH", "vertices": 10, "vertex_groups": list(bones)}]


def test_new_five_digit_product_needs_no_predecessor(tmp_path, first_product):
    doc = _load(tmp_path, first_product)
    assert I.assert_avatar(_rig(doc), "Relay", contract=doc)["ok"]
    assert "supersedes" not in doc
    assert "predecessor_manifest" not in doc["publish"]


@pytest.mark.parametrize("path,value", [
    (("digits", "count_per_hand"), 4),
    (("digits", "names"), ["Thumb", "Index", "Middle", "Little"]),
    (("core_bones", "ancestry", "descendant_of", "RightRingProximal"), "LeftHand"),
    (("core_bones", "ancestry", "descendant_of", "LeftRingDistal"), "LeftHand"),
    (("core_bones", "ancestry", "descendant_of", "Head"), "MissingBone"),
    (("core_bones", "ancestry", "descendant_of", "Spine"), "Head"),
    (("aliases", "canonical_slug"), "lord-z"),
    (("aliases", "slugs"), ["relay", "relay-v1"]),
    (("aliases", "slugs"), ["relay", "prior-avatar"]),
    (("forbidden", "bone_patterns"), ["Ring"]),
    (("optional_deformation_bones", "patterns"), ["["]),
    (("origin",), "REBUILD"),
    (("supersedes",), {"contract_path": "contracts/identity/lord-z.json", "sha256": "1" * 64}),
    (("publish", "predecessor_manifest"), {"path": "manifests/lord-z.json", "sha256": "1" * 64}),
])
def test_bad_first_product_declaration_refuses(tmp_path, first_product, path, value):
    doc = copy.deepcopy(first_product)
    node = doc
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(I.IdentityError):
        _load(tmp_path, doc)


def test_rig_still_refuses_missing_ring_and_wrong_subject(tmp_path, first_product):
    doc = _load(tmp_path, first_product)
    objects = _rig(doc)
    del objects[0]["bones"]["RightRingDistal"]
    result = I.assert_avatar(objects, "relay", contract=doc)
    assert not result["ok"]
    assert I.DIGIT_STRUCTURE_WRONG in {row["code"] for row in result["findings"]}
    assert not I.assert_avatar(_rig(doc), "lord-z", contract=doc)["ok"]


def _repo(tmp_path, first_product):
    (tmp_path / "contracts/identity").mkdir(parents=True)
    shutil.copytree(REPO / "schema", tmp_path / "schema")
    (tmp_path / "contracts/identity/relay.json").write_text(json.dumps(first_product), encoding="utf-8")
    return tmp_path


def test_first_product_lookup_and_bound_lineage(tmp_path, first_product):
    root = _repo(tmp_path, first_product)
    assert I.find_contract(root, "Relay")["avatar_id"] == "relay"
    product = I.resolve_product(root, "Relay")
    assert product["product_id"] == "relay"
    assert product["lineage_id"] == "relay-v1"
    assert product["historical_contract_path"] is None
    with pytest.raises(I.IdentityError):
        I.resolve_product(root, "relay-v1")
    path = root / "contracts/identity/relay.json"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    binding = I.IdentityBinding("relay", "relay-v1", "contracts/identity/relay.json", sha)
    assert I.load_bound_contract(binding, root)["avatar_id"] == "relay"
    for wrong in (I.IdentityBinding("lord-z", "relay-v1", binding.contract_path, sha),
                  I.IdentityBinding("relay", "lord-z-full-rebuild-v1", binding.contract_path, sha)):
        with pytest.raises(I.IdentityError):
            I.load_bound_contract(wrong, root)


def test_first_product_does_not_win_an_ambiguous_alias_by_filename(tmp_path, first_product):
    root = _repo(tmp_path, first_product)
    other = copy.deepcopy(first_product)
    other.update(avatar_id="other", contract_id="other-identity", lineage_id="other-v1", display_name="Other")
    other["aliases"].update(canonical_slug="other", slugs=["other"], bare_stems=["relay"], display_names=["Other"])
    other["aliases"]["not_an_avatar_id"]["tokens"] = ["other-v1"]
    (root / "contracts/identity/other.json").write_text(json.dumps(other), encoding="utf-8")
    for token in ("relay", "Relay"):
        with pytest.raises(I.IdentityError, match="ambiguous|head contracts"):
            I.find_contract(root, token)
        with pytest.raises(I.IdentityError, match="head contracts"):
            I.resolve_product(root, token)


def test_committed_relay_is_intended_first_lineage_only():
    doc = I.load_contract("relay", REPO)
    assert doc["origin"] == "FIRST_PRODUCT"
    assert doc["lineage_id"] == "relay-v1"
    assert doc["digits"]["count_per_hand"] == 5
    assert I.resolve_product(REPO, "Relay")["product_id"] == "relay"
