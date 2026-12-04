"""`vrchat-humanoid-hand-5` is `vrchat-humanoid-hand-4` with the digit count in its name.

The repository's rule is that an archetype is a SHARED gate list, minted
only when sweeps, gates or thresholds differ. Five digits change none of
them -- every hand gate iterates the digits the ANATOMY contract
declares -- but a certificate that bound the list titled 'four-digit
OPPOSABLE hand' to Lord Z's five-digit hand would misdescribe what it
certifies. So the five-digit list exists, and these tests are what keep
it the same list.

Also pinned: Lord Z's anatomy contract binds it, declares five physical
digits, declares the modelled A-pose rather than claiming a T-pose, and
cites an EMPTY unmapped-slot list that the manifest agrees is empty.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.motion import contracts as contracts_mod

REPO = Path(__file__).resolve().parents[3]
HAND4 = REPO / "contracts" / "motion" / "vrchat-humanoid-hand-4.json"
HAND5 = REPO / "contracts" / "motion" / "vrchat-humanoid-hand-5.json"
LORD_Z = REPO / "contracts" / "anatomy" / "lord-z.json"
MANIFEST = REPO / "manifests" / "lord-z.json"

#: the only keys on which the two archetypes may differ
LABEL_KEYS = {"contract_id", "version", "title", "notes"}


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_hand_5_is_hand_4_outside_its_label():
    h4, h5 = _load(HAND4), _load(HAND5)
    assert set(h4) == set(h5), "the two archetypes carry different keys"
    for key in sorted(set(h4) - LABEL_KEYS):
        assert h4[key] == h5[key], f"hand-5 differs from hand-4 in {key!r}"
    assert h5["contract_id"] == "vrchat-humanoid-hand-5"
    assert "five-digit" in h5["title"]


def test_hand_5_does_not_exempt_the_t_pose_or_the_shoulder_ratio():
    h5 = _load(HAND5)
    for gate in ("rest_is_t_pose", "twist_consumed_at_rest",
                 "shoulder_width_over_crown", "thumb_opposition"):
        assert gate in h5["required_gates"], gate
        assert gate not in [row["gate"] for row in h5["tolerated_unmeasured"]]
    assert h5["not_applicable"] == []


def test_lord_z_binds_hand_5_with_five_physical_digits():
    anatomy, motion = contracts_mod.load_pair(REPO, "lord-z")
    assert motion.contract_id == "vrchat-humanoid-hand-5"
    digits = [d["name"] for d in anatomy.data["hands"]["digits"]]
    assert digits == ["Thumb", "Index", "Middle", "Ring", "Little"]
    assert all(d["physical"] for d in anatomy.data["hands"]["digits"])
    assert all(d["humanoid_slot"] for d in anatomy.data["hands"]["digits"])
    assert anatomy.data["hands"]["digits"][0]["opposable"] is True


def test_lord_z_declares_the_modelled_a_pose_and_no_t_pose_claim():
    data = _load(LORD_Z)
    assert data["rest_pose"]["space"] == "a_pose"
    assert "not claim" in data["rest_pose"]["why"].lower() \
        or "nothing here claims a t-pose" in data["rest_pose"]["why"].lower()


def test_lord_z_unmapped_slots_agree_with_the_manifest():
    data = _load(LORD_Z)
    cite = data["unmapped_slots"]["cite"]
    path, pointer = cite.split("#")
    doc = _load(REPO / path)
    for part in pointer.strip("/").split("/"):
        doc = doc[part]
    assert isinstance(doc, list)
    assert len(doc) == data["unmapped_slots"]["expected_count"] == 0


def test_lord_z_elbow_axes_are_declared_per_side_with_their_measurement():
    data = _load(LORD_Z)
    chains = {c["side"]: c for c in data["arm_chains"]}
    assert set(chains) == {"Left", "Right"}
    for side, chain in chains.items():
        axis = chain["elbow_bend_axis"]
        assert axis["local_axis"] == "Z"
        assert "mm" in axis["measured_by"]
    # mirrored rolls: the sign differs per side and is never mirrored componentwise
    assert chains["Left"]["elbow_bend_axis"]["positive_is_flexion"] is False
    assert chains["Right"]["elbow_bend_axis"]["positive_is_flexion"] is True


@pytest.mark.parametrize("stem", ["lord-z"])
def test_no_archetype_is_named_after_lord_z(stem):
    archetypes = {p.stem for p in (REPO / "contracts" / "motion").glob("*.json")}
    assert not any(a.startswith(stem) for a in archetypes)
