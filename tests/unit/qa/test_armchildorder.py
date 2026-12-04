"""The producer for `arms_unity.humanoid_child_order`.

The gate `arm_chain_is_first_child_in_built_avatar` has existed since
2026-09-15 and NOTHING WROTE ITS FACT, so it read UNMEASURED on every
candidate. These tests hold `factory.qa.armchildorder` to the one thing
that makes it worth having: it reports the order Unity actually
produced, and where it cannot, it reports NOTHING rather than a pass.

The 4.11 fixture below is the real failure, transcribed from
`factory/qa/armgates.py:695-707`:

    LeftUpperArm  -> [LeftElbowContactU, LeftElbowSupport, LeftLowerArm]
    LeftLowerArm  -> [LeftElbowContactL, LeftHand, ...]

The FBX was correct. Unity's importer re-sorts siblings alphabetically
and the corrective system's own bones sort ahead of the chain.
"""
from __future__ import annotations

import json

import pytest

from factory.qa import armchildorder as ACO
from factory.qa import armgates as AG


HEADER = "%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n"


def _go(anchor, name, transform):
    return (
        "--- !u!1 &%d\n"
        "GameObject:\n"
        "  m_ObjectHideFlags: 0\n"
        "  m_Component:\n"
        "  - component: {fileID: %d}\n"
        "  m_Layer: 0\n"
        "  m_Name: %s\n"
        "  m_TagString: Untagged\n" % (anchor, transform, name))


def _tf(anchor, gameobject, children, father):
    rows = ["--- !u!4 &%d" % anchor,
            "Transform:",
            "  m_ObjectHideFlags: 0",
            "  m_GameObject: {fileID: %d}" % gameobject,
            "  m_LocalRotation: {x: 0, y: 0, z: 0, w: 1}",
            "  m_LocalPosition: {x: 0, y: 0, z: 0}"]
    if children:
        rows.append("  m_Children:")
        rows.extend("  - {fileID: %d}" % c for c in children)
    else:
        rows.append("  m_Children: []")
    rows.append("  m_Father: {fileID: %d}" % (father or 0))
    rows.append("  m_RootOrder: 0")
    return "\n".join(rows) + "\n"


def prefab(tree):
    """Build a text prefab from {name: [child names]}, root first."""
    names = []
    for parent, children in tree.items():
        for name in [parent] + list(children):
            if name not in names:
                names.append(name)
    ids = {name: (1000 + 10 * i, 4000 + 10 * i)
           for i, name in enumerate(names)}
    parent_of = {}
    for parent, children in tree.items():
        for child in children:
            parent_of[child] = parent

    out = [HEADER]
    for name in names:
        go, tf = ids[name]
        out.append(_go(go, name, tf))
        out.append(_tf(tf, go,
                       [ids[c][1] for c in tree.get(name, ())],
                       ids[parent_of[name]][1] if name in parent_of else 0))
    return "".join(out)


CLEAN = {
    "Armature": ["LeftUpperArm", "RightUpperArm"],
    "LeftUpperArm": ["LeftLowerArm", "LeftElbowSupport"],
    "LeftLowerArm": ["LeftHand", "LeftLowerArmTwist"],
    "RightUpperArm": ["RightLowerArm", "RightElbowSupport"],
    "RightLowerArm": ["RightHand", "RightLowerArmTwist"],
}

#: Candidate 4.11, as Unity built it.
BROKEN = {
    "Armature": ["LeftUpperArm", "RightUpperArm"],
    "LeftUpperArm": ["LeftElbowContactU", "LeftElbowSupport", "LeftLowerArm"],
    "LeftLowerArm": ["LeftElbowContactL", "LeftHand", "LeftLowerArmTwist"],
    "RightUpperArm": ["RightElbowContactU", "RightElbowSupport",
                      "RightLowerArm"],
    "RightLowerArm": ["RightElbowContactL", "RightHand",
                      "RightLowerArmTwist"],
}


# --------------------------------------------------------------------
# the parse
# --------------------------------------------------------------------

def test_the_order_is_read_in_the_order_unity_wrote_it():
    out = ACO.child_order(prefab(CLEAN))
    assert out["recorded"] is True, out.get("why")
    assert out["humanoid_child_order"]["LeftUpperArm"] == [
        "LeftLowerArm", "LeftElbowSupport"]
    assert out["humanoid_child_order"]["RightLowerArm"] == [
        "RightHand", "RightLowerArmTwist"]


def test_the_411_hierarchy_is_read_back_exactly():
    out = ACO.child_order(prefab(BROKEN))
    assert out["recorded"] is True, out.get("why")
    assert out["humanoid_child_order"]["LeftUpperArm"] == [
        "LeftElbowContactU", "LeftElbowSupport", "LeftLowerArm"]


def test_an_empty_children_list_is_read_as_empty_not_missing():
    tree = dict(CLEAN)
    tree["LeftLowerArm"] = []
    out = ACO.child_order(prefab(tree))
    assert out["recorded"] is True, out.get("why")
    assert out["humanoid_child_order"]["LeftLowerArm"] == []


# --------------------------------------------------------------------
# every way it can fail reports NOTHING, not a pass
# --------------------------------------------------------------------

def test_a_binary_prefab_is_refused_rather_than_guessed():
    out = ACO.child_order("\x00\x01binary garbage")
    assert out["recorded"] is False
    assert "binary" in out["why"].lower()
    assert "humanoid_child_order" not in out


def test_a_prefab_instance_is_refused():
    text = prefab(CLEAN) + (
        "--- !u!1001 &9000\nPrefabInstance:\n"
        "  m_ObjectHideFlags: 0\n  m_Modifications: []\n")
    out = ACO.child_order(text)
    assert out["recorded"] is False
    assert "PrefabInstance" in out["why"]


def test_a_missing_arm_parent_leaves_the_whole_reading_unrecorded():
    """Three of four joints answered is not the rule answered."""
    tree = {k: v for k, v in CLEAN.items() if k != "RightLowerArm"}
    tree["RightUpperArm"] = ["RightElbowSupport"]
    out = ACO.child_order(tree and prefab(tree))
    assert out["recorded"] is False
    assert "RightLowerArm" in out["why"]
    assert "humanoid_child_order" not in out
    # the partial reading is kept, clearly labelled, so a human can see
    # what WAS found without a gate ever consuming it
    assert "LeftUpperArm" in out["partial_child_order"]


def test_two_transforms_with_one_name_are_refused():
    text = prefab(CLEAN) + _go(7770, "LeftUpperArm", 7771) + _tf(
        7771, 7770, [], 0)
    out = ACO.child_order(text)
    assert out["recorded"] is False
    assert "2 transforms are named" in out["why"]


def test_an_absent_prefab_is_unmeasured_and_says_so(tmp_path):
    out = ACO.measure(tmp_path / "nothing.prefab")
    assert out["recorded"] is False
    assert "UNMEASURED" in out["why"]


def test_measure_records_the_digest_of_what_it_read(tmp_path):
    path = tmp_path / "Avatar.prefab"
    path.write_text(prefab(CLEAN), encoding="utf-8")
    out = ACO.measure(path)
    assert out["recorded"] is True, out.get("why")
    assert len(out["source"]["sha256"]) == 64


# --------------------------------------------------------------------
# end to end: producer -> fact -> gate
# --------------------------------------------------------------------

def _gate(facts):
    for row in AG.evaluate(facts):
        if row["gate"] == "arm_chain_is_first_child_in_built_avatar":
            return row
    raise AssertionError("the gate is not registered")


def test_a_clean_prefab_makes_the_gate_pass():
    facts = AG.facts(child_order=ACO.child_order(prefab(CLEAN)))
    row = _gate(facts)
    assert row["status"] == "PASS", row
    assert row["measured"]["violations"] == 0


def test_the_411_prefab_makes_the_gate_fail_on_all_four_joints():
    """The candidate Gary wore, refused by reading the same hierarchy."""
    facts = AG.facts(child_order=ACO.child_order(prefab(BROKEN)))
    row = _gate(facts)
    assert row["status"] == "FAIL", row
    assert row["measured"]["violations"] == 4
    first = {d["parent"]: d["actual_first_child"]
             for d in row["measured"]["detail"]}
    assert first["LeftUpperArm"] == "LeftElbowContactU"
    assert first["LeftLowerArm"] == "LeftElbowContactL"


def test_an_unrecorded_reading_contributes_no_fact_and_stays_unmeasured():
    """"We looked and found nothing" may not become "we did not look",
    and neither may become PASS."""
    doc = ACO.child_order("\x00 binary")
    assert AG.child_order_facts(doc) == {}
    facts = AG.facts(child_order=doc)
    assert "humanoid_child_order" not in facts.get("arms_unity", {})
    assert _gate(facts)["status"] == "UNMEASURED"


def test_no_child_order_document_at_all_is_unmeasured():
    assert _gate(AG.facts())["status"] == "UNMEASURED"


def test_the_producer_writes_a_document_the_gate_can_read(tmp_path):
    """The CLI path, exercised rather than described."""
    src = tmp_path / "Avatar.prefab"
    src.write_text(prefab(BROKEN), encoding="utf-8")
    out = tmp_path / "arm-child-order.json"
    code = ACO.main(["--prefab", str(src), "--out", str(out)])
    assert code == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert _gate(AG.facts(child_order=doc))["measured"]["violations"] == 4


def test_the_cli_exits_nonzero_when_it_could_not_measure(tmp_path):
    src = tmp_path / "Avatar.prefab"
    src.write_text("\x00 binary", encoding="utf-8")
    out = tmp_path / "arm-child-order.json"
    assert ACO.main(["--prefab", str(src), "--out", str(out)]) == 1
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["recorded"] is False


# --------------------------------------------------------------------
# what this producer is NOT
# --------------------------------------------------------------------

def test_the_module_states_that_it_does_not_read_the_bundle():
    """The gate says "the BUILT avatar". The prefab is the sanctioned
    stand-in because it is what the bundle is built from, and saying so
    is the difference between a substitute and a substitution."""
    doc = ACO.__doc__
    assert ".vrca" in doc and "packed binary" in doc
    assert "not the FBX" in doc.lower() or "NOT THE FBX" in doc


@pytest.mark.parametrize("parent", ACO.ARM_PARENTS)
def test_the_four_bound_parents_are_the_rule_s_four(parent):
    assert parent in ("LeftUpperArm", "LeftLowerArm",
                      "RightUpperArm", "RightLowerArm")
