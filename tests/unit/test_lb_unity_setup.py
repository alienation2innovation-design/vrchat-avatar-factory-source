"""LB-UNITY1: the viewpoint maths, and the committed setup's invariants.

``build()`` reads the frozen milestone reports out of ``builds/``,
which is gitignored, so these tests never call it. They exercise the
one value that is actually computed -- the viewpoint -- and then assert
the properties of the committed
``config/lb-unity1-avatar-setup.json``, which is the file a Unity
session will act on.

That second half matters more than it looks. The setup file is the
only place the Unity work exists before Unity exists, and a wrong
viseme name or a viewpoint inside the skull is invisible until
somebody is wearing the avatar.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory import visualapproval
from factory.chronicle.writer import Chronicle
from tools.lb_unity_setup import (DEFAULT_AVATAR_ID, EMPTY_HUMANOID_SLOTS,
                                  REPO_ROOT, TARGET, UNITY_VERSION,
                                  frozen_entry, viewpoint)

SETUP = json.loads(TARGET.read_text(encoding="utf-8"))


# --------------------------------------------------------------- viewpoint


def landmarks(centre_l, centre_r, aim_l, aim_r):
    return {"eyes": {"Left": {"centre": centre_l, "forward": aim_l},
                     "Right": {"centre": centre_r, "forward": aim_r}}}


def seating(radius_mm):
    return {"Left": {"eyeball_radius_mm": radius_mm},
            "Right": {"eyeball_radius_mm": radius_mm}}


def test_the_viewpoint_sits_in_front_of_the_eyes_not_inside_the_head():
    """Forward is -Y here, so the viewpoint must be MORE negative."""
    data = viewpoint(
        landmarks([0.05, -0.08, 1.6], [-0.05, -0.08, 1.6],
                  [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]),
        seating(23.0))
    x, y, z = data["position_xyz_m"]
    assert x == pytest.approx(0.0)
    assert z == pytest.approx(1.6)
    assert y == pytest.approx(-0.103)
    assert y < -0.08


def test_the_viewpoint_is_centred_between_the_two_eyes():
    data = viewpoint(
        landmarks([0.06, -0.08, 1.61], [-0.06, -0.08, 1.61],
                  [0.3, -0.95, 0.0], [-0.3, -0.95, 0.0]),
        seating(23.0))
    assert data["position_xyz_m"][0] == pytest.approx(0.0, abs=1e-9)


def test_an_asymmetric_pair_still_lands_between_them():
    data = viewpoint(
        landmarks([0.10, -0.08, 1.61], [-0.02, -0.08, 1.61],
                  [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]),
        seating(20.0))
    assert data["position_xyz_m"][0] == pytest.approx(0.04)


def test_a_bigger_eyeball_pushes_the_viewpoint_further_forward():
    small = viewpoint(
        landmarks([0.05, -0.08, 1.6], [-0.05, -0.08, 1.6],
                  [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]), seating(10.0))
    big = viewpoint(
        landmarks([0.05, -0.08, 1.6], [-0.05, -0.08, 1.6],
                  [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]), seating(30.0))
    assert big["position_xyz_m"][1] < small["position_xyz_m"][1]


def test_the_aim_is_normalised_before_it_is_used():
    """An unnormalised forward vector must not scale the offset."""
    data = viewpoint(
        landmarks([0.05, -0.08, 1.6], [-0.05, -0.08, 1.6],
                  [0.0, -7.0, 0.0], [0.0, -7.0, 0.0]), seating(23.0))
    assert data["position_xyz_m"][1] == pytest.approx(-0.103)


def test_the_viewpoint_records_how_it_was_derived():
    data = viewpoint(
        landmarks([0.05, -0.08, 1.6], [-0.05, -0.08, 1.6],
                  [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]), seating(23.0))
    assert data["derived_from"]["eyeball_radius_m"] == pytest.approx(0.023)
    assert "confirm_in_headset" in data


# ------------------------------------------------- the committed setup file


def test_the_setup_file_is_committed_and_parses():
    assert TARGET.is_file()
    assert SETUP["schema"] == "lb-unity1-avatar-setup/1"


def test_it_pins_the_vrchat_supported_unity():
    assert SETUP["environment"]["unity"] == UNITY_VERSION == "2022.3.22f1"


def test_package_versions_are_declared_unknown_not_invented():
    """Nothing may guess com.vrchat.* versions off a real project."""
    packages = SETUP["environment"]["package_versions"]
    assert "UNKNOWN" in packages
    assert set(SETUP["environment"]["required_packages"]) == {
        "com.vrchat.base", "com.vrchat.avatars"}


def test_all_fifteen_visemes_are_listed_in_oculus_order():
    lip = SETUP["avatar_descriptor"]["lip_sync"]
    assert lip["mode"] == "Viseme Blend Shape"
    assert lip["order"] == ["sil", "pp", "ff", "th", "dd", "kk", "ch",
                            "ss", "nn", "rr", "aa", "e", "ih", "oh", "ou"]
    assert lip["visemes"] == [f"vrc.v_{v}" for v in lip["order"]]
    assert len(lip["visemes"]) == 15


def test_the_eyelid_blendshapes_are_the_three_vrchat_asks_for():
    lids = SETUP["avatar_descriptor"]["eye_look"]["eyelids"]
    assert lids["type"] == "Blendshapes"
    assert (lids["blink"], lids["looking_up"], lids["looking_down"]) == \
        ("Blink", "LookUp", "LookDown")


def test_eye_look_limits_are_present_and_sane():
    look = SETUP["avatar_descriptor"]["eye_look"]
    limits = look["limits_degrees"]
    assert set(limits) == {"up", "down", "inner", "outer"}
    for direction, value in limits.items():
        assert 0 < value <= 45, f"{direction} = {value}"
    assert "not eye tracking" in look["simulated_not_hardware"]


def test_the_four_digit_hand_leaves_the_ring_slots_empty():
    humanoid = SETUP["humanoid"]
    assert humanoid["empty_slots"] == EMPTY_HUMANOID_SLOTS
    assert all("Ring" in slot for slot in humanoid["empty_slots"])
    for side in ("Left", "Right"):
        slots = [f["slot"] for f in humanoid["finger_mapping"][side]]
        assert slots == ["Thumb", "Index", "Middle", "Little"]
    assert "do not invent a fifth finger" in humanoid["four_digit_rule"]


def test_no_ring_bone_is_claimed_to_exist():
    assert not [b for b in SETUP["humanoid"]["bones_present"]
                if "Ring" in b]


def test_the_expected_import_counts_match_the_approved_avatar():
    expected = SETUP["model_import"]["expected_after_import"]
    assert expected["triangles"] == 58514
    assert expected["meshes"] == 6
    assert expected["bones"] == 59
    assert len(expected["materials"]) == 3
    assert expected["height_m"] == pytest.approx(1.9003, abs=0.001)


def test_welding_is_off_because_it_would_change_the_topology():
    assert SETUP["model_import"]["weld_vertices"] is False
    assert SETUP["model_import"]["rig"] == "Humanoid"
    assert SETUP["model_import"]["import_blendshapes"] is True


def test_the_face_mesh_named_for_lipsync_is_the_one_carrying_the_visemes():
    face = SETUP["avatar_descriptor"]["lip_sync"]["face_mesh"]
    assert SETUP["blendshapes"]["counts"][face] == 61
    assert SETUP["avatar_descriptor"]["eye_look"]["eyelids"]["mesh"] == face


def test_the_out_of_scope_list_still_forbids_the_later_milestones():
    forbidden = " ".join(SETUP["out_of_scope_for_lb_unity1"]).lower()
    for item in ("physbones", "graffiti", "quest", "public upload"):
        assert item in forbidden


def test_provenance_carries_every_frozen_gate():
    frozen = SETUP["provenance"]["frozen"]
    assert set(frozen) == {"0.2.0-pc-retopo", "0.3.0-pc-rig",
                           "0.4.0-pc-face"}
    for version, entry in frozen.items():
        assert entry["gate"], version
        assert entry["files"], version


# ------------------------------------------- the corrected gate reading
#
# THIS BLOCK REPLACES `assert entry["verdict"] == "PASS"`, which was
# asserting the defect. That string came from `tools/lb_freeze.py`,
# which declared `--verdict` with `default="PASS"`, so freezing a
# version with no verdict argument wrote a human PASS nobody gave.
# The three head gates each record themselves as "has not been held.
# VISUAL_PASS = PENDING" (CLAUDE.md); the file said PASS because a
# command default said so.


HEAD_GATES = ("GATE-LB-PC1-VISUAL", "GATE-LB-RIG1-VISUAL",
              "GATE-LB-FACE1-VISUAL")


def test_the_three_head_gates_hold_no_verified_visual_approval():
    """Effective truth, read from canonical history, not from a file."""
    for gate in HEAD_GATES:
        answer = visualapproval.resolve_gate(REPO_ROOT, DEFAULT_AVATAR_ID,
                                             gate)
        assert answer["resolution"] != visualapproval.VERIFIED_APPROVAL, \
            gate
        assert answer["resolution"] == visualapproval.PENDING, gate


def test_the_one_gate_that_was_held_is_not_one_of_the_three():
    """GATE-LB-VR1-VISUAL is real, and it is not a head-milestone gate.

    It approves the LOOK of the PRE-RETOPOLOGY generated master only --
    not the topology, not the triangle budget, not the rig. It is not
    widened here, and it is not any of the three above.
    """
    assert "GATE-LB-VR1-VISUAL" not in HEAD_GATES
    rows = Chronicle(REPO_ROOT, DEFAULT_AVATAR_ID).read()
    held = [r for r in rows if r.get("gate") == "GATE-LB-VR1-VISUAL"]
    assert len(held) == 1
    assert held[0]["status"] == "VERIFIED"
    assert "Not the topology" in held[0]["decision"]["scope"]


def test_a_frozen_entry_reports_the_claim_and_the_effective_reading():
    """`frozen_entry` must never promote a recorded string to a verdict."""
    entry = frozen_entry(
        {"avatar_version": "0.4.0-pc-face",
         "gate": {"name": "GATE-LB-FACE1-VISUAL", "verdict": "PASS"},
         "files": {"x.blend": {"sha256": "0" * 64}}})
    assert entry["recorded_verdict"] == "PASS"
    assert entry["effective_visual_approval"] == visualapproval.PENDING
    assert "verdict" not in entry
    assert "absence is never a pass" in entry["why"]


def test_a_recorded_pass_on_an_unknown_gate_still_resolves_pending():
    """The negative control: any invented gate name must not approve."""
    entry = frozen_entry(
        {"avatar_version": "9.9.9-invented",
         "gate": {"name": "GATE-THAT-NEVER-EXISTED", "verdict": "PASS"},
         "files": {"x.blend": {"sha256": "0" * 64}}})
    assert entry["effective_visual_approval"] == visualapproval.PENDING


def test_the_committed_setup_file_carries_no_bare_verdict():
    """REGENERATED BY THE LEAD 2026-09-05, from the canonical checkout.

    This test used to state what was stale, because regenerating needed
    `builds/` and no worker checkout has it. It now asserts the
    correction landed: not one frozen entry carries the bare
    `verdict: "PASS"` shape, every one resolves PENDING, and the string
    the old freeze wrote survives only as `recorded_verdict` beside a
    sentence saying it is not an approval.
    """
    for version, entry in SETUP["provenance"]["frozen"].items():
        assert "verdict" not in entry, version
        assert entry["recorded_verdict"] == "PASS", version
        assert (entry["effective_visual_approval"]
                == visualapproval.PENDING), version
        disclaimer = entry["recorded_verdict_is_not_an_approval"]
        assert "defaulted --verdict to PASS" in disclaimer, version
        assert "VERIFIED_APPROVAL" in disclaimer, version
    for gate in HEAD_GATES:
        assert visualapproval.resolve_gate(
            REPO_ROOT, DEFAULT_AVATAR_ID,
            gate)["resolution"] == visualapproval.PENDING


def test_the_recorded_export_digest_is_the_file_on_disk_or_absent():
    """The provenance block named an FBX digest matching NO file of that
    name anywhere -- cd9157ae / 3,907,884 bytes, against seven real ones.
    `content_fingerprint` was unchanged, so it was the same model with
    drifted byte provenance, which is the harder kind to notice."""
    export = SETUP["provenance"]["export"]
    live = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
            / "0.5.0-unity-export" / export["file"])
    if not live.is_file():
        pytest.skip("builds/ is gitignored; nothing to compare against")
    import hashlib

    assert (hashlib.sha256(live.read_bytes()).hexdigest()
            == export["sha256"])
    assert live.stat().st_size == export["bytes"]


def test_the_export_is_content_reproducible_but_not_byte_reproducible():
    """An FBX carries a timestamp; saying otherwise would be a lie."""
    export = SETUP["provenance"]["export"]
    assert export["byte_reproducible"] is False
    assert export["content_reproducible"] is True
    assert len(export["sha256"]) == 64
    assert Path(export["file"]).suffix == ".fbx"
