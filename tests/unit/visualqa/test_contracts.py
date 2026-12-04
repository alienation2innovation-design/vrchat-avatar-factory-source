"""The vocabulary, and the one rule the whole package rests on."""

from __future__ import annotations

import pytest

from factory.limbref.authority import Authority as LimbAuthority
from factory.rc1g.pixel_targets import Authority as SharedAuthority
from factory.visualqa import contracts as C


def test_certifiable_is_exactly_one_state():
    """Anatomy may be certified from MATCHED_COMPARABLE and nothing else.

    If this set ever grows, every downstream refusal in the package
    weakens at once and nothing else would notice.
    """
    assert C.CERTIFIABLE == frozenset({C.Comparability.MATCHED_COMPARABLE})
    assert C.Comparability.POSE_CONFOUNDED not in C.CERTIFIABLE
    assert C.Comparability.FRAMING_INVALID not in C.CERTIFIABLE
    assert C.Comparability.NOT_COMPARABLE not in C.CERTIFIABLE


def test_there_is_only_one_authority_enum_in_the_repository():
    """This package must not define a second `Authority`.

    Two enums with the same name and different members is how a reader
    ends up unable to tell which vocabulary a recorded value came from.
    """
    assert C.Authority is SharedAuthority
    assert C.Authority is LimbAuthority


def test_the_five_ruling_poses_are_garys_five():
    assert [p.value for p in C.RULING_POSES] == [
        "arms_down", "t_pose", "abduction_90", "forward_raise", "elbow_90"]
    assert C.PoseId.AS_AUTHORED not in C.RULING_POSES


def test_as_authored_leads_the_pose_order():
    """The original's unposable pose is first because every other pose
    is compared against it."""
    assert C.POSE_ORDER[0] is C.PoseId.AS_AUTHORED
    assert set(C.POSE_ORDER) == set(C.RULING_POSES) | {C.PoseId.AS_AUTHORED}


def test_the_briefs_twelve_are_all_present_plus_axilla():
    twelve = {"shoulder", "deltoid", "bicep", "tricep", "elbow", "forearm",
              "wrist", "palm", "thumb", "index", "middle", "little"}
    values = {r.value for r in C.BRIEF_REGION_ORDER}
    assert twelve <= values
    assert values - twelve == {"axilla"}
    assert len(C.BRIEF_REGION_ORDER) == 13


def test_brief_region_order_is_proximal_to_distal():
    order = [r.value for r in C.BRIEF_REGION_ORDER]
    assert order.index("shoulder") < order.index("elbow") < \
        order.index("wrist") < order.index("palm") < order.index("little")


def test_bicep_and_tricep_are_not_canonical_regions():
    """The reason `Aspect` exists at all."""
    canonical = {r.value for r in C.LimbRegion}
    assert "bicep" not in canonical
    assert "tricep" not in canonical
    assert "upper_arm" in canonical


@pytest.mark.parametrize("enum", [C.Leg, C.PanelKind, C.CameraMode,
                                  C.PoseId, C.PanelState, C.Comparability,
                                  C.GroundingState, C.Aspect,
                                  C.BriefRegion])
def test_every_enum_is_a_string_enum_with_unique_values(enum):
    """Every one of these is serialised into a committed document."""
    values = [m.value for m in enum]
    assert len(values) == len(set(values))
    assert all(isinstance(m.value, str) for m in enum)


def test_errors_share_one_root():
    for error in (C.CameraTransferError, C.PanelError, C.PacketError):
        assert issubclass(error, C.VisualQAError)
