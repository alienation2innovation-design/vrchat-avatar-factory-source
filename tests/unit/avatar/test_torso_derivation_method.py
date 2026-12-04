"""The torso derivation receipt must describe the method that actually runs."""
from factory.avatar import c5_derive as D
from tools import base_v1_torso_derive_build as BUILD


def test_torso_receipt_declares_no_subdivision_method():
    assert BUILD.SUBDIVISION_LEVELS == 0
    assert D.METHOD_DECLARATION == (
        "no subdivision; collapse decimation to the allocation floor, shrinkwrap"
    )
    receipt = {
        "declaration": D.DECLARATION,
        "method": D.METHOD_DECLARATION,
        "derivation_steps": {"subdivision_levels": BUILD.SUBDIVISION_LEVELS},
    }
    assert receipt["derivation_steps"]["subdivision_levels"] == 0
    assert "no subdivision" in receipt["method"]
