import numpy as np

from factory.avatar import c5_torso
from factory.avatar import region_derive as R


def test_torso_adapter_preserves_plan_array_behavior():
    plan = {
        "P": np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "P0": np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "faces": [[0, 1, 2]],
        "authored_face": np.asarray([False]),
        "skin_idx": np.asarray([0, 1, 2]),
        "relief_idx": np.asarray([0, 1, 2]),
        "tail_socket_vertices": [],
        "tail_socket_base_loop": [],
        "source_rest_reference": {
            "edges": np.asarray([[0, 1]], np.int64),
            "lengths_m": np.asarray([1.0]),
            "source_sha256": "a" * 64,
        },
        "source_surface_V": np.asarray([[0.0, 0.0, 0.0],
                                         [1.0, 0.0, 0.0],
                                         [0.0, 1.0, 0.0]]),
        "source_surface_F": np.asarray([[0, 1, 2]], np.int64),
    }
    generic = R.plan_arrays("torso-back-pelvis", plan)
    torso = c5_torso.plan_arrays(plan)
    assert generic.keys() == torso.keys()
    for key in generic:
        np.testing.assert_array_equal(generic[key], torso[key])


def test_region_receipt_has_full_ordered_torso_step_signature():
    receipt = R.step_signature("torso-back-pelvis")
    assert [row["step"] for row in receipt] == list(R.REQUIRED_STEP_SIGNATURE)
    assert all(row["module"] == "factory.source_authority" or
               row["module"].startswith("factory.avatar.") or
               row["module"].startswith("factory.supervisor.") for row in receipt)
    assert all(len(row["module_sha256"]) == 64 for row in receipt)
    transition = next(
        row for row in receipt if row["step"] == "region_retopo_transitions")
    assert transition["function"] == "scheduled_rim_bridge"


def test_unknown_region_has_no_implicit_torso_fallback():
    try:
        R.plan_arrays("hands", {})
    except R.RegionDeriveRefused as exc:
        assert "no registered derivation" in str(exc)
    else:
        raise AssertionError("unknown region silently used torso derivation")


def test_stateful_mesh_steps_are_owned_by_region_derive_not_legacy_torso_module():
    from factory.avatar import c5_derive
    moved = {
        "rim_lock", "collapse_decimate", "pin_to_source",
        "snap_then_split_plane_tri", "collapse_sliver_faces",
    }
    assert all(callable(getattr(R, name, None)) for name in moved)
    assert all(not hasattr(c5_derive, name) for name in moved)
    assert callable(R.scheduled_rim_bridge)
    modules = {row["step"]: row["module"] for row in R.step_signature("torso-back-pelvis")}
    assert modules["rim_lock"] == "factory.avatar.region_derive"
    assert modules["collapse_decimate"] == "factory.avatar.region_derive"
    assert modules["exact_shrinkwrap"] == "factory.avatar.region_derive"
    assert modules["snap_then_split_cuts"] == "factory.avatar.region_derive"
    assert modules["region_retopo_transitions"] == "factory.avatar.region_derive"
