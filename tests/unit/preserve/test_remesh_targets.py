# tests/unit/preserve/test_remesh_targets.py
def test_target_faces_from_area_and_edge():
    from blender_scripts.authoring.preserve import remesh
    assert remesh.target_faces(1.0, 0.01) == 10000
    assert remesh.target_faces(0.5, 0.02) == 1250
    assert remesh.target_faces(0.0001, 0.05) == 1        # never zero


def test_a_remesh_with_non_finite_coordinates_is_not_usable():
    """MEASURED (B0 at 4 mm, 2026-09-12): QuadriFlow returned FINISHED for a
    126-triangle cloth component and 89 of its 91 output vertices were NaN.
    Such a component is preserved as its source triangles, never delivered."""
    import numpy as np
    from blender_scripts.authoring.preserve import remesh
    good = np.zeros((4, 3)); quads = np.array([[0, 1, 2, 3]])
    assert remesh.unusable_output(good, quads, ["FINISHED"]) is None
    bad = good.copy(); bad[1, 0] = np.nan
    assert remesh.unusable_output(bad, quads, ["FINISHED"]) == "1 non-finite vertex coordinate(s)"
    assert remesh.unusable_output(good, quads, ["CANCELLED"]) == "operator did not finish: ['CANCELLED']"
    assert remesh.unusable_output(good, np.zeros((0, 4), int), ["FINISHED"]) == "no quads produced"
