"""GENERIC FAILURE CLASSES of a whole-avatar carrier, each bound to the check that detects it, the REAL fixture it was cut from and the regression test that reproduces it.

These classes come from the rejected Relay carriers (SUCC1, SUCC2 build 1, FW1) but are described without Relay's coordinates: they apply to every generated avatar.  The fixtures are product-bound evidence of the failures; the
classes are the reusable part.  A class whose ``fixture`` is None has a synthetic or structural regression only, and says so.

``detected_by`` names keys of ``factory.qa.face_preflight`` (or the whole-avatar census) that must refuse the failure; ``regression`` is a pytest node id that must exist (checked by tests/unit/qa/test_source_carrier_generic.py)."""
from __future__ import annotations

W = "tests/unit/qa/test_wholebody_fixtures.py"
P = "tests/unit/qa/test_preflight_regressions.py"
F2 = "tests/fixtures/phase5_succ2_b1_defects.npz"
F1 = "tests/fixtures/phase5_succ1_wrist_pants_defects.npz"

CLASSES = [
    {"id": "unresolved_origin_vertices", "what": "faces whose corners sit at the origin or at an unresolved position (a cluster never instantiated)", "detected_by": ["origin_corner_faces", "finite_values"], "fixture": F2,
     "regression": f"{P}::test_the_97_origin_corner_faces_are_refused_as_unresolved_positions"},
    {"id": "stretched_web_triangles", "what": "triangles that span empty space between arm and torso, hip or thigh", "detected_by": ["faces_over_bound", "sliver_off_surface"], "fixture": F2,
     "regression": f"{P}::test_the_arm_and_hip_webs_are_refused_as_spans_across_empty_space"},
    {"id": "unexpected_long_edges", "what": "faces farther from the source surface than the declared deviation bound", "detected_by": ["faces_over_bound", "deviation_max_mm"], "fixture": F2,
     "regression": f"{P}::test_the_91_plus_seam_faces_over_the_declared_bound_are_refused"},
    {"id": "torn_wrist_cuff_transition", "what": "torn skin/cuff transition with protruding fragments at a wrist", "detected_by": ["faces_over_bound", "boundary_edges_outside", "nonmanifold_edges_outside", "sliver_off_surface", "fold_edges_excess"],
     "fixture": F1, "regression": f"{W}::test_every_real_wrist_and_pants_defect_cube_is_refused_by_the_whole_avatar_preflight"},
    {"id": "foreign_colour_shards", "what": "faces carrying a colour that exists nowhere around the matched source point (coral fragments at a wrist, pale shards in trousers)", "detected_by": ["foreign_colour_faces"], "fixture": F1,
     "regression": f"{W}::test_the_real_wrist_fragments_are_flagged_as_foreign_colour_on_their_real_samples"},
    {"id": "pants_streaks_and_stretched_leg_faces", "what": "pale streaks and stretched triangles across trouser legs or the crotch", "detected_by": ["faces_over_bound", "foreign_colour_faces", "shading_normal_faces"], "fixture": F1,
     "regression": f"{W}::test_every_real_wrist_and_pants_defect_cube_is_refused_by_the_whole_avatar_preflight",
     "limit": "the SUCC1 pants cubes are refused on geometric keys; no pants-streak colour detector hit exists in the fixture samples"},
    {"id": "missing_source_components", "what": "a UV island or visible source component absent from the candidate", "detected_by": ["island_census", "components_added"], "fixture": None,
     "regression": "tests/unit/qa/test_source_carrier_generic.py::test_a_missing_island_and_an_unsimplified_carrier_are_refused"},
    {"id": "uv_material_normal_loss", "what": "UV, material or normal data missing or non-unit on the candidate", "detected_by": ["unit_normal_errors", "finite_values"], "fixture": None,
     "regression": f"{P}::test_a_nan_position_or_a_missing_material_is_refused_before_anything_else"},
    {"id": "artificial_seams_and_open_edges", "what": "a torn neck/collar edge or artificial seam: open or non-manifold edges the watertight source lacks", "detected_by": ["boundary_edges_outside", "nonmanifold_edges_outside", "fold_edges_excess"],
     "fixture": F2, "regression": f"{P}::test_the_torn_neck_and_collar_edge_has_open_or_non_manifold_edges_the_watertight_source_lacks"},
    {"id": "cross_layer_welding", "what": "a candidate surface welded across layers or across opposing sheet sides", "detected_by": ["seam_cross_layer", "faces_over_bound"], "fixture": F2,
     "regression": f"{P}::test_the_chest_shard_band_is_refused"},
    {"id": "regional_pass_whole_avatar_broken", "what": "a regional check passes (frozen zone untouched) while another visible region stays broken: the preflight has NO frozen zone and judges every face", "detected_by": ["faces_over_bound"],
     "fixture": F1, "regression": f"{W}::test_every_real_wrist_and_pants_defect_cube_is_refused_by_the_whole_avatar_preflight"},
]


def node_exists(repo_root, node: str) -> bool:
    from pathlib import Path
    rel, _, name = node.partition("::")
    p = Path(repo_root) / rel
    return p.is_file() and f"def {name}(" in p.read_text("utf-8")
