# tests/unit/preserve/test_partition.py
import numpy as np
import pytest

from tests.unit.preserve.test_mesh import _grid

RULES = {"schema": "af-preserve-ownership-rules/1",
         "domains": {"skin": {"classes": [0], "kind": "body"},
                     "vest": {"classes": [1], "kind": "garment"}},
         "unresolved_classes": [6]}


def test_partition_assigns_domains_and_one_hashed_loop():
    from factory.preserve import partition, mesh
    V, F = _grid(5, 5)
    face_class = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    part = partition.partition_domains("a" * 64, V, F, face_class, RULES)
    assert part.domain_names == ("skin", "vest")
    assert part.domain_kinds == ("body", "garment")
    assert set(part.owner_domain.tolist()) == {0, 1}
    assert len(part.loops) == 1
    loop = part.loops[0]
    assert loop.loop_id == "skin|vest|0"
    assert len(loop.digest) == 64 and len(part.digest) == 64
    assert len(partition.faces_of(part, 0)) == 16
    assert len(partition.faces_of(part, 1)) == 16


def test_unlisted_class_is_ambiguous():
    from factory.preserve import partition, refusals
    V, F = _grid(3, 3)
    face_class = np.full(len(F), 7)
    with pytest.raises(refusals.Refused) as info:
        partition.partition_domains("a" * 64, V, F, face_class, RULES)
    assert info.value.code == "OWNERSHIP_BOUNDARY_AMBIGUOUS"
    assert info.value.evidence["unlisted_classes"] == [7]


def test_class_listed_twice_is_ambiguous():
    from factory.preserve import partition, refusals
    V, F = _grid(3, 3)
    rules = {"schema": "af-preserve-ownership-rules/1",
             "domains": {"a": {"classes": [0], "kind": "body"},
                         "b": {"classes": [0], "kind": "garment"}}}
    with pytest.raises(refusals.Refused) as info:
        partition.partition_domains("a" * 64, V, F, np.zeros(len(F), int), rules)
    assert info.value.code == "OWNERSHIP_BOUNDARY_AMBIGUOUS"


def test_a_bow_tie_boundary_is_two_hash_bound_loops():
    """Two regions of one domain touching at a vertex are two loops of the
    same pair, each hashed on its own vertices (the fan walk, test_mesh)."""
    from factory.preserve import partition, mesh
    V, F = _grid(5, 5)
    c = mesh.face_centroids(V, F)
    face_class = np.where((c[:, 0] < 0.5) ^ (c[:, 1] < 0.5), 0, 1)
    part = partition.partition_domains("a" * 64, V, F, face_class, RULES)
    assert [l.loop_id for l in part.loops] == ["skin|vest|0", "skin|vest|1"]
    assert part.loops[0].digest != part.loops[1].digest


def test_unresolved_class_gets_owner_minus_one_without_refusing():
    from factory.preserve import partition, mesh
    V, F = _grid(5, 5)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    fc[0] = 6
    part = partition.partition_domains("a" * 64, V, F, fc, RULES)
    assert part.owner_domain[0] == -1
    assert (part.owner_domain[1:] >= 0).all()


def test_digest_changes_with_rules_or_classes():
    from factory.preserve import partition, mesh
    V, F = _grid(5, 5)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    a = partition.partition_domains("a" * 64, V, F, fc, RULES).digest
    b = partition.partition_domains("a" * 64, V, F, 1 - fc, RULES).digest
    assert a != b


# --- recorded ownership rules measured on the Lord Z probe (2026-09-12) --------------

def test_unresolved_fill_takes_the_majority_resolved_neighbour_to_a_fixed_point():
    """Rule `unresolved_fill`: an unresolved face adopts the majority owner of
    its resolved edge-adjacent neighbours, iterated; a face with no resolved
    neighbour within the passes stays unresolved (never guessed)."""
    from factory.preserve import partition, mesh
    V, F = _grid(5, 5)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    fc[5] = 6                                   # one speckle of the unresolved class inside skin
    rules = dict(RULES, unresolved_fill={"max_passes": 8, "rule": "majority resolved neighbour"})
    part = partition.partition_domains("a" * 64, V, F, fc, rules)
    assert part.owner_domain[5] == 0 and (part.owner_domain >= 0).all()
    assert part.rules_sha256 != partition.partition_domains("a" * 64, V, F, np.where(fc == 6, 0, fc), RULES).rules_sha256
    # without the rule the speckle stays unresolved and the loops ignore it
    plain = partition.partition_domains("a" * 64, V, F, fc, RULES)
    assert plain.owner_domain[5] == -1 and [l.loop_id for l in plain.loops] == ["skin|vest|0"]


def test_island_absorb_folds_a_speckle_into_its_dominant_neighbour_and_leaves_a_region():
    """Rule `island_absorb`: a connected component smaller than `max_faces`
    adopts the domain it shares most boundary edges with; a component at or
    above the threshold is a region and keeps its own loop."""
    from factory.preserve import partition, mesh
    V, F = _grid(7, 7)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    fc[20] = 1                                  # a one-face vest speckle deep inside the skin half
    rules = dict(RULES, island_absorb={"max_faces": 4, "rule": "texture speckle below max_faces is not a surface"})
    part = partition.partition_domains("a" * 64, V, F, fc, rules)
    assert part.owner_domain[20] == 0 and [l.loop_id for l in part.loops] == ["skin|vest|0"]
    plain = partition.partition_domains("a" * 64, V, F, fc, RULES)
    assert plain.owner_domain[20] == 1 and len(plain.loops) == 2


RULES_V2 = {"schema": "af-preserve-ownership-rules/2",
            "domains": {"skin": {"classes": [0], "kind": "body"},
                        "vest": {"classes": [1], "kind": "garment"}},
            "semantic": {"gold": {"classes": [3], "kind": "item", "carrier": "host"}},
            "unresolved_classes": [6]}


def _grid_with_strip():
    """7x7 grid: skin left, vest right, a gold strip of four faces inside the skin half."""
    from factory.preserve import mesh
    V, F = _grid(7, 7)
    c = mesh.face_centroids(V, F)
    fc = np.where(c[:, 0] < 0.5, 0, 1)
    strip = (c[:, 0] > 0.05) & (c[:, 0] < 0.4) & (c[:, 1] > 0.2) & (c[:, 1] < 0.8)    # cells x 0-1, y 1-3: inside skin
    fc[strip] = 3
    return V, F, fc, strip


def test_a_fused_item_is_a_semantic_class_inside_its_host_carrier():
    """Amendment 4: gold is remeshed with the sheet it is fused to; its class
    and faces stay recorded per face; the carrier loops ignore it."""
    from factory.preserve import partition
    V, F, fc, strip = _grid_with_strip()
    assert strip.sum() >= 4
    part = partition.partition_domains("a" * 64, V, F, fc, RULES_V2)
    assert part.domain_names == ("skin", "vest")                  # carriers only
    assert part.semantic_names == ("skin", "vest", "gold")
    assert (part.owner_domain[strip] == 0).all()                  # carrier = host skin
    assert (part.semantic_class[strip] == 2).all()                # class kept
    assert (part.semantic_class[fc == 0] == 0).all() and (part.semantic_class[fc == 1] == 1).all()
    assert [l.loop_id for l in part.loops] == ["skin|vest|0"]     # no gold loops
    assert np.isin(np.flatnonzero(strip), partition.faces_of(part, 0)).all()


def test_carrier_rules_never_relabel_a_semantic_class():
    """island_absorb moves a speckle's CARRIER; the source's semantic class is
    unchanged (Amendment 4 does not adopt boundary smoothing of classes)."""
    from factory.preserve import partition, mesh
    V, F = _grid(7, 7)
    c = mesh.face_centroids(V, F)
    fc = np.where(c[:, 0] < 0.5, 0, 1)
    speck = int(np.flatnonzero(fc == 1)[10])
    fc[speck] = 0                                                 # one skin face inside the vest
    rules = dict(RULES_V2, island_absorb={"max_faces": 2})
    part = partition.partition_domains("a" * 64, V, F, fc, rules)
    assert part.owner_domain[speck] == 1 and part.semantic_class[speck] == 0


def test_rules_schema_1_still_partitions_with_semantic_equal_to_carrier():
    from factory.preserve import partition, mesh
    V, F = _grid(5, 5)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    part = partition.partition_domains("a" * 64, V, F, fc, RULES)
    assert part.semantic_names == part.domain_names
    assert np.array_equal(part.semantic_class, part.owner_domain)


def test_a_fused_item_spanning_two_carriers_is_split_between_them_face_by_face():
    """B0 run 7 (chest): a necklace strand crossing from the vest onto skin
    was given ONE carrier as a component, so the cloth carrier grew a 5 mm
    strip across the skin that QuadriFlow could not remesh (16 % of that
    component uncovered). Each item face takes the carrier of the nearest
    non-item face through the item region, so both sheets stay continuous."""
    from factory.preserve import partition, mesh
    V, F = _grid(9, 9)
    c = mesh.face_centroids(V, F)
    fc = np.where(c[:, 0] < 0.5, 0, 1)
    strip = (c[:, 0] > 0.2) & (c[:, 0] < 0.8) & (c[:, 1] > 0.4) & (c[:, 1] < 0.6)   # a strand across the vest edge
    fc[strip] = 3
    part = partition.partition_domains("a" * 64, V, F, fc, RULES_V2)
    left = strip & (c[:, 0] < 0.45); right = strip & (c[:, 0] > 0.55)
    assert (part.owner_domain[left] == 0).all() and (part.owner_domain[right] == 1).all()
    assert (part.semantic_class[strip] == 2).all()
    assert [l.loop_id for l in part.loops] == ["skin|vest|0"]          # one carrier boundary, straight through the strand


def _sheet_with_features(n=25):
    """A unit grid: cloth on the right (x >= 0.5) with (a) a skin SLIVER
    island one cell wide inside it, (b) a skin BAY one cell wide cut into
    its edge, (c) a skin PANEL 6 cells wide inside it. Cell = 1/24."""
    from factory.preserve import mesh
    V, F = _grid(n, n)
    c = mesh.face_centroids(V, F)
    cell = 1 / (n - 1)
    fc = np.where(c[:, 0] < 0.5, 0, 1)
    sliver = (c[:, 0] > 0.7) & (c[:, 0] < 0.7 + cell) & (c[:, 1] > 0.1) & (c[:, 1] < 0.4)
    bay = (c[:, 0] >= 0.5) & (c[:, 0] < 0.5 + 4 * cell) & (c[:, 1] > 0.6) & (c[:, 1] < 0.6 + cell)
    panel = (c[:, 0] > 0.7) & (c[:, 0] < 0.7 + 6 * cell) & (c[:, 1] > 0.6) & (c[:, 1] < 0.6 + 6 * cell)
    fc[sliver | bay | panel] = 0
    return V, F, fc, sliver, bay, panel, cell


def test_a_carrier_sliver_narrower_than_the_recorded_width_is_not_a_sheet():
    """B0 run 8: skin islands of 1.4-6 cm^2 but only 2-5 mm wide (83-155 mm
    perimeter) and skin bays 2-12 mm deep left loops no ring could reach and
    cloth vertices over skin. A carrier region narrower than
    `carrier_min_width_m` (two sample edges) takes the carrier around it;
    the semantic class is untouched; a wide region stays a carrier."""
    from factory.preserve import partition
    V, F, fc, sliver, bay, panel, cell = _sheet_with_features()
    rules = dict(RULES_V2, carrier_min_width={"width_m": 2.5 * cell})
    part = partition.partition_domains("a" * 64, V, F, fc, rules)
    from factory.preserve import mesh
    c = mesh.face_centroids(V, F)
    deep_bay = bay & (c[:, 0] > 0.5 + 1.5 * cell)                      # beyond the half-width from the edge
    assert (part.owner_domain[sliver] == 1).all() and (part.owner_domain[deep_bay] == 1).all()
    assert (part.owner_domain[panel] == 0).all()                       # 6 cells wide: a sheet
    assert (part.semantic_class[sliver] == 0).all() and (part.semantic_class[bay] == 0).all()
    assert (part.owner_domain[(fc == 0) & ~sliver & ~bay] == 0).all()  # the left half is untouched
    ids = sorted(l.loop_id for l in part.loops)
    assert ids == ["skin|vest|0", "skin|vest|1"]                        # the edge (with a one-step stub) and the panel
    without = partition.partition_domains("a" * 64, V, F, fc, RULES_V2)
    assert len(without.loops) > 2                                        # the sliver and the bay made their own loops
