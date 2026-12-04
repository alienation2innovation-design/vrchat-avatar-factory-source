# tests/unit/preserve/test_fused_items.py
"""Spec 11.11 (Amendment 4): a fused item is remeshed INSIDE its host
carrier and keeps its class and source-face provenance; it is visibly
present in the projected candidate; it can be located from provenance by
the atomic replacement; it cannot be dropped without a replacement."""
import numpy as np
import pytest

from tests.unit.preserve.test_partition import RULES_V2, _grid_with_strip


def _projected():
    """Skin+vest carriers with a gold strip inside skin; a coarse remesh of
    the SKIN carrier (its own vertices lifted 5 mm) projected by op zero."""
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import partition, domainindex
    V, F, fc, strip = _grid_with_strip()
    part = partition.partition_domains("a" * 64, V, F, fc, RULES_V2)
    idx = domainindex.DomainIndex(V, F, part)
    faces = partition.faces_of(part, 0)
    used = np.unique(F[faces])
    remap = -np.ones(len(V), dtype=np.int64); remap[used] = np.arange(len(used))
    Vq, Fq = V[used] + np.array([0, 0, 0.005]), remap[F[faces]]
    state = PA.operation_zero(Vq, Fq, faces, 0, idx, name="skin")
    return V, F, part, strip, state


def test_fused_gold_keeps_its_class_and_source_face_provenance():
    from factory.preserve import items
    V, F, part, strip, state = _projected()
    sem = items.candidate_semantic(state, part)                      # per candidate vertex, from origin faces
    gold = list(part.semantic_names).index("gold")
    assert (sem == gold).sum() >= 2                                   # the strip survived the host remesh
    assert (part.semantic_class[state.origin_face[sem == gold]] == gold).all()
    assert (state.domain[sem == gold] == 0).all()                     # carrier: skin
    assert items.provenance_intact(state, part) is True


def test_the_strand_is_visibly_present_in_the_projected_candidate():
    from factory.preserve import items
    V, F, part, strip, state = _projected()
    cov = items.item_coverage(V, F, part, state, "gold")
    assert cov["source_faces"] == int(strip.sum()) and cov["candidate_faces"] > 0
    assert cov["max_m"] < 1e-9                                        # every gold source face lies on the candidate


def test_a_candidate_without_the_item_and_without_a_replacement_refuses():
    from factory.preserve import items, refusals
    V, F, part, strip, state = _projected()
    sem = items.candidate_semantic(state, part)
    gold = list(part.semantic_names).index("gold")
    keep = ~(sem[state.F] == gold).any(axis=1)                        # drop every face touching gold
    with pytest.raises(refusals.Refused) as info:
        items.require_item_retained(part, state.F[keep], sem, "gold", replacement=None)
    assert info.value.code == "ITEM_REMOVED_WITHOUT_REPLACEMENT"
    items.require_item_retained(part, state.F, sem, "gold", replacement=None)   # intact: no refusal
    items.require_item_retained(part, state.F[keep], sem, "gold",
                                replacement={"item_candidate_sha256": "i" * 64, "coverage_proof_digest": "c" * 64})


def test_the_atomic_replacement_locates_the_fused_representation_from_provenance():
    from factory.preserve import items
    V, F, part, strip, state = _projected()
    sem = items.candidate_semantic(state, part)
    located = items.fused_item_faces(state.F, sem, list(part.semantic_names).index("gold"))
    assert len(located) > 0
    origins = state.origin_face[state.F[located]].ravel()
    assert np.isin(origins, np.flatnonzero(strip)).mean() > 0.5          # majority provenance; edges are shared with skin
    assert set(np.flatnonzero(strip).tolist()) & set(origins.tolist())


def test_provenance_lost_is_a_typed_refusal():
    from factory.preserve import items, refusals
    V, F, part, strip, state = _projected()
    gold = list(part.semantic_names).index("gold")
    sem = items.candidate_semantic(state, part)
    victim = int(np.flatnonzero(sem == gold)[0])
    skin_face = int(np.flatnonzero(part.semantic_class == 0)[0])
    state.history.append(1, [victim], [skin_face], [[1.0, 0.0, 0.0]], [0], [0.0], [0.0])   # a later op names a skin face
    with pytest.raises(refusals.Refused) as info:
        items.provenance_intact(state, part)
    assert info.value.code == "ITEM_PROVENANCE_LOST" and info.value.evidence["vertices"] == [victim]


def test_no_carrier_crossing_with_a_fused_item_beside_the_vest_edge():
    """The gold strip sits on skin next to the vest: the vest carrier never
    reaches a gold source face and no face straddles carriers."""
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import partition, domainindex, spike
    V, F, fc, strip = _grid_with_strip()
    part = partition.partition_domains("a" * 64, V, F, fc, RULES_V2)
    idx = domainindex.DomainIndex(V, F, part)
    states = []
    for d in (0, 1):
        faces = partition.faces_of(part, d)
        used = np.unique(F[faces])
        remap = -np.ones(len(V), dtype=np.int64); remap[used] = np.arange(len(used))
        states.append(PA.operation_zero(V[used] + np.array([0, 0, 0.005]), remap[F[faces]], faces, d, idx, name=str(d)))
    gold = list(part.semantic_names).index("gold")
    assert not (part.semantic_class[states[1].origin_face] == gold).any()
    merged = PA.merge_states(states)
    assert spike.straddling_faces(merged) == 0


def test_semantic_registration_is_exact_away_from_class_boundaries_and_catches_a_shift():
    from factory.preserve import items
    V, F, part, strip, state = _projected()
    band = 0.08                                                       # half a grid cell: the band where source-resolution ties live
    reg = items.semantic_registration(V, F, part, state, band_m=band)
    assert reg["gold"]["faces"] > 0 and reg["gold"]["agreement"] == 1.0 and reg["skin"]["agreement"] == 1.0
    assert reg["vest"]["faces"] == 0                                  # the vest carrier is not in this candidate
    shifted = state
    shifted.V = shifted.V + np.array([0.0, 1 / 6, 0.0])               # one grid cell along y: the strip's classes misregister
    reg2 = items.semantic_registration(V, F, part, shifted, band_m=band)
    assert reg2["gold"]["agreement"] < 1.0


def test_the_crop_no_longer_fragments_because_of_the_item_class():
    """With gold as its own carrier (rules /1 with a gold domain) the strip
    makes loops; as a semantic class inside its host it makes none."""
    from factory.preserve import partition
    V, F, fc, strip = _grid_with_strip()
    as_domain = {"schema": "af-preserve-ownership-rules/1",
                 "domains": {"skin": {"classes": [0], "kind": "body"}, "vest": {"classes": [1], "kind": "garment"},
                             "gold": {"classes": [3], "kind": "item"}}, "unresolved_classes": [6]}
    fragmented = partition.partition_domains("a" * 64, V, F, fc, as_domain)
    fused = partition.partition_domains("a" * 64, V, F, fc, RULES_V2)
    assert len(fragmented.loops) > len(fused.loops) == 1


def test_registration_band_uses_boundary_vertices_not_face_ids():
    """B0 run 7 crashed here: `mesh.domain_edges` rows are (u, v, face_a,
    face_b) and the face ids were indexed as vertices. Faces numbered above
    the vertex count must not matter."""
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import partition, domainindex, items
    V, F, fc, strip = _grid_with_strip()
    order = np.arange(len(F))[::-1]                                   # the strip's faces get the highest ids
    F, fc = F[order], fc[order]
    part = partition.partition_domains("a" * 64, V, F, fc, RULES_V2)
    idx = domainindex.DomainIndex(V, F, part)
    faces = partition.faces_of(part, 0)
    used = np.unique(F[faces])
    remap = -np.ones(len(V), dtype=np.int64); remap[used] = np.arange(len(used))
    state = PA.operation_zero(V[used] + np.array([0, 0, 0.005]), remap[F[faces]], faces, 0, idx, name="skin")
    reg = items.semantic_registration(V, F, part, state, band_m=0.08)
    assert reg["gold"]["agreement"] == 1.0


def test_item_coverage_reports_the_crop_cut_band_separately():
    """A spike crop ends at an outer CUT the source does not have; QuadriFlow
    trims the open boundary by up to a row of quads. Coverage reports the
    whole item and, separately, the item away from the cut band, so the
    spike judges the method and production (no cut) judges everything."""
    from factory.preserve import items, mesh
    V, F, part, strip, state = _projected()
    # drop the candidate faces touching the grid's outer boundary on the strip's side (x = 0)
    keep = ~((state.V[state.F][:, :, 0] < 1e-9).any(axis=1))
    state.F = state.F[keep]; state.owner_face = state.owner_face[keep]
    cut = V[np.unique(mesh.boundary_edges(F))]
    cov = items.item_coverage(V, F, part, state, "gold", cut_points=cut, cut_band_m=0.2)
    assert cov["max_m"] > 0.01                                        # a strip face at the cut is uncovered
    assert cov["max_m_away_from_cut"] < 1e-9 and cov["source_faces_away_from_cut"] > 0


def test_registration_and_coverage_bands_follow_each_face_s_own_component_edge():
    """Under the ladder a crop mixes densities: a 4 mm component's quads
    cannot register a class edge finer than their own edge while a 1 mm
    neighbour can. The bands are per SOURCE FACE (two of the edge of the
    component that remeshed it), never the crop's finest edge (fold replay,
    level 1: two gold faces 4-5 mm inside a 4 mm skin component failed a
    band computed from the 2 mm neighbour)."""
    from factory.preserve import items, mesh
    V, F, part, strip, state = _projected()
    band = np.full(len(F), 0.08)
    reg = items.semantic_registration(V, F, part, state, band_m=band)
    assert reg["gold"]["agreement"] == 1.0
    wide = band.copy(); wide[part.semantic_class == list(part.semantic_names).index("gold")] = 10.0
    reg2 = items.semantic_registration(V, F, part, state, band_m=wide)
    assert reg2["gold"]["faces"] == 0                                # every gold face is inside its own band now
    cut = V[np.unique(mesh.boundary_edges(F))]
    cov = items.item_coverage(V, F, part, state, "gold", cut_points=cut, cut_band_m=np.full(len(F), 0.2))
    assert cov["source_faces_away_from_cut"] > 0
