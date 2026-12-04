"""Seam twins preserve identity (owner's requirement, 2026-10-30): matching positions and support masks do NOT establish identity — a genuine twin must also lie in the DECLARED piece and carry the same deformation binding
(skin-weight row).  Coincident vertices of another cloth layer, with different weights, or with an ambiguous primary stay separate; without bindings no twin is emitted at all."""
import numpy as np

from tools.phase.corrective_fit import expand_seam_twins

REST = np.array([
    [0.0, 0.0, 0.0],      # 0: primary (mapped)
    [0.0, 0.0, 0.0],      # 1: coincident with 0
    [1.0, 0.0, 0.0],      # 2: primary (mapped)
    [1.0, 0.0, 0.0],      # 3: coincident with 2
    [2.0, 0.0, 0.0],      # 4: unrelated
])
BIDX = np.array([0, 2])
MASKS = {"mask_Corr_A": np.array([True, True, True, True, False])}
PIECE = np.array([True, True, True, True, False])
W = np.array([[1.0, 0.0], [1.0, 0.0], [0.5, 0.5], [0.5, 0.5], [1.0, 0.0]])


def test_a_validated_twin_is_added():
    twins, src, rejected = expand_seam_twins(REST, BIDX, MASKS, piece=PIECE, weights=W)
    assert twins.tolist() == [1, 3] and BIDX[src].tolist() == [0, 2] and rejected == 0


def test_same_masks_but_different_skin_weights_stay_separate():
    W2 = W.copy()
    W2[3] = [0.6, 0.4]                                                                          # a coincident vertex bound differently: not the same cloth point
    twins, src, rejected = expand_seam_twins(REST, BIDX, MASKS, piece=PIECE, weights=W2)
    assert twins.tolist() == [1] and rejected == 1


def test_same_masks_and_weights_but_another_cloth_layer_stays_separate():
    piece2 = PIECE.copy()
    piece2[3] = False                                                                           # vertex 3 belongs to another declared piece lying coincident
    twins, src, rejected = expand_seam_twins(REST, BIDX, MASKS, piece=piece2, weights=W)
    assert twins.tolist() == [1] and rejected == 1


def test_without_bindings_no_twin_is_emitted_only_counted():
    twins, src, rejected = expand_seam_twins(REST, BIDX, MASKS)
    assert twins.tolist() == [] and rejected == 2


def test_an_ambiguous_candidate_claimed_by_two_primaries_is_refused():
    rest = np.zeros((3, 3))
    bidx = np.array([0, 1])                                                                     # two primaries at the same position; vertex 2 coincides with both
    masks = {"mask_K": np.array([True, True, True])}
    piece = np.array([True, True, True])
    w = np.ones((3, 2)) * 0.5
    twins, src, rejected = expand_seam_twins(rest, bidx, masks, piece=piece, weights=w)
    assert twins.tolist() == [] and rejected >= 2


def test_a_mapped_vertex_is_never_a_twin():
    rest = np.zeros((2, 3))
    bidx = np.array([0, 1])
    twins, src, rejected = expand_seam_twins(rest, bidx, {"mask_K": np.array([True, True])}, piece=np.array([True, True]), weights=np.ones((2, 1)))
    assert twins.tolist() == []
