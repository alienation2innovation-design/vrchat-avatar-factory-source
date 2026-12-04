"""The graft's clustering core (tools.relay_fidelity_graft.cluster_structure): reproduces the SUCC1 clustering exactly without singletons; with singletons the replaced region is the exact source mesh, and clusters that
are NOT replaced are unchanged (the retained region stays bit-identical)."""
import numpy as np

from tests.unit.qa.test_successor_refinement import _sphere_surface
from tools import relay_fidelity_featureweighted as FWB
from tools import relay_fidelity_graft as GR
from tools import relay_fidelity_successor as SU

GEO = {"eye_mid_x": 0.0, "eye_y": 0.78, "d_io": 0.07, "centre_z": -0.03, "eyes": {"left": np.array([0.035, 0.78, 0.04]), "right": np.array([-0.035, 0.78, 0.04])}, "box_lo": (-0.2, 0.5, -0.2), "box_hi": (0.2, 1.0, 0.2)}


def setup():
    S = _sphere_surface(50)
    ref = FWB.decimate_feature_weighted(S, target_vertices=1200, profile="fw-a", seed=11, geom=GEO)
    base = ref.info["base_cell_m"]
    mask = np.linalg.norm(S.P - np.array([0.0, 0.88, 0.0]), axis=1) < 0.03
    return S, base, mask


def used_positions(aux):
    return {tuple(np.round(aux["x"][c], 9)) for c in np.unique(aux["tri"])}


def test_without_singletons_the_core_reproduces_the_successor_clustering_exactly():
    S, base, mask = setup()
    aux = GR.cluster_structure(S, GEO, mask, base)
    mesh = SU.decimate_refined(S, base_cell=base, profile="fw-a", seed=11, geom=GEO, mask=mask)
    assert len(aux["tri"]) == len(mesh.F)
    assert used_positions(aux) == {tuple(np.round(p, 9)) for p in mesh.P}


def test_singletons_become_exact_source_vertices_and_leave_other_clusters_unchanged():
    S, base, mask = setup()
    aux1 = GR.cluster_structure(S, GEO, mask, base)
    cap = np.linalg.norm(S.P - np.array([0.1, 0.78, 0.0]), axis=1) < 0.03                # a region to replace
    in_G = np.zeros(aux1["k"], bool)
    in_G[np.unique(aux1["inv"][cap])] = True
    singleton = in_G[aux1["inv"]]
    aux2 = GR.cluster_structure(S, GEO, mask, base, singleton=singleton)
    sv = np.nonzero(singleton)[0]
    assert np.array_equal(aux2["x"][aux2["inv"][sv]], S.P[sv])                           # exact source positions
    assert np.array_equal(aux2["nm"][aux2["inv"][sv]], S.N[sv])
    keep = ~singleton
    old_to_new = {}
    for v in np.nonzero(keep)[0]:
        old_to_new.setdefault(int(aux1["inv"][v]), set()).add(int(aux2["inv"][v]))
    assert all(len(s) == 1 for s in old_to_new.values())                                 # a retained cluster maps to exactly one new cluster ...
    for o, s in old_to_new.items():
        n = next(iter(s))
        assert np.allclose(aux1["x"][o], aux2["x"][n], atol=1e-12)                       # ... with the identical position
    sg = np.zeros(aux2["k"], bool)
    sg[aux2["inv"][sv]] = True
    new = sg[aux2["tri"]].any(axis=1)
    assert int(new.sum()) > int((in_G[aux1["tri"]].any(axis=1)).sum())                   # the exact source region has MORE faces than the clustered one it replaces
    pure = sg[aux2["tri"]].all(axis=1)
    assert int(pure.sum()) > 0
