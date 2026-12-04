"""factory.limbs.proofs.outside_scope_diff: nothing outside a scope may
change, in BOTH directions."""
from __future__ import annotations

import numpy as np

from factory.limbs import proofs as PR


def _body():
    pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0],     # leg (outside)
                    [1.0, 0.0, 0.0], [1.1, 0.0, 0.0]])                      # hand (in scope)
    return pts, np.array([False, False, False, True, True])


def test_a_rebuilt_scope_with_everything_else_equal_is_clean():
    bp, bs = _body()
    cp = np.vstack([bp[:3], [[1.05, 0.0, 0.0], [1.2, 0.0, 0.0], [1.3, 0.0, 0.0]]])[[3, 0, 4, 1, 5, 2]]
    cs = cp[:, 0] > 0.5
    assert PR.outside_scope_diff(bp, bs, cp, cs) == {"missing": [], "added": []}


def test_a_moved_vertex_outside_the_scope_is_missing():
    bp, bs = _body()
    cp = bp.copy()
    cp[1, 1] += 1e-4
    got = PR.outside_scope_diff(bp, bs, cp, bs)
    assert got["missing"] == [1] and got["added"] == [1]


def test_vertices_ADDED_outside_the_scope_are_caught_although_nothing_moved():
    """The 2026-09-28 defect: an infinite cut plane added edge loops on the
    thighs; every baseline vertex was still in place, so a one-way check
    passed. The candidate -> baseline direction refuses it."""
    bp, bs = _body()
    extra = np.array([[0.05, 0.0, 0.0], [0.15, 0.0, 0.0]])                  # new loop on the leg
    cp = np.vstack([bp, extra])
    cs = np.concatenate([bs, [False, False]])
    got = PR.outside_scope_diff(bp, bs, cp, cs)
    assert got["missing"] == []
    assert got["added"] == [5, 6]
