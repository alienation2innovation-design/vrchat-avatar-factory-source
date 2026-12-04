"""The connector assembler's survivor choice: a monotone DP minimising the
worst angular error. The greedy pass it replaces ran out of spare vertices
on a coarse contour and twisted the collar (53.9 deg on the reduced P-8k
rest form, Replay R1 2026-09-26)."""
from __future__ import annotations

import numpy as np

from blender_scripts.authoring.connector.assemble_region import match_survivors


def _greedy(contour, wanted):
    """The pass the DP replaced, kept here as the negative fixture."""
    out, cursor = [], 0
    n, m = len(contour), len(wanted)
    for k, want in enumerate(wanted):
        limit = n - (m - k)
        best = cursor
        while best + 1 <= limit and abs(contour[best + 1] - want) <= abs(contour[best] - want):
            best += 1
        out.append(best)
        cursor = best + 1
    return out


def _worst(contour, wanted, idx):
    return max(abs(contour[j] - w) for j, w in zip(idx, wanted))


def test_the_dp_is_monotone_distinct_and_never_worse_than_greedy():
    rng = np.random.default_rng(7)
    for _ in range(40):
        n, m = int(rng.integers(20, 80)), int(rng.integers(8, 20))
        m = min(m, n)
        contour = np.sort(rng.uniform(0, 2 * np.pi, n)).tolist()
        wanted = np.sort(rng.uniform(0, 2 * np.pi, m)).tolist()
        idx = match_survivors(contour, wanted)
        assert len(idx) == m and all(b > a for a, b in zip(idx, idx[1:]))
        assert _worst(contour, wanted, idx) <= _worst(contour, wanted, _greedy(contour, wanted)) + 1e-12


def test_a_coarse_uneven_contour_is_matched_where_greedy_twists():
    # ten contour vertices for eight targets, bunched on one side: greedy
    # spends its spares early and is left 1.94 rad off; the DP holds 1.08
    contour = [0.48, 0.72, 0.84, 1.68, 2.37, 2.49, 5.37, 5.43, 5.54, 5.97]
    wanted = [0.0, 0.86, 1.71, 2.57, 3.43, 4.29, 5.14, 6.0]
    dp = _worst(contour, wanted, match_survivors(contour, wanted))
    greedy = _worst(contour, wanted, _greedy(contour, wanted))
    assert round(greedy, 2) == 1.94 and round(dp, 2) == 1.08
