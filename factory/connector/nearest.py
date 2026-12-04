"""Exact nearest-point queries against a large point set, without scipy.

WHY IT IS WORTH A MODULE. scipy is deliberately absent from this repo,
so every "how far did the surface move" question here has been answered
by brute force -- and twice now it has been answered by brute force
against a SUBSAMPLED target set, because comparing 900,000 points
against 900,000 points does not fit in memory.

Subsampling the targets is not an approximation of this measurement. It
inflates every distance by however far the nearest real target was
excluded, and it does so silently and in the direction that invents
defects. It reported 84.2 mm for a decimation that cost 5.4, and 1.267
mm of drift for geometry that had not been touched.

A uniform grid answers the same question exactly, in linear time,
because the points being compared are surfaces a fraction of a
millimetre apart rather than an arbitrary cloud. Cells are sized to the
query radius, and the search widens ring by ring until the nearest
found point is provably closer than the next ring could hold.

THE COST OF A FAR QUERY IS THE WHOLE PROBLEM, corrected 2026-09-13
after this module hung a wrist assembly for twelve minutes with a
4,543-point index -- one two-hundredth of the set it had already
handled in seven minutes. Two defects, and they compound:

  * The shell walk said "only the newly added shell each round" and
    then iterated the entire (2r+1)^3 cube, skipping the interior with
    a `continue`. Each shell cost O(r^3) instead of O(r^2), so one
    query cost O(R^4).
  * Nothing bounded R. The loop widened until the best hit beat
    `radius * cell`, so a probe far from every target needed
    R = distance / cell shells -- and `cell` is derived from the TARGET
    set, so a SPARSE target set makes `cell` large, a DENSE one makes
    it small, and neither sizing has anything to do with how far the
    probe actually is.

The second one matters more than the speed, because a far probe is not
a pathology to be avoided: **a large distance is the answer**, and a
preservation probe that cannot report one hides the placement defect it
exists to catch. So the search now stops once its box contains every
occupied cell -- at which point the answer is exact, however large --
and it abandons the shell walk entirely for a straight sweep once the
box has grown bigger than the index it is searching.

EXACTNESS IS THE CONTRACT. Every path here visits every candidate it
needs and none of them subsamples. `tests/unit/connector/` holds the
proof against full brute force, and against the thinned target set that
is the reason this file exists.
"""
from __future__ import annotations

import math
from collections import defaultdict

try:                                        # pragma: no cover - presence
    import numpy as _np                     # noqa: N812
except Exception:                           # pragma: no cover - absence
    _np = None

#: Pair-distances `max_distance` will evaluate directly with numpy
#: rather than through the grid. Both answers are exact; below this the
#: array form is simply faster and has no radius to grow, which is what
#: makes a badly placed part REPORTABLE instead of unrunnable.
#:
#: It is a TIME budget, not a memory one -- the chunk below bounds the
#: allocation independently. Measured here at roughly 60 million pair
#: distances a second, so a billion is about twenty seconds, and the
#: 965k-against-965k case that the grid already handles in minutes
#: stays on the grid where it belongs.
BRUTE_PAIR_BUDGET = 1_000_000_000

#: Ceiling on the pair-distances held in memory at once. The chunk is
#: sized from this and the target count, never fixed: 512 probes against
#: a million targets is a 12 GB allocation, and a fixed row count is how
#: you get one.
_CHUNK_PAIRS = 2_000_000
_MAX_CHUNK_ROWS = 512


def _shell(cx, cy, cz, r):
    """The cells at Chebyshev distance exactly `r`, and only those.

    O(r^2) keys. The version this replaces walked the full cube and
    dropped the interior with a `continue`, which is the same answer at
    O(r^3) a shell.
    """
    if r == 0:
        yield (cx, cy, cz)
        return
    for ix in range(cx - r, cx + r + 1):
        dx = ix - cx
        on_x = dx == r or dx == -r
        for iy in range(cy - r, cy + r + 1):
            dy = iy - cy
            if on_x or dy == r or dy == -r:
                for iz in range(cz - r, cz + r + 1):
                    yield (ix, iy, iz)
            else:
                yield (ix, iy, cz - r)
                yield (ix, iy, cz + r)


class NearestPoints:
    """A uniform-grid index over points, for exact nearest queries."""

    __slots__ = ("cell", "grid", "points", "_lo", "_hi", "_array")

    def __init__(self, points, cell=None):
        self.points = [tuple(float(c) for c in p) for p in points]
        if not self.points:
            raise ValueError("a nearest-point index needs at least one point")
        if cell is None:
            lo = [min(p[i] for p in self.points) for i in range(3)]
            hi = [max(p[i] for p in self.points) for i in range(3)]
            span = max(hi[i] - lo[i] for i in range(3)) or 1.0
            # Aim at a handful of points per occupied cell.
            cell = span / max(1.0, (len(self.points) ** (1.0 / 3.0)))
        self.cell = float(cell) or 1.0
        self.grid = defaultdict(list)
        for i, p in enumerate(self.points):
            self.grid[self._key(p)].append(i)
        keys = self.grid.keys()
        # The occupied extent in CELLS. Once a query box covers it, the
        # query has seen every point there is and widening further can
        # only cost time -- this is what bounds a far probe.
        self._lo = tuple(min(k[a] for k in keys) for a in range(3))
        self._hi = tuple(max(k[a] for k in keys) for a in range(3))
        self._array = None

    def _key(self, p):
        c = self.cell
        return (math.floor(p[0] / c), math.floor(p[1] / c),
                math.floor(p[2] / c))

    def _as_array(self):
        if self._array is None and _np is not None:
            self._array = _np.asarray(self.points, dtype=_np.float64)
        return self._array

    def _sweep(self, px, py, pz, best, where):
        """Every indexed point, once. Exact, and O(n) whatever the range."""
        for i, q in enumerate(self.points):
            d = ((q[0] - px) ** 2 + (q[1] - py) ** 2 + (q[2] - pz) ** 2)
            if d < best:
                best, where = d, i
        return best, where

    def query(self, point):
        """(distance, index) of the closest indexed point. Exact."""
        px, py, pz = (float(point[0]), float(point[1]), float(point[2]))
        cx, cy, cz = self._key((px, py, pz))
        best, where = float("inf"), -1
        # How far the box has to grow to contain every occupied cell.
        reach = max(cx - self._lo[0], self._hi[0] - cx,
                    cy - self._lo[1], self._hi[1] - cy,
                    cz - self._lo[2], self._hi[2] - cz, 0)
        occupied = len(self.grid)
        radius = 0
        while True:
            if (2 * radius + 1) ** 3 > occupied:
                # The box is now bigger than the whole index. Walking
                # shells from here visits more empty cells than there
                # are occupied ones; the sweep is the same answer and
                # strictly less work.
                best, where = self._sweep(px, py, pz, best, where)
                break
            for key in _shell(cx, cy, cz, radius):
                for i in self.grid.get(key, ()):
                    q = self.points[i]
                    d = ((q[0] - px) ** 2 + (q[1] - py) ** 2
                         + (q[2] - pz) ** 2)
                    if d < best:
                        best, where = d, i
            # A point in the next shell can be no closer than `radius *
            # cell`, so once the best hit beats that, widening cannot
            # improve it. Without this the loop either stops too early
            # (and lies) or never stops.
            if where >= 0 and math.sqrt(best) <= radius * self.cell:
                break
            if radius >= reach:
                # Every occupied cell is inside the box, so `best` is
                # already the true nearest however far away it is.
                break
            radius += 1
        return math.sqrt(best), where

    def max_distance(self, points):
        """The worst nearest-distance over `points`, and where it was.

        AN EMPTY PROBE SET IS NOT A ZERO. Returning 0.0 for "nothing was
        compared" is how a preservation probe once cleared a 0.05 mm
        tolerance with a better number than the run that measured it.
        """
        probes = [tuple(float(c) for c in p) for p in points]
        if not probes:
            raise ValueError(
                "max_distance was given no probe points: the 0.0 it would "
                "return is an initialiser, not a measurement")
        array = self._as_array()
        if array is not None and len(probes) * len(self.points) <= \
                BRUTE_PAIR_BUDGET:
            return self._max_distance_array(probes, array)
        worst, at = 0.0, probes[0]
        for p in probes:
            d, _i = self.query(p)
            if d > worst:
                worst, at = d, p
        return worst, at

    def _max_distance_array(self, probes, array):
        """Exact, vectorised, every probe against every target.

        Not an approximation of the grid and not a sample of anything:
        the same |p - q| over the same complete sets. It exists because
        the grid's cost grows with DISTANCE, and the one measurement
        that must never hang is the one whose answer is a big number.
        """
        probe_array = _np.asarray(probes, dtype=_np.float64)
        rows = max(1, min(_MAX_CHUNK_ROWS, _CHUNK_PAIRS // len(array)))
        worst, at = -1.0, None
        for start in range(0, len(probe_array), rows):
            block = probe_array[start:start + rows]
            delta = block[:, None, :] - array[None, :, :]
            near = _np.sqrt(_np.einsum("ijk,ijk->ij", delta, delta).min(1))
            k = int(near.argmax())
            if float(near[k]) > worst:
                worst = float(near[k])
                at = tuple(float(c) for c in block[k])
        return worst, at
