"""Evaluation-only source-relative UV/3D checks; no model authoring or I/O.

Inputs use ONE immutable POSITION/UV array, shared by source/output indices.
Charts are original render-index connected components, never position welds.
Every new triangle must be covered exactly once by its own source UV chart;
each positive overlap must agree with the original geometric normal and stay
within the source-relative distance limit at every clipped polygon vertex.
The difference of two affine triangle maps is affine; its norm is convex, so
polygon vertices bound the distance throughout each overlap.

Exact oriented source triangles are retained, not newly certified. Changed
source UV charts must be nondegenerate and consistently signed. Wholly retained
charts are identified by exact oriented triangle multiset, not recertified.
Positive source overlaps INSIDE each new output domain are refused before
area summation. Global source self-overlap, omitted source regions, and mutual
OUTPUT overlap remain unverified. A caller needs independent planar/topology
validation of full rejoined charts; this function is not an acceptance gate.

Arithmetic is float64 after per-chart UV normalization. Coverage tolerance is
1e-9 of candidate area plus accumulated roundoff (128 machine eps times sum
of source/candidate areas involved). Uncertain intersections use exact rational
clipping of original binary UVs: exact contact contributes nothing; genuine
positive slivers retain their exact vertices for 3D checks. Resource bounds
refuse rather than sampling or truncating coverage.
"""
from __future__ import annotations

import hashlib
import json
import math
from numbers import Real
from fractions import Fraction

import numpy as np

from factory.dcc.model import DccContractError

_EPS = np.finfo(np.float64).eps
_COVERAGE_REL = 1e-9
_MAX_HITS = 16384
_MAX_PAIR_CHECKS = 100000


def _refuse(code, **details):
    raise DccContractError(f"{code}: {json.dumps(details, allow_nan=False, sort_keys=True)}")


def _indices(value, n, name):
    try:
        a = np.asarray(value)
    except (TypeError, ValueError):
        _refuse('INPUT', field=name, reason='rectangular integer triangles required')
    if a.dtype.kind not in 'iu' or a.size == 0 or a.ndim not in (1, 2):
        _refuse('INPUT', field=name, reason='nonempty integer triangle indices required')
    if a.size % 3 or (a.ndim == 2 and a.shape[1] != 3):
        _refuse('INPUT', field=name, reason='triangle shape required')
    if np.any(a < 0) or np.any(a >= n):
        _refuse('INPUT', field=name, reason='index out of range')
    return np.ascontiguousarray(a, dtype=np.int64).reshape(-1, 3)


def _charts(f, n):
    """Parallel union-find, independent of simplifier/chart declarations."""
    parent = np.arange(n, dtype=np.int64)
    while True:
        roots = parent[f]
        proposed = parent.copy()
        np.minimum.at(proposed, roots.ravel(), np.repeat(roots.min(axis=1), 3))
        while True:
            compressed = proposed[proposed]
            if np.array_equal(compressed, proposed):
                break
            proposed = compressed
        if np.array_equal(parent, proposed):
            break
        parent = proposed
    used = np.zeros(n, bool); used[f.ravel()] = True
    parent[~used] = -1
    return parent


def _keys(f):
    start = f.argmin(axis=1)
    rows = f[np.arange(len(f))[:, None], (start[:, None] + np.arange(3)) % 3]
    return np.ascontiguousarray(rows).view(np.dtype((np.void, 24))).ravel()


def _cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _opposite_shared_edge(a, b):
    """Same UV orientation + reversed shared edge proves disjoint interiors.

    This exact index fact avoids classifying roundoff along a shared edge as
    positive overlap; it never discards an arbitrary small intersection.
    """
    edges = {(int(a[i]), int(a[(i+1) % 3])) for i in range(3)}
    return any((int(b[(i+1) % 3]), int(b[i])) in edges for i in range(3))


def _det(tri):
    e1 = tri[:, 1] - tri[:, 0]; e2 = tri[:, 2] - tri[:, 0]
    return e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]


def _area(poly):
    if len(poly) < 3:
        return 0.0
    o = poly[0]
    return abs(math.fsum(_cross2((poly[i][0]-o[0], poly[i][1]-o[1]),
                                (poly[i+1][0]-o[0], poly[i+1][1]-o[1]))
                         for i in range(1, len(poly)-1))) * .5


def _clip(poly, triangle):
    """Convex polygon clipped by a CCW triangle, including boundary contacts."""
    poly = [tuple(p) for p in poly]
    for i in range(3):
        if not poly:
            break
        a, b = triangle[i], triangle[(i+1) % 3]
        edge = (b[0]-a[0], b[1]-a[1])
        result = []
        prev = poly[-1]
        dp = _cross2(edge, (prev[0]-a[0], prev[1]-a[1]))
        for cur in poly:
            dc = _cross2(edge, (cur[0]-a[0], cur[1]-a[1]))
            if (dc >= 0) != (dp >= 0):
                if dp == 0:
                    result.append(prev)
                elif dc == 0:
                    result.append(cur)
                else:
                    t = dp / (dp-dc)
                    result.append((prev[0]+t*(cur[0]-prev[0]), prev[1]+t*(cur[1]-prev[1])))
            if dc >= 0:
                result.append(cur)
            prev, dp = cur, dc
        poly = result
    return poly


def _exact_overlap(*triangles):
    """Exact fallback on original binary UVs for ambiguous floating contacts."""
    triangles = [[tuple(Fraction(float(x)) for x in p) for p in t] for t in triangles]
    poly = triangles[0]
    for triangle in triangles[1:]:
        a, b, c = triangle
        if _cross2((b[0]-a[0], b[1]-a[1]), (c[0]-a[0], c[1]-a[1])) < 0:
            triangle = triangle[0], triangle[2], triangle[1]
        poly = _clip(poly, triangle)
    if len(poly) < 3:
        return Fraction(0), poly
    o = poly[0]
    area = abs(sum((_cross2((poly[i][0]-o[0], poly[i][1]-o[1]),
                           (poly[i+1][0]-o[0], poly[i+1][1]-o[1]))
                    for i in range(1, len(poly)-1)), Fraction(0))) / 2
    return area, poly


def _orient_sign(a, b, c):
    left = (b[0]-a[0])*(c[1]-a[1]); right = (b[1]-a[1])*(c[0]-a[0])
    det = left-right
    if abs(det) > 8*_EPS*(abs(left)+abs(right)):
        return 1 if det > 0 else -1
    a, b, c = [tuple(Fraction(float(x)) for x in p) for p in (a,b,c)]
    det = _cross2((b[0]-a[0], b[1]-a[1]), (c[0]-a[0], c[1]-a[1]))
    return (det > 0)-(det < 0)


def _positive_overlap(a, b):
    """Exact-sign triangle separating axes classify zero-area float results.

    All six edges are tested on original UVs. If the other triangle is entirely
    outside or on an edge, its interior intersection is empty. Otherwise exact
    clipping is required even when the floating clip returned zero area.
    """
    for tri, other in ((a,b),(b,a)):
        sign = _orient_sign(*tri)
        for i in range(3):
            if max(sign*_orient_sign(tri[i],tri[(i+1)%3],q) for q in other) <= 0:
                return False
    return True


def _exact_map(poly, triangle, xyz):
    """Map exact intersection vertices; preserve rational barycentric weights."""
    tri = [tuple(Fraction(float(x)) for x in p) for p in triangle]
    xyz = [tuple(Fraction(float(x)) for x in p) for p in xyz]
    a = (tri[1][0]-tri[0][0],tri[1][1]-tri[0][1])
    b = (tri[2][0]-tri[0][0],tri[2][1]-tri[0][1]); det = _cross2(a,b)
    mapped = []
    for point in poly:
        q = (point[0]-tri[0][0],point[1]-tri[0][1])
        v = _cross2(q,b)/det; w = _cross2(a,q)/det
        mapped.append(tuple(xyz[0][i]+v*(xyz[1][i]-xyz[0][i])+w*(xyz[2][i]-xyz[0][i]) for i in range(3)))
    return mapped


def _map(poly, triangle, xyz):
    q = np.asarray(poly) - triangle[0]
    a = triangle[1]-triangle[0]; b = triangle[2]-triangle[0]
    det = _cross2(a, b)
    v = (q[:, 0]*b[1] - q[:, 1]*b[0])/det
    w = (a[0]*q[:, 1] - a[1]*q[:, 0])/det
    return xyz[0] + v[:, None]*(xyz[1]-xyz[0]) + w[:, None]*(xyz[2]-xyz[0])


class _Bins:
    """Conservative chart-local AABB grid; large boxes use an overflow list."""
    def __init__(self, triangles):
        self.lo = triangles.min(axis=1); self.hi = triangles.max(axis=1)
        self.size = min(256, max(1, int(math.sqrt(len(triangles)/8))))
        self.bins = {}; self.overflow = []
        for i, (lo, hi) in enumerate(zip(self.lo, self.hi)):
            x0, y0, x1, y1 = self._cells(lo, hi)
            if (x1-x0+1)*(y1-y0+1) > 64:
                self.overflow.append(i)
                continue
            for x in range(x0, x1+1):
                for y in range(y0, y1+1):
                    self.bins.setdefault((x, y), []).append(i)

    def _cells(self, lo, hi):
        a = np.clip(np.floor(lo*self.size), 0, self.size-1).astype(int)
        b = np.clip(np.floor(hi*self.size), 0, self.size-1).astype(int)
        return int(a[0]), int(a[1]), int(b[0]), int(b[1])

    def query(self, triangle):
        lo, hi = triangle.min(axis=0), triangle.max(axis=0)
        x0, y0, x1, y1 = self._cells(lo, hi)
        hits = set(self.overflow)
        for x in range(x0, x1+1):
            for y in range(y0, y1+1):
                hits.update(self.bins.get((x, y), ()))
        ids = np.asarray(sorted(hits), dtype=np.int64)
        if not len(ids):
            return ids
        # Strictly positive rectangle overlap: line/point contacts have zero area.
        mask = np.all(np.minimum(self.hi[ids], hi) > np.maximum(self.lo[ids], lo), axis=1)
        return ids[mask]


def _normals(p, f, name):
    xyz = p[f]
    cross = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    bad = np.flatnonzero((lengths == 0) | ~np.isfinite(lengths))
    if len(bad):
        _refuse(name+'_GEOMETRIC_DEGENERATE', faces=bad[:8].tolist(), count=len(bad))
    return cross / lengths[:, None]


def validate_surface(source_indices, output_indices, positions, uv, max_distance_ratio=.001,
                     *, verify_planar=False):
    """Return local-check evidence, or raise DccContractError on defects/ambiguity.

    The report hashes the supplied numeric arrays (canonical int64/float64
    little-endian form), not an asset file. Caller must separately bind GLB and
    unchanged attribute bytes. Source max-axis span uses source-referenced
    positions only. No stored shading NORMAL attributes enter this decision.
    """
    if type(verify_planar) is not bool:
        _refuse('INPUT', field='verify_planar', reason='explicit boolean required')
    if isinstance(max_distance_ratio, (bool, np.bool_)) or not isinstance(max_distance_ratio, Real):
        _refuse('INPUT', field='max_distance_ratio', reason='finite nonnegative number required')
    if not np.isfinite(max_distance_ratio) or max_distance_ratio < 0:
        _refuse('INPUT', field='max_distance_ratio', reason='finite nonnegative number required')
    try:
        p = np.asarray(positions); u = np.asarray(uv)
        if p.dtype.kind not in 'iuf' or u.dtype.kind not in 'iuf':
            _refuse('INPUT', reason='real numeric POSITION and UV arrays required')
        p = p.astype(np.float64, copy=False); u = u.astype(np.float64, copy=False)
    except (TypeError, ValueError):
        _refuse('INPUT', reason='numeric POSITION and UV arrays required')
    if p.ndim != 2 or p.shape[1] != 3 or u.shape != (len(p), 2) or not len(p):
        _refuse('INPUT', reason='POSITION (N,3), UV (N,2) required')
    if not np.isfinite(p).all() or not np.isfinite(u).all():
        _refuse('INPUT', reason='all attributes must be finite')
    source = _indices(source_indices, len(p), 'source_indices')
    output = _indices(output_indices, len(p), 'output_indices')
    planar = None
    if verify_planar:
        from factory.dcc.uv_planar import validate_planar_charts
        planar = validate_planar_charts(source, output, u)
    labels = _charts(source, len(p)); chart_ids = np.unique(labels[source[:, 0]])
    oc = labels[output]
    invalid = np.flatnonzero((oc[:, 0] < 0) | np.any(oc != oc[:, :1], axis=1))
    if len(invalid):
        _refuse('OUTPUT_CHART', faces=invalid[:8].tolist(), count=len(invalid))
    exact = np.isin(_keys(output), _keys(source))
    sg = _normals(p, source, 'SOURCE'); og = _normals(p, output, 'OUTPUT')
    span = float(np.ptp(p[np.unique(source)], axis=0).max())
    limit = span * float(max_distance_ratio)
    if not np.isfinite(span) or not np.isfinite(limit) or span <= 0:
        _refuse('INPUT', reason='finite positive source span and finite distance bound required')
    report = dict(schema='af-uv-source-surface/1', status='LOCAL_SURFACE_CHECKS_PASSED', acceptance_gate=False,
                  source_faces=len(source), output_faces=len(output), source_charts=len(chart_ids),
                  exact_source_faces=int(exact.sum()), new_faces_checked=0, overlap_patches_checked=0,
                  source_unchanged_charts_not_revalidated=0, exact_contact_fallbacks=0,
                  exact_positive_overlap_patches=0, zero_float_area_positive_patches=0,
                  max_distance=0., distance_limit=limit, source_max_axis_span=span,
                  max_distance_ratio=float(max_distance_ratio), min_geometric_normal_dot=None,
                  max_coverage_relative_error=0., source_overlap_pair_checks=0,
                  output_mutual_overlap='UNVERIFIED', source_self_overlap_outside_new_output_domains='UNVERIFIED',
                  coverage_relative_tolerance=_COVERAGE_REL,
                  coverage_roundoff_factor=128*_EPS,
                  required_separate_checks=['Full rejoined output-chart planar validity',
                    'Topology and original source-region retention', 'Live visual fidelity and runtime function'],
                  input_array_sha256={})
    if planar is not None:
        report['planar_verification'] = planar
        report['output_mutual_overlap'] = 'VERIFIED_CHANGED_CHART_INTERIORS'
    for name, a in [('source_indices', source), ('output_indices', output), ('positions', p), ('uv', u)]:
        canonical = np.ascontiguousarray(a, dtype='<i8' if 'indices' in name else '<f8')
        report['input_array_sha256'][name] = hashlib.sha256(canonical.tobytes()).hexdigest()
    source_order = np.argsort(labels[source[:, 0]], kind='stable')
    source_groups = np.split(source_order, np.flatnonzero(np.diff(labels[source[source_order, 0]]))+1)
    out_order = np.argsort(oc[:, 0], kind='stable')
    out_groups = {int(oc[g[0], 0]): g for g in np.split(out_order, np.flatnonzero(np.diff(oc[out_order, 0]))+1)}
    for sids in source_groups:
        chart = int(labels[source[sids[0], 0]])
        oids = out_groups.get(chart, np.empty(0, dtype=np.int64))
        newids = oids[~exact[oids]]
        if len(oids) == len(sids) and np.array_equal(np.sort(_keys(output[oids])), np.sort(_keys(source[sids]))):
            report['source_unchanged_charts_not_revalidated'] += 1
            continue
        vertices = np.unique(source[sids]); origin = u[vertices].min(axis=0)
        extent = float(np.ptp(u[vertices], axis=0).max())
        if extent == 0:
            _refuse('SOURCE_UV_DEGENERATE', chart=chart)
        st = (u[source[sids]]-origin)/extent
        det = _det(st)
        err = 16*_EPS*np.linalg.norm(st[:, 1]-st[:, 0], axis=1)*np.linalg.norm(st[:, 2]-st[:, 0], axis=1)
        bad = np.flatnonzero(np.abs(det) <= err)
        if len(bad):
            _refuse('SOURCE_UV_DEGENERATE', chart=chart, faces=sids[bad[:8]].tolist(), count=len(bad))
        sign = np.sign(det[0])
        if np.any(np.sign(det) != sign):
            _refuse('SOURCE_UV_ORIENTATION', chart=chart, reason='mixed signs in original render chart')
        if not len(newids):
            continue
        # Clip polygons always use CCW triangles; mapping retains original order.
        clips = st if sign > 0 else st[:, [0, 2, 1]]
        bins = _Bins(st); source_areas = np.abs(det)*.5
        for oid in newids:
            ct = (u[output[oid]]-origin)/extent
            cd = _cross2(ct[1]-ct[0], ct[2]-ct[0]); ca = abs(cd)*.5
            ce = 16*_EPS*np.linalg.norm(ct[1]-ct[0])*np.linalg.norm(ct[2]-ct[0])
            if abs(cd) <= ce:
                _refuse('OUTPUT_UV_DEGENERATE', output_face=int(oid))
            if np.sign(cd) != sign:
                _refuse('OUTPUT_UV_ORIENTATION', output_face=int(oid), chart=chart)
            ids = bins.query(ct)
            if len(ids) > _MAX_HITS:
                _refuse('COMPLEXITY', output_face=int(oid), candidate_source_faces=len(ids), limit=_MAX_HITS)
            pieces = []; areas = []; exact_polygons = {}
            for local in ids:
                if _opposite_shared_edge(output[oid], source[sids[local]]):
                    continue
                poly = _clip(ct, clips[local]); area = _area(poly)
                uncertainty = 128*_EPS*min(ca, float(source_areas[local]))
                if area <= uncertainty:
                    raw_ct = u[output[oid]]; raw_st = u[source[sids[local]]]
                    if area == 0 and not _positive_overlap(raw_ct, raw_st):
                        continue
                    report['exact_contact_fallbacks'] += 1
                    exact_area, exact_poly = _exact_overlap(raw_ct, raw_st)
                    if exact_area == 0:
                        continue
                    if area == 0:
                        report['zero_float_area_positive_patches'] += 1
                    exact_polygons[int(local)] = exact_poly
                    report['exact_positive_overlap_patches'] += 1
                    area = float(exact_area / Fraction(extent)**2)
                    poly = [(float((q[0]-Fraction(float(origin[0])))/Fraction(extent)),
                             float((q[1]-Fraction(float(origin[1])))/Fraction(extent))) for q in exact_poly]
                    if area == 0:
                        _refuse('NUMERIC_AMBIGUITY', output_face=int(oid), source_face=int(sids[local]), reason='positive exact UV area underflows float64')
                pieces.append((int(local), poly)); areas.append(area)
            # Explicit local overlap check prevents sum(area) hiding overlap/gap cancellation.
            pair_count = 0
            pair_pieces = pieces if planar is None else []
            # Source boxes are conservative even when a real exact clipped
            # sliver collapses to a line upon conversion back to float64.
            piece_lo = np.asarray([bins.lo[k] for k,_ in pair_pieces])
            piece_hi = np.asarray([bins.hi[k] for k,_ in pair_pieces])
            for j, (local, poly) in enumerate(pair_pieces):
                overlap_boxes = np.flatnonzero(np.all(np.minimum(piece_hi[j], piece_hi[:j]) >
                                                       np.maximum(piece_lo[j], piece_lo[:j]), axis=1))
                for index in overlap_boxes:
                    other, _ = pair_pieces[index]
                    if _opposite_shared_edge(source[sids[local]], source[sids[other]]):
                        continue
                    pair_count += 1
                    if pair_count > _MAX_PAIR_CHECKS:
                        _refuse('COMPLEXITY', output_face=int(oid), overlap_pair_limit=_MAX_PAIR_CHECKS)
                    overlap = _area(_clip(poly, clips[other]))
                    uncertainty = 128*_EPS*min(ca, float(source_areas[local]), float(source_areas[other]))
                    if overlap <= uncertainty:
                        report['exact_contact_fallbacks'] += 1
                        exact_area, _ = _exact_overlap(u[output[oid]], u[source[sids[local]]], u[source[sids[other]]])
                        if exact_area == 0:
                            continue
                        overlap = float(exact_area / Fraction(extent)**2)
                    _refuse('SOURCE_UV_OVERLAP', output_face=int(oid), source_faces=[int(sids[local]), int(sids[other])], overlap_area=overlap)
            report['source_overlap_pair_checks'] += pair_count
            covered = math.fsum(areas)
            tolerance = ca*_COVERAGE_REL + 128*_EPS*(ca+math.fsum(float(source_areas[k]) for k,_ in pieces))
            error = abs(covered-ca)
            if error > tolerance:
                _refuse('UV_COVERAGE', output_face=int(oid), chart=chart, candidate_area=ca,
                        covered_area=covered, tolerance=tolerance, source_faces=[int(sids[k]) for k,_ in pieces[:8]])
            report['max_coverage_relative_error'] = max(report['max_coverage_relative_error'], error/ca)
            for local, poly in pieces:
                sid = int(sids[local]); dot = float(np.dot(og[oid], sg[sid]))
                if dot <= 128*_EPS:
                    _refuse('GEOMETRIC_ORIENTATION', output_face=int(oid), source_face=sid, dot=dot)
                if local in exact_polygons:
                    op = _exact_map(exact_polygons[local],u[output[oid]],p[output[oid]])
                    sp = _exact_map(exact_polygons[local],u[source[sid]],p[source[sid]])
                    delta = np.asarray([[float(a-b) for a,b in zip(x,y)] for x,y in zip(op,sp)])
                else:
                    delta = _map(poly, ct, p[output[oid]])-_map(poly, st[local], p[source[sid]])
                distances = np.linalg.norm(delta, axis=1)
                distance = float(distances.max())
                if not np.isfinite(distance) or distance > limit + 128*_EPS*span:
                    _refuse('SURFACE_DISTANCE', output_face=int(oid), source_face=sid,
                            distance=distance if np.isfinite(distance) else 'nonfinite', limit=limit)
                report['max_distance'] = max(report['max_distance'], distance)
                previous_dot = report['min_geometric_normal_dot']
                report['min_geometric_normal_dot'] = dot if previous_dot is None else min(previous_dot, dot)
            report['overlap_patches_checked'] += len(pieces)
            report['new_faces_checked'] += 1
    return report
