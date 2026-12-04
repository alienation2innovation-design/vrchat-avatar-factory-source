"""Evaluation-only, source-relative UV domain coverage of complete charts.

Strict triangle orientation + cancellation of every interior directed edge +
one simple boundary give covering multiplicity one almost everywhere by winding
additivity. This is NOT a 3D manifold, all-points injectivity or visual verdict.
Unchanged charts are preserved source evidence, not newly certified embeddings.
Charts here mean original render-VERTEX connected components. Pinched components
that would split into multiple edge-connected disks are conservatively refused
if changed; the solver and its other verifier use that same partition.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import numpy as np

from factory.dcc.model import DccContractError


def _need(condition, reason):
    if not condition:
        raise DccContractError('UV planar coverage refused: ' + reason)


def _orient(a, b, c):
    """Broadcast orientation with exact fallback near cancellation."""
    a, b, c = np.broadcast_arrays(a, b, c)
    left = (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
    right = (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    det = left - right
    signs = np.sign(det).astype(np.int8).reshape(-1)
    uncertain = np.flatnonzero((np.abs(det) <= 8 * np.finfo(float).eps *
                               (np.abs(left) + np.abs(right))).reshape(-1))
    af, bf, cf = (v.reshape(-1, 2) for v in (a, b, c))
    for row in uncertain:
        x, y, z = [[Fraction(float(t)) for t in v[row]] for v in (af, bf, cf)]
        value = (y[0] - x[0]) * (z[1] - x[1]) - (y[1] - x[1]) * (z[0] - x[0])
        signs[row] = (value > 0) - (value < 0)
    return signs.reshape(det.shape)


def _simple_boundary(points):
    """No self-crossing, nonadjacent touch or adjacent collinear overlap."""
    _need(len(points) >= 3 and len(np.unique(points, axis=0)) == len(points),
          'boundary repeats a UV point')
    ends = np.roll(points, -1, axis=0)
    prev = np.roll(points, 1, axis=0)
    turn = _orient(prev, points, ends)
    dot = np.sum((points - prev) * (ends - points), axis=1)
    _need(not np.any((turn == 0) & (dot <= 0)), 'adjacent boundary overlap')
    low, high = np.minimum(points, ends), np.maximum(points, ends)
    ids = np.arange(len(points))
    for i in range(len(points)):
        # AABB filter is inclusive: even a zero-area nonadjacent touch refuses.
        candidates = ids[(ids > i + 1) & np.all(high >= low[i], axis=1) &
                         np.all(low <= high[i], axis=1)]
        if i == 0:
            candidates = candidates[candidates != len(points) - 1]
        if not len(candidates):
            continue
        c, d = points[candidates], ends[candidates]
        ab_c, ab_d = _orient(points[i], ends[i], c), _orient(points[i], ends[i], d)
        cd_a, cd_b = _orient(c, d, points[i]), _orient(c, d, ends[i])
        _need(not np.any((ab_c * ab_d <= 0) & (cd_a * cd_b <= 0)),
              'boundary self-crossing or nonadjacent touch')


def _labels(faces, vertex_count):
    parents = list(range(vertex_count))

    def find(value):
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    for a, b, c in faces.tolist():
        a, b, c = find(a), find(b), find(c)
        smallest = min(a, b, c)
        parents[a] = parents[b] = parents[c] = smallest
    used = np.unique(faces)
    labels = np.full(vertex_count, -1, dtype=np.int64)
    labels[used] = [find(int(v)) for v in used]
    return labels


def _ordered_faces(faces):
    minimum = np.argmin(faces, axis=1)
    oriented = np.take_along_axis(faces, (minimum[:, None] + np.arange(3)) % 3, axis=1)
    return oriented[np.lexsort((oriented[:, 2], oriented[:, 1], oriented[:, 0]))]


def _chain(faces, uv, label):
    triangles = uv[faces]
    signs = _orient(triangles[:, 0], triangles[:, 1], triangles[:, 2])
    _need(np.all(signs == signs[0]) and signs[0] != 0,
          label + ': degenerate or inconsistent triangle orientation')
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    undirected, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0,
                                          return_inverse=True, return_counts=True)
    _need(np.all(counts <= 2), label + ': edge has more than two faces')
    balance = np.bincount(inverse, weights=np.where(edges[:, 0] < edges[:, 1], 1, -1),
                          minlength=len(counts))
    _need(np.all(balance[counts == 2] == 0), label + ': interior edge direction does not cancel')
    boundary = edges[counts[inverse] == 1]
    _need(len(np.unique(faces)) - len(undirected) + len(faces) == 1,
          label + ': Euler characteristic is not one')
    _need(len(boundary) >= 3, label + ': boundary missing')
    starts, start_counts = np.unique(boundary[:, 0], return_counts=True)
    ends, end_counts = np.unique(boundary[:, 1], return_counts=True)
    _need(np.array_equal(starts, ends) and np.all(start_counts == 1) and np.all(end_counts == 1),
          label + ': boundary branches or is not closed')
    next_vertex = dict(boundary.tolist())
    first, current, loop = int(starts[0]), int(starts[0]), []
    for _ in range(len(boundary)):
        loop.append(current)
        current = next_vertex[current]
        if current == first:
            break
    _need(current == first and len(loop) == len(boundary), label + ': multiple boundary loops')
    # Source and output use this same ordered boundary; source simplicity is
    # checked once by the caller after exact equality is established.
    return np.asarray(loop, dtype=np.int64), int(signs[0])


def validate_planar_charts(source_indices, output_indices, uv):
    """Verify changed UV chart interiors using source render identities.

    Float32 coordinates are consumed exactly; uncertain orientation signs use
    rational arithmetic. No tolerance weld, UV normalization or area threshold.
    Independent checks still need to measure 3D correspondence and distortion.
    """
    source, output = np.asarray(source_indices), np.asarray(output_indices)
    uv = np.asarray(uv, dtype=np.float64)
    _need(uv.ndim == 2 and uv.shape[1] == 2 and len(uv) and np.isfinite(uv).all() and
          np.all(np.abs(uv) <= np.finfo(np.float32).max) and
          np.array_equal(uv, uv.astype(np.float32).astype(np.float64)), 'exact finite float32 UV required')
    for faces in (source, output):
        _need(faces.ndim == 2 and faces.shape[1] == 3 and len(faces) and
              np.issubdtype(faces.dtype, np.integer) and np.all(faces >= 0) and np.all(faces < len(uv)),
              'integer triangle indices required')
    labels = _labels(source, len(uv))
    output_labels = labels[output]
    _need(np.all(output_labels >= 0) and np.all(output_labels == output_labels[:, :1]),
          'output triangle crosses original chart identities')
    source_labels = labels[source[:, 0]]
    chart_ids = np.unique(source_labels)
    _need(np.array_equal(chart_ids, np.unique(output_labels)), 'missing original chart')
    # Sort once, avoiding a full-million-face scan for every small source island.
    def groups(values):
        order = np.argsort(values, kind='stable')
        offsets = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1, len(order)]
        return {int(values[order[a]]): order[a:b] for a, b in zip(offsets[:-1], offsets[1:])}
    old_groups, new_groups = groups(source_labels), groups(output_labels[:, 0])
    rows, changed, unchanged = [], 0, 0
    for chart_id in chart_ids:
        before, after = source[old_groups[int(chart_id)]], output[new_groups[int(chart_id)]]
        row = {'chart': int(chart_id), 'source_triangles': len(before), 'output_triangles': len(after)}
        if len(before) == len(after) and np.array_equal(_ordered_faces(before), _ordered_faces(after)):
            row['status'] = 'SOURCE_UNCHANGED_NOT_REVALIDATED'
            unchanged += 1
        else:
            try:
                old_boundary, old_sign = _chain(before, uv, 'source')
                new_boundary, new_sign = _chain(after, uv, 'output')
                _need(old_sign == new_sign, 'source/output chart signs differ')
                _need(np.array_equal(old_boundary, new_boundary), 'complete directed boundary changed')
                _simple_boundary(uv[old_boundary])
            except DccContractError as error:
                error.diagnostic = {'schema': 'af-uv-planar-coverage/1', 'status': 'REFUSED',
                                    'acceptance_gate': False, **row, 'reason': str(error)}
                raise
            row.update(status='UV_INTERIORS_ONE_COVER', boundary_edges=len(old_boundary),
                       boundary_sha256=hashlib.sha256(old_boundary.astype('<u4').tobytes()).hexdigest())
            changed += 1
        rows.append(row)
    return {'schema': 'af-uv-planar-coverage/1', 'status': 'VERIFIED_CHANGED_CHART_DOMAINS',
            'acceptance_gate': False, 'changed_charts_verified': changed,
            'source_unchanged_charts': unchanged, 'charts': rows,
            'method': 'ORIENTED_CHAIN_CANCELLATION_SIMPLE_IDENTICAL_BOUNDARY_STRICT_FACE_SIGNS',
            'what_this_does_not_measure': '3D geometry, all-points injectivity, vertex-link manifoldness, '
                'UV-to-XYZ distortion, unchanged source defects, visual quality or runtime.'}
