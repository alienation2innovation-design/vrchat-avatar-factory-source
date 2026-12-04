"""Select verified complete UV charts or retain their immutable source faces.

Evaluation only: no optimizer, files, source edits, visual approval or budget
acceptance. Charts are original render-VERTEX components. Exact oriented source
multisets are retained, not recertified as new UV embeddings. Source geometric
degenerates, duplicates and overused exact-position edges refuse unconditionally;
open boundaries are allowed, matching the typed simplifier's geometric guard.

Local checks compact each chart and rescale the distance ratio to preserve the
GLOBAL source-used-position span bound. New geometric conflicts in the rejoined
mesh restore every implicated changed chart, monotonically, without a solver
retry. Final whole-mesh planar/surface verification is mandatory before return.

verify_selection recomputes decisions and all checks from numeric inputs, never
trusting report choices. It shares the same deterministic predicates; it is not
a separately authored geometric oracle. Caller must separately bind source and
proposal GLB bytes, solver receipts, frozen-face constraints, and attribute bytes.
No self-intersection, vertex-link, shading or runtime claims are made here.
"""
from __future__ import annotations

import hashlib
import json
from numbers import Real

import numpy as np

from factory.dcc.model import DccContractError
from factory.dcc.uv_surface import validate_surface


def _refuse(code, **details):
    raise DccContractError(code + ': ' + json.dumps(details, sort_keys=True, allow_nan=False))


def _faces(value, n, name):
    try:
        a = np.asarray(value)
    except (ValueError, TypeError):
        _refuse('INPUT', field=name, reason='integer triangle array required')
    if (a.dtype.kind not in 'iu' or a.ndim not in (1, 2) or not a.size or a.size % 3
            or (a.ndim == 2 and a.shape[1] != 3)):
        _refuse('INPUT', field=name, reason='nonempty integer triangles required')
    if np.any(a < 0) or np.any(a >= n):
        _refuse('INPUT', field=name, reason='vertex index out of range')
    return np.ascontiguousarray(a, dtype=np.int64).reshape(-1, 3)


def _inputs(source, proposal, positions, uv, ratio):
    if (isinstance(ratio, (bool, np.bool_)) or not isinstance(ratio, Real)
            or not np.isfinite(ratio) or ratio < 0):
        _refuse('INPUT', field='max_distance_ratio', reason='finite nonnegative real required')
    try:
        p, u = np.asarray(positions), np.asarray(uv)
        if p.dtype.kind not in 'iuf' or u.dtype.kind not in 'iuf':
            _refuse('INPUT', reason='real POSITION and UV arrays required')
        p, u = p.astype(np.float64, copy=False), u.astype(np.float64, copy=False)
    except (TypeError, ValueError):
        _refuse('INPUT', reason='numeric POSITION and UV arrays required')
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or u.shape != (len(p), 2):
        _refuse('INPUT', reason='POSITION(N,3), UV(N,2) required')
    if not np.isfinite(p).all() or not np.isfinite(u).all():
        _refuse('INPUT', reason='finite attributes required')
    s, q = _faces(source, len(p), 'source'), _faces(proposal, len(p), 'proposal')
    span = float(np.ptp(p[np.unique(s)], axis=0).max())
    if span <= 0 or not np.isfinite(span) or not np.isfinite(span*ratio):
        _refuse('INPUT', reason='positive finite source span and finite bound required')
    return s, q, p, u, span


def _labels(faces, n):
    # Derived from source connectivity, not solver reports or coordinate welds.
    parent = np.arange(n, dtype=np.int64)
    while True:
        roots = parent[faces]
        proposed = parent.copy()
        np.minimum.at(proposed, roots.ravel(), np.repeat(roots.min(axis=1), 3))
        while not np.array_equal(proposed[proposed], proposed):
            proposed = proposed[proposed]
        if np.array_equal(parent, proposed):
            break
        parent = proposed
    used = np.zeros(n, dtype=bool); used[faces.ravel()] = True
    parent[~used] = -1
    return parent


def _groups(face_labels):
    order = np.argsort(face_labels, kind='stable')
    cuts = np.flatnonzero(np.diff(face_labels[order])) + 1
    return {int(face_labels[g[0]]): g for g in np.split(order, cuts)}


def _oriented(faces):
    start = faces.argmin(axis=1)
    a = faces[np.arange(len(faces))[:, None], (start[:, None]+np.arange(3)) % 3]
    return a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))]


def _same(a, b):
    return len(a) == len(b) and np.array_equal(_oriented(a), _oriented(b))


def _hash(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype='<i8' if a.dtype.kind in 'iu' else '<f8').tobytes()).hexdigest()


def _topology(faces, positions, weld):
    """Full offending row set for selection; no truncated diagnostic controls it."""
    f = weld[faces]
    _, inverse, counts = np.unique(np.sort(f, axis=1), axis=0, return_inverse=True, return_counts=True)
    duplicate_rows = np.flatnonzero(counts[inverse] > 1)
    p = positions[faces]
    cross = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    bad = np.flatnonzero(~np.any(cross != 0, axis=1))
    if not np.isfinite(cross).all():
        _refuse('NUMERIC_GEOMETRY', reason='nonfinite geometric cross product')
    edges = np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1)
    unique, edge_inverse, edge_counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    overused_rows = np.flatnonzero(edge_counts[edge_inverse] > 2) % len(f)
    rows = np.unique(np.concatenate((duplicate_rows, bad, overused_rows)))
    report = dict(geometric_edges=len(unique), boundary_edges=int(np.sum(edge_counts == 1)),
                  overused_edges=int(np.sum(edge_counts > 2)),
                  duplicate_face_pairs=int(np.sum(counts*(counts-1)//2)), degenerate_faces=len(bad))
    return report, rows


def _surface_summary(report):
    keys = ('status', 'new_faces_checked', 'exact_source_faces', 'max_distance',
            'distance_limit', 'min_geometric_normal_dot', 'overlap_patches_checked')
    return {k: report[k] for k in keys}


def _evaluate(source, proposal, positions, uv, max_distance_ratio):
    s, q, p, u, span = _inputs(source, proposal, positions, uv, max_distance_ratio)
    _, weld = np.unique(p, axis=0, return_inverse=True)
    source_geometry, bad = _topology(s, p, weld)
    if len(bad):
        _refuse('SOURCE_GEOMETRY', counts=source_geometry, faces=bad[:16].tolist())
    labels = _labels(s, len(p))
    qlabels = labels[q]
    invalid = np.flatnonzero((qlabels[:, 0] < 0) | np.any(qlabels != qlabels[:, :1], axis=1))
    if len(invalid):
        _refuse('PROPOSAL_CHART', reason='unknown or mixed original chart', faces=invalid[:16].tolist())
    sg, qg = _groups(labels[s[:, 0]]), _groups(qlabels[:, 0])
    if set(sg) != set(qg):
        _refuse('PROPOSAL_CHART', reason='omitted original charts', charts=sorted(set(sg)-set(qg)))
    choices = {}; rows = {}; active = set()
    for chart, sids in sg.items():
        sf, qf = s[sids], q[qg[chart]]
        row = dict(chart=chart, source_faces=len(sf), proposal_faces=len(qf),
                   source_indices_sha256=_hash(sf), proposal_indices_sha256=_hash(qf))
        if _same(sf, qf):
            choices[chart] = qf
            row.update(status='SOURCE_RETAINED', reason={'code': 'SOURCE_UNCHANGED_NOT_REVALIDATED'}, surface=None)
        else:
            vertices = np.unique(sf)
            local_p, local_u = p[vertices], u[vertices]
            local_s, local_q = np.searchsorted(vertices, sf), np.searchsorted(vertices, qf)
            local_span = float(np.ptp(local_p, axis=0).max())
            local_ratio = float(max_distance_ratio)*span/local_span
            try:
                proof = validate_surface(local_s, local_q, local_p, local_u,
                                         max_distance_ratio=local_ratio, verify_planar=True)
            except DccContractError as error:
                choices[chart] = sf
                row.update(status='SOURCE_RETAINED', reason={'code': 'CHART_VALIDATION_REFUSED',
                           'diagnostic': str(error)}, surface=None)
            else:
                choices[chart] = qf; active.add(chart)
                row.update(status='PROPOSAL_VERIFIED', reason={'code': 'LOCAL_SURFACE_VERIFIED'},
                           surface=_surface_summary(proof))
        rows[chart] = row
    rounds = []
    while True:
        joined = np.concatenate(list(choices.values()))
        face_charts = np.concatenate([np.full(len(f), chart, dtype=np.int64) for chart, f in choices.items()])
        geometry, bad = _topology(joined, p, weld)
        if not len(bad):
            break
        implicated = set(int(c) for c in np.unique(face_charts[bad]))
        restore = sorted(implicated & active)
        if not restore:
            _refuse('RESTORATION_STALLED', counts=geometry, implicated_charts=sorted(implicated))
        rounds.append(dict(round=len(rounds)+1, counts=geometry, implicated_charts=sorted(implicated),
                           restored_charts=restore))
        for chart in restore:
            choices[chart] = s[sg[chart]]; active.remove(chart)
            rows[chart].update(status='SOURCE_RETAINED', reason={'code': 'GLOBAL_GEOMETRY_CONFLICT',
                              'round': len(rounds)}, surface=None)
    # Final full rejoined validation catches errors beyond any individual chart.
    final = validate_surface(s, joined, p, u, max_distance_ratio=max_distance_ratio, verify_planar=True)
    for chart, row in rows.items():
        row['selected_faces'] = len(choices[chart]); row['selected_indices_sha256'] = _hash(choices[chart])
    report = dict(schema='af-uv-chart-selection/1', status='SOURCE_RELATIVE_SELECTION_CHECKED',
                  acceptance_gate=False, source_faces=len(s), proposal_faces=len(q), output_faces=len(joined),
                  source_charts=len(sg), proposal_verified_charts=len(active),
                  source_retained_charts=len(sg)-len(active), source_max_axis_span=span,
                  max_distance_ratio=float(max_distance_ratio), distance_limit=span*float(max_distance_ratio),
                  array_sha256={name: _hash(a) for name, a in [('source_indices', s), ('proposal_indices', q),
                      ('selected_indices', joined), ('positions', p), ('uv', u)]},
                  charts=list(rows.values()), restoration_rounds=rounds,
                  source_geometry=source_geometry, final_geometry=geometry, final_surface=final,
                  limitations=['No triangle-budget acceptance or visual/runtime approval',
                    'No self-intersection, bow-tie vertex, global winding or shader evaluation',
                    'Source-retained UV charts preserve evidence; they are not recertified',
                    'Caller binds GLB bytes, immutable attributes, proposal provenance and frozen faces'])
    return joined, report


def select(source_indices, proposal_indices, positions, uv, max_distance_ratio=.001):
    """Return (immutable int64 triangles, JSON report), after final verification."""
    faces, report = _evaluate(source_indices, proposal_indices, positions, uv, max_distance_ratio)
    # Bytes backing prevents callers from simply re-enabling NumPy WRITEABLE.
    return np.frombuffer(faces.astype('<i8').tobytes(), dtype='<i8').reshape(-1, 3), report


def verify_selection(source_indices, proposal_indices, positions, uv, selected_indices,
                     report, max_distance_ratio=.001):
    """Reconstruct choices from original arrays; report fields cannot grant a pass."""
    expected, measured = _evaluate(source_indices, proposal_indices, positions, uv, max_distance_ratio)
    selected = _faces(selected_indices, len(positions), 'selected')
    if not np.array_equal(expected, selected):
        _refuse('SELECTION_MISMATCH', reason='selected indices differ from rederived exact choices')
    try:
        recorded = json.dumps(report, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError):
        _refuse('REPORT_MISMATCH', reason='finite JSON report required')
    if recorded != json.dumps(measured, sort_keys=True, allow_nan=False):
        _refuse('REPORT_MISMATCH', reason='report differs from recomputed selection evidence')
    return dict(schema='af-uv-chart-selection-verification/1', status='SELECTION_VERIFIED',
                acceptance_gate=False, array_sha256=measured['array_sha256'],
                output_faces=len(selected), final_geometry=measured['final_geometry'],
                final_surface=measured['final_surface'])
