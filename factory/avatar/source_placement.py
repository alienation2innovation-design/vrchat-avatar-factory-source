"""Finite opt-in source-sole placement contract; never guesses an offset."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

EPS = 1e-5  # Metres; imported float32 vertex matching, not renderer bounds.


class PlacementError(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise PlacementError('source placement: ' + message)


def number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def vector(value):
    return isinstance(value, list) and len(value) == 3 and all(number(x) for x in value)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _object(pairs):
    out = {}
    for k, v in pairs:
        need(k not in out, 'duplicate JSON key ' + k)
        out[k] = v
    return out


def validate(manifest, repo_root):
    """Return the verified measurement, or None for unchanged legacy behavior.

    This verifies record/source identity and declared coordinates. Actual imported
    sole vertices, unpadded geometry minimum and the hierarchy move are checked
    by SourcePlacement.cs before assembly can succeed.
    """
    unity = manifest.get('unity') or {}
    if 'source_placement' not in unity:
        return None
    p = unity['source_placement']
    need(isinstance(p, dict) and set(p) == {'measurement', 'translation'}, 'exact placement fields required')
    pin = p['measurement']
    need(isinstance(pin, dict) and set(pin) == {'path', 'sha256'}, 'exact measurement pin required')
    need(isinstance(pin['path'], str) and pin['path'].strip()
         and isinstance(pin['sha256'], str) and re.fullmatch('[0-9a-f]{64}', pin['sha256']), 'invalid measurement pin')
    path = Path(repo_root) / pin['path']
    try:
        content = path.read_bytes()
        need(hashlib.sha256(content).hexdigest() == pin['sha256'], 'measurement hash mismatch')
        r = json.loads(content.decode('utf-8'), object_pairs_hook=_object)
    except (OSError, UnicodeError, ValueError) as exc:
        raise PlacementError('source placement: cannot verify measurement: ' + str(exc)) from exc
    need(isinstance(r, dict) and set(r) == {'schema', 'avatar_id', 'source_fbx_sha256',
         'coordinate_frame', 'method', 'sole_y', 'supports'}, 'exact sole measurement fields required')
    need(r['schema'] == 'af-source-sole-plane/1'
         and r['avatar_id'] == (manifest.get('avatar') or {}).get('id')
         and r['coordinate_frame'] == 'UNITY_IMPORTED_MODEL_LOCAL_METERS'
         and r['method'] == 'NEUTRAL_MESH_SOLE_VERTICES', 'unsupported/foreign sole measurement')
    need(number(r['sole_y']), 'finite sole_y required')
    need(vector(p['translation']) and p['translation'][0] == p['translation'][2] == 0
         and abs(p['translation'][1] + r['sole_y']) <= 1e-7, 'translation contradicts source sole plane')
    supports = r['supports']
    need(isinstance(supports, list) and len(supports) == 2, 'one measured support for each foot required')
    sides = []
    for s in supports:
        need(isinstance(s, dict) and set(s) == {'side', 'renderer', 'position'}, 'invalid support fields')
        need(s['side'] in ('Left', 'Right') and isinstance(s['renderer'], str)
             and s['renderer'] and '\\' not in s['renderer']
             and all(t not in ('', '.', '..') for t in s['renderer'].split('/'))
             and vector(s['position']), 'invalid support coordinates/renderer')
        sides.append(s['side'])
    need(set(sides) == {'Left', 'Right'}, 'duplicate/missing side support')
    need(supports[0]['position'] != supports[1]['position'], 'two sides cannot use the same support point')
    need(abs(min(s['position'][1] for s in supports) - r['sole_y']) <= EPS,
         'sole plane differs from measured supports')
    fbx = (manifest.get('source_assets') or {}).get('fbx')
    need(isinstance(fbx, str) and fbx, 'source FBX required')
    try:
        need(_sha(Path(repo_root) / fbx) == r['source_fbx_sha256'], 'source FBX hash mismatch')
    except OSError as exc:
        raise PlacementError('source placement: cannot read FBX: ' + str(exc)) from exc
    return r
