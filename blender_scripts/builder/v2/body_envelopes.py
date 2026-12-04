"""LB-1B1 envelope-discovery instrument (pure math, no bpy).

Production envelopes are DISCOVERED, not guessed: for every field and
sign this module runs a measured amplitude ladder (fractions of the
frozen envelope bound), then beyond-envelope probes at 1.5x and 2.0x,
each through the complete pure-math gate set:

  geometry battery (mesh integrity, symmetry, flips, min-edge,
  protected rings, crotch, head-rigid, interface)
  + skeleton refit battery
  + weight regeneration + weight contract battery
  + commanded-vs-measured accuracy at the production bound

The first failing multiplier per direction is the recorded CLIFF; a
production envelope is only frozen when the 1.0x probe is fully green
(margin = the gap to the first observed cliff, or ">2.0x" when none
was observed). Beyond-envelope probes go through `_compose` with raw
magnitudes directly — the same guard-test instrument the face engine
uses; production `morph()` refuses them by validation.

Run host-side:
  python -c "import sys; sys.path.insert(0,'blender_scripts'); \
             from builder.v2 import body_envelopes; \
             body_envelopes.main('<out.json>')"
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from builder.v2 import base_data, body_audit, body_landmarks
from builder.v2 import body_morphology as bm

LADDER = (0.25, 0.5, 0.75, 1.0)
BEYOND = (1.5, 2.0)

# measured quantity checked at the production bound per field:
# (measurement path, expected change = envelope bound, tolerance)
ACCURACY = {
    "shoulder_width": ("torso", "shoulder_surface_width_m", 0.35),
    "ribcage_width": ("torso", "ribcage_width_m", 0.35),
    "waist_width": ("torso", "waist_width_m", 0.35),
    "hip_width": ("torso", "hip_width_m", 0.35),
    "torso_length": ("torso", "torso_length_m", 0.35),
    "upperarm_length": ("arms", "upperarm_length_m", 0.35),
    "forearm_length": ("arms", "forearm_length_m", 0.35),
    "thigh_length": ("legs", "thigh_length_m", 0.35),
    "shin_length": ("legs", "shin_length_m", 0.35),
}


def probe(base, landmarks_v1, body_doc, sym, ctx, field, sign, mult,
          with_weights=True) -> dict:
    """One ladder/beyond probe: raw magnitude = bound x mult."""
    full = {n: 0.0 for n in bm.PARAM_ORDER}
    full[field] = float(sign)
    raw = bm._raw_field_values(ctx, full)
    raw = {n: (raw[n] * mult if n == field else 0.0)
           for n in bm.PARAM_ORDER}
    verts = bm._compose(ctx, raw)
    body = dict(base)
    body["verts"] = verts
    battery = bm.safety_battery(base, body, landmarks_v1, body_doc,
                                sym, ctx, with_weights=with_weights,
                                with_measure=mult == 1.0)
    failed = [c["name"] for c in battery["checks"] if not c["ok"]]
    entry = {"mult": mult, "ok": battery["ok"], "failed": failed}
    if mult == 1.0 and field in ACCURACY and battery["measurements"]:
        group, key, tol = ACCURACY[field]
        env = bm.envelope_value(field, float(sign))
        rest_m = body_audit.measure(base, landmarks_v1)
        got = (battery["measurements"][group][key]
               - rest_m[group][key])
        entry["commanded_m"] = round(env, 6)
        entry["measured_m"] = round(got, 6)
        entry["accuracy_ok"] = abs(got - env) <= max(
            tol * abs(env), 0.004)
        if not entry["accuracy_ok"]:
            entry["ok"] = False
            entry["failed"] = failed + ["commanded_vs_measured"]
    return entry


def discover(with_weights=True) -> dict:
    base = base_data.load_base_body()
    landmarks_v1 = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    body_doc = body_landmarks.load_body_landmarks()
    ctx = bm.build_context(base, landmarks_v1, body_doc, sym)

    out = {"version": bm.BODY_MORPHOLOGY_VERSION,
           "instrument": "body-envelopes-1.0.0",
           "ladder": list(LADDER), "beyond": list(BEYOND),
           "fields": {}}
    for field in bm.PARAM_ORDER:
        (lo, hi), unit = bm._envelope_bounds(field)
        rec = {"envelope": [lo, hi], "unit": unit, "directions": {}}
        for sign, bound in ((-1.0, lo), (1.0, hi)):
            probes = []
            cliff = None
            for mult in LADDER + BEYOND:
                p = probe(base, landmarks_v1, body_doc, sym, ctx,
                          field, sign, mult,
                          with_weights=with_weights)
                probes.append(p)
                if not p["ok"] and cliff is None:
                    cliff = mult
            rec["directions"]["neg" if sign < 0 else "pos"] = {
                "bound": bound,
                "probes": probes,
                "first_cliff_mult": cliff,
                "production_green": all(
                    p["ok"] for p in probes if p["mult"] <= 1.0),
                "margin": (f"cliff at {cliff}x" if cliff is not None
                           else ">2.0x no cliff observed"),
            }
        out["fields"][field] = rec
    out["all_production_green"] = all(
        d["production_green"]
        for f in out["fields"].values()
        for d in f["directions"].values())
    return out


def main(out_path: str, with_weights=True) -> dict:
    result = discover(with_weights=with_weights)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, sort_keys=True),
                    encoding="utf-8")
    return result
