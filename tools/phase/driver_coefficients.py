"""Per-pose controller weights for corrective shape keys, computed from the controller's OWN calibration and validated against what the Editor actually drove — the coefficients a new (`also`) key is planned and verified with.

    hat(children, x)                 -> {shape: weight01} 1D blend-tree evaluation at parameter value x (children = [(threshold, {shape: value01}), ...], thresholds strictly increasing)
    thresholds_from_fx_txt(path)     -> {param: {angle: proximity}} from the FX build report's measured-proximity lines
    predict(fx_spec, fx_txt, rest_defaults, proximities, also={host_shape: [new_shapes]}) -> {param: {shape: weight01}} for one pose's measured proximities
    validate(predicted, observed, tol=0.03) -> list of (shape, predicted, observed) disagreements (observed = parse of driven_weights_over_0_5)

An `also` shape rides its host key's child, so its weight equals the host's.  Pure functions of records; no Unity, no Blender."""
from __future__ import annotations

import json
import re
from pathlib import Path


def hat(children, x):
    """Unity 1D blend tree: full weight on a child at its own threshold, linear cross-fade between adjacent thresholds, clamped at the ends."""
    ch = sorted(children, key=lambda c: c[0])
    ts = [c[0] for c in ch]
    if len(ch) == 1 or x <= ts[0]:
        w = {0: 1.0}
    elif x >= ts[-1]:
        w = {len(ch) - 1: 1.0}
    else:
        w = {}
        for i in range(len(ts) - 1):
            if ts[i] <= x <= ts[i + 1]:
                t = (x - ts[i]) / (ts[i + 1] - ts[i])
                w = {i: 1.0 - t, i + 1: t}
                break
    out = {}
    for i, f in w.items():
        for shape, v in ch[i][1].items():
            out[shape] = out.get(shape, 0.0) + f * v
    return out


def thresholds_from_fx_txt(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*(AFC_\w+) angle (\d+(?:\.\d+)?) measured .* proximity ([0-9.]+)", line)
        if m:
            out.setdefault(m.group(1), {})[int(float(m.group(2)))] = float(m.group(3))
    return out


def predict(fx_spec, fx_txt_path, rest_defaults, proximities, also=None):
    """fx_spec: the parsed fx-spec.json; rest_defaults: {param: rest proximity} (the controller's parameter defaults); proximities: {param: value} for ONE pose (garment.json driven_proximity); also: {host shape: [new shapes]}."""
    thr = thresholds_from_fx_txt(fx_txt_path)
    also = also or {}
    out = {}
    for j in fx_spec.get("joints") or []:
        param = j["param"]
        if param not in proximities:
            continue
        children = [(float(rest_defaults[param]), {})]
        for k in j.get("keys") or []:
            shapes = {k["shape"]: 1.0}
            for al in (k.get("also") or []) + also.get(k["shape"], []):
                shapes[al] = 1.0
            children.append((thr[param][int(k["angle"])], shapes))
        out[param] = hat(children, float(proximities[param]))
    return out


def validate(predicted, observed, tol=0.03):
    """predicted: {param: {shape: w01}} flattened against observed {shape: w01}; a shape under 0.005 on both sides is agreement (the Editor reports only weights over half a percent)."""
    bad = []
    flat = {}
    for shapes in predicted.values():
        for s, w in shapes.items():
            flat[s] = flat.get(s, 0.0) + w
    for s in sorted(set(flat) | set(observed)):
        p, o = flat.get(s, 0.0), observed.get(s, 0.0)
        if p < 0.005 and o < 0.005:
            continue
        if abs(p - o) > tol:
            bad.append((s, round(p, 4), round(o, 4)))
    return bad


def proximities_of(garment_json, pose):
    gj = garment_json if isinstance(garment_json, dict) else json.loads(Path(garment_json).read_text(encoding="utf-8"))
    row = next(p for p in gj["poses"] if p["pose"] == pose)
    out = {}
    for m in re.finditer(r"(AFC_\w+)=([0-9.]+)", row.get("driven_proximity") or ""):
        out[m.group(1)] = float(m.group(2))
    return out
