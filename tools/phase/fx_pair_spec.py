"""FX spec for a PAIR-driven piece (a banner over two thighs): the piece's keys become samples of a 2D blend tree over two joints' contact parameters (unity/review/AFCapture/AFFx.cs, `pairs`).  Avatar-agnostic: every
name is an argument.

    python -m tools.phase.fx_pair_spec <spec.json>
spec = {fx_in (an FX spec json), fx_out, param_x, param_y, renderer, gate_param (the piece's own toggle parameter), samples: [{ax, ay, key}]  (ax/ay = the joint angles in degrees, 0 = rest; key = the piece key that is fully on there)}

WHY.  The controller drives one-joint layers; a corrective that depends on BOTH hips (a banner lying over two thighs) cannot be a sum of left and right keys: a key built for the symmetric pose is arbitrary for one raised leg.
The pair layer interpolates between measured poses in both joints.  Measured on the exact candidate (Unity Editor, original renderers): with one leg raised the share of the banner behind the trousers went 20% -> 1% (seated),
14% -> 2.5% (crouched) and 27.6% -> 19% (straight leg), the symmetric poses unchanged."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path


def build(fx: dict, *, param_x: str, param_y: str, renderer: str, samples: list, gate_param: str | None = None, strip_also_from_joints: bool = True) -> dict:
    """a copy of `fx` with the pair layer added, the piece keys gated by `gate_param`, and (default) the one-joint `also` rows of those keys removed"""
    out = copy.deepcopy(fx)
    keys = [s["key"] for s in samples if s.get("key")]
    if len(set(keys)) != len(keys):
        raise ValueError("a key is the sample of one pose only")
    if not any(s["ax"] == 0 and s["ay"] == 0 for s in samples):
        samples = [{"ax": 0, "ay": 0, "key": None}] + list(samples)
    params = {j["param"] for j in out["joints"]}
    for p in (param_x, param_y):
        if p not in params:
            raise ValueError("the pair layer needs the contact parameter %s, which no joint layer calibrates" % p)
    if strip_also_from_joints:
        for j in out["joints"]:
            for k in j["keys"]:
                if k.get("also"):
                    k["also"] = [a for a in k["also"] if a not in keys] or None
                    if k["also"] is None:
                        k.pop("also")
    out["pairs"] = list(out.get("pairs") or []) + [{"param_x": param_x, "param_y": param_y, "renderer": renderer,
                                                      "samples": [{"ax": int(s["ax"]), "ay": int(s["ay"]), "shape": s.get("key") or ""} for s in samples]}]   # JsonUtility has no null string: the rest sample is ""
    if gate_param:
        gates = [g for g in (out.get("extra_gates") or []) if g["param"] != gate_param]
        old = next((g["shapes"] for g in (out.get("extra_gates") or []) if g["param"] == gate_param), [])
        out["extra_gates"] = gates + [{"param": gate_param, "shapes": sorted(set(old) | set(keys))}]
    return out


def run(spec: dict) -> dict:
    fx = json.loads(Path(spec["fx_in"]).read_text(encoding="utf-8"))
    out = build(fx, param_x=spec["param_x"], param_y=spec["param_y"], renderer=spec["renderer"], samples=spec["samples"], gate_param=spec.get("gate_param"))
    Path(spec["fx_out"]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
