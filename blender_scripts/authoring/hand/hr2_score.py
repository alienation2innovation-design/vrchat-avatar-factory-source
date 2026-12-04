"""Weight scoring against the INDEPENDENT regions. Pure numpy, no Blender.

`score(export, regions)` answers, for one weight set, questions the
gate's dominant-bone classifier cannot be talked out of:

  * fixed_owner_cross: the gate's own measurement (a digit bone other than
    the owner's, weight >= FLOOR, same hand) taken over the FIXED vertex set
    and FIXED owners of the reference (base) export. Because neither the set
    nor the owners depend on the weights being scored, moving dominance to
    the palm cannot change what is looked at.
  * region rules, by independent region:
        FINGER:<S>:<D>   any OTHER digit bone >= FLOOR is leakage
        WEB:<S>:<A>+<B>  any digit bone outside {A, B} >= FLOOR is leakage
        PALM:<S>         a non-thumb finger bone that is the dominant
                         bone is "palm owned by a finger"; finger
                         mass >= FLOOR is reported as a distribution
"""
from __future__ import annotations

import json

import numpy as np

FLOOR = 0.05
FINGERS = ("Index", "Middle", "Ring", "Little")
DIGITS = ("Thumb",) + FINGERS
JOINTS = ("Proximal", "Intermediate", "Distal")


def load_export(npz_path, meta_path):
    d = np.load(npz_path)
    m = json.load(open(meta_path))
    return d, m


def weight_table(d, m):
    """{vertex: {group: normalised weight}}"""
    names = m["group_names"]
    raw = {}
    for v, g, w in zip(d["w_vertex"], d["w_group"], d["w_weight"]):
        raw.setdefault(int(v), {})[names[int(g)]] = float(w)
    out = {}
    for v, row in raw.items():
        total = sum(row.values())
        out[v] = {k: w / total for k, w in row.items()} if total > 0 else {}
    return out


def digit_of_bone(name):
    for side in ("Left", "Right"):
        if name.startswith(side):
            rest = name[len(side):]
            for digit in DIGITS:
                if rest.startswith(digit) and rest[len(digit):] in JOINTS:
                    return side, digit
    return None


def leak_of(row, side, allowed):
    """Summed weight, per bone at or above FLOOR, on same-side digit bones
    whose digit is not in `allowed`."""
    total = 0.0
    worst = None
    for bone, w in row.items():
        if w < FLOOR:
            continue
        key = digit_of_bone(bone)
        if key is None or key[0] != side or key[1] in allowed:
            continue
        total += w
        if worst is None or w > worst[1]:
            worst = (bone, w)
    return total, worst


def score(W, region, ref_owner, hop=None):
    """W: weight table. region: {vertex: label}. ref_owner: {vertex:
    (side, digit)} FROZEN from the reference export."""
    out = {"region_counts": {}, "finger_leak": {}, "web_leak": {},
           "palm": {}}
    # fixed-owner gate-style measurement
    worst, worst_v, n_bad = 0.0, None, 0
    for v, (side, digit) in ref_owner.items():
        total, _ = leak_of(W.get(v, {}), side, {digit})
        if total >= FLOOR:
            n_bad += 1
        if total > worst:
            worst, worst_v = total, v
    out["fixed_owner_cross"] = {"max": round(worst, 5), "vertex": worst_v,
                                "vertices_over_floor": n_bad,
                                "vertices_measured": len(ref_owner)}
    finger = {"n": 0, "leaking": 0, "max": 0.0, "sum": 0.0,
              "interior_leaking(hop>=2)": 0, "interior_max": 0.0}
    web = {"n": 0, "leaking": 0, "max": 0.0}
    palm = {"n": 0, "finger_dominant": 0, "finger_mass_ge_floor": 0,
            "finger_mass_ge_0.25": 0, "max_finger_mass": 0.0,
            "dominant_examples": []}
    for v, lab in region.items():
        row = W.get(v, {})
        kind, side = lab.split(":")[0], lab.split(":")[1]
        if kind == "FINGER":
            digit = lab.split(":")[2]
            leak, _ = leak_of(row, side, {digit})
            finger["n"] += 1
            finger["sum"] += leak
            if leak >= FLOOR:
                finger["leaking"] += 1
            finger["max"] = max(finger["max"], leak)
            if hop is not None and hop.get(v, 1) >= 2:
                finger["interior_max"] = max(finger["interior_max"], leak)
                if leak >= FLOOR:
                    finger["interior_leaking(hop>=2)"] += 1
        elif kind == "WEB":
            pair = lab.split(":")[2].split("+")
            leak, _ = leak_of(row, side, set(pair))
            web["n"] += 1
            if leak >= FLOOR:
                web["leaking"] += 1
            web["max"] = max(web["max"], leak)
        else:
            palm["n"] += 1
            mass = 0.0
            for bone, w in row.items():
                key = digit_of_bone(bone)
                if key and key[0] == side and key[1] != "Thumb":
                    mass += w
            palm["max_finger_mass"] = max(palm["max_finger_mass"], mass)
            if mass >= FLOOR:
                palm["finger_mass_ge_floor"] += 1
            if mass >= 0.25:
                palm["finger_mass_ge_0.25"] += 1
            if row:
                dom = max(row, key=row.get)
                key = digit_of_bone(dom)
                if key and key[0] == side and key[1] != "Thumb":
                    palm["finger_dominant"] += 1
                    if len(palm["dominant_examples"]) < 6:
                        palm["dominant_examples"].append(
                            [v, dom, round(row[dom], 3)])
    finger["max"] = round(finger["max"], 5)
    finger["interior_max"] = round(finger["interior_max"], 5)
    finger["sum"] = round(finger["sum"], 4)
    web["max"] = round(web["max"], 5)
    palm["max_finger_mass"] = round(palm["max_finger_mass"], 4)
    out["finger_leak"], out["web_leak"], out["palm"] = finger, web, palm
    out["gate_style_dominance"] = _dominance_gate(W, region)
    return out


def _dominance_gate(W, region):
    """The gate's own rule, for comparison: owner = dominant digit bone."""
    worst = 0.0
    for v, row in W.items():
        if not row:
            continue
        dom = max(row, key=row.get)
        key = digit_of_bone(dom)
        if key is None:
            continue
        total, _ = leak_of(row, key[0], {key[1]})
        worst = max(worst, total)
    return round(worst, 5)
