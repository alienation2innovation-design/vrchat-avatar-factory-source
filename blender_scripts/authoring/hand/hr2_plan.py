"""Region-aware weight repair RULES (no Blender).

The gate's rule ("a vertex owned by a digit may not carry >= 0.05 of another
digit") cannot tell a finger vertex that LEAKS from a web vertex that is
legitimately SHARED between the two fingers it joins, so a repair written
against the gate either tears the web (delete everything) or hides it
(re-declare the vertex palm-owned). These rules are written against the
INDEPENDENT regions instead:

  FINGER:<S>:<D>    only digit D (and the palm bone, and the arm) may drive
                    it: every OTHER digit's bone is removed.
  WEB:<S>:<A>+<B>   only A, B and the palm may drive it: every digit outside
                    the pair is removed; the A/B sharing is KEPT.
  PALM:<S>          (mode "palm" only) finger bones that drag the palm are
                    scaled by `palm_keep`, the removed mass going to the
                    palm bone -- no dominance is CHOSEN, whatever falls out
                    of the scaling is what it is.

Removed weight is handled by renormalising the survivors so the raw total
is unchanged, exactly as `cross_digit_plan.apply_vertex` does, so no vertex
gains or loses total influence. The rule for a vertex returns the complete
new weight row, or None when the vertex is already compliant.
"""
from __future__ import annotations

from blender_scripts.authoring.hand.hr2_score import (
    DIGITS, FLOOR, digit_of_bone)


def _normalise_to(row, total):
    s = sum(row.values())
    if s <= 0:
        return row
    return {b: w * total / s for b, w in row.items()}


#: How much of a foreign digit's weight survives on a FINGER vertex, by its
#: edge-hop distance from the finger's region boundary. Hop 1 is the boundary
#: itself (the web/palm transition is allowed to blend across it); the
#: influence then fades out over two rings instead of stepping to zero.
FADE = {1: 1.0, 2: 0.2}


def plan_vertex(raw, label, palm_bone, mode="leak", palm_keep=0.5,
                floor=FLOOR, hop=None, to_palm=False):
    """`raw`: {bone: raw weight}. Returns (new_row, note) or None.
    `hop` (FINGER only): edge hops to the region boundary; None means
    "treat as interior" (remove outright)."""
    kind, side = label.split(":")[0], label.split(":")[1]
    total = sum(raw.values())
    if total <= 0:
        return None
    if kind == "FINGER":
        allowed = {label.split(":")[2]}
    elif kind == "WEB":
        allowed = set(label.split(":")[2].split("+"))
    else:
        allowed = None
    if allowed is not None:
        drop = []
        for bone, w in raw.items():
            key = digit_of_bone(bone)
            if key is None or key[0] != side or key[1] in allowed:
                continue
            drop.append(bone)
        if not drop:
            return None
        factor = 0.0
        if kind == "FINGER" and hop is not None:
            factor = FADE.get(int(hop), 0.0)
        if factor >= 1.0:
            return None
        kept = {b: (w * factor if b in drop else w) for b, w in raw.items()}
        if not any(w > 0 for b, w in kept.items() if b not in drop):
            raise ValueError("a vertex carrying only foreign digits")
        if to_palm:
            # the removed foreign influence goes to the PALM bone, not onto
            # the survivors: the vertex keeps its own digit's weights
            moved = sum(raw[b] - kept[b] for b in drop)
            kept[palm_bone] = kept.get(palm_bone, 0.0) + moved
            kept = {b: w for b, w in kept.items() if w > 0}
            return kept, {"drop": sorted(drop), "factor": factor,
                          "to_palm": round(moved, 5)}
        kept = {b: w for b, w in kept.items() if w > 0}
        return _normalise_to(kept, total), {"drop": sorted(drop),
                                            "factor": factor}
    if mode != "palm":
        return None
    # PALM: damp non-thumb finger bones, credit the palm bone
    fingers = [b for b in raw
               if (k := digit_of_bone(b)) and k[0] == side
               and k[1] != "Thumb"]
    mass = sum(raw[b] for b in fingers)
    if mass / total < floor:
        return None
    new = dict(raw)
    moved = 0.0
    for b in fingers:
        moved += raw[b] * (1.0 - palm_keep)
        new[b] = raw[b] * palm_keep
    new[palm_bone] = new.get(palm_bone, 0.0) + moved
    return new, {"scaled": sorted(fingers), "to_palm": round(moved, 5)}


def plan_web_palm(raw, label, palm_bone, margin=1.05):
    """Variant "webpalm": inside an independently labelled WEB the shared
    pair weight stays, and the palm bone is raised just enough to be the
    dominant bone. Only ever applied to WEB vertices; the report says so."""
    kind, side = label.split(":")[0], label.split(":")[1]
    if kind != "WEB":
        return None
    total = sum(raw.values())
    hand = raw.get(palm_bone, 0.0)
    biggest = max((w for b, w in raw.items() if b != palm_bone), default=0)
    if hand > biggest or biggest <= 0:
        return None
    rest = total - hand
    t = margin * biggest * total / (rest + margin * biggest)
    scale = (total - t) / rest
    new = {b: w * scale for b, w in raw.items() if b != palm_bone}
    new[palm_bone] = t
    return new, {"to_palm": round(t - hand, 5)}
