"""Leg samples with the per-sample twist record the validator now requires (zero-twist scope, review 2026-11-08).

Bones point along local (0, -1, 0); the Humanoid's zero-muscle reference is the identity.  `untwisted` turns a thigh/shin direction pair into a full sample whose bones are pure swings from that reference
(no roll about their own length), with the twist muscles at zero.  `rolled` turns the thigh about its own length by `deg`, leaving every joint position where it was."""
import copy
import math

from factory.motion import leg_direction as L

ZERO_REF = {"thigh_pelvis_local_xyzw": [0.0, 0.0, 0.0, 1.0], "shin_thigh_local_xyzw": [0.0, 0.0, 0.0, 1.0]}
DOWN = [0.0, -1.0, 0.0]


def _swing(a, b):
    """The shortest rotation taking unit direction a to b, xyzw."""
    a, b = L._unit(a), L._unit(b)
    c = L._cross(a, b); d = L._dot(a, b)
    if d < -1 + 1e-12:                                        # opposite: any axis perpendicular to a
        axis = L._unit(L._cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 0.0, 1.0]))
        return [axis[0], axis[1], axis[2], 0.0]
    q = [c[0], c[1], c[2], 1.0 + d]
    n = math.sqrt(sum(x * x for x in q))
    return [x / n for x in q]


def _about(axis, deg):
    a = L._unit(axis); h = math.radians(deg) / 2
    return [a[0] * math.sin(h), a[1] * math.sin(h), a[2] * math.sin(h), math.cos(h)]


def untwisted(sample, muscles=(0.0, 0.0)):
    s = dict(sample)
    u, v = L._unit(s["thigh_local"]), L._unit(s["shin_local"])
    upper = _swing(DOWN, u)
    lower = L._qmul(upper, _swing(DOWN, L._qrot(L._qinv(upper), v)))
    s.update({"pelvis_rotation_world_xyzw": [0.0, 0.0, 0.0, 1.0], "upper_rotation_world_xyzw": upper, "lower_rotation_world_xyzw": lower,
              "hip_world_m": [0.0, 0.0, 0.0], "knee_world_m": u, "ankle_world_m": [u[i] + v[i] for i in range(3)],
              "leg_twist_muscles": {"Upper Leg Twist": muscles[0], "Lower Leg Twist": muscles[1]}})
    return s


def rolled(sample, deg):
    """The same joint positions with the thigh bone rolled `deg` about its own length (the shin bone's world rotation unchanged)."""
    s = dict(sample)
    axis = [s["knee_world_m"][i] - s["hip_world_m"][i] for i in range(3)]
    s["upper_rotation_world_xyzw"] = L._qmul(_about(axis, deg), s["upper_rotation_world_xyzw"])
    return s


def with_twist(capture, muscles=(0.0, 0.0)):
    """Every leg sample of a capture given its untwisted record, and the capture its zero-twist reference."""
    c = copy.deepcopy(capture)
    for group in ("poses", "transition"):
        for row in c.get(group) or []:
            for ch, smp in (row.get("leg_motion") or {}).items():
                if isinstance(smp, dict) and "thigh_local" in smp and "upper_rotation_world_xyzw" not in smp:
                    try:
                        row["leg_motion"][ch] = untwisted(smp, muscles)
                    except (TypeError, ValueError):      # invalid geometry stays as it is: the validator must refuse it on its own
                        pass
    c["leg_twist_reference"] = {"Left": dict(ZERO_REF), "Right": dict(ZERO_REF)}
    return c
