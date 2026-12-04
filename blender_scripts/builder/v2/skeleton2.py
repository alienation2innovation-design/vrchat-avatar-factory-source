"""vrchat-humanoid-v2: the frozen production skeleton (T-pose).

Pure math, no bpy — the single source of truth for the v2 bone set,
parenting, and layout. Host-side tests import this module too.

The bone SET and HIERARCHY are a frozen contract (see
docs/skeleton-v2.md for the official-requirement vs. our-production-
choice breakdown). Positions are a deterministic function of the spec
body params via rings.landmarks — the same landmarks that place the
body cage, so bones and mesh cannot drift apart.

Digit count is PER AVATAR, and this module no longer speaks for one
of them. It used to read `contracts/anatomy/lord-zyvrax.json` by
hardcoded path and assert the module-level FINGERS literal against it
AT IMPORT — so a change to ONE avatar's contract raised AssertionError
for every importer, Kairo and Gumbo included, and the shared builder
could not express that two avatars might differ.

`DIGITS_BY_AVATAR` now carries one literal per avatar, and the check
that a literal matches its contract happens WHEN THAT AVATAR IS
SELECTED -- `digits_for()` refuses by name. Nothing reads a contract at
import, so a divergent contract for one character can no longer stop
another character's build. An earlier version of this repair called
`_verify_every_avatar()` at module scope, which reproduced the original
defect with a wider blast radius; `verify_every_avatar()` still exists
for tests and audits and REPORTS instead of raising.

`digits_for()` re-reads from disk on every call and caches nothing, so
two different avatars can be resolved in the same process.

`FINGERS` remains a literal for `DEFAULT_AVATAR` because the AST-based
invariant tests read the binding rather than the value, and because
every existing caller expects it.

Rest pose: T-pose, arms along +/-X, character facing -Y, feet on z=0.
Eye bones point straight UP (head->tail along +Z) with roll 0, so
Blender's computed local axes are Y = up and Z = forward (-Y world) —
the VRChat-documented eye-bone convention verbatim, and the
community-standard SDK3 setup where the Avatar Descriptor eye
transforms rest at rotation (0,0,0). Enforced by the inspector's
eye_bone_axes_convention check at build time and after reopen.

M1A weighting: mitt hands — the finger bones exist with fully
defined rest positions but carry zero weights (fingers_weighted=false
in the report). Toe bones ARE weighted (the cage has toe geometry).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from builder.v2 import rings

def _default_repo_root() -> Path:
    """Where `contracts/anatomy/` is read from.

    `AF_V2_CONTRACTS_ROOT` overrides it. That seam is not decoration:
    the contract root is resolved from `__file__` at import, so without
    it there is no way to exercise IMPORT-TIME behaviour against a
    different set of contracts -- and the test that was supposed to
    prove this module survives a divergent contract imported it FIRST
    and redirected afterwards, so it proved nothing at all.
    """
    override = os.environ.get("AF_V2_CONTRACTS_ROOT")
    return Path(override) if override else Path(__file__).resolve().parents[3]


_REPO_ROOT = _default_repo_root()

#: The avatar whose digit list `FINGERS` and the legacy module-level
#: tables describe. NAMED rather than implicit: this module used to be
#: silently Zyvrax-only, which is what made one avatar's contract able
#: to break every other avatar's import.
DEFAULT_AVATAR = "lord-zyvrax"

#: Per-avatar digit lists, as LITERALS so the AST-based invariant tests
#: can read the binding rather than a computed value, and so a typo is
#: a diff rather than a runtime surprise. Every one is checked against
#: its own contract by `digits_for()` when it is selected.
DIGITS_BY_AVATAR: dict[str, tuple[str, ...]] = {
    "lord-zyvrax": ("Thumb", "Index", "Middle", "Little"),
    "kairo": ("Thumb", "Index", "Middle", "Little"),
    "gumbo-gator": ("Thumb", "Index", "Middle", "Little"),
}


def anatomy_contract(avatar_id: str = DEFAULT_AVATAR) -> Path:
    """Where an avatar's anatomy contract lives."""
    return _REPO_ROOT / "contracts" / "anatomy" / f"{avatar_id}.json"


class DigitContractDivergence(AssertionError):
    """One avatar's declared literal disagrees with its own contract."""


def digits_for(avatar_id: str = DEFAULT_AVATAR) -> tuple[str, ...]:
    """Digit names for ONE avatar, in contract order.

    Re-read from disk on every call and CACHED NOWHERE, so two
    different avatars can be resolved in the same process and neither
    can be answered with the other's list.

    STRICT FOR THE AVATAR ASKED FOR, and only that one. If the avatar
    is declared in `DIGITS_BY_AVATAR`, its contract must agree with its
    literal or this refuses by name. Selecting a divergent avatar is an
    error; selecting a DIFFERENT avatar is not, and that distinction is
    the whole point -- validating every avatar eagerly is what made one
    character's contract able to stop another character's build.
    """
    path = anatomy_contract(avatar_id)
    if not path.is_file():
        raise KeyError(
            f"no anatomy contract for {avatar_id!r} at "
            f"contracts/anatomy/{avatar_id}.json under {_REPO_ROOT}")
    data = json.loads(path.read_text(encoding="utf-8"))
    digits = tuple(d["name"] for d in data["hands"]["digits"])
    declared = DIGITS_BY_AVATAR.get(avatar_id)
    if declared is not None and declared != digits:
        raise DigitContractDivergence(
            f"skeleton2.DIGITS_BY_AVATAR[{avatar_id!r}] is {declared!r} "
            f"but contracts/anatomy/{avatar_id}.json says {digits!r}")
    return digits


def verify_every_avatar() -> dict:
    """Every declared avatar's literal against its own contract.

    NOT CALLED AT IMPORT, and that is the correction. It was, and it
    made this module import-fragile in exactly the way it was written
    to stop: a divergent Zyvrax contract raised `AssertionError` while
    Kairo's tooling was importing the shared builder, which is the
    original defect with a wider blast radius.

    Whether an avatar's literal matches its contract is checked when
    THAT avatar is selected -- see `digits_for` -- so a build only ever
    fails on its own contract. This function is for tests and audits,
    which want the whole picture on purpose. It REPORTS rather than
    raises, so one divergence does not hide the others.
    """
    rows = {}
    for avatar_id, declared in DIGITS_BY_AVATAR.items():
        path = anatomy_contract(avatar_id)
        if not path.is_file():
            # Sparse checkouts and worktrees are legitimate.
            rows[avatar_id] = {"status": "NO_CONTRACT_IN_THIS_CHECKOUT"}
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        actual = tuple(d["name"] for d in data["hands"]["digits"])
        rows[avatar_id] = {
            "status": "AGREES" if declared == actual else "DIVERGES",
            "declared": list(declared), "contract": list(actual),
        }
    return rows


# Product digit list for DEFAULT_AVATAR. Kept as a literal so AST-based
# invariant tests can read the binding. Compared against
# DIGITS_BY_AVATAR only -- both are literals, so this touches no disk
# and cannot make an import depend on a contract file.
FINGERS = ("Thumb", "Index", "Middle", "Little")
assert FINGERS == DIGITS_BY_AVATAR[DEFAULT_AVATAR], (
    f"skeleton2.FINGERS {FINGERS!r} diverges from "
    f"DIGITS_BY_AVATAR[{DEFAULT_AVATAR!r}] "
    f"{DIGITS_BY_AVATAR[DEFAULT_AVATAR]!r}"
)

# Parents-first order (builders create bones in this order).
BONE_NAMES_V2: list[str] = [
    "Hips",
    "Spine",
    "Chest",
    "UpperChest",
    "Neck",
    "Head",
    "Eye.L",
    "Eye.R",
]
for _side in (".L", ".R"):
    BONE_NAMES_V2 += [
        "Shoulder" + _side,
        "UpperArm" + _side,
        "LowerArm" + _side,
        "Hand" + _side,
    ]
    for _finger in FINGERS:
        BONE_NAMES_V2 += [f"{_finger}{_i}{_side}" for _i in (1, 2, 3)]
for _side in (".L", ".R"):
    BONE_NAMES_V2 += [
        "UpperLeg" + _side,
        "LowerLeg" + _side,
        "Foot" + _side,
        "Toe" + _side,
    ]

BONE_PARENTS_V2: dict[str, str | None] = {
    "Hips": None,
    "Spine": "Hips",
    "Chest": "Spine",
    "UpperChest": "Chest",
    "Neck": "UpperChest",
    "Head": "Neck",
    "Eye.L": "Head",
    "Eye.R": "Head",
}
for _side in (".L", ".R"):
    BONE_PARENTS_V2["Shoulder" + _side] = "UpperChest"
    BONE_PARENTS_V2["UpperArm" + _side] = "Shoulder" + _side
    BONE_PARENTS_V2["LowerArm" + _side] = "UpperArm" + _side
    BONE_PARENTS_V2["Hand" + _side] = "LowerArm" + _side
    for _finger in FINGERS:
        BONE_PARENTS_V2[f"{_finger}1{_side}"] = "Hand" + _side
        BONE_PARENTS_V2[f"{_finger}2{_side}"] = f"{_finger}1{_side}"
        BONE_PARENTS_V2[f"{_finger}3{_side}"] = f"{_finger}2{_side}"
    BONE_PARENTS_V2["UpperLeg" + _side] = "Hips"
    BONE_PARENTS_V2["LowerLeg" + _side] = "UpperLeg" + _side
    BONE_PARENTS_V2["Foot" + _side] = "LowerLeg" + _side
    BONE_PARENTS_V2["Toe" + _side] = "Foot" + _side

# 24 non-finger bones + 4 digits × 3 joints × 2 sides = 48.
assert len(BONE_NAMES_V2) == 24 + len(FINGERS) * 3 * 2
assert set(BONE_PARENTS_V2) == set(BONE_NAMES_V2)

# Bones that intentionally carry no skin weights in M1A (mitt hands).
UNWEIGHTED_BONES_M1A = frozenset(
    f"{finger}{i}{side}" for finger in FINGERS for i in (1, 2, 3) for side in (".L", ".R")
)

WEIGHTING_MODE_V2 = "smooth-cage-subdiv"

# Finger depth offsets (Y, forward is -Y) as fractions of s; identical
# for both sides so the layout is exactly x-mirrored. Keys cover every
# non-thumb digit in FINGERS (no Ring — see anatomy contract).
_FINGER_DY = {"Index": -0.017, "Middle": -0.006, "Little": 0.016}
_FINGER_LENGTHS = (0.020, 0.013, 0.010)  # proximal/intermediate/distal x s
_THUMB_LENGTHS = (0.016, 0.012, 0.010)


def compute_layout_v2(body: dict) -> dict:
    """Deterministic T-pose layout from spec body proportions."""
    lm = rings.landmarks(body)
    s = lm["s"]
    z = lm["z"]

    bones: dict[str, dict] = {
        "Hips": {"head": (0.0, 0.0, z["hip"]), "tail": (0.0, 0.0, z["waist"])},
        "Spine": {"head": (0.0, 0.0, z["waist"]), "tail": (0.0, 0.0, z["chest"])},
        "Chest": {"head": (0.0, 0.0, z["chest"]), "tail": (0.0, 0.0, z["upperchest"])},
        "UpperChest": {"head": (0.0, 0.0, z["upperchest"]), "tail": (0.0, 0.0, z["neckbase"])},
        "Neck": {"head": (0.0, 0.0, z["neckbase"]), "tail": (0.0, 0.0, z["head"])},
        "Head": {"head": (0.0, 0.0, z["head"]), "tail": (0.0, 0.0, z["top"])},
    }

    z_eye = z["head"] + 0.42 * (z["top"] - z["head"])
    for side_sign, suffix in ((1.0, ".L"), (-1.0, ".R")):
        ex = side_sign * lm["head_w"] * 0.42
        eye_head = (ex, -lm["head_d"] * 0.62, z_eye)
        # Tail straight up: with roll 0 Blender computes local Y = up,
        # local Z = forward — the documented VRChat eye-bone axes.
        bones["Eye" + suffix] = {
            "head": eye_head,
            "tail": (ex, eye_head[1], z_eye + s * 0.022),
        }

    z_sh = z["shoulder"]
    for side_sign, suffix in ((1.0, ".L"), (-1.0, ".R")):
        sj = side_sign * lm["shoulder_joint_x"]
        elbow_x = lm["shoulder_joint_x"] + lm["upper_arm_len"]
        wrist_x = elbow_x + lm["forearm_len"]
        knuckle_x = wrist_x + lm["hand_len"] * 0.45
        bones["Shoulder" + suffix] = {
            "head": (side_sign * lm["shoulder_joint_x"] * 0.28, 0.0, z_sh),
            "tail": (sj, 0.0, z_sh),
        }
        bones["UpperArm" + suffix] = {
            "head": (sj, 0.0, z_sh),
            "tail": (side_sign * elbow_x, 0.0, z_sh),
        }
        bones["LowerArm" + suffix] = {
            "head": (side_sign * elbow_x, 0.0, z_sh),
            "tail": (side_sign * wrist_x, 0.0, z_sh),
        }
        bones["Hand" + suffix] = {
            "head": (side_sign * wrist_x, 0.0, z_sh),
            "tail": (side_sign * knuckle_x, 0.0, z_sh),
        }
        for finger in FINGERS:
            if finger == "Thumb":
                base = (side_sign * (wrist_x + s * 0.012), -s * 0.024, z_sh)
                direction = (side_sign * 0.66, -0.75, 0.0)
                lengths = _THUMB_LENGTHS
            else:
                dy = _FINGER_DY[finger]
                base = (side_sign * knuckle_x, s * dy, z_sh)
                direction = (side_sign * 1.0, 0.0, 0.0)
                lengths = _FINGER_LENGTHS
            joint = base
            for index, frac in enumerate(lengths, start=1):
                length = s * frac
                nxt = (
                    joint[0] + direction[0] * length,
                    joint[1] + direction[1] * length,
                    joint[2] + direction[2] * length,
                )
                bones[f"{finger}{index}{suffix}"] = {"head": joint, "tail": nxt}
                joint = nxt

    for side_sign, suffix in ((1.0, ".L"), (-1.0, ".R")):
        cx = side_sign * lm["leg_cx"]
        ball = (cx, -s * 0.050, s * 0.020)
        bones["UpperLeg" + suffix] = {
            "head": (cx, 0.0, z["crotch"]),
            "tail": (cx, 0.0, z["knee"]),
        }
        bones["LowerLeg" + suffix] = {
            "head": (cx, 0.0, z["knee"]),
            "tail": (cx, 0.0, z["ankle"]),
        }
        bones["Foot" + suffix] = {"head": (cx, 0.0, z["ankle"]), "tail": ball}
        bones["Toe" + suffix] = {"head": ball, "tail": (cx, -s * 0.105, s * 0.015)}

    for name, info in bones.items():
        info["parent"] = BONE_PARENTS_V2[name]

    missing = set(BONE_NAMES_V2) - set(bones)
    if missing:  # pragma: no cover - layout bug guard
        raise ValueError(f"layout missing bones: {sorted(missing)}")
    return {"bones": bones, "landmarks": lm}
