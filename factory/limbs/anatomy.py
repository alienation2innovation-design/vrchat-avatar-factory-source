"""Segments and joints of a limb, read from an anatomy contract dict.

The contract (`af-anatomy-contract/1`, see `contracts/anatomy/*.json`)
carries per-side arm chains (`shoulder`, `upper`, `lower`, `hand` bone
names) and a hand block (`palm_bone`, `digits[]` with a `bone_name`
template such as `"{side}{name}{joint}"`). This module turns those into
`Segment` and `Joint` records with no knowledge of which character the
contract describes: every bone name comes from the dict or from the
Unity Humanoid convention the caller asks for explicitly.

A SEGMENT is the span between two joints. Its geometry is measured by
`frames` and `sections`; here it is only NAMED, with the bones that
bound it. A JOINT is the point a segment ends at, named by the bone
whose HEAD sits there.

NOTHING IN HERE IS A MEASUREMENT. No millimetre appears in this file.
Which segments are "limbs" (cut in cross-section along an axis) and
which are "interfaces" (a garment or attachment boundary at a station
fraction) is declared, so a census can iterate the right kind.
"""
from __future__ import annotations

from dataclasses import dataclass, field

#: Segment kinds. LIMB segments are cut in cross-section along their
#: axis; DIGIT segments are limbs too but too small for the default
#: crossing count and are flagged so the caller chooses its own; a
#: GARMENT_INTERFACE is a station on a limb where a garment meets skin.
LIMB = "limb"
DIGIT = "digit"
GARMENT_INTERFACE = "garment_interface"


class AnatomyError(ValueError):
    """The contract does not describe what was asked of it."""


@dataclass(frozen=True)
class Joint:
    """A joint, located at the HEAD of `bone`.

    `parent_bone` is the bone whose TAIL should coincide with that head
    when the rig is connected; a frame derivation uses the two bones
    around a joint to derive its hinge.
    """
    name: str
    bone: str
    parent_bone: str | None = None


@dataclass(frozen=True)
class Segment:
    """The span from `proximal_joint` to `distal_joint`.

    `axis_bone` is the bone whose head->tail direction IS the segment
    axis when a rig is present. `hinge_bones` are the two bones whose
    directions cross to give the flexion axis at the segment's DISTAL
    joint (for the upper arm that is upper x lower at the elbow; for
    the forearm it is the same pair, because the forearm flexes about
    the elbow, not the wrist).
    """
    name: str
    kind: str
    side: str
    proximal_joint: str
    distal_joint: str
    axis_bone: str
    hinge_bones: tuple[str, str] | None = None
    stations: tuple[float, ...] | None = None


@dataclass(frozen=True)
class GarmentInterface:
    """A declared garment boundary on a limb segment at a station fraction.

    Optional in the contract (`garment_interfaces[]` with `side`,
    `segment`, `name`, `station_fraction`). The fraction is carried, not
    interpreted; it is where a census should look for a garment/skin
    step.
    """
    name: str
    side: str
    segment: str
    station_fraction: float


@dataclass(frozen=True)
class LimbAnatomy:
    side: str
    joints: dict[str, Joint] = field(default_factory=dict)
    segments: dict[str, Segment] = field(default_factory=dict)
    digits: dict[str, tuple[str, ...]] = field(default_factory=dict)
    garment_interfaces: tuple[GarmentInterface, ...] = ()

    def limb_segments(self) -> list[Segment]:
        return [s for s in self.segments.values() if s.kind == LIMB]

    def digit_segments(self) -> list[Segment]:
        return [s for s in self.segments.values() if s.kind == DIGIT]

    def bones_required(self) -> set[str]:
        """Every bone name a rig must carry for this anatomy to be framed."""
        need = {j.bone for j in self.joints.values()}
        for s in self.segments.values():
            need.add(s.axis_bone)
            if s.hinge_bones:
                need.update(s.hinge_bones)
        return need


def humanoid_arm_chain(side: str) -> dict[str, str]:
    """The Unity Humanoid arm bone names for a side.

    This is the CONVENTION, not a character: `{side}Shoulder`,
    `{side}UpperArm`, `{side}LowerArm`, `{side}Hand`. A contract may
    override any of them in `arm_chains[]`.
    """
    return {"shoulder": f"{side}Shoulder", "upper": f"{side}UpperArm",
            "lower": f"{side}LowerArm", "hand": f"{side}Hand"}


def _arm_chain(contract: dict, side: str) -> dict[str, str]:
    for chain in contract.get("arm_chains", []) or []:
        if chain.get("side") == side:
            base = humanoid_arm_chain(side)
            base.update({k: chain[k] for k in ("shoulder", "upper", "lower",
                                                 "hand") if k in chain})
            return base
    if contract.get("arm_chains"):
        raise AnatomyError(f"contract has arm_chains but none for side {side!r}")
    return humanoid_arm_chain(side)


def _digit_bones(contract: dict, side: str) -> dict[str, tuple[tuple[str, str], ...]]:
    """Per digit: ((joint_label, bone_name), ...) proximal to distal."""
    hands = contract.get("hands") or {}
    if hands.get("sides") and side not in hands["sides"]:
        raise AnatomyError(f"contract hands block does not list side {side!r}")
    out = {}
    for d in hands.get("digits", []) or []:
        if not d.get("physical", True):
            continue
        template = d.get("bone_name", "{side}{name}{joint}")
        joints = tuple(d.get("joints", ()))
        if not joints:
            raise AnatomyError(f"digit {d.get('name')!r} declares no joints")
        out[d["name"]] = tuple(
            (j, template.format(side=side, name=d["name"], joint=j))
            for j in joints)
    return out


def from_contract(contract: dict, side: str,
                  stations: tuple[float, ...] | None = None) -> LimbAnatomy:
    """Build the arm-and-hand anatomy of one side from a contract dict.

    Segments produced: `upper_arm` (shoulder->elbow), `forearm`
    (elbow->wrist), `hand` (wrist->palm bone tail), one DIGIT segment per
    phalanx (`Index/Proximal`, ...). Joints: `shoulder`, `elbow`, `wrist`
    and one per phalanx head.

    `stations` is an optional default station-fraction tuple recorded on
    every limb segment; it is data the caller chose, never a default of
    this module.
    """
    chain = _arm_chain(contract, side)
    palm = (contract.get("hands") or {}).get("palm_bone", "{side}Hand")
    palm = palm.format(side=side)

    joints = {
        "shoulder": Joint("shoulder", chain["upper"], chain["shoulder"]),
        "elbow": Joint("elbow", chain["lower"], chain["upper"]),
        "wrist": Joint("wrist", palm, chain["lower"]),
    }
    hinge = (chain["upper"], chain["lower"])
    segments = {
        "upper_arm": Segment("upper_arm", LIMB, side, "shoulder", "elbow",
                             chain["upper"], hinge, stations),
        "forearm": Segment("forearm", LIMB, side, "elbow", "wrist",
                           chain["lower"], hinge, stations),
        "hand": Segment("hand", LIMB, side, "wrist", "palm_tail", palm,
                        None, stations),
    }
    digit_chains = _digit_bones(contract, side)
    digits = {}
    for name, chain_ in digit_chains.items():
        digits[name] = tuple(b for _, b in chain_)
        for i, (label, bone) in enumerate(chain_):
            # The phalanx segment starts at the HEAD of its own bone
            # (the joint of the same name) and ends at the next joint;
            # the last phalanx ends at the tip (its bone tail).
            jname = f"{name}/{label}"
            parent = chain_[i - 1][1] if i else palm
            joints[jname] = Joint(jname, bone, parent)
            distal = (f"{name}/{chain_[i + 1][0]}" if i + 1 < len(chain_)
                      else f"{name}/tip")
            segments[jname] = Segment(jname, DIGIT, side, jname, distal,
                                      bone, (parent, bone), None)

    interfaces = tuple(
        GarmentInterface(g["name"], g["side"], g["segment"],
                         float(g["station_fraction"]))
        for g in contract.get("garment_interfaces", []) or []
        if g.get("side") == side)
    for g in interfaces:
        if g.segment not in segments:
            raise AnatomyError(
                f"garment interface {g.name!r} names unknown segment "
                f"{g.segment!r}")
        if not 0.0 <= g.station_fraction <= 1.0:
            raise AnatomyError(
                f"garment interface {g.name!r} station {g.station_fraction} "
                "is outside 0..1")
    return LimbAnatomy(side, joints, segments, digits, interfaces)


def check_rig(anatomy: LimbAnatomy, bone_names) -> list[str]:
    """Bones the anatomy needs that the rig lacks, sorted. Empty is good."""
    return sorted(anatomy.bones_required() - set(bone_names))
