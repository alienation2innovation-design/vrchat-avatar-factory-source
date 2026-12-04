"""The thumb-axis seed record: five axes, four of which do not exist yet.

WHAT THE BRIEF SAID AND WHAT THE REPOSITORY HOLDS. The lane brief
(``docs/r14/zhr-axis-transform.md``) instructs this lane to "transform
the registered reference model's five thumb axes into Zyvrax's palm
basis". The five axes are NOT IN THIS REPOSITORY at any commit. What is
recorded, in ``assets/TECHNOLOGY.json`` under
``biomechanical-hand-model``, is:

* one axis, the MCP seed ``(0, 0.2, -1)``, quoted only through the
  observation that its norm is 1.019804 and it is therefore hand-typed;
* four SUMMARY STATISTICS about the other axes -- the three CMC axes are
  pairwise 94.24 / 99.15 / 71.53 degrees apart, and MCP and IP are
  17.62 degrees apart.

Angles do not determine vectors. Three pairwise angles fix a triple only
up to an arbitrary rotation, and "17.62 degrees from MCP" is a whole
cone. So four of the five axes are UNRECOVERABLE from what is committed,
and this record says so in the file rather than filling them in.

AND THE FRAME IS MISSING TOO, which matters as much. Even the one
supplied axis cannot be transformed, because nothing anywhere records
WHICH HAND the reference model describes or which way its axes point.
``(0, 0.2, -1)`` is three numbers and a convention, and the convention
was never written down. :mod:`factory.handref.frames` refuses that
conversion by raising ``UndeclaredFrame``; this module refuses to
pretend otherwise.

WHY THE RECORD EXISTS ANYWAY. Two reasons, both practical. First, the
four recorded angles are a CROSS-CHECK: any future supply of five axes
must reproduce them, and :func:`check_invariants` will refuse a supply
that does not -- so the eventual import is verifiable instead of
trusted. Second, the one axis that does exist is a hand-typed
approximation, and recording *that*, beside its normalised form and at
lower authority than a fitted axis, is the difference between a
measurement and a digit.

AUTHORITY, ENFORCED RATHER THAN PROMISED. Every axis here has
``Origin.ANATOMY_PRIOR``, which ``factory/limbref/contracts.py`` bars
from ``gate_eligible``. :class:`SeedAxis` refuses to be constructed with
``gate_eligible`` set, so the bar is a type error here and not only a
policy elsewhere. Read :mod:`factory.handref.seedsolve` before using a
seed for anything at all: the measurement there is that a seed cannot
change whether the pinch is feasible and CAN entirely change which rig
edit the solver proposes.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

Vec = tuple[float, float, float]

#: The schema this module reads and writes.
SCHEMA = "af-hand-reference-thumb-axis-seed/1"

#: The five joints the reference model supplies an axis for. The CMC is
#: modelled with THREE axes because that is where the out-of-plane
#: freedom lives; MCP and IP get one each.
JOINT_AXES = ("CMC_1", "CMC_2", "CMC_3", "MCP", "IP")

#: A supplied axis is one of these. Anything else is a record defect.
AXIS_STATUS = ("SUPPLIED", "NOT_SUPPLIED")

#: Fields every axis row must carry, supplied or not. A row that cannot
#: say what it means, in what frame, on what subject, is a digit.
REQUIRED_AXIS_FIELDS = ("status", "joint", "metric_definition",
                        "coordinate_frame", "pose", "subject", "producer",
                        "provenance", "authority")

#: Angles are quoted to two decimals in ``assets/TECHNOLOGY.json``, so a
#: supply that reproduces them can only be checked to the rounding
#: half-width. 0.01 is that half-width doubled, which is deliberately
#: generous: this check exists to catch a WRONG FRAME, which is worth
#: tens of degrees, not to audit the second decimal.
INVARIANT_TOLERANCE_DEG = 0.01


class SeedRecordError(ValueError):
    """The seed record is malformed, or is being asked to do too much."""


def _unit(v: Sequence[float]) -> Vec:
    n = math.sqrt(sum(float(x) * float(x) for x in v))
    if n <= 0.0:
        raise SeedRecordError("a zero-length axis is not an axis")
    return (float(v[0]) / n, float(v[1]) / n, float(v[2]) / n)


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in v))


# ---------------------------------------------------------------------
# One axis
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class SeedAxis:
    """One joint axis from the external model, with its whole provenance.

    ``raw`` is what the source supplied, byte for byte as recorded.
    ``unit`` is ``raw`` normalised, and ``was_normalised`` says whether
    that changed anything -- because a hand-typed ``(0, 0.2, -1)`` and a
    fitted unit vector are not the same kind of number and must not be
    merged into one.

    ``gate_eligible`` is a property and is always False. There is no
    constructor argument for it.
    """

    joint: str
    status: str
    raw: Vec | None
    metric_definition: str
    coordinate_frame: str
    pose: str
    subject: str
    producer: str
    provenance: str
    authority: str
    blocker: str = ""

    def __post_init__(self) -> None:
        if self.joint not in JOINT_AXES:
            raise SeedRecordError(
                f"{self.joint!r} is not one of the five joints "
                f"{JOINT_AXES}")
        if self.status not in AXIS_STATUS:
            raise SeedRecordError(
                f"{self.joint}: status {self.status!r} not in {AXIS_STATUS}")
        if self.status == "SUPPLIED" and self.raw is None:
            raise SeedRecordError(
                f"{self.joint}: status SUPPLIED with no vector")
        if self.status == "NOT_SUPPLIED":
            if self.raw is not None:
                raise SeedRecordError(
                    f"{self.joint}: status NOT_SUPPLIED but a vector is "
                    f"present -- an absent value that carries a number is "
                    f"the shape of an invented one")
            if not self.blocker:
                raise SeedRecordError(
                    f"{self.joint}: an absent axis must say WHY it is "
                    f"absent, or the absence reads as an oversight")
        for field in ("metric_definition", "coordinate_frame", "pose",
                      "subject", "producer", "provenance", "authority"):
            if not getattr(self, field):
                raise SeedRecordError(f"{self.joint}: {field} is empty")

    @property
    def gate_eligible(self) -> bool:
        """Always False, and there is no way to set it.

        A value whose origin is a prior is structurally barred from
        gating (``factory/limbref/contracts.py:496-500``). This mirrors
        that bar at the point of construction so a seed cannot reach a
        gate by being copied into a different structure first.
        """
        return False

    @property
    def supplied(self) -> bool:
        return self.status == "SUPPLIED"

    @property
    def norm(self) -> float | None:
        return None if self.raw is None else _norm(self.raw)

    @property
    def was_normalised(self) -> bool:
        """True when ``raw`` was not a unit vector.

        Recorded rather than silently fixed. The MCP seed's norm is
        1.019804, which is what a hand-typed approximation looks like.
        """
        n = self.norm
        return n is not None and abs(n - 1.0) > 1e-9

    @property
    def unit(self) -> Vec | None:
        return None if self.raw is None else _unit(self.raw)

    @classmethod
    def from_record(cls, joint: str, row: dict) -> "SeedAxis":
        missing = [f for f in REQUIRED_AXIS_FIELDS if not row.get(f)]
        if missing:
            raise SeedRecordError(f"{joint}: missing {missing}")
        if row.get("gate_eligible"):
            raise SeedRecordError(
                f"{joint}: a seed axis may never be gate_eligible -- its "
                f"origin is a prior and its licence is UNVERIFIED")
        raw = row.get("raw")
        return cls(
            joint=joint, status=row["status"],
            raw=None if raw is None else tuple(float(x) for x in raw),
            metric_definition=row["metric_definition"],
            coordinate_frame=row["coordinate_frame"], pose=row["pose"],
            subject=row["subject"], producer=row["producer"],
            provenance=row["provenance"], authority=row["authority"],
            blocker=row.get("blocker", ""))

    def as_dict(self) -> dict:
        return {
            "joint": self.joint,
            "status": self.status,
            "raw": None if self.raw is None else list(self.raw),
            "norm": None if self.norm is None else round(self.norm, 9),
            "unit": None if self.unit is None else [round(x, 9)
                                                    for x in self.unit],
            "was_normalised": self.was_normalised,
            "gate_eligible": self.gate_eligible,
            "authority": self.authority,
            "blocker": self.blocker,
        }


# ---------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------

def seed_record_path(repo_root: Path | str) -> Path:
    return (Path(repo_root) / "contracts" / "hand-reference"
            / "thumb-axis-seed.json")


def load_seed_record(path: Path | str) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = validate_seed_record(doc)
    if problems:
        raise SeedRecordError(f"{path}: {problems}")
    return doc


def seed_axes(doc: dict) -> dict[str, SeedAxis]:
    return {j: SeedAxis.from_record(j, doc["axes"][j]) for j in JOINT_AXES}


def validate_seed_record(doc: dict) -> list[str]:
    """Every problem at once, so one read fixes the file."""
    problems: list[str] = []
    if doc.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}, got {doc.get('schema')!r}")

    authority = doc.get("authority") or {}
    if authority.get("may_gate") is not False:
        problems.append("authority.may_gate must be exactly false")
    if not authority.get("why"):
        problems.append("authority.why is required")

    source = doc.get("source") or {}
    for key, expected in (("classification", "RESEARCH_REFERENCE"),
                          ("adoption_status", "RESEARCH"),
                          ("canonical_output_dependency", False),
                          ("licence_status", "UNVERIFIED")):
        if source.get(key) != expected:
            problems.append(
                f"source.{key} must be {expected!r} to match "
                f"assets/TECHNOLOGY.json, got {source.get(key)!r}")

    frame = doc.get("source_frame") or {}
    if frame.get("status") not in ("UNDECLARED", "DECLARED"):
        problems.append("source_frame.status must be UNDECLARED or DECLARED")
    if frame.get("status") == "UNDECLARED" and not frame.get("blocker"):
        problems.append("an UNDECLARED source frame must carry a blocker")

    axes = doc.get("axes") or {}
    for joint in JOINT_AXES:
        if joint not in axes:
            problems.append(f"axes.{joint} is missing")
            continue
        try:
            SeedAxis.from_record(joint, axes[joint])
        except SeedRecordError as exc:
            problems.append(str(exc))
    for extra in sorted(set(axes) - set(JOINT_AXES)):
        problems.append(f"axes.{extra} is not one of the five joints")

    inv = doc.get("cross_check_invariants") or {}
    if not inv.get("cmc_pairwise_deg_sorted"):
        problems.append("cross_check_invariants.cmc_pairwise_deg_sorted "
                        "is required")
    if inv.get("mcp_to_ip_deg") is None:
        problems.append("cross_check_invariants.mcp_to_ip_deg is required")
    return problems


# ---------------------------------------------------------------------
# The cross-check: angles a future supply must reproduce
# ---------------------------------------------------------------------

def _angle_deg(a: Sequence[float], b: Sequence[float]) -> float:
    ua, ub = _unit(a), _unit(b)
    dot = max(-1.0, min(1.0, sum(x * y for x, y in zip(ua, ub))))
    return math.degrees(math.acos(dot))


def cross_check_angles(axes: dict[str, Sequence[float]]) -> dict:
    """The angle table a supplied axis set produces.

    The CMC pair angles are returned SORTED, because the source record
    does not say which recorded angle belongs to which pair. Assigning
    them would be inventing information that was never supplied, and
    inventing it is how a wrong frame passes its own check.
    """
    cmc = [axes[j] for j in ("CMC_1", "CMC_2", "CMC_3") if j in axes]
    pairs = []
    for i in range(len(cmc)):
        for j in range(i + 1, len(cmc)):
            pairs.append(_angle_deg(cmc[i], cmc[j]))
    out: dict = {"cmc_pairwise_deg_sorted": sorted(round(p, 2)
                                                   for p in pairs)}
    if "MCP" in axes and "IP" in axes:
        out["mcp_to_ip_deg"] = round(_angle_deg(axes["MCP"], axes["IP"]), 2)
    return out


def check_invariants(axes: dict[str, Sequence[float]], invariants: dict,
                     tolerance_deg: float = INVARIANT_TOLERANCE_DEG,
                     ) -> list[str]:
    """Refuse a supply that does not reproduce the recorded angles.

    Returns every problem at once; empty means the supply is consistent
    with what was recorded at registration. Consistency is NOT approval:
    the licence is still unverified and the axes still may not gate.
    """
    problems: list[str] = []
    measured = cross_check_angles(axes)
    want = list(invariants.get("cmc_pairwise_deg_sorted") or [])
    got = list(measured.get("cmc_pairwise_deg_sorted") or [])
    if len(got) != len(want):
        problems.append(
            f"CMC pair count {len(got)} does not match the recorded "
            f"{len(want)}")
    else:
        for w, g in zip(want, got):
            if abs(float(w) - float(g)) > tolerance_deg:
                problems.append(
                    f"CMC pairwise angles {got} do not reproduce the "
                    f"registered {want} within {tolerance_deg} deg")
                break
    want_ip = invariants.get("mcp_to_ip_deg")
    got_ip = measured.get("mcp_to_ip_deg")
    if want_ip is not None:
        if got_ip is None:
            problems.append("MCP and IP were not both supplied, so the "
                            "17.62 deg near-coplanarity is unchecked")
        elif abs(float(want_ip) - float(got_ip)) > tolerance_deg:
            problems.append(
                f"MCP-to-IP angle {got_ip} does not reproduce the "
                f"registered {want_ip} within {tolerance_deg} deg")
    return problems
