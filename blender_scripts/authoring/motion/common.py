"""What every motion harness needs, and nothing it does not.

Kept separate from `lb_correct.common` on purpose: that module is the
Zyvrax correction wave's shared machinery and it hard-codes this
avatar's anatomy. A harness that imported it would inherit the
four-digit list it is supposed to be reading from a contract.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from factory.motion import contracts as contracts_mod  # noqa: E402
from factory.motion import sweep as sweep_mod  # noqa: E402


class Anatomy:
    """The contract, resolved into the names a harness poses by.

    Every list here is derived; none of it is typed twice. A harness
    that wants to know which digits exist asks this, and an avatar
    with three digits or six is the same code path.
    """

    def __init__(self, contract):
        self.contract = contract
        self.sides = list(contract.sides)
        self.digits = list(contract.digits())
        self.digit_bones = list(contract.digit_bones())
        self.humanoid_slots = list(contract.humanoid_slots())

    @classmethod
    def load(cls, avatar_id: str, repo_root=None):
        return cls(contracts_mod.load_anatomy(
            repo_root or REPO_ROOT, avatar_id))

    def joints(self, digit: str):
        return list(self.contract.joints(digit))

    def digits_on(self, side: str):
        return list(self.contract.digits(side))

    def bone(self, side: str, digit: str, joint: str) -> str:
        spec = self.contract.digit_spec(digit)
        template = spec.get("bone_name") or "{side}{name}{joint}"
        return template.format(side=side, name=digit, joint=joint)

    def arm(self, side: str) -> dict:
        return self.contract.arm_chain(side)

    def side_axis_index(self) -> int:
        """Which axis is character left/right, MEASURED and declared.

        +X is character left on the Zyvrax rig, and every mirror
        comparison depends on it. Defaulting to X without saying so is
        how a mirror test silently measures the wrong plane.
        """
        system = self.contract.data["coordinate_system"]
        sign = system.get("side_sign") or {}
        return {"X": 0, "Y": 1, "Z": 2}[sign.get("axis", "X")]

    def forward_vector(self) -> list:
        """The character's forward direction, as the contract declares
        it (`coordinate_system.forward`, e.g. "-Y"). Never assumed: on
        this rig forward is -Y, and an arm posed "forward" toward +Y
        is reaching BEHIND the character."""
        return sweep_mod.axis_vector(
            self.contract.data["coordinate_system"]["forward"])

    def up_vector(self) -> list:
        return sweep_mod.axis_vector(
            self.contract.data["coordinate_system"]["up"])

    def elbow_flexion(self, side: str) -> dict:
        """The axis an elbow is ANATOMICALLY allowed to bend about.

        Returned as declared, or None. A harness that finds None must
        record the bend angle WITHOUT a sign rather than guessing one:
        a guessed flexion axis turns `elbow_bend_direction` from a
        measurement into a coin toss, and the gate would then be worse
        than absent.
        """
        return (self.arm(side) or {}).get("elbow_bend_axis")

    def rest_tolerance_deg(self) -> float:
        return float(self.contract.data["rest_pose"]["tolerance_deg"])

    def twist_tolerance(self) -> float:
        return float(self.contract.data["rest_pose"].get(
            "twist_tolerance_fraction", 0.1))


def checked_hinge_binding(binding, anatomy, expected_binding_sha256=None, blend_path=None) -> dict:
    """Re-validate a candidate-bound elbow hinge INSIDE the Blender process, or refuse.

    The launcher sealed the binding for one blend; this hashes the blend that is actually open (`bpy.data.filepath`, read-only) and requires the
    binding to be for exactly those bytes, to carry exactly the sha256 the launcher sealed, and to belong to the anatomy contract being swept
    (product and contract file). A hinge for another candidate, another lineage's contract or an edited file is a REFUSAL, never a fallback to the
    contract's local axis."""
    import hashlib

    from factory.motion import elbowhinge

    if blend_path is None:
        import bpy
        blend_path = bpy.data.filepath
    blend_sha = hashlib.sha256(Path(blend_path).read_bytes()).hexdigest()
    try:
        elbowhinge.validate_binding(binding, expected_blend_sha256=blend_sha, expected_binding_sha256=expected_binding_sha256,
                                    sides=tuple(anatomy.sides))
    except elbowhinge.HingeBindingError as exc:
        raise SystemExit(f"REFUSED: elbow hinge binding: {exc}")
    if binding.get("product") != anatomy.contract.avatar_id:
        raise SystemExit(f"REFUSED: the hinge binding is for product {binding.get('product')!r}, not the anatomy being swept "
                         f"({anatomy.contract.avatar_id!r})")
    contract_name = Path(str(binding.get("anatomy_contract") or "")).name
    if anatomy.contract.path and contract_name != Path(anatomy.contract.path).name:
        raise SystemExit(f"REFUSED: the hinge binding names anatomy contract {contract_name!r}, not {Path(anatomy.contract.path).name!r}")
    return binding


def write_report(path, report) -> dict:
    """One sweep report, with its own hash inside it."""
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return report


def sweep_report(sweep_id, samples, facts=None, measured_by=None,
                 generation=None, section=None):
    """A report, stamped with the generation it was measured on.

    THE STAMP IS NOT OPTIONAL. A certificate for generation N built
    from sweeps measured on N-1 is exactly the failure this whole wave
    exists to catch, and `certificate._check_generation` refuses an
    unstamped report for the same reason it refuses a wrong one:
    evidence that cannot say which body it describes describes none.

    `section` IS THE FACT NAMESPACE, and it is a parameter rather than
    the caller's job because the two halves of this disagreed. Gates
    read dotted paths -- `arms.elbow_fraction`, `hands.curl_hysteresis_mm`
    -- and `certify.load_facts` merges a report's facts SECTION BY
    SECTION, skipping any value that is not itself a mapping. The
    harnesses wrote their facts flat, so every one of them was skipped
    in silence and twenty-seven required gates reported UNMEASURED on
    an avatar that had just been measured. Naming the section here
    means a harness cannot forget it.
    """
    if section and facts:
        facts = {section: dict(facts)}
    report = sweep_mod.sweep_report(sweep_id, samples, facts,
                                    measured_by)
    report["generation"] = generation
    report["report_sha256"] = sweep_mod.report_digest(
        {key: value for key, value in report.items()
         if key != "report_sha256"})
    return report
