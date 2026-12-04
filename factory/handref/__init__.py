"""The hand reference pack: external priors, and the frames they arrive in.

WHAT THIS PACKAGE IS FOR. An external biomechanical hand model supplies
thumb joint axes. They are expressed in that model's own frame, on that
model's own hand, and they mean nothing until they are re-expressed in
Zyvrax's palm frame on a named side. This package does that conversion,
records the provenance that makes a number a measurement rather than a
digit, and REFUSES the conversion when the source frame is not declared.

WHAT IT MAY NEVER DO. The registered source is
``biomechanical-hand-model`` in ``assets/TECHNOLOGY.json``:
``RESEARCH_REFERENCE`` / ``adoption_status: RESEARCH`` /
``canonical_output_dependency: false``, and its licence is UNVERIFIED
because nobody has read it from a primary source. A value whose origin
is a prior is structurally barred from ``gate_eligible``
(``factory/limbref/contracts.py:496-500``). Nothing here returns a PASS,
and :class:`~factory.handref.seed.SeedAxis` refuses to be constructed
from a record that claims to be gate-eligible.

That bar is not decorative. :mod:`factory.handref.seedsolve` MEASURES
the influence a seed has on ``thumbsolve.solve_pinch``: it does not
change whether the pinch is feasible, and it entirely changes which rig
edit comes back. Read that module before letting any prior near a
solver.
"""

from .frames import (
    ANATOMICAL_AXES,
    HandFrame,
    UndeclaredFrame,
    angle_between_deg,
    axial_angle_deg,
    axis_transform_matrix,
    componentwise_mirror,
    frame_from_fixture,
    frame_from_palm_bones,
    mirror_pseudo,
    mirror_true,
    transform_axis,
    undeclared_source_frame,
)
from .seed import (
    INVARIANT_TOLERANCE_DEG,
    JOINT_AXES,
    SCHEMA,
    SeedAxis,
    SeedRecordError,
    check_invariants,
    cross_check_angles,
    load_seed_record,
    seed_axes,
    seed_record_path,
    validate_seed_record,
)
from .seedsolve import (
    fibonacci_axes,
    mirror_pair_sensitivity,
    pad_travel,
    posed_chain,
    seed_sensitivity,
)

__all__ = [
    "ANATOMICAL_AXES",
    "INVARIANT_TOLERANCE_DEG",
    "JOINT_AXES",
    "SCHEMA",
    "HandFrame",
    "SeedAxis",
    "SeedRecordError",
    "UndeclaredFrame",
    "angle_between_deg",
    "axial_angle_deg",
    "axis_transform_matrix",
    "check_invariants",
    "componentwise_mirror",
    "cross_check_angles",
    "fibonacci_axes",
    "frame_from_fixture",
    "frame_from_palm_bones",
    "load_seed_record",
    "mirror_pair_sensitivity",
    "mirror_pseudo",
    "mirror_true",
    "pad_travel",
    "posed_chain",
    "seed_axes",
    "seed_record_path",
    "seed_sensitivity",
    "transform_axis",
    "undeclared_source_frame",
    "validate_seed_record",
]
