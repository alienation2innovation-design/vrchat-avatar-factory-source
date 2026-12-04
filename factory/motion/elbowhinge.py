"""The elbow's flexion axis is the candidate's own AUTHORED hinge, not an axis the sweep goes looking for.

WHY. `blender_scripts/authoring/motion/arm_sweep.py` scored `elbow_bend_direction` against the anatomy contract's declared local axis (Left -Z,
Right +Z), and the declaration check picked "the axis that brings the wrist closest to the shoulder" out of the three local axes. For the approved
v4 arms neither is the hinge: the arm-process record binds the authored hinge, `unit(cross(unit(elbow - shoulder), anterior flexion direction))`, and
it lies 37 / 46 degrees off the nearest local axes. A measurement against an axis the rig does not bend about reads a bent-forwards elbow as bent
backwards (`elbow_bend_direction` 15.72 degrees "the wrong way" at rest).

WHAT THIS MODULE IS. Host side: `bind_candidate_hinge` verifies the candidate-bound arm-process chain (`factory.limbs.armprocess.require_arm_process`),
that the blend under measurement IS the verified candidate / derivative, and reads the authored hinge from the hash-pinned process record. Blender
side (pure functions, no bpy): `validate_binding`, the signed anterior flexion about a hinge, and the INVERTED control. A binding is a file with its own
canonical sha256; the sweep re-validates it against the sha the launcher passed and against the hash of the blend it actually opened.

WHAT IT DELIBERATELY DOES NOT DO. It never picks an axis from wrist-to-shoulder distance, never falls back to the contract's local axis when a binding is
required, and changes no threshold: the gate still reads `elbow_bend_deg` where `elbow_bend_sign` is -1.
"""
from __future__ import annotations

import hashlib
import json
import math

SCHEMA = "af-elbow-hinge-binding/1"
SIDES = ("Left", "Right")
UNIT_TOL = 1e-6
PERPENDICULAR_TOL = 1e-3          # the authored hinge is perpendicular to the authored upper direction (cross product), restated to 1e-6
SIGN_EPS_DEG = 1e-6               # numerical noise on a straight chain; NOT a gate threshold


class HingeBindingError(ValueError):
    """The hinge cannot be shown to belong to the exact candidate being measured."""


# ------------------------------------------------------------------ small vector helpers (plain tuples)
def _norm(v):
    return math.sqrt(sum(float(x) * float(x) for x in v))


def _unit(v, label="vector"):
    n = _norm(v)
    if not (n > 0.0) or not all(math.isfinite(float(x)) for x in v):
        raise HingeBindingError(f"{label} is zero or not finite")
    return tuple(float(x) / n for x in v)


def _dot(a, b):
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _canonical_sha(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ the math the sweep uses
def signed_flexion_deg(upper_dir, fore_dir, hinge) -> float:
    """The signed angle that carries the upper-arm direction onto the forearm direction, about `hinge` (right-handed).

    The authored hinge is `cross(upper, anterior)`, so a positive rotation about it swings the forearm ANTERIORLY: positive is flexion, negative is the
    elbow bent backwards. Only the component about the hinge is scored; any out-of-plane carrying angle is not counted as flexion either way."""
    u, f, h = _unit(upper_dir, "upper direction"), _unit(fore_dir, "forearm direction"), _unit(hinge, "hinge")
    return math.degrees(math.atan2(_dot(h, _cross(u, f)), _dot(u, f)))


def sign_from_signed(signed_deg: float) -> int:
    """+1 for flexion (or a straight chain), -1 when the elbow is bent the wrong way. Exact sign; the epsilon only absorbs float noise."""
    return -1 if signed_deg < -SIGN_EPS_DEG else 1


# ------------------------------------------------------------------ ONE signed metric for sign AND magnitude
def total_deviation_deg(upper_dir, fore_dir) -> float:
    """The unsigned 3D angle between the segments (atan2 of |U x F| and U . F, double arithmetic). It INCLUDES any out-of-plane carrying angle, which is not flexion: kept as a
    separate diagnostic, never as the elbow-bend magnitude."""
    U, F = _unit(upper_dir, "upper direction"), _unit(fore_dir, "forearm direction")
    return math.degrees(math.atan2(_norm(_cross(U, F)), _dot(U, F)))


def elbow_fields(upper_dir, fore_dir, hinge) -> dict:
    """The sample fields for one elbow in bound mode, all from the SAME signed hinge flexion.

    The first bound sweep paired a hinge-plane SIGN with the legacy 3D deviation as the MAGNITUDE. Near a straight chain that deviation is the carrying angle plus a float32
    roundoff unit (acos(1 - 2^-24) = 0.01978 degrees), so a -0.00001 degree hinge reading was scored as a 0.01978 degree reverse bend (and a real -0.001 degree reverse with a
    15 degree carrying angle as 15 degrees). Now `elbow_bend_deg` is |signed flexion about the hinge| and `elbow_bend_sign` its sign, so the unchanged gate reads exactly what the
    hinge measured; tiny negatives stay tiny and visible. The inverse control scores the same reading with the hinge negated. The raw UNROUNDED inputs travel with the reading
    (the saved coordinates are rounded to 6 dp metres, which loses the precision needed to judge a residual)."""
    signed = signed_flexion_deg(upper_dir, fore_dir, hinge)
    inverted = signed_flexion_deg(upper_dir, fore_dir, [-float(x) for x in hinge])
    total = total_deviation_deg(upper_dir, fore_dir)
    # COMPUTATIONAL values keep full double precision all the way through reduction and serialization (the gate and the inverse control read them); the `*_display` values are
    # rounded for reading only and nothing computes from them. Rounding the magnitude to 5 dp while the sign used the raw value made a true -2e-6 degree reverse score 0.
    return {
        "elbow_bend_deg": abs(signed),
        "elbow_bend_sign": sign_from_signed(signed),
        "elbow_signed_flexion_deg": signed,
        "elbow_total_deviation_deg": total,
        "elbow_bend_sign_inverted_control": sign_from_signed(inverted),
        "elbow_bend_deg_display": round(abs(signed), 5),
        "elbow_signed_flexion_deg_display": round(signed, 5),
        "elbow_total_deviation_deg_display": round(total, 5),
        "elbow_raw": {"upper_dir": [float(x) for x in upper_dir], "fore_dir": [float(x) for x in fore_dir], "hinge": [float(x) for x in hinge],
                      "signed_flexion_deg": signed, "inverted_signed_flexion_deg": inverted},
    }


def carried_hinge(hinge_bind, upper_rest_3x3, upper_pose_3x3):
    """The hinge as the UpperArm carries it: it is rigid with the upper arm at the bind, so a posed upper arm turns it by the same rotation
    (`pose @ rest^-1`). Matrices are 3x3 row-major lists mapping bone-local to world (rotation part only)."""
    inv = _transpose(upper_rest_3x3)                      # rest is a rotation: inverse = transpose
    rotation = _matmul(upper_pose_3x3, inv)
    return _unit(_matvec(rotation, hinge_bind), "carried hinge")


def local_axis_for(hinge_world, bone_rest_3x3):
    """The bone-LOCAL axis whose rotation turns the bone about `hinge_world` (the parent at rest): `rest^-1 @ hinge`."""
    return _unit(_matvec(_transpose(bone_rest_3x3), hinge_world), "local hinge axis")


def _transpose(m):
    return [[m[j][i] for j in range(3)] for i in range(3)]


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _matvec(m, v):
    return tuple(sum(m[i][k] * v[k] for k in range(3)) for i in range(3))


# ------------------------------------------------------------------ the binding
def _body(binding: dict) -> dict:
    return {k: v for k, v in binding.items() if k != "binding_sha256"}


def seal(binding: dict) -> dict:
    """The binding with its own canonical sha256 inside it."""
    sealed = dict(_body(binding))
    sealed["binding_sha256"] = _canonical_sha(sealed)
    return sealed


def validate_binding(binding, *, expected_blend_sha256=None, expected_binding_sha256=None, sides=SIDES) -> dict:
    """Refuse anything that is not exactly the sealed hinge of the candidate under measurement. Returns the binding."""
    if not isinstance(binding, dict) or binding.get("schema") != SCHEMA:
        raise HingeBindingError(f"not an {SCHEMA} document")
    if binding.get("binding_sha256") != _canonical_sha(_body(binding)):
        raise HingeBindingError("the binding does not hash to its own binding_sha256 (edited after it was sealed)")
    if expected_binding_sha256 is not None and binding["binding_sha256"] != expected_binding_sha256:
        raise HingeBindingError("the binding is not the one the launcher sealed (sha256 differs)")
    blend = binding.get("blend_sha256")
    if not (isinstance(blend, str) and len(blend) == 64):
        raise HingeBindingError("the binding names no full blend sha256")
    if expected_blend_sha256 is not None and blend != expected_blend_sha256:
        raise HingeBindingError(f"the binding is for blend {blend[:12]}, but {str(expected_blend_sha256)[:12]} is the blend being measured")
    for key in ("candidate_sha256", "process_sha256", "hinge_sha256"):
        if not (isinstance(binding.get(key), str) and len(binding[key]) == 64):
            raise HingeBindingError(f"the binding carries no full {key}")
    if not (isinstance(binding.get("lineage"), str) and binding["lineage"].strip()):
        raise HingeBindingError("the binding names no lineage")
    per_side = binding.get("sides")
    if not isinstance(per_side, dict) or not all(s in per_side for s in sides):
        raise HingeBindingError(f"the binding does not carry a hinge for every side {list(sides)}")
    for side in sides:
        row = per_side[side]
        for key in ("hinge", "upper_direction", "forward"):
            vec = row.get(key) if isinstance(row, dict) else None
            if not (isinstance(vec, (list, tuple)) and len(vec) == 3 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in vec)):
                raise HingeBindingError(f"{side} {key} is not a finite 3-vector")
            if abs(_norm(vec) - 1.0) > UNIT_TOL:
                raise HingeBindingError(f"{side} {key} is not a unit vector")
        if abs(_dot(row["hinge"], row["upper_direction"])) > PERPENDICULAR_TOL:
            raise HingeBindingError(f"{side} hinge is not perpendicular to its upper-arm direction")
        recomputed = _unit(_cross(row["upper_direction"], row["forward"]))
        if math.dist(recomputed, row["hinge"]) > 1e-5:
            raise HingeBindingError(f"{side} hinge is not cross(upper direction, anterior direction): the binding is inconsistent")
    return binding


def inverted(binding: dict) -> dict:
    """The MUST-FAIL CONTROL: the same binding with every hinge negated (anterior flexion read as posterior). It is never sealed as a real
    binding (it carries `control`) and exists only to prove the gate can fail."""
    flipped = {k: v for k, v in binding.items() if k != "binding_sha256"}
    flipped["control"] = "INVERTED_HINGE"
    flipped["sides"] = {side: dict(row, hinge=[-x for x in row["hinge"]]) for side, row in binding["sides"].items()}
    return flipped


# ------------------------------------------------------------------ the host side
def bind_candidate_hinge(repo_root, manifest: dict, blend_sha256: str) -> dict:
    """Seal the authored hinge of the candidate `manifest` names, for the blend with sha256 `blend_sha256`, or raise `HingeBindingError`.

    Verified here, not taken on the manifest's word: the whole arm-process chain (approved candidate -> prepared derivatives -> blend_source,
    lineage / product / anatomy identity, the hinge recomputed from the authoring report), that the chain's export source IS `blend_sha256`, and that
    the hinge provenance is BOUND (a legacy record with no hinge block cannot supply one)."""
    from factory.limbs import armprocess

    if not (manifest or {}).get("arm_mechanics"):
        raise HingeBindingError("the manifest declares no arm_mechanics process evidence, so there is no candidate-bound hinge")
    try:
        verified = armprocess.require_arm_process(repo_root, manifest, verb="assemble")
    except armprocess.ArmProcessError as exc:
        raise HingeBindingError(f"the arm-process chain does not verify: {exc}") from exc
    if not verified or verified.get("status") != "ARM_PROCESS_VERIFIED":
        raise HingeBindingError("the arm-process chain is not verified")
    provenance = verified.get("hinge_provenance") or {}
    if provenance.get("status") != "BOUND":
        raise HingeBindingError("the arm-process record has no bound hinge provenance: " + str(provenance.get("why") or provenance))
    if verified.get("export_source_sha256") != blend_sha256:
        raise HingeBindingError(f"the verified chain exports {str(verified.get('export_source_sha256'))[:12]}, not the blend being measured "
                                f"({str(blend_sha256)[:12]}); a hinge is bound to one candidate")
    reader = armprocess._Reader(repo_root)
    process = reader.document(manifest["arm_mechanics"], "process evidence", "af-arm-mechanics-process/1")
    hinge = process["hinge"]
    identity = process.get("identity") or {}
    sides = {}
    for side in SIDES:
        row = hinge["sides"][side]
        sides[side] = {key: [float(x) for x in row[key]] for key in ("hinge", "upper_direction", "forward")}
    binding = seal({
        "schema": SCHEMA,
        "definition": hinge.get("definition"),
        "frame": hinge.get("frame"),
        "lineage": (manifest.get("avatar") or {}).get("id"),
        "approved_lineage": identity.get("lineage"),
        "product": identity.get("product"),
        "anatomy_contract": identity.get("anatomy_contract"),
        "process": {"path": manifest["arm_mechanics"].get("path"), "sha256": manifest["arm_mechanics"].get("sha256")},
        "process_sha256": verified["process_sha256"],
        "hinge_sha256": provenance["hinge_sha256"],
        "candidate_sha256": verified["candidate_sha256"],
        "checkpoint_sha256": verified.get("checkpoint_sha256"),
        "blend_sha256": blend_sha256,
        "sides": sides,
    })
    return validate_binding(binding, expected_blend_sha256=blend_sha256)
