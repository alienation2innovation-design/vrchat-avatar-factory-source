"""The eyes, measured against the descriptor that actually drives them.

SEVEN OF THE CONTRACT'S REQUIRED GATES ARE ABOUT EYES, and until this
existed the generic harness measured none of them: `arm_sweep` poses
chains and `hand_sweep` poses digits, and an avatar that had not been
through Lord Zyvrax's own correction wave had no eye evidence at all.

WHAT IT REUSES, AND WHY THAT IS NOT A SHORTCUT. `c6_eye_probe.survey`
is the factory's only eye measurement -- rest divergence, socket wall,
recession, iris direction, the ball's centroid against its pivot, and
the lid shapes the descriptor names. Rewriting it would produce a
second set of eye numbers with nothing to say which was right. So it
is CALLED, with the two avatar-specific things it used to read from
one hard-coded manifest -- the gaze limits and the sides -- passed in
from this avatar's own contract and descriptor.

WHAT IS STILL NOT GENERIC, said plainly rather than implied: the
survey resolves an eyeball object per side by a naming rule of its
own, and the bone it measures is `<side>Eye`. Both hold for the
archetype this contract describes and neither is read from the
contract yet. An avatar whose eye bones are named differently will get
`missing_bone` rows, which report UNMEASURED -- not a wrong number.

GAZE LIMITS ARE AN INPUT, NOT A RESULT. `worst_outward_deg` is the
rest divergence PLUS the descriptor's outer limit, because VRChat's
Eye Look rotates from the rest pose and does not correct it. Change
the limits in the manifest and this measurement changes; that is
correct, and it is why the limits travel in the report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.motion import common as motion_common  # noqa: E402
from factory.motion import sweep as sweep_mod  # noqa: E402


def descriptor_for(repo_root, avatar_id: str, platform="pc",
                   manifest_path=None) -> dict:
    """This candidate's descriptor, for THIS platform.

    RESOLVED THROUGH `platform_builds`, because the two builds do not
    name the same meshes. Lord Zyvrax's PC shell is `Beeruz_Body` and
    his Quest derivative merges everything into `Zyvrax_Avatar`, and
    reading the top-level descriptor for an Android artefact asked the
    survey for an object that is not in the file: it returned
    `missing_object`, the sweep wrote zero samples, and seven eye
    gates went UNMEASURED on a derivative whose eyes are perfectly
    present. The manifest already carries the override; this is what
    reads it.

    WHICH MANIFEST IS NOT THE ANATOMY'S. `avatar_id` used to be the
    anatomy contract's avatar (`lord-z`) and the file read was
    `manifests/lord-z.json`, so a candidate whose own manifest ships
    eye look DISABLED was measured against the product manifest's
    enabled descriptor. `manifest_path` names the candidate's manifest;
    without it the legacy `manifests/<avatar_id>.json` is read, and the
    report says so.
    """
    path = Path(manifest_path) if manifest_path else (
        Path(repo_root) / "manifests" / f"{avatar_id}.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    return sweep_mod.descriptor_from_manifest(data, platform)


def _scrub_survey_for_disabled_eye_look(survey: dict) -> dict:
    """The survey was asked with placeholder limits (it needs some), so
    everything derived from them is removed rather than left to be read
    as a measurement."""
    survey["limits"] = None
    survey["gaze_envelope"] = {}
    survey["limits_not_applicable"] = (
        "eye_look is disabled in the candidate's descriptor: the "
        "survey ran with placeholder limits to measure geometry, and "
        "every value derived from them was removed")
    for row in (survey.get("sides") or {}).values():
        for shape in ((row or {}).get("lid_follow") or {}).values():
            if isinstance(shape, dict) and shape.get("present"):
                shape["driven_by_descriptor"] = False
                for key in ("limit_deg", "required_travel_mm",
                            "fraction_of_required"):
                    shape[key] = None
    return survey


def run(avatar_id, out_dir, blend, generation=None, repo_root=None,
        shell_name=None, platform="pc", manifest_path=None,
        lineage=None, fallback_shell=None):
    """`avatar_id` is the ANATOMY avatar. `lineage` and `manifest_path`
    are the CANDIDATE, and travel separately; given a lineage the two
    are checked against each other and a mismatch is refused."""
    from blender_scripts.authoring.lb_correct import c6_eye_probe

    repo_root = Path(repo_root or REPO_ROOT)
    anatomy = motion_common.Anatomy.load(avatar_id, repo_root)
    manifest_file = Path(manifest_path) if manifest_path else (
        repo_root / "manifests" / f"{lineage or avatar_id}.json")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    identity = None
    if lineage:
        identity = sweep_mod.check_sweep_identity(
            manifest, lineage, avatar_id,
            anatomy_path=anatomy.contract.path,
            anatomy_contract=anatomy.contract.data)
    descriptor = sweep_mod.descriptor_from_manifest(manifest, platform)
    plan = sweep_mod.eye_plan(descriptor, fallback_shell=fallback_shell)
    shell = shell_name or plan["shell"]
    if not shell:
        raise SystemExit(
            "REFUSED: no eye shell mesh is named by the descriptor and "
            "none was supplied; nothing to survey.")
    # A disabled descriptor has no limits; the survey needs SOME, and
    # its own default is another avatar's. Zeros are placeholders whose
    # derived values are scrubbed below, never a measurement.
    limits = plan["limits"] if plan["enabled"] else {
        "up": 0.0, "down": 0.0, "inner": 0.0, "outer": 0.0}

    survey = c6_eye_probe.survey(Path(blend), shell, True,
                                 limits=limits,
                                 sides=list(anatomy.sides))
    if not plan["enabled"]:
        _scrub_survey_for_disabled_eye_look(survey)
    facts = sweep_mod.analyse_eye_survey(survey)
    facts = sweep_mod.withhold_limit_facts(facts, plan)
    facts["descriptor_limits"] = plan["limits"]
    facts["eye_look_enabled"] = plan["enabled"]
    facts["shell"] = shell
    facts["shell_source"] = ("argument" if shell_name
                             else plan["shell_source"])
    facts["platform"] = platform
    facts["descriptor_manifest"] = manifest_file.as_posix()
    facts["lineage"] = lineage
    facts["anatomy_avatar"] = avatar_id
    facts["gates_independent_of_descriptor"] = list(
        sweep_mod.EYE_GATES_DESCRIPTOR_INDEPENDENT)
    facts["gates_reading_descriptor_limits"] = list(
        sweep_mod.EYE_GATES_DESCRIPTOR_LIMITS)
    if survey.get("missing_object"):
        facts["missing_object"] = survey["missing_object"]

    # ONE SAMPLE PER SIDE. A sweep with no samples is reported as
    # `ran_but_empty` and never satisfies its requirement, and these
    # rows are what a later comparison against a derivative reads.
    samples = []
    for side, row in sorted((survey.get("sides") or {}).items()):
        samples.append({"pose": "eye.rest_and_limits", "side": side,
                        "rest_gaze": (row or {}).get("rest_gaze"),
                        "bone": (row or {}).get("bone"),
                        "eyeball": (row or {}).get("eyeball"),
                        "envelope": (survey.get("gaze_envelope")
                                     or {}).get(side)})

    report = motion_common.sweep_report(
        "eye.rest_and_limits", samples, facts,
        measured_by="blender_scripts/authoring/motion/eye_sweep.py",
        generation=generation, section="eyes")
    report["survey"] = survey
    report["identity"] = identity
    motion_common.write_report(Path(out_dir) / "eye_sweep.json",
                               report)
    return {"report": report, "facts": {"eyes": facts},
            "survey": survey}
