"""Every sweep the motion contract requires, in one Blender run.

WHY ONE RUN AND NOT FOUR. A certificate binds its evidence to a
GENERATION -- the sha256 of the master it was measured on -- and
refuses a certificate whose sweeps come from more than one. Running
each harness in its own Blender process would make that binding a
matter of the operator remembering to point all of them at the same
blend. Here it cannot be otherwise: one file is opened, every harness
measures it, and the generation is stamped once.

WHAT THIS WRITES, into the evidence directory `certify-motion` reads:

    arm_*.json, arm_sweep_summary.json   the arm and wrist sweeps
    hand_curl_graded.json                the graded curl, out and back
    hand_gestures.json                   VRChat's eight gestures
    hand_opposition.json                 pinch / grip / object hold
    facts.json                           what the sweeps do not measure
    articulation.json                    the motion fingerprint's input

THE SCENE IS NEVER SAVED. Every harness restores the pose it found and
this script opens the blend read-only; a probe that writes its own
measurement back into the master is a probe that changed the thing it
measured.

Run through `tools/lb_motion.py`, which resolves the promoted master
and its sha for you rather than trusting a path typed twice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# BEFORE THE FIRST PACKAGE IMPORT. Blender runs a `--python` script
# with the SCRIPT's directory on `sys.path`, not the repository's, so
# `blender_scripts.authoring.motion` is not importable until this
# happens. The same three lines `motion.common` runs, for the same
# reason, and they have to be here too because they run there too
# late: importing the package is what needs the path.
REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.motion import common as motion_common  # noqa: E402
from blender_scripts.authoring.motion import deform as deform_mod  # noqa: E402
from factory.motion import sweep as sweep_mod  # noqa: E402

try:                                              # pragma: no cover
    import bpy
except ImportError:                               # pragma: no cover
    bpy = None


def _open(blend: Path):
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)


def _armature(name=None):
    if name:
        found = bpy.data.objects.get(name)
        if found is None:
            raise SystemExit(f"REFUSED: no armature named {name!r}")
        return found
    armatures = [obj for obj in bpy.data.objects
                 if obj.type == "ARMATURE"]
    if len(armatures) != 1:
        raise SystemExit(
            f"REFUSED: {len(armatures)} armatures in this scene; name "
            f"the one to sweep with --armature")
    return armatures[0]


def articulation_input(anatomy, armature, skin, repo_root) -> dict:
    """What the motion fingerprint is computed over.

    ORDER IS PART OF THE IDENTITY for `bone_paths`: Unity's humanoid
    retargeter reads a skeleton array, and two rigs carrying the same
    bones in a different order are not the same rig to it. So the
    bones are recorded in the armature's own order and never sorted.

    WEIGHTS ARE THE HAND'S ONLY. The fingerprint governs whether a
    physical attestation carries forward, and the question it answers
    is whether ARTICULATION changed. Every skinned vertex on the body
    would make a torso edit invalidate a headset test of the hands,
    and would put a 28,000-row table in every certificate.
    """
    bones = list(armature.data.bones)
    rest = {bone.name: [round(value, 6)
                        for row in bone.matrix_local for value in row]
            for bone in bones}
    # BONE -> WEIGHT, and every influence, unfiltered.
    # `fingerprint._quantised_weights` has its own policy for what is
    # too small to matter and applies it to a MAPPING; handing it a
    # list of pairs raised, and pre-filtering at the visibility floor
    # would have decided that question twice, in two places, at two
    # different thresholds.
    weights = {str(index): {name: float(weight)
                            for name, weight in skin.influences[index]}
               for index in skin.hand_vertices}
    adjacency = []
    seen = set()
    for edge in skin.mesh.data.edges:
        a, b = edge.vertices
        left, right = skin.labels[a], skin.labels[b]
        if left is None or right is None or left == right:
            continue
        pair = tuple(sorted([f"{left[0]}:{left[1]}",
                             f"{right[0]}:{right[1]}"]))
        if pair not in seen:
            seen.add(pair)
            adjacency.append(list(pair))
    return {
        "bone_paths": [bone.name for bone in bones],
        "rest_matrices": rest,
        "weights": weights,
        "digit_adjacency": adjacency,
        # SLOT -> BONE, not a bare list. Which rig bone fills which
        # Humanoid slot IS the articulation: two rigs that map the
        # same slots to different bones retarget differently, and a
        # list of slot names cannot see that.
        "humanoid_slots": _slot_bones(anatomy),
        "unmapped_slots": list(anatomy.contract.unmapped_slots(
            repo_root)),
    }


def _slot_bones(anatomy) -> dict:
    """Humanoid slot -> the rig bone that fills it, from the contract."""
    out = {}
    for side in anatomy.sides:
        for digit in anatomy.contract.data["hands"]["digits"]:
            if not digit.get("physical", True):
                continue
            if "sides" in digit and side not in digit["sides"]:
                continue
            slot_template = digit.get("humanoid_slot")
            if not slot_template:
                continue
            bone_template = (digit.get("bone_name")
                             or "{side}{name}{joint}")
            for joint in digit["joints"]:
                fields = {"side": side, "name": digit["name"],
                          "joint": joint}
                out[slot_template.format(**fields)] = \
                    bone_template.format(**fields)
    return out


def unmeasured_by_sweeps(anatomy, armature, skin) -> dict:
    """The facts no POSE can produce, measured on the same rig anyway.

    Three kinds, and each of them is a fact about the artefact rather
    than about a pose:

      * WEIGHTING AND TOPOLOGY -- stray vertices, cross-digit and
        cross-hand influence, non-manifold edges. True of the rig in
        every pose, so measuring them per pose would report the same
        number forty times.

      * THE VISEMES, counted on the shell that carries them.

      * THE PER-DIGIT AND PROTECTED-REGION COUNTS, which are what a
        derivative's density and protection fractions are measured
        AGAINST. On a master they are the reference itself; recording
        them here is what lets a derivative be scored later without
        re-opening this blend.
    """
    facts = {"hands": dict(skin.static_facts())}
    facts["hands"].pop("strays", None)
    facts["budget"] = deform_mod.platform_budget(armature)
    facts["reference"] = {
        "digit_vertex_counts": deform_mod.digit_vertex_counts(skin),
        "protected_region_triangles":
            deform_mod.protected_region_counts(skin),
        "visemes": deform_mod.viseme_count(skin.mesh),
        "body_vertices": len(skin.mesh.data.vertices),
        "why": "the counts a platform derivative's density and "
               "protection fractions are measured against. They are "
               "the master's own numbers; a derivative divides by "
               "them and this is where it reads them from.",
    }
    return facts


def _read_reference(path):
    """The master's `reference` block, for a derivative to divide by.

    Refuses loudly on a path that does not resolve: a derivative
    scored against a reference nobody could read would silently
    become a master scored against itself, and read as a pass.
    """
    if not path:
        return None
    found = Path(path)
    if not found.is_file():
        raise SystemExit(
            f"REFUSED: no reference facts at {found}. A derivative "
            f"scored against a reference that is not there would be "
            f"scored against ITSELF, and would report that it kept "
            f"100% of its own geometry.")
    data = json.loads(found.read_text(encoding="utf-8"))
    return data.get("reference") or data


def run(blend: Path, avatar_id: str, out_dir: Path, generation: str,
        armature_name=None, repo_root=None, reference=None,
        platform="pc", mobile_budget=False, manifest_path=None,
        lineage=None, hinge_binding=None, hinge_binding_sha256=None) -> dict:
    """`avatar_id` is the ANATOMY avatar (whose contract is loaded).
    `lineage` and `manifest_path` are the CANDIDATE, kept separate so
    the eye sweep reads the candidate's own descriptor; see
    `factory.motion.sweep.check_sweep_identity`."""
    from blender_scripts.authoring.motion import arm_sweep
    from blender_scripts.authoring.motion import eye_sweep
    from blender_scripts.authoring.motion import hand_sweep

    repo_root = Path(repo_root or motion_common.REPO_ROOT)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _open(Path(blend))
    # WHICH CHARACTER IS OPEN, inspected in this very scene (read-only; nothing is changed) with the identity contract's own assertion. Recorded under `facts.identity`, the key the
    # certificate's subject check already reads, so the certificate can say whether it describes the named character instead of "SUBJECT_UNVERIFIED: nothing in the evidence names
    # its subject". It is a RECORD, never a refusal here: a finding reaches the certificate as SUBJECT_REFUSED. Taken before the eye sweep re-opens the blend (a plain dict survives that).
    from blender_scripts.authoring import identity_subject
    subject = identity_subject.identify(avatar_id, repo_root=Path(repo_root or motion_common.REPO_ROOT))
    anatomy = motion_common.Anatomy.load(avatar_id, repo_root)
    armature = _armature(armature_name)
    mesh = deform_mod.body_mesh()
    if mesh is None:
        raise SystemExit("REFUSED: no mesh in this blend to measure")
    skin = deform_mod.HandSkin(anatomy, armature, mesh)
    static = skin.static_facts()
    static.pop("strays", None)

    def measure_curl(_side, _digit, grade, _leg):
        row = dict(static)
        row.update(skin.measure(at_rest=(float(grade) == 0.0)))
        return row

    def measure_gesture(_side, gesture, _closed):
        row = dict(static)
        row.update(skin.measure(
            at_rest=(gesture in ("neutral", "open")),
            is_fist=(gesture == "fist")))
        return row

    def measure_probe(_side, _probe, _closed):
        # NEITHER AT REST NOR A FIST. `distal_gap_mm` is a rest
        # measurement and `worst_cross_digit_aspect` is a fist one --
        # the two facts `HandSkin.measure` scopes on purpose -- and an
        # opposition probe is neither pose. Claiming either from here
        # would file one pose's number under another pose's question.
        row = dict(static)
        row.update(skin.measure())
        return row

    eye = armature.data.bones.get("LeftEye")
    eye_height = float((armature.matrix_world
                        @ eye.head_local).z) if eye else None
    # NAMES, NOT REFERENCES. The eye sweep re-opens the blend and
    # every Blender object handle taken before it becomes a
    # ReferenceError the moment it is touched -- including in the
    # return value, which is where this was found.
    armature_name_used = armature.name
    mesh_name_used = mesh.name

    arms = arm_sweep.run(avatar_id, out_dir, generation,
                         armature.name, eye_height, repo_root,
                         hinge_binding=hinge_binding,
                         hinge_binding_sha256=hinge_binding_sha256)
    curl = hand_sweep.run(avatar_id, out_dir, generation,
                          armature.name, repo_root,
                          measure=measure_curl)
    gestures = hand_sweep.run_gestures(avatar_id, out_dir, generation,
                                       armature.name, repo_root,
                                       measure=measure_gesture)
    opposition = hand_sweep.run_opposition(avatar_id, out_dir,
                                           generation, armature.name,
                                           repo_root,
                                           measure=measure_probe)

    facts = unmeasured_by_sweeps(anatomy, armature, skin)
    articulation = articulation_input(anatomy, armature, skin,
                                      repo_root)

    # WHAT THE PIPELINE PRESERVED. Four required gates divide by a
    # number belonging to the MASTER, so all four need a reference.
    # Given none, the artefact is its own -- which is what a master
    # is -- and `reference_is` records that so nobody reads a self
    # comparison as a derivative check.
    reference_facts = _read_reference(reference) or facts["reference"]
    facts["derivative"] = sweep_mod.compare_to_reference(
        facts["reference"], reference_facts)
    facts["derivative"]["reference_is"] = (
        Path(reference).as_posix() if reference
        else "the artefact itself (this is a master)")
    # THE BUDGET IS A MOBILE PROPERTY, not merely a derivative one.
    # `quest_good_budget` is a Quest tier, and the Windows derivative
    # is 58,514 triangles across six renderers BY DESIGN -- folding
    # its counts in would fail a PC build against a mobile ceiling
    # that the contract's own tolerance says applies "for an Android
    # derivative". So the numbers are always recorded under `budget`,
    # and only a platform that declares a mobile budget promotes them
    # to the facts the gate reads.
    if reference and mobile_budget:
        facts["derivative"].update(facts["budget"])
    facts["hands"].update(sweep_mod.new_bridges(
        articulation["digit_adjacency"],
        reference_facts.get("digit_adjacency")
        if reference else articulation["digit_adjacency"]))
    facts["reference"]["digit_adjacency"] = articulation[
        "digit_adjacency"]

    # THE EYE SWEEP RUNS LAST AND IT RE-OPENS THE BLEND. `c6_eye_probe.
    # survey` starts by loading the file, which throws away every
    # object reference built above -- so everything that depends on
    # `skin` is computed before this line, and nothing after it may
    # touch the mesh.
    eyes = eye_sweep.run(avatar_id, out_dir, blend, generation,
                         repo_root, platform=platform,
                         manifest_path=manifest_path, lineage=lineage,
                         fallback_shell=mesh_name_used)

    facts["identity"] = subject
    facts["generation"] = generation
    facts["measured_by"] = ("blender_scripts/authoring/motion/"
                            "run_sweeps.py")
    facts["blend"] = Path(blend).as_posix()
    (out_dir / "facts.json").write_text(
        json.dumps(facts, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    (out_dir / "articulation.json").write_text(
        json.dumps(articulation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    # WHAT A DERIVATIVE IS COMPARED AGAINST. Written for every
    # artefact including the master, because parity needs both sides:
    # `_behavioural_parity` returns None when either is missing, and
    # None is a refusal, not a pass.
    every = [json.loads(path.read_text(encoding="utf-8"))
             for path in sorted(out_dir.glob("*.json"))
             if path.name not in ("facts.json", "articulation.json",
                                  "outcomes.json",
                                  "negative-controls.json")]
    (out_dir / "outcomes.json").write_text(
        json.dumps(sweep_mod.outcomes(
            [row for row in every if isinstance(row, dict)
             and row.get("sweep")]),
            indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    return {
        "stage": "run_sweeps",
        "blend": Path(blend).as_posix(),
        "generation": generation,
        "out_dir": out_dir.as_posix(),
        "armature": armature_name_used,
        "mesh": mesh_name_used,
        "eye_height_m": round(eye_height, 5) if eye_height else None,
        "sweeps_written": sorted(
            path.name for path in out_dir.glob("*.json")),
        "arm_facts": arms["facts"]["arms"],
        "hand_curl_facts": curl["facts"]["hands"],
        "hand_gesture_facts": gestures["facts"]["hands"],
        "hand_opposition_facts": opposition["facts"]["hands"],
        "eye_facts": eyes["facts"]["eyes"],
        "static_facts": static,
        "reference": facts["reference"],
    }


def main(argv=None):                              # pragma: no cover
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    parser = argparse.ArgumentParser(prog="run_sweeps")
    parser.add_argument("--blend", required=True)
    parser.add_argument("--avatar",
                        help="DEPRECATED alias of --anatomy-avatar, "
                             "kept for old callers. It is the ANATOMY "
                             "avatar, never the candidate.")
    parser.add_argument("--anatomy-avatar",
                        help="the avatar whose anatomy contract is "
                             "loaded (e.g. lord-z).")
    parser.add_argument("--lineage",
                        help="the CANDIDATE lineage / manifest avatar "
                             "id (e.g. lord-z-arm-v4). Checked against "
                             "the manifest's own avatar.id.")
    parser.add_argument("--manifest",
                        help="path to the CANDIDATE manifest whose "
                             "descriptor (eye_look) governs the eyes.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--generation", required=True)
    parser.add_argument("--armature")
    parser.add_argument("--reference",
                        help="the MASTER's facts.json. A derivative's "
                             "density and protection fractions divide "
                             "by the master's counts; without this "
                             "the artefact is its own reference, "
                             "which is only correct for a master.")
    parser.add_argument("--platform", default="pc",
                        help="which `platform_builds` override to "
                             "resolve the descriptor through. The two "
                             "platforms do not name the same meshes.")
    parser.add_argument("--mobile-budget", action="store_true",
                        help="this platform is scored against a "
                             "mobile triangle/renderer tier. A PC "
                             "build is not, and folding its counts in "
                             "would fail it against a ceiling that "
                             "was never meant for it.")
    parser.add_argument("--hinge-binding",
                        help="the sealed af-elbow-hinge-binding/1 json of the candidate being swept (written by tools/lb_motion.py from the "
                             "verified arm-process record). The arm sweep poses and scores the elbow about THIS hinge.")
    parser.add_argument("--hinge-binding-sha256",
                        help="the binding_sha256 the launcher sealed")
    args = parser.parse_args(argv)
    if bool(args.hinge_binding) != bool(args.hinge_binding_sha256):
        raise SystemExit("REFUSED: --hinge-binding and --hinge-binding-sha256 travel together")
    hinge_binding = (json.loads(Path(args.hinge_binding).read_text(encoding="utf-8"))
                     if args.hinge_binding else None)
    anatomy_avatar = args.anatomy_avatar or args.avatar
    if not anatomy_avatar:
        raise SystemExit("REFUSED: --anatomy-avatar is required")
    if args.avatar and args.anatomy_avatar and \
            args.avatar != args.anatomy_avatar:
        raise SystemExit(
            f"REFUSED: --avatar {args.avatar!r} and --anatomy-avatar "
            f"{args.anatomy_avatar!r} disagree; --avatar is only an "
            f"alias of the latter.")
    if bool(args.lineage) != bool(args.manifest):
        raise SystemExit(
            "REFUSED: --lineage and --manifest travel together; the "
            "lineage is verified against the manifest it names.")
    try:
        result = run(Path(args.blend), anatomy_avatar, Path(args.out),
                     args.generation, args.armature,
                     reference=args.reference, platform=args.platform,
                     mobile_budget=args.mobile_budget,
                     manifest_path=args.manifest, lineage=args.lineage,
                     hinge_binding=hinge_binding,
                     hinge_binding_sha256=args.hinge_binding_sha256)
    except sweep_mod.SweepConfigError as exc:
        raise SystemExit(str(exc))
    print("<<<LBMOTION>>>"
          + json.dumps(result, indent=2, sort_keys=True)
          + "<<<END>>>")


if __name__ == "__main__":                        # pragma: no cover
    main()
