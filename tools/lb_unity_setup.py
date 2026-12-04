"""Emit the repo-owned Unity/VRChat setup for Lord Beeruz.

Everything a Unity session would otherwise carry as clicked-in editor
state -- the humanoid bone map, the Avatar Descriptor fields, the eye
look limits, the viseme names, the inventory to check after import --
derived from the frozen milestone reports and written to

    config/lb-unity1-avatar-setup.json

DERIVED, never typed. Every number here already exists in a frozen
report or in the export report; this only collects them and works out
the viewpoint. A hand-maintained copy would drift from the artefact
the first time anything changed, and drift in a viewpoint or a viseme
name is not visible until somebody is wearing the avatar.

    python tools/lb_unity_setup.py [--check]

``--check`` regenerates and compares instead of writing, so CI or a
later session can prove the committed file still matches the frozen
milestones.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from factory import visualapproval  # noqa: E402

#: The lineage's canonical chronicle id. The Lord Beeruz milestones are
#: the same avatar's history under its current id.
DEFAULT_AVATAR_ID = "lord-zyvrax"

WORK = REPO_ROOT / "builds" / "_work" / "lord-beeruz"
RETOPO_DIR = WORK / "0.2.0-pc-retopo"
RIG_DIR = WORK / "0.3.0-pc-rig"
FACE_DIR = WORK / "0.4.0-pc-face"
EXPORT_DIR = WORK / "0.5.0-unity-export"
TARGET = REPO_ROOT / "config" / "lb-unity1-avatar-setup.json"

#: The VRChat-supported editor. Not a preference -- an avatar built on
#: another Unity is refused by the SDK.
UNITY_VERSION = "2022.3.22f1"

#: Unity humanoid slots this rig deliberately leaves empty. A four
#: digit hand is the approved character; inventing a fifth finger to
#: fill Ring would change the silhouette Gary approved.
EMPTY_HUMANOID_SLOTS = ["LeftRingProximal", "LeftRingIntermediate",
                        "LeftRingDistal", "RightRingProximal",
                        "RightRingIntermediate", "RightRingDistal"]


def read(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing input report: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_entry(manifest: dict, repo_root=REPO_ROOT,
                 avatar_id=DEFAULT_AVATAR_ID) -> dict:
    """One frozen milestone, as CLAIMED and as it actually RESOLVES.

    A `FROZEN.json` written before this correction records
    `gate.verdict == "PASS"` for all three head gates, because
    `tools/lb_freeze.py` supplied that string from a command DEFAULT and
    not from any human. Copying it forward is how a Unity session came
    to be told a gate had been held.

    So the file's claim is kept -- it is real evidence of what was
    written, and rewriting history under `builds/` is forbidden -- and
    it is reported BESIDE the effective reading from canonical history.
    The three head gates each record themselves as "has not been held.
    VISUAL_PASS = PENDING"; `GATE-LB-VR1-VISUAL` is the one that WAS
    held, and it approves the LOOK of the PRE-RETOPOLOGY generated
    master only. Neither fact is widened here.
    """
    gate = manifest["gate"]["name"]
    resolved = visualapproval.resolve_gate(repo_root, avatar_id, gate)
    return {
        "gate": gate,
        "recorded_verdict": manifest["gate"]["verdict"],
        "effective_visual_approval": resolved["resolution"],
        "why": resolved["why"],
        "recorded_verdict_is_not_an_approval": (
            "the FROZEN.json string is what tools/lb_freeze.py wrote, "
            "and until this correction that tool defaulted --verdict to "
            "PASS. Only effective_visual_approval == VERIFIED_APPROVAL "
            "means a human approved these bytes."),
        "files": {k: v["sha256"] for k, v in manifest["files"].items()},
    }


def viewpoint(landmarks: dict, seating: dict) -> dict:
    """Where VRChat puts the camera, derived from the eyes.

    The midpoint of the two eyeball centres, pushed forward along the
    eyes' own aim by one eyeball radius so the viewpoint sits at the
    front of the eye rather than inside the skull. VRChat measures this
    in avatar-local metres from the root.
    """
    left = landmarks["eyes"]["Left"]["centre"]
    right = landmarks["eyes"]["Right"]["centre"]
    centre = [(a + b) / 2.0 for a, b in zip(left, right)]
    aim_l = landmarks["eyes"]["Left"]["forward"]
    aim_r = landmarks["eyes"]["Right"]["forward"]
    aim = [(a + b) / 2.0 for a, b in zip(aim_l, aim_r)]
    length = sum(v * v for v in aim) ** 0.5
    aim = [v / length for v in aim]
    radius = float(seating["Left"]["eyeball_radius_mm"]) / 1000.0
    position = [round(c + a * radius, 6) for c, a in zip(centre, aim)]
    return {
        "position_xyz_m": position,
        "derived_from": {
            "eye_centre_midpoint": [round(v, 6) for v in centre],
            "mean_eye_aim": [round(v, 6) for v in aim],
            "eyeball_radius_m": round(radius, 6),
        },
        "why": "the midpoint of the eyeball centres pushed forward one "
               "eyeball radius, so the camera sits at the front of the "
               "eye and not inside the head",
        "confirm_in_headset": "a viewpoint is finally judged by wearing "
                              "it; this is a measured starting value, "
                              "not a result",
    }


def build() -> dict:
    landmarks = read(FACE_DIR / "f0_landmarks.json")
    final = read(FACE_DIR / "f5_finalize.json")
    qa = read(FACE_DIR / "f2_qa.json")
    armature = read(RIG_DIR / "g1_armature.json")
    export = read(EXPORT_DIR / "u0_export.json")

    frozen = {}
    for directory in (RETOPO_DIR, RIG_DIR, FACE_DIR):
        manifest = json.loads(
            (directory / "FROZEN.json").read_text(encoding="utf-8"))
        frozen[manifest["avatar_version"]] = frozen_entry(manifest)

    trip = export["round_trip"]
    eye_limits = final["eye_look_limits"]
    vrchat = final["vrchat_readiness"]

    return {
        "schema": "lb-unity1-avatar-setup/1",
        "what": "Repo-owned Unity and VRChat setup for the approved "
                "Lord Beeruz PC avatar. Generated by "
                "tools/lb_unity_setup.py from the frozen milestone "
                "reports; do not hand-edit.",
        "provenance": {
            "frozen": frozen,
            "export": {
                "file": Path(export["export"]["path"]).name,
                "sha256": export["export"]["sha256"],
                "bytes": export["export"]["bytes"],
                "content_fingerprint": export["content_fingerprint"],
                "blender": export["export"]["blender"],
                "byte_reproducible": export["determinism"]["byte_identical"],
                "content_reproducible":
                    export["determinism"]["content_identical"],
            },
        },
        "environment": {
            "unity": UNITY_VERSION,
            "project_kind": "VCC / VPM Avatar project (not the legacy "
                            "unitypackage SDK)",
            "required_packages": ["com.vrchat.base", "com.vrchat.avatars"],
            "package_versions": "UNKNOWN -- must be read from the real "
                                "project's vpm-manifest.json and recorded "
                                "verbatim, never assumed",
        },
        "model_import": {
            "rig": "Humanoid",
            "avatar_definition": "Create From This Model",
            "scale_factor": 1.0,
            "convert_units": True,
            "import_blendshapes": True,
            "import_cameras": False,
            "import_lights": False,
            "import_visibility": False,
            "weld_vertices": False,
            "legacy_blendshape_normals": False,
            "why_weld_off": "welding would merge vertices the approved "
                            "topology keeps apart and silently change "
                            "the triangle count",
            "expected_after_import": {
                "meshes": trip["mesh_count"],
                "vertices": trip["total_vertices"],
                "triangles": trip["total_triangles"],
                "materials": trip["materials"],
                "bones": trip["bone_count"],
                "height_m": export["height_m"],
            },
        },
        "humanoid": {
            "bones_present": sorted(armature["bones"]),
            "bone_count": len(armature["bones"]),
            "naming": "already Unity humanoid convention, so Unity's "
                      "automatic mapping should resolve every slot "
                      "without a manual pass",
            "finger_mapping": armature["finger_mapping"],
            "empty_slots": EMPTY_HUMANOID_SLOTS,
            "four_digit_rule": "four digits is the APPROVED character. "
                               "The Ring slots stay empty; do not invent "
                               "a fifth finger to fill them.",
            "optional_bones_mapped": ["LeftToes", "RightToes", "LeftEye",
                                      "RightEye", "Jaw", "UpperChest"],
            "non_humanoid_chains": {
                "ears": ["LeftEar1", "LeftEar2", "RightEar1", "RightEar2"],
                "tail": [f"Tail{n}" for n in range(1, 7)],
                "note": "deformation only in this milestone -- no "
                        "PhysBones yet",
            },
        },
        "avatar_descriptor": {
            "view_position": viewpoint(landmarks, qa["eyelid_seating"]),
            "lip_sync": {
                "mode": "Viseme Blend Shape",
                "face_mesh": vrchat["viseme_detection"]["mesh"],
                "visemes": vrchat["viseme_detection"]["names"],
                "order": vrchat["viseme_detection"]["index_order"],
                "auto_detect_should_work": True,
                "why": "VRChat matches on the 'vrc.v_<name>' spelling, "
                       "which is what these are called",
            },
            "eye_look": {
                "eyes": {"left": "LeftEye", "right": "RightEye"},
                "rotation_convention":
                    vrchat["eye_bones"]["rotation_convention"],
                "limits_degrees":
                    eye_limits["recommended_descriptor_values"],
                "limits_are_a_starting_point":
                    eye_limits["how_the_recommendation_is_derived"],
                "measured_aperture_degrees":
                    eye_limits["aperture_tighter_eye"],
                "eyelids": {
                    "type": "Blendshapes",
                    "mesh": vrchat["eyelids"]["mesh"],
                    "blink": vrchat["eyelids"]["blink"],
                    "looking_up": vrchat["eyelids"]["looking_up"],
                    "looking_down": vrchat["eyelids"]["looking_down"],
                },
                "simulated_not_hardware":
                    "VRChat Eye Look drives these bones procedurally. "
                    "It is not eye tracking, and nothing here claims a "
                    "headset is reporting a gaze.",
            },
        },
        "blendshapes": {
            "face_mesh": vrchat["viseme_detection"]["mesh"],
            "counts": {name: len(data["shape_keys"])
                       for name, data in sorted(trip["meshes"].items())},
            "atomic_face_tracking_layer":
                sorted(final["shape_layers"]
                       ["atomic_unified_expressions"]),
            "baked_visemes": final["shape_layers"]["baked_visemes"],
            "baked_eye_look": final["shape_layers"]["baked_eye_look"],
            "baked_expressions": final["shape_layers"]["baked_expressions"],
            "companion_rule":
                "the lower teeth and the tongue carry identically-named "
                "shapes, so one parameter drives all three meshes",
        },
        "out_of_scope_for_lb_unity1": [
            "custom FX controller beyond proving base operation",
            "expression menu and parameters",
            "PhysBones", "graffiti", "Quest derivative",
            "public upload", "body and clothing correctives",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="compare against the committed file instead "
                             "of writing it")
    args = parser.parse_args()

    payload = json.dumps(build(), indent=2, sort_keys=True) + "\n"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    if args.check:
        if not TARGET.is_file():
            print(json.dumps({"ok": False,
                              "reason": f"missing {TARGET}"}, indent=2))
            return 1
        current = TARGET.read_text(encoding="utf-8")
        same = current == payload
        print(json.dumps({
            "ok": same,
            "file": TARGET.as_posix(),
            "sha256": digest,
            "reason": None if same else
            "the committed setup no longer matches the frozen reports; "
            "re-run without --check and review the diff",
        }, indent=2))
        return 0 if same else 1

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    # write_bytes: Path.write_text emits CRLF on Windows and
    # .gitattributes pins LF, so a text write makes this file read
    # dirty forever and moves its digest under --check.
    TARGET.write_bytes(payload.encode("utf-8"))
    print(json.dumps({"ok": True, "file": TARGET.as_posix(),
                      "bytes": len(payload), "sha256": digest}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
