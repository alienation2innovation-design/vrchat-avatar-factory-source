# tools/af/preserve_states.py
"""Generate the Lord Z product/inspection state declarations from real
motion sources, and run Gary's local-console review of the exact digest.

Every rotation is READ from code or a contract; every PhysBone limit is an
explicit authored PROPOSAL; the first-person origin is read from the probe
package's eye-class faces and is never typed. The probe's classifier emits
no eye class (`classify_colours` has no eye rule), so the eye faces are
SELECTED GEOMETRICALLY from the `cloth_green` faces by
`factory.preserve.eyes` (Candidate L, Gary's ruling 2026-09-22) -- never by
a colour threshold -- and every measurement that selection rests on is
recorded in the declaration under `landmarks.eyes`. `mouth_line` stays
UNKNOWN. The declaration is PROPOSED until Gary answers
`APPROVE_STATES <challenge>` at his own console with
`--record-review --interactive`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from factory.motion import poseproof  # noqa: E402
from factory.preserve import eyes, formats, states  # noqa: E402
from factory.preserve.refusals import Refused  # noqa: E402

TORSO_BONES = ("Hips", "Spine", "Chest", "UpperChest")
TAIL_BONES = ("Tail1", "Tail2", "Tail3", "Tail4")
ARM_COMPONENTS = ["upper-arms-elbows", "forearms-wrists", "hands-digits"]
ROLE_BONES = {"upper": ("LeftUpperArm", "RightUpperArm"), "lower": ("LeftLowerArm", "RightLowerArm"),
              "hand": ("LeftHand", "RightHand")}
EYE_CLASS = eyes.EYE_CLASS          # lb_retopo.common.MAT_CLASSES index of "eye" (4)
RULES_PATH = "contracts/preserve/lord-z/ownership-rules.json"
VIEWS = [("close_front", [0, -1, 0], 0.3), ("close_back", [0, 1, 0], 0.3), ("close_left", [1, 0, 0], 0.3),
         ("close_right", [-1, 0, 0], 0.3), ("far_front", [0, -1, 0], 2.0), ("far_back", [0, 1, 0], 2.0)]


def _sample_motion_axis(head, tail) -> list[float]:
    """`body_core.sample_motion`'s rule: cross(tail - head, -y), (1,0,0) when degenerate."""
    axis = np.cross(np.asarray(tail, dtype=np.float64) - np.asarray(head, dtype=np.float64),
                    np.array([0.0, -1.0, 0.0]))
    if np.linalg.norm(axis) < 1e-9:
        axis = np.array([1.0, 0.0, 0.0])
    return (axis / np.linalg.norm(axis)).tolist()


def _edges(F: np.ndarray) -> np.ndarray:
    return np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)


def pose_library() -> tuple[dict, list[dict]]:
    """The rest pose and every posable `poseproof.POSE_SPECS` entry.

    A cardinal axis (`X`/`Y`/`Z`) is emitted as `bone_rotations` on the
    role's bone per side; a contract axis is emitted as a `channels` entry
    resolved at evaluation time by the component whose rig carries the
    chain. A spec whose `rest_equivalent` is true IS the rest pose (tpose,
    open_hand, ...): it is recorded on `rest` and never emitted as a pose
    with no rotation, which `states.load_product_states` refuses.
    """
    rest_equivalents = [k for k, s in poseproof.POSE_SPECS.items() if s.rest_equivalent]
    rest = {"id": "rest", "bone_rotations": {}, "applies_to": ["*"],
            "source": "rest pose; factory.motion.poseproof.POSE_SPECS rest-equivalents: "
                      + ", ".join(rest_equivalents)}
    poses = []
    for pid, spec in poseproof.POSE_SPECS.items():
        if spec.rest_equivalent:
            continue
        rots, chans = {}, []
        for c in spec.channels:
            if c.axis in poseproof.CARDINAL:
                vec = [0.0, 0.0, 0.0]
                vec[poseproof.CARDINAL[c.axis]] = 1.0
                for bone in ROLE_BONES.get(c.role, ()):
                    rots[bone] = [*vec, float(c.degrees)]
            else:
                chans.append({"role": c.role, "axis_ref": c.axis, "degrees": float(c.degrees)})
        poses.append({"id": f"pose:{pid}", "bone_rotations": rots, "channels": chans,
                      "applies_to": list(ARM_COMPONENTS),
                      "source": f"factory.motion.poseproof.POSE_SPECS[{pid!r}]"})
    return rest, poses


def motion_poses(V: np.ndarray, F: np.ndarray, foundation: dict) -> list[dict]:
    """`motion:<bone>` for the torso and tail bones `body_core.component_bones`
    places on the probe: the exact unit axis of `sample_motion`'s rule at
    30 degrees, applied to the owning component only (Option A)."""
    from blender_scripts.authoring.lord_z import body_core as BC
    regions = BC.region_masks(V, _edges(F), foundation)
    poses = []
    for comp, names, applies in (("torso-back-pelvis", TORSO_BONES, ["torso-back-pelvis"]),
                                 ("tail", TAIL_BONES, ["tail"])):                       # Option A
        placed = {b["name"]: b for b in BC.component_bones(comp, regions[comp], V)}
        missing = [n for n in names if n not in placed]
        if missing:
            raise SystemExit(f"component_bones placed none of {missing} for {comp}; the motion poses "
                             f"are read from placed bones and never typed")
        for name in names:
            b = placed[name]
            poses.append({"id": f"motion:{name}",
                          "bone_rotations": {name: [*_sample_motion_axis(b["head"], b["tail"]), 30.0]},
                          "applies_to": list(applies),
                          "source": "body_core.sample_motion rule: 30 deg about cross(tail-head, -y)"})
    return poses


def build_product(probe_pkg: Path, foundation: dict, rules: dict) -> dict:
    arrays, meta = formats.read_package(probe_pkg)
    V = np.asarray(arrays["V"], dtype=np.float64)
    F = np.asarray(arrays["F"], dtype=np.int64)
    rest, library = pose_library()
    poses = [rest] + motion_poses(V, F, foundation) + library
    # the probe's own face_class carries no eye class (its classifier has no
    # eye rule); the eyes are selected GEOMETRICALLY (Candidate L) on a copy,
    # the probe package itself is read-only evidence and is never rewritten
    selection = eyes.select_eye_components(V, F, arrays["face_class"], foundation=foundation, rules=rules)
    eye_faces = np.flatnonzero(selection.face_class == EYE_CLASS)
    if eye_faces.size == 0:
        raise SystemExit("the probe carries no eye-class face; the first-person origin cannot be read "
                         "and is never typed")
    origin = V[np.unique(F[eye_faces])].mean(axis=0).tolist()
    views = [{"id": "first_person", "kind": "first_person", "direction": None, "origin": origin,
              "origin_source": "probe eye-class centroid",
              "eye_class_source": "landmarks.eyes: factory.preserve.eyes.select_eye_components "
                                  "(Candidate L, geometric; never a colour threshold)",
              "min_distance_m": 0.0}]
    views += [{"id": vid, "kind": "external", "direction": d, "min_distance_m": m} for vid, d, m in VIEWS]
    return {"schema": states.PRODUCT_SCHEMA, "avatar_id": "lord-z",
            "landmarks": {"eyes": selection.record, "mouth_line": selection.record["mouth_line"]},
            "poses": poses, "deformations": [],
            "physbones": [{"id": "tail", "chain": list(TAIL_BONES), "max_swing_deg": 45.0, "max_stretch": 0.0,
                           "applies_to": ["tail"], "authored_by": "lead",                   # Option A
                           "basis": "proposal; no contract declares a limit"},
                          {"id": "sash", "chain": ["Sash1", "Sash2"], "max_swing_deg": 30.0, "max_stretch": 0.0,
                           "applies_to": ["trousers-sash-panels"], "authored_by": "lead",  # Option A
                           "basis": "proposal; no contract declares a limit; the sash bones do not yet exist in any rig"}],
            "garment_toggles": [], "views": views,
            "probe_package_digest": meta["digest"],
            "review": {"status": "PROPOSED"}}


INSPECTION = {"schema": states.INSPECTION_SCHEMA, "avatar_id": "lord-z",
              "states": [{"id": "body_alone", "kind": "body_alone", "show": ["torso-back-pelvis"],
                          "hide": ["upper-garments", "trousers-sash-panels", "accessories"],
                          "cameras": ["front", "back", "left", "right"]},
                         {"id": "garments_alone", "kind": "garment_alone",
                          "show": ["upper-garments", "trousers-sash-panels"], "hide": ["torso-back-pelvis"],
                          "cameras": ["front", "back"]},
                         {"id": "exploded", "kind": "exploded", "show": ["*"], "hide": [], "cameras": ["front_high"]},
                         {"id": "diagnostic_chest_close", "kind": "diagnostic", "show": ["*"], "hide": [],
                          "cameras": ["front"]},
                         {"id": "diagnostic_hidden_body", "kind": "diagnostic", "show": ["torso-back-pelvis"],
                          "hide": ["upper-garments"], "cameras": ["front", "back", "left", "right"]}]}


def write_inspection(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "inspection-states.json"
    path.write_text(json.dumps(INSPECTION, indent=2) + "\n", encoding="utf-8", newline="\n")
    states.declare_inspection_states("lord-z", path)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="contracts/components/lord-z")
    ap.add_argument("--probe", default="builds/_preserve/probe/lord-z-full-body")
    ap.add_argument("--record-review", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--result", default="builds/_preserve/states-review/lord-z-result.json")
    ap.add_argument("--inspection-only", action="store_true",
                    help="write only inspection-states.json (needs no probe)")
    args = ap.parse_args(argv)
    out = REPO_ROOT / args.out
    if args.record_review:
        from factory.preserve import statesreview
        journal = statesreview.record_states_review(
            "contracts/components/lord-z/product-states.json", interactive=args.interactive,
            result=args.result, repo_root=REPO_ROOT)
        print(json.dumps(journal, indent=2))
        return 0
    write_inspection(out)
    if args.inspection_only:
        print("wrote", (out / "inspection-states.json").relative_to(REPO_ROOT).as_posix())
        return 0
    foundation = json.loads((REPO_ROOT / "contracts/components/lord-z/foundation.json").read_text(encoding="utf-8"))
    rules = json.loads((REPO_ROOT / RULES_PATH).read_text(encoding="utf-8"))
    try:
        doc = build_product(REPO_ROOT / args.probe, foundation, rules)
    except Refused as exc:
        print(f"{exc.code}: {exc.why}", file=sys.stderr)
        return 1
    (out / "product-states.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    states.load_product_states("lord-z", out / "product-states.json")      # refuses if anything is unevaluable
    print("declaration digest", states.declaration_digest(doc), "(PROPOSED; Gary reviews it with --record-review --interactive)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
