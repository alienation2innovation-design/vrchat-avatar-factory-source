"""LB-2R1 comparison pack (bpy) — the render-review deliverable.

Matched-camera boards across the three corrections, plus the two
boards that matter most at this gate: the REJECTED LB-2 head beside
A/B/C in profile and three-quarter, so the capsule skull and rabbit
ears can be seen to be gone rather than asserted to be.

Reads the candidate namespaces READ-ONLY and writes only --out
(compare/). Ranks nothing.

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_lb2r1_compare.py \
      -- --root <repo> --out <compare-dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "authoring"))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

import qa_deform as qd  # noqa: E402

from builder.v2 import (  # noqa: E402
    beeruz_assembly,
    feline_head,
    head_presets,
)

LETTERS = {"A": "lb2r1_a_balanced_sphynx",
           "B": "lb2r1_b_regal_deity",
           "C": "lb2r1_c_strong_feline"}


def parse_args():
    argv = sys.argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    root = Path(extra[extra.index("--root") + 1]).resolve()
    out = Path(extra[extra.index("--out") + 1]).resolve()
    return root, out


def load_pixels(path: Path) -> np.ndarray:
    image = bpy.data.images.load(str(path))
    try:
        width, height = image.size
        buf = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(buf)
        return buf.reshape(height, width, 4)
    finally:
        bpy.data.images.remove(image)


def save_row(out_path: Path, paths, pad: int = 10) -> None:
    cells = [load_pixels(p) for p in paths]
    height = max(c.shape[0] for c in cells)
    width = sum(c.shape[1] for c in cells) + pad * (len(cells) - 1)
    canvas = np.ones((height, width, 4), dtype=np.float32)
    x = 0
    for cell in cells:
        canvas[0:cell.shape[0], x:x + cell.shape[1], :] = cell
        x += cell.shape[1] + pad
    image = bpy.data.images.new(out_path.stem, width=width,
                                height=height, alpha=True)
    image.pixels.foreach_set(canvas.ravel())
    image.filepath_raw = str(out_path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)


def render_rejected(out_dir: Path) -> dict:
    """The REJECTED LB-2 (feline-head-1.0.0) head, rebuilt from its
    recorded vector with the SAME cameras as the candidates, so the
    before/after board is a fair comparison and not a re-crop of an
    old render."""
    params = dict(feline_head.PARAMS)
    for field, value in feline_head.PARAMS_1_0_0.items():
        if field.startswith("_"):
            continue
        params[field] = value
    avatar = beeruz_assembly.build_beeruz_avatar(head_params=params,
                                                 with_weights=False)
    scene = qd.clean_scene() or bpy.context.scene
    qd.configure_render(scene)
    mesh = bpy.data.meshes.new("Rejected")
    mesh.from_pydata([tuple(v) for v in avatar["verts"]], [],
                     [tuple(f) for f in avatar["faces"]])
    mesh.update()
    material = bpy.data.materials.new("RejectedClay")
    material.diffuse_color = (0.62, 0.62, 0.64, 1.0)
    mesh.materials.append(material)
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new("Rejected", mesh)
    bpy.context.collection.objects.link(obj)
    head_z = avatar["interface"]["centroid"][2] \
        + params["skull_height"] * 0.42
    target = (0.0, -0.02, head_z)
    renderer = qd.Renderer(scene, out_dir)
    for name, direction in (("REJECTED_LB2_profile", (1.0, 0.0, 0.0)),
                            ("REJECTED_LB2_threequarter",
                             (0.72, -0.75, 0.10))):
        renderer.shoot(name, qd.orbit_position(target, direction, 0.62),
                       target, 55.0)
    return avatar


def main() -> None:
    root, out = parse_args()
    out.mkdir(parents=True, exist_ok=True)
    review = root / "builds" / "_review" / "lb2r1-feline-head"

    rejected = render_rejected(out)
    produced = ["REJECTED_LB2_profile.png",
                "REJECTED_LB2_threequarter.png"]

    def cell(letter: str, view: str) -> Path:
        return review / letter / f"{view}.png"

    boards = {
        "A_B_C_profile.png": "profile",
        "A_B_C_threequarter.png": "threequarter",
        "A_B_C_front.png": "front",
        "A_B_C_profile_silhouette.png": "profile_silhouette",
        "A_B_C_threequarter_silhouette.png":
            "threequarter_silhouette",
        "A_B_C_wire_profile.png": "wire_profile",
        "A_B_C_wire_threequarter.png": "wire_threequarter",
        "A_B_C_ears.png": "ears",
        "A_B_C_muzzle.png": "muzzle",
        "A_B_C_eye_region.png": "eye_region",
        "A_B_C_neck_transition.png": "neck_transition",
        "A_B_C_back.png": "back",
        "A_B_C_top.png": "top",
        "A_B_C_skeleton_overlay.png": "skeleton_overlay",
    }
    missing = []
    for board, view in boards.items():
        paths = [cell(letter, view) for letter in ("A", "B", "C")]
        absent = [str(p) for p in paths if not p.is_file()]
        if absent:
            missing.append({board: absent})
            continue
        save_row(out / board, paths)
        produced.append(board)

    # the before/after boards
    for board, view in (
            ("CURRENT_LB2_vs_A_B_C_profile.png", "profile"),
            ("CURRENT_LB2_vs_A_B_C_threequarter.png", "threequarter")):
        rejected_img = out / f"REJECTED_LB2_{view}.png"
        paths = [rejected_img] + [cell(l, view) for l in ("A", "B", "C")]
        absent = [str(p) for p in paths if not p.is_file()]
        if absent:
            missing.append({board: absent})
            continue
        save_row(out / board, paths)
        produced.append(board)

    # ---- the machine record -----------------------------------------
    candidates = {}
    for letter, preset in LETTERS.items():
        result_path = review / letter / "result.json"
        precheck_path = review / letter / "precheck.json"
        entry = {
            "candidate_id": letter,
            "preset": preset,
            "display_name":
                head_presets.CANDIDATES[preset]["display_name"],
            "intent": head_presets.CANDIDATES[preset]["intent"],
            "vector_digest": head_presets.vector_digest(preset),
            "overrides": head_presets.overrides(preset),
        }
        if precheck_path.is_file():
            pre = json.loads(precheck_path.read_text(encoding="utf-8"))
            entry["stage1"] = {"verdict": pre["verdict"],
                               "metrics": pre["metrics"],
                               "correction_gates":
                                   pre["correction_gates"]}
        if result_path.is_file():
            res = json.loads(result_path.read_text(encoding="utf-8"))
            entry["stage2"] = {
                "verdict": res["verdict"],
                "counts": res["counts"],
                "fingerprint": res["fingerprint"],
                "weld": res["weld"],
                "symmetry_violations": res["symmetry_violations"],
                "weights": res["weights"],
                "deformation": res["deformation"],
                "dihedral_vs_canonical": res["dihedral_vs_canonical"],
                "hard_contracts": res["hard_contracts"],
            }
        candidates[letter] = entry

    record = {
        "record_version": "lb2r1-comparison-record-0.1.0",
        "milestone": "LB-2R1",
        "gate": "GATE-LB2R1-HEAD-FOUNDATION",
        "gate_status": "PENDING GARY SELECTION",
        "engine": feline_head.FELINE_HEAD_VERSION,
        "presets_version": head_presets.HEAD_PRESETS_VERSION,
        "rejected_baseline": {
            "engine": "feline-head-1.0.0",
            "verdict": feline_head.PARAMS_1_0_0["_verdict"],
            "measured": feline_head.PARAMS_1_0_0["_measured"],
            "rebuilt_counts": rejected["counts"],
        },
        "rank": None,
        "winner": None,
        "note": "NO candidate is ranked or preselected. Gary alone "
                "selects the corrected base head at "
                "GATE-LB2R1-HEAD-FOUNDATION.",
        "candidates": candidates,
        "images": produced,
        "missing_inputs": missing,
    }
    (out / "comparison-record.json").write_text(
        json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
    print(f"compare pack: {len(produced)} boards -> {out}")
    if missing:
        print("missing inputs:", json.dumps(missing))


if __name__ == "__main__":
    main()
