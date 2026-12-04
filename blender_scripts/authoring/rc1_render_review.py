"""AF-RC1 render review — the deterministic evidence pack (bpy).

Produces what a human needs in order to check the machine's claims:
the heads themselves, the silhouettes the metrics actually measured,
the overlays that show where they disagree, and a regional error map
that says which region was blamed and by how much.

  blender --background --factory-startup --python \
      blender_scripts/authoring/rc1_render_review.py [-- --out <dir>]

Writes into `builds/_review/reference-convergence/`:

  target/            the tracked PRIMARY references (recorded by hash,
                     never copied — assets/ is NEVER_OWNABLE)
  bad-lb2/           the rejected 1.0.0 capsule head
  bad-lb2r1/         the rejected 1.1.0 family
  lb2r2-baseline/    the current WIP candidate
  synthetic/         each single-region ablation
  compare/           silhouette overlays, regional error maps, boards
  REVIEW.md          what to look at, and what the machine claimed

THIS PACK HAS NO AESTHETIC AUTHORITY. It reports measurements and
shows the geometry they were taken from. It does not say any head is
good, and publishing it approves nothing. Gary is the visual gate.

The overlays and error maps are rasterised by the COMPARATOR's own
code, not re-derived, so what the reviewer sees is literally what was
measured.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _path in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

from builder.v2 import (  # noqa: E402
    beeruz_assembly, feline_head, feline_head2, head_presets,
)
from factory.rc1 import ablations as ab  # noqa: E402
from factory.rc1 import contracts as C  # noqa: E402
from factory.rc1 import dryrun as D  # noqa: E402
from factory.rc1 import pngio  # noqa: E402

try:
    import bpy
except ImportError:                                  # pragma: no cover
    bpy = None

DEFAULT_OUT = (REPO_ROOT / "builds" / "_review"
               / "reference-convergence")
CANONICAL = (REPO_ROOT / "blender_scripts" / "builder" / "v2" / "data"
             / "production_base")
RESOLUTION = 900
BODY_COLOR = (0.62, 0.62, 0.62, 1.0)
OVERLAY_SIZE = 512

#: label -> (directory, head module, params, what it is)
def corpus_spec() -> dict:
    corrected = dict(feline_head.PARAMS)
    corrected.update(head_presets.SHARED_CORRECTION)
    return {
        "lb2-1.0.0": ("bad-lb2", feline_head, None,
                      "REJECTED at the LB-2 visual gate: bulbous rear "
                      "capsule, face pasted on the front, tall skinny "
                      "rabbit ears"),
        "lb2r1-1.1.0": ("bad-lb2r1", feline_head, corrected,
                        "REJECTED at the LB-2R1 gate: blunt pig/bat "
                        "creature, no chin, slit eyes, blocky ears"),
        "lb2r1-a": ("bad-lb2r1", feline_head,
                    head_presets.resolve("lb2r1_a_balanced_sphynx"),
                    "LB-2R1 candidate A, balanced sphynx"),
        "lb2r1-b": ("bad-lb2r1", feline_head,
                    head_presets.resolve("lb2r1_b_regal_deity"),
                    "LB-2R1 candidate B, regal deity"),
        "lb2r1-c": ("bad-lb2r1", feline_head,
                    head_presets.resolve("lb2r1_c_strong_feline"),
                    "LB-2R1 candidate C, strong feline"),
        "lb2r2-baseline": ("lb2r2-baseline", feline_head2, None,
                           "the current WIP reconstruction baseline. "
                           "NOT APPROVED; the last human read was "
                           "'still too flat / box-like'"),
    }


def parse_args():
    argv = sys.argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(extra)
    out = args.out.resolve()
    if CANONICAL.resolve() == out or CANONICAL.resolve() in out.parents:
        raise SystemExit("refusing to write into canonical data")
    return out


# ---------------------------------------------------------------------
# Analytic evidence — the masks the metrics actually used
# ---------------------------------------------------------------------

#: deterministic colours for the overlay: agreement grey, target-only
#: blue, candidate-only red
_BOTH = (150, 150, 155)
_TARGET_ONLY = (60, 110, 220)
_CANDIDATE_ONLY = (220, 70, 60)
_BACKDROP = (24, 24, 28)


def overlay(target_mask, candidate_mask) -> np.ndarray:
    image = np.zeros(target_mask.shape + (3,), dtype=np.uint8)
    image[...] = _BACKDROP
    image[target_mask & candidate_mask] = _BOTH
    image[target_mask & ~candidate_mask] = _TARGET_ONLY
    image[candidate_mask & ~target_mask] = _CANDIDATE_ONLY
    return image


#: a deterministic ramp: low error cool, high error hot
def _ramp(value: float) -> tuple:
    value = max(0.0, min(1.0, value))
    if value < 0.5:
        t = value / 0.5
        return (int(40 + 60 * t), int(90 + 130 * t),
                int(200 - 60 * t))
    t = (value - 0.5) / 0.5
    return (int(100 + 155 * t), int(220 - 190 * t),
            int(140 - 120 * t))


def regional_error_map(region_masks, regional_report,
                       key="boundary_mean_norm") -> np.ndarray:
    """Paint each region by its own error. Grey = UNKNOWN, which is
    NOT the same as passing and is drawn differently on purpose."""
    shape = next(iter(region_masks.values())).shape
    image = np.zeros(shape + (3,), dtype=np.uint8)
    image[...] = _BACKDROP
    values = [entry[key] for entry in regional_report["regions"].values()
              if entry.get("confidence") == C.Confidence.MEASURED.value
              and key in entry]
    peak = max(values) if values else 1.0
    peak = peak if peak > 0 else 1.0
    for region, mask in region_masks.items():
        entry = regional_report["regions"].get(region.value, {})
        if entry.get("confidence") != C.Confidence.MEASURED.value:
            image[mask] = (90, 90, 96)          # UNKNOWN, not passing
            continue
        image[mask] = _ramp(float(entry.get(key, 0.0)) / peak)
    return image


def board(paths, out_path: Path, pad: int = 8) -> Path:
    """Stack images side by side into one board."""
    images = [pngio.read_png(p) for p in paths if Path(p).exists()]
    images = [img[:, :, :3] if img.ndim == 3 and img.shape[2] >= 3
              else np.repeat(img.reshape(img.shape[0], -1, 1), 3, 2)
              for img in images]
    if not images:
        raise SystemExit(f"no images for {out_path}")
    height = max(img.shape[0] for img in images)
    width = sum(img.shape[1] for img in images) + pad * (len(images) - 1)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[...] = _BACKDROP
    x = 0
    for img in images:
        canvas[:img.shape[0], x:x + img.shape[1]] = img
        x += img.shape[1] + pad
    return pngio.write_png(out_path, canvas)


# ---------------------------------------------------------------------
# Blender renders
# ---------------------------------------------------------------------


def configure_render(scene) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.render_aa = "8"
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    # transparent film: Workbench's backdrop is a GRADIENT, so alpha is
    # the only exact silhouette source (see qa_lb2r2_baseline.py)
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True


VIEW_DIRECTIONS = {
    "front": ((0.0, -1.0, 0.0), 60.0),
    "threequarter": ((0.72, -0.72, 0.10), 60.0),
    "profile": ((1.0, 0.0, 0.0), 60.0),
}
EAR_REGIONS = {"ear_outer", "ear_inner"}


class Renderer:
    def __init__(self, scene):
        data = bpy.data.cameras.new("RC1Camera")
        obj = bpy.data.objects.new("RC1Camera", data)
        bpy.context.collection.objects.link(obj)
        scene.camera = obj
        self.scene, self.data, self.obj = scene, data, obj
        self.material = bpy.data.materials.new("rc1_review")
        self.material.diffuse_color = BODY_COLOR
        self.current = None

    def show(self, verts, faces):
        if self.current is not None:
            bpy.data.objects.remove(self.current, do_unlink=True)
        mesh = bpy.data.meshes.new("rc1_head")
        mesh.from_pydata([tuple(v) for v in verts], [],
                         [tuple(f) for f in faces])
        mesh.update()
        mesh.materials.append(self.material)
        self.current = bpy.data.objects.new("rc1_head", mesh)
        bpy.context.collection.objects.link(self.current)

    def shoot(self, name: str, target, direction, distance, lens,
              out_dir: Path):
        from mathutils import Vector
        self.data.lens = lens
        length = math.sqrt(sum(c * c for c in direction))
        unit = tuple(c / length for c in direction)
        self.obj.location = tuple(target[a] + unit[a] * distance
                                  for a in range(3))
        look = Vector(target) - self.obj.location
        self.obj.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
        self.scene.render.filepath = str(out_dir / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        return out_dir / f"{name}.png"


def skull_target(avatar, verts):
    regions = avatar["regions"]
    skull = [i for i, name in enumerate(regions)
             if name not in EAR_REGIONS and name != "body"]
    zs = [verts[i][2] for i in skull]
    return (0.0, 0.0, (min(zs) + max(zs)) / 2.0)


# ---------------------------------------------------------------------
# The pack
# ---------------------------------------------------------------------


def main() -> None:
    out = parse_args()
    out.mkdir(parents=True, exist_ok=True)
    for name in ("target", "bad-lb2", "bad-lb2r1", "lb2r2-baseline",
                 "synthetic", "compare"):
        (out / name).mkdir(parents=True, exist_ok=True)

    spec = corpus_spec()
    corpus = {}
    for label, (_folder, module, params, _why) in spec.items():
        corpus[label] = beeruz_assembly.build_beeruz_avatar(
            head_module=module, head_params=params, with_weights=False)
    baseline = corpus["lb2r2-baseline"]

    # ---- the tracked references, recorded by hash, never copied ----
    # The rights derivation and package validation run in the PROJECT
    # interpreter (rc1_dry_run.py); this driver runs under Blender's
    # own Python, which carries none of the pip dependencies. Reading
    # the dry run's output rather than recomputing it also guarantees
    # the pack describes the same package the metrics were taken
    # against.
    dry_run_path = out / "dry-run.json"
    if not dry_run_path.exists():
        raise SystemExit(
            f"{dry_run_path} is missing. Run "
            f"`python blender_scripts/authoring/rc1_dry_run.py` in "
            f"the project interpreter first: the rights derivation "
            f"and package validation need jsonschema, which Blender's "
            f"bundled Python does not carry.")
    dry_run = json.loads(dry_run_path.read_text(encoding="utf-8"))
    (out / "target" / "references.json").write_text(
        json.dumps({
            "note": "assets/ is NEVER_OWNABLE. The references are "
                    "recorded here by path and hash and are NOT "
                    "copied into the pack.",
            "rights": dry_run["rights"],
            "reference_package_digest":
                dry_run["reference_package_digest"],
            "target_digest": dry_run["target_digest"],
            "excluded": dry_run["excluded_from_design_target"],
        }, indent=2, sort_keys=True), encoding="utf-8")

    # ---- analytic evidence: the masks the metrics actually used ----
    geometry = D.head_geometry(baseline)
    base_verts = np.asarray(baseline["verts"], dtype=np.float64)
    champion = {v: D.render(geometry, base_verts, v) for v in D.VIEWS}

    for label, avatar in corpus.items():
        if label == "lb2r2-baseline":
            continue
        # each historical head is rasterised through ITS OWN topology
        # into the baseline's frame — the architectures have different
        # vertex counts, so the frame is what makes them comparable,
        # not the face list
        for view in D.VIEWS:
            candidate = D.render_avatar(avatar, view,
                                        frames=geometry["frames"])
            pngio.write_png(
                out / "compare" / f"silhouette_overlay_{label}_{view}.png",
                overlay(champion[view]["mask"], candidate["mask"]))

    synthetic = D.run_synthetic(baseline)
    for name in sorted(ab.ABLATIONS):
        mutated = ab.apply_ablation(baseline, name)
        for view in D.VIEWS:
            candidate = D.render(geometry, mutated, view)
            reports = D.compare(champion[view], candidate)
            pngio.write_png(
                out / "compare"
                / f"silhouette_overlay_{name}_{view}.png",
                overlay(champion[view]["mask"], candidate["mask"]))
            pngio.write_png(
                out / "compare" / f"regional_error_map_{name}_{view}.png",
                regional_error_map(candidate["region_masks"],
                                   reports["silhouette"]))

    # ---- shaded renders ------------------------------------------
    rendered: dict = {}
    if bpy is not None:
        scene = bpy.context.scene
        configure_render(scene)
        renderer = Renderer(scene)
        for label, (folder, _m, _p, _why) in spec.items():
            avatar = corpus[label]
            verts = avatar["verts"]
            renderer.show(verts, avatar["faces"])
            target = skull_target(avatar, verts)
            paths = []
            for view, (direction, lens) in VIEW_DIRECTIONS.items():
                paths.append(renderer.shoot(
                    f"{label}_{view}", target, direction, 1.05, lens,
                    out / folder))
            rendered[label] = [str(p.relative_to(out)) for p in paths]
        for name in sorted(ab.ABLATIONS):
            mutated = ab.apply_ablation(baseline, name)
            renderer.show(mutated, baseline["faces"])
            target = skull_target(baseline, mutated)
            paths = []
            for view, (direction, lens) in VIEW_DIRECTIONS.items():
                paths.append(renderer.shoot(
                    f"{name}_{view}", target, direction, 1.05, lens,
                    out / "synthetic"))
            rendered[name] = [str(p.relative_to(out)) for p in paths]

        for view in VIEW_DIRECTIONS:
            board([out / spec[l][0] / f"{l}_{view}.png"
                   for l in ("lb2-1.0.0", "lb2r1-1.1.0", "lb2r1-a",
                             "lb2r2-baseline")],
                  out / "compare" / f"history_board_{view}.png")

        # The reference sheet beside the current candidate's three
        # views. NOT a calibrated comparison: the sheet carries
        # front/side/back/three-quarter at once and nobody has
        # annotated landmark correspondences on it, so no
        # reference-conditioned camera exists yet and a
        # "reference_vs_render_front" would be claiming a match that
        # has not been established. This is a side-by-side for a human
        # eye, and it says so.
        sheet = (REPO_ROOT / "assets" / "reference" / "lord-beeruz"
                 / "ChatGPT Image Aug 25, 2026, 09_58_36 PM.png")
        if sheet.exists():
            board([out / "lb2r2-baseline"
                   / f"lb2r2-baseline_{v}.png"
                   for v in ("front", "threequarter", "profile")],
                  out / "compare" / "lb2r2_baseline_three_views.png")
            board([sheet,
                   out / "compare"
                   / "lb2r2_baseline_three_views.png"],
                  out / "compare"
                  / "reference_sheet_beside_candidate_UNCALIBRATED.png")

    manifest = {
        "pack": "af-rc1 reference-convergence review",
        "authority": "NONE. This pack reports measurements and shows "
                     "the geometry they came from. It does not say "
                     "any head is good, approves nothing, and "
                     "promotes nothing. Gary is the visual gate.",
        "baseline_status": "feline-head-2.0.0 is an UNAPPROVED WIP "
                           "reconstruction baseline. The last human "
                           "read was 'still too flat / box-like'.",
        "corpus": {label: {"folder": folder, "what": why}
                   for label, (folder, _m, _p, why)
                   in spec.items()},
        "synthetic_defects": {
            name: {"reproduces": ab.describes(name),
                   "expected_region": ab.expected_region(name).value}
            for name in sorted(ab.ABLATIONS)},
        "synthetic_result": synthetic,
        "rendered": rendered,
        "overlay_legend": {
            "grey": "both silhouettes agree",
            "blue": "champion only (the candidate is missing mass "
                    "here)",
            "red": "candidate only (the candidate has extra mass "
                   "here)",
        },
        "error_map_legend": {
            "cool": "low regional error", "hot": "high regional error",
            "flat grey": "UNKNOWN — not measured, which is NOT the "
                         "same as passing",
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8")
    write_review(out, manifest, synthetic)
    print(json.dumps({"out": str(out),
                      "rendered_sets": len(rendered),
                      "synthetic_passed": synthetic["passed"]},
                     indent=2))


def write_review(out: Path, manifest: dict, synthetic: dict) -> None:
    lines = [
        "# AF-RC1 reference-convergence review pack",
        "",
        "## This pack approves nothing",
        "",
        "It reports measurements and shows the geometry they were "
        "taken from. `feline-head-2.0.0` is an **unapproved WIP "
        "reconstruction baseline** — the last human read was *\"still "
        "too flat / box-like\"* — and nothing here changes that. "
        "LB-3 stays blocked. Gary is the visual gate.",
        "",
        "## What the machine claimed",
        "",
        f"- unchanged rebuild measures **"
        f"{synthetic['control_unchanged_rebuild_max_error']}** "
        f"regional error, so a reported failure cannot be noise",
        f"- **{len(synthetic['caught'])}/"
        f"{len(synthetic['results'])}** synthetic single-region "
        f"defects were blamed on their own region",
        f"- worst margin over the next region: "
        f"**{synthetic['worst_margin']:.2f}x**",
        f"- ears falsely blamed: "
        f"**{synthetic['ears_falsely_blamed'] or 'none'}**",
        "",
        "| defect | reproduces | expected | caught in | margin |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, result in sorted(synthetic["results"].items()):
        lines.append(
            f"| {name} | {result['reproduces']} | "
            f"{result['expected_region']} | "
            f"{', '.join(result['attributed_in']) or '—'} | "
            f"{result['best_margin']:.2f}x |")
    lines += [
        "",
        "## How to read the overlays",
        "",
        "- **grey** — both silhouettes agree",
        "- **blue** — champion only: the candidate is missing mass here",
        "- **red** — candidate only: the candidate has extra mass here",
        "",
        "The regional error maps paint each region by its own error, "
        "cool to hot. **Flat grey means UNKNOWN — not measured — "
        "which is deliberately drawn differently from passing.**",
        "",
        "## What to look at",
        "",
        "1. `compare/history_board_*.png` — the rejected heads beside "
        "the current baseline, same camera.",
        "2. `compare/silhouette_overlay_*.png` — where each candidate "
        "disagrees with the baseline.",
        "3. `compare/regional_error_map_*.png` — which region the "
        "machine blamed for each synthetic defect.",
        "4. `synthetic.json` / `historical.json` — every number "
        "behind the claims above.",
        "",
        "## References, and what is NOT yet calibrated",
        "",
        "`assets/` is NEVER_OWNABLE, so the tracked references are "
        "recorded in `target/references.json` by path and hash and "
        "are **not copied** into this pack. The "
        "`EXCLUDED_FROM_DESIGN_TARGET` image is listed there as "
        "excluded and never appears as a design target.",
        "",
        "`compare/reference_sheet_beside_candidate_UNCALIBRATED.png` "
        "is a side-by-side for a human eye, and the name is a "
        "warning. **There is no reference-conditioned camera yet.** "
        "The concept sheet carries front, side, back and "
        "three-quarter views at once, and nobody has annotated "
        "landmark correspondences on it, so `factory.rc1.camera` — "
        "which is implemented and tested, and recovers a known camera "
        "to ~1e-15 — has nothing to fit against. Every measurement in "
        "this pack is therefore taken in WORLD space against the "
        "anatomy contract's bands, never against reference pixels. "
        "Annotating that sheet is the next thing that unlocks "
        "image-space comparison.",
    ]
    (out / "REVIEW.md").write_text("\n".join(lines) + "\n",
                                   encoding="utf-8")


if __name__ == "__main__":
    main()
