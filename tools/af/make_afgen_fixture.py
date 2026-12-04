"""AF-NEURAL — the Lead-owned fixture mesh every AFGEN lane tests against.

Lanes A, B and C must reach "done" with no GPU, no torch and no model
weights. That is only possible if they share a stand-in for "a mesh a
neural provider returned". This writes it.

WHY IT IS SHAPED LIKE THIS, and not an icosphere:

  - It is ASYMMETRIC front-to-back (a muzzle cone on -Y) so a renderer
    that confuses front with back cannot pass.
  - It is ASYMMETRIC left-to-right (the character's LEFT ear is taller)
    so a mirrored camera, a mirrored import or a flipped axis shows up
    as a visibly wrong picture rather than as a plausible one. The
    project has been bitten by exactly this: a mirrored correction
    still "improves" a symmetric metric, so it never announces itself.
  - It is NOT watertight as one component (three separate parts) so an
    importer that assumes a single connected component fails here
    rather than on the first real neural mesh, which will also arrive
    with holes and loose parts. The TRELLIS.2 model card warns about
    exactly this, and Hunyuan output is no cleaner.

CONVENTION, matching the factory: +Z up, -Y front (the character faces
-Y), +X = CHARACTER LEFT. Scaled to a ~0.24 m head so the world frame
is realistic without pretending to be Beeruz.

DETERMINISM: trimesh primitives at a fixed subdivision, fixed transform
order, `from_pydata`-equivalent explicit arrays, and a canonical-JSON
digest written beside the .glb. Re-running reproduces both. There is no
bpy.ops anywhere here (its sphere primitive has process-dependent face
order — a lesson this project already paid for).

Lead-owned. A lane consumes the .glb; a lane does not regenerate it.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "afgen"
GLB_PATH = FIXTURE_DIR / "fixture_head.glb"
META_PATH = FIXTURE_DIR / "fixture_head.json"

FIXTURE_VERSION = "afgen-fixture-head-1.0.0"


def _skull() -> trimesh.Trimesh:
    """The braincase: an icosphere squashed into a head-ish ellipsoid."""
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    mesh.apply_scale((0.078, 0.092, 0.100))          # x, y, z metres
    mesh.apply_translation((0.0, 0.0, 0.100))
    return mesh


def _muzzle() -> trimesh.Trimesh:
    """A cone on -Y. This is what makes front and back distinguishable."""
    mesh = trimesh.creation.cone(radius=0.040, height=0.075, sections=24)
    # cone points +Z by default: lay it down to point -Y
    mesh.apply_transform(trimesh.transformations.rotation_matrix(
        np.pi / 2.0, (1.0, 0.0, 0.0)))
    mesh.apply_translation((0.0, -0.075, 0.082))
    return mesh


def _ear(side: str) -> trimesh.Trimesh:
    """A blade. The CHARACTER'S LEFT ear (+X) is deliberately taller."""
    if side not in ("L", "R"):
        raise ValueError(side)
    tall = 0.086 if side == "L" else 0.068          # the asymmetry
    sign = 1.0 if side == "L" else -1.0             # +X is character left
    mesh = trimesh.creation.box(extents=(0.012, 0.046, tall))
    mesh.apply_translation((sign * 0.062, 0.010, 0.155 + tall * 0.5 - 0.043))
    return mesh


def build() -> trimesh.Trimesh:
    parts = [_skull(), _muzzle(), _ear("L"), _ear("R")]
    mesh = trimesh.util.concatenate(parts)
    mesh.merge_vertices()
    return mesh


def _component_count(mesh: trimesh.Trimesh) -> int:
    """Connected components by union-find over the faces.

    Deliberately hand-rolled: trimesh's graph helpers reach for scipy or
    networkx, and neither is a factory dependency. A fixture whose
    reported properties depend on which optional packages happen to be
    installed is not a fixture.
    """
    parent = list(range(len(mesh.vertices)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for face in np.asarray(mesh.faces, dtype=np.int64):
        a = find(int(face[0]))
        for other in face[1:]:
            b = find(int(other))
            if a != b:
                parent[b] = a
    return len({find(i) for i in range(len(mesh.vertices))})


def _digest(mesh: trimesh.Trimesh) -> str:
    sha = hashlib.sha256()
    sha.update(np.round(np.asarray(mesh.vertices, dtype=np.float64),
                        9).tobytes())
    sha.update(np.asarray(mesh.faces, dtype=np.int64).tobytes())
    return sha.hexdigest()


def write(check: bool = False) -> dict:
    mesh = build()
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    # include_normals=False ON PURPOSE. trimesh computes vertex normals
    # through a sparse path when scipy is present and a dense fallback
    # when it is not; scipy is NOT a factory dependency, so baking
    # normals would make the fixture's bytes depend on which optional
    # packages happen to be installed. Positions + indices only;
    # Blender computes normals on import.
    glb_bytes = trimesh.exchange.gltf.export_glb(
        trimesh.Scene(mesh), include_normals=False)

    meta = {
        "fixture_version": FIXTURE_VERSION,
        "what": "Lead-owned stand-in for a neural provider's returned "
                "mesh. NOT Beeruz, NOT a candidate, NOT approved "
                "geometry. Exists so lanes A/B/C reach done without a "
                "GPU.",
        "convention": "+Z up, -Y front (the character faces -Y), "
                      "+X = CHARACTER LEFT",
        "deliberate_properties": {
            "front_back_asymmetric": "muzzle cone on -Y",
            "left_right_asymmetric":
                "character's LEFT ear (+X) is 86 mm, RIGHT is 68 mm - a "
                "mirrored import or camera is VISIBLE, not plausible",
            "multi_component":
                "separate parts on purpose; real neural output arrives "
                "with holes and loose parts. NOTE: each part is "
                "individually closed, so is_watertight is True while "
                "component_count is 4 - an importer that reads "
                "is_watertight as 'one solid' is wrong here, which is "
                "the point.",
        },
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "is_watertight": bool(mesh.is_watertight),
        "component_count": _component_count(mesh),
        "bounds_m": [[float(v) for v in row] for row in mesh.bounds],
        "extents_m": [float(v) for v in mesh.extents],
        "geometry_digest": _digest(mesh),
        "glb_sha256": hashlib.sha256(glb_bytes).hexdigest(),
        "glb_bytes": len(glb_bytes),
        "generator": "tools/af/make_afgen_fixture.py",
        "approves": "NOTHING.",
    }
    payload = json.dumps(meta, indent=2, sort_keys=True) + "\n"

    if check:
        old_glb = GLB_PATH.read_bytes() if GLB_PATH.exists() else b""
        old_meta = META_PATH.read_text(encoding="utf-8") \
            if META_PATH.exists() else ""
        drift = []
        if hashlib.sha256(old_glb).hexdigest() != meta["glb_sha256"]:
            drift.append("fixture_head.glb")
        if old_meta != payload:
            drift.append("fixture_head.json")
        return {"drift": drift, "meta": meta}

    GLB_PATH.write_bytes(glb_bytes)
    # newline="" ON PURPOSE. .gitattributes pins `eol=lf` for this repo
    # because hash contracts depend on byte-exact content, and Python's
    # text mode on Windows translates \n to \r\n. Without this the
    # working copy would not match a fresh checkout, so --check would
    # pass in the main repo and FAIL in every worktree.
    with META_PATH.open("w", encoding="utf-8", newline="") as handle:
        handle.write(payload)
    return {"drift": [], "meta": meta}


if __name__ == "__main__":
    result = write(check="--check" in sys.argv)
    print(json.dumps(result["meta"], indent=2, sort_keys=True))
    if result["drift"]:
        print(f"DRIFT: {result['drift']}", file=sys.stderr)
        raise SystemExit(1)
