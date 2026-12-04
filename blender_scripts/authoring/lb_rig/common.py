"""Shared machinery for the Lord Beeruz rig stages.

The frozen 0.2.0 retopology is opened READ-ONLY and every rig artefact
lands in the 0.3.0 namespace. ``save_as`` refuses any path inside the
frozen directory, and the driver re-hashes the frozen manifest before
and after every stage, so "we did not touch it" is a measurement.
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

from blender_scripts.authoring.lb_retopo import common as retopo  # noqa: E402

FROZEN_DIR = (retopo.DATA_ROOT / "builds" / "_work" / "lord-beeruz"
              / "0.2.0-pc-retopo")
FROZEN_BLEND = FROZEN_DIR / "lord-beeruz-0.2.0-pc-retopo.blend"

ARMATURE_OBJECT = "Beeruz_Armature"
ARMATURE_DATA = "Beeruz_Skeleton"

SHELL = retopo.SHELL_OBJECT
EYE_L = retopo.EYE_L_OBJECT
EYE_R = retopo.EYE_R_OBJECT
TEETH_UP = retopo.TEETH_UP_OBJECT
TEETH_LO = retopo.TEETH_LO_OBJECT
TONGUE = retopo.TONGUE_OBJECT

MESH_ORDER = (SHELL, EYE_L, EYE_R, TEETH_UP, TEETH_LO, TONGUE)

REGIONS = retopo.REGIONS
REGION_ID = retopo.REGION_ID

# Re-exported so a stage imports one module, not two.
job_from_argv = retopo.job_from_argv
write_json = retopo.write_json
announce = retopo.announce
verts_array = retopo.verts_array
set_verts = retopo.set_verts
world_bounds = retopo.world_bounds
triangle_count = retopo.triangle_count
get_int_attribute = retopo.get_int_attribute
set_int_attribute = retopo.set_int_attribute
activate = retopo.activate
setup_world = retopo.setup_world
add_lights = retopo.add_lights
make_camera = retopo.make_camera
render_to = retopo.render_to
contact_sheet = retopo.contact_sheet
alpha_mask = retopo.alpha_mask
STANDARD_VIEWS = retopo.STANDARD_VIEWS


def open_frozen():
    """Open the frozen retopology read-only and return its objects."""
    import bpy

    # the job's bound, hash-verified retopology when it binds one (a replay),
    # otherwise the frozen 0.2.0
    source = retopo.bound_input(FROZEN_BLEND)
    if not source.is_file():
        raise SystemExit(f"frozen retopology missing: {source}")
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    missing = [n for n in MESH_ORDER if n not in bpy.data.objects]
    if missing:
        raise SystemExit(f"{source.name} is missing objects: {missing}")
    return {name: bpy.data.objects[name] for name in MESH_ORDER}


def open_stage(path):
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)


def save_as(path) -> str:
    """Save to ``path``; refuses anything inside the frozen directory."""
    import bpy

    path = Path(path).resolve()
    frozen = FROZEN_DIR.resolve()
    if frozen == path or frozen in path.parents:
        raise SystemExit(
            f"refusing to write inside the frozen LB-PC1 directory: {path}")
    if path == retopo.MASTER_BLEND.resolve():
        raise SystemExit("refusing to write the approved 0.1.0 master")
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=False,
                                copy=False)
    return str(path)


def frozen_manifest() -> dict:
    """What this run derives from. For a replay that is the BOUND input, not
    the historical freeze -- embedding 0.2.0's manifest in a replay report
    would state a provenance the run does not have."""
    bound = retopo.bound_input_record()
    if bound is not None:
        return {"files": {Path(bound["path"]).name: {"sha256": bound["sha256"]}},
                "bound_input": bound,
                # a replay input carries NO human gate; reporting 0.2.0's
                # GATE-LB-PC1-VISUAL here would lend it a verdict it never had
                "gate": None}
    return json.loads((FROZEN_DIR / "FROZEN.json").read_text(
        encoding="utf-8"))
