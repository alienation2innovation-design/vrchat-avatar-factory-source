"""Shared machinery for the Lord Beeruz facial system (0.4.0).

Derives from the FROZEN 0.3.0 rig. ``save_as`` refuses any path inside
either frozen directory, and the driver re-hashes every frozen byte
before and after each stage.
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
from blender_scripts.authoring.lb_rig import common as rig  # noqa: E402

WORK = retopo.DATA_ROOT / "builds" / "_work" / "lord-beeruz"
RIG_DIR = WORK / "0.3.0-pc-rig"
RIG_BLEND = RIG_DIR / "lord-beeruz-0.3.0-pc-rig.blend"
RETOPO_DIR = WORK / "0.2.0-pc-retopo"

ARMATURE = rig.ARMATURE_OBJECT
SHELL = rig.SHELL
EYE_L, EYE_R = rig.EYE_L, rig.EYE_R
TEETH_UP, TEETH_LO, TONGUE = rig.TEETH_UP, rig.TEETH_LO, rig.TONGUE
MESH_ORDER = rig.MESH_ORDER
REGIONS = retopo.REGIONS
REGION_ID = retopo.REGION_ID

job_from_argv = retopo.job_from_argv
write_json = retopo.write_json
announce = retopo.announce
verts_array = retopo.verts_array
world_bounds = retopo.world_bounds
triangle_count = retopo.triangle_count
get_int_attribute = retopo.get_int_attribute
activate = retopo.activate
setup_world = retopo.setup_world
add_lights = retopo.add_lights
make_camera = retopo.make_camera
render_to = retopo.render_to


def open_rig():
    import bpy

    # the job's bound, hash-verified rig when it binds one (a replay),
    # otherwise the frozen 0.3.0
    source = retopo.bound_input(RIG_BLEND)
    if not source.is_file():
        raise SystemExit(f"frozen rig missing: {source}")
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    missing = [n for n in MESH_ORDER if n not in bpy.data.objects]
    if missing:
        raise SystemExit(f"the frozen rig is missing objects: {missing}")
    return {name: bpy.data.objects[name] for name in MESH_ORDER}


def open_stage(path):
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)


def save_as(path) -> str:
    import bpy

    path = Path(path).resolve()
    for frozen in (RIG_DIR.resolve(), RETOPO_DIR.resolve()):
        if frozen == path or frozen in path.parents:
            raise SystemExit(
                f"refusing to write inside a frozen directory: {path}")
    if path == retopo.MASTER_BLEND.resolve():
        raise SystemExit("refusing to write the approved 0.1.0 master")
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=False,
                                copy=False)
    return str(path)


def frozen_manifests() -> dict:
    """What this run derives from (see `lb_rig.common.frozen_manifest`)."""
    bound = retopo.bound_input_record()
    if bound is not None:
        return {"bound_input": bound}
    return {
        directory.name: json.loads(
            (directory / "FROZEN.json").read_text(encoding="utf-8"))
        for directory in (RETOPO_DIR, RIG_DIR)
    }
