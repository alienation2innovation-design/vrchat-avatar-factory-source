"""Render one checkpoint board: APPROVED MESHY beside PC RETOPO.

Driven per checkpoint, e.g.

    python tools/lb_retopo.py s9_board --set label=R1 \
        --set source=stages/r1_scaffold.blend --set views=standard,deform

The master is opened and the candidate appended into it, so both are lit
and framed identically. Every panel is a pair: master left (orange tab),
candidate right (blue tab). A third pass draws the candidate's real
wireframe over its own shaded pass, because topology is the thing under
review and a shaded render hides it.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402

from blender_scripts.authoring.lb_retopo import boards, common  # noqa: E402

#: WHAT A BOARD IS A COMPARISON OF. The clay material was built and
#: assigned inside `for obj in candidate:` only, while the master
#: rendered with its own textures -- so a board labelled a clay
#: comparison was TEXTURED MASTER beside CLAY CANDIDATE. That is two
#: rendering treatments of two different subjects presented as a
#: comparison of FORM, and the treatment difference is exactly the kind
#: of difference the reader is being asked to judge.
TREATMENTS = ("clay", "textured")


def treatment_record(master_clay, candidate_clay) -> dict:
    """Which treatment each subject got, and whether they match.

    `comparison_matched` is FALSE whenever the clay treatment does not
    cover both subjects. It is derived from the two flags and is never
    asserted.
    """
    master = TREATMENTS[0] if master_clay else TREATMENTS[1]
    candidate = TREATMENTS[0] if candidate_clay else TREATMENTS[1]
    matched = bool(master_clay) == bool(candidate_clay)
    record = {
        "master": master,
        "candidate": candidate,
        "comparison_matched": matched,
        "matched_means": "both subjects were rendered under the SAME "
                         "surface treatment, so a difference the reader "
                         "sees is a difference of form",
    }
    if not matched:
        record["why_not_matched"] = (
            f"the master rendered {master} and the candidate rendered "
            f"{candidate}; some of what the reader sees is a difference of "
            f"treatment, not of form")
    return record


def audit_board_record(record) -> list:
    """Complaints about a board record that overstates its own comparison.

    Empty means the record's `comparison_matched` agrees with the
    treatments it reports. A record claiming a matched comparison with
    one-sided clay is the exact document this stage used to write, and
    it fails here.
    """
    treatments = record.get("treatments")
    if not isinstance(treatments, dict):
        return ["the board record does not say which treatment each "
                "subject got"]
    problems = []
    for subject in ("master", "candidate"):
        if treatments.get(subject) not in TREATMENTS:
            problems.append(
                f"the {subject}'s treatment is "
                f"{treatments.get(subject)!r}, which is not one of "
                f"{list(TREATMENTS)}")
    if "comparison_matched" not in treatments:
        problems.append("the record does not state comparison_matched")
        return problems
    truth = treatments.get("master") == treatments.get("candidate")
    if bool(treatments["comparison_matched"]) != truth:
        problems.append(
            f"the record claims comparison_matched="
            f"{treatments['comparison_matched']!r} while the master "
            f"rendered {treatments.get('master')!r} and the candidate "
            f"rendered {treatments.get('candidate')!r}")
    return problems


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    label = str(job.get("label", "R"))
    source = Path(job["source"])
    if not source.is_absolute():
        source = out_dir / source
    view_sets = str(job.get("views", "standard")).split(",")
    px = int(job.get("px", 1100))
    exposure = float(job.get("exposure", 0.0))
    started = time.time()

    master = common.open_master()
    master.hide_render = False
    bounds = common.world_bounds([master])
    common.setup_world()
    common.add_lights(bounds)

    names = [n for n in str(job.get("objects", "")).split(",") if n]
    if not names:
        names = [common.SHELL_OBJECT]
    candidate = boards.append_objects(source, names)
    if not candidate:
        raise SystemExit(f"appended nothing from {source}")
    offset = job.get("offset")
    if offset:
        boards.unnormalise(candidate, [float(v) for v in
                                       str(offset).split(",")])
        bpy.context.view_layer.update()
    # A white untextured mesh under the master's own three-point rig
    # blows out to a flat sheet exactly where the detail under review
    # is. A mid-grey clay material keeps the form readable; the textured
    # candidate turns it off.
    # OPT-IN, default off, so no board that already exists changes shape
    # or gets re-rendered differently by accident. With clay_master=1
    # the SAME clay covers both subjects and the board becomes a matched
    # comparison of form; without it the record says plainly that it is
    # not one.
    clay_master = bool(int(job.get("clay_master", 0)))
    clay = None
    if bool(job.get("clay", True)):
        clay = bpy.data.materials.new("lb_clay")
        clay.use_nodes = True
        bsdf = clay.node_tree.nodes["Principled BSDF"]
        # MEASURED, not picked: Lord Beeruz's lavender reads 0.35 in the
        # sRGB-encoded base-colour texture, which is 0.10 in the linear
        # space a Principled base colour lives in. A 0.52 clay is five
        # times brighter than the character beside it and saturates to a
        # flat white sheet under the same lights and the same exposure.
        bsdf.inputs["Base Color"].default_value = (0.13, 0.125, 0.12, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.55
        bsdf.inputs["Metallic"].default_value = 0.0
    # Smooth BY ANGLE, not everywhere. Blanket smooth shading across the
    # lip crease and the eye-socket rim spreads their highlights into
    # spikes that look like broken geometry and are not.
    smooth_angle = float(job.get("smooth_angle_deg", 45.0))
    for obj in candidate:
        if obj.type != "MESH":
            continue
        for poly in obj.data.polygons:
            poly.use_smooth = True
        common.activate(obj)
        try:
            bpy.ops.object.shade_smooth_by_angle(
                angle=smooth_angle * 3.14159265 / 180.0)
        except Exception:
            pass
        if clay is not None:
            obj.data.materials.clear()
            obj.data.materials.append(clay)

    # The master keeps its own textures unless the opt-in covers it too.
    master_got_clay = False
    if clay is not None and clay_master and master.type == "MESH":
        master.data.materials.clear()
        master.data.materials.append(clay)
        master_got_clay = True
    treatments = treatment_record(master_got_clay, clay is not None)

    board_dir = out_dir / "boards" / label
    panels, records = [], []
    for set_name in view_sets:
        for view, direction, focus, span, offset in \
                boards.VIEW_SETS[set_name]:
            cam, extent = common.make_camera(
                bounds, direction, focus_z=focus, span=span,
                offset_x=offset, name=f"cam_{label}_{view}")

            boards.set_visible(candidate, False)
            master.hide_render = False
            left_path = common.render_to(
                board_dir / f"master_{view}.png", cam, px=px,
                exposure=exposure)

            master.hide_render = True
            boards.set_visible(candidate, True)
            right_path = common.render_to(
                board_dir / f"retopo_{view}.png", cam, px=px,
                exposure=exposure)

            left = boards.load_png(left_path)
            right = boards.load_png(right_path)
            wire = boards.wire_overlay(right, candidate, cam, extent, px)
            wire_path = boards.save_png(board_dir / f"wire_{view}.png", wire)
            pair = boards.stack_pair(left, right)
            pair_path = boards.save_png(
                board_dir / f"compare_{view}.png", pair)

            panels.append(pair)
            records.append({"view": view, "set": set_name,
                            "master": left_path, "retopo": right_path,
                            "wire": wire_path, "compare": pair_path})
            bpy.data.objects.remove(cam, do_unlink=True)
            master.hide_render = False

    sheet = boards.grid(panels, columns=2)
    sheet_path = boards.save_png(board_dir / f"{label}_contact_sheet.png",
                                 sheet)
    wire_sheet = boards.grid(
        [boards.load_png(r["wire"])[:, :, :3] for r in records], columns=2)
    wire_sheet_path = boards.save_png(
        board_dir / f"{label}_wireframe_sheet.png", wire_sheet)

    report = {
        "stage": "s9_board", "label": label,
        "source": source.as_posix(),
        "objects": [o.name for o in candidate],
        "view_sets": view_sets,
        "panels": records,
        "contact_sheet": sheet_path,
        "wireframe_sheet": wire_sheet_path,
        "legend": {"left_orange_tab": "APPROVED MESHY MASTER 0.1.0",
                   "right_blue_tab": "PC RETOPO 0.2.0 candidate"},
        "treatments": treatments,
        "wall_seconds": round(time.time() - started, 1),
    }
    common.write_json(out_dir / f"board_{label}.json", report)
    common.announce({"stage": "s9_board", "ok": True, "label": label,
                     "treatments": treatments,
                     "comparison_matched": treatments["comparison_matched"],
                     "contact_sheet": sheet_path,
                     "wireframe_sheet": wire_sheet_path})


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
