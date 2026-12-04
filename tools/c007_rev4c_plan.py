"""Run the c007 rev-4c L1-L5 ruled-loft experiment on the host."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory import source_authority
from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from factory.avatar import c5_torso
from factory.avatar import derivation_contract as DC
from factory.avatar import torso_source_parameters as SP
from tools import c007_tall_loft_plan as T


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev4"
LEDGER = OUT / "EXPERIMENT-LEDGER.json"
EXPERIMENT_ID = "REV4C_EQUAL_COUNT_RULED_L1_L5"
DIRECTIVE = "docs/handoffs/2026-10-16-c007-rev4c-ruled-loft.md"


def _write(ledger):
    OUT.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", "utf-8")


def _start():
    ledger = json.loads(LEDGER.read_text("utf-8"))
    if any(row.get("id") == EXPERIMENT_ID for row in ledger["experiments"]):
        raise RuntimeError(f"experiment already recorded: {EXPERIMENT_ID}")
    ledger["directive"] = DIRECTIVE
    ledger["experiments"].append({"id": EXPERIMENT_ID, "status": "RUNNING"})
    ledger["blender_started"] = False
    ledger["c007"] = "NOT_STARTED"
    _write(ledger)
    return ledger, len(ledger["experiments"]) - 1


def _prepare_loops(wall_cut=False, exact_planes=False):
    authority = source_authority.resolve("lord-z", repo_root=ROOT)
    contract = DC.load(repo_root=ROOT, authority=authority)
    parameters = SP.load(repo_root=ROOT, authority=authority)
    vertices, faces, colours = c5_torso.load_master(authority["glb_path"])
    vertices, faces, colours, registration = DC.register_and_weld_master(
        vertices, faces, colours, repo_root=ROOT, authority=authority,
        contract=contract)
    skin_vertex = DC.skin_mask(colours, contract)
    face_skin = skin_vertex[faces].sum(axis=1) >= 2
    garment_zone, garment_component = T._shorts_component(faces, face_skin)
    pocket = C.detect_hem_pocket(
        {"vertices": vertices, "faces": faces}, garment_zone)
    if not pocket["present"]:
        raise RuntimeError("source hem-pocket detector did not fire")

    z_min = float(SP.value(parameters, "cut_planes", "lower_shorts_z_m"))
    z_max = float(SP.value(parameters, "cut_planes", "upper_girdle_z_m"))
    x_max = abs(float(SP.value(
        parameters, "shoulder_planes", "left_x_m")))
    tail_center = np.asarray(SP.value(
        parameters, "ring_heights", "tail_root_center_m"), float)
    tail_radius = float(SP.value(
        parameters, "ring_heights", "tail_root_radius_m"))
    centres = vertices[faces].mean(axis=1)
    margin = 0.02 if exact_planes else 0.0          # seam order: a wider window, then EXACT plane cuts below, so no cut boundary is a ragged face edge
    spatial = ((centres[:, 2] >= z_min - margin) & (centres[:, 2] <= z_max + margin) &
               (np.abs(centres[:, 0]) <= x_max + margin))
    tail_drop = (spatial & (centres[:, 1] > 0.12) &
                 (np.abs(centres[:, 0]) < max(0.05, tail_radius * 1.4)) &
                 (centres[:, 2] < tail_center[2]))
    base_ids, cleanup = T._largest(
        np.flatnonzero(spatial & ~tail_drop), faces)
    local_v, local_f, local_ids = T._compact(vertices, faces, base_ids)
    plane_cuts = None
    if exact_planes:
        from factory.avatar import region_derive as _R
        plane_cuts = []
        for name, centre, normal in (("upper-girdle z", [0.0, 0.0, z_max], [0.0, 0.0, 1.0]), ("hip z", [0.0, 0.0, z_min], [0.0, 0.0, -1.0]),
                                     ("shoulder +x", [x_max, 0.0, 0.0], [1.0, 0.0, 0.0]), ("shoulder -x", [-x_max, 0.0, 0.0], [-1.0, 0.0, 0.0])):
            local_v, local_f, local_ids, _ring, report = _R.snap_then_split_plane_tri(local_v, local_f, local_ids, centre=centre, normal=normal, keep="neg", snap_epsilon_m=0.0)
            plane_cuts.append({"plane": name, **{k: v for k, v in report.items() if not isinstance(v, (list, dict))}})
        # the upper-girdle ring is exact on its plane but sliced mid-face (edges from 0.1 mm up): merge its short edges (H1) before anything is built on it
        top = [lp for lp in D.boundary_loops_tri(local_f) if float(np.abs(local_v[np.asarray(lp), 2] - z_max).max()) < 1e-9]
        if len(top) == 1:
            merged = C.merge_boundary_slivers(local_v, local_f, top[0], min_edge_m=0.4 * float(T._allocation_edge_length(local_v, local_f)[0]), max_deviation_m=2e-5)
            local_v, local_f, local_ids = merged["vertices"], merged["faces"], local_ids[merged["alive_faces"]]
            plane_cuts.append({"plane": "upper-girdle ring merge", **merged["report"]})
        count, labels = D.components(local_f)
        if count != 1:
            sizes = np.bincount(labels)
            keep_faces = labels == int(np.argmax(sizes))
            local_f = local_f[keep_faces]
            local_ids = local_ids[keep_faces]
            used = np.unique(local_f.ravel())
            remap = np.full(len(local_v), -1, np.int64)
            remap[used] = np.arange(len(used))
            local_v, local_f = local_v[used], remap[local_f]
            plane_cuts.append({"plane": "largest component", "dropped_faces": int((~keep_faces).sum())})

    z_hem = float(pocket["hem_z_m"])
    depth_m = float(pocket["depth_mm"]) / 1000.0
    wall = None
    if wall_cut:
        # rev 12 W1: the cloth cut plane is where the cloth is a wall in every azimuth sector, found by detector.  The skin cut is unchanged.
        start_z = z_hem - depth_m
        ring = local_v[np.abs(local_v[:, 2] - start_z) < 0.001]
        wall = C.wall_cut_plane(local_v, local_f, start_z=start_z, centre_xy=ring[:, :2].mean(axis=0))
        problems = C.wall_cut_problems(wall)
        if problems:
            raise RuntimeError("; ".join(problems))
        depth_m = z_hem - float(wall["plane_z_m"])
    cut = C.cut_hem_pocket(
        local_v, local_f, local_ids, z_hem=z_hem,
        skin_offset_m=0.0015, cloth_depth_m=depth_m)
    cloth_v = cut["cloth"]["vertices"]
    cloth_f = cut["cloth"]["faces"]
    cloth_loop = cut["cloth"]["hem_loop"]
    skin_loop = cut["skin"]["hem_loop"]
    skin_points = cut["skin"]["vertices"][np.asarray(skin_loop, np.int64)]
    cloth_points = cloth_v[np.asarray(cloth_loop, np.int64)]
    gap = C.contour_radial_gap(skin_points, cloth_points)
    t_mean = float(gap["signed_mean_mm"])
    remaining = [loop for loop in D.boundary_loops_tri(cloth_f)
                 if set(loop) != set(cloth_loop)]
    hip_loops = sorted(
        remaining,
        key=lambda loop: float(cloth_v[np.asarray(loop), 2].mean()))[:2]
    offset = C.offset_cloth_sheet(
        cloth_v, cloth_f, hem_loop=cloth_loop, hip_loops=hip_loops,
        t_mm=t_mean, iterations=0, feather_rings=3, radial_only=True)
    target_edge, edge_derivation = T._allocation_edge_length(local_v, local_f)
    offset_cloth_points = offset["vertices"][np.asarray(cloth_loop, np.int64)]
    return {
        "authority": authority,
        "parameters": parameters,
        "registration": registration,
        "garment_component": garment_component,
        "cleanup": cleanup,
        "pocket": pocket,
        "wall_cut": wall,
        "plane_cuts": plane_cuts,
        "cut": cut,
        "gap": gap,
        "offset": offset,
        "target_edge": target_edge,
        "edge_derivation": edge_derivation,
        "skin_points": skin_points,
        "cloth_points": offset_cloth_points,
    }


def main():
    ledger, row_index = _start()
    prepared = _prepare_loops()
    loft = C.ruled_loft_hem_pocket(
        prepared["skin_points"], prepared["cloth_points"],
        target_edge_length_m=prepared["target_edge"], _legacy_count=393)
    report = loft["report"]
    crossing = report["first_crossing"]
    status = "REJECT_L5_ROW_CROSSING" if crossing else "KEEP_L5_GREEN"
    blocker = (f"L5 first crossing at row {crossing['row']}: "
               f"{crossing['reason']}" if crossing else
               "L1-L5 green; downstream host proof not run by this probe")
    ledger.update({
        "source_sha256": prepared["authority"]["glb_sha256"],
        "source_task_id": prepared["authority"]["meshy_task_id"],
        "registration": prepared["registration"],
        "parameters_sha256": prepared["parameters"]["sha256"],
        "garment_component": prepared["garment_component"],
        "component_cleanup": prepared["cleanup"],
        "allocation_edge_derivation": prepared["edge_derivation"],
        "all_green_host_plan": False,
        "blocker": blocker,
        "blender_started": False,
        "c007": "NOT_STARTED",
        "plan_table": {
            "order": ["L5", "G4", "G2_POST_S2", "G3",
                      "relief_smoothness", "stretch", "tris",
                      "correspondence"],
            "L5": {
                "status": "FAIL" if crossing else "PASS",
                "measurements": {
                    "N": report["N"], "K": report["K"],
                    "first_crossing": crossing,
                },
                "problems": [blocker] if crossing else [],
            },
            **{name: {
                "status": "NOT_RUN_AFTER_L5_RED" if crossing
                          else "NOT_RUN_AFTER_L5_PROBE",
                "problems": [],
            } for name in ("G4", "G2_POST_S2", "G3",
                           "relief_smoothness", "stretch", "tris",
                           "correspondence")},
            "all_green": False,
            "c007_launch": "REFUSED_NOT_ALL_GREEN",
        },
    })
    ledger["experiments"][row_index] = {
        "id": EXPERIMENT_ID,
        "status": status,
        "detector": prepared["pocket"],
        "cuts": {
            "skin_cut_z_m": prepared["cut"]["skin_cut_z_m"],
            "cloth_cut_z_m": prepared["cut"]["cloth_cut_z_m"],
            "height_mm": prepared["cut"]["vertical_gap_mm"],
        },
        "uniform_offset": {
            "t_mean_mm": float(prepared["gap"]["signed_mean_mm"]),
            "report": prepared["offset"]["report"],
        },
        "loft": report,
    }
    _write(ledger)
    print(json.dumps({
        "status": status, "N": report["N"], "K": report["K"],
        "first_crossing": crossing,
        "per_row": report["per_row"],
        "blender_started": False,
    }, indent=2))
    return 1 if crossing else 2


if __name__ == "__main__":
    raise SystemExit(main())
