"""Apply H1-H3 once, then run the frozen c007 proof order to first red."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_compat, c5_derive as D, c5_torso
from tools import c007_rev4c_plan as R
from tools import c007_rev4f_plan as E
from tools import c007_rev4g_census as BASELINE


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev4g"
LEDGER = OUT / "EXPERIMENT-LEDGER.json"
DIRECTIVE = "docs/handoffs/2026-10-16-c007-rev4g-close-the-holes.md"
EXPERIMENT_ID = "REV4G_E1_TOPOLOGY_SAFE_COLLAPSE_AND_BOUNDED_HOLE_CLOSE"


def _write(document):
    OUT.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(document, indent=2) + "\n", "utf-8")


def _majority_face_zones(faces, vertex_zones):
    result = []
    for face in np.asarray(faces, np.int64):
        values, counts = np.unique(vertex_zones[face], return_counts=True)
        result.append(values[int(np.argmax(counts))])
    return np.asarray(result, object)


def main():
    baseline = json.loads(BASELINE.PATH.read_text("utf-8"))
    if baseline.get("hole_count") != 10:
        raise RuntimeError("rev4g baseline census does not contain ten holes")
    ledger = {
        "schema": "af-c007-rev4g-ledger/1",
        "directive": DIRECTIVE,
        "baseline_census": BASELINE.PATH.relative_to(ROOT).as_posix(),
        "experiment_limit": 2,
        "experiments": [{"id": EXPERIMENT_ID, "status": "RUNNING"}],
        "blender_started": False,
        "c007": "NOT_STARTED",
    }
    _write(ledger)  # ledger line exists before the experiment

    prepared = R._prepare_loops()
    assembled = C.assemble_ruled_pocket_surface(
        prepared["cut"], prepared["offset"]["vertices"],
        target_edge_length_m=prepared["target_edge"])
    contract = assembled["join_relaxation_contract"]
    relaxed = C.relax_join_rows(
        assembled["vertices"], zone=contract["zone"],
        above_row=contract["above_row"], join_rows=contract["join_rows"],
        reference_vertices=prepared["offset"]["vertices"],
        reference_faces=prepared["cut"]["cloth"]["faces"],
        rows=2, iterations=10)
    derived = C.derive_whole_surface(
        relaxed["vertices"], assembled["faces"],
        target_faces=E.TARGET_FACES)
    vertex_zones = np.asarray(assembled["face_zone"], object)[
        np.asarray(derived["source_face_ids"], np.int64)]
    closed = C.close_small_holes(
        derived["vertices"], derived["faces"], max_vertices=6,
        declared_interface_count=4, vertex_zones=vertex_zones)
    points = np.asarray(closed["vertices"], float)
    faces = np.asarray(closed["faces"], np.int64)
    face_zones = _majority_face_zones(faces, vertex_zones)

    order = ["G4", "G2_POST_S2", "G3", "relief_smoothness",
             "stretch", "tris", "correspondence"]
    table = {"order": order}
    faults = D.directed_edge_faults(faces)
    components, _labels = D.components(faces)
    g4_problems = []
    if components != 1:
        g4_problems.append(f"delivered surface has {components} components")
    if faults["same_direction_twice"]:
        g4_problems.append("delivered surface has same-direction edges")
    if faults["non_manifold_edges"]:
        g4_problems.append("delivered surface has non-manifold edges")
    table["G4"] = {
        "status": "PASS" if not g4_problems else "FAIL",
        "measurements": {
            "connected_components": int(components), **faults,
            "s2": derived["report"],
        }, "problems": g4_problems}

    delivered = {
        "vertices": points, "faces": faces,
        "source_face_ids": derived["source_face_ids"],
    }
    loft_faces = E._delivered_zone_faces(
        delivered, assembled["face_zone"],
        (C.AUTHORED_UNDER_GARMENT_LOFT,))
    g2_metrics = C.band_quality(points, faces, loft_faces)
    g2_problems = C.source_band_row_problems(
        "authored-under-garment-loft", g2_metrics)
    table["G2_POST_S2"] = {
        "status": "PASS" if not g2_problems else "FAIL",
        "measurements": g2_metrics, "problems": g2_problems}

    ring_problems = []
    rings = None
    if not g4_problems and not g2_problems:
        try:
            rings = C.classify_boundary_rings(points, faces)
        except (RuntimeError, ValueError) as exc:
            ring_problems.append(str(exc))
    else:
        ring_problems.append("not measured after earlier frozen red")
    loop_census = C._boundary_loop_census(
        points, faces, vertex_zones=vertex_zones,
        declared_interface_count=4)
    table["G3"] = {
        "status": "PASS" if not ring_problems else "FAIL",
        "measurements": {"classified_rings": rings,
                         "loop_census": loop_census},
        "problems": ring_problems}

    stopped = bool(g4_problems or g2_problems or ring_problems)
    relief = None
    zone_smoothness = None
    relief_problems = []
    smoothness_problems = []
    if not stopped:
        exposed_source_faces = np.flatnonzero(
            np.asarray(assembled["face_zone"], object) == C.EXPOSED_ZONE)
        exposed_source_vertices = np.unique(
            np.asarray(assembled["faces"], np.int64)[
                exposed_source_faces].ravel())
        bands = {name: tuple(row["value"]) for name, row in
                 prepared["parameters"]["parameters"][
                     "relief_bands_3d"].items()}
        open_edges = set()
        for value in rings.values():
            subloops = (value if value and isinstance(value[0], list)
                        else [value])
            for loop in subloops:
                open_edges.update((loop[index], loop[(index + 1) % len(loop)])
                                  for index in range(len(loop)))
        authored = face_zones != C.EXPOSED_ZONE
        relief = c5_torso.relief_metrics(
            points, faces, np.asarray(relaxed["vertices"], float),
            D.tri_vertex_normals(
                np.asarray(relaxed["vertices"], float),
                np.asarray(assembled["faces"], np.int64)),
            exposed_source_vertices, authored_face=authored,
            declared_open_edges=open_edges, bands=bands,
            source_faces=np.asarray(assembled["faces"], np.int64))
        relief_problems = c5_compat.relief_problems(relief)
        zone_smoothness = C.garment_zone_smoothness_metrics_v1(
            points, faces, face_zones)
        smoothness_problems = C.garment_zone_smoothness_problems(
            {"garment_zone_smoothness": zone_smoothness})
    combined = relief_problems + smoothness_problems
    table["relief_smoothness"] = {
        "status": ("NOT_RUN_AFTER_FROZEN_RED" if stopped else
                   ("PASS" if not combined else "FAIL")),
        "measurements": {"relief": relief,
                         "garment_zone_smoothness": zone_smoothness},
        "problems": combined}
    stopped = stopped or bool(combined)
    stop_name = next((name for name in order[:4]
                      if table[name]["status"] == "FAIL"), None)
    for name in order[4:]:
        table[name] = {
            "status": (f"NOT_RUN_AFTER_{stop_name}" if stopped else
                       "PENDING"), "problems": []}
    table["all_green"] = False
    table["c007_launch"] = "REFUSED_NOT_ALL_GREEN"
    blocker = (table[stop_name]["problems"][0] if stop_name else
               "remaining frozen proof stages are pending")

    ledger.update({
        "source_sha256": prepared["authority"]["glb_sha256"],
        "source_task_id": prepared["authority"]["meshy_task_id"],
        "parameters_sha256": prepared["parameters"]["sha256"],
        "plan_table": table,
        "all_green_host_plan": False,
        "blocker": blocker,
        "blender_started": False,
        "c007": "NOT_STARTED",
        "H1": {
            "status": "PASS" if derived["report"].get(
                "cleanup_deleted_faces") == 0 else "FAIL",
            "s2": derived["report"],
            "unexpected_holes_after_collapse": int(sum(
                not row["declared_interface"] for row in
                closed["report"]["before"])),
        },
        "H2": closed["report"],
        "H3": {"loop_census": loop_census,
               "expected_declared_interfaces": 4},
    })
    ledger["experiments"][0] = {
        "id": EXPERIMENT_ID,
        "status": "STOP_FIRST_RED" if stopped else "KEEP_ALL_GREEN",
        "H1": ledger["H1"], "H2": ledger["H2"], "H3": ledger["H3"],
    }
    _write(ledger)

    lines = [
        "# c007 rev 4g report", "",
        "## Baseline hole census", "",
        "| Size | Vertex ids | Zone | Origin |", "|---:|---|---|---|",
    ]
    lines.extend(
        f"| {row['size']} | `{row['vertex_ids']}` | {row['zone']} | "
        f"{row['origin_step']} |" for row in baseline["holes"])
    lines += [
        "", "## H1 / H2", "",
        f"- H1: {ledger['H1']['status']}; cleanup deleted "
        f"{derived['report']['cleanup_deleted_faces']} faces; "
        f"unexpected holes after collapse "
        f"{ledger['H1']['unexpected_holes_after_collapse']}.",
        f"- H2: closed {closed['report']['closed_count']} residual holes; "
        f"remaining loop sizes "
        f"{[row['size'] for row in closed['report']['after']] }.",
        "", "## Frozen proof order", "", "| Gate | Status |",
        "|---|---|",
    ]
    lines.extend(f"| {name} | {table[name]['status']} |" for name in order)
    lines += ["", "## Stop", "", blocker, "",
              "No Blender process or c007 candidate was started."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", "utf-8")
    print(json.dumps({
        "H1": ledger["H1"], "H2_closed": closed["report"]["closed_count"],
        "loop_sizes": [row["size"] for row in loop_census],
        "plan_table": table, "blocker": blocker,
        "blender_started": False,
    }, indent=2))
    return 1 if stopped else 2


if __name__ == "__main__":
    raise SystemExit(main())
