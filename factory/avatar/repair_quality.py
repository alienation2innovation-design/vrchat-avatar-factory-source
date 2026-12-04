"""Fail-closed quality checks for topology transition repairs.

Closed/manifold geometry can still be visibly unusable when a writer joins
radically different boundary densities with a graded triangle fan.  These
checks are dependency-free so Blender writers can run them before saving.
"""
from __future__ import annotations


MAX_LOOP_COUNT_RATIO = 1.15
MAX_EDGE_SPACING_RATIO = 1.35
MAX_SURVIVOR_DISPLACEMENT_MM = 5.0


def repair_topology_problems(report, *, max_loop_count_ratio=MAX_LOOP_COUNT_RATIO,
                             max_edge_spacing_ratio=MAX_EDGE_SPACING_RATIO,
                             max_survivor_displacement_mm=MAX_SURVIVOR_DISPLACEMENT_MM) -> list:
    """Return reasons a transition repair cannot advance as clean topology."""
    if not isinstance(report, dict):
        return ["no repair report: transition topology is unproven"]
    bands = report.get("bands")
    if not isinstance(bands, dict) or not bands:
        return ["repair report has no measured transition bands"]
    out = []
    for name, band in bands.items():
        if not isinstance(band, dict):
            out.append(f"repair band {name}: measurements are missing")
            continue
        loops = band.get("boundary_loops")
        edge_lo = band.get("edge_lower_mm")
        edge_hi = band.get("edge_upper_mm")
        displacement = band.get("max_displacement_of_survivors_mm")
        if not (isinstance(loops, (list, tuple)) and len(loops) == 2 and all(float(x) > 0 for x in loops)):
            out.append(f"repair band {name}: two positive boundary-loop counts were not measured")
        else:
            ratio = max(float(loops[0]), float(loops[1])) / min(float(loops[0]), float(loops[1]))
            if ratio > max_loop_count_ratio:
                out.append(f"repair band {name}: loop-count ratio {ratio:.2f} exceeds {max_loop_count_ratio:.2f}; graded triangle-fan lofts are refused")
        if edge_lo is None or edge_hi is None or float(edge_lo) <= 0 or float(edge_hi) <= 0:
            out.append(f"repair band {name}: positive boundary edge spacing was not measured")
        else:
            ratio = max(float(edge_lo), float(edge_hi)) / min(float(edge_lo), float(edge_hi))
            if ratio > max_edge_spacing_ratio:
                out.append(f"repair band {name}: edge-spacing ratio {ratio:.2f} exceeds {max_edge_spacing_ratio:.2f}; retopologise matching transition loops first")
        if displacement is None:
            out.append(f"repair band {name}: survivor displacement was not measured")
        elif float(displacement) > max_survivor_displacement_mm:
            out.append(f"repair band {name}: survivor displacement {float(displacement):.3f} mm exceeds {max_survivor_displacement_mm:.3f} mm")
    return out
