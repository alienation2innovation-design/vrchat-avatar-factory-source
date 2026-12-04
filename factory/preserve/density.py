# factory/preserve/density.py
"""The adaptive refinement ladder (spec 6.6). A density is a DECISION."""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Callable

from factory.fidelity import sealed
from factory.preserve.refusals import refuse


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    """MACHINE limits ("the host can measure this many"), declared in the call
    and recorded; never a quality budget. There is no triangle ceiling."""
    max_levels: int
    max_candidate_faces: int
    wall_clock_s: float


@dataclass(frozen=True, slots=True)
class LevelRecord:
    level: int
    edge_m_by_subregion: dict
    faces: int
    rows: tuple
    failing_regions: tuple
    buffer_ok: bool
    seconds: float


@dataclass(frozen=True, slots=True)
class DensitySelection:
    source_sha256: str
    selected_level: int
    edge_m_by_subregion: dict
    levels: tuple
    converged: bool
    digest: str


def _within_repeatability(a: LevelRecord, b: LevelRecord, repeatability: dict) -> bool:
    ka = {(r["measure"], r["key"], r["region_id"]): r["value"] for r in a.rows}
    kb = {(r["measure"], r["key"], r["region_id"]): r["value"] for r in b.rows}
    for key, va in ka.items():
        if key not in kb:
            return False
        tol = ((repeatability.get(key[0]) or {}).get(key[2]) or {}).get(key[1])
        if tol is None:
            return False
        if abs(va - kb[key]) > tol:
            return False
    return True


def select_quality_density(*, source_sha256: str, subregions, initial_edge_m,
                           refine_factor: float, produce: Callable, evaluate: Callable,
                           buffers_ok: Callable, repeatability: dict, limits: ResourceLimits
                           ) -> DensitySelection:
    if refine_factor <= 1.0:
        raise ValueError("refine_factor must exceed 1.0")
    # one starting edge, or a 3.3 density request per sub-region (Amendment 5)
    if isinstance(initial_edge_m, dict):
        edge = {r.region_id: float(initial_edge_m[r.region_id]) for r in subregions.regions}
    else:
        edge = {r.region_id: float(initial_edge_m) for r in subregions.regions}
    levels: list[LevelRecord] = []
    started = time.time()
    last_pass: LevelRecord | None = None

    def stop(limit: str):
        refuse("QUALITY_MASTER_DENSITY_UNRESOLVED",
               f"the ladder did not converge within {limit}",
               limit=limit, levels=[asdict(l) for l in levels], edge=edge)

    for level in range(limits.max_levels):
        t0 = time.time()
        # a level whose PROJECTED time (the previous level's, scaled by the
        # refinement factor squared: faces x4 per halving) would overrun the
        # declared wall clock is not started; the record so far is the evidence
        if levels and (t0 - started) + levels[-1].seconds * refine_factor ** 2 > limits.wall_clock_s:
            stop("wall_clock_s (projected)")
        surface, extras = produce(dict(edge))
        faces = int(extras.get("faces", 0))
        if faces > limits.max_candidate_faces:
            levels.append(LevelRecord(level, dict(edge), faces, (), tuple(edge), False, time.time() - t0))
            stop("max_candidate_faces")
        rows, failing = evaluate(surface, extras)
        # the buffers are part of the passing condition (spec 6.6 step 4): a
        # level that passes fidelity but not the buffers is not a pass
        ok_buffers = bool(buffers_ok(surface, extras)) if not failing else False
        record = LevelRecord(level, dict(edge), faces, tuple(rows), tuple(failing), ok_buffers,
                             time.time() - t0)
        levels.append(record)
        passed = not failing and ok_buffers
        if passed:
            if last_pass is not None and _within_repeatability(last_pass, record, repeatability):
                # denser changed nothing the instruments can see: the LOWER
                # density of the pair is the selection
                selection = DensitySelection(
                    source_sha256, last_pass.level, dict(last_pass.edge_m_by_subregion),
                    tuple(levels), True, sealed.digest_of({
                        "schema": "af-preserve-density-selection/1", "source_sha256": source_sha256,
                        "selected_level": last_pass.level,
                        "levels": [asdict(l) for l in levels]}))
                return selection
            last_pass = record
            # a passing level is refined uniformly by one step to test convergence
            for r in edge:
                edge[r] = edge[r] / refine_factor
        else:
            # only the failing regions are refined; a fidelity pass whose
            # buffers disagree names no region, so every region is refined
            for r in failing or list(edge):
                if r in edge:
                    edge[r] = edge[r] / refine_factor
        if time.time() - started > limits.wall_clock_s:
            stop("wall_clock_s")
    stop("max_levels")
