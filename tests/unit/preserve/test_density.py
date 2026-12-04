# tests/unit/preserve/test_density.py
import time

import numpy as np
import pytest


def _regions():
    return ("chest", "abdomen")


def _repeat():
    return {"distance": {r: {"src_to_cand_p95_mm": 0.1} for r in _regions()}}


class _Sim:
    """A simulated retopology: a region passes once its edge is fine enough;
    the measured value falls with the edge and settles."""
    def __init__(self, needed, settle=0.02):
        self.needed = needed; self.settle = settle; self.calls = []

    def produce(self, edge):
        self.calls.append(dict(edge))
        faces = int(sum(1.0 / e ** 2 for e in edge.values()))
        return object(), {"edge": dict(edge), "faces": faces}

    def evaluate(self, surface, extras):
        rows, failing = [], []
        for r, e in extras["edge"].items():
            value = max(self.settle, 5.0 * e / self.needed[r]) if e > self.needed[r] else self.settle
            rows.append({"measure": "distance", "key": "src_to_cand_p95_mm", "region_id": r,
                         "value": value, "pass": e <= self.needed[r]})
            if e > self.needed[r]:
                failing.append(r)
        return tuple(rows), tuple(failing)

    def buffers_ok(self, surface, extras):
        return True


def test_ladder_refines_only_failing_regions_and_selects_lowest_converged():
    from factory.preserve import density, subregions
    sim = _Sim({"chest": 0.006, "abdomen": 0.012})
    sel = density.select_quality_density(
        source_sha256="a" * 64, subregions=_FakeSet(_regions()), initial_edge_m=0.012,
        refine_factor=1.5, produce=sim.produce, evaluate=sim.evaluate, buffers_ok=sim.buffers_ok,
        repeatability=_repeat(), limits=density.ResourceLimits(12, 10_000_000, 60.0))
    assert sel.converged
    assert sel.edge_m_by_subregion["abdomen"] == 0.012          # never refined
    assert sel.edge_m_by_subregion["chest"] <= 0.006
    # the selected level is the FIRST passing level of the converged pair
    passing = [l for l in sel.levels if not l.failing_regions]
    assert sel.selected_level == passing[0].level
    # abdomen's edge stayed constant on every level except the one uniform
    # confirmation step that proves the selected level is stable
    assert all(l.edge_m_by_subregion["abdomen"] == 0.012 for l in sel.levels[:-1])
    assert sel.levels[-1].edge_m_by_subregion["abdomen"] < 0.012 and sel.levels[-1].level != sel.selected_level


def test_unresolved_at_declared_limits():
    from factory.preserve import density, refusals
    sim = _Sim({"chest": 1e-6, "abdomen": 0.012})           # chest never satisfiable
    with pytest.raises(refusals.Refused) as info:
        density.select_quality_density(
            source_sha256="a" * 64, subregions=_FakeSet(_regions()), initial_edge_m=0.012,
            refine_factor=1.5, produce=sim.produce, evaluate=sim.evaluate, buffers_ok=sim.buffers_ok,
            repeatability=_repeat(), limits=density.ResourceLimits(5, 10_000_000, 60.0))
    assert info.value.code == "QUALITY_MASTER_DENSITY_UNRESOLVED"
    assert info.value.evidence["limit"] == "max_levels" and len(info.value.evidence["levels"]) == 5


def test_a_best_of_bad_levels_is_not_selected():
    from factory.preserve import density, refusals
    sim = _Sim({"chest": 0.006, "abdomen": 0.012})
    sim.buffers_ok = lambda s, e: False                         # buffers never within noise
    with pytest.raises(refusals.Refused) as info:
        density.select_quality_density(
            source_sha256="a" * 64, subregions=_FakeSet(_regions()), initial_edge_m=0.012,
            refine_factor=1.5, produce=sim.produce, evaluate=sim.evaluate, buffers_ok=sim.buffers_ok,
            repeatability=_repeat(), limits=density.ResourceLimits(4, 10_000_000, 60.0))
    assert info.value.code == "QUALITY_MASTER_DENSITY_UNRESOLVED"


class _FakeSet:
    def __init__(self, ids):
        from factory.preserve.subregions import SubRegion
        self.regions = tuple(SubRegion(r, "centre", np.array([0]), 1.0, "d" * 64) for r in ids)
        self.digest = "s" * 64
        self.source_sha256 = "a" * 64


def test_the_ladder_accepts_per_region_initial_edges():
    """Amendment 5: B0's initial density is a 3.3 request per carrier
    component, so the ladder takes a mapping as well as one edge."""
    from factory.preserve import density
    regions = type("S", (), {"regions": tuple(type("R", (), {"region_id": r})() for r in ("a", "b"))})()
    seen = []

    def produce(edge):
        seen.append(dict(edge)); return {}, {"faces": 1}

    def evaluate(surface, extras):
        return [{"measure": "m", "key": "k", "region_id": r, "value": 0.0} for r in ("a", "b")], []
    sel = density.select_quality_density(source_sha256="a" * 64, subregions=regions, initial_edge_m={"a": 0.004, "b": 0.001},
                                         refine_factor=2.0, produce=produce, evaluate=evaluate,
                                         buffers_ok=lambda s, e: True,
                                         repeatability={"m": {"a": {"k": 0.0}, "b": {"k": 0.0}}},
                                         limits=density.ResourceLimits(4, 10**9, 60.0))
    assert seen[0] == {"a": 0.004, "b": 0.001} and seen[1] == {"a": 0.002, "b": 0.0005}
    assert sel.selected_level == 0 and sel.edge_m_by_subregion == {"a": 0.004, "b": 0.001}


def test_a_level_that_would_overrun_the_wall_clock_is_not_started():
    """B0 run 10: the last crop's fourth level ran into the stage timeout an
    hour after the crop's wall-clock budget was spent, and the whole run
    lost its report. A level is not started when the elapsed time plus the
    previous level's time scaled by the refinement factor squared (faces x4)
    would exceed the declared wall clock; the ladder stops with its record."""
    import time
    from factory.preserve import density, refusals
    regions = type("S", (), {"regions": tuple(type("R", (), {"region_id": r})() for r in ("a",))})()
    calls = []

    def produce(edge):
        calls.append(dict(edge)); time.sleep(0.2); return {}, {"faces": 1}

    def evaluate(surface, extras):
        return [{"measure": "m", "key": "k", "region_id": "a", "value": 0.0}], ["a"]
    with pytest.raises(refusals.Refused) as info:
        density.select_quality_density(source_sha256="a" * 64, subregions=regions, initial_edge_m=0.004,
                                       refine_factor=2.0, produce=produce, evaluate=evaluate,
                                       buffers_ok=lambda s, e: True, repeatability={"m": {"a": {"k": 0.0}}},
                                       limits=density.ResourceLimits(6, 10**9, 0.5))
    assert info.value.code == "QUALITY_MASTER_DENSITY_UNRESOLVED" and "projected" in info.value.evidence["limit"]
    assert len(calls) == 1 and len(info.value.evidence["levels"]) == 1     # the second level (0.8 s projected) never ran
