# tests/unit/preserve/test_spike_report.py
"""The spike's verdict logic on a synthetic two-domain crop, with a
synthetic remesher standing in for Blender."""
import numpy as np

from tests.unit.preserve.test_mesh import _grid
from tests.unit.preserve.test_partition import RULES


def _synthetic_remesh(arrays, meta):
    out, results = {}, []
    for k, patch in enumerate(meta["patches"]):
        V = arrays[f"V_{k}"] + np.array([0, 0, 0.003])
        out[f"Q_V_{k}"] = V; out[f"Q_F_{k}"] = arrays[f"F_{k}"]
        out[f"Q_QUADS_{k}"] = np.zeros((0, 4), dtype=np.int64)
        results.append({"name": patch["name"], "domain": patch["domain"], "faces": int(len(V))})
    return out, {"results": results}


def _arrays():
    from factory.preserve import mesh
    V, F = _grid(7, 7)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    return {"V": V, "F": F, "face_class": fc, "reachable": np.ones(len(F), bool),
            "source_face": np.arange(len(F))}, {"source_sha256": "a" * 64, "digest": "d" * 64}


def test_two_clean_domains_pass():
    from factory.preserve import spike
    arrays, meta = _arrays()
    result = spike.run_crop("chest_beside_vest", arrays, meta, np.arange(len(arrays["F"])), RULES,
                            remesh=_synthetic_remesh, edge_m=1 / 6, radius_m=0.5,
                            min_normal_dot=0.0, ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    assert result["pass"] is True and result["straddling_faces"] == 0
    assert len(result["pairs"]) == 1 and result["pairs"][0]["coincident"] is True
    assert spike.verdict([result]) == "PASS"


def test_a_crop_where_the_remesher_crosses_the_boundary_stops():
    from factory.preserve import spike

    def crossing_remesh(arrays, meta):
        out, m = _synthetic_remesh(arrays, meta)
        out["Q_V_0"] = out["Q_V_0"] + np.array([0.55, 0, 0])   # domain 0 shoved into domain 1
        return out, m
    arrays, meta = _arrays()
    result = spike.run_crop("front_back_near", arrays, meta, np.arange(len(arrays["F"])), RULES,
                            remesh=crossing_remesh, edge_m=1 / 6, radius_m=0.5, min_normal_dot=0.0,
                            ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    assert result["owners_match_patch"] is True           # op zero never crosses
    assert result["pass"] is False and "ambiguous" in result["why"] and result["ambiguous_vertices"] > 0
    assert spike.verdict([result]) == "STOP"


def test_a_boundary_vertex_that_drifted_across_the_loop_is_stitched_not_ambiguous():
    """MEASURED (B0 at 4 mm, 2026-09-12): 27 of 30 'ambiguous' raw vertices
    were boundary-ring vertices a few mm past their loop. A ring vertex within
    one edge of its loop is placed ON the loop by the stitch (both domains
    share it there); only an INTERIOR raw vertex is judged by the margin."""
    from factory.preserve import spike

    def drifting_remesh(arrays, meta):
        out, m = _synthetic_remesh(arrays, meta)
        V0 = out["Q_V_0"].copy()
        on_loop = np.isclose(V0[:, 0], 0.5) & (V0[:, 1] > 0.1) & (V0[:, 1] < 0.9)
        V0[on_loop, 0] += 0.05                                # 3 sample-edges' margin past the loop, < one edge
        out["Q_V_0"] = V0
        return out, m
    arrays, meta = _arrays()
    result = spike.run_crop("chest_beside_vest", arrays, meta, np.arange(len(arrays["F"])), RULES,
                            remesh=drifting_remesh, edge_m=1 / 6, radius_m=0.5, min_normal_dot=0.0,
                            ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    assert result["ambiguous_vertices"] == 0 and result["boundary_deferred_to_stitch"] > 0
    assert result["pass"] is True and result["pairs"][0]["coincident"] is True


def test_an_interior_vertex_that_drifted_across_the_loop_is_ambiguous():
    from factory.preserve import spike

    def drifting_remesh(arrays, meta):
        out, m = _synthetic_remesh(arrays, meta)
        V0 = out["Q_V_0"].copy()
        inner = np.isclose(V0[:, 0], 1 / 3) & np.isclose(V0[:, 1], 0.5)     # one interior vertex of domain 0
        V0[inner, 0] = 0.6                                                  # now over domain 1
        out["Q_V_0"] = V0
        return out, m
    arrays, meta = _arrays()
    result = spike.run_crop("chest_beside_vest", arrays, meta, np.arange(len(arrays["F"])), RULES,
                            remesh=drifting_remesh, edge_m=1 / 6, radius_m=0.5, min_normal_dot=0.0,
                            ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    assert result["ambiguous_vertices"] == 1 and result["pass"] is False


def _arrays_with_strip():
    from tests.unit.preserve.test_partition import _grid_with_strip
    V, F, fc, strip = _grid_with_strip()
    return {"V": V, "F": F, "face_class": fc, "reachable": np.ones(len(F), bool),
            "source_face": np.arange(len(F))}, {"source_sha256": "a" * 64, "digest": "d" * 64}, strip


def test_a_fused_item_crop_passes_and_records_provenance_coverage_and_registration():
    """Amendment 4 crop 2: the strand is inside the skin carrier; the report
    carries its provenance, coverage and registration and no gold loop."""
    from factory.preserve import spike
    from tests.unit.preserve.test_partition import RULES_V2
    arrays, meta, strip = _arrays_with_strip()
    result = spike.run_crop("strand_beside_skin", arrays, meta, np.arange(len(arrays["F"])), RULES_V2,
                            remesh=_synthetic_remesh, edge_m=1 / 6, radius_m=0.5, min_normal_dot=0.0,
                            ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    assert result["pass"] is True, result["why"]
    assert result["crop"] == "strand_beside_skin"                      # run 8 reported every crop as "gold"
    assert result["loops"] == ["skin|vest|0"]
    gold = result["items"]["gold"]
    assert gold["source_faces"] == int(strip.sum()) and gold["candidate_faces"] > 0 and gold["max_m"] < 1e-9
    assert gold["provenance_intact"] is True
    # the band is two sample edges (1/3 here): on a unit grid no face lies outside it, so the
    # measure reports None faces rather than a number; test_fused_items measures it at a real band
    assert all(v["agreement"] in (None, 1.0) for v in result["registration"].values())
    assert result["semantic_counts"]["gold"] > 0


def test_a_crop_whose_candidate_dropped_the_item_stops():
    from factory.preserve import spike
    from tests.unit.preserve.test_partition import RULES_V2
    arrays, meta, strip = _arrays_with_strip()

    def dropping_remesh(arrays_, meta_):
        out, m = _synthetic_remesh(arrays_, meta_)
        F0 = out["Q_F_0"]; V0 = out["Q_V_0"]
        # remove every face of the skin patch whose centroid is inside the strip
        c = V0[F0].mean(axis=1)
        keep = ~((c[:, 0] > 0.05) & (c[:, 0] < 0.4) & (c[:, 1] > 0.2) & (c[:, 1] < 0.8))
        out["Q_F_0"] = F0[keep]
        return out, m
    result = spike.run_crop("strand_beside_skin", arrays, meta, np.arange(len(arrays["F"])), RULES_V2,
                            remesh=dropping_remesh, edge_m=1 / 6, radius_m=0.5, min_normal_dot=0.0,
                            ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    assert result["pass"] is False and "gold" in result["why"]


# --- Amendment 5: the adaptive spike -------------------------------------------------

def test_carrier_components_carry_a_measured_width_and_a_digest():
    from factory.preserve import spike, partition
    from tests.unit.preserve.test_partition import RULES_V2, _grid_with_strip
    V, F, fc, strip = _grid_with_strip()
    part = partition.partition_domains("a" * 64, V, F, fc, RULES_V2)
    comps = spike.carrier_components(V, F, part)
    assert [c["region_id"] for c in comps] == ["skin:0", "vest:0"]
    assert all(len(c["sha256"]) == 64 and c["area_m2"] > 0 for c in comps)
    # each half is a 0.5 x 1.0 sheet: its inscribed width is the short side, within a face step
    assert all(0.35 <= c["width_m"] <= 0.65 for c in comps)
    edges = spike.initial_edges(comps, edge_m=0.5, feature_width_ratio=3.0)
    assert all(abs(edges[c["region_id"]] - min(0.5, c["width_m"] / 3.0)) < 1e-12 for c in comps)


def _failing_until(edge_limit, strip_box):
    """A synthetic remesher that, for a patch coarser than `edge_limit`, drops
    the faces inside `strip_box` (a bare patch under the fused item)."""
    def remesh(arrays, meta):
        out, m = _synthetic_remesh(arrays, meta)
        for k, patch in enumerate(meta["patches"]):
            if patch["edge_m"] > edge_limit:
                V0, F0 = out[f"Q_V_{k}"], out[f"Q_F_{k}"]
                c = V0[F0].mean(axis=1)
                x0, x1, y0, y1 = strip_box
                keep = ~((c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1))
                out[f"Q_F_{k}"] = F0[keep]
        return out, m
    return remesh


LADDER = {"refine_factor": 2.0, "feature_width_ratio": 3.0, "max_levels": 4, "wall_clock_s": 600.0,
          "max_candidate_faces": 10_000_000}


def test_the_adaptive_spike_refines_only_the_failing_component_and_records_every_level():
    from factory.preserve import spike
    from tests.unit.preserve.test_partition import RULES_V2
    arrays, meta, strip = _arrays_with_strip()
    box = (0.05, 0.4, 0.2, 0.8)
    result = spike.run_crop_adaptive("strand_beside_skin", arrays, meta, np.arange(len(arrays["F"])), RULES_V2,
                                     remesh=_failing_until(0.1, box), edge_m=1 / 6, radius_m=0.5, min_normal_dot=0.0,
                                     ambiguity_margin_m=1e-3, tolerance_m=1e-9, ladder=LADDER)
    assert result["pass"] is True, result["why"]
    levels = result["ladder"]["levels"]
    assert len(levels) >= 3                                          # fail at 1/6, pass at 1/12, confirm at 1/24
    assert list(levels[0]["failing_regions"]) == ["skin:0"]          # only the strip's carrier failed
    assert levels[1]["edge_m_by_subregion"]["skin:0"] < levels[0]["edge_m_by_subregion"]["skin:0"]
    assert levels[1]["edge_m_by_subregion"]["vest:0"] == levels[0]["edge_m_by_subregion"]["vest:0"]   # untouched
    for lv in levels:
        assert {"requested_edge_m", "output_density", "artifact_digest", "measurements", "failure_reasons"} <= set(lv["record"])
    assert result["ladder"]["converged"] is True and result["result"]["items"]["gold"]["candidate_faces"] > 0
    assert result["ladder"]["selected_level"] == levels[-2]["level"]  # the lower of the two passing levels


def test_the_adaptive_spike_stops_at_the_declared_limits_with_the_per_level_record():
    from factory.preserve import spike
    from tests.unit.preserve.test_partition import RULES_V2
    arrays, meta, strip = _arrays_with_strip()
    result = spike.run_crop_adaptive("strand_beside_skin", arrays, meta, np.arange(len(arrays["F"])), RULES_V2,
                                     remesh=_failing_until(0.0, (0.05, 0.4, 0.2, 0.8)), edge_m=1 / 6, radius_m=0.5,
                                     min_normal_dot=0.0, ambiguity_margin_m=1e-3, tolerance_m=1e-9,
                                     ladder=dict(LADDER, max_levels=2))
    assert result["pass"] is False and "max_levels" in result["why"]
    assert len(result["ladder"]["levels"]) == 2 and result["ladder"]["converged"] is False
    assert spike.verdict([result]) == "STOP"


def test_a_remesh_failure_at_a_later_level_is_a_stop_that_keeps_the_earlier_levels():
    """B0 run 10 lost 7.5 hours of evidence when the last crop's fourth
    remesh hit the stage timeout: the exception escaped the ladder and no
    report was written. A remesh that raises is a typed STOP carrying every
    level recorded so far and the remaining wall clock the remesher was given."""
    from factory.preserve import spike
    from tests.unit.preserve.test_partition import RULES_V2
    arrays, meta, strip = _arrays_with_strip()
    seen = []

    def remesh(arrays_, meta_):
        seen.append(meta_)
        if meta_["tag"] != "level0":
            raise RuntimeError("Blender timed out")
        return _failing_until(0.0, (0.05, 0.4, 0.2, 0.8))(arrays_, meta_)
    result = spike.run_crop_adaptive("strand_beside_skin", arrays, meta, np.arange(len(arrays["F"])), RULES_V2,
                                     remesh=remesh, edge_m=1 / 6, radius_m=0.5, min_normal_dot=0.0,
                                     ambiguity_margin_m=1e-3, tolerance_m=1e-9, ladder=LADDER)
    assert result["pass"] is False and "Blender timed out" in result["why"]
    assert len(result["ladder"]["levels"]) == 1 and result["ladder"]["refusal"]["limit"] == "remesh"
    assert all(0 < m["timeout_s"] <= LADDER["wall_clock_s"] for m in seen)
