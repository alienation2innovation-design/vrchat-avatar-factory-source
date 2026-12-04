"""Continuity definition v2 (skin to skin; the aperture interior and a bounded symmetric guard band are excluded from the continuity pairs) -- ITEM 2 APERTURE SEMANTICS.

Covers: the guard band / skin ring derivation from the validated aperture (factory.qa.face_masks), its hashing and bounds, the pair definition in face_fidelity.view_metrics (the 62-130 degree
cliff of an intentional aperture no longer enters the pairs, a real skin defect still does), and the version bump that makes older captures / receipts refuse.
SYNTHETIC worlds only: nothing here is Relay evidence."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from scipy import ndimage as ndi

from factory.qa import face_fidelity as FF
from factory.qa import face_geometry_rederive as GR
from factory.qa import face_masks as FM
from tests.unit.qa import fidelity_fixtures as X
from tests.unit.qa import relay_world_fixtures as W


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return W.write_world(tmp_path_factory.mktemp("cworld"))


@pytest.fixture(scope="module")
def built(world):
    return FM.build_masks(world["interface"], world["topology"], W.hand_cameras(), to_source=W.REG)


# ------------------------------------------------------------------ the guard band derivation
def test_the_guard_band_is_a_declared_multiple_of_the_rim_width_in_millimetres_not_a_tuned_pixel_count(built):
    c = built["definition"]["continuity"]
    assert c["version"] == FF.CONTINUITY_VERSION == FM.CONTINUITY_VERSION
    assert c["guard_band_mm"] == FM.GUARD_FACTOR * FM.RIM_OUT_MM and c["ring_mm"] == FM.RING_FACTOR * FM.RIM_OUT_MM
    assert 0 < c["guard_band_mm"] <= FM.MAX_GUARD_MM and 0 < c["ring_mm"] <= FM.MAX_RING_MM
    assert FM.continuity_problems(built["masks"], built["continuity"], built["definition"]) == []


def test_guard_contains_the_mask_ring_is_disjoint_from_the_guard_and_both_exist_for_every_visible_aperture(built):
    for n, m in built["masks"].items():
        g, r = built["continuity"]["guard"][n], built["continuity"]["ring"][n]
        assert m.any() and not (m & ~g).any()                                  # the mask is a subset of the guard band
        assert not (g & r).any() and r.any() and g.sum() > m.sum()


def test_the_band_is_symmetric_about_the_mask_edge_two_millimetres_wide_in_every_orthographic_view(built):
    """hand_cameras are orthographic at 1 mm per pixel: the guard reaches ~GUARD_FACTOR * rim_out_mm (2 px) beyond the mask edge in each view (a camera-independent millimetre rule)."""
    for n, m in built["masks"].items():
        g = built["continuity"]["guard"][n]
        reach = ndi.distance_transform_edt(~m)[g & ~m]
        assert 1.0 <= reach.max() <= 3.5, (n, reach.max())
        ring_reach = ndi.distance_transform_edt(~g)[built["continuity"]["ring"][n]]
        assert ring_reach.min() >= 0.9 and ring_reach.max() <= 3.5 + 1.0


def test_the_definition_hash_binds_the_guard_and_ring_masks_and_the_widths(world, built):
    d = built["definition"]
    assert FM.definition_problems(d) == []
    for n, cam in d["cameras"].items():
        assert cam["guard_mask_sha256"] == FM.mask_sha256(built["continuity"]["guard"][n]) and cam["ring_mask_sha256"] == FM.mask_sha256(built["continuity"]["ring"][n])
    wider = FM.build_masks(world["interface"], world["topology"], W.hand_cameras(), to_source=W.REG, rim_out_mm=1.1)
    assert wider["definition"]["definition_sha256"] != d["definition_sha256"] and wider["definition"]["continuity"]["guard_band_mm"] == pytest.approx(2.2)


def test_must_fail__a_guard_or_ring_edited_after_freezing_or_that_breaks_the_invariants_is_refused(built):
    d, masks = built["definition"], built["masks"]
    n = "front"
    c = copy.deepcopy(built["continuity"])
    c["ring"][n] = c["ring"][n] | c["guard"][n]                              # the ring now touches the guard band: a pair would touch the aperture / its guard
    assert any("intersects the guard band" in p for p in FM.continuity_problems(masks, c, d))
    c = copy.deepcopy(built["continuity"])
    c["guard"][n] = ndi.binary_erosion(c["guard"][n], iterations=3)          # no longer contains the transition mask
    assert any("does not contain the transition mask" in p for p in FM.continuity_problems(masks, c, d))
    c = copy.deepcopy(built["continuity"])
    c["ring"][n][0, 0] = True                                                # bytes differ from the frozen hash
    assert any("do not match the frozen hashes" in p for p in FM.continuity_problems(masks, c, d))
    c = copy.deepcopy(built["continuity"])
    c["ring"][n] = np.zeros_like(c["ring"][n])
    assert any("no skin ring exists" in p for p in FM.continuity_problems(masks, c, d))
    d2 = copy.deepcopy(d)
    d2["continuity"]["guard_band_mm"] = FM.MAX_GUARD_MM + 1.0
    assert any("outside its hard bound" in p for p in FM.continuity_problems(masks, built["continuity"], d2))
    d3 = copy.deepcopy(d)
    d3.pop("continuity")
    assert FM.continuity_problems(masks, built["continuity"], d3)


# ------------------------------------------------------------------ the pair definition
def _plate(n=96):
    nrm = np.zeros((n, n, 3), np.float32)
    nrm[..., 2] = 1.0
    mk = lambda: {"depth": np.full((n, n), 1.0, np.float32), "normal": nrm.copy(), "material": np.zeros((n, n), np.int32)}   # noqa: E731
    yy, xx = np.mgrid[0:n, 0:n]
    mask = (xx - 48) ** 2 + (yy - 48) ** 2 <= 12 ** 2
    guard = ndi.binary_dilation(mask, iterations=3)
    ring = ndi.binary_dilation(guard, iterations=4) & ~guard
    return mk(), mk(), mask, {"guard": guard, "ring": ring}


def test_an_intentional_aperture_cliff_is_no_longer_a_continuity_violation_but_was_under_v1():
    """H1: the rim sits on the mask edge; the inside pixel sees a pit 12-28 mm behind the outside skin.  v1 compared those two pixels (excess ~130 deg); v2 compares skin to skin."""
    src, cand, mask, cont = _plate()
    cand["depth"][mask] += 0.05
    cand["normal"][mask] = -cand["normal"][mask]
    v1 = FF.view_metrics(src, cand, 1.0, transition_mask=mask)
    v2 = FF.view_metrics(src, cand, 1.0, transition_mask=mask, continuity=cont)
    assert v1["boundary_normal_jump_excess_p99_deg"] > 100.0
    assert v2["boundary_normal_jump_excess_p99_deg"] == 0.0 and v2["boundary_material_mismatch"] == 0.0 and v2["boundary_pairs"] > 100
    assert v2["guard_area_fraction"] > v2["mask_area_fraction"] and v2["skin_ring_fraction"] > 0


def test_a_skin_discontinuity_in_the_ring_is_still_measured():
    src, cand, mask, cont = _plate()
    ring = cont["ring"]
    stripes = ring & (np.arange(96)[:, None] % 2 == 0)                       # alternate rows tilted 50 degrees inside the ring: many skin-to-skin jumps
    t = np.radians(50.0)
    cand["normal"][stripes] = np.array([np.sin(t), 0.0, np.cos(t)], np.float32)
    cand["material"][ring & (np.arange(96)[None, :] % 5 == 0)] = 1
    m = FF.view_metrics(src, cand, 1.0, transition_mask=mask, continuity=cont)
    assert m["boundary_normal_jump_excess_p99_deg"] > 40.0 and m["boundary_material_mismatch"] > 0.0


def test_nothing_inside_the_aperture_or_its_guard_band_enters_any_continuity_pair():
    src, cand, mask, cont = _plate()
    base = FF.view_metrics(src, cand, 1.0, transition_mask=mask, continuity=cont)
    rng = np.random.default_rng(3)
    n = rng.normal(size=cand["normal"].shape).astype(np.float32)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    cand["normal"][cont["guard"]] = n[cont["guard"]]                         # destroy every normal in the aperture + guard band
    cand["material"][cont["guard"]] = 7
    after = FF.view_metrics(src, cand, 1.0, transition_mask=mask, continuity=cont)
    for k in ("boundary_normal_jump_excess_p99_deg", "boundary_material_mismatch", "boundary_pairs", "skin_ring_fraction"):
        assert after[k] == base[k], k


def test_must_fail__a_ring_that_touches_the_guard_or_a_guard_that_misses_the_mask_is_refused_at_measurement():
    src, cand, mask, cont = _plate()
    bad = {"guard": cont["guard"], "ring": cont["ring"] | cont["guard"]}
    with pytest.raises(FF.FidelityRefused, match="intersects the guard band"):
        FF.view_metrics(src, cand, 1.0, transition_mask=mask, continuity=bad)
    bad = {"guard": ndi.binary_erosion(cont["guard"], iterations=6), "ring": cont["ring"]}
    with pytest.raises(FF.FidelityRefused, match="does not contain the transition mask"):
        FF.view_metrics(src, cand, 1.0, transition_mask=mask, continuity=bad)
    with pytest.raises(FF.FidelityRefused, match="shape"):
        FF.view_metrics(src, cand, 1.0, transition_mask=mask, continuity={"guard": cont["guard"][:8, :8], "ring": cont["ring"][:8, :8]})


def test_a_view_that_shows_no_aperture_has_no_continuity_pairs():
    src, cand, mask, cont = _plate()
    m = FF.view_metrics(src, cand, 1.0, transition_mask=np.zeros_like(mask), continuity=cont)
    assert m["boundary_pairs"] == 0.0


# ------------------------------------------------------------------ the version bump: older captures and receipts refuse
def test_must_fail__source_captures_frozen_before_the_guard_band_cannot_be_measured_against(tmp_path):
    e = X.build_env(tmp_path / "old", continuity=False)                       # a v1 capture: transition masks only
    assert "continuity" not in json.loads(e["manifest"].read_text("utf-8"))
    with pytest.raises(FF.FidelityRefused, match="no continuity definition"):
        X.measure(e)


def test_must_fail__capture_source_refuses_another_continuity_version(tmp_path):
    e = X.build_env(tmp_path / "v", continuity=False)
    cont = X.synthetic_continuity(X.transition_masks())
    cont["version"] = "skin_to_skin_guard/1"
    with pytest.raises(FF.FidelityRefused, match="not 'skin_to_skin_guard/2'"):
        FF.capture_source(e["root"], source_path=e["source"], contract_path=e["contract"], cameras=X.cameras(), out_dir=tmp_path / "cap2", transition_masks=X.transition_masks(), continuity=cont)


def test_must_fail__edited_or_swapped_continuity_masks_in_a_frozen_manifest_are_refused(tmp_path):
    e = X.build_env(tmp_path / "t")
    man = json.loads(e["manifest"].read_text("utf-8"))
    ring = next(m for m in man["continuity"]["masks"] if m["region"] == "ring" and m["camera"] == "front")
    FF.write_fcap(e["manifest"].parent / ring["file"], {"mask": np.ones((X.RES, X.RES), np.uint8)}, {"role": "continuity_ring", "camera": "front"})
    with pytest.raises(FF.FidelityRefused, match="missing or changed"):
        FF.continuity_masks(man, e["manifest"].parent, "front")
    man2 = copy.deepcopy(man)
    man2["continuity"]["masks"][0]["sha256"] = "0" * 64
    with pytest.raises(FF.FidelityRefused, match="not the ones frozen"):
        FF.continuity_masks(man2, e["manifest"].parent, "front")
    man3 = copy.deepcopy(man)
    man3["continuity"]["definition"] = {"synthetic": True, "guard_px": 99}
    with pytest.raises(FF.FidelityRefused, match="edited after freezing"):
        FF.continuity_masks(man3, e["manifest"].parent, "front")


def test_must_fail__the_receipt_reader_refuses_a_receipt_that_lacks_or_mis_states_the_continuity_definition(tmp_path):
    e = X.build_env(tmp_path / "r")
    res = X.measure(e)
    man = json.loads(e["manifest"].read_text("utf-8"))
    doc = {"candidate": res["candidate"], "capture_manifest": res["capture_manifest"], "evidence": copy.deepcopy(res["evidence"])}
    ok = GR.reader_problems(e["root"], doc, {}, man, e["manifest"].parent, res["source"]["sha256"])
    assert ok == []
    d1 = copy.deepcopy(doc)
    d1["evidence"].pop("continuity")
    assert any("does not record the continuity definition" in p for p in GR.reader_problems(e["root"], d1, {}, man, e["manifest"].parent, res["source"]["sha256"]))
    d2 = copy.deepcopy(doc)
    d2["evidence"]["continuity"]["version"] = "skin_to_skin_guard/1"
    assert any("does not record the continuity definition" in p for p in GR.reader_problems(e["root"], d2, {}, man, e["manifest"].parent, res["source"]["sha256"]))
    old_man = copy.deepcopy(man)
    old_man.pop("continuity")
    assert any("older continuity definition" in p for p in GR.reader_problems(e["root"], doc, {}, old_man, e["manifest"].parent, res["source"]["sha256"]))


def test_a_measurement_under_v2_records_the_definition_and_the_two_new_view_numbers(tmp_path):
    e = X.build_env(tmp_path / "m")
    res = X.measure(e)
    c = res["evidence"]["continuity"]
    assert c["version"] == FF.CONTINUITY_VERSION and len(c["definition_sha256"]) == 64 and len(c["frozen_sha256"]) == 64
    assert all({"guard_area_fraction", "skin_ring_fraction"} <= set(cam["measurements"]) for cam in res["evidence"]["cameras"])


# ------------------------------------------------------------------ aperture-derived continuity makes the rim gates part of the measurement
def _aperture_continuity():
    c = X.synthetic_continuity(X.transition_masks())
    c["definition"] = {"guard_band_mm": 2.0, "ring_mm": 3.0, "synthetic_pixels": True}              # marks the definition as aperture-derived (mm guard band)
    return c


def _ring_topology(root, candidate_parts):
    """An opening polyline through real vertices of the synthetic candidate: a latitude ring near the front (plumbing only; this synthetic head has no aperture hole)."""
    P = np.asarray(candidate_parts[0]["positions"], float)
    sel = np.flatnonzero(np.abs(P[:, 1] - 0.2) < 0.02)
    ang = np.arctan2(P[sel, 0], P[sel, 2])
    idx = [int(i) for i in sel[np.argsort(ang)]][:: max(1, len(sel) // 24)]
    for side in ("left", "right"):
        (root / f"opening-{side}.json").write_text(json.dumps({"mesh_vertex_indices": idx}), encoding="utf-8")
    topo = {"eyes": {s: {"opening": {"polyline_file": f"opening-{s}.json"}, "views": {"source": {"front": [0.0, 0.0, 1.0], "up": [0.0, 1.0, 0.0]}}} for s in ("left", "right")}}
    (root / "eye-topology.json").write_text(json.dumps(topo), encoding="utf-8")
    return root / "eye-topology.json"


def test_an_aperture_derived_capture_without_a_bound_topology_cannot_be_measured(tmp_path):
    e = X.build_env(tmp_path / "a", continuity=_aperture_continuity())
    with pytest.raises(FF.FidelityRefused, match="rim_inputs"):
        X.measure(e)


def test_an_aperture_derived_capture_with_a_bound_topology_measures_the_rim_gates_on_the_candidate(tmp_path):
    root = tmp_path / "b"
    parts = X.candidate_parts()
    root.mkdir(parents=True)
    topo = _ring_topology(root, parts)
    ri = {"topology": {"path": "eye-topology.json", "sha256": FF._file_sha(topo)}}
    e = X.build_env(root, continuity=_aperture_continuity(), rim_inputs=ri)
    res = X.measure(e)
    rg = res["evidence"]["rim_gates"]
    assert rg["inputs"]["carrier"]["sha256"] == res["candidate"]["sha256"] and set(rg["sides"]) == {"left", "right"} and len(rg["spec_sha256"]) == 64
    topo.write_text(topo.read_text("utf-8") + " ", encoding="utf-8")                                    # the bound topology changed after the capture was frozen
    with pytest.raises(FF.FidelityRefused, match="rim_inputs|changed"):
        X.measure(e)
