# tests/unit/preserve/test_eyes.py
"""Candidate L: the eyes are selected GEOMETRICALLY from the cloth_green
faces, never by a colour threshold (Gary's ruling, 2026-09-22).

Every adversarial fixture below is a NEGATIVE control: a bright
eye-green component that a colour threshold (Candidate K's chroma cut)
WOULD have labelled `eye`, placed where geometry says it cannot be one.
Each test first proves the colour rule is fooled, then that the
geometric rule is not. The rule refuses rather than picking the best
two; an eye origin is read from a proven bilateral pair or not at all.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from factory.preserve import eyes, refusals

REPO_ROOT = Path(__file__).resolve().parents[3]
SKIN, GREEN, EYE = 0, eyes.GREEN_CLASS, eyes.EYE_CLASS
EYE_GREEN = (0.474, 0.602, 0.149)      # the measured eye colour (README: sat 0.74, val 0.60)
LEAF_GREEN = (0.354, 0.396, 0.111)     # the lit cannabis-leaf palette centre
LAVENDER = (0.308, 0.212, 0.326)       # skin
STATION_Z = 0.55                       # synthetic head-neck station
SHOULDER_Z = 0.27                      # synthetic shoulder station (the garment collar rises above it)


def foundation(station_z=STATION_Z, **over):
    doc = {"interfaces": {"head-neck": {"station": {"z_m": station_z, "method": "synthetic", "confidence": "HIGH"}},
                          "shoulder-left": {"station": {"z_m": SHOULDER_Z, "confidence": "LOW"}},
                          "shoulder-right": {"station": {"z_m": SHOULDER_Z, "confidence": "LOW"}}},
           "coordinate_system": {"blender": {"up": "+Z", "forward": "-Y"}}}
    doc.update(over)
    return doc


RULES = {"island_absorb": {"max_faces": 64, "rule": "texture speckle is not a surface"}}


class Probe:
    """A synthetic probe assembled from flat triangle patches. Each patch is
    ONE edge-connected component (a row-major grid, truncated to an exact
    face count) and shares no vertex with any other patch."""

    def __init__(self):
        self.V, self.F, self.cls, self.rgb, self.parts = [], [], [], [], {}
        self._n = 0

    def patch(self, name, centre, faces, cls, colour, *, step=0.002, plane="xz"):
        cx, cy, cz = centre
        nx = max(1, math.ceil(math.sqrt(faces / 2.0)))
        ny = max(1, math.ceil(faces / (2.0 * nx)))
        first = len(self.F)
        base = self._n
        for j in range(ny + 1):
            for i in range(nx + 1):
                u, v = (i - nx / 2.0) * step, (j - ny / 2.0) * step
                p = {"xz": (cx + u, cy, cz + v), "xy": (cx + u, cy + v, cz)}[plane]
                self.V.append(p); self.rgb.append(colour)
        self._n += (nx + 1) * (ny + 1)
        tris = []
        for j in range(ny):
            for i in range(nx):
                a = base + j * (nx + 1) + i
                b, c, d = a + 1, a + nx + 1, a + nx + 2
                # ordered so that EVERY prefix is edge-connected: a row's first
                # cell leads with the triangle on the previous row's top edge
                # (c, d), a later cell with the one on its left neighbour's (b, d)
                tris.extend([(a, b, d), (a, d, c)] if i == 0 else [(a, d, c), (a, b, d)])
        tris = tris[:faces]
        assert len(tris) == faces
        self.F.extend(tris); self.cls.extend([cls] * faces)
        self.parts[name] = np.arange(first, first + faces)
        return self

    def head(self):
        """The head's frame: skin faces spanning the head's extent (front y=-0.27,
        back y=-0.01, x +-0.18, z 0.56..0.95), above the station."""
        self.patch("head_front", (0.0, -0.27, 0.75), 8, SKIN, LAVENDER, step=0.09)
        self.patch("head_back", (0.0, -0.01, 0.75), 8, SKIN, LAVENDER, step=0.09)
        return self

    def garment(self):
        """Leaf-green garment below the station: a collar ABOVE the shoulder
        station and a chest panel, both large."""
        self.patch("collar", (0.0, -0.05, 0.45), 2000, GREEN, LEAF_GREEN)
        self.patch("chest", (0.0, -0.12, 0.10), 4000, GREEN, LEAF_GREEN)
        return self

    def eyes(self, left=514, right=506, z=0.663):
        self.patch("eye_left", (-0.065, -0.230, z), left, GREEN, EYE_GREEN)
        self.patch("eye_right", (0.065, -0.228, z), right, GREEN, EYE_GREEN)
        return self

    def arrays(self):
        return (np.asarray(self.V, dtype=np.float64), np.asarray(self.F, dtype=np.int64),
                np.asarray(self.cls, dtype=np.int64), np.asarray(self.rgb, dtype=np.float64))

    def select(self, fnd=None):
        V, F, cls, _ = self.arrays()
        return eyes.select_eye_components(V, F, cls, foundation=fnd or foundation(), rules=RULES)


def colour_threshold_would_call_eye(probe: Probe, part: str) -> bool:
    """Candidate K, the rule Gary refused: a brighter, more saturated green is
    an eye. The measured eye is sat 0.74 / val 0.60 against leaf 0.72 / 0.40,
    so the cut has to sit on value. Every decoy below passes it."""
    _, F, _, rgb = probe.arrays()
    c = rgb[F[probe.parts[part]]].mean(axis=1)
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    mx, mn = c.max(axis=1), c.min(axis=1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    green = (g >= r * 1.02) & (g > b * 1.20)
    return bool(np.all(green & (sat > 0.6) & (mx > 0.5)))


def refused(probe: Probe, needle: str, fnd=None) -> refusals.Refused:
    with pytest.raises(refusals.Refused) as info:
        probe.select(fnd)
    assert info.value.code == "SURFACE_CLASS_UNRESOLVED"
    assert needle in info.value.why, info.value.why
    return info.value


# --- the primitive ---------------------------------------------------------------------------------


def test_green_components_join_on_a_shared_edge_and_not_on_a_shared_vertex():
    F = np.array([[0, 1, 2], [1, 2, 3],        # share edge (1,2): one component
                  [3, 4, 5],                   # shares only vertex 3 with the second: separate
                  [6, 7, 8]], dtype=np.int64)
    label = eyes.green_components(F, np.arange(4), 9)
    assert label[0] == label[1] and label[1] != label[2] and label[2] != label[3]
    assert sorted(np.bincount(label).tolist()) == [1, 1, 2]


@pytest.mark.parametrize("faces", [1, 2, 3, 5, 63, 64, 120, 506, 514, 2000])
def test_a_synthetic_patch_is_one_component_at_every_face_count(faces):
    p = Probe().patch("p", (0.0, 0.0, 0.0), faces, GREEN, EYE_GREEN)
    V, F, _, _ = p.arrays()
    assert len(F) == faces and eyes.green_components(F, np.arange(faces), len(V)).max() == 0


def test_the_thresholds_are_read_from_the_authorities_or_refused():
    with pytest.raises(refusals.Refused) as info:
        eyes.frame_from_foundation({"interfaces": {}})
    assert info.value.code == "SURFACE_CLASS_UNRESOLVED" and "head-neck" in info.value.why
    with pytest.raises(refusals.Refused) as info2:
        eyes.speckle_threshold({})
    assert "island_absorb" in info2.value.why
    frame = eyes.frame_from_foundation(foundation())
    assert frame["head_station_z_m"] == STATION_Z and frame["head_station_source"]["confidence"] == "HIGH"
    assert frame["shoulder_stations"]["left"]["z_m"] == SHOULDER_Z
    assert frame["_up"] == (2, 1.0) and frame["_forward"] == (1, -1.0) and frame["_lateral"] == 0


# --- (e) the measured pattern ----------------------------------------------------------------------


def test_the_real_pattern_selects_exactly_the_bilateral_pair_and_records_every_measurement():
    p = Probe().head().garment().eyes()
    p.patch("brow_speck", (0.0, -0.238, 0.69), 3, GREEN, EYE_GREEN)   # the 3/2/1-face specks at the brow
    V, F, cls, _ = p.arrays()
    sel = p.select()
    expect = np.sort(np.concatenate([p.parts["eye_left"], p.parts["eye_right"]]))
    assert np.array_equal(sel.face_ids, expect)
    assert np.array_equal(np.flatnonzero(sel.face_class == EYE), expect)
    assert (sel.face_class[p.parts["brow_speck"]] == GREEN).all()               # speckle is recorded, not selected
    assert (cls == p.arrays()[2]).all() and not (cls == EYE).any()              # the input is untouched
    rec = sel.record
    assert rec["selected"]["faces"] == 1020 and {c["faces"] for c in rec["selected"]["components"]} == {514, 506}
    assert {c["lateral_side"] for c in rec["selected"]["components"]} == {"+", "-"}
    assert all(c["forward_fraction"] < 0.5 and c["lowest_vertex_m"] > STATION_Z for c in rec["selected"]["components"])
    assert rec["selected"]["size_ratio"] == pytest.approx(506 / 514, abs=1e-6)
    seps = {s["faces"]: s for s in rec["separation"]}
    assert all(s["nearest_other_green_m"] >= eyes.SEPARATION_M for s in seps.values())
    assert all(s["nearest_speckle_m"] < 0.06 for s in seps.values())           # the brow specks ARE within 50 mm: recorded
    assert seps[514]["to_other_eye_m"] == seps[506]["to_other_eye_m"] > 0.05
    assert [d["faces"] for d in rec["rejected"]] == [3] and "speckle" in rec["rejected"][0]["reason"]
    assert rec["head_station_z_m"] == STATION_Z and rec["head_station_source"]["path"] == "interfaces.head-neck.station.z_m"
    assert rec["speckle_threshold"]["max_faces"] == 64 and rec["speckle_threshold"]["source"]["path"] == "island_absorb.max_faces"
    assert rec["garment_green_highest_vertex_m"] < STATION_Z
    assert rec["mouth_line"] == {"status": "UNKNOWN",
                                 "why": "no mouth-line feature was located and none is invented (Gary 2026-09-22)"}
    assert rec["decisions"]["separation_m"]["value"] == 0.05 and rec["decisions"]["comparable_ratio_min"]["kind"] == "DECISION"
    json.dumps(rec)                                                             # the record is a declaration payload
    mean = V[np.unique(F[sel.face_ids])].mean(axis=0)
    assert rec["selected"]["vertex_mean_m"] == pytest.approx(mean.tolist(), abs=1e-6)


def test_no_green_at_all_refuses():
    refused(Probe().head(), "no cloth_green face")


# --- (a) bright garment green BELOW the shoulders, and at collar height ---------------------------


@pytest.mark.parametrize("z, where", [(0.10, "below the shoulder station"),
                                      (0.45, "between the shoulder station and the head-neck station")])
def test_a_bright_isolated_garment_green_component_below_the_head_is_never_an_eye(z, where):
    p = Probe().head().garment()
    p.patch("motif", (0.03, -0.14, z), 510, GREEN, EYE_GREEN)          # eye-green, eye-sized, isolated
    assert colour_threshold_would_call_eye(p, "motif"), where
    exc = refused(p, "0 forward non-speckle green component(s)")
    assert not any(d["faces"] == 510 for d in exc.evidence["islands_on_head"])
    # beside the real eyes it is still never selected
    p.eyes()
    sel = p.select()
    assert not np.isin(p.parts["motif"], sel.face_ids).any()
    assert (sel.face_class[p.parts["motif"]] == GREEN).all()
    assert sel.record["green_components_non_speckle_below_head_station"] == 3
    assert SHOULDER_Z < sel.record["garment_green_highest_vertex_m"] < STATION_Z   # the collar is above the shoulders


# --- (b) above the station but at the BACK of the head --------------------------------------------


def test_an_isolated_green_component_at_the_back_of_the_head_is_never_an_eye():
    p = Probe().head().garment()
    p.patch("nape", (0.0, -0.03, 0.72), 510, GREEN, EYE_GREEN)
    assert colour_threshold_would_call_eye(p, "nape")
    exc = refused(p, "0 forward non-speckle green component(s)")
    nape = next(d for d in exc.evidence["rejected"] if d["faces"] == 510)
    assert nape["forward_fraction"] > 0.5 and "not forward" in nape["reason"]
    p.eyes()
    sel = p.select()
    assert not np.isin(p.parts["nape"], sel.face_ids).any()
    assert [d["faces"] for d in sel.record["rejected"]] == [510]


# --- (c) three components: refuse, never pick two --------------------------------------------------


def test_three_forward_components_on_the_head_refuse_rather_than_pick_two():
    p = Probe().head().garment().eyes()
    p.patch("third", (0.0, -0.25, 0.75), 510, GREEN, EYE_GREEN)
    assert colour_threshold_would_call_eye(p, "third")
    exc = refused(p, "3 forward non-speckle green component(s)")
    assert sorted(c["faces"] for c in exc.evidence["candidates"]) == [506, 510, 514]


def test_one_component_alone_refuses():
    p = Probe().head().garment()
    p.patch("cyclops", (0.0, -0.25, 0.68), 514, GREEN, EYE_GREEN)
    refused(p, "1 forward non-speckle green component(s)")


# --- (d) two components of wildly different size ---------------------------------------------------


def test_two_components_of_wildly_different_face_count_refuse():
    p = Probe().head().garment().eyes(left=514, right=120)
    assert colour_threshold_would_call_eye(p, "eye_right")
    exc = refused(p, "not comparable")
    assert exc.evidence["ratio"] == pytest.approx(120 / 514, abs=1e-6)


# --- the remaining clauses of the rule -------------------------------------------------------------


def test_a_green_component_that_shares_an_edge_with_the_garment_is_the_garment():
    """A pair joined to the collar by green is ONE component whose lowest
    vertex is below the station: not isolated, not on the head, refused."""
    p = Probe().head().garment()
    # a vertical strip from collar height (0.50) to eye height (0.66): one component spanning the station
    p.patch("strip", (-0.065, -0.23, 0.58), 2000, GREEN, EYE_GREEN, step=0.004)
    p.patch("eye_right", (0.065, -0.228, 0.663), 506, GREEN, EYE_GREEN)
    exc = refused(p, "1 forward non-speckle green component(s)")
    assert not any(d["faces"] == 2000 for d in exc.evidence["islands_on_head"])


def test_two_forward_components_on_the_same_side_are_not_bilateral():
    p = Probe().head().garment()
    p.patch("a", (-0.065, -0.230, 0.663), 514, GREEN, EYE_GREEN)
    p.patch("b", (-0.065, -0.230, 0.72), 506, GREEN, EYE_GREEN)
    refused(p, "not bilateral")


def test_a_bilateral_pair_within_the_margin_of_garment_green_refuses():
    """Eye-like pair 20 mm above a green collar that itself sits just below
    the station: geometry says a vest motif, and 50 mm is the recorded margin."""
    p = Probe().head()
    p.patch("collar", (0.0, -0.23, 0.51), 2000, GREEN, LEAF_GREEN)      # 32 rows of 2 mm: top row at 0.542
    V, F, _, _ = p.arrays()
    assert V[F[p.parts["collar"]]][:, :, 2].max() < STATION_Z
    p.eyes(z=0.585)                                                       # bottom row at 0.569: ~27 mm above the collar
    exc = refused(p, "within the separation margin")
    assert all(s["nearest_other_green_m"] < eyes.SEPARATION_M for s in exc.evidence["separation"])


def test_speckle_never_becomes_a_candidate_however_bright():
    p = Probe().head().garment()
    for k, x in enumerate((-0.06, 0.06)):
        p.patch(f"speck{k}", (x, -0.23, 0.663), 63, GREEN, EYE_GREEN)    # one below island_absorb
    exc = refused(p, "0 forward non-speckle green component(s)")
    assert [d["faces"] for d in exc.evidence["rejected"]] == [63, 63]


# --- the measured probe, when it is present --------------------------------------------------------

PROBE = Path(os.environ.get("AF_LORD_Z_PROBE", REPO_ROOT / "builds/_preserve/probe/lord-z-full-body"))


@pytest.mark.skipif(not PROBE.with_suffix(".npz").is_file(),
                    reason=f"the Lord Z probe package is not present at {PROBE} (builds/ is not tracked)")
def test_the_measured_probe_selects_the_514_and_506_face_components():
    from factory.preserve import formats
    arrays, meta = formats.read_package(PROBE)
    assert meta["digest"] == "6dd3abef8e40085462b24b9676a76615bc02f2fb44e497571d4f9ba7d18e31d8"
    fnd = json.loads((REPO_ROOT / "contracts/components/lord-z/foundation.json").read_text(encoding="utf-8"))
    rules = json.loads((REPO_ROOT / "contracts/preserve/lord-z/ownership-rules.json").read_text(encoding="utf-8"))
    sel = eyes.select_eye_components(arrays["V"], arrays["F"], arrays["face_class"], foundation=fnd, rules=rules)
    rec = sel.record
    assert rec["green_faces"] == 231510 and rec["green_components"] == 3943
    assert sorted(c["faces"] for c in rec["selected"]["components"]) == [506, 514]
    assert rec["selected"]["faces"] == 1020 and rec["selected"]["vertices"] == 638
    assert rec["head_station_z_m"] == pytest.approx(0.551507443189621)
    assert rec["garment_green_highest_vertex_m"] == pytest.approx(0.529908, abs=1e-6)
    seps = {s["faces"]: s for s in rec["separation"]}
    assert seps[514]["nearest_other_green_m"] == pytest.approx(0.146548, abs=1e-6)
    assert seps[506]["nearest_other_green_m"] == pytest.approx(0.148345, abs=1e-6)
    assert seps[514]["to_other_eye_m"] == pytest.approx(0.073153, abs=1e-6)
    assert [d["faces"] for d in rec["rejected"]] == [2, 3, 1, 2, 2]              # every one speckle
    assert rec["selected"]["vertex_mean_m"] == pytest.approx([0.00136, -0.228396, 0.663019], abs=1e-6)
    assert int((sel.face_class == EYE).sum()) == 1020 and int((sel.face_class == GREEN).sum()) == 231510 - 1020
    assert int((arrays["face_class"] == EYE).sum()) == 0                         # the probe itself is unchanged
