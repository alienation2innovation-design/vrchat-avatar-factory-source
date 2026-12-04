"""Review views are defined once in the reference frame with a real up
vector; the sheet draws what the report says and tags isolation and
mirroring; a pixel delta of a render against itself is zero."""
from __future__ import annotations

import json

import numpy as np
import pytest

from factory.limbs import frames, reviewsheet as RS

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402


def hand(side: str, x_sign: float) -> frames.SegmentFrame:
    """Wrist at the origin, MCP row 80 units along +Z centred over it,
    digits spread along X (Index first, so the thumb side is -x_sign)."""
    wrist = np.array([0.0, 0.0, 0.0])
    mcp = {n: np.array([x_sign * (k - 1.5) * 20.0, 0.0, 80.0]) for k, n in
           enumerate(("Index", "Middle", "Ring", "Little"))}
    return frames.from_hand_registration(side, wrist, mcp)


@pytest.mark.parametrize("side,xs", [("Left", 1.0), ("Right", -1.0)])
def test_hand_views_are_framed_by_the_palm_frame(side, xs):
    fr = hand(side, xs)
    views = {v["name"]: v for v in RS.views_for_hand(fr)}
    palm, back = views["palm"], views["back_of_hand"]
    assert np.allclose(palm["direction"], fr.depth)
    assert np.allclose(back["direction"], -fr.depth)
    assert np.allclose(palm["up"], fr.axis) and palm["up_source"] == "requested"
    assert palm["ortho_span_m"] == pytest.approx(RS.PALM_SPAN_PER_HAND_LENGTH * fr.length)
    assert np.allclose(palm["target_m"],
                       fr.origin + fr.axis * RS.HAND_CENTRE_PER_HAND_LENGTH * fr.length)
    assert palm["isolate"] == {"part": "hand", "side": side} and palm["context"] is True
    # the thumb side is beyond the Index finger (digits run away from it
    # along +xs), on both hands, whatever sign the row was given
    radial = RS.thumb_side(fr)
    thumb_dir = np.array([-xs, 0.0, 0.0])
    assert float(np.dot(radial, thumb_dir)) > 0.99
    assert np.allclose(views["fingertips_profile"]["direction"], -radial)
    assert float(np.dot(views["thumb_pad"]["direction"], radial)) > 0.0
    assert float(np.dot(views["thumb_pad"]["direction"], fr.depth)) > 0.0
    for v in views.values():
        d, u = np.asarray(v["direction"]), np.asarray(v["up"])
        assert abs(np.linalg.norm(d) - 1.0) < 1e-12 and abs(np.linalg.norm(u) - 1.0) < 1e-12
        assert abs(float(np.dot(d, u))) < 1e-12
    assert "character_front" not in views          # no bounds, no character views


def test_wrist_views_use_world_up_and_forearm_span():
    fr = hand("Left", 1.0)
    fore = frames.SegmentFrame("forearm", "Left", np.array([0.0, 0.0, 260.0]),
                               np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]),
                               np.array([0.0, 1.0, 0.0]), 260.0, frames.RIG_HINGE)
    views = {v["name"]: v for v in RS.views_for_hand(fr, forearm_frame=fore,
                                                      world_up=(0.0, 1.0, 0.0))}
    # the palm faces +-Y here, so a wrist front view looks along the world
    # up we asked for: the fallback (hand axis) must be used and recorded
    assert views["wrist_front"]["up_source"] == "fallback"
    assert np.allclose(views["wrist_front"]["up"], fr.axis)
    assert views["wrist_side"]["up_source"] == "requested"
    assert views["wrist_side"]["ortho_span_m"] == pytest.approx(0.5 * 260.0)
    assert np.allclose(views["wrist_front"]["target_m"], fr.origin)
    assert views["wrist_front"]["isolate"] is None


def test_character_views_lean_toward_the_reviewed_hand():
    # the Left hand hangs at +X of the character's centre
    fr = hand("Left", 1.0).transformed(np.eye(3), [300.0, 0.0, 0.0])
    bounds = {"min": [-400.0, -200.0, -1000.0], "max": [400.0, 200.0, 800.0]}
    with pytest.raises(RS.ReviewError, match="forward"):
        RS.views_for_hand(fr, body_bounds=bounds)
    views = {v["name"]: v for v in RS.views_for_hand(
        fr, body_bounds=bounds, forward=(0.0, -1.0, 0.0), character_subjects=["cand"])}
    front, tq = views["character_front"], views["character_three_quarter"]
    assert np.allclose(front["direction"], [0.0, -1.0, 0.0])
    assert np.allclose(front["target_m"], [0.0, 0.0, -100.0])
    assert front["ortho_span_m"] == pytest.approx(RS.CHARACTER_SPAN_PER_EXTENT * 1800.0)
    assert front["subjects"] == ["cand"]
    # the hand sits at +X; the three-quarter camera moves toward +X
    assert tq["direction"][0] > 0.0 and np.allclose(tq["up"], [0.0, 0.0, 1.0])


def test_views_round_trip_through_json(tmp_path):
    views = RS.views_for_hand(hand("Right", -1.0))
    p = RS.write_views(views, tmp_path / "views.json", {"from": "test"})
    back = RS.load_views(p)
    assert [v["name"] for v in back] == [v["name"] for v in views]
    for a, b in zip(views, back):
        assert np.allclose(a["direction"], b["direction"]) and np.allclose(a["up"], b["up"])
        assert a["isolate"] == b["isolate"]
    (tmp_path / "bad.json").write_text(json.dumps({"schema": "x", "views": []}))
    with pytest.raises(RS.ReviewError):
        RS.load_views(tmp_path / "bad.json")


# ---- the sheet ---------------------------------------------------------------

def _png(path, colour, size=(64, 64)):
    Image.new("RGB", size, colour).save(path)


def synthetic_report(tmp_path):
    """Two subjects, two views (palm context + isolated, back context),
    clay only; the second subject is a reflected registration."""
    rep = RS.new_report("ref", ["ref", "cand"])
    rep["maps"] = {"ref": {"kind": "identity", "reflected": False},
                   "cand": {"kind": "affine", "det": -1.0, "reflected": True}}
    colours = {("palm", False, "ref"): (200, 40, 40), ("palm", False, "cand"): (40, 200, 40),
               ("palm", True, "ref"): (40, 40, 200), ("palm", True, "cand"): (200, 200, 40),
               ("back_of_hand", False, "ref"): (10, 10, 10), ("back_of_hand", False, "cand"): (10, 10, 10)}
    for (view, iso, subj), col in colours.items():
        fn = RS.render_filename(view, subj, "clay", iso, "mirrored" if subj == "cand" else "")
        _png(tmp_path / fn, col)
        RS.record_render(rep, view, subj, "clay", iso, fn, "0" * 64,
                         {"reference": {}, "subject": {}}, reflected=(subj == "cand"))
    p = tmp_path / "matched-views.json"
    p.write_text(json.dumps(rep), encoding="utf-8")
    return p, colours


def test_contact_sheet_grid_labels_and_tags(tmp_path):
    report, colours = synthetic_report(tmp_path)
    out = tmp_path / "sheet.png"
    layout = RS.contact_sheet(report, out, treatment="clay", thumb=100)
    assert out.is_file() and layout["width"] <= 1400
    # rows: palm context, palm isolated, back context; columns: ref, cand
    assert [(r["view"], r["isolated"]) for r in layout["rows"]] == [
        ("palm", False), ("palm", True), ("back_of_hand", False)]
    assert [c["label"] for c in layout["columns"]] == ["ref", "cand"]
    assert layout["columns"][1]["reflected"] is True
    assert any(RS.MIRRORED_TAG in h for h in layout["labels"] if h.startswith("cand"))
    assert not any(RS.MIRRORED_TAG in h for h in layout["labels"] if h.startswith("ref"))
    iso_labels = [r["label"] for r in layout["rows"] if r["isolated"]]
    assert iso_labels and all(RS.ISOLATION_TAG in l for l in iso_labels)
    assert all(RS.ISOLATION_TAG not in r["label"] for r in layout["rows"] if not r["isolated"])
    im = Image.open(out).convert("RGB")
    assert im.size == (layout["width"], layout["height"])
    # every cell shows its own render (sample the cell centre) and the
    # isolated cells carry the tag pixels in their corner
    for c in layout["cells"]:
        assert c["present"]
        px = im.getpixel((c["x"] + c["w"] // 2, c["y"] + c["h"] // 2))
        assert px == colours[(c["view"], c["isolated"], c["subject"])]
        if c["isolated"]:
            corner = np.asarray(im.crop((c["x"], c["y"], c["x"] + 40, c["y"] + 12)))
            assert (corner != np.array(colours[(c["view"], True, c["subject"])])).any()
    # the label column holds drawn text, not white
    band = np.asarray(im.crop((0, layout["rows"][0]["y"], layout["label_column_width"],
                               layout["rows"][0]["y"] + 16)))
    assert (band != 255).any()


def test_contact_sheet_selects_views_and_refuses_unknowns(tmp_path):
    report, _ = synthetic_report(tmp_path)
    layout = RS.contact_sheet(report, tmp_path / "s.png", views=["back_of_hand"],
                              subjects=["cand"], thumb=50)
    assert [(r["view"], r["isolated"]) for r in layout["rows"]] == [("back_of_hand", False)]
    assert [c["label"] for c in layout["columns"]] == ["cand"]
    only_iso = RS.contact_sheet(report, tmp_path / "i.png", isolated=True, thumb=50)
    assert [(r["view"], r["isolated"]) for r in only_iso["rows"]] == [("palm", True)]
    with pytest.raises(RS.ReviewError):
        RS.contact_sheet(report, tmp_path / "x.png", subjects=["nobody"])
    with pytest.raises(RS.ReviewError):
        RS.contact_sheet(report, tmp_path / "y.png", treatment="textured")


def test_sheet_width_is_bounded_and_missing_files_are_drawn_as_missing(tmp_path):
    report, _ = synthetic_report(tmp_path)
    doc = json.loads(report.read_text())
    doc["pairs"]["palm__clay"]["cand"] = "gone.png"
    report.write_text(json.dumps(doc))
    layout = RS.contact_sheet(report, tmp_path / "w.png", thumb=2000, max_width=700)
    assert layout["width"] <= 700 and layout["cell"] < 2000
    gone = [c for c in layout["cells"] if c["file"] == "gone.png"]
    assert gone and gone[0]["present"] is False and "missing" in layout["labels"]


def test_pixel_delta_zero_on_identical_and_counts_changes(tmp_path):
    report, _ = synthetic_report(tmp_path)
    same = RS.pixel_delta(report, "back_of_hand", "ref", "cand")
    assert (same["changed_px"], same["max"], same["mean"]) == (0, 0, 0.0)
    assert same["pixels"] == 64 * 64
    diff = RS.pixel_delta(report, "palm", "ref", "cand", isolated=True)
    assert diff["changed_px"] == 64 * 64 and diff["max"] == 160
    im = Image.open(tmp_path / diff["files"]["cand"]).convert("RGB")
    im.putpixel((3, 3), (0, 0, 0))
    im.save(tmp_path / "part.png")
    doc = json.loads(report.read_text())
    doc["pairs"]["palm__iso__clay"]["ref"] = "part.png"
    report.write_text(json.dumps(doc))
    one = RS.pixel_delta(report, "palm", "ref", "cand", isolated=True)
    assert one["changed_px"] == 1 and one["max"] == 200
    _png(tmp_path / "small.png", (0, 0, 0), size=(8, 8))
    doc["pairs"]["palm__iso__clay"]["ref"] = "small.png"
    report.write_text(json.dumps(doc))
    with pytest.raises(RS.ReviewError, match="unequal"):
        RS.pixel_delta(report, "palm", "ref", "cand", isolated=True)


def test_report_helpers_keep_the_pairs_index_and_filenames_in_step():
    with pytest.raises(RS.ReviewError):
        RS.new_report("b", ["a", "b"])
    rep = RS.new_report("a", ["a", "b"])
    fn = RS.render_filename("palm", "Meshy source/v2", "textured", True, "flipped")
    assert fn == "palm__Meshy_source_v2__textured__iso__flipped.png"
    RS.record_render(rep, "palm", "b", "textured", True, fn, "0" * 64, {})
    assert rep["pairs"] == {"palm__iso__textured": {"b": fn}}
    assert rep["renders"][0]["isolation"] == RS.ISOLATION_TAG
