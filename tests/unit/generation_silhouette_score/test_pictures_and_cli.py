"""The pictures and the CLI.

Visual outputs are REQUIRED OUTPUTS, not prose, so they are tested
like outputs: they exist, they are the right size, they are
deterministic, and the number is drawn on the same sheet as the shape
that earned it.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from factory.generation import silhouette_score as ss
from factory.rc1g import silhouettes
from factory.rc1g.contracts import ViewId

from .conftest import FIXTURE, FIXTURE_AXIS_CONVENTION


# ---------------------------------------------------------------------
# Overlays
# ---------------------------------------------------------------------


@pytest.mark.parametrize("view", list(ViewId), ids=lambda v: v.value)
def test_overlay_is_the_crop_at_integer_zoom(view, fixture_mesh):
    picture = ss.overlay(view, fixture_mesh, zoom=2)
    crop = silhouettes.crop_rgb(view)
    assert picture["image"].shape == (crop.shape[0] * 2,
                                      crop.shape[1] * 2, 3)
    assert picture["image"].dtype == np.uint8


def test_overlay_draws_both_outlines_and_the_neck_cut(fixture_mesh):
    picture = ss.overlay(ViewId.SHEET_FRONT, fixture_mesh, zoom=1)
    image = picture["image"]
    present = {tuple(c) for c in
               np.unique(image.reshape(-1, 3), axis=0)}
    assert ss._REF_OUTLINE in present, "reference outline missing"
    assert ss._CAND_OUTLINE in present, "candidate outline missing"
    assert ss._BAND in present, "the neck-cut marker is missing"


def test_a_clipped_overlay_marks_the_edges_it_runs_off(fixture_mesh):
    """The cropping has to be visible in the PICTURE, not only in the
    JSON: a reader looking at the strip must see it."""
    picture = ss.overlay(ViewId.SHEET_PROFILE, fixture_mesh, zoom=1)
    assert picture["clipped"] is True
    image = picture["image"]
    present = {tuple(c) for c in
               np.unique(image.reshape(-1, 3), axis=0)}
    assert ss._CLIPPED in present


def test_an_unclipped_overlay_carries_no_clip_marker(procedural):
    picture = ss.overlay(ViewId.SHEET_PROFILE, procedural, zoom=1)
    assert picture["clipped"] is False
    image = picture["image"]
    border = np.concatenate([image[0], image[-1], image[:, 0],
                             image[:, -1]])
    assert not (border == np.array(ss._CLIPPED,
                                   dtype=np.uint8)).all(axis=-1).any()


def test_overlay_is_deterministic(fixture_mesh):
    first = ss.overlay(ViewId.SHEET_FRONT, fixture_mesh, zoom=1)
    second = ss.overlay(ViewId.SHEET_FRONT, fixture_mesh, zoom=1)
    assert np.array_equal(first["image"], second["image"])


def test_overlay_approves_nothing(fixture_mesh):
    picture = ss.overlay(ViewId.SHEET_FRONT, fixture_mesh, zoom=1)
    assert picture["approves"].startswith("NOTHING")


# ---------------------------------------------------------------------
# The strip
# ---------------------------------------------------------------------


def _rows(mesh, record):
    cells = {}
    for view in ViewId:
        picture = ss.overlay(view, mesh, zoom=1)
        entry = record["views"][view.value]
        cells[view.value] = {
            "image": picture["image"],
            "clipped": picture["clipped"],
            "iou": entry.get("iou",
                             entry.get("iou_of_clipped_subject")),
            "outside": entry["framing"][
                "scored_band_area_outside_fraction"],
            "inframe": entry["framing"]["vertices_in_frame_fraction"],
        }
    return {"label": mesh["label"], "kind": mesh["kind"],
            "note": "", "cells": cells}


def test_score_strip_draws_a_row_per_mesh(fixture_mesh, procedural):
    rows = [_rows(procedural, ss.score_mesh(procedural)),
            _rows(fixture_mesh, ss.score_mesh(fixture_mesh))]
    strip = ss.score_strip(rows)
    assert strip.dtype == np.uint8
    expected_h = (56 + (ss._CELL[0] + ss._HEADER) * 2
                  + 26 * (len(ss.BLIND_SPOTS) + 3))
    assert strip.shape[0] == expected_h
    assert strip.shape[1] == ss._LABEL_W + ss._CELL[1] * len(ViewId)
    # the strip is not blank: it carries ink, both outlines and the
    # clip marker
    present = {tuple(c) for c in
               np.unique(strip.reshape(-1, 3), axis=0)}
    assert ss._INK in present
    assert ss._REF_OUTLINE in present
    assert ss._CAND_OUTLINE in present
    assert ss._CLIPPED in present


def test_score_strip_keeps_caller_order_and_does_not_sort(
        fixture_mesh, procedural):
    """Sorting by score is ranking. The strip must preserve the order
    it was handed."""
    ordered = [_rows(fixture_mesh, ss.score_mesh(fixture_mesh)),
               _rows(procedural, ss.score_mesh(procedural))]
    first = ss.score_strip(ordered)
    second = ss.score_strip(list(reversed(ordered)))
    assert not np.array_equal(first, second)


def test_score_strip_refuses_nothing_to_draw():
    with pytest.raises(ss.SilhouetteScoreError, match="no rows"):
        ss.score_strip([])


def test_score_strip_is_deterministic(procedural):
    rows = [_rows(procedural, ss.score_mesh(procedural))]
    assert np.array_equal(ss.score_strip(rows), ss.score_strip(rows))


def test_wrap_never_drops_a_word():
    for line in ss.BLIND_SPOTS:
        wrapped = ss._wrap(line, 60)
        assert " ".join(wrapped).split() == line.split()


# ---------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------


def test_cli_scores_the_fixture_and_writes_every_artifact(tmp_path):
    out = tmp_path / "lane"
    code = ss.main(["--mesh", f"FIXTURE={FIXTURE}",
                    "--procedural",
                    "--axis-convention", FIXTURE_AXIS_CONVENTION,
                    "--assume-front=-Y", "--assume-up=+Z",
                    "--out", str(out)])
    assert code == 0
    payload = json.loads((out / "silhouette_scores.json")
                         .read_text(encoding="utf-8"))
    assert payload["schema_version"] == ss.SILHOUETTE_SCORE_VERSION
    assert payload["calibration"]["all_exact"] is True
    assert payload["rights"]["commercial_use_cleared"] is False
    assert payload["rights"]["usable_as_training_data"] is False
    assert payload["image_inputs"]["excluded_image_was_an_input"] \
        is False
    assert [m["mesh"] for m in payload["meshes"]] == ["PROCEDURAL",
                                                      "FIXTURE"]
    assert (out / "score_strip.png").exists()
    for mesh in ("PROCEDURAL", "FIXTURE"):
        for view in ViewId:
            path = out / "overlays" / f"{mesh}_{view.value}.png"
            assert path.exists(), path
    for record in payload["meshes"]:
        assert record["combined"]["weighting_name"] == \
            "EQUAL_WEIGHT_FOUR_VIEWS"
        assert record["combined"]["owner"]
        assert record["approves"].startswith("NOTHING")


def test_cli_output_is_json_serialisable_with_no_numpy_leaking(
        tmp_path):
    """A record carrying a numpy scalar serialises today and explodes
    on the next reader. Everything published must be plain JSON."""
    out = tmp_path / "lane"
    ss.main(["--mesh", f"FIXTURE={FIXTURE}",
             "--axis-convention", FIXTURE_AXIS_CONVENTION,
             "--assume-front=-Y", "--assume-up=+Z",
             "--no-pictures", "--out", str(out)])
    text = (out / "silhouette_scores.json").read_text(encoding="utf-8")
    payload = json.loads(text)
    assert json.dumps(payload, sort_keys=True)


def test_cli_is_deterministic(tmp_path):
    digests = []
    for run in ("a", "b"):
        out = tmp_path / run
        ss.main(["--mesh", f"FIXTURE={FIXTURE}",
                 "--procedural",
                 "--axis-convention", FIXTURE_AXIS_CONVENTION,
                 "--assume-front=-Y", "--assume-up=+Z",
                 "--out", str(out)])
        payload = json.loads((out / "silhouette_scores.json")
                             .read_text(encoding="utf-8"))
        payload.pop("image_inputs", None)
        digests.append(hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()).hexdigest())
        digests.append(hashlib.sha256(
            (out / "score_strip.png").read_bytes()).hexdigest())
    assert digests[0] == digests[2]
    assert digests[1] == digests[3]


def test_cli_refuses_a_mesh_argument_without_a_label(tmp_path):
    with pytest.raises(SystemExit):
        ss.main(["--mesh", str(FIXTURE), "--out", str(tmp_path)])


def test_cli_refuses_an_empty_label(tmp_path):
    with pytest.raises(SystemExit):
        ss.main(["--mesh", f"={FIXTURE}", "--out", str(tmp_path)])


def test_cli_refuses_nothing_to_score(tmp_path):
    with pytest.raises(SystemExit):
        ss.main(["--out", str(tmp_path)])


def test_cli_records_the_camera_file_digest(tmp_path):
    """A campaign that starts against one camera file and finishes
    against another has measured nothing."""
    from factory.rc1g import posecamera
    out = tmp_path / "lane"
    ss.main(["--procedural", "--no-pictures", "--out", str(out)])
    payload = json.loads((out / "silhouette_scores.json")
                         .read_text(encoding="utf-8"))
    assert payload["pose_cameras_file_sha256"] == \
        posecamera.verify_file_digest()
    for view in ViewId:
        assert payload["cameras"][view.value]["status"] == \
            "LOW_CONFIDENCE"
