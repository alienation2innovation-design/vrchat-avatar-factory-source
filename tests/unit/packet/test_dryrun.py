"""The dry run: real pixels, real hashes, and a determinism check.

Composes into `tmp_path`, never into the lane's own namespace. A test
that wrote into `builds/_agents/` would make `builds/` exist and un-skip
tests that gate on its absence, which has cost this repository a whole
lane's afternoon before.
"""

from __future__ import annotations

import json

import pytest

from factory.packet import driver, dryrun
from factory.packet.contracts import PacketDriverError


@pytest.fixture(scope="module")
def composed(tmp_path_factory):
    out = tmp_path_factory.mktemp("dryrun")
    index = dryrun.write(out)
    return out, index


def test_a_relative_output_directory_is_refused():
    """`rc1g_challenger_render` writes a board with `out.parent.parent`
    and indexes it with `out.parent`. Every path this package hands
    anywhere is absolute."""
    with pytest.raises(PacketDriverError) as exc:
        dryrun.compose("dry-run")
    assert "ABSOLUTE" in str(exc.value)


def test_thirty_boards_are_composed_one_per_cell(composed):
    out, index = composed
    assert index["board_count"] == 30
    assert len(index["boards"]) == 30
    assert len(list((out / "boards").glob("*.png"))) == 30


def test_every_board_in_the_index_is_on_disk_and_hashes_to_what_is_recorded(
        composed):
    """`builds/` is gitignored, so a board that is not in this file is
    not in the packet whatever is on the disk."""
    out, index = composed
    from pathlib import Path

    for board in index["boards"]:
        path = Path(board["path"])
        assert path.exists()
        assert path.stat().st_size == board["bytes"]
        assert dryrun._sha256(path) == board["sha256"]


def test_the_four_required_artefacts_are_written(composed):
    out, _ = composed
    for name in ("board-index.json", "packet.json", "cameras.json",
                 "routing.json"):
        assert (out / name).exists(), name
        json.loads((out / name).read_text(encoding="utf-8"))


def test_every_json_is_written_with_lf_endings(composed):
    """A manifest written with CRLF turns a one-line edit into a
    whole-file diff."""
    out, _ = composed
    for name in ("board-index.json", "packet.json"):
        assert b"\r\n" not in (out / name).read_bytes()


def test_ninety_leg_panels_plus_thirty_authority_panels_were_drawn(
        composed):
    _, index = composed
    assert index["panel_count"] == 120
    assert index["leg_panel_count"] == 90


def test_every_absent_panel_is_a_labelled_placeholder_not_an_omission(
        composed):
    """A board's SHAPE today is its shape later; filling it in changes
    pixels and not structure."""
    _, index = composed
    counts = index["placeholders"]["counts"]
    assert counts["PENDING RENDER"] == 48
    assert counts["NOT AVAILABLE"] == 32
    # SOURCE ABSENT is the one count that legitimately differs between a
    # worktree and the main repository, so it is asserted as a membership
    # rather than as a number. Everything else is checkout-independent.
    absent = counts.get("SOURCE ABSENT", 0)
    assert absent in (0, 10)
    assert sum(counts.values()) == 48 + 32 + absent
    assert set(counts) <= set(dryrun.PLACEHOLDER_LABELS)


def test_the_ten_source_absent_panels_are_the_originals_existing_frames(
        composed):
    """From a worktree `builds/` is not present, so the approved
    original's ten Z2-R hand frames read SOURCE ABSENT. From the MAIN
    repository the same boards compose them as real pixels. A count of
    zero from a worktree would mean something had been invented."""
    _, index = composed
    absent = index["placeholders"]["source_absent"]
    assert len(absent) == 10
    assert {a["leg_id"] for a in absent} == {"approved_master"}
    assert all("z2r-reference" in a["source"] for a in absent)


def test_the_drawn_authority_is_real_pixels_in_any_checkout(composed):
    """The concept sheet is a tracked file resolved through the source
    lock, so it is the one panel that is never a placeholder."""
    out, index = composed
    from pathlib import Path

    for board in index["boards"]:
        manifest = json.loads(
            (Path(board["path"]).with_suffix(".json")).read_text(
                encoding="utf-8"))
        drawn = next(p for p in manifest["panels"]
                     if p["kind"] == "authority")
        assert drawn.get("placeholder") is None
        assert drawn["resample"]


def test_recomposing_the_same_dry_run_gives_byte_identical_boards(
        tmp_path):
    """Pixels come from `factory.rc1.pngio`, whose compression level is
    pinned, and resampling is integer index arithmetic. A board's sha256
    means nothing if this is not true.

    Composed with `limit` because determinism is a property of the
    compositor and not of the cell count: thirty boards would prove the
    same thing four times more slowly, and a slow unit suite is a suite
    that gets run less."""
    import datetime as dt

    stamp = dt.datetime(2026, 9, 4, tzinfo=dt.UTC)
    first = dryrun.write(tmp_path / "a", now=stamp, limit=3)
    second = dryrun.write(tmp_path / "b", now=stamp, limit=3)
    assert first["board_count"] == 3
    assert first["partial"] is True
    assert [b["sha256"] for b in first["boards"]] == \
        [b["sha256"] for b in second["boards"]]

    # The INDEX digest legitimately differs, and asserting otherwise
    # would have been asserting the wrong thing: the index records
    # ABSOLUTE paths, which are the one part of a dry run that cannot be
    # reproducible across two directories. Strip the paths and the two
    # indexes agree exactly — which is the real claim, and is stronger
    # than comparing the board hashes alone.
    def _pathless(index):
        return {
            k: v for k, v in index.items()
            if k not in ("index_digest", "composed_index_digest")
        } | {"boards": [{bk: bv for bk, bv in board.items()
                         if bk != "path"}
                        for board in index["boards"]],
             "placeholders": {
                 pk: pv for pk, pv in index["placeholders"].items()
                 if pk != "source_absent"}}

    assert _pathless(first) == _pathless(second)


def test_a_short_index_has_to_be_asked_for(composed):
    """Inferring `partial` from the count would make every dropped board
    look intentional."""
    out, index = composed
    assert index["partial"] is False
    assert index["partial_why"] is None
    body = driver.packet()
    with pytest.raises(PacketDriverError):
        dryrun.board_index(body, {"board_count": 3, "boards": [],
                                  "index_digest": "x"}, out)


def test_a_focused_dry_run_routes_the_body_column(tmp_path):
    index = dryrun.write(tmp_path / "deltoid", region_focus="deltoid",
                         limit=2)
    assert index["region_focus"] == "deltoid"
    assert index["census"]["ambiguous_route_cells"] == []
    assert index["board_count"] == 2


def test_the_index_carries_every_digest_a_reader_needs_to_reproduce_it(
        composed):
    _, index = composed
    for key in ("packet_digest", "legs_digest", "camera_plan_digest",
                "cameras_digest", "route_digest", "composed_index_digest",
                "index_digest"):
        assert isinstance(index[key], str) and len(index[key]) == 64, key


def test_a_missing_board_is_refused_rather_than_indexed(composed):
    """A packet with a missing board is a packet with a question nobody
    was shown."""
    out, _ = composed
    body = driver.packet()
    with pytest.raises(PacketDriverError) as exc:
        dryrun.board_index(body, {"board_count": 29, "boards": [],
                                  "index_digest": "x"}, out)
    assert "missing board" in str(exc.value)


def test_the_index_approves_nothing_and_says_so(composed):
    _, index = composed
    assert index["approves"].startswith("nothing")
    assert "Gary is the visual gate" in index["approves"]
    assert index["packet_validation"]["verdict"] == "PACKET_HONEST"


def test_the_summary_is_readable_without_opening_the_json(composed):
    _, index = composed
    text = dryrun.summary(index)
    assert "certifiable   6 of 30 cells" in text
    assert "Gary is the visual gate" in text
