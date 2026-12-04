"""The dry run: prove the layout, the labelling and the refusals with no geometry.

WHY A DRY RUN IS THE DELIVERABLE AND NOT A REHEARSAL

The final packet cannot be rendered yet — `z11-hand-shell` holds the
capacity-1 Blender lease and two of the three legs are still being
authored. But almost nothing about the packet DEPENDS on that geometry.
The thirty cells, the four columns, the header colours, the captions,
the region routing, the camera grounding, the pose refusals and the
authority grades are all fixed by committed files, and every one of them
is a thing that can be wrong. Composing them now against placeholders
means the only thing that changes when the geometry lands is pixels.

That is the same discipline `factory.visualqa` already applies one level
up, and this reuses its compositor rather than growing a second one:
`boards.compose_all()` draws every row, writes a deterministic PNG per
board and a JSON manifest beside it. A `PENDING_RENDER` panel becomes a
labelled placeholder tile rather than being omitted, so the board's
SHAPE today is the board's shape later.

WHAT THE PLACEHOLDERS ARE, EXACTLY

    PENDING RENDER   the job is specified and the pixels do not exist.
                     48 of the 90 leg panels, by design.
    NOT AVAILABLE    the panel is IMPOSSIBLE — a blocked contract axis,
                     or a rejected column that would not route. 32 of 90.
    SOURCE ABSENT    the panel is RENDERED and its file is not in this
                     checkout. `builds/` is gitignored, so all ten of
                     the approved original's existing Z2-R frames read
                     this way from a worktree and read as pixels from
                     the main repo. That difference is EXPECTED and is
                     recorded per board rather than smoothed over.

The drawn AUTHORITY crop is the one panel that is real everywhere: the
concept sheet is a tracked file resolved through the source lock, so it
composes as actual artwork in any checkout.

WHAT THIS MODULE REFUSES

It will not compose to a relative directory. `rc1g_challenger_render`
writes a board with `out.parent.parent` and indexes it with
`out.parent`, so the board lands in one directory and the manifest step
raises — and this package never calls that function, imports it, or
repeats its mistake.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

from factory.packet import driver
from factory.packet.contracts import (
    PacketDriverError,
    canonical_json,
    digest,
)
from factory.visualqa import boards

DRYRUN_VERSION = "af-packet-dryrun-0.1.0"

#: What a placeholder tile says, keyed by the panel state that produced
#: it. Quoted from `boards._panel_image` so the report describes the
#: pixels that were actually drawn rather than pixels this module
#: assumes were drawn.
PLACEHOLDER_LABELS = ("PENDING RENDER", "NOT AVAILABLE", "SOURCE ABSENT")

__all__ = ["DRYRUN_VERSION", "PLACEHOLDER_LABELS", "compose", "write",
           "board_index"]


def _sha256(path: Path) -> str:
    import hashlib
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def compose(out_dir, *, region_focus=None, repo_root=None,
            limit: int | None = None, now=None) -> dict:
    """Compose every board of the dry run. `out_dir` MUST be absolute."""
    out = Path(out_dir)
    if not out.is_absolute():
        raise PacketDriverError(
            f"pass an ABSOLUTE output directory; got {out!r}. A relative "
            "path is what makes a board get written into one directory "
            "and indexed from another.")
    body = driver.packet(region_focus=region_focus, now=now)
    out.mkdir(parents=True, exist_ok=True)
    # `compose_all` reads exactly two keys off the body it is given:
    # `rows` and `plan_digest`. This packet's digest is named
    # `packet_digest` because it is not that package's plan, so it is
    # ADAPTED here rather than renamed in either module. Adding a
    # `plan_digest` alias to this packet would have been the quiet
    # version of the same thing and would have put two names for one
    # digest into the artefact a human reads.
    composed = boards.compose_all(
        {"rows": body["rows"], "plan_digest": body["packet_digest"]},
        out / "boards", repo_root=repo_root, limit=limit)
    return body, composed


def _placeholder_census(composed: dict) -> dict:
    counts: dict = {}
    absent: list = []
    for board in composed["boards"]:
        for panel in board["panels"]:
            label = panel.get("placeholder")
            if label is None:
                continue
            counts[label] = counts.get(label, 0) + 1
            if label == "SOURCE ABSENT":
                absent.append({"board": board["board_id"],
                               "leg_id": panel.get("leg_id"),
                               "source": panel.get("source")})
    return {
        "counts": dict(sorted(counts.items())),
        "labels_drawn": sorted(counts),
        "source_absent": absent,
        "source_absent_why": (
            "`builds/` is gitignored and does not come with a worktree, "
            "so the approved original's existing Z2-R frames are not in "
            "this checkout. From the MAIN repository the same boards "
            "compose those panels as real pixels. The count differing "
            "between the two is expected; a count of zero from a "
            "worktree would mean something had been invented."),
        "real_pixels_everywhere": (
            "the drawn AUTHORITY crop. The concept sheet is a tracked "
            "file resolved through the source lock, so it composes as "
            "artwork in any checkout."),
    }


def board_index(body: dict, composed: dict, out: Path, *,
                now=None, limit: int | None = None) -> dict:
    """The index that makes the dry run EXIST.

    `builds/` is gitignored. A board that is not in this file is not in
    the packet, whatever is on the disk — so every PNG is hashed into it
    as it is found, and the count is compared against the count of cells
    rather than trusted.

    `limit` is the ONE way that count may be short, it has to be asked
    for, and the index says so in a top-level `partial` field. A silently
    short index is a packet with a question nobody was shown, and the
    reason this argument is explicit rather than inferred from the count
    is that inferring it would make every dropped board look intentional.
    """
    expected = len(body["rows"]) if limit is None \
        else min(limit, len(body["rows"]))
    if composed["board_count"] != expected:
        raise PacketDriverError(
            f"{composed['board_count']} boards were composed for "
            f"{expected} cells. A packet with a missing board is a "
            "packet with a question nobody was shown.")

    files = []
    for board in composed["boards"]:
        path = Path(board["path"])
        if not path.exists():
            raise PacketDriverError(
                f"the index names {path}, which is not on disk")
        recorded, actual = board["sha256"], _sha256(path)
        if recorded != actual:
            raise PacketDriverError(
                f"{path.name}: the manifest records {recorded} and the "
                f"bytes hash to {actual}")
        files.append({
            "board_id": board["board_id"],
            "path": str(path),
            "relative": path.name,
            "sha256": actual,
            "bytes": path.stat().st_size,
            "resolution": board["resolution"],
            "region": board["region"],
            "pose": board["pose"],
            "view": board["view"],
        })

    stamp = (now or _dt.datetime.now(_dt.UTC)).strftime(
        "%Y-%m-%dT%H:%M:%SZ")
    index = {
        "schema": "af-packet-board-index/1",
        "version": DRYRUN_VERSION,
        "built_utc": stamp,
        "what_this_is": (
            "the DRY RUN of Gary's ninety-panel review packet: thirty "
            "boards, four columns each, composed against placeholders so "
            "that the layout, the labelling and every refusal are proved "
            "before any geometry exists."),
        "what_this_is_not": (
            "the packet. No geometry has been rendered, no candidate has "
            "been opened and nothing here approves, accepts, promotes or "
            "asks for a headset test. Gary is the visual gate."),
        "region_focus": body["region_focus"],
        "partial": limit is not None,
        "partial_why": (
            None if limit is None else
            f"composed with limit={limit}. This is a SUBSET of the "
            f"{len(body['rows'])}-cell packet, asked for explicitly, and "
            "is not the packet."),
        "packet_digest": body["packet_digest"],
        "packet_validation": body["validation"],
        "legs_digest": body["legs_digest"],
        "camera_plan_digest": body["camera_plan_digest"],
        "cameras_digest": body["cameras"]["cameras_digest"],
        "route_digest": body["routing"]["route_digest"],
        "composed_index_digest": composed["index_digest"],
        "board_count": composed["board_count"],
        "panel_count": sum(len(b["panels"]) for b in composed["boards"]),
        "leg_panel_count": body["census"]["leg_panels"],
        "census": body["census"],
        "placeholders": _placeholder_census(composed),
        "colour_key": {k: list(v) for k, v in boards.HEADER_COLOURS.items()},
        "panel_height_px": boards.PANEL_HEIGHT,
        "composed_by": (
            "factory.visualqa.boards.compose_all, which is owned by "
            "z-visual-qa and is consumed here rather than replaced. "
            "`rc1g_challenger_render.build_boards` is never imported and "
            "never called: it joins `out.parent.parent` against "
            "`out.parent`, so the board is written and the manifest "
            "indexing it raises."),
        "boards": files,
        "renders_nothing": body["renders_nothing"],
        "approves": (
            "nothing. These are placeholders in a layout. Gary is the "
            "visual gate, no visual sign-off is recorded here, nothing "
            "is promoted and no headset test is suggested."),
    }
    index["index_digest"] = digest(
        {k: v for k, v in index.items() if k != "index_digest"})
    return index


def write(out_dir, *, region_focus=None, repo_root=None,
          limit: int | None = None, now=None) -> dict:
    """Compose the dry run and write every artefact. Returns the index."""
    out = Path(out_dir)
    body, composed = compose(out, region_focus=region_focus,
                             repo_root=repo_root, limit=limit, now=now)
    index = board_index(body, composed, out, now=now, limit=limit)

    (out / "packet.json").write_text(
        canonical_json(body) + "\n", encoding="utf-8", newline="\n")
    (out / "board-index.json").write_text(
        canonical_json(index) + "\n", encoding="utf-8", newline="\n")
    (out / "cameras.json").write_text(
        canonical_json(body["cameras"]) + "\n",
        encoding="utf-8", newline="\n")
    (out / "routing.json").write_text(
        canonical_json(body["routing"]) + "\n",
        encoding="utf-8", newline="\n")
    return index


def summary(index: dict) -> str:
    """One screen a human can read without opening the JSON."""
    census = index["census"]
    lines = [
        f"boards        {index['board_count']}",
        f"leg panels    {census['leg_panels']}",
        f"panel states  {json.dumps(census['panel_states'])}",
        f"refusals      {json.dumps(census['panel_refusals'])}",
        f"pairs         {json.dumps(census['pair_comparability'])}",
        f"certifiable   {census['certifiable_cell_count']} of "
        f"{census['cells']} cells: "
        f"{census['cells_with_a_certifiable_pair']}",
        f"placeholders  {json.dumps(index['placeholders']['counts'])}",
        f"index digest  {index['index_digest']}",
        "approves      nothing. Gary is the visual gate.",
    ]
    return "\n".join(lines)
