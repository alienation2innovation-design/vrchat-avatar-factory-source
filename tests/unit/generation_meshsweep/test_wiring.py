"""The wiring: requests, neutrality, and the ledger's refusals.

Everything here runs with no GPU, no checkpoint and no provider
package: the request builder is pure, and the provider is addressed by
a name the caller supplies, so a fake registration is enough to prove
the whole resolution path.
"""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path

import pytest

from factory.generation import meshsweep as MS

REPO_ROOT = Path(MS.__file__).resolve().parents[2]


# ---------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------

def _document():
    return {"recipes": {
        MS.MV_RECIPE_ID: {
            "recipe_id": MS.MV_RECIPE_ID,
            "images": {"front": {"path": "mv_front.png"},
                       "left": {"path": "mv_left.png"}}},
        MS.MV_FRONT_ONLY_RECIPE_ID: {
            "recipe_id": MS.MV_FRONT_ONLY_RECIPE_ID,
            "images": {"front": {"path": "mv_front.png"}}},
        MS.SV_RECIPE_ID: {
            "recipe_id": MS.SV_RECIPE_ID,
            "images": {"front": {"path": "sv_front.png"}}},
    }}


def test_each_request_carries_its_row_s_own_resolved_settings(tmp_path):
    requests = MS.generation_requests(
        MS.ROWS[:7], _document(), tmp_path / "recipes",
        tmp_path / "candidates")
    by_id = {r["id"]: r for r in requests}
    assert by_id["N3-M0"]["octree_resolution"] == 380
    assert by_id["N3-M1"]["octree_resolution"] == 512
    assert by_id["N3-M2"]["octree_resolution"] == 256
    assert by_id["N3-S1"]["octree_resolution"] == 512
    # Everything the row did not move stays at the baseline.
    for request in requests:
        assert request["steps"] == MS.BASELINE_PARAMS["steps"]
        assert request["num_chunks"] == MS.BASELINE_PARAMS["num_chunks"]
        assert request["guidance_scale"] == \
            MS.BASELINE_PARAMS["guidance_scale"]


def test_the_view_disagreement_row_feeds_the_same_front_pixels_alone():
    """`N3-M4` is only a clean probe of view disagreement while its
    front slot is the control's front slot, unchanged."""
    document = _document()
    control = document["recipes"][MS.MV_RECIPE_ID]["images"]["front"]
    front_only = document["recipes"][
        MS.MV_FRONT_ONLY_RECIPE_ID]["images"]
    assert set(front_only) == {"front"}
    assert front_only["front"] == control


def test_each_request_writes_into_its_own_candidate_directory(tmp_path):
    requests = MS.generation_requests(
        MS.ROWS[:7], _document(), tmp_path / "recipes",
        tmp_path / "candidates")
    seen = set()
    for request in requests:
        out = Path(request["output_glb"])
        assert out.parent.name == request["id"]
        assert out.name == f"{request['id']}.glb"
        seen.add(str(out))
    assert len(seen) == len(requests), "two rows would overwrite one file"


def test_ids_are_unique_because_the_batch_runtime_requires_it(tmp_path):
    requests = MS.generation_requests(
        MS.ROWS[:7], _document(), tmp_path / "r", tmp_path / "c")
    ids = [r["id"] for r in requests]
    assert len(set(ids)) == len(ids)


def test_an_unbound_replicate_row_cannot_produce_a_request(tmp_path):
    with pytest.raises(MS.MeshSweepError):
        MS.generation_requests(
            [MS.rows_by_id()["N3-R1"]], _document(),
            tmp_path / "r", tmp_path / "c")


# ---------------------------------------------------------------------
# Provider neutrality
# ---------------------------------------------------------------------

PROVIDER_NAMES = (r"\bhunyuan\w*", r"\btrellis\b", r"\bsf3d\b",
                  r"\btencent\b", r"stability[\s._-]?ai\b")


@pytest.mark.parametrize("pattern", PROVIDER_NAMES)
def test_no_generator_is_named_anywhere_in_this_module(pattern):
    """The stack order is going to change. If this driver has to be
    edited to swap the research provider for the commercial one, the
    lane failed. The provider arrives as a caller-supplied string."""
    text = Path(MS.__file__).read_text(encoding="utf-8")
    found = re.compile(pattern, re.IGNORECASE).findall(text)
    assert found == [], found


def test_the_provider_is_resolved_by_a_caller_supplied_name():
    from factory.generation import registry

    name = "meshsweep-fake-provider"
    package = f"{registry.PROVIDERS_PACKAGE}.{name}"
    made = {}
    modules = [package] + [f"{package}.{role}"
                           for role in MS._PROVIDER_MODULES]
    for full in modules:
        module = types.ModuleType(full)
        module.MARKER = full
        sys.modules[full] = module
        made[full] = module
    registry.register(name, lambda: None, replace=True)
    try:
        resolved = MS.resolve_provider(name)
        assert set(resolved) == set(MS._PROVIDER_MODULES)
        for role, module in resolved.items():
            assert module.MARKER.endswith(role)
    finally:
        registry.unregister(name)
        for full in modules:
            sys.modules.pop(full, None)


def test_an_unknown_provider_is_refused_and_never_guessed():
    with pytest.raises(MS.MeshSweepError) as caught:
        MS.resolve_provider("no-such-generator")
    assert "no-such-generator" in str(caught.value)


def test_the_batch_entry_point_is_named_as_a_role():
    assert MS.BATCH_SCRIPT.endswith(".py")
    for pattern in PROVIDER_NAMES:
        assert not re.search(pattern, MS.BATCH_SCRIPT, re.IGNORECASE)


# ---------------------------------------------------------------------
# The ledger
# ---------------------------------------------------------------------

def test_the_ledger_records_conditioning_hashes_on_every_row():
    """The permanent close of the gap this wave inherited: every
    candidate records what it was shown, per slot, at generation time."""
    row = MS.rows_by_id()["N3-M0"]
    candidate = {"ok": True, "mesh_sha256": "a" * 64,
                 "conditioning_image_sha256": dict(MS.N2C_SLOT_SHA256),
                 "generator_params": dict(MS.BASELINE_PARAMS)}
    entry = MS.ledger_row(row, candidate, None)
    assert entry["conditioning_image_sha256"] == MS.N2C_SLOT_SHA256
    assert entry["conditioning_slots"] == ["front", "left"]


def test_the_ledger_never_claims_determinism():
    entry = MS.ledger_row(MS.rows_by_id()["N3-M0"], {"ok": True}, None)
    assert entry["deterministic"] is False
    assert "not deterministic" in entry["deterministic_note"].lower()


def test_the_ledger_carries_no_ranking_and_no_pass(tmp_path):
    """Tested as a claim, not as a word search. The ledger legitimately
    NAMES the previous wave's champion as the row its baseline was taken
    from — that is provenance. What it may not do is rank, score or
    pass anything of its own."""
    document = MS.write_ledger(
        tmp_path / "sweep_ledger.json",
        [MS.ledger_row(MS.rows_by_id()["N3-M0"], {"ok": True}, None)],
        held_fixed=dict(MS.BASELINE_PARAMS), recipes={}, gates={},
        notes={})
    keys = set(document) | {k for row in document["rows"] for k in row}
    for banned in ("rank", "ranking", "score", "verdict", "pass",
                   "winner", "champion", "best", "eligible"):
        assert banned not in keys, banned
    for row in document["rows"]:
        assert "rank" not in json.dumps(row).lower()
    assert document["no_hidden_aggregate"]
    assert document["approves"] == MS.APPROVES
    assert "NEVER overrides" in document["originality"]


def test_both_connectivity_definitions_are_quoted_together():
    """N2 was bitten by quoting one count without the other. A solidity
    record must carry both, each with the definition it was measured
    under."""
    row = MS.rows_by_id()["N3-M0"]
    measured = {"units": {}, "vertex_components": 12,
                "manifold_edge_shells": 17}
    entry = MS.ledger_row(row, {"ok": True}, measured)
    assert entry["solidity"]["vertex_components"] == 12
    assert entry["solidity"]["manifold_edge_shells"] == 17


def test_the_ledger_writes_lf_and_sorted_keys(tmp_path):
    path = tmp_path / "ledger.json"
    MS.write_ledger(path, [], held_fixed={}, recipes={}, gates={},
                    notes={})
    raw = path.read_bytes()
    assert b"\r\n" not in raw, "CRLF would move every downstream digest"
    assert raw.endswith(b"\n")
    reparsed = json.loads(raw.decode("utf-8"))
    assert reparsed["schema_version"] == MS.SWEEP_LEDGER_VERSION


# ---------------------------------------------------------------------
# The boards
# ---------------------------------------------------------------------

def test_the_lane_drives_the_committed_renderer_and_writes_no_new_one():
    assert (REPO_ROOT / MS.RENDER_CLI).is_file()
    text = Path(MS.__file__).read_text(encoding="utf-8")
    assert "rc1g_challenger_render" not in text, (
        "that module carries a live unconditional path-join defect and "
        "is hard-wired to the procedural head")


def test_the_stated_axes_use_the_equals_form():
    """A space-separated value beginning with a hyphen is read by
    argparse as a flag. Recorded as a test so the trap is not walked
    into twice."""
    assert MS.STATED_FRONT.startswith("-")
    text = Path(MS.__file__).read_text(encoding="utf-8")
    assert 'f"--assume-front={stated_front}"' in text
    assert 'f"--assume-up={stated_up}"' in text


def test_publishing_refuses_when_a_board_is_missing(tmp_path):
    source = tmp_path / "stage"
    source.mkdir()
    (source / "sheet_front.png").write_bytes(b"not really a png")
    with pytest.raises(MS.MeshSweepError):
        MS.publish_boards(source, tmp_path / "boards")


def test_publishing_copies_all_four_boards(tmp_path):
    source = tmp_path / "stage"
    source.mkdir()
    for view in MS.BOARD_VIEWS:
        (source / f"{view}.png").write_bytes(view.encode())
    published = MS.publish_boards(source, tmp_path / "boards")
    assert set(published) == set(MS.BOARD_VIEWS)
    for view in MS.BOARD_VIEWS:
        assert (tmp_path / "boards" / f"{view}.png").read_bytes() == \
            view.encode()


def test_the_four_boards_are_the_four_accepted_views():
    assert MS.BOARD_VIEWS == ("sheet_front", "sheet_closeup",
                              "sheet_profile", "sheet_three_quarter")
