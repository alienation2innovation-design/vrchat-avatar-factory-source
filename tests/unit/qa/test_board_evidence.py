"""Board evidence reads bytes, not reported fields.

A caller can write any sha256, any byte count and any camera_digest it
likes. Every test here supplies one and watches the module recompute and
disagree -- or supplies a board that is not a comparison at all and
watches it refused.
"""
from __future__ import annotations

import json

import pytest

from factory.qa import boardevidence as B

OP, CAND = "op-1", "a" * 64
REQUIRED = [{"camera_id": "front", "treatment": "textured"}]


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "review").mkdir()
    for name in ("front-textured-target.png", "front-textured-candidate.png"):
        (tmp_path / "review" / name).write_bytes(name.encode() * 40)
    return tmp_path


def _camera():
    return {"location": [0.0, -4.18, 0.0],
            "rotation_euler": [1.5708, 0.0, 0.0],
            "target": [0.0, 0.0, 0.0], "direction": [0.0, 1.0, 0.0],
            "framing": "full", "shading": "textured", "ortho_scale": 2.2,
            "resolution": [1024, 1024]}


def manifest(repo, **over):
    doc = {
        "schema": B.MANIFEST_SCHEMA,
        "operation_id": OP,
        "candidate_sha256": CAND,
        "rows": [{
            "camera_id": "front", "treatment": "textured",
            "scope": "whole-character",
            "subjects": {
                "meshy-target": {
                    "path": "review/front-textured-target.png",
                    "camera": _camera()},
                "candidate": {
                    "path": "review/front-textured-candidate.png",
                    "camera": _camera()}},
        }],
    }
    doc.update(over)
    return doc


def check(repo, doc, required=None):
    return B.verify(required if required is not None else REQUIRED, doc,
                    repo_root=repo, operation_id=OP, candidate_sha256=CAND)


def test_a_complete_verified_set_passes(repo):
    assert check(repo, manifest(repo)) == []


def test_a_missing_required_row_refuses(repo):
    required = REQUIRED + [{"camera_id": "back", "treatment": "textured"}]
    assert any("back" in p for p in check(repo, manifest(repo), required))


def test_a_missing_image_file_refuses(repo):
    doc = manifest(repo)
    (repo / "review/front-textured-candidate.png").unlink()
    assert any("does not exist" in p for p in check(repo, doc))


def test_a_zero_byte_image_refuses(repo):
    doc = manifest(repo)
    (repo / "review/front-textured-target.png").write_bytes(b"")
    assert any("is empty" in p for p in check(repo, doc))


def test_a_declared_hash_that_does_not_match_the_bytes_refuses(repo):
    doc = manifest(repo)
    doc["rows"][0]["subjects"]["candidate"]["sha256"] = "0" * 64
    assert any("recomputed" in p for p in check(repo, doc))


def test_a_declared_byte_count_that_does_not_match_refuses(repo):
    doc = manifest(repo)
    doc["rows"][0]["subjects"]["candidate"]["bytes"] = 999999
    assert any("bytes" in p for p in check(repo, doc))


def test_different_cameras_for_target_and_candidate_refuse(repo):
    doc = manifest(repo)
    doc["rows"][0]["subjects"]["candidate"]["camera"]["location"] = [
        1.0, -4.18, 0.0]
    assert any("same camera" in p for p in check(repo, doc))


def test_a_camera_digest_a_caller_wrote_is_never_read(repo):
    """Two cameras that differ cannot be rescued by agreeing digests."""
    doc = manifest(repo)
    doc["rows"][0]["subjects"]["candidate"]["camera"]["ortho_scale"] = 9.9
    for name in ("meshy-target", "candidate"):
        doc["rows"][0]["subjects"][name]["camera_digest"] = "f" * 64
    assert any("same camera" in p for p in check(repo, doc))


def test_a_camera_missing_a_required_field_refuses(repo):
    doc = manifest(repo)
    del doc["rows"][0]["subjects"]["candidate"]["camera"]["ortho_scale"]
    assert any("missing" in p for p in check(repo, doc))


def test_float_noise_below_tolerance_is_not_a_moved_camera(repo):
    doc = manifest(repo)
    doc["rows"][0]["subjects"]["candidate"]["camera"]["location"] = [
        0.0, -4.18 + 1e-9, 0.0]
    assert check(repo, doc) == []


def test_the_same_image_supplied_as_both_subjects_refuses(repo):
    """A board that renders one picture twice is not a comparison."""
    doc = manifest(repo)
    doc["rows"][0]["subjects"]["candidate"]["path"] = (
        "review/front-textured-target.png")
    assert any("not a" in p and "comparison" in p for p in check(repo, doc))


def test_two_rows_sharing_one_image_refuse(repo):
    doc = manifest(repo)
    doc["rows"].append(json.loads(json.dumps(doc["rows"][0])))
    doc["rows"][1]["camera_id"] = "back"
    assert any("duplicated subject path" in p for p in check(repo, doc))


def test_a_row_missing_a_declared_subject_refuses(repo):
    doc = manifest(repo)
    del doc["rows"][0]["subjects"]["meshy-target"]
    assert any("declares no subject" in p for p in check(repo, doc))


def test_a_row_naming_a_tile_that_does_not_exist_refuses(repo):
    """SUPERSEDED, deliberately, and the old version is worth keeping in
    view: it required every row to be "whole-character", which would have
    refused every legitimate hand and ear tile. A row now names one of
    the known tiles, and an invented one is still a refusal."""
    doc = manifest(repo)
    doc["rows"][0]["scope"] = "forearms-wrists"
    assert any("forearms-wrists" in p for p in check(repo, doc))


def test_a_detail_tile_is_allowed_and_a_whole_character_tile_still_is(repo):
    for tile in ("whole-character", "head", "hand", "ear"):
        doc = manifest(repo)
        doc["rows"][0]["scope"] = tile
        assert check(repo, doc) == [], tile


def test_the_tile_vocabulary_matches_the_allow_list_module():
    """Two levels, one vocabulary. If these drift, a tile can pass the
    render check and be unnameable in the board, or the reverse."""
    from factory.qa import allowlist as A
    assert set(B.TILES) == set(A.TILE_RULES)


def test_a_manifest_from_another_operation_refuses(repo):
    assert any("another operation" in p
               for p in check(repo, manifest(repo, operation_id="other")))


def test_a_manifest_for_another_candidate_refuses(repo):
    assert any("another candidate" in p
               for p in check(repo, manifest(repo, candidate_sha256="b" * 64)))


def test_a_path_escaping_the_repository_refuses(repo):
    doc = manifest(repo)
    doc["rows"][0]["subjects"]["candidate"]["path"] = "../outside.png"
    assert any("inside the repository" in p for p in check(repo, doc))


def test_a_foreign_document_is_refused(repo):
    assert any("not a board manifest" in p
               for p in check(repo, {"schema": "something-else"}))


def test_this_module_has_no_way_to_say_anyone_saw_a_board():
    """The design rule, asserted rather than trusted."""
    assert "record_shown" not in dir(B)
    assert [n for n in dir(B) if "shown" in n.lower()] == []
    assert [n for n in dir(B) if "seen" in n.lower()] == []


# --- the pair: two SEPARATELY rendered tiles -----------------------------

def _tile(repo, subject, name, **over):
    """One tile row, of the kind `pair_refusals` takes directly."""
    row = {"subject": subject, "path": f"review/{name}",
           "camera": _camera(), "treatment": "textured",
           "tile": "whole-character"}
    row.update(over)
    return row


def _pair(repo, **over):
    return (_tile(repo, "meshy-target", "front-textured-target.png"),
            _tile(repo, "candidate", "front-textured-candidate.png", **over))


def test_a_matched_pair_of_separately_rendered_tiles_passes(repo):
    target, candidate = _pair(repo)
    assert B.pair_refusals(target, candidate, repo_root=repo) == []


def test_the_board_cannot_reuse_one_image_as_both_target_and_candidate(repo):
    """GARY'S FOURTH NEGATIVE TEST."""
    target = _tile(repo, "meshy-target", "front-textured-target.png")
    candidate = _tile(repo, "candidate", "front-textured-target.png")
    problems = B.pair_refusals(target, candidate, repo_root=repo)
    assert any("same image" in p for p in problems)


def test_two_tiles_declaring_one_digest_are_refused(repo):
    """Even when the paths differ, one digest means one image."""
    target, candidate = _pair(repo)
    target["sha256"] = candidate["sha256"] = "b" * 64
    problems = B.pair_refusals(target, candidate, repo_root=repo)
    assert any("the same image" in p for p in problems)


def test_a_pair_rendered_from_different_cameras_is_refused(repo):
    other = _camera()
    other["location"] = [1.0, -4.18, 0.0]
    target, candidate = _pair(repo, camera=other)
    problems = B.pair_refusals(target, candidate, repo_root=repo)
    assert any("same camera" in p for p in problems)


def test_a_pair_differing_in_treatment_or_tile_is_refused(repo):
    target, candidate = _pair(repo, treatment="clay")
    assert any("treatment" in p for p in
               B.pair_refusals(target, candidate, repo_root=repo))
    target, candidate = _pair(repo, tile="hand")
    assert any("tile" in p for p in
               B.pair_refusals(target, candidate, repo_root=repo))


def test_a_pair_differing_only_in_resolution_is_refused(repo):
    """Resolution lives in the camera block, so this is the digest doing
    the work -- but a pair of different-sized images is exactly the kind
    of mismatch that reads as a shape difference."""
    other = _camera()
    other["resolution"] = [512, 512]
    target, candidate = _pair(repo, camera=other)
    assert B.pair_refusals(target, candidate, repo_root=repo)


def test_two_tiles_of_the_same_subject_are_not_a_pair(repo):
    target = _tile(repo, "candidate", "front-textured-target.png")
    candidate = _tile(repo, "candidate", "front-textured-candidate.png")
    problems = B.pair_refusals(target, candidate, repo_root=repo)
    assert any("a pair is one" in p for p in problems)


def test_a_pair_in_the_wrong_order_is_refused(repo):
    target, candidate = _pair(repo)
    assert B.pair_refusals(candidate, target, repo_root=repo)


def test_a_missing_tile_image_is_refused_by_the_pair_too(repo):
    target, candidate = _pair(repo)
    candidate["path"] = "review/never-rendered.png"
    assert any("does not exist" in p for p in
               B.pair_refusals(target, candidate, repo_root=repo))
