import hashlib

import numpy as np
import pytest

from factory.avatar import livepreview as lp
from factory.iterate import bilateral as B
from factory.iterate import cache as C
from factory.iterate import preview as P
from factory.iterate.failures import render_failure_view

H = "a" * 64


@pytest.mark.parametrize("kind", ["measurement", "verdict", "pivot", "eye_centre", "anatomy", "weight"])
def test_forbidden_kinds_always_raise(kind):
    with pytest.raises(B.BilateralViolation):
        B.check_transfer(B.Transfer(kind, "left", "right"))


@pytest.mark.parametrize("taint", ["mirrored", "mirrored_from", "borrowed_from", "substituted", "fallback_from"])
def test_mirrored_or_borrowed_values_are_rejected(taint):
    with pytest.raises(B.BilateralViolation):
        B.check_transfer(B.Transfer("shared_immutable_input", None, None, {taint: "left"}, sha256=H))
    with pytest.raises(B.BilateralViolation):
        B.use_on_side("right", {taint: "left"}, "right", "eye centre")


def test_side_value_on_other_side_is_rejected():
    with pytest.raises(B.BilateralViolation):
        B.use_on_side("left", {}, "right", "pivot")
    B.use_on_side("left", {}, "left", "pivot")


def test_unlisted_kind_and_cross_side_result_rejected():
    with pytest.raises(B.BilateralViolation):
        B.check_transfer(B.Transfer("opening_polygon", "left", "right"))
    with pytest.raises(B.BilateralViolation):
        B.check_transfer(B.Transfer("unchanged_side_result", "left", "right", deps={"side": "left", "x_sha256": H}))
    with pytest.raises(B.BilateralViolation):
        B.check_transfer(B.Transfer("unchanged_side_result", "left", "left", deps={"side": "right", "x_sha256": H}))
    with pytest.raises(B.BilateralViolation):
        B.check_transfer(B.Transfer("unchanged_side_result", "left", "left", deps={"side": "left"}))


def test_allowed_transfers():
    B.check_transfer(B.Transfer("shared_immutable_input", None, None, sha256=H))
    with pytest.raises(B.BilateralViolation):                # a shared input cannot be one side's file
        B.check_transfer(B.Transfer("shared_immutable_input", "left", None, sha256=H))
    with pytest.raises(B.BilateralViolation):
        B.check_transfer(B.Transfer("shared_immutable_input", None, None))


def test_unchanged_side_result_reuse_is_keyed_by_that_sides_hashes(tmp_path):
    c = C.Cache(tmp_path)
    left = {"side": "left", "opening_sha256": "1" * 64}
    B.store_side_result(c, "res", "left", left, {"v": 1})
    assert B.reuse_side_result(c, "res", "left", left)[1].hit
    # the right side with the SAME-looking inputs but its own hashes never sees left's result
    assert not B.reuse_side_result(c, "res", "right", {"side": "right", "opening_sha256": "1" * 64})[1].hit
    # a changed left input is a miss that names the changed dependency
    info = B.reuse_side_result(c, "res", "left", {"side": "left", "opening_sha256": "2" * 64})[1]
    assert not info.hit and "opening_sha256" in info.reason
    with pytest.raises(B.BilateralViolation):
        B.reuse_side_result(c, "res", "left", {"side": "right", "opening_sha256": "1" * 64})


# ------------------------------------------------------------------ preview policy

def _file(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p, hashlib.sha256(data).hexdigest()


class Rec:
    def __call__(self, command):
        return 4242


never_busy = lambda root, app: False


def test_fast_preview_is_diagnostic_and_never_displaces_verified(tmp_path):
    cand, ch = _file(tmp_path / "builds" / "_work" / "relay-v1" / "v" / "a.blend", b"verified")
    src, sh = _file(tmp_path / "src.glb", b"src")
    verified = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind="REVIEW_ONLY", candidate_path=cand,
                           candidate_sha256=ch, source_path=src, source_sha256=sh, stage="s", operation_id="op1",
                           app_project_path=str(tmp_path))
    lp.publish(tmp_path, verified, launcher=Rec(), busy=never_busy)
    before = [r["preview_id"] for r in P.verified_current(tmp_path, "relay")]
    assert len(before) == 1
    fcand, fh = _file(tmp_path / "builds" / "_dev" / "relay" / "eye" / "T" / "fast.blend", b"fast")
    out = P.publish_fast_preview(tmp_path, product="relay", lineage="relay-v1", candidate_path=fcand, candidate_sha256=fh,
                                 source_path=src, source_sha256=sh, stage="eye-fast", operation_id="fast1",
                                 app_project_path=str(tmp_path), launcher=Rec(), busy=never_busy)
    assert out["state"] == "CURRENT"
    assert [r["preview_id"] for r in P.verified_current(tmp_path, "relay")] == before
    diag = [r for r in lp.current_previews(tmp_path, "relay", include_diagnostic=True) if r["identity"]["kind"] == "DIAGNOSTIC"]
    assert len(diag) == 1 and diag[0]["identity"]["mode"] == "fast_loop" and diag[0]["identity"]["overlay"] == "FAST LOOP"
    # a second fast preview supersedes only the first diagnostic
    fcand2, fh2 = _file(tmp_path / "builds" / "_dev" / "relay" / "eye" / "T2" / "fast.blend", b"fast2")
    P.publish_fast_preview(tmp_path, product="relay", lineage="relay-v1", candidate_path=fcand2, candidate_sha256=fh2,
                           source_path=src, source_sha256=sh, stage="eye-fast", operation_id="fast2",
                           app_project_path=str(tmp_path), launcher=Rec(), busy=never_busy)
    assert [r["preview_id"] for r in P.verified_current(tmp_path, "relay")] == before


def test_failed_attempt_keeps_verified_preview_current(tmp_path):
    cand, ch = _file(tmp_path / "builds" / "_work" / "relay-v1" / "v" / "a.blend", b"verified")
    src, sh = _file(tmp_path / "src.glb", b"src")
    ident = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind="REVIEW_ONLY", candidate_path=cand,
                        candidate_sha256=ch, source_path=src, source_sha256=sh, stage="s", operation_id="op1",
                        app_project_path=str(tmp_path))
    lp.publish(tmp_path, ident, launcher=Rec(), busy=never_busy)
    P.note_failed_attempt(tmp_path, "relay", "relay-v1", "eye-author", "gate failed")
    assert len(P.verified_current(tmp_path, "relay")) == 1


def test_fast_identity_cannot_be_production(tmp_path):
    cand, ch = _file(tmp_path / "builds" / "_dev" / "x" / "c.blend", b"c")
    src, sh = _file(tmp_path / "s.glb", b"s")
    ident = P.fast_identity(product="relay", lineage="l", candidate_path=cand, candidate_sha256=ch, source_path=src,
                            source_sha256=sh, stage="s", operation_id="o", app_project_path=str(tmp_path))
    with pytest.raises(lp.PreviewRefused):
        lp.require_production_input(ident)


def test_failure_view_renders(tmp_path):
    N = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]])
    F_ = N.copy()
    F_[2] = [1, -1, 0]
    p = render_failure_view(tmp_path / "v.png", N, F_, np.array([[0, 1, 2], [1, 3, 2]]), np.array([True, False]))
    assert p.stat().st_size > 500
