"""A PARTIAL/DIAGNOSTIC preview can never launder a rejected cuff into current work, production input or generation authority (Gary 2026-10-12)."""
import json
from pathlib import Path

import pytest

from factory.avatar import livepreview as lp
from tests.unit.avatar.test_livepreview import Rec, _ident, _with_rulings, never_busy

ROOT = Path(__file__).resolve().parents[3]


def test_a_diagnostic_preview_of_a_rejected_cuff_is_never_current_work_or_a_production_input(tmp_path):
    ident = _ident(tmp_path, "cuff1", b"cuff candidate one", kind="DIAGNOSTIC")
    _with_rulings(tmp_path, ident["candidate_sha256"])
    out = lp.publish(tmp_path, ident, launcher=Rec(), busy=never_busy)
    assert lp.current_previews(tmp_path, "relay") == []                                  # a ruled candidate is not current work
    st = lp.status(tmp_path, "relay")
    assert st["diagnostic_open_not_current_work"][0]["ruling"] == "REJECTED" and st["stale_rejected_on_screen"]
    record = {r["preview_id"]: r for r in lp.previews(tmp_path, "relay")}[out["preview_id"]]
    with pytest.raises(lp.PreviewRefused):
        lp.require_production_input(record["identity"])


def test_a_partial_or_review_only_label_does_not_bypass_the_rejection(tmp_path):
    for kind in ("REVIEW_ONLY", "PRODUCTION"):
        ident = _ident(tmp_path, "cuff-" + kind, b"cuff candidate " + kind.encode(), kind=kind)
        _with_rulings(tmp_path, ident["candidate_sha256"])
        with pytest.raises(lp.PreviewRefused):
            lp.publish(tmp_path, ident, launcher=Rec(), busy=never_busy)


def test_the_real_rulings_name_candidate_1_and_the_v6_proxy_as_rejected():
    ruled = {e["sha256"]: e for e in json.loads((ROOT / "avatar-projects/lord-z/candidate-rulings.json").read_text("utf-8"))["rulings"]}
    assert ruled["4953d4a1971ea3fa36263d6bbd2352eec2ffc6c571743fe3af4291e35d57261e"]["ruling"] == "REJECTED"
    assert any("v6" in e["label"] and e["ruling"] == "REJECTED" for e in ruled.values())
