"""A live preview that carries more than its own two Scene views is a stalling preview, and the receipt says so.

Negative fixture (2026-11-03): `AFPreview.Frame` opens one floating "AF Close-up" Scene view per launch and Unity persists
every floating window in the project layout, so successive launches restored the earlier close-ups and added one:
the receipts count 9, 11, 12, 13, 14, 15, 16, 16, 16, 16, 17 scene views.  At 17 the Editor spent two cores rendering
stacked close-ups and never reached its own evidence; four launches that night were recorded CURRENT with no proof.
`AFPreview.Open` now closes every Scene view but the main one before framing.  This test keeps the receipt reader honest:
a receipt with more than two scene views is a defect of the viewer, never a healthy preview.
"""
import json

from factory.avatar import livepreview


def test_a_receipt_with_stacked_scene_views_is_flagged(tmp_path):
    rec = tmp_path / "pv-x.view_receipt.json"
    rec.write_text(json.dumps({"utc": "2026-11-03T23:25:48Z", "prefab": "p", "scene_views": 17}), encoding="utf-8")
    verdict = livepreview.receipt_health(rec)
    assert verdict["ok"] is False
    assert "17 scene views" in verdict["why"] and "stale" in verdict["why"]


def test_a_receipt_with_the_main_and_one_closeup_is_healthy(tmp_path):
    rec = tmp_path / "pv-x.view_receipt.json"
    rec.write_text(json.dumps({"utc": "2026-11-03T23:25:48Z", "prefab": "p", "scene_views": 2}), encoding="utf-8")
    assert livepreview.receipt_health(rec) == {"ok": True, "scene_views": 2}


def test_a_missing_or_unreadable_receipt_is_not_healthy(tmp_path):
    assert livepreview.receipt_health(tmp_path / "none.json")["ok"] is False
