"""The recorded Meshy multi-view receipt: one task, 30 credits, no retry, scope-limited, and the body-authority gate separated from the diagnostic small parts."""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[3] / "docs/r14/evidence/base-v1/meshy-mv-1"


def test_the_receipt_records_one_task_30_credits_and_no_retry():
    r = json.loads((D / "RECEIPT.json").read_text("utf-8"))
    assert r["task_id"] == "01a133db-31ef-776d-b04b-4ed603efae84" and r["credits_consumed"] == 30 and r["submissions"] == 1
    assert r["retry_submitted"] is False and r["m1_untouched"] is True and r["vault_verification"]["recomputed_sha256_and_bytes_mismatches"] == []
    assert r["files"]["model.glb"]["sha256"] == "353afadc323becfbd671e53d70c58a1fee49f2ca9733c610413e10ae08513973"
    for k in ("head", "hands", "feet", "tail", "cuffs", "earrings"):
        assert k in r["scope_of_use"]


def test_the_registration_is_uniform_scale_and_translation_only():
    t = json.loads((D / "registration.json").read_text("utf-8"))
    assert set(t) >= {"uniform_scale", "translate_after_scale_m"} and 0.99 < t["uniform_scale"] < 1.01 and t["flip_yaw_180"] is False
