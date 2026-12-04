"""The worker's reply parser: a fenced object, a bare object, and a complete object followed by extra prose or a duplicate are all read as the FIRST object; truly broken JSON still raises (the caller records the refusal)."""
import pytest

from tools.af.inspect_worker import parse


def test_variants_yield_the_first_object():
    obj = '{"views": [{"view": "a", "verdict": "CLEAN"}]}'
    assert parse(obj)["views"][0]["view"] == "a"
    assert parse("```json\n" + obj + "\n```")["views"][0]["view"] == "a"
    assert parse(obj + "\n\nSome trailing prose the model added.")["views"] == [{"view": "a", "verdict": "CLEAN"}]
    assert parse(obj + "\n" + obj)["views"][0]["verdict"] == "CLEAN"


def test_broken_json_still_raises():
    with pytest.raises(Exception):
        parse('{"views": [')


# ---- one bounded re-ask for a missed sha echo (never a geometry/build re-run) --------------------------------------------------------------------------------------------------
import json as _json

from tests.unit.pipeline.test_capture_chain_and_inspection_classes import LIN, repo_with, run_of, world
from tools.af import inspect_worker as IW


def _echo_runner(bad_views_first_call, still_bad=()):
    calls = {"n": 0}

    def runner(text, dirs):
        calls["n"] += 1
        out = []
        for line in text.splitlines():
            ls = line.strip()
            if " = " in ls and "(sha256 " in ls:
                v = ls.split(" = ")[0]
                h = ls.split("sha256 ")[1].rstrip(")")
                if (calls["n"] == 1 and v in bad_views_first_call) or v in still_bad:
                    h = "0" * 64
                out.append({"view": v, "image_sha256": h, "verdict": "CLEAN", "notes": "seen", "findings": []})
        return _json.dumps({"views": out})
    return runner, calls


def test_a_single_missed_echo_is_re_asked_once_and_the_document_is_valid(tmp_path):
    repo = repo_with(tmp_path, obligations=[{"item": "m", "kind": "appearance", "views": ["mouth", "side"]}])
    csha, imgs, chain, _ = world(tmp_path, views=("mouth", "side"))
    runner, calls = _echo_runner(bad_views_first_call={"side"})
    res = IW.inspect(repo, "p", LIN, csha, "m|appearance", run_of(tmp_path, csha, imgs, chain), imgs, runner=runner)
    assert res["valid"] and calls["n"] == 2
    doc = _json.loads(open(res["document_path"], encoding="utf-8").read())
    assert {v["view"] for v in doc["views"]} == {"mouth", "side"} and all(v["verdict"] == "CLEAN" for v in doc["views"])


def test_a_second_miss_still_refuses_and_everything_missed_is_not_re_asked(tmp_path):
    repo = repo_with(tmp_path, obligations=[{"item": "m", "kind": "appearance", "views": ["mouth", "side"]}])
    csha, imgs, chain, _ = world(tmp_path, views=("mouth", "side"))
    runner, calls = _echo_runner(bad_views_first_call={"side"}, still_bad={"side"})
    res = IW.inspect(repo, "p", LIN, csha, "m|appearance", run_of(tmp_path, csha, imgs, chain), imgs, runner=runner)
    assert not res["valid"] and calls["n"] == 2 and any("did not echo" in p for p in res["problems"])
    runner2, calls2 = _echo_runner(bad_views_first_call={"mouth", "side"})
    res2 = IW.inspect(repo, "p", LIN, csha, "m|appearance", run_of(tmp_path, csha, imgs, chain), imgs, runner=runner2)
    assert not res2["valid"] and calls2["n"] == 1                                              # every view missed: the reply was junk; no re-ask
