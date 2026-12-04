import json
import time

import numpy as np
import pytest

from factory.iterate import cache as C
from factory.iterate.profile import SCHEMA, StageProfile


def test_profile_phases_cache_and_schema(tmp_path):
    p = StageProfile("relay", "eye-author", "FAST")
    with p.phase("source_load"):
        time.sleep(0.01)
    with p.phase("gates.global_deformation"):
        pass
    with p.phase("gates.global_deformation"):
        pass
    p.cache("interface", hit=False, reason="changed: frozen_sha256")
    path = p.write(tmp_path)
    d = json.loads(path.read_text())
    assert d["schema"] == SCHEMA == "af-stage-profile/1"
    assert d["phases"]["gates.global_deformation"]["calls"] == 2
    assert d["phases"]["source_load"]["seconds"] >= 0.01
    assert d["cache"][0]["reason"].startswith("changed")
    assert d["total_seconds"] >= d["gates_seconds"]


def test_profile_overhead_is_negligible():
    p = StageProfile("a", "b")
    t = time.perf_counter()
    for _ in range(20000):
        with p.phase("x"):
            pass
    assert (time.perf_counter() - t) / 20000 < 50e-6


def test_key_ignores_nothing_but_content_and_rejects_time():
    a = {"src": "a" * 64, "frozen": "b" * 64}
    assert C.key_for(a) == C.key_for(dict(reversed(list(a.items()))))
    assert C.key_for(a) != C.key_for({**a, "frozen": "c" * 64})
    for bad in ({"mtime": 1.0}, {"x": {"created_utc": "now"}}, {"timestamp": 1}, {"o": object()}):
        with pytest.raises(C.CacheKeyError):
            C.key_for(bad)


def test_roundtrip_miss_reasons_and_invalidate(tmp_path):
    c = C.Cache(tmp_path)
    d1 = {"src": "1" * 64, "frozen": "a" * 64}
    v, i = c.get("iface", "eye.left", d1)
    assert v is None and not i.hit and "no previous entry" in i.reason
    c.put("iface", "eye.left", d1, {"arr": np.arange(5)})
    v, i = c.get("iface", "eye.left", d1)
    assert i.hit and v["arr"].tolist() == [0, 1, 2, 3, 4]
    d2 = {"src": "1" * 64, "frozen": "b" * 64}
    v, i = c.get("iface", "eye.left", d2)
    assert not i.hit and i.reason == "changed: frozen"
    c.put("iface", "obj", d1, {"python": [1, 2]})
    assert c.get("iface", "obj", d1)[0] == {"python": [1, 2]}
    assert c.invalidate("iface", slot="eye.left") >= 2
    assert not c.get("iface", "eye.left", d1)[1].hit


def test_corruption_is_a_miss_not_a_stale_hit(tmp_path):
    c = C.Cache(tmp_path)
    d = {"src": "1" * 64}
    c.put("n", "s", d, {"k": 1})
    binp = next((tmp_path / C.CACHE_DIR / "n").glob("*.bin"))
    binp.write_bytes(binp.read_bytes()[:-3] + b"xyz")
    v, i = c.get("n", "s", d)
    assert v is None and not i.hit and "corrupt" in i.reason
    assert not binp.exists()


def test_get_or_build_records_in_profile(tmp_path):
    c = C.Cache(tmp_path)
    p = StageProfile("a", "b")
    calls = []
    for _ in range(2):
        c.get_or_build("n", "s", {"h": "1" * 64}, lambda: calls.append(1) or {"v": 1}, prof=p, name="thing")
    assert len(calls) == 1 and [x["hit"] for x in p.to_dict()["cache"]] == [False, True]
