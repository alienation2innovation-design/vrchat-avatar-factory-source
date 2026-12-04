"""Importable child-side units for the bounded-execution tests (run in a separate interpreter by tools.relay_fidelity_guard.run_bounded).  Not a test module."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def ok(args, ck):
    ck("started", {"n": 1})
    ck("computed", {"n": 2})
    return {"echo": args, "pid": os.getpid()}


def slow_ok(args, ck):
    ck("begin")
    time.sleep(args["s"])
    ck("end")
    return {"slept": args["s"]}


def hang(args, ck):
    ck("before_hang", {"note": "completed phase"})
    while True:
        time.sleep(0.2)


def hang_ignoring_term(args, ck):
    for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    ck("before_hang")
    x = 0
    while True:                      # a busy loop that never returns to the interpreter's signal checks in a useful way
        x += 1
        if x % 5_000_000 == 0:
            time.sleep(0.01)


def hang_with_grandchild(args, ck):
    gc = subprocess.Popen([sys.executable, "-c", "import time\nwhile True: time.sleep(0.2)"])
    Path(args["pidfile"]).write_text(json.dumps({"grandchild": gc.pid}), encoding="utf-8")
    ck("grandchild_started", {"pid": gc.pid})
    while True:
        time.sleep(0.2)


def boom(args, ck):
    ck("started")
    raise ValueError("deliberate failure")


def die(args, ck):
    ck("started")
    os._exit(7)


def fake_build(args, ck):
    """Stand-in for tools.relay_fidelity_carrier_control.unit_build (same result schema)."""
    ck("surface_loaded")
    Path(args["glb_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(args["glb_path"]).write_bytes(b"glb:" + args["cid"].encode())
    if args["cid"] in os.environ.get("RELAY_TEST_HANG_BUILD", "").split(","):
        while True:
            time.sleep(0.2)
    ck("emitted")
    return {"glb_sha256": "a" * 64, "density": {}, "construction_method": "stub", "note": "", "evidence": {}, "refused": None}


def fake_measure(args, ck):
    ck("loaded")
    agg = {"depth_p95_norm": 0.0, "normal_p99_deg": 0.0, "albedo_err_p95": 0.0}
    return {"geometry": {}, "appearance": {}, "local_defects": {}, "agg": agg, "local_agg": {}, "channels": {}, "_timings": {}}


def fake_source(args, ck):
    import pickle
    import types
    ctx = types.SimpleNamespace(equivalence={}, cams={"c": 1}, source_sha="s" * 64, eye_views=[])
    ck("context_ready")
    with open(args["src_pickle"], "wb") as f:
        pickle.dump(types.SimpleNamespace(ctx=ctx, geo_s=1, app_s=1), f)
    return {"built": {"definition": {"definition_sha256": "d"}, "sha256": "m"}, "prop": {}, "geo_s": 1, "app_s": 1}
