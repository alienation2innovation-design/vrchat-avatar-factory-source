"""tools/runtime_probe/telemetry_session.py: reception is verified before anything is recorded, and a failed step says exactly which step failed (missing telemetry is not evidence that the drivers were inactive)."""
import json
import socket
import struct
import threading
import time

from tools.runtime_probe import telemetry_session as T


def _osc(addr, value):
    def pad(b):
        return b + b"\0" * (4 - len(b) % 4)
    return pad(addr.encode()) + pad(b",f") + struct.pack(">f", value)


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


def _sender(port, messages, period=0.05, stop_after=3.0):
    stop = threading.Event()

    def go():
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        t0 = time.time(); i = 0
        while not stop.is_set() and time.time() - t0 < stop_after:
            for addr, val in messages:
                s.sendto(_osc(addr, val + (i % 3) * 0.01), ("127.0.0.1", port))
            i += 1; time.sleep(period)
    th = threading.Thread(target=go, daemon=True); th.start()
    return stop, th


AFC = [("/avatar/parameters/" + n, 0.24) for n in T.REQUIRED]


def test_no_packets_means_no_recording_and_says_osc_not_received(tmp_path):
    port = _free_port()
    r = T.run(tmp_path, [("stand", 0.3)], 0.6, port=port, silent=True)
    assert r["preflight"]["status"] == "OSC_NOT_RECEIVED" and r.get("recorded") is False
    assert not (tmp_path / "osc.jsonl").exists() and "not enabled" in r["preflight"]["why"]


def test_packets_without_the_required_parameters_are_named_not_called_inactive(tmp_path):
    port = _free_port()
    stop, th = _sender(port, [("/avatar/parameters/Viseme", 3.0), ("/avatar/parameters/AFC_Knee_L", 0.24)])
    r = T.run(tmp_path, [("stand", 0.3)], 0.8, port=port, silent=True)
    stop.set(); th.join()
    assert r["preflight"]["status"] == "PARAMETERS_MISSING" and r.get("recorded") is False
    assert set(r["preflight"]["missing"]) == {"AFC_Knee_R", "AFC_Hip_L", "AFC_Hip_R"} and "never reported" in r["preflight"]["why"]
    assert not (tmp_path / "osc.jsonl").exists()


def test_verified_reception_then_the_phases_are_recorded_with_per_phase_stats(tmp_path):
    port = _free_port()
    stop, th = _sender(port, AFC, stop_after=4.0)
    r = T.run(tmp_path, [("stand", 0.5), ("crouch", 0.5), ("stand_again", 0.5)], 2.0, port=port, silent=True)
    stop.set(); th.join()
    assert r["preflight"]["status"] == "VERIFIED" and r["recorded"] is True
    assert [m["phase"] for m in r["phases"]] == ["stand", "crouch", "stand_again"]
    assert set(r["per_phase"]["stand"]) == set(T.REQUIRED) and r["per_phase"]["stand"]["AFC_Knee_L"]["n"] > 0
    rows = [json.loads(x) for x in (tmp_path / "osc.jsonl").read_text().splitlines()]
    assert {x["phase"] for x in rows} == {"stand", "crouch", "stand_again"}
    assert json.loads((tmp_path / "session.json").read_text())["recorded"] is True


def test_a_busy_port_is_reported_as_such(tmp_path):
    holder = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); holder.bind(("127.0.0.1", 0)); port = holder.getsockname()[1]
    try:
        r = T.run(tmp_path, [("stand", 0.1)], 0.2, port=port, silent=True)
    finally:
        holder.close()
    assert r["preflight"]["status"] == "OSC_NOT_RECEIVED" and "holds the port" in r["preflight"]["why"]
