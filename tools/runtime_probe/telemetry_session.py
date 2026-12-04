"""One short, gated OSC telemetry session: stand, crouch, stand.  It records the client's own report of the contact-driven corrective parameters (AFC_*) and nothing else, and it VERIFIES RECEPTION FIRST.

    python tools/runtime_probe/telemetry_session.py OUT_DIR [--stand 15 --crouch 15 --stand-again 15] [--wait 60] [--silent]

PREFLIGHT (nothing is recorded until it passes): bind UDP 127.0.0.1:9001; wait up to --wait seconds for OSC packets, then for every required parameter (default AFC_Knee_L/R, AFC_Hip_L/R) to be reported at least
once.  The person is asked to shift their weight (a small knee bend) during this window, because a local-only float is only sent when it changes.  Result in OUT_DIR/preflight.json:
  OSC_NOT_RECEIVED      no packet at all: OSC is not enabled in the client, or another program holds the port (the bind error is recorded)
  PARAMETERS_MISSING    packets arrive but a required parameter never does: OSC works; that parameter is not being reported (which is a finding about the avatar, not a failed test)
  VERIFIED              every required parameter was seen
The session starts only on VERIFIED.  Cues are sounds (the person never has to look at a screen): one low beep = listening; two high beeps = recording started, STAND STILL; one beep at each phase change; three
beeps = finished, quit VRChat.  Missing telemetry establishes nothing about whether the drivers were inactive: the result says exactly which step failed and no recording is made.
Phases and every value are written to OUT_DIR/osc.jsonl and OUT_DIR/session.json (per-phase min/max/mean of each AFC_* value).  It records; it judges nothing.  Standard library only."""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from osc_listen import parse  # noqa: E402

REQUIRED = ("AFC_Knee_L", "AFC_Knee_R", "AFC_Hip_L", "AFC_Hip_R")
PREFIX = "/avatar/parameters/"


def beep(pattern, silent):
    if silent:
        return
    try:
        import winsound
        for freq, ms in pattern:
            winsound.Beep(freq, ms)
    except Exception:
        pass


def bind(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", port))
    s.settimeout(0.25)
    return s


def drain(sock, until, on_message):
    """read packets until the deadline; calls on_message(address, value) for each; returns the number of packets"""
    n = 0
    while time.time() < until:
        try:
            data, _ = sock.recvfrom(65535)
        except socket.timeout:
            continue
        n += 1
        try:
            for addr, val in parse(data):
                on_message(addr, val)
        except Exception:
            pass
    return n


def preflight(sock, required, wait_s, silent=True):
    seen, packets = {}, [0]

    def note(addr, val):
        packets[0] += 1
        if addr.startswith(PREFIX):
            seen.setdefault(addr[len(PREFIX):], val)
    beep([(600, 400)], silent)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        drain(sock, min(deadline, time.time() + 0.5), note)
        if all(r in seen for r in required):
            break
    missing = [r for r in required if r not in seen]
    if packets[0] == 0:
        status, why = "OSC_NOT_RECEIVED", "no OSC packet arrived: OSC is not enabled in the client (Action Menu > Options > OSC > Enabled), or the avatar has not finished loading"
    elif missing:
        status, why = "PARAMETERS_MISSING", "OSC packets arrive but these parameters were never reported: %s (they only send when they change: was the avatar moved?)" % ", ".join(missing)
    else:
        status, why = "VERIFIED", "every required parameter was reported at least once"
    return {"status": status, "why": why, "packets_seen": packets[0], "parameters_seen": sorted(seen), "required": list(required), "missing": missing, "waited_s": round(wait_s if status != "VERIFIED" else wait_s - (deadline - time.time()), 1)}


def run(out, phases, wait_s, port=9001, required=REQUIRED, silent=False):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "af-telemetry-session/1", "required": list(required), "phases_planned": phases}
    try:
        sock = bind(port)
    except OSError as e:
        result["preflight"] = {"status": "OSC_NOT_RECEIVED", "why": "could not bind UDP 127.0.0.1:%d (%s): another program holds the port" % (port, e)}
        (out / "preflight.json").write_text(json.dumps(result["preflight"], indent=1), encoding="utf-8")
        beep([(300, 900)], silent)
        return result
    try:
        pre = preflight(sock, required, wait_s, silent)
        result["preflight"] = pre
        (out / "preflight.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
        if pre["status"] != "VERIFIED":
            beep([(300, 900)], silent)
            result["recorded"] = False
            return result
        beep([(1200, 250), (1200, 250)], silent)
        t0 = time.time()
        stats, rows, marks = {}, [], []
        with open(out / "osc.jsonl", "w", encoding="utf-8") as f:
            for name, seconds in phases:
                marks.append({"phase": name, "t_start": round(time.time() - t0, 3)})
                if len(marks) > 1:
                    beep([(900, 200)], silent)

                def note(addr, val, name=name):
                    t = round(time.time() - t0, 3)
                    f.write(json.dumps({"t": t, "phase": name, "address": addr, "value": val}) + "\n")
                    if addr.startswith(PREFIX) and isinstance(val, (int, float)) and not isinstance(val, bool):
                        st = stats.setdefault(name, {}).setdefault(addr[len(PREFIX):], {"n": 0, "min": None, "max": None, "sum": 0.0})
                        st["n"] += 1; st["sum"] += val
                        st["min"] = val if st["min"] is None else min(st["min"], val); st["max"] = val if st["max"] is None else max(st["max"], val)
                drain(sock, time.time() + seconds, note)
        beep([(1000, 200), (1000, 200), (1000, 200)], silent)
        for ph in stats.values():
            for st in ph.values():
                st["mean"] = round(st["sum"] / st["n"], 4); del st["sum"]
        result.update({"recorded": True, "phases": marks, "per_phase": {k: {a: v for a, v in d.items() if a in required or a.startswith("AFC_")} for k, d in stats.items()}})
        return result
    finally:
        sock.close()
        (out / "session.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--stand", type=float, default=15.0); ap.add_argument("--crouch", type=float, default=15.0); ap.add_argument("--stand-again", type=float, default=15.0)
    ap.add_argument("--wait", type=float, default=60.0); ap.add_argument("--port", type=int, default=9001); ap.add_argument("--silent", action="store_true")
    a = ap.parse_args(argv)
    r = run(a.out, [("stand", a.stand), ("crouch", a.crouch), ("stand_again", a.stand_again)], a.wait, a.port, silent=a.silent)
    print(json.dumps({"preflight": r["preflight"]["status"], "why": r["preflight"]["why"], "recorded": r.get("recorded", False)}, indent=1))
    return 0 if r.get("recorded") else 1


if __name__ == "__main__":
    sys.exit(main())
