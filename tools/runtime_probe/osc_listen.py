"""Record the VRChat client's OSC avatar-parameter output (UDP 127.0.0.1:9001) to JSON lines: the REAL runtime values of Viseme, Voice, the contact-driven corrective
parameters (AFC_*) and anything else the avatar declares.  Needs OSC enabled in the client (Action Menu > Options > OSC > Enabled).  Standard library only.

    python tools/runtime_probe/osc_listen.py out.jsonl --seconds 120 [--port 9001]
Each line: {"t": seconds since start, "address": "/avatar/parameters/AFC_Knee_L", "value": 0.37}.  A summary (count, min, max, last per address) is printed at the end.
This records what the client reports; it judges nothing."""
import argparse
import json
import socket
import struct
import time


def parse(data):
    """OSC packet -> list of (address, value); bundles are flattened."""
    out = []
    if data.startswith(b"#bundle"):
        pos = 16
        while pos + 4 <= len(data):
            n = struct.unpack(">i", data[pos:pos + 4])[0]
            out += parse(data[pos + 4:pos + 4 + n])
            pos += 4 + n
        return out
    end = data.index(b"\0")
    addr = data[:end].decode()
    pos = (end + 4) & ~3
    tags_end = data.index(b"\0", pos)
    tags = data[pos + 1:tags_end].decode()
    pos = (tags_end + 4) & ~3
    for t in tags:
        if t == "f":
            out.append((addr, struct.unpack(">f", data[pos:pos + 4])[0])); pos += 4
        elif t == "i":
            out.append((addr, struct.unpack(">i", data[pos:pos + 4])[0])); pos += 4
        elif t in "TF":
            out.append((addr, t == "T"))
        elif t == "s":
            e = data.index(b"\0", pos); out.append((addr, data[pos:e].decode())); pos = (e + 4) & ~3
    return out


def parse_messages(data):
    """OSC packet -> list of (address, type tags, [arguments]) with each message kept WHOLE (parse() flattens a multi-argument message into separate values, which
    loses which floats belong together).  Bundles are flattened.  An argument type this reader does not know stops that message: it is returned with the tags as sent
    and only the arguments read so far, never padded."""
    out = []
    if data.startswith(b"#bundle"):
        pos = 16
        while pos + 4 <= len(data):
            n = struct.unpack(">i", data[pos:pos + 4])[0]
            out += parse_messages(data[pos + 4:pos + 4 + n])
            pos += 4 + n
        return out
    end = data.index(b"\0")
    addr = data[:end].decode()
    pos = (end + 4) & ~3
    tags_end = data.index(b"\0", pos)
    tags = data[pos + 1:tags_end].decode()
    pos = (tags_end + 4) & ~3
    args = []
    for t in tags:
        if t == "f":
            args.append(struct.unpack(">f", data[pos:pos + 4])[0]); pos += 4
        elif t == "i":
            args.append(struct.unpack(">i", data[pos:pos + 4])[0]); pos += 4
        elif t in "TF":
            args.append(t == "T")
        elif t == "s":
            e = data.index(b"\0", pos); args.append(data[pos:e].decode()); pos = (e + 4) & ~3
        else:
            break
    out.append((addr, tags, args))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--seconds", type=float, default=120.0); ap.add_argument("--port", type=int, default=9001)
    a = ap.parse_args()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", a.port)); s.settimeout(0.5)
    t0 = time.time(); stats = {}
    with open(a.out, "w", encoding="utf-8") as f:
        while time.time() - t0 < a.seconds:
            try:
                data, _ = s.recvfrom(65535)
            except socket.timeout:
                continue
            t = round(time.time() - t0, 3)
            try:
                for addr, val in parse(data):
                    f.write(json.dumps({"t": t, "address": addr, "value": val}) + "\n")
                    st = stats.setdefault(addr, {"n": 0, "min": None, "max": None, "last": None})
                    st["n"] += 1; st["last"] = val
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        st["min"] = val if st["min"] is None else min(st["min"], val); st["max"] = val if st["max"] is None else max(st["max"], val)
            except Exception as e:                                        # a malformed packet is recorded, not fatal
                f.write(json.dumps({"t": t, "error": repr(e)}) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
