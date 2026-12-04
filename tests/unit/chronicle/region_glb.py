"""Tiny GLB writers for the false-green regressions: only the JSON chunk matters for node inventory and REGION_ONLY markers."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

REGION_MARKER = {"packet_kind": "REGION_ONLY", "authored_sides": ["right"], "result_kind": "FOCUSED_DIAGNOSTIC_PASS",
                 "certifiable": False}

# The exact node inventory of the rejected 9f03d8ed candidate (tests/fixtures/relay/eye_must_fail_9f03d8ed.json).
NODES_9F03D8ED = ["Relay_Body", "Relay_RightEye"]
NODES_COMPLETE = ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"]


def make_glb(path, nodes, *, marker=None, generator="relay_eye_author (test)") -> str:
    """Write a minimal valid GLB (JSON chunk only) with the named nodes; `marker` goes to asset.extras.region_packet. Returns sha256."""
    asset = {"version": "2.0", "generator": generator}
    if marker is not None:
        asset["extras"] = {"region_packet": marker}
    doc = {"asset": asset, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": [{"name": n} for n in nodes]}
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    data = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js)) + struct.pack("<I4s", len(js), b"JSON") + js
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()
