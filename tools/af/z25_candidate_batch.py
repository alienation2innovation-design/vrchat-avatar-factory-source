"""Build an explicit evaluated-probe batch from the attested z25 pose."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

from factory.motion import probeconfig

PLAN_SCHEMA = "af-z25-refinement-fractions/1"
POSE_KEYS = (
    "cmc_axis_palm", "cmc_deg", "mcp_axis_palm", "mcp_deg",
    "ip_axis_palm", "ip_deg",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def make_batch(legacy, plan, *, source_config_sha256):
    """Retain the two measured poses and attach independent fractions."""
    if not _SHA256_RE.fullmatch(str(source_config_sha256 or "")):
        raise ValueError("source_config_sha256 must be a full SHA-256")
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError(f"plan schema must be {PLAN_SCHEMA}")
    sides = plan.get("sides")
    if not isinstance(sides, dict):
        raise ValueError("plan sides are required")

    output_sides = {}
    for side in probeconfig.SIDES:
        if side not in legacy:
            raise ValueError(f"legacy config is missing {side}")
        if side not in sides:
            raise ValueError(f"refinement plan is missing {side}")
        pose = {key: copy.deepcopy(legacy[side].get(key))
                for key in POSE_KEYS}
        output_sides[side] = {"candidates": [{
            "id": f"{side.lower()}-current",
            "pose": pose,
            "fractions": copy.deepcopy(sides[side]),
        }]}

    document = {
        "schema": probeconfig.BATCH_SCHEMA,
        "provenance": {
            "source_config_sha256": source_config_sha256,
            "refinement_plan_schema": PLAN_SCHEMA,
            "bilateral_derivation": "INDEPENDENT",
            "why": ("Left and Right keep their own selected pose and "
                    "their own explicit sample fractions; neither is "
                    "component-mirrored from the other."),
        },
        "refinement": copy.deepcopy(plan),
        "finger_table": copy.deepcopy(legacy.get("finger_table")),
        "sides": output_sides,
    }
    probeconfig.normalise(document)
    return document


def write_new(path, document):
    """Write once; probe inputs are evidence and are never overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="z25-candidate-batch")
    parser.add_argument("--legacy-config", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    legacy_path = Path(args.legacy_config)
    legacy_bytes = legacy_path.read_bytes()
    legacy = json.loads(legacy_bytes)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    document = make_batch(
        legacy, plan,
        source_config_sha256=hashlib.sha256(legacy_bytes).hexdigest())
    output = write_new(args.out, document)
    print(json.dumps({
        "schema": probeconfig.BATCH_SCHEMA,
        "out": output.as_posix(),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
