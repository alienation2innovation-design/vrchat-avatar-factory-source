"""Regenerate or verify `factory/motion/data/o4_thresholds.json`.

WHY THIS IMPORTS THE DERIVATION RATHER THAN RESTATING IT. The
pre-registered rule, its 0.25 separation fraction, the designated 12/15
degree pool and the named negative controls all live in
`tests/unit/motion/test_o4_calibration.py`, which is where lane
`z22-o4-calibration` registered them. Copying that arithmetic here would
create a second, subtly different implementation of the same idea, which
is how two numbers start disagreeing in two reports. This module is a
COMMAND, not a second derivation: it calls `build_thresholds_document`
and does nothing else to the values.

`--verify` is the reproducibility check a report can cite without running
the whole calibration suite; the suite's own
`test_the_committed_file_is_exactly_what_the_derivation_produces` remains
the enforcing invariant.

Nothing here may flip `gate_eligible`. Only the Lead does that, and this
tool refuses to write a document that claims otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
THRESHOLDS = REPO / "factory" / "motion" / "data" / "o4_thresholds.json"
GEOMETRY = (REPO / "tests" / "fixtures" / "motion" /
            "zyvrax-thumb-pinch-geometry-8.4.0.json")
DERIVATION = (REPO / "tests" / "unit" / "motion" / "test_o4_calibration.py")


def _derivation():
    """Load the registered derivation without importing `tests` as a
    package, which has no `__init__.py`."""
    spec = importlib.util.spec_from_file_location(
        "af_o4_calibration_derivation", DERIVATION)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the derivation at {DERIVATION}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build():
    module = _derivation()
    geometry = json.loads(GEOMETRY.read_bytes())
    document = module.build_thresholds_document(geometry)
    if document.get("gate_eligible") is not False:
        raise ValueError(
            "refusing a threshold document that is not gate_eligible: false; "
            "only the Lead flips that")
    return document


def render(document):
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode(
        "utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="af-o4-thresholds-regen")
    parser.add_argument("--verify", action="store_true",
                        help="compare against the committed file and exit "
                             "1 on any difference, writing nothing")
    parser.add_argument("--out", default=str(THRESHOLDS))
    args = parser.parse_args(argv)

    payload = render(build())
    digest = hashlib.sha256(payload).hexdigest()
    document = json.loads(payload)
    report = {
        "version": document["version"],
        "gate_eligible": document["gate_eligible"],
        "sha256": digest,
        "raw_mm_keys": sorted(k for k in document["raw_mm"]
                              if not k.startswith("_")),
        "step_ratio_max": document["raw_mm"].get("step_ratio_max"),
    }

    if args.verify:
        committed = THRESHOLDS.read_bytes()
        report["committed_sha256"] = hashlib.sha256(committed).hexdigest()
        report["reproduces"] = committed == payload
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["reproduces"] else 1

    Path(args.out).write_bytes(payload)
    report["out"] = Path(args.out).as_posix()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
