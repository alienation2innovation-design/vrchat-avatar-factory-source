# tools/af/preserve_controls.py
"""Measure the Lord Z projection tolerance and record it in spike-crops.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from factory.preserve import controls, formats, partition, spike  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="builds/_preserve/probe/lord-z-full-body")
    ap.add_argument("--crop", default="contracts/preserve/lord-z/torso-crop.json")
    ap.add_argument("--rules", default="contracts/preserve/lord-z/ownership-rules.json")
    ap.add_argument("--params", default="contracts/preserve/lord-z/spike-crops.json")
    args = ap.parse_args(argv)
    arrays, meta = formats.read_package(REPO_ROOT / args.probe)
    crop = json.loads((REPO_ROOT / args.crop).read_text("utf-8"))
    V, F, fc = spike._crop(arrays, np.asarray(crop["face_ids"], dtype=np.int64))
    rules = json.loads((REPO_ROOT / args.rules).read_text("utf-8"))
    part = partition.partition_domains(meta["source_sha256"], V, F, fc, rules)
    rep = controls.projection_round_trip(V, F, part)
    params_path = REPO_ROOT / args.params
    params = json.loads(params_path.read_text("utf-8"))
    params["tolerance_m"] = max(rep["p100_m"], 1e-9)
    params["tolerance_measured_by"] = rep["digest"]
    params.pop("tolerance_provisional", None)
    params_path.write_text(json.dumps(params, indent=1) + "\n", encoding="utf-8", newline="\n")   # the crops tool's layout
    print(json.dumps({"tolerance_m": params["tolerance_m"], "control_digest": rep["digest"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
