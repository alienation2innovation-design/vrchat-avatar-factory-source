"""Launch-gate checks for the Part B region writers (generalises neck_launch): the derivation receipt, the region's source-bound parameter set and the input-ring pins, all checked on disk BEFORE any window or
Blender process.  Ring and strip vertices are CONSTRUCTED zones (declared, measured, gated by the coverage rows); the derived interior must lie on the source."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.avatar import region_pins

SCHEMA = "af-region-parameters/1"
TOLERANCE_MM = 0.05
DERIVATIONS = ("SOURCE_SURFACE_RETOPOLOGY",)
REGIONS = ("upper-arms-elbows", "forearms-wrists", "thighs-knees", "lower-legs-ankles-feet", "tail", "head-face-ears")


def parameters_rel(region):
    return f"contracts/source/lord-z-{region}-parameters.json"


def _sha(path):
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parameter_set_problems(doc, expected_source_sha) -> list:
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"region parameter set schema is not {SCHEMA}"]
    out = []
    if doc.get("source_sha256") != expected_source_sha:
        out.append("region parameter set is not bound to the resolved source")
    p = doc.get("parameters") or {}
    for key in ("ring_planes", "ring_offsets_m", "allocation", "input_pins", "landmarks"):
        if key not in p:
            out.append(f"region parameter set lacks {key}")
    if not p.get("input_pins"):
        out.append("region parameter set carries no input-ring pin")
    return out


def derivation_problems(launch, file_sha=_sha, read_json=None, expected_source_sha=None) -> list:
    read_json = read_json or (lambda p: json.loads(Path(p).read_text("utf-8")))
    d = launch.get("derivation")
    if not isinstance(d, dict):
        return ["no derivation declared: a visible-region writer must declare SOURCE_SURFACE_RETOPOLOGY with a receipt (Chronicle lord-z seq 47)"]
    p = []
    if d.get("declaration") not in DERIVATIONS:
        p.append(f"derivation {d.get('declaration')!r} is not one of {list(DERIVATIONS)}")
    try:
        got = file_sha(d.get("receipt_path", ""))
        if got != d.get("receipt_sha256"):
            return p + [f"derivation receipt {d.get('receipt_path')!r} hashes to {got!r}, not the declared {d.get('receipt_sha256')!r}"]
        r = read_json(d["receipt_path"])
    except Exception as exc:                                                    # noqa: BLE001
        return p + [f"derivation receipt unreadable: {exc}"]
    if r.get("declaration") != d.get("declaration"):
        p.append("receipt declaration differs from the launch declaration")
    if (r.get("source") or {}).get("sha256") != expected_source_sha:
        p.append("receipt source sha256 is not the bound Meshy master")
    sp = r.get("source_parameters") or {}
    if not sp.get("path") or file_sha(sp.get("path", "")) != sp.get("sha256"):
        p.append("receipt does not bind an intact region parameter set")
    else:
        try:
            p += parameter_set_problems(read_json(sp["path"]), expected_source_sha)
        except Exception as exc:                                                # noqa: BLE001
            p.append(f"region parameter set refused: {exc}")
    reg = r.get("source_region") or {}
    if not reg.get("path") or file_sha(reg.get("path", "")) != reg.get("sha256"):
        p.append("receipt does not prove the extracted source region (path, hash)")
    c = r.get("correspondence") or {}
    if not c.get("derived_vertices") or c.get("max_mm") is None or c["max_mm"] > TOLERANCE_MM:
        p.append(f"per-vertex correspondence of the derived interior not proven within {TOLERANCE_MM} mm (max {c.get('max_mm')!r}, vertices {c.get('derived_vertices')!r})")
    if not (r.get("constructed_zones") or {}).get("rings"):
        p.append("constructed interface zones (rings, strips) are not declared in the receipt")
    return p


def pin_problems(launch) -> list:
    return region_pins.pin_problems(launch.get("input_pins"))
