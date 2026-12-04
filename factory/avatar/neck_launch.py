"""Launch-gate checks for the neck-shoulders Blender writer (rev 1 order R4).

The torso's `writer_gate.derivation_problems` proves a visible region's derivation with a torso parameter set; this is the neck-shoulders equivalent, checked against files on disk BEFORE any window or
Blender process: the receipt binds the source sha, the extracted region file, the source-bound neck parameter set, and the per-vertex correspondence of the DERIVED (pinned interior) vertices.  Ring and
strip vertices are CONSTRUCTED interface zones (declared, measured, gated by the coverage rows), never counted as derived.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PARAMETERS_REL = "contracts/source/lord-z-neck-shoulders-parameters.json"
TOLERANCE_MM = 0.05                           # the torso's per-vertex correspondence tolerance, unchanged: derived vertices lie ON the source surface
TORSO_PACKAGE_REL = "contracts/components/lord-z/packages/torso-back-pelvis.json"
SCHEMA = "af-neck-shoulders-parameters/1"
DERIVATIONS = ("SOURCE_SURFACE_RETOPOLOGY",)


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
    out = []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"neck parameter set schema is not {SCHEMA}"]
    if doc.get("source_sha256") != expected_source_sha:
        out.append("neck parameter set is not bound to the resolved source")
    p = doc.get("parameters") or {}
    for key in ("upper_girdle_z_m", "shoulder_planes", "head_plane", "ring_offsets_m", "armpit_web_constraint", "allocation", "input_ring_pin"):
        if key not in p:
            out.append(f"neck parameter set lacks {key}")
    pin = p.get("input_ring_pin") or {}
    if not pin.get("candidate_sha256"):
        out.append("neck parameter set carries no input-ring pin (torso candidate sha256)")
    return out


def derivation_problems(launch, file_sha=_sha, read_json=None, expected_source_sha=None) -> list:
    read_json = read_json or (lambda p: json.loads(Path(p).read_text("utf-8")))
    d = launch.get("derivation")
    if not isinstance(d, dict):
        return ["no derivation declared: a visible-region writer must declare SOURCE_SURFACE_RETOPOLOGY with a receipt (Chronicle lord-z seq 47)"]
    p = []
    if d.get("declaration") not in DERIVATIONS:
        p.append(f"neck-shoulders derivation {d.get('declaration')!r} is not one of {list(DERIVATIONS)}")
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
        p.append("receipt does not bind an intact neck parameter set")
    else:
        try:
            p += parameter_set_problems(read_json(sp["path"]), expected_source_sha)
        except Exception as exc:                                                # noqa: BLE001
            p.append(f"neck parameter set refused: {exc}")
    reg = r.get("source_region") or {}
    if not reg.get("path") or file_sha(reg.get("path", "")) != reg.get("sha256"):
        p.append("receipt does not prove the extracted source region (path, hash)")
    c = r.get("correspondence") or {}
    if not c.get("derived_vertices") or c.get("max_mm") is None or c["max_mm"] > TOLERANCE_MM:
        p.append(f"per-vertex correspondence of the derived interior not proven within {TOLERANCE_MM} mm (max {c.get('max_mm')!r}, vertices {c.get('derived_vertices')!r})")
    if not (r.get("constructed_zones") or {}).get("rings"):
        p.append("constructed interface zones (rings, strips) are not declared in the receipt")
    return p


def pin_problems(launch, repo_root) -> list:
    """Amendment A1 at the launch gate: the pin must be the CURRENT torso candidate (package evidence) and its export must still hold the pinned ring."""
    from factory.avatar import neck_region
    pin = launch.get("input_pin")
    root = Path(repo_root)
    try:
        current = json.loads((root / TORSO_PACKAGE_REL).read_text("utf-8"))["candidate"]["sha256"]
    except Exception as exc:                                                    # noqa: BLE001
        return [f"current torso candidate unreadable: {exc}"]
    return neck_region.input_pin_problems(pin, current_candidate_sha256=current, export_path=(pin or {}).get("export_path"), plane_z=(launch.get("input_pin_plane_z")))


# ------------------------------------------------------------------------------------------------------------------------------------------------- the HUMAN_DECISION hold (rev 1 order R3.4)
HOLD_ID = "HOLD-NS-SOURCE-ASYMMETRY"
HOLD_TEXT = "source_asymmetry_12.8mm - symmetrize or accept"
HOLD_DECISIONS = ("SYMMETRIZE", "ACCEPT")


def hold_decision(repo_root):
    """The standing Gary decision that fills the hold, or None.  Only a `decided` event by actor `gary` that carries the hold id, one of the two decisions and his exact quote counts; a superseded one does not."""
    from factory.chronicle.writer import Chronicle
    c = Chronicle(repo_root, "lord-z")
    gone = c.superseded_ids()
    found = None
    for r in c.read():
        if (r.get("event_type") == "decided" and r.get("actor_type") == "gary" and r.get("hold_id") == HOLD_ID and str(r.get("decision", "")).upper() in HOLD_DECISIONS
                and str(r.get("user_quote", "")).strip() and r.get("event_id") not in gone):
            found = r
    return found


def hold_entry(repo_root, measured=None) -> dict:
    d = hold_decision(repo_root)
    return {"id": HOLD_ID, "kind": "HUMAN_DECISION", "text": HOLD_TEXT, "status": "FILLED" if d else "OPEN", "filled_by_event": d.get("event_id") if d else None, "decision": d.get("decision") if d else None,
            "measured": measured, "rule": "filled only by a gary event quoting his words (hold_id, decision SYMMETRIZE|ACCEPT, user_quote, evidence_path); until then neck-shoulders builds stay diagnostic"}


def hold_problems(repo_root, launch) -> list:
    """A production (non-diagnostic) neck-shoulders launch is refused while the source-asymmetry hold is open."""
    if launch.get("diagnostic") is True:
        return []
    if hold_decision(repo_root) is None:
        return [f"HUMAN_DECISION hold {HOLD_ID} is open ({HOLD_TEXT}): a production neck-shoulders build needs Gary's decision, quoted in a gary event; builds stay diagnostic until then"]
    return []
