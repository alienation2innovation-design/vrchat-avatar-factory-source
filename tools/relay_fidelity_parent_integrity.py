"""PHASE 5 (Codex ruling on f33ac619): the split proof obligation.  Host only: numpy + scipy + PIL; no Blender, no Unity, no spending, no publishing.

    A. CARRIER_SOURCE_FIDELITY  -- the deterministic carrier preserves the approved Meshy source (unchanged ledger, kept independently failing closed; see PHASE5-DECLARATION.md).
    B. CANDIDATE_PARENT_INTEGRITY -- an authored candidate has not damaged its EXACT parent carrier outside the declared writable region (factory.qa.face_parent_integrity).

This module holds, as DATA and BEFORE any control is measured: the routing of every Phase 4 negative to the mechanism it must be caught by, the positive controls, the writable-region rule and the
authorised-modification recipe.  `run` measures the controls from their cached GLBs (every hash verified against the immutable Phase 4 derivation ledger) and writes the Phase 5 ledger.

    python -m tools.relay_fidelity_parent_integrity run --controls-dir <wb2-out>/calibration/synthetic-control --out-dir <scratch> --ledger <ledger.json>
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.qa import face_carrier_bake as CB  # noqa: E402
from factory.qa import face_parent_integrity as PI  # noqa: E402
from tools import relay_fidelity_calibrate as C  # noqa: E402
from tools import relay_fidelity_featureweighted as FWB  # noqa: E402

TOOL_NAME = "tools.relay_fidelity_parent_integrity"
TOOL_VERSION = "2"
DECLARATION_V2 = "docs/afgen/relay-false-green/phase5/PHASE5-DECLARATION-v2.json"
SUPERSEDES = {"declaration": "docs/afgen/relay-false-green/phase5/PHASE5-DECLARATION.json", "declaration_sha256": "85c7710901d1fb9f5d5ee8983e68c9c823da01441707a28c4c0baae45b9d7e16",
              "run1_ledger": "docs/afgen/relay-false-green/phase5/parent-integrity-ledger-run1-INSTRUMENT-DEFECT.json", "status": "run 1 = INSTRUMENT_DEFECT (arccos(dot)); kept, never joined with schema/2 results"}
CODE_FILES = ("factory/qa/face_parent_integrity.py", "tools/relay_fidelity_parent_integrity.py", "tests/unit/qa/test_parent_integrity.py", "factory/qa/face_carrier_bake.py", "tools/relay_fidelity_calibrate.py",
              "tools/relay_fidelity_featureweighted.py")
PARENT_ID = "FW1_fw_a_52k_seed11"
PHASE4_LEDGER = "docs/afgen/relay-false-green/phase4/derivation-ledger.json"

# ---- the declared writable region (an authorised eye / socket modification): vertices within this fraction of the inter-ocular distance of either eyeball centre
WRITABLE_EYE_RADIUS_D_IO = 0.40
AUTH_DENT_RADIUS_D_IO = 0.25          # the authorised modification: a cos^2 depression this wide ...
AUTH_DENT_DEPTH_MM = 1.0              # ... and this deep, centred on each eyeball, plus a Gaussian blur of this sigma in the writable texels only
AUTH_BLUR_TEXELS = 3.0

# ---- routing: every Phase 4 negative that the paired gate must catch, with the mechanism DECLARED from how the control was built (never from a measurement).
#      required: families of which at least one key must be violated; clean: families that must report nothing (attribution: a failure from an unrelated metric is not coverage).
ROUTES = {
    "N22_dent_small_outside_mask": {"class": "local geometry damage", "required": ["geometry"], "clean": ["texture", "uv_material", "topology"], "role": "routed"},
    "N27_dent_forehead_8mm_2mm": {"class": "local geometry damage", "required": ["geometry"], "clean": ["texture", "uv_material", "topology"], "role": "routed"},
    "N29_dent_mouth_corner_6mm_2mm": {"class": "local geometry damage", "required": ["geometry"], "clean": ["texture", "uv_material", "topology"], "role": "routed"},
    "N23_texture_blur_cheek_patch": {"class": "local texture damage", "required": ["texture"], "clean": ["geometry", "normals", "uv_material", "topology"], "role": "routed"},
    "N34_texture_noise_cheek_patch": {"class": "local texture damage", "required": ["texture"], "clean": ["geometry", "normals", "uv_material", "topology"], "role": "routed"},
    "N31_normals_flipped_cheek_10mm": {"class": "connected flipped normals", "required": ["normals"], "clean": ["geometry", "texture", "uv_material", "topology"], "role": "routed"},
    "N26_dent_cheek_low_10mm_3mm": {"class": "local geometry damage", "required": ["geometry"], "clean": ["texture", "uv_material", "topology"], "role": "regression"},
    "N28_dent_jaw_12mm_4mm": {"class": "local geometry damage", "required": ["geometry"], "clean": ["texture", "uv_material", "topology"], "role": "regression"},
    "N30_dent_cheek_16mm_5mm": {"class": "local geometry damage", "required": ["geometry"], "clean": ["texture", "uv_material", "topology"], "role": "regression"},
    "N33_eye_sides_swapped": {"class": "local texture damage (eye atlas content swapped)", "required": ["texture"], "clean": ["geometry", "normals", "uv_material", "topology"], "role": "regression"},
}
# controls measured and REPORTED but with no coverage claim (their mechanism is a carrier / source-fidelity or bake property, owned by obligation A)
REPORT_ONLY_PREFIXES = ("N03", "N04", "N05", "N06", "N07", "N08", "N09", "N10", "N11", "N12", "N13", "N14", "N15", "N16", "N17", "N18", "N19", "N24", "N25", "N32", "S1_", "S2_", "S3_", "S4_", "FW2", "N01")

POSITIVES = {
    "P1_unchanged_parent": "the parent carrier file itself, byte for byte, with an EMPTY writable mask",
    "P2_deterministic_export_round_trip": "the parent decoded, every texture re-encoded as PNG and the carrier re-emitted through the factory GLB writer, with an EMPTY writable mask",
    "P3_authorised_region_modification": "a declared eye-region modification (cos^2 depression + texel blur confined to the writable texels) with the declared writable mask; the exterior is untouched",
}
VALIDATION_NEGATIVES = {
    "X1_authorised_modification_without_its_mask": "the P3 candidate judged with an EMPTY writable mask: the same bytes must now FAIL (the mask, not blindness, is what lets P3 pass)",
    "X2_one_vertex_outside_the_mask": "the P3 candidate plus ONE exterior vertex of the mask boundary displaced 1.0 mm: must FAIL under the declared mask",
}


def code_hashes() -> dict:
    return {f: hashlib.sha256((REPO / f).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest() for f in CODE_FILES}      # line-ending independent


def declaration() -> dict:
    d = {"schema": "relay-phase5-declaration/2", "metric_version": PI.METRIC_VERSION, "supersedes": SUPERSEDES, "code_sha256": code_hashes(), "tool": f"{TOOL_NAME}/{TOOL_VERSION}", "parent_id": PARENT_ID, "gate": PI.declaration(), "routes": ROUTES, "report_only_prefixes": list(REPORT_ONLY_PREFIXES),
         "positives": POSITIVES, "validation_negatives": VALIDATION_NEGATIVES,
         "writable_region": {"rule": "vertices within WRITABLE_EYE_RADIUS_D_IO x d_io of either eyeball centre (d_io and eye centres from the frozen face geometry)", "radius_d_io": WRITABLE_EYE_RADIUS_D_IO},
         "authorised_modification": {"dent_radius_d_io": AUTH_DENT_RADIUS_D_IO, "dent_depth_mm": AUTH_DENT_DEPTH_MM, "blur_texels": AUTH_BLUR_TEXELS, "scope": "inside the writable mask / writable texels only"},
         "coverage_rule": "a routed negative is COVERED only when at least one key of each required family is violated AND every key of every clean family is within its declared limit; any other outcome is recorded as NOT COVERED, never reinterpreted",
         "thresholds": "declared from numeric-format mechanisms (float32, 8-bit lossless PNG, exact integers) in factory.qa.face_parent_integrity.LIMITS; none chosen after measurement"}
    d["declaration_sha256"] = PI.canon({k: v for k, v in d.items() if k != "declaration_sha256"})
    return d


# ================================================================== GLB <-> Carrier
def slot_image_index(m) -> dict:
    out = {}
    for mi, mat in enumerate(m.materials):
        for slot in PI.SLOTS:
            info = (mat.get("pbrMetallicRoughness") or {}).get(slot) or mat.get(slot)
            if info and "index" in info:
                out[(mi, slot)] = int(m.textures[info["index"]]["source"])
    return out


def load_carrier(path):
    """(PI.Carrier, C.Model) from a GLB; textures decoded to uint8 arrays."""
    m = C.Model.load(path)
    idx = slot_image_index(m)
    tex = {}
    for key, ii in idx.items():
        tex[key] = np.array(Image.open(io.BytesIO(m.images[ii])))
    return PI.Carrier(m.P, m.Nn, m.U, m.F, m.FM, m.materials, tex), m


def emit_carrier(model, carrier, path, *, reencode=True):
    """Write `carrier` through the factory GLB writer on top of `model`'s tables.  reencode=True re-encodes every texture as PNG (the path a real candidate writer takes)."""
    m = model.clone()
    m.P, m.Nn, m.U, m.F, m.FM = carrier.P.copy(), carrier.N.copy(), carrier.UV.copy(), carrier.F.copy(), carrier.FM.copy()
    if reencode:
        for key, ii in slot_image_index(m).items():
            m.images[ii] = CB.encode_png(carrier.tex[key])
    return m.emit(path)


def writable_mask(parent: PI.Carrier, geo) -> np.ndarray:
    r = WRITABLE_EYE_RADIUS_D_IO * geo["d_io"]
    P = parent.P.astype(np.float64)
    return np.min([np.linalg.norm(P - np.asarray(geo["eyes"][s], float), axis=1) for s in ("left", "right")], axis=0) < r


def authorised_modification(parent: PI.Carrier, geo, writable) -> PI.Carrier:
    c = parent.clone()
    P0 = parent.P.astype(np.float64)
    R = AUTH_DENT_RADIUS_D_IO * geo["d_io"]
    w = np.zeros(len(P0))
    for s in ("left", "right"):
        r = np.linalg.norm(P0 - np.asarray(geo["eyes"][s], float), axis=1)
        w = np.maximum(w, np.where(r < R, np.cos(np.pi * r / (2 * R)) ** 2, 0.0))
    assert not (w > 0)[~writable].any(), "the authorised dent must lie inside the writable mask"
    c.P = (P0 - parent.N.astype(np.float64) * (w * AUTH_DENT_DEPTH_MM * 1e-3)[:, None]).astype(np.float32)
    wf = PI._writable_faces(parent.F, writable)
    for key, a in parent.tex.items():
        wt = PI.writable_texels(parent, key[0], a.shape[0], wf)
        blurred = np.array(Image.fromarray(a).filter(ImageFilter.GaussianBlur(AUTH_BLUR_TEXELS)))
        c.tex[key] = np.where(wt[..., None] if a.ndim == 3 else wt, blurred, a).astype(np.uint8)
    return c


def _sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def judge(route, keys) -> dict:
    v = PI.violated(keys)
    fam = {f: [k for k in ks if k in v] for f, ks in PI.FAMILIES.items()}
    out = {"violated": v, "violated_by_family": {f: x for f, x in fam.items() if x}}
    if not route:
        return out
    req_ok = all(fam[f] for f in route["required"])
    clean_ok = all(not fam[f] for f in route["clean"])
    out.update({"required_families": route["required"], "clean_families": route["clean"], "required_met": req_ok, "clean_met": clean_ok, "covered": bool(req_ok and clean_ok),
                "unrelated_violations": sorted(k for f, ks in fam.items() if f not in route["required"] for k in ks)})
    return out


def run(controls_dir, out_dir, ledger_path, source_sha256) -> dict:
    t0 = time.time()
    committed = json.loads((REPO / DECLARATION_V2).read_text("utf-8"))
    live = declaration()
    if committed["declaration_sha256"] != live["declaration_sha256"]:
        raise SystemExit("REFUSED: the code or declaration differs from the committed PHASE5-DECLARATION-v2.json (regenerate and commit the declaration BEFORE running)")
    p4 = json.loads((REPO / PHASE4_LEDGER).read_text("utf-8"))
    rows = {c["id"]: c for c in p4["controls"] if c.get("glb_sha256")}
    geo = FWB.load_geometry(REPO)
    controls_dir, out_dir = Path(controls_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def path_of(cid):
        p = controls_dir / cid / "carrier.glb"
        if _sha_file(p) != rows[cid]["glb_sha256"]:
            raise SystemExit(f"REFUSED: {cid} does not match the immutable Phase 4 ledger sha256")
        return p
    ppath = path_of(PARENT_ID)
    parent_sha = rows[PARENT_ID]["glb_sha256"]
    parent, pmodel = load_carrier(ppath)
    empty = np.zeros(len(parent.P), bool)
    wmask = writable_mask(parent, geo)
    results = []

    def record(cid, role, cand_path, cand, mask, route, note=None):
        csha = _sha_file(cand_path)
        bind = PI.bind(parent, parent_path=str(ppath), parent_file_sha256=parent_sha, source_sha256=source_sha256, writable=mask, candidate_file_sha256=csha)
        probs = PI.binding_problems(bind, parent, parent_file_sha256=parent_sha, source_sha256=source_sha256, writable=mask)
        r = PI.compare(parent, cand, mask)
        row = {"id": cid, "role": role, "candidate_sha256": csha, "binding": bind, "binding_problems": probs, "keys": {k: (None if v == float("inf") else v) for k, v in r["keys"].items()},
               "unmeasured": r["unmeasured"], **PI.verdict(r), **judge(route, r["keys"]), "note": note, "elapsed_s": round(time.time() - t0, 1)}
        results.append(row)
        print(f"{cid:42s} {role:12s} {row['verdict']}  violated={row['violated'][:6]}" + (f" covered={row.get('covered')}" if route else ""), flush=True)
        return row
    # ---- positives
    record("P1_unchanged_parent", "positive", ppath, parent, empty, None)
    rt = out_dir / "P2_round_trip.glb"
    emit_carrier(pmodel, parent, rt, reencode=True)
    rtc, _ = load_carrier(rt)
    record("P2_deterministic_export_round_trip", "positive", rt, rtc, empty, None)
    rt2 = out_dir / "P2_round_trip_again.glb"
    emit_carrier(pmodel, parent, rt2, reencode=True)
    results[-1]["round_trip_bytes_reproducible"] = _sha_file(rt) == _sha_file(rt2)
    am = authorised_modification(parent, geo, wmask)
    ap = out_dir / "P3_authorised.glb"
    emit_carrier(pmodel, am, ap, reencode=True)
    amc, _ = load_carrier(ap)
    record("P3_authorised_region_modification", "positive", ap, amc, wmask, None, note={"writable_vertices": int(wmask.sum()), "writable_mask_sha256": PI.mask_sha(wmask)})
    # ---- validation negatives built from the P3 candidate
    record("X1_authorised_modification_without_its_mask", "validation", ap, amc, empty, None)
    ext_boundary = np.nonzero(~wmask & np.isin(np.arange(len(parent.P)), np.unique(parent.F[PI._writable_faces(parent.F, wmask)])))[0]
    x2 = amc.clone()
    x2.P[ext_boundary[0], 2] += np.float32(1.0e-3)
    xp = out_dir / "X2_one_vertex.glb"
    emit_carrier(pmodel, x2, xp, reencode=True)
    x2c, _ = load_carrier(xp)
    record("X2_one_vertex_outside_the_mask", "validation", xp, x2c, wmask, None, note={"vertex": int(ext_boundary[0])})
    # ---- Phase 4 controls against their exact parent
    for cid in sorted(rows):
        if cid == PARENT_ID or cid.startswith(("FW3", "FW4")):
            continue
        route = ROUTES.get(cid)
        if route is None and not cid.startswith(REPORT_ONLY_PREFIXES):
            continue
        p = path_of(cid)
        cand, _ = load_carrier(p)
        record(cid, route["role"] if route else "report_only", p, cand, empty, route)
    gate = {
        "positives_pass": all(r["verdict"] == "PASS" for r in results if r["role"] == "positive"),
        "validation_negatives_fail": all(r["verdict"] == "FAIL" for r in results if r["role"] == "validation"),
        "routed_all_covered": all(r.get("covered") for r in results if r["role"] in ("routed", "regression")),
        "uncovered": [r["id"] for r in results if r["role"] in ("routed", "regression") and not r.get("covered")],
        "binding_problems": {r["id"]: r["binding_problems"] for r in results if r["binding_problems"]},
        "separable": None}
    pos_max = {k: max((r["keys"][k] or 0) for r in results if r["role"] == "positive") for k in PI.LIMITS}
    neg = [r for r in results if r["role"] in ("routed", "regression") and r["keys"]]
    gate["separable"] = {k: {"worst_positive": pos_max[k], "limit": PI.LIMITS[k], "best_violating_negative": min([(r["keys"][k] if r["keys"][k] is not None else float("inf")) for r in neg if k in r["violated"]], default=None)} for k in PI.LIMITS}
    ledger = {"schema": "relay-phase5-parent-integrity-ledger/2", "metric_version": PI.METRIC_VERSION, "code_sha256": live["code_sha256"], "tool": f"{TOOL_NAME}/{TOOL_VERSION}", "declaration_sha256": declaration()["declaration_sha256"], "parent": {"id": PARENT_ID, "sha256": parent_sha},
              "source_sha256": source_sha256, "phase4_ledger_sha256": p4["ledger_sha256"], "writable_mask_sha256": PI.mask_sha(wmask), "gate": gate, "results": results,
              "status": "PROPOSED_NOT_FROZEN", "elapsed_s": round(time.time() - t0, 1)}
    ledger["ledger_sha256"] = PI.canon({k: v for k, v in ledger.items() if k not in ("elapsed_s",)})
    Path(ledger_path).write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return ledger


def compat_problems(a: dict, b: dict) -> list:
    """Why two Phase 5 ledgers must not be joined (empty = joinable).  Old (schema/1, arccos) and corrected results can never be combined."""
    p = []
    for k in ("schema", "metric_version", "declaration_sha256"):
        if a.get(k) != b.get(k):
            p.append(f"{k} differs: {a.get(k)!r} != {b.get(k)!r}")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--controls-dir", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--ledger", required=True)
    r.add_argument("--source-sha256", default="6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140")
    sub.add_parser("declaration")
    a = ap.parse_args(argv)
    if a.cmd == "declaration":
        print(json.dumps(declaration(), indent=1, sort_keys=True))
        return 0
    led = run(a.controls_dir, a.out_dir, a.ledger, a.source_sha256)
    g = led["gate"]
    print(json.dumps({k: g[k] for k in ("positives_pass", "validation_negatives_fail", "routed_all_covered", "uncovered")}, indent=1))
    return 0 if (g["positives_pass"] and g["validation_negatives_fail"] and g["routed_all_covered"]) else 1


if __name__ == "__main__":
    sys.exit(main())
