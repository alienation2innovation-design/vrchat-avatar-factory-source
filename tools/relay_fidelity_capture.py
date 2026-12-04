"""Source-capture driver for the Relay fidelity measurement (the SOURCE lane; host only, numpy only; no Blender, no Unity).

    python -m tools.relay_fidelity_capture --repo-root <repo> --contract <relay.json> --source <approved model.glb> --interface <interface.glb> \
        --topology <eye-topology.json> --registration <body-point.json> --out-dir <dir inside the repo> --threshold-class source_copy_integrity [--calibration [--no-appearance]]

What it does: take the frozen cameras from the contract, derive the narrow transition masks from the interface's opening data (``factory.qa.face_masks``), render the
approved Meshy source once through ``face_fidelity.capture_source`` (geometry / normal / material layers) and, through a HOOK, the appearance layer
(``factory.qa.face_appearance.capture_appearance``, owned by another worker).  Then it writes ``capture-driver.json`` binding: source sha at start and end (unchanged),
camera-set hash, every mask hash, the mask-definition hash, the capture-manifest hash, the contract / interface / topology / registration hashes and the tool version.

The frozen limits live in the contract's NAMED threshold classes (``threshold_classes``); a real capture names its class (``--threshold-class``), freezes THAT class's three blocks
(thresholds, appearance_thresholds, local_defect_thresholds) by hash and records the class name and hash in the manifest; a missing, unknown or empty class (``optimized_carrier`` is an
empty slot) refuses.

Refusals (nothing is written for a refusal that can be known up front):
  * a DRAFT_UNMEASURED / operational_use REFUSED contract, unless ``--calibration``;
  * a real run whose contract carries no camera definitions or no complete frozen thresholds;
  * the reference is not the contract's approved Meshy source (``face_fidelity`` refuses an interface hash / changed bytes);
  * an unsafe mask (``face_masks.MaskRefused``);
  * an absent / failing appearance module (UNMEASURED) -- the hook never stubs a result.  ``--no-appearance`` is allowed ONLY with ``--calibration`` and is recorded as UNMEASURED.

Calibration captures are labelled: they are written under a ``calibration`` path component, carry ``thresholds_sha256 = null`` (so ``face_fidelity.measure`` refuses
them) and the driver manifest says ``calibration: true``.  A real run refuses an out-dir that has a ``calibration`` component.

The candidate must be expressed in the SOURCE frame (the cameras are source-space).  The interface is registered into the source frame with ``--registration`` for the
mask derivation only; registering a candidate is the producer's / fidelity wrapper's business and is recorded here as a stated precondition, not performed.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from factory.qa import face_fidelity as FF
from factory.qa import face_masks as FM

SCHEMA = "relay-fidelity-capture-driver/1"
TOOL_VERSION = "1"
CAL = "calibration"


def _canon(o) -> str:
    return FF._canon_sha(o)


def appearance_hook(source_path, cameras, masks, out_dir) -> dict:
    """HOOK: the appearance (colour / texture) capture is Worker G's ``factory.qa.face_appearance.capture_appearance(mesh_path, cameras, masks, out_dir) -> manifest``.
    Absent module or missing function raises FidelityRefused (UNMEASURED); nothing is stubbed.  Returns {'manifest': <dict or path-as-str>, 'sha256': <manifest file sha or None>}."""
    try:
        mod = importlib.import_module("factory.qa.face_appearance")
    except ImportError as exc:
        raise FF.FidelityRefused(f"UNMEASURED: the appearance capture module factory.qa.face_appearance is not available ({exc})") from exc
    fn = getattr(mod, "capture_appearance", None)
    if not callable(fn):
        raise FF.FidelityRefused("UNMEASURED: factory.qa.face_appearance has no capture_appearance(mesh_path, cameras, masks, out_dir)")
    res = fn(source_path, cameras, masks, out_dir)
    if isinstance(res, (str, Path)):
        return {"manifest": str(res), "sha256": FF._file_sha(res)}
    if not isinstance(res, dict):
        raise FF.FidelityRefused("UNMEASURED: capture_appearance returned neither a manifest dict nor a manifest path")
    return {"manifest": res, "sha256": _canon(res)}


def _rel(root: Path, p) -> str:
    try:
        return Path(p).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        raise FF.FidelityRefused(f"{p} is not inside the repository root {root}") from None


def run(repo_root, *, contract_path, source_path, interface_path, topology_path, registration_path, out_dir, calibration=False, no_appearance=False, cameras=None,
        threshold_class=None) -> dict:
    root = Path(repo_root)
    out = Path(out_dir)
    parts = [p.lower() for p in out.resolve().parts]
    if calibration:
        out = out if CAL in parts else out / CAL
    else:
        if no_appearance:
            raise FF.FidelityRefused("--no-appearance is allowed only for a labelled --calibration capture")
        if CAL in parts:
            raise FF.FidelityRefused("a real capture may not be written under a 'calibration' path")
    contract_path = Path(contract_path)
    if not calibration:
        try:
            contract = FF.load_contract(contract_path, operational=True)
        except FF.ContractDraftRefused as exc:
            raise FF.FidelityRefused(f"UNMEASURED: {exc}; use --calibration for a labelled, never-satisfying capture") from exc
    else:
        contract = FF.load_contract(contract_path)
    defs = cameras if cameras is not None else (contract.get("cameras") or {}).get("definitions")
    if not isinstance(defs, list) or not defs:
        raise FF.FidelityRefused("the contract carries no camera definitions to capture from")
    if cameras is not None and not calibration:
        raise FF.FidelityRefused("a real capture uses ONLY the contract's frozen camera definitions")
    thresholds, local_thresholds, cls = None, None, None
    if not calibration:
        contract = FF.select_threshold_class(contract, threshold_class)                    # REFUSES a missing / unknown / empty class
        cls = contract["threshold_class"]
        thresholds = contract.get("thresholds")
        if not isinstance(thresholds, dict) or not thresholds.get("matched_view_max"):
            raise FF.FidelityRefused("the operational contract carries no frozen thresholds; thresholds are frozen BEFORE the source capture")
        local_thresholds = contract.get("local_defect_thresholds")
        from factory.qa import face_local_defects as FLD
        bad = FLD.threshold_problems(local_thresholds)
        if bad:
            raise FF.FidelityRefused("; ".join(bad))
    elif threshold_class is not None:
        try:                                                                              # a labelled calibration capture may still read the class's appearance block (mask area guard);
            contract = FF.select_threshold_class(contract, threshold_class)               # a draft with no usable class simply freezes nothing (the capture is never satisfying anyway)
        except FF.FidelityRefused:
            pass
    src = Path(source_path)
    sha_start = FF._file_sha(src)
    want_appearance = not no_appearance
    if want_appearance:
        try:                                                                  # fail BEFORE anything is written when the hook cannot run
            importlib.import_module("factory.qa.face_appearance")
        except ImportError as exc:
            raise FF.FidelityRefused(f"UNMEASURED: the appearance capture module factory.qa.face_appearance is not available ({exc})") from exc
    reg = FM.read_registration(registration_path)
    built = FM.build_masks(interface_path, topology_path, defs, to_source=reg)          # raises MaskRefused for an unsafe mask
    problems = FM.mask_problems(built["masks"], built["definition"], built["protected"]) + FM.continuity_problems(built["masks"], built["continuity"], built["definition"])
    if problems:
        raise FM.MaskRefused("; ".join(problems))
    appearance_thresholds = contract.get("appearance_thresholds") if want_appearance else None
    if want_appearance and not calibration and not isinstance(appearance_thresholds, dict):
        raise FF.FidelityRefused("UNMEASURED: the operational contract carries no frozen appearance_thresholds; they are frozen BEFORE the source capture")
    man_path = FF.capture_source(root, source_path=src, contract_path=contract_path, cameras=defs, out_dir=out, thresholds=thresholds,
                                 transition_masks=built["masks"], material_equivalence=contract.get("material_equivalence"),
                                 continuity={"version": FF.CONTINUITY_VERSION, "definition": built["definition"]["continuity"], **built["continuity"]},
                                 rim_inputs={"topology": {"path": _rel(root, topology_path), "sha256": FF._file_sha(topology_path)}},
                                 appearance_thresholds=appearance_thresholds if isinstance(appearance_thresholds, dict) else None,
                                 local_defect_thresholds=local_thresholds, threshold_class=cls["name"] if cls else None)
    cap = json.loads(man_path.read_text("utf-8"))
    appearance = {"state": "UNMEASURED", "reason": "skipped (--no-appearance, calibration only)"}
    if want_appearance and isinstance(cap.get("appearance"), dict):
        appearance = {"state": "CAPTURED", "sha256": FF._canon_sha(cap["appearance"]), "manifest_section": "appearance"}
    elif want_appearance and calibration:
        appearance = {"state": "UNMEASURED", "reason": "the calibration contract carries no appearance_thresholds"}
    sha_end = FF._file_sha(src)
    if sha_end != sha_start or cap["source"]["sha256_start"] != sha_start:
        raise FF.FidelityRefused("the approved source changed during the capture")
    defn = built["definition"]
    drv = {"schema": SCHEMA, "tool": {"name": "tools.relay_fidelity_capture", "version": TOOL_VERSION}, "calibration": bool(calibration),
           "satisfies_real_receipt": bool(not calibration and cap["frozen"]["thresholds_sha256"]),
           "candidate_frame_precondition": "the candidate must be expressed in the SOURCE frame (cameras are source-space); not performed here",
           "source": {"path": _rel(root, src), "sha256_start": sha_start, "sha256_end": sha_end, "unchanged": True},
           "contract": {"path": _rel(root, contract_path), "sha256": FF._file_sha(contract_path)},
           "interface": {"path": Path(interface_path).name, "sha256": FF._file_sha(interface_path), "role": "topology / control reference only"},
           "topology": {"path": Path(topology_path).name, "sha256": FF._file_sha(topology_path)},
           "registration": {"path": Path(registration_path).name, "sha256": FF._file_sha(registration_path)},
           "camera_set_sha256": cap["frozen"]["camera_set_sha256"], "thresholds_sha256": cap["frozen"]["thresholds_sha256"],
           "local_defect_thresholds_sha256": cap["frozen"]["local_defect_thresholds_sha256"], "threshold_class": cap["frozen"]["threshold_class"],
           "threshold_class_sha256": cap["frozen"]["threshold_class_sha256"],
           "masks": {"definition_sha256": defn["definition_sha256"], "set_sha256": built["sha256"],
                     "per_camera": {n: {"sha256": c["mask_sha256"], "area_fraction": c["area_fraction"], "max_area_fraction": c["max_area_fraction"],
                                        "visible_eyes": c["visible_eyes"]} for n, c in defn["cameras"].items()}},
           "capture_manifest": {"path": _rel(root, man_path), "sha256": FF._file_sha(man_path)}, "appearance": appearance}
    (out / "mask-definition.json").write_text(json.dumps(defn, sort_keys=True, indent=1), encoding="utf-8")
    p = out / "capture-driver.json"
    p.write_text(json.dumps(drv, sort_keys=True, indent=1), encoding="utf-8")
    drv["driver_manifest"] = {"path": _rel(root, p), "sha256": FF._file_sha(p)}
    return drv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Relay fidelity SOURCE-capture driver (cameras -> masks -> capture_source -> appearance hook).")
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--interface", required=True)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--registration", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threshold-class", default=None, help="the contract's NAMED threshold class to freeze (source_copy_integrity | optimized_carrier); required for a real capture")
    ap.add_argument("--calibration", action="store_true")
    ap.add_argument("--no-appearance", action="store_true")
    a = ap.parse_args(argv)
    try:
        drv = run(a.repo_root, contract_path=a.contract, source_path=a.source, interface_path=a.interface, topology_path=a.topology, registration_path=a.registration,
                  out_dir=a.out_dir, calibration=a.calibration, no_appearance=a.no_appearance, threshold_class=a.threshold_class)
    except FF.FidelityRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"driver_manifest": drv["driver_manifest"], "calibration": drv["calibration"], "camera_set_sha256": drv["camera_set_sha256"],
                      "appearance": drv["appearance"]["state"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
