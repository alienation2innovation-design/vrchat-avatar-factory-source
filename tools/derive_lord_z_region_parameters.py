"""Derive measurement-only Lord Z region contracts from resolved authority."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from factory import source_authority
from factory.avatar import c5_torso
from factory.avatar import derivation_contract as DC
from factory.avatar import region_detectors as R


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "contracts/source/lord-z/regions"
SOURCE_SCHEMA = "af-torso-source-parameters/1"
NEIGHBOUR_OWNER = {
    "neck-shoulders": "torso-back-pelvis", "head": "neck-shoulders",
    "arms": "neck-shoulders", "hands": "arms", "legs": "torso-back-pelvis",
    "feet": "legs", "tail": "torso-back-pelvis", "garments": "torso-back-pelvis",
}


def _leaf(value, source, origin, method, units=None):
    row = {"value": value, "source_sha256": source, "origin": origin,
           "method": method}
    if units:
        row["units"] = units
    return row


def _contract(region, measured, source, registration, owner_measurement):
    bounds = measured["extraction_bounds_m"]
    low, high = np.asarray(bounds[0]), np.asarray(bounds[1])
    centre = measured["centre_m"]
    relief = measured.get("relief_bounds_m", bounds)
    owner = NEIGHBOUR_OWNER[region]
    shared = owner_measurement.get("shared_interface", {
        "bounds_m": bounds, "vertex_count": 0,
        "vertex_ids_sha256": measured.get("all_component_receipt_sha256")})
    parameters = {
        "registration": _leaf(registration, source, "approved source registration",
                              "replay resolved plate-match transform"),
        "cut_planes": _leaf({"lower_z_m": float(low[2]), "upper_z_m": float(high[2])},
                            source, f"{region} detector extraction limits",
                            R.DETECTOR_VERSION, "m"),
        "ring_heights": _leaf({
            "OWNED_BY": owner, "status": "UNFROZEN",
            "taken_from_region": owner,
            "interface": shared,
        }, source, f"shared interface copied from {owner} detector result",
            R.DETECTOR_VERSION),
        "shoulder_planes": _leaf({"left_x_m": float(high[0]),
                                   "right_x_m": float(low[0])}, source,
                                  f"{region} source extent", R.DETECTOR_VERSION, "m"),
        "extraction": _leaf({"bounds_m": bounds,
                             "face_count": measured.get("face_count"),
                             "vertex_count": measured.get("vertex_count")},
                            source, f"registered source {region} classification",
                            R.DETECTOR_VERSION),
        "midline_box": _leaf({"centre_m": centre, "bounds_m": bounds}, source,
                             f"{region} detected centre and bounds",
                             R.DETECTOR_VERSION),
        "refinement_zone": _leaf({"bounds_m": relief}, source,
                                 f"upper-quartile local surface displacement in {region}",
                                 R.DETECTOR_VERSION),
        "relief_bands_3d": _leaf({"primary": relief}, source,
                                 f"source-derived {region} relief bounds",
                                 R.DETECTOR_VERSION, "m"),
        "relief_rectangles_rendered": _leaf({"primary_bounds_m": relief}, source,
                                            f"matched review crop from {region} relief",
                                            R.DETECTOR_VERSION, "m"),
        "review_views": _leaf(measured.get("review_camera", {
            "target_m": centre, "orthographic_scale_m": float(np.max(high-low)*1.2)}),
            source, f"camera target and scale enclosing detected {region}",
            R.DETECTOR_VERSION),
        "stretch_reference": _leaf(measured["stretch_reference"], source,
                                   f"exact registered {region} source edges",
                                   R.DETECTOR_VERSION),
    }
    if region == "garments":
        parameters["garment_components"] = _leaf(
            measured["components"], source, "connected non-skin source components",
            measured["detector_version"])
    payload = {"schema": SOURCE_SCHEMA, "product": "lord-z",
               "component": region, "source_sha256": source,
               "parameters": parameters}
    digest = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    payload["receipt"] = {
        "payload_sha256": digest, "source_sha256": source,
        "detector_versions": [measured["detector_version"]],
        "measurement_only": True,
    }
    return payload


def main():
    authority = source_authority.resolve("lord-z", repo_root=ROOT)
    contract = DC.load(repo_root=ROOT, authority=authority)
    vertices, faces, colours = c5_torso.load_master(authority["glb_path"])
    vertices, faces, colours, registration = DC.register_and_weld_master(
        vertices, faces, colours, repo_root=ROOT, authority=authority,
        contract=contract)
    skin = DC.skin_mask(colours, contract)
    measured = {region: R.detect_region(
        vertices, faces, region, skin_vertex_mask=skin) for region in R.REGIONS}
    measured["garments"] = R.detect_garments(vertices, faces, skin)
    # The existing torso file is the neighbour authority for three regions.
    torso = json.loads((OUT / "torso-back-pelvis.json").read_text("utf-8"))
    torso_ring = torso["parameters"]["ring_heights"]["tail_root_center_m"]["value"]
    torso_measure = {"shared_interface": {
        "kind": "SOURCE_MEASURED_TORSO_INTERFACE",
        "tail_root_center_m": torso_ring,
        "parameter_file": "contracts/source/lord-z/regions/torso-back-pelvis.json",
        "parameter_file_sha256": hashlib.sha256(
            (OUT / "torso-back-pelvis.json").read_bytes()).hexdigest(),
    }}
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    written = {"torso-back-pelvis": {
        "path": "contracts/source/lord-z/regions/torso-back-pelvis.json",
        "sha256": hashlib.sha256(
            (OUT / "torso-back-pelvis.json").read_bytes()).hexdigest(),
    }}
    for region in (*R.REGIONS, "garments"):
        owner = NEIGHBOUR_OWNER[region]
        owner_measurement = (torso_measure if owner == "torso-back-pelvis"
                             else dict(measured[owner]))
        owner_measurement = dict(owner_measurement)
        interface = dict(owner_measurement.get("shared_interface", {}))
        interface.update({"parameter_file": written[owner]["path"],
                          "parameter_file_sha256": written[owner]["sha256"]})
        owner_measurement["shared_interface"] = interface
        document = _contract(region, measured[region], authority["glb_sha256"],
                             registration, owner_measurement)
        path = OUT / f"{region}.json"
        path.write_text(json.dumps(document, indent=2) + "\n", "utf-8")
        summary[region] = {"path": str(path.relative_to(ROOT)),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "detector_count": len(document["receipt"]["detector_versions"]),
                           "source_faces": measured[region].get("face_count"),
                           "source_vertices": measured[region].get("vertex_count"),
                           "garment_components": measured[region].get("component_count")}
        written[region] = {"path": summary[region]["path"].replace("\\", "/"),
                           "sha256": summary[region]["sha256"]}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
