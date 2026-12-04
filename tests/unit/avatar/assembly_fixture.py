"""Small, file-backed two-source preparation and append proof fixtures."""
import copy
import hashlib
import json
from pathlib import Path

IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
OBJECT = "node-0.mesh-0.primitive-0"
ACCEPTANCE = {"correspondence": {
    "meaning": "All vertices and face samples, exact source-frame identity append only",
    "candidate_to_source": {"p99_mm": .001, "max_mm": .001},
    "source_to_candidate": {"p99_mm": .001, "max_mm": .001},
    "min_face_interior_samples": 1}}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(root, path, value):
    target = Path(root) / path
    target.parent.mkdir(parents=True, exist_ok=True)
    data = value if isinstance(value, bytes) else json.dumps(value).encode()
    target.write_bytes(data)
    return {"path": str(path).replace("\\", "/"), "sha256": sha(data)}


def row():
    return {"candidate_object": "Mesh_0", "candidate_vertex_count": 3,
            "source_vertex_count": 3, "source_face_ids": [0],
            "sampling": {"candidate_vertices": 3, "source_vertices": 3,
                         "candidate_face_interior": 1, "source_face_interior": 1},
            "samples": {"candidate_to_source_mm": [0.] * 4,
                        "source_to_candidate_mm": [0.] * 4},
            "mapping": {"source_object": OBJECT, "blender_object": "Mesh_0"},
            "preservation": {"position_exact": True, "triangle_indices_exact": True,
                             "loop_uv_exact_after_conversion": True,
                             "packed_images_sha256": ["a" * 64, "b" * 64, "c" * 64],
                             "material_role_images": {"base_color": "a" * 64,
                                 "metallic_roughness": "b" * 64, "normal": "c" * 64},
                             "normal_vector_max_error": 5e-8,
                             "normal_vector_tolerance": 2e-4}}


def summary():
    return {d: {"p50_mm": 0., "p99_mm": 0., "max_mm": 0., "n": 4}
            for d in ("candidate_to_source", "source_to_candidate")}


def package(root):
    sources, inputs = [], []
    for sid in ("body", "donor"):
        raw = write(root, f"sources/{sid}.glb", sid.encode())
        source = dict(id=sid, kind="3d", authority="fixture source approval",
                      objects={OBJECT: {}}, **raw)
        sources.append(source)
        where = Path("imports") / sid
        scene = write(root, where / "source-scene.blend", (sid + " imported scene").encode())
        bound = {**raw, "id": sid, "objects": [OBJECT], "appearance_sources": []}
        proof = {"schema": "af-source-consumption-proof/1", "operation_id": "import-" + sid,
                 "action": "import-" + sid,
                 "candidate": {"path": "source-scene.blend", "sha256": scene["sha256"]},
                 "construction_source": bound, "appearance_sources": [],
                 "per_object": {OBJECT: row()}}
        proof_pin = write(root, where / "proof.json", proof)
        report = {"schema": "af-relay-source-import/1", "product": "relay", "lineage_id": "relay-v1",
                  "source_path": raw["path"], "source_sha256": raw["sha256"],
                  "source_postflight_sha256": raw["sha256"], "saved_reload_verified": True,
                  "status": "DIAGNOSTIC_PREPARATION_ONLY", "acceptance_gate": False,
                  "measurement": row()}
        report_pin = write(root, where / "report.json", report)
        receipt = {"schema": "af-relay-source-import-receipt/1", "operation_id": "import-" + sid,
                   "action": "import-" + sid, "candidate": proof["candidate"],
                   "source_consumption": {"proof": {"path": "proof.json", "sha256": proof_pin["sha256"]},
                                          "summary": {OBJECT: summary()}},
                   "status": "DIAGNOSTIC_PREPARATION_ONLY", "acceptance_gate": False}
        receipt_pin = write(root, where / "receipt.json", receipt)
        inputs.append({"source_id": sid, "objects": [OBJECT], "input_object": "Mesh_0",
                       "output_object": "Relay_" + sid, "transform": copy.deepcopy(IDENTITY),
                       "prepared": {"scene": scene, "report": report_pin, "proof": proof_pin,
                                    "receipt": receipt_pin, "acceptance": copy.deepcopy(ACCEPTANCE)}})
    doc = {"schema": "af-avatar-project/1", "product_id": "relay", "aliases": [],
           "lineage_id": "relay-v1", "sources": sources, "targets": [], "candidates": {},
           "writers": {"append-sources": {"status": "SCHEDULABLE", "region": "whole-character",
               "derivation": "DIAGNOSTIC_SCENE_ASSEMBLY", "source_ids": ["body", "donor"],
               "assembly": {"operation": "APPEND_IDENTITY", "inputs": inputs},
               "acceptance": copy.deepcopy(ACCEPTANCE)}}}
    save_package(root, doc)
    return doc


def save_package(root, doc):
    write(root, "avatar-projects/relay/PROJECT.json", doc)


def canonical_source(doc):
    inputs = []
    for spec in doc["writers"]["append-sources"]["assembly"]["inputs"]:
        src = next(s for s in doc["sources"] if s["id"] == spec["source_id"])
        inputs.append({"id": src["id"], "path": src["path"], "sha256": src["sha256"],
                       **{k: copy.deepcopy(v) for k, v in spec.items() if k != "source_id"}})
    return {"schema": "af-diagnostic-scene-sources/1", "product": "relay", "lineage_id": "relay-v1",
            "operation": "APPEND_IDENTITY", "inputs": inputs}


def work(doc):
    return {"product": "relay", "action": "append-sources", "region": "whole-character",
            "derivation": "DIAGNOSTIC_SCENE_ASSEMBLY", "construction_source": canonical_source(doc),
            "acceptance": copy.deepcopy(ACCEPTANCE), "appearance_authority": None}


def output(root, doc):
    job = {**work(doc), "operation_id": "append-run", "avatar_id": "relay", "lineage_id": "relay-v1",
           "repo_root": str(root)}
    staging = Path(root) / "new-output"
    candidate = write(staging, "scene.blend", b"combined diagnostic")
    proofs = {}
    for inp in job["construction_source"]["inputs"]:
        sid = inp["id"]
        measured = row()
        measured["candidate_object"] = inp["output_object"]
        measured["mapping"]["blender_object"] = inp["output_object"]
        snapshot = {k: sha((sid + k).encode()) for k in (
            "positions", "triangle_indices", "loop_uv", "corner_normals", "materials")}
        snapshot.update(vertex_count=3, triangle_count=1, matrix_world=copy.deepcopy(IDENTITY),
                        modifiers=[], vertex_groups=0, shape_keys=0, animation=False)
        proof = {"schema": "af-diagnostic-append-proof/1", "operation_id": "append-run",
                 "action": "append-sources", "candidate": candidate, "input": copy.deepcopy(inp),
                 "source_id": sid, "source_object": OBJECT, "measurement": measured,
                 "append_preservation": {"before": snapshot, "after": copy.deepcopy(snapshot)},
                 "status": "DIAGNOSTIC_SCENE_ONLY", "acceptance_gate": False}
        pin = write(staging, sid + ".json", proof)
        proofs[sid] = {OBJECT: {"proof": pin, "summary": summary()}}
    receipt = {"schema": "af-diagnostic-assembly-receipt/1", "operation_id": "append-run",
               "action": "append-sources", "candidate": candidate, "sources": proofs,
               "output_objects": ["Relay_body", "Relay_donor"], "operation": "APPEND_IDENTITY",
               "status": "DIAGNOSTIC_SCENE_ONLY", "acceptance_gate": False}
    return job, receipt, staging
