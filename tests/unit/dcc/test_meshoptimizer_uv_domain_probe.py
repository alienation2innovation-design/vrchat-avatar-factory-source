"""Synthetic research controls only; not a production adapter or avatar launcher."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from factory.dcc import gltfcheck
from factory.dcc.adapters import meshoptimizer_js as api
from factory.dcc.model import DccContractError

_spec = importlib.util.spec_from_file_location("meshopt_existing_controls", Path(__file__).with_name("test_meshoptimizer_js.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
NODE = Path("C:/Program Files/nodejs/node.exe")
NODE_SHA = "3602f2bb1a10f2cbab4c36886218a33c1ab3db87290e73b033c46c77147d0237"
LIBRARY = base.LIBRARY

HARNESS = r"""
import fs from 'node:fs';
import crypto from 'node:crypto';
const q=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const bytes=fs.readFileSync(q.library);
if(crypto.createHash('sha256').update(bytes).digest('hex')!==q.library_sha256) throw Error('library hash');
const {MeshoptSimplifier:s}=await import('data:text/javascript;base64,'+bytes.toString('base64'));
if(!s.supported) throw Error('unsupported WASM'); await s.ready;
const pos=new Float32Array(q.positions.flat()), attr=new Float32Array(q.attributes.flat());
const idx=new Uint32Array(q.indices.flat()), locks=new Uint8Array(q.locks);
const before=[pos,attr,idx,locks].map(a=>Buffer.from(a.buffer).toString('hex'));
const [out,error]=s.simplifyWithAttributes(idx,pos,3,attr,q.weights.length,q.weights,locks,q.target*3,1,['LockBorder']);
if([pos,attr,idx,locks].some((a,i)=>Buffer.from(a.buffer).toString('hex')!==before[i])) throw Error('input changed');
const remap=s.generatePositionRemap(pos,3);
console.log(JSON.stringify({indices:Array.from(out),error,scale:s.getScale(pos,3),
  input_arrays_unchanged:true,solver_unique_positions:new Set(remap).size,
  library_sha256:q.library_sha256,scope:'SYNTHETIC_ONLY',acceptance_gate:false}));
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def record(name, row):
    directory = os.environ.get("AF_UV_DOMAIN_PROBE_OUTPUT")
    if directory:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        path = out / (name + ".json")
        with path.open("x", encoding="utf-8") as stream:
            json.dump(row, stream, indent=2, allow_nan=False)
            stream.write("\n")


@pytest.fixture(scope="module")
def pinned_runtime():
    if not NODE.is_file() or not LIBRARY.is_file():
        pytest.skip("explicit pinned local Node/WASM required; never downloaded")
    assert sha(NODE.read_bytes()) == NODE_SHA
    assert sha(LIBRARY.read_bytes()) == api.LIBRARY_SHA256
    assert sha(LIBRARY.with_name("package.json").read_bytes()) == api.PACKAGE_SHA256
    env = {k: v for k, v in os.environ.items() if k.upper() in api.ENVIRONMENT}
    version = subprocess.run([str(NODE), "--version"], capture_output=True, text=True, env=env, timeout=20)
    assert version.returncode == 0 and version.stdout.strip() == "v24.19.0"
    return env


def grid():
    doc, binary, faces = base.fixture_scene()
    arrays = [gltfcheck.read_accessor(doc, [binary], i, "synthetic").astype("<f4") for i in range(3)]
    return arrays, faces


def chart_components(faces):
    # Identity comes from original render connectivity, never UV proximity.
    adjacency = {}
    for row, face in enumerate(faces):
        for vertex in face:
            adjacency.setdefault(int(vertex), []).append(row)
    remaining, groups = set(range(len(faces))), []
    while remaining:
        group, todo = [], [min(remaining)]
        while todo:
            row = todo.pop()
            if row not in remaining:
                continue
            remaining.remove(row)
            group.append(row)
            for vertex in faces[row]:
                todo.extend(adjacency[int(vertex)])
        groups.append(np.array(sorted(group)))
    return groups


def global_locks(positions, faces, frozen=()):
    boundary = api._derive_uv_boundaries(faces, positions)
    keys = set(boundary["position_keys"])
    for row in frozen:
        keys.update(tuple(p) for p in positions[faces[row]])
    return np.array([tuple(p) in keys for p in positions], dtype=np.uint8)


def execute(tmp_path, env, arrays, faces, *, mode, target=8, frozen=()):
    positions, normals, uv = arrays
    locks = global_locks(positions, faces, frozen)
    extent = float(np.ptp(positions, axis=0).max())
    assert extent > 0
    normalized_xyz = ((positions - positions.min(axis=0)) / extent).astype("<f4")
    outputs, calls = [], []
    script = tmp_path / "probe.mjs"
    script.write_text(HARNESS, encoding="utf-8")
    for number, group in enumerate(chart_components(faces)):
        used = np.unique(faces[group])
        index_of = {int(v): i for i, v in enumerate(used)}
        local_uv = uv[used]
        if mode == "uv" and len(np.unique(local_uv, axis=0)) != len(used):
            raise ValueError("coincident UV identity inside one chart unsupported")
        frozen_rows = [int(row) for row in group if int(row) in frozen]
        remaining = [int(row) for row in group if int(row) not in frozen]
        local_faces = [[index_of[int(v)] for v in faces[row]] for row in remaining]
        if mode == "uv":
            solver_positions = np.column_stack((local_uv, np.zeros(len(used), dtype="<f4")))
            attributes = np.column_stack((normalized_xyz[used], normals[used]))
            weights = [1.] * 6
        else:
            solver_positions, attributes, weights = positions[used], normals[used], [1.] * 3
        query = {"library": str(LIBRARY), "library_sha256": api.LIBRARY_SHA256,
                 "positions": solver_positions.tolist(), "attributes": attributes.tolist(),
                 "weights": weights, "indices": local_faces, "locks": locks[used].tolist(),
                 "target": max(1, target - len(frozen_rows))}
        query_path = tmp_path / f"{mode}-{number}.json"
        query_path.write_text(json.dumps(query), encoding="utf-8")
        done = subprocess.run([str(NODE), str(script), str(query_path)], capture_output=True,
                              text=True, env=env, timeout=30)
        assert done.returncode == 0, done.stderr
        row = json.loads(done.stdout)
        local_output = np.asarray(row.pop("indices"), dtype=np.uint32).reshape(-1, 3)
        assert local_output.size and int(local_output.max()) < len(used)
        translated = used[local_output]
        if frozen_rows:
            translated = np.vstack((faces[frozen_rows], translated))
        outputs.append(translated)
        calls.append({**row, "chart": number, "source_faces": len(group),
                      "actual_triangles": len(translated), "target": target,
                      "source_vertex_ids": used.tolist(), "locked_source_ids": used[locks[used] != 0].tolist()})
    output = np.vstack(outputs).astype("<u4")
    try:
        orientation = api.uv_orientation(faces, output, uv)
    except DccContractError as error:
        orientation = error.diagnostic
    result = {"mode": mode, "source_triangles": len(faces), "actual_triangles": len(output),
              "orientation": orientation, "calls": calls, "acceptance_gate": False,
              "claim": "SYNTHETIC_COMPARISON_NOT_ADAPTER_VERIFICATION"}
    return output, result


def test_prior_uv_fold_geometry_vs_uv_domain(tmp_path, pinned_runtime):
    arrays, faces = grid()
    p = arrays[0]
    angle, radius = p[:, 0] * (1.75 * np.pi), .2 + p[:, 1]
    arrays[2] = np.column_stack((np.cos(angle) * radius, np.sin(angle) * radius)).astype("<f4")
    original = [a.tobytes() for a in arrays]
    _, geometry = execute(tmp_path, pinned_runtime, arrays, faces, mode="geometry")
    output, uv = execute(tmp_path, pinned_runtime, arrays, faces, mode="uv")
    record("fold-comparison", {"geometry": geometry, "uv": uv})
    assert geometry["orientation"]["counts"]["reversed_triangles"] > 0
    assert uv["orientation"]["counts"]["reversed_triangles"] == 0
    assert uv["orientation"]["counts"]["new_degenerate_triangles"] == 0
    assert len(output) < len(faces)
    assert [a.tobytes() for a in arrays] == original
    assert api.uv_boundaries(faces, output, p)["status"] == "PRESERVED"


def test_legal_reduction_retains_original_glb_attributes_and_image_bytes(tmp_path, pinned_runtime):
    arrays, faces = grid()
    output, result = execute(tmp_path, pinned_runtime, arrays, faces, mode="uv")
    assert 0 < len(output) < len(faces)
    assert api.uv_boundaries(faces, output, arrays[0])["status"] == "PRESERVED"
    assert api.geometric_topology(output, arrays[0])["overused_edges"] == 0
    doc, binary, _ = base.fixture_scene()
    after = copy.deepcopy(doc)
    prefix = binary + b"\0" * (-len(binary) % 4)
    after["bufferViews"].append({"buffer": 0, "byteOffset": len(prefix), "byteLength": output.nbytes})
    after["accessors"].append({"bufferView": len(after["bufferViews"]) - 1,
                               "componentType": 5125, "count": output.size, "type": "SCALAR"})
    after["meshes"][0]["primitives"][0]["indices"] = len(after["accessors"]) - 1
    after["buffers"][0]["byteLength"] = len(prefix) + output.nbytes
    input_path, output_path = tmp_path / "synthetic-input.glb", tmp_path / "synthetic-output.glb"
    input_path.write_bytes(base.encode(doc, binary))
    output_path.write_bytes(base.encode(after, prefix + output.tobytes()))
    decoded, buffers = gltfcheck.load_document(output_path)
    assert buffers[0][:len(binary)] == binary
    for index in range(3):
        assert np.array_equal(gltfcheck.read_accessor(decoded, buffers, index, "preservation"), arrays[index])
    assert decoded["images"] == doc["images"] and decoded["materials"] == doc["materials"]
    record("legal-reduction", {**result, "input_sha256": sha(input_path.read_bytes()),
                              "output_sha256": sha(output_path.read_bytes()), "original_buffer_prefix_unchanged": True})


def test_stacked_uv_charts_are_separate_calls_not_one_uv_weld(tmp_path, pinned_runtime):
    arrays, faces = grid()
    p, n, uv = arrays
    both = [np.vstack((p, p + [0, 0, 1])).astype("<f4"), np.vstack((n, n)), np.vstack((uv, uv))]
    source_faces = np.vstack((faces, faces + len(p))).astype("<u4")
    output, result = execute(tmp_path, pinned_runtime, both, source_faces, mode="uv")
    assert len(result["calls"]) == 2
    assert [call["solver_unique_positions"] for call in result["calls"]] == [36, 36]
    assert all(np.all(face < 36) or np.all(face >= 36) for face in output)
    assert all(call["actual_triangles"] < 50 for call in result["calls"])
    assert api.geometric_topology(output, both[0])["overused_edges"] == 0
    record("stacked-charts", result)


def test_within_chart_coincident_uv_identity_refused(tmp_path, pinned_runtime):
    arrays, faces = grid()
    arrays[2][14] = arrays[2][7]
    with pytest.raises(ValueError, match="coincident UV"):
        execute(tmp_path, pinned_runtime, arrays, faces, mode="uv")


def test_global_xyz_coincidence_expands_frozen_locks_before_chart_slicing(tmp_path, pinned_runtime):
    arrays, faces = grid()
    p, n, uv = arrays
    both = [np.vstack((p, p + [0, 0, 1])).astype("<f4"), np.vstack((n, n)), np.vstack((uv, uv))]
    # Purpose-built lock-propagation fixture; no manifold/visual claim about this contact.
    both[0][36 + 14] = both[0][0]
    source_faces = np.vstack((faces, faces + 36)).astype("<u4")
    output, result = execute(tmp_path, pinned_runtime, both, source_faces, mode="uv", frozen=(0,))
    assert 50 in result["calls"][1]["locked_source_ids"]
    assert 50 in output
    assert np.array_equal(output[0], faces[0])
    record("global-coincident-lock", result)


def test_uv_valid_collapse_can_reverse_3d_face_even_with_all_boundary_vertices_fixed():
    # Algebraic collapse counterexample, not a claim the WASM selected this edge.
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [.5, .5]], dtype="<f4")
    xyz = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.5, -.5, 1]], dtype="<f4")
    before = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype="<u4")
    after = np.array([[0, 1, 2], [3, 0, 2]], dtype="<u4")
    assert global_locks(xyz, before).tolist() == [1, 1, 1, 1, 0]
    orientation = api.uv_orientation(before, after, uv)
    assert orientation["counts"]["reversed_triangles"] == 0
    assert api.uv_boundaries(before, after, xyz)["status"] == "PRESERVED"
    assert api.geometric_topology(before, xyz)["overused_edges"] == 0
    assert api.geometric_topology(after, xyz)["overused_edges"] == 0
    old = np.cross(xyz[1] - xyz[0], xyz[4] - xyz[0])
    new = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
    dot = float(old @ new)
    assert dot < 0
    record("uv-valid-3d-reversal", {"positions": xyz.tolist(), "uv": uv.tolist(),
           "source_indices": before.tolist(), "proposed_indices": after.tolist(), "face_normal_dot": dot,
           "uv_orientation": orientation, "native_uv_predicate_insufficient_for_xyz": True,
           "wasm_selected_this_collapse": False, "acceptance_gate": False})
