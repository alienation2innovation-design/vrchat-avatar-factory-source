"""Real container/runner checks; upstream WASM is optional and never downloaded."""
import copy
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

from factory.dcc import gltfcheck
from factory.dcc import gateway, invocation
from factory.dcc.capabilities import ToolPin
from factory.dcc.exchange import build_exchange, sha256_file
from factory.dcc.model import DccContractError

NAME = "factory.dcc.adapters.meshoptimizer_js"
LIBRARY = Path(os.environ.get("AF_MESHOPT_JS_LIBRARY", "C:/Projects/vrchat-avatar-factory/.local/relay-reduction-repair-20261003/vendor/meshopt_simplifier.js"))
NODE = shutil.which("node")


def test_blender_numerical_repair_import_does_not_require_host_jsonschema():
    # A fresh interpreter prevents this module's real gateway imports from
    # hiding an accidental host dependency. No fake jsonschema or adapter.
    code = r'''
import sys, importlib.abc
from pathlib import Path
sys.path.insert(0, sys.argv[1])
class MissingJsonschema(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jsonschema" or fullname.startswith("jsonschema."):
            raise ModuleNotFoundError("jsonschema deliberately unavailable", name="jsonschema")
sys.meta_path.insert(0, MissingJsonschema())
import numpy as np
from factory.dcc import relay_remesh_repair as repair
from factory.dcc.adapters import meshoptimizer_js as js
v = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
f = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
repair._closed_topology(f, v)
assert js.Settings(4).target_triangles == 4
signs, _ = repair._uv_signs(np.array([[0,1,2]]), np.array([[0.,0.],[1.,0.],[0.,1.]]))
assert signs.tolist() == [1]
assert not any(n in sys.modules for n in ("jsonschema", "factory.dcc.adapter", "factory.dcc.gateway", "factory.dcc.exchange", "factory.dcc.invocation"))
print("PURE_REPAIR_IMPORT_AND_NUMERICS_OK")
'''
    root=Path(__file__).resolve().parents[3]
    done=subprocess.run([sys.executable,'-I','-c',code,str(root)],capture_output=True,text=True,timeout=30)
    assert done.returncode==0, done.stdout+done.stderr
    assert done.stdout.strip()=='PURE_REPAIR_IMPORT_AND_NUMERICS_OK'


def api():
    assert importlib.util.find_spec(NAME), "evaluation-only JS adapter is not implemented"
    return importlib.import_module(NAME)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(doc, binary):
    raw = json.dumps(doc, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 4)
    binary += b"\0" * (-len(binary) % 4)
    return struct.pack("<III", 0x46546C67, 2, 28 + len(raw) + len(binary)) + struct.pack("<II", len(raw), 0x4E4F534A) + raw + struct.pack("<II", len(binary), 0x004E4942) + binary


def fixture_scene():
    # A planar grid with normals/UVs and an embedded image. No rig or extras.
    p = np.array([(x / 5, y / 5, 0) for y in range(6) for x in range(6)], dtype="<f4")
    n = np.tile(np.array([0, 0, 1], dtype="<f4"), (len(p), 1))
    uv = p[:, :2].copy()
    faces = []
    for y in range(5):
        for x in range(5):
            a = y * 6 + x
            faces.extend(((a, a + 1, a + 6), (a + 1, a + 7, a + 6)))
    f = np.asarray(faces, dtype="<u4")
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
           "nodes": [{"mesh": 0}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
           "accessors": [], "bufferViews": [], "buffers": [],
           "images": [{"bufferView": 4, "mimeType": "image/png"}], "textures": [{"source": 0}],
           "materials": [{"normalTexture": {"index": 0}}]}
    binary = b""
    for arr, typ, comp in ((p, "VEC3", 5126), (n, "VEC3", 5126), (uv, "VEC2", 5126), (f.reshape(-1), "SCALAR", 5125)):
        chunk = arr.tobytes()
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(chunk)})
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": comp, "count": len(arr), "type": typ})
        binary += chunk
    image = b"\x89PNG\r\n\x1a\nunchanged-test-image"
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(image)})
    binary += image
    doc["buffers"] = [{"byteLength": len(binary)}]
    return doc, binary, f


@pytest.fixture
def run_case(tmp_path):
    if not NODE or not LIBRARY.is_file():
        pytest.skip("explicit local Node and official meshopt JS required; no download")
    def run(*, mutation=None, ids=(0, 1), settings=None, hashes=None, scene=None, seam_mask=None):
        module = api()
        doc, binary, faces = scene or fixture_scene()
        if mutation:
            mutation(doc)
        source = tmp_path / "input.glb"
        source.write_bytes(encode(doc, binary))
        protection = tmp_path / "protection.json"
        protection.write_text(json.dumps({"schema": module.PROTECTION_SCHEMA, "source_sha256": digest(source.read_bytes()), "face_ids": list(ids)}))
        setting_file = tmp_path / "settings.json"
        setting_file.write_text(json.dumps(settings or module.Settings(20, target_error=1.0).to_document()))
        package = LIBRARY.with_name("package.json")
        paths = {"input": source, "protection": protection, "settings": setting_file, "library": LIBRARY, "package": package}
        if seam_mask is not None:
            mask_file = tmp_path / 'seam-mask.json'
            mask_file.write_text(json.dumps(seam_mask))
            paths['seam-mask'] = mask_file
        argv = [NODE, str(module.RUNNER)]
        for key, path in paths.items():
            argv.extend(["--" + key, str(path), "--" + key + "-sha256", (hashes or {}).get(key, digest(path.read_bytes()))])
        out, report = tmp_path / "output.glb", tmp_path / "report.json"
        argv.extend(["--runner-sha256", digest(module.RUNNER.read_bytes()), "--output", str(out), "--report", str(report)])
        done = subprocess.run(argv, capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k not in ("NODE_OPTIONS", "NODE_PATH")})
        return done, source, out, report, faces, paths
    return run


def seam_experiment_scene():
    # Split a planar grid along x=.4, keeping actual UV wedges distinct.
    d,b,f = fixture_scene()
    arrays = [gltfcheck.read_accessor(d,[b],i,'fixture').astype('<f4') for i in range(3)]
    vertex_count = len(arrays[0])
    arrays = [np.concatenate((a,a+(.25 if i==2 else 0))) for i,a in enumerate(arrays)]
    f=f.copy(); f[np.mean(arrays[0][f,0],axis=1)>.4] += vertex_count
    b=b''
    for i,a in enumerate([*arrays,f.reshape(-1)]):
        d['bufferViews'][i].update(byteOffset=len(b),byteLength=a.nbytes)
        d['accessors'][i]['count']=len(a); b+=a.tobytes()
    d['bufferViews'][4].update(byteOffset=len(b),byteLength=4)
    b+=b'img!'; d['buffers'][0]['byteLength']=len(b)
    return d,b,f


def experimental_mask(scene, *, difference=False):
    d,b,f=scene
    rows=[]
    for y in range(5):
        a=y*6+2; c=(y+1)*6+2
        pairs=[[a,c],[a+36,c+36]]
        owners=[int(next(i for i,face in enumerate(f) if set(edge)<=set(face))) for edge in pairs]
        rows.append({'render_edges':pairs,'source_faces':owners,'status':'MEASURED',
                     'max_deltas':{'base_color_linear_abs':.2 if difference and y==2 else 0,
                                   'metallic_abs':0,'roughness_abs':0,'normal_degrees':0}})
    return {'schema':'af-meshoptimizer-js-experimental-seam-mask/1',
            'source_sha256':digest(encode(d,b)), 'acceptance_gate':False,
            'claim':'FINITE_SAMPLES_ONLY_NOT_VERIFIED_CONTINUITY',
            'unverified_dimensions':['mip_filtering','tangent_space_normal_map','unsampled_surface'],
            'provenance':{'measurement_sha256':'a'*64,'sampler_sha256':'b'*64,
                          'fractions':[0,.25,.5,.75,1],
                          'tolerances':{'base_color_linear_abs':.01,'metallic_abs':.01,
                                        'roughness_abs':.01,'normal_degrees':1}},
            'excluded_face_ids':[], 'edge_samples':rows,
            'counts':{'edge_samples':5,'measured':5,'sampled_match':4 if difference else 5,
                      'observed_difference':1 if difference else 0,'unverified':0,'excluded_faces':0}}


def experiment_settings(mask, target=24):
    return api().Settings(target,target_error=1,normal_weight=.5,uv_weight=0,
                          solver_domain='geometry_seam_experiment',
                          seam_mask_sha256=digest(json.dumps(mask).encode())).to_document()


def test_experiment_settings_are_explicit_and_old_modes_refuse_mask_payload():
    m=api(); mask=experimental_mask(seam_experiment_scene())
    doc=experiment_settings(mask)
    assert doc['schema']=='af-meshoptimizer-js-settings/4'
    assert doc['flags']==['LockBorder','Permissive']
    assert m.Settings.from_document(doc).solver_domain=='geometry_seam_experiment'
    for mutation in [dict(doc,schema='af-meshoptimizer-js-settings/3'),
                     dict(doc,flags=['LockBorder']),dict(doc,preserve_uv_boundaries=True),
                     dict(doc,solver_domain='uv_chart')]:
        with pytest.raises(DccContractError): m.Settings.from_document(mutation)
    with pytest.raises(DccContractError):
        m.Settings(10,seam_mask_sha256='a'*64)


@pytest.mark.parametrize('difference',[False,True])
def test_real_wasm_seam_experiment_preserves_bytes_and_distinguishes_protect_from_lock(run_case,difference):
    scene=seam_experiment_scene(); mask=experimental_mask(scene,difference=difference)
    done,source,out,report,faces,paths=run_case(scene=scene,ids=(0,),
        settings=experiment_settings(mask),seam_mask=mask)
    assert done.returncode==0,done.stderr
    result=api().verify_files(source,out,report,paths['protection'],paths['settings'],seam_mask=paths['seam-mask'])
    assert result['actual_triangles']<len(faces)
    row=result['experimental_seams']
    assert row['acceptance_gate'] is False and row['production_seam_permission'] is False
    assert row['native_flags']['lock']==1 and row['native_flags']['protect']==2
    assert row['counts']['candidate_positions']>0
    assert row['counts']['protected_used_render_vertices']>0
    assert row['counts']['observed_difference_pairs']==int(difference)
    assert result['locked_vertex_retention']['source_used_locked_vertices']<row['counts']['protected_used_render_vertices']
    assert result['source_surface_postflight']=='EXPERIMENTAL_SEAMS_REQUIRE_APPEARANCE_AND_SOURCE_SURFACE_POSTFLIGHT'
    old,bb=gltfcheck.load_document(source);new,ab=gltfcheck.load_document(out)
    assert ab[0][:len(bb[0])]==bb[0]
    assert np.array_equal(api()._indices(new,ab[0])[:1],faces[:1])
    row['counts']['candidate_positions']+=1; report.write_text(json.dumps(result))
    with pytest.raises(DccContractError,match='report'):
        api().verify_files(source,out,report,paths['protection'],paths['settings'],seam_mask=paths['seam-mask'])


@pytest.mark.parametrize('mutation',['hash','source','counts','wrong-edge','fake-domain','missing-mask','legacy'])
def test_experimental_mask_refuses_wrong_identity_and_unbound_inputs(run_case,mutation):
    scene=seam_experiment_scene(); mask=experimental_mask(scene)
    if mutation=='source': mask['source_sha256']='0'*64
    if mutation=='counts': mask['counts']['sampled_match']=999
    if mutation=='wrong-edge': mask['edge_samples'][0]['render_edges'][1]=[0,1]
    if mutation=='fake-domain': mask['edge_samples'][0]['source_faces'][0]=0
    settings=experiment_settings(mask)
    if mutation=='hash': settings['seam_mask_sha256']='0'*64
    if mutation=='legacy': settings=api().Settings(24,target_error=1).to_document()
    done,_,out,report,_,_=run_case(scene=scene,ids=(),settings=settings,
                                  seam_mask=None if mutation=='missing-mask' else mask)
    assert done.returncode!=0 and not out.exists() and not report.exists(),done.stderr


def test_missing_measurement_protects_all_incident_endpoint_copies():
    m=api(); scene=seam_experiment_scene(); d,b,f=scene
    p=gltfcheck.read_accessor(d,[b],0,'positions')
    mask=experimental_mask(scene)
    mask['edge_samples'].pop(2)
    mask['counts'].update(edge_samples=4,measured=4,sampled_match=4)
    flags,report=m.experimental_seam_flags(mask,f,p,set(),mask['source_sha256'])
    json.dumps(report,allow_nan=False)
    for v in (14,20,50,56): assert flags[v]==2
    # Excluding a full source face conservatively protects its position equivalents.
    mask['excluded_face_ids']=[0];mask['counts']['excluded_faces']=1
    flags,_=m.experimental_seam_flags(mask,f,p,{tuple(p[0])},mask['source_sha256'])
    assert flags[0]==1 and flags[36]==1
    assert flags[1]==2 and flags[37]==2


def empty_experimental_mask(scene):
    mask=experimental_mask(seam_experiment_scene())
    mask['source_sha256']=digest(encode(scene[0],scene[1]));mask['edge_samples']=[]
    mask['counts'].update(edge_samples=0,measured=0,sampled_match=0)
    return mask


def test_real_protect2_vertices_are_not_immobile_lock1_vertices(run_case):
    scene=fixture_scene();mask=empty_experimental_mask(scene)
    mask['excluded_face_ids']=list(range(50));mask['counts']['excluded_faces']=50
    done,source,out,report,_,paths=run_case(scene=scene,ids=(),settings=experiment_settings(mask,20),seam_mask=mask)
    assert done.returncode==0,done.stderr
    r=api().verify_files(source,out,report,paths['protection'],paths['settings'],seam_mask=paths['seam-mask'])
    assert r['locked_vertex_retention']['source_used_locked_vertices']==0
    assert r['experimental_seams']['counts']['protected_used_render_vertices']==36
    d,b=gltfcheck.load_document(out)
    assert len(np.unique(api()._indices(d,b[0])))<36


@pytest.mark.parametrize('mutation',['unverified','exclude','foreign-claim','flags-injection'])
def test_seam_mask_conservatively_handles_unknowns_and_refuses_scope_changes(mutation):
    m=api();d,b,f=seam_experiment_scene();p=gltfcheck.read_accessor(d,[b],0,'position')
    mask=experimental_mask((d,b,f))
    if mutation=='unverified':
        mask['edge_samples'][2].update(status='UNVERIFIED',max_deltas=None)
        mask['counts'].update(measured=4,sampled_match=4,unverified=1)
        flags,r=m.experimental_seam_flags(mask,f,p,set(),mask['source_sha256'])
        assert all(flags[v]==2 for v in (14,20,50,56))
        assert r['counts']['missing_or_unverified_pairs']==1
    elif mutation=='exclude':
        mask['excluded_face_ids']=[int(mask['edge_samples'][2]['source_faces'][0])]
        mask['counts']['excluded_faces']=1
        flags,_=m.experimental_seam_flags(mask,f,p,set(),mask['source_sha256'])
        assert all(flags[v]==2 for v in (14,20,50,56))
    else:
        if mutation=='foreign-claim': mask['unverified_dimensions']=[]
        else: mask['vertex_flags']=[0]*len(p)
        with pytest.raises(DccContractError): m.experimental_seam_flags(mask,f,p,set(),mask['source_sha256'])


def test_typed_settings_refuse_unsafe_values():
    m = api()
    assert m.Settings(20).to_document()["flags"] == ["LockBorder"]
    for kwargs in ({"target_triangles": True}, {"target_triangles": 0}, {"target_triangles": 20, "target_error": float("nan")}, {"target_triangles": 20, "normal_weight": -1}):
        with pytest.raises(DccContractError):
            m.Settings(**kwargs)


def test_real_wasm_preserves_original_buffers_attributes_and_frozen_faces(run_case):
    done, source, out, report, faces, paths = run_case()
    assert done.returncode == 0, done.stderr
    m = api()
    result = m.verify_files(source, out, report, paths["protection"], paths["settings"])
    assert result["use_scope"] == "EVALUATION_ONLY"
    assert result["frozen_triangles"] == 2
    assert 2 <= result["actual_triangles"] <= 50
    assert result["target_shortfall"] == max(0, result["actual_triangles"] - 20)
    assert result["source_sha256"] == digest(source.read_bytes())
    assert result["output_sha256"] == digest(out.read_bytes())
    assert result["library_result_error"] >= 0
    assert result["stop_reason"] == "UNKNOWN"
    assert result["library_scale"] > 0
    assert result["uv_orientation"]["status"] == "NO_NEW_UV_ORIENTATION_DEFECT_DETECTED"
    assert result["uv_orientation"]["counts"]["source_positive"] == 50
    before, b = gltfcheck.load_document(source)
    after, a = gltfcheck.load_document(out)
    assert a[0][:len(b[0])] == b[0]
    assert after["accessors"][:-1] == before["accessors"]
    assert after["bufferViews"][:-1] == before["bufferViews"]
    indices = gltfcheck.read_accessor(after, a, after["meshes"][0]["primitives"][0]["indices"], "test").reshape(-1, 3)
    assert np.array_equal(indices[:2], faces[:2])
    assert after["materials"] == before["materials"]
    assert after["images"] == before["images"]


@pytest.mark.parametrize("ids", [[-1], [50], [True], [0, 0], [1.1], ["1"]])
def test_bad_protected_face_ids_refuse_before_output(run_case, ids):
    done, _, out, report, _, _ = run_case(ids=ids)
    assert done.returncode != 0
    assert "face" in done.stderr.lower()
    assert not out.exists() and not report.exists()


@pytest.mark.parametrize("mutation", [
    lambda d: d["nodes"].append({"mesh": 0}),
    lambda d: d.update(skins=[{}]),
    lambda d: d["meshes"][0]["primitives"][0].update(targets=[{}]),
    lambda d: d["meshes"][0]["primitives"][0]["attributes"].update(TEXCOORD_1=2),
    lambda d: d["buffers"][0].update(uri="external.bin"),
])
def test_unsupported_inputs_refuse_without_output(run_case, mutation):
    done, _, out, report, _, _ = run_case(mutation=mutation)
    assert done.returncode != 0
    assert not out.exists() and not report.exists()


def test_input_hash_tamper_refused(run_case):
    done, _, out, _, _, _ = run_case(hashes={"input": "0" * 64})
    assert done.returncode != 0 and "hash" in done.stderr.lower()
    assert not out.exists()


@pytest.mark.parametrize("key,value", [("actual_triangles", 999), ("stop_reason", "TARGET_MET"), ("library_scale", float("nan")), ("library_scale", 0), ("uv_orientation", {"status": "NO_NEW_UV_ORIENTATION_DEFECT_DETECTED"})])
def test_verify_rejects_report_and_output_tampering(run_case, key, value):
    done, source, out, report, _, paths = run_case()
    assert done.returncode == 0, done.stderr
    doc = json.loads(report.read_text())
    doc[key] = value
    report.write_text(json.dumps(doc))
    with pytest.raises(DccContractError, match="report"):
        api().verify_files(source, out, report, paths["protection"], paths["settings"])


def test_seam_equivalent_vertices_are_locked_without_attribute_welding(run_case):
    doc, binary, faces = fixture_scene()
    # Split the first face from the remaining grid using distinct UV wedges
    # at the same positions; every geometric triangle still appears once.
    arrays = []
    for i in range(3):
        arr = gltfcheck.read_accessor(doc, [binary], i, "fixture").astype("<f4")
        arrays.append(np.concatenate((arr, arr + (0.5 if i == 2 else 0))))
    merged_faces = np.concatenate((faces[:1], faces[1:] + 36)).astype("<u4")
    binary = b""
    for i, arr in enumerate([*arrays, merged_faces.reshape(-1)]):
        doc["bufferViews"][i].update(byteOffset=len(binary), byteLength=arr.nbytes)
        doc["accessors"][i]["count"] = len(arr)
        binary += arr.tobytes()
    doc["bufferViews"][4].update(byteOffset=len(binary), byteLength=4)
    binary += b"img!"
    doc["buffers"][0]["byteLength"] = len(binary)
    done, source, out, report, _, paths = run_case(ids=(0,), scene=(doc, binary, merged_faces))
    assert done.returncode == 0, done.stderr
    result = api().verify_files(source, out, report, paths["protection"], paths["settings"])
    assert result["locked_positions"] == 3
    assert result["locked_render_vertices"] == 6


def small_scene(positions, faces):
    doc, _, _ = fixture_scene()
    p = np.asarray(positions, dtype="<f4")
    f = np.asarray(faces, dtype="<u4")
    arrays = [p, np.tile(np.array([0,0,1], dtype="<f4"), (len(p),1)), p[:, :2].copy(), f.reshape(-1)]
    binary = b""
    for i, arr in enumerate(arrays):
        doc["bufferViews"][i].update(byteOffset=len(binary), byteLength=arr.nbytes)
        doc["accessors"][i]["count"] = len(arr)
        binary += arr.tobytes()
    doc["bufferViews"][4].update(byteOffset=len(binary), byteLength=4)
    binary += b"img!"
    doc["buffers"][0]["byteLength"] = len(binary)
    return doc, binary, f


GEOMETRIC_POSITIONS = [[0,0,0], [1,0,0], [0,1,0], [1,0,0], [-0.0,0,0], [0,-1,0], [0,0,0], [1,0,0], [0,0,1]]


@pytest.mark.parametrize("faces, finding", [
    ([[0,1,2],[3,4,5],[6,7,8]], "overused_edges"),
    ([[0,1,2],[4,3,2]], "duplicate_face_pairs"),
])
def test_runner_rejects_geometric_defects_across_distinct_render_indices(run_case, faces, finding):
    scene = small_scene(GEOMETRIC_POSITIONS, faces)
    done, _, out, report, _, _ = run_case(ids=(), scene=scene, settings=api().Settings(len(faces)).to_document())
    assert done.returncode == 1, "distinct render indices must not hide geometric defects"
    assert not out.exists() and not report.exists()
    rows = [json.loads(line) for line in done.stderr.splitlines() if line.startswith('{')]
    assert rows and rows[0]["schema"] == "af-meshoptimizer-js-geometric-refusal/1", done.stderr
    assert rows[0]["context"] == "input"
    assert rows[0]["counts"][finding] == 1
    if finding == "overused_edges":
        assert rows[0]["overused_edges"][0]["incident_face_count"] == 3
        assert rows[0]["overused_edges"][0]["source_face_rows"] == [0,1,2]


def test_open_geometric_seam_is_allowed_and_reported(run_case):
    scene = small_scene(GEOMETRIC_POSITIONS, [[0,1,2],[3,4,5]])
    done, source, out, report, _, paths = run_case(ids=(0,1), scene=scene, settings=api().Settings(2).to_document())
    assert done.returncode == 0, done.stderr
    result = api().verify_files(source, out, report, paths["protection"], paths["settings"])
    assert result["source_topology"]["boundary_edges"] == 4
    assert result["source_topology"]["overused_edges"] == 0
    assert result["output_topology"] == result["source_topology"]


def test_independent_verifier_rejects_forged_success_with_new_overused_geometric_edge(run_case):
    # Source is clean. The third output face switches from A-D-C to A-B-D,
    # introducing a third incidence on A-B across separate render indices.
    scene = small_scene(GEOMETRIC_POSITIONS, [[0,1,2],[3,4,5],[6,8,2]])
    done, source, out, report, _, paths = run_case(ids=(0,1), scene=scene, settings=api().Settings(3).to_document())
    assert done.returncode == 0, done.stderr
    doc, buffers = gltfcheck.load_document(out)
    binary = bytearray(buffers[0])
    start = doc["bufferViews"][-1]["byteOffset"]
    binary[start + 24:start + 36] = struct.pack("<III", 6,7,8)
    out.write_bytes(encode(doc, bytes(binary)))
    row = json.loads(report.read_text())
    row["output_sha256"] = sha256_file(out)
    report.write_text(json.dumps(row))
    with pytest.raises(DccContractError, match="geometric topology"):
        api().verify_files(source, out, report, paths["protection"], paths["settings"])


@pytest.fixture
def prepared_inputs(tmp_path, request):
    if not NODE or not LIBRARY.is_file():
        pytest.skip("explicit local tools required")
    m = api()
    doc, binary, _ = fixture_scene()
    src = tmp_path / "source"
    src.mkdir()
    (src / "input.glb").write_bytes(encode(doc, binary))
    (src / "protection.json").write_text(json.dumps({"schema": m.PROTECTION_SCHEMA, "source_sha256": sha256_file(src / "input.glb"), "face_ids": [0, 1]}))
    domain = getattr(request, "param", "geometry")
    seam_mask = empty_experimental_mask((doc,binary,None)) if domain==m.EXPERIMENT_DOMAIN else None
    settings=m.Settings(20, target_error=1,preserve_uv_boundaries=domain == "uv_chart", solver_domain=domain,
                        seam_mask_sha256=digest(json.dumps(seam_mask).encode()) if seam_mask is not None else None)
    (src / "settings.json").write_text(json.dumps(settings.to_document()))
    (src / "review.png").write_bytes(b"synthetic fixture review")
    sources = [{"role": role, "source": p} for role, p in {
        "scene": src / "input.glb", "protection": src / "protection.json", "settings": src / "settings.json",
        "runner": m.RUNNER, "library": LIBRARY, "package": LIBRARY.with_name("package.json"), "target_board": src / "review.png"}.items()]
    if seam_mask is not None:
        (src/'seam-mask.json').write_text(json.dumps(seam_mask))
        sources.append({'role':'seam_mask','source':src/'seam-mask.json'})
    version = subprocess.run([NODE, "--version"], capture_output=True, text=True).stdout.strip()[1:]
    pin = ToolPin(capability=m.CAPABILITY, configured=True, exe=Path(NODE), required_version=version,
                  version_args=("--version",), version_pattern=r"^v(\d+\.\d+\.\d+)\s*$", mode="UNATTENDED",
                  use_scope="EVALUATION_ONLY", technology_id="meshoptimizer", exe_sha256=sha256_file(NODE))
    operation = {"operation_id": "js-evaluation", "avatar_id": "synthetic", "mission_id": "synthetic-test",
                 "lineage_id": "synthetic-test", "candidate_id": "synthetic-test", "parent_candidate_sha256": sha256_file(src / "input.glb"),
                 "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED", "units": "METERS", "tool_capability": m.CAPABILITY,
                 "tool_version_required": version, "permitted_changes": ["TOPOLOGY"], "frozen_properties": ["VERTEX_ORDER"]}
    exchange = build_exchange(tmp_path, operation, sources, tmp_path / "packages" / "js-evaluation" / "exchange")
    # Reuse the repo's registry test fixture structure, not live registry state.
    helper_spec = importlib.util.spec_from_file_location("gateway_test_helpers", Path(__file__).with_name("test_gateway.py"))
    helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper)
    registry = helper._registry(tmp_path)
    reg = json.loads(registry.read_text())
    record = reg["technologies"].pop("fake-tool")
    record.update(technology_id="meshoptimizer", pinned_version="1.2.0")
    reg["technologies"]["meshoptimizer"] = record
    registry.write_text(json.dumps(reg))
    return m, exchange, pin, registry


def prepare_it(tmp_path, inputs, **kwargs):
    m, exchange, pin, registry = inputs
    return m.prepare(tmp_path, exchange.manifest_path, kwargs.pop("pin", pin), attempt_id="trial",
                     library_sha256=m.LIBRARY_SHA256, runner_sha256=sha256_file(m.RUNNER), registry_path=registry, **kwargs)


@pytest.mark.parametrize("prepared_inputs", ["geometry", "uv_chart", "geometry_seam_experiment"], indirect=True)
def test_real_prepare_binds_node_library_and_runner_then_verifies_unsealed_attempt(tmp_path, prepared_inputs, monkeypatch):
    m, exchange, pin, _ = prepared_inputs
    monkeypatch.setenv("NODE_OPTIONS", "--definitely-not-a-node-option")
    prepared = prepare_it(tmp_path, prepared_inputs)
    plan = invocation.load_plan(tmp_path, tmp_path / prepared["attempt_path"])
    assert plan.capability == "meshoptimizer-js"
    assert plan.executable.sha256 == sha256_file(NODE) != m.LIBRARY_SHA256
    expected=set(m.ROLES.values()) | ({'seam_mask'} if '--seam-mask' in plan.argv else set())
    assert set(r.role for r in plan.inputs) == expected
    assert "NODE_OPTIONS" not in plan.environment_allowlist and "PATH" not in plan.environment_allowlist
    result = gateway.attempt(tmp_path, tmp_path / prepared["attempt_path"])
    assert result["exit_code"] == 0, result
    assert m.verify_from_attempt(tmp_path, tmp_path / prepared["attempt_path"])["acceptance_gate"] is False
    assert not (tmp_path / prepared["attempt_path"] / "return.json").exists()
    manifest = json.loads(exchange.manifest_path.read_text())
    manifest["avatar_id"] = "substituted-after-run"
    exchange.manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DccContractError, match="exchange"):
        m.verify_from_attempt(tmp_path, tmp_path / prepared["attempt_path"])


def test_prepare_refuses_not_ready_before_creating_attempt(tmp_path, prepared_inputs):
    from dataclasses import replace
    m, exchange, pin, _ = prepared_inputs
    doc = json.loads(exchange.manifest_path.read_text())
    doc["tool_version_required"] = "0.0.1"
    exchange.manifest_path.write_text(json.dumps(doc))
    with pytest.raises(DccContractError, match="READY"):
        prepare_it(tmp_path, prepared_inputs, pin=replace(pin, required_version="0.0.1"))
    assert not (exchange.root.parent / "attempts").exists()


def test_prepare_refuses_substituted_fixed_runner(tmp_path, prepared_inputs):
    m, exchange, _, _ = prepared_inputs
    exchange.file("runner").write_text("throw new Error('substituted')")
    with pytest.raises(DccContractError):
        prepare_it(tmp_path, prepared_inputs)
    assert not (exchange.root.parent / "attempts").exists()


@pytest.mark.parametrize("key,value", [("tool_capability", "other-tool"), ("tool_version_required", "1.2.0"), ("parent_candidate_sha256", "c" * 64)])
def test_prepare_refuses_contradictory_exchange_authority(tmp_path, prepared_inputs, key, value):
    _, exchange, _, _ = prepared_inputs
    doc = json.loads(exchange.manifest_path.read_text())
    doc[key] = value
    exchange.manifest_path.write_text(json.dumps(doc))
    with pytest.raises(DccContractError, match="exchange"):
        prepare_it(tmp_path, prepared_inputs)
    assert not (exchange.root.parent / "attempts").exists()


@pytest.mark.parametrize("bad", [[0, 0, 1], [0, 1, 500]])
def test_runner_refuses_degenerate_and_out_of_bounds_indices(run_case, bad):
    doc, binary, faces = fixture_scene()
    begin = doc["bufferViews"][3]["byteOffset"]
    binary = binary[:begin] + struct.pack("<III", *bad) + binary[begin + 12:]
    done, _, out, _, _, _ = run_case(scene=(doc, binary, faces))
    assert done.returncode != 0
    assert "degenerate" in done.stderr or "range" in done.stderr
    assert not out.exists()


def test_preservation_verifier_rejects_changed_attribute_even_with_updated_output_hash(run_case):
    done, source, out, report, _, paths = run_case()
    assert done.returncode == 0
    doc, binary = gltfcheck.load_document(out)
    changed = bytearray(binary[0])
    changed[0] ^= 1
    out.write_bytes(encode(doc, bytes(changed)))
    row = json.loads(report.read_text())
    row["output_sha256"] = sha256_file(out)
    report.write_text(json.dumps(row))
    with pytest.raises(DccContractError, match="BIN bytes"):
        api().verify_files(source, out, report, paths["protection"], paths["settings"])


@pytest.mark.parametrize("copies", [4, 25])
def test_duplicate_diagnostic_counts_all_pairs_and_caps_details(tmp_path, copies):
    if not NODE:
        pytest.skip("Node required")
    runner = api().RUNNER.as_uri()
    script = tmp_path / "duplicate-control.mjs"
    script.write_text(
        "import {validateIndices} from " + json.dumps(runner) + ";\n"
        "const indices = new Uint32Array(" + json.dumps([v for i in range(copies) for v in ((0, 1, 2) if i % 2 == 0 else (2, 0, 1))]) + ");\n"
        "try { validateIndices(indices,new Float32Array([0,0,0,1,0,0,0,1,0]),'output'); }\n"
        "catch(e) { console.log(JSON.stringify({message:e.message,diagnostic:e.diagnostic})); process.exitCode=1; }\n")
    done = subprocess.run([NODE, str(script)], capture_output=True, text=True)
    assert done.returncode == 1
    row = json.loads(done.stdout)
    assert "duplicate triangle" in row["message"]
    report = row.get("diagnostic")
    assert isinstance(report, dict), "refusal must expose source-index duplicate details"
    assert report["status"] == "REFUSED" and report["acceptance_gate"] is False
    assert report["context"] == "output"
    assert report["duplicate_kind"] == "SAME_UNORDERED_SOURCE_VERTEX_INDICES"
    expected_pairs = copies * (copies - 1) // 2
    assert report["total_pair_count"] == expected_pairs
    assert report["reported_pair_count"] == min(256, expected_pairs)
    assert report["truncated"] == (expected_pairs > 256)
    pairs = report["pairs"]
    assert len({tuple(p["rows"]) for p in pairs}) == len(pairs)
    for pair in pairs:
        first, second = pair["rows"]
        assert 0 <= first < second < copies
        assert pair["source_vertex_triples"] == [([0, 1, 2] if i % 2 == 0 else [2, 0, 1]) for i in (first, second)]


def test_cli_duplicate_refusal_emits_json_to_stderr_and_no_glb(run_case):
    doc, binary, faces = fixture_scene()
    begin = doc["bufferViews"][3]["byteOffset"]
    binary = binary[:begin + 12] + binary[begin:begin + 12] + binary[begin + 24:]
    done, _, out, report, _, _ = run_case(scene=(doc, binary, faces))
    assert done.returncode == 1
    assert not out.exists() and not report.exists()
    lines = [json.loads(line) for line in done.stderr.splitlines() if line.startswith('{')]
    assert len(lines) == 1, done.stderr
    assert lines[0]["context"] == "input"
    assert lines[0]["total_pair_count"] == 1
    assert lines[0]["pairs"][0]["rows"] == [0, 1]


def run_geometry_check(tmp_path, positions, faces):
    if not NODE:
        pytest.skip("Node required")
    script = tmp_path / "geometric-control.mjs"
    script.write_text("import {validateGeometricTopology} from " + json.dumps(api().RUNNER.as_uri()) + ";\n"
        "try { console.log(JSON.stringify(validateGeometricTopology(new Uint32Array(" + json.dumps(np.asarray(faces).reshape(-1).tolist()) + "),new Float32Array(" + json.dumps(np.asarray(positions).reshape(-1).tolist()) + "),'output'))); }\n"
        "catch(e) { console.log(JSON.stringify(e.diagnostic)); process.exitCode=1; }\n")
    done = subprocess.run([NODE, str(script)], capture_output=True, text=True)
    assert done.returncode == 1, done.stderr
    return json.loads(done.stdout)


def test_actual_eight_face_incidence_repro_refused_by_both_checkers(tmp_path):
    # Exact face extract from source-index-preserving candidate c5e200fb...;
    # original repro JSON SHA54796338d17ac9ee4e77f26b9e86a2ee611fb474b16c45578c641ccd28c3ca4a.
    # This runs incidence checks only: no library, simplification or model write.
    p = [[-.1194550022482872,-.8418920040130615,-.03053100034594536],
         [-.11907999962568283,-.8406760096549988,-.03034299984574318],
         [-.11986099928617477,-.8398709893226624,-.03032599948346615],
         [-.1190129965543747,-.8407250046730042,-.03115300089120865],
         [-.11907800287008286,-.8388199806213379,-.03025900013744831],
         [-.11907999962568283,-.8406760096549988,-.03034299984574318],
         [-.1190129965543747,-.8407250046730042,-.03115300089120865],
         [-.1190129965543747,-.8407250046730042,-.03115300089120865],
         [-.1184530034661293,-.8407250046730042,-.03115300089120865],
         [.0720679983496666,.6476330161094666,-.07174000144004822],
         [.07434199750423431,.646606981754303,-.0702349990606308],
         [.07434199750423431,.646606981754303,-.0702349990606308],
         [.07466799765825272,.6459640264511108,-.06909999996423721],
         [.07519800215959549,.6465610265731812,-.0702349990606308],
         [.07509999722242355,.6467360258102417,-.06844799965620041],
         [.0751200020313263,.645829975605011,-.07028599828481674],
         [.0751200020313263,.645829975605011,-.07028599828481674]]
    f = [[5,7,8],[2,5,6],[0,3,1],[5,4,6],[11,16,14],[9,10,15],[11,12,16],[10,13,15]]
    js_report = run_geometry_check(tmp_path, p, f)
    with pytest.raises(DccContractError) as error:
        api().geometric_topology(f, p, context="output")
    py_report = error.value.diagnostic
    assert js_report["counts"] == py_report["counts"]
    assert js_report["counts"]["overused_edges"] == 2
    assert js_report["counts"]["duplicate_face_pairs"] == 0
    assert js_report["counts"]["boundary_edges"] > 0
    assert sorted(e["incident_face_count"] for e in js_report["overused_edges"]) == [4,4]


def test_geometric_diagnostics_are_bounded_and_both_count_every_overused_edge(tmp_path):
    positions, faces = [], []
    for group in range(257):
        start = len(positions)
        positions.extend([[x + group*3, y, z] for x,y,z in GEOMETRIC_POSITIONS])
        faces.extend([[start+v for v in f] for f in [[0,1,2],[3,4,5],[6,7,8]]])
    js_report = run_geometry_check(tmp_path, positions, faces)
    with pytest.raises(DccContractError) as error:
        api().geometric_topology(faces, positions, context="output")
    for report in (js_report, error.value.diagnostic):
        assert report["counts"]["overused_edges"] == 257
        assert len(report["overused_edges"]) == 256
        assert report["truncated"] is True


def test_geometric_degenerate_different_indices_are_refused_by_both(tmp_path):
    positions, faces = [[0,0,0],[-0.0,0,0],[1,0,0]], [[0,1,2]]
    js_report = run_geometry_check(tmp_path, positions, faces)
    with pytest.raises(DccContractError) as error:
        api().geometric_topology(faces, positions, context="output")
    assert js_report["counts"]["degenerate_faces"] == error.value.diagnostic["counts"]["degenerate_faces"] == 1


def run_uv_check(tmp_path, source, output, uv):
    if not NODE:
        pytest.skip("Node required")
    script = tmp_path / "uv-control.mjs"
    arguments = ",".join("new " + kind + "(" + json.dumps(np.asarray(value).reshape(-1).tolist()) + ")"
                         for kind, value in (("Uint32Array", source), ("Uint32Array", output), ("Float32Array", uv)))
    script.write_text("import {validateUVOrientation} from " + json.dumps(api().RUNNER.as_uri()) + ";\n"
        "try { console.log(JSON.stringify(validateUVOrientation(" + arguments + ",'output'))); }\n"
        "catch(e) { console.log(JSON.stringify(e.diagnostic)); process.exitCode=1; }\n")
    done = subprocess.run([NODE, str(script)], capture_output=True, text=True)
    assert done.stdout.strip(), done.stderr
    # JS JSON numbers use IEEE-754 even when their spelling has no decimal.
    return done.returncode, json.loads(done.stdout, parse_int=float)


@pytest.mark.parametrize("output, finding", [([[0,2,1]], "reversed_triangles"), ([[0,1,3]], "new_degenerate_triangles")])
def test_uv_guard_rejects_new_reversal_and_collapse_with_original_render_indices(tmp_path, output, finding):
    uv = [[0,0],[1,0],[0,1],[2,0]]
    source = [[0,1,2],[1,3,2]]
    code, js = run_uv_check(tmp_path, source, output, uv)
    assert code == 1
    with pytest.raises(DccContractError, match="UV orientation") as caught:
        api().uv_orientation(source, output, uv, context="output")
    for report in (js, caught.value.diagnostic):
        assert report["status"] == "REFUSED" and report["acceptance_gate"] is False
        assert report["counts"][finding] == 1
        assert report["examples"][0]["source_vertex_triple"] == output[0]
        assert report["examples"][0]["corner_source_sign_masks"] == [2,2,2]


@pytest.mark.parametrize("uv,source,output,status,ambiguous", [
    # Separate render indices preserve two legitimately mirrored UV charts.
    ([[0,0],[1,0],[0,1],[0,0],[0,1],[1,0]], [[0,1,2],[3,4,5]], [[0,1,2],[3,4,5]], "NO_NEW_UV_ORIENTATION_DEFECT_DETECTED", 0),
    # Mixed orientation sharing a render vertex is not assigned a guessed chart.
    ([[0,0],[1,0],[0,1],[0,-1]], [[0,1,2],[0,1,3]], [[0,1,2]], "UNVERIFIED_AMBIGUOUS", 1),
    # Preserving an existing zero UV face is not a new degeneration.
    ([[0,0],[1,0],[2,-0.0]], [[0,1,2]], [[0,1,2]], "UNVERIFIED_AMBIGUOUS", 1),
    # Previously unused render vertices have no source-relative authority.
    ([[0,0],[1,0],[0,1],[1,1]], [[0,1,2]], [[0,1,3]], "UNVERIFIED_AMBIGUOUS", 1),
])
def test_uv_guard_preserves_mirrored_charts_and_labels_ambiguity(tmp_path, uv, source, output, status, ambiguous):
    code, js = run_uv_check(tmp_path, source, output, uv)
    py = api().uv_orientation(source, output, uv, context="output")
    assert code == 0 and js == py
    assert js["status"] == status
    assert js["counts"]["ambiguous_triangles"] == ambiguous


def test_uv_guard_rejects_clear_new_zero_even_with_mixed_incident_source_signs(tmp_path):
    uv = [[0,0],[1,0],[0,1],[0,-1]]
    source, output = [[0,1,2],[0,1,3]], [[0,2,3]]
    code, js = run_uv_check(tmp_path, source, output, uv)
    assert code == 1 and js["counts"]["new_degenerate_triangles"] == 1
    with pytest.raises(DccContractError):
        api().uv_orientation(source, output, uv)


def test_uv_diagnostics_count_all_defects_but_bound_examples(tmp_path):
    uv = [[0,0],[1,0],[0,1]]
    source, output = [[0,1,2]], [[0,2,1]] * 257
    code, js = run_uv_check(tmp_path, source, output, uv)
    with pytest.raises(DccContractError) as caught:
        api().uv_orientation(source, output, uv)
    assert code == 1
    for report in (js, caught.value.diagnostic):
        assert report["counts"]["reversed_triangles"] == 257
        assert len(report["examples"]) == 256 and report["truncated"] is True


def test_independent_verifier_rejects_forged_success_with_reversed_uv_triangle(run_case):
    done, source, out, report, _, paths = run_case(ids=())
    assert done.returncode == 0, done.stderr
    doc, buffers = gltfcheck.load_document(out)
    binary = bytearray(buffers[0])
    start = doc["bufferViews"][-1]["byteOffset"]
    a,b,c = struct.unpack_from("<III", binary, start)
    struct.pack_into("<III", binary, start, a,c,b)
    out.write_bytes(encode(doc, bytes(binary)))
    row = json.loads(report.read_text())
    row["output_sha256"] = sha256_file(out)
    report.write_text(json.dumps(row))
    with pytest.raises(DccContractError, match="UV orientation"):
        api().verify_files(source, out, report, paths["protection"], paths["settings"])


def test_real_wasm_uv_fold_refuses_before_output_write(run_case):
    doc, binary, faces = fixture_scene()
    p = gltfcheck.read_accessor(doc, [binary], 0, "fixture")
    angle, radius = p[:,0] * (1.75 * np.pi), 0.2 + p[:,1]
    uv = np.column_stack((np.cos(angle)*radius, np.sin(angle)*radius)).astype("<f4")
    offset = doc["bufferViews"][2]["byteOffset"]
    binary = binary[:offset] + uv.tobytes() + binary[offset+uv.nbytes:]
    done, source, out, report, _, paths = run_case(ids=(), scene=(doc,binary,faces),
        settings=api().Settings(8,target_error=1,uv_weight=0).to_document())
    assert done.returncode == 1, "coarse geometry can pass while its unchanged UV rows form reversed triangles"
    assert not out.exists() and not report.exists()
    diagnostic = next(json.loads(line) for line in done.stderr.splitlines() if line.startswith('{'))
    assert diagnostic["schema"] == "af-meshoptimizer-js-uv-orientation/1"
    assert diagnostic["counts"]["reversed_triangles"] > 0
    assert diagnostic["source_sha256"] == sha256_file(source)
    assert diagnostic["settings_sha256"] == sha256_file(paths["settings"])
    assert diagnostic["output_glb_written"] is False


def test_uv_exact_sign_resolves_float32_cancellation_without_false_degeneracy(tmp_path):
    # IEEE float64 determinant rounds this to zero; exact float32 inputs have
    # positive double area 2**61 - 1. A threshold-based zero test is wrong.
    uv, source = [[2**60,2**60],[0,1],[1,0]], [[0,1,2]]
    code, js = run_uv_check(tmp_path, source, source, uv)
    py = api().uv_orientation(source, source, uv)
    assert code == 0 and js == py
    assert js["counts"]["source_positive"] == 1
    assert js["counts"]["output_degenerate"] == 0
    code, js = run_uv_check(tmp_path, source, [[0,2,1]], uv)
    assert code == 1 and js["counts"]["reversed_triangles"] == 1
    with pytest.raises(DccContractError) as caught:
        api().uv_orientation(source, [[0,2,1]], uv)
    assert js == caught.value.diagnostic
    assert js["examples"][0]["signed_double_area_approx"] == 0
    assert js["examples"][0]["observed_sign"] == -1


def test_uv_boundary_settings_are_explicit_versioned_and_legacy_is_disabled():
    m = api()
    current = m.Settings(20, preserve_uv_boundaries=True).to_document()
    assert current["schema"] == "af-meshoptimizer-js-settings/3"
    assert m.Settings.from_document(current).preserve_uv_boundaries is True
    assert m.Settings(20).preserve_uv_boundaries is False
    legacy = {k:v for k,v in current.items() if k not in ("preserve_uv_boundaries", "solver_domain", "position_weight")}
    legacy["schema"] = "af-meshoptimizer-js-settings/1"
    assert m.Settings.from_document(legacy).preserve_uv_boundaries is False
    for bad in ({**legacy,"preserve_uv_boundaries":True},
                {**current,"preserve_uv_boundaries":1},
                {k:v for k,v in current.items() if k != "preserve_uv_boundaries"},
                {**current,"ignored_flag":True}):
        with pytest.raises(DccContractError):
            m.Settings.from_document(bad)


@pytest.mark.parametrize("legacy", [False, 1, 2])
def test_real_wasm_legacy_and_current_disabled_boundary_setting(run_case, legacy):
    settings = api().Settings(20, target_error=1).to_document()
    if legacy:
        if legacy == 1:
            settings.pop("preserve_uv_boundaries", None)
        settings.pop("solver_domain", None)
        settings.pop("position_weight", None)
        settings["schema"] = f"af-meshoptimizer-js-settings/{legacy}"
    done, source, out, report, _, paths = run_case(settings=settings)
    assert done.returncode == 0, done.stderr
    result = api().verify_files(source,out,report,paths["protection"],paths["settings"])
    assert result["uv_boundary_preservation"] == {
        "schema":"af-meshoptimizer-js-uv-boundaries/1", "enabled":False,
        "status":"DISABLED", "acceptance_gate":False}


def run_boundary_check(tmp_path, source, output, positions):
    if not NODE:
        pytest.skip("Node required")
    script = tmp_path / "uv-boundary-control.mjs"
    arguments = ",".join("new " + kind + "(" + json.dumps(np.asarray(value).reshape(-1).tolist()) + ")"
                         for kind, value in (("Uint32Array",source),("Uint32Array",output),("Float32Array",positions)))
    script.write_text("import {validateUVBoundaries} from " + json.dumps(api().RUNNER.as_uri()) + ";\n"
        "try { console.log(JSON.stringify(validateUVBoundaries(" + arguments + ",'output'))); }\n"
        "catch(e) { console.log(JSON.stringify(e.diagnostic)); process.exitCode=1; }\n")
    done = subprocess.run([NODE,str(script)], capture_output=True,text=True)
    assert done.stdout.strip(), done.stderr
    return done.returncode,json.loads(done.stdout)


@pytest.mark.parametrize("source,output,finding", [
    ([[0,1,2],[0,2,3]], [[0,1,2]], "missing_edges"),
    ([[0,1,2]], [[0,2,1]], "reversed_edges"),
    ([[0,1,2]], [[0,1,2],[1,0,3]], "nonboundary_edges"),
])
def test_uv_boundary_guard_refuses_loss_reversal_or_interior_edge(tmp_path,source,output,finding):
    positions=[[0,0,0],[1,0,0],[1,1,0],[0,1,0]]
    code,js=run_boundary_check(tmp_path,source,output,positions)
    with pytest.raises(DccContractError,match="UV boundary") as caught:
        api().uv_boundaries(source,output,positions)
    assert code == 1 and js == caught.value.diagnostic
    assert js["counts"][finding] > 0
    assert js["status"] == "REFUSED" and js["acceptance_gate"] is False
    assert js["examples"][0]["source_edge"]


def test_uv_boundary_guard_allows_new_interior_diagonal(tmp_path):
    positions=[[0,0,0],[1,0,0],[1,1,0],[0,1,0]]
    source,output=[[0,1,2],[0,2,3]],[[0,1,3],[1,2,3]]
    code,js=run_boundary_check(tmp_path,source,output,positions)
    assert code == 0 and js == api().uv_boundaries(source,output,positions)
    assert js["counts"]["source_boundary_edges"] == js["counts"]["preserved_edges"] == 4


def test_real_wasm_locks_uv_seams_even_on_closed_geometric_source(run_case):
    # Closed tetrahedron, with its base a separate UV wedge. Vertex 7 is an
    # unused seam-equivalent at signed zero: it must lock by exact POSITION.
    positions=[[0,0,0],[1,0,0],[0,1,0],[0,0,1],[-0.0,0,0],[0,1,0],[1,0,0],[0,-0.0,0]]
    faces=[[4,5,6],[0,1,3],[1,2,3],[2,0,3]]
    settings=api().Settings(4, preserve_uv_boundaries=True).to_document()
    done,source,out,report,_,paths=run_case(ids=(),scene=small_scene(positions,faces),settings=settings)
    assert done.returncode == 0, done.stderr
    result=api().verify_files(source,out,report,paths["protection"],paths["settings"])
    assert result["source_topology"]["boundary_edges"] == 0
    b=result["uv_boundary_preservation"]
    assert b["status"] == "PRESERVED"
    assert b["counts"]["source_boundary_edges"] == 6
    assert b["counts"]["source_boundary_vertices"] == 6
    assert b["counts"]["boundary_locked_render_vertices"] == result["locked_render_vertices"] == 7
    assert b["counts"]["boundary_locked_positions"] == result["locked_positions"] == 3
    assert result["frozen_triangles"] == 0


def test_real_wasm_boundary_lock_reports_shortfall_without_forcing_budget(run_case):
    settings=api().Settings(2,target_error=1,preserve_uv_boundaries=True).to_document()
    done,source,out,report,_,paths=run_case(ids=(),settings=settings)
    assert done.returncode == 0,done.stderr
    result=api().verify_files(source,out,report,paths["protection"],paths["settings"])
    assert result["uv_boundary_preservation"]["counts"]["preserved_edges"] == 20
    assert result["locked_render_vertices"] == 20
    assert result["actual_triangles"] > 2
    assert result["target_shortfall"] == result["actual_triangles"]-2


def test_independent_boundary_verifier_refuses_forged_missing_original_edge(run_case):
    done,source,out,report,_,paths=run_case(ids=(),settings=api().Settings(50,preserve_uv_boundaries=True).to_document())
    assert done.returncode == 0,done.stderr
    doc,buffers=gltfcheck.load_document(out)
    binary=bytearray(buffers[0]); start=doc["bufferViews"][-1]["byteOffset"]
    # Remove first triangle while preserving the original BIN prefix. The
    # remaining grid is geometrically clean and has unchanged UV signs.
    del binary[start:start+12]
    doc["buffers"][0]["byteLength"]-=12
    doc["bufferViews"][-1]["byteLength"]-=12
    doc["accessors"][-1]["count"]-=3
    out.write_bytes(encode(doc,bytes(binary)))
    row=json.loads(report.read_text()); row["output_sha256"]=sha256_file(out)
    report.write_text(json.dumps(row))
    with pytest.raises(DccContractError,match="UV boundary"):
        api().verify_files(source,out,report,paths["protection"],paths["settings"])


def test_uv_boundary_diagnostics_count_every_lost_edge_and_cap_examples(tmp_path):
    positions,source=[],[]
    for i in range(90):
        n=len(positions); positions.extend([[i*2,0,0],[i*2+1,0,0],[i*2,1,0]])
        source.append([n,n+1,n+2])
    code,js=run_boundary_check(tmp_path,source,source[:1],positions)
    with pytest.raises(DccContractError) as caught:
        api().uv_boundaries(source,source[:1],positions)
    assert code == 1 and js == caught.value.diagnostic
    assert js["counts"]["missing_edges"] == 267
    assert len(js["examples"]) == 256 and js["truncated"] is True


@pytest.mark.parametrize("mode", ["legacy_extra_flag","missing_v2_flag","integer_flag","unknown_flag"])
def test_runner_refuses_ambiguous_boundary_setting_schema_without_output(run_case,mode):
    settings=api().Settings(20,preserve_uv_boundaries=True).to_document()
    if mode == "legacy_extra_flag": settings["schema"]="af-meshoptimizer-js-settings/1"
    if mode == "missing_v2_flag": del settings["preserve_uv_boundaries"]
    if mode == "integer_flag": settings["preserve_uv_boundaries"]=1
    if mode == "unknown_flag": settings["ignore_me"]=True
    done,_,out,report,_,_=run_case(settings=settings)
    assert done.returncode == 1 and "settings" in done.stderr
    assert not out.exists() and not report.exists()


def test_independent_verifier_rejects_forged_boundary_measurement(run_case):
    done,source,out,report,_,paths=run_case(settings=api().Settings(20,preserve_uv_boundaries=True).to_document())
    assert done.returncode == 0,done.stderr
    row=json.loads(report.read_text())
    row["uv_boundary_preservation"]["counts"]["preserved_edges"]+=1
    report.write_text(json.dumps(row))
    with pytest.raises(DccContractError,match="report"):
        api().verify_files(source,out,report,paths["protection"],paths["settings"])


def test_real_wasm_reduces_closed_cube_while_preserving_all_uv_wedge_edges(run_case):
    doc,binary,base_faces=fixture_scene()
    uv=gltfcheck.read_accessor(doc,[binary],2,"fixture").astype("<f4")
    p,n,f=[],[],[]
    for origin,u,v in [([0,0,0],[0,1,0],[1,0,0]),([0,0,1],[1,0,0],[0,1,0]),
                       ([0,0,0],[1,0,0],[0,0,1]),([0,1,0],[0,0,1],[1,0,0]),
                       ([0,0,0],[0,0,1],[0,1,0]),([1,0,0],[0,1,0],[0,0,1])]:
        p.append(np.asarray(origin)+uv[:,0,None]*u+uv[:,1,None]*v)
        n.append(np.tile(np.cross(u,v),(len(uv),1)))
        f.append(base_faces+(len(f)*len(uv)))
    faces=np.concatenate(f).astype("<u4")
    arrays=[np.concatenate(p).astype("<f4"),np.concatenate(n).astype("<f4"),np.tile(uv,(6,1)),faces.reshape(-1)]
    binary=b""
    for i,arr in enumerate(arrays):
        doc["bufferViews"][i].update(byteOffset=len(binary),byteLength=arr.nbytes)
        doc["accessors"][i]["count"]=len(arr); binary+=arr.tobytes()
    doc["bufferViews"][4].update(byteOffset=len(binary),byteLength=4)
    binary+=b"img!";doc["buffers"][0]["byteLength"]=len(binary)
    settings=api().Settings(12,target_error=1,normal_weight=.5,uv_weight=10,preserve_uv_boundaries=True).to_document()
    done,source,out,report,_,paths=run_case(ids=(),scene=(doc,binary,faces),settings=settings)
    assert done.returncode == 0,done.stderr
    result=api().verify_files(source,out,report,paths["protection"],paths["settings"])
    assert result["source_topology"]["boundary_edges"] == 0
    assert 12 < result["actual_triangles"] < result["input_triangles"] == 300
    assert result["uv_boundary_preservation"]["counts"]["source_boundary_edges"] == 120
    assert result["uv_boundary_preservation"]["counts"]["preserved_edges"] == 120
    assert result["locked_render_vertices"] == 120


def uv_mode_settings(target=16, **kwargs):
    return api().Settings(target, target_error=1, preserve_uv_boundaries=True,
                          solver_domain="uv_chart", **kwargs).to_document()


def stacked_grid_scene(*, duplicate_uv=False):
    doc, binary, faces = fixture_scene()
    p, n, uv = [gltfcheck.read_accessor(doc, [binary], i, "fixture").astype("<f4") for i in range(3)]
    positions = np.vstack((p, p + [0, 0, 1])).astype("<f4")
    normals, uvs = np.vstack((n, n)), np.vstack((uv, uv))
    if duplicate_uv:
        uvs[14] = uvs[7]
    indices = np.vstack((faces, faces + len(p))).astype("<u4")
    raw = b""
    for i, arr in enumerate((positions, normals, uvs, indices.reshape(-1))):
        doc["bufferViews"][i].update(byteOffset=len(raw), byteLength=arr.nbytes)
        doc["accessors"][i]["count"] = len(arr)
        raw += arr.tobytes()
    doc["bufferViews"][4].update(byteOffset=len(raw), byteLength=4)
    raw += b"img!"
    doc["buffers"][0]["byteLength"] = len(raw)
    return doc, raw, indices


def test_uv_chart_settings_explicit_schema_and_legacy_geometry():
    m = api()
    current = uv_mode_settings(position_weight=2)
    assert current["schema"] == "af-meshoptimizer-js-settings/3"
    assert m.Settings.from_document(current).solver_domain == "uv_chart"
    assert m.Settings.from_document(current).position_weight == 2
    for version in (1, 2):
        legacy = {k:v for k,v in current.items() if k not in ("solver_domain", "position_weight")}
        legacy["schema"] = f"af-meshoptimizer-js-settings/{version}"
        if version == 1:
            del legacy["preserve_uv_boundaries"]
        parsed = m.Settings.from_document(legacy)
        assert parsed.solver_domain == "geometry"
        with pytest.raises(DccContractError):
            m.Settings.from_document({**legacy, "solver_domain":"uv_chart"})
    for change in ({"preserve_uv_boundaries":False}, {"solver_domain":"uv"},
                   {"position_weight":True}, {"position_weight":101},
                   {"position_weight":float("nan")}):
        with pytest.raises(DccContractError):
            m.Settings.from_document({**current, **change})


def test_real_wasm_uv_chart_reduces_prior_fold_and_requires_surface_postflight(run_case):
    doc, binary, faces = fixture_scene()
    p = gltfcheck.read_accessor(doc, [binary], 0, "fixture")
    angle, radius = p[:,0] * (1.75*np.pi), .2+p[:,1]
    uv = np.column_stack((np.cos(angle)*radius, np.sin(angle)*radius)).astype("<f4")
    view = doc["bufferViews"][2]
    start = view["byteOffset"]
    binary = binary[:start] + uv.tobytes() + binary[start+view["byteLength"]:]
    done, source, out, report, _, paths = run_case(ids=(), scene=(doc,binary,faces), settings=uv_mode_settings(8))
    assert done.returncode == 0, done.stderr
    # The local UV constraint works, but this deliberately severe reduction
    # changes the original UV-to-XYZ correspondence. A clean runner report
    # alone must not pass the integrated source-surface postflight.
    row = json.loads(report.read_text())
    assert 8 < row["actual_triangles"] < 50
    assert row["uv_orientation"]["counts"]["reversed_triangles"] == 0
    assert row["solver_domain"] == "uv_chart" and row["uv_weight_usage"] == "UNUSED"
    assert row["source_surface_postflight"] == "UV_CHART_REQUIRES_SOURCE_SURFACE_POSTFLIGHT"
    assert row["library_result_error"] is None and row["library_scale"] is None
    assert row["charts"][0]["library_result_error"] >= 0
    assert row["charts"][0]["error_domain"] == "CHART_UV_RELATIVE_PLUS_WEIGHTED_NORMALIZED_XYZ_NORMAL"
    assert row["acceptance_gate"] is False
    with pytest.raises(DccContractError, match="SURFACE_DISTANCE"):
        api().verify_files(source,out,report,paths["protection"],paths["settings"])


def test_real_wasm_uv_chart_stacked_identity_global_frozen_prefix_and_targets(run_case):
    scene = stacked_grid_scene()
    done, source, out, report, faces, paths = run_case(ids=(0,50), scene=scene, settings=uv_mode_settings())
    assert done.returncode == 0, done.stderr
    row = api().verify_files(source,out,report,paths["protection"],paths["settings"])
    assert len(row["charts"]) == 2
    surface = row["independent_source_surface_postflight"]
    assert surface["status"] == "LOCAL_SURFACE_CHECKS_PASSED"
    assert surface["planar_verification"]["changed_charts_verified"] == 2
    d, buffers = gltfcheck.load_document(out)
    indices = api()._indices(d,buffers[0])
    assert np.array_equal(indices[:2],faces[[0,50]])
    assert all(np.all(f < 36) or np.all(f >= 36) for f in indices)
    assert sum(c["target_complement_triangles"] for c in row["charts"]) == 14
    for number,c in enumerate(row["charts"]):
        assert c["source_face_ids_sha256"] == digest(np.arange(number*50,(number+1)*50,dtype="<u4").tobytes())
        assert c["source_vertex_ids_sha256"] == digest(np.arange(number*36,(number+1)*36,dtype="<u4").tobytes())
        assert c["input_triangles"] == 50 and c["frozen_triangles"] == 1
        assert 0 < c["output_complement_triangles"] < 49
        assert c["retained_reason"] is None
    assert row["position_normalization"] == {"offset":[0,0,0],"span":1}


def test_real_wasm_uv_chart_retains_ambiguous_duplicate_uv_chart_only(run_case):
    done,source,out,report,faces,paths=run_case(ids=(),scene=stacked_grid_scene(duplicate_uv=True),settings=uv_mode_settings())
    assert done.returncode == 0,done.stderr
    row=api().verify_files(source,out,report,paths["protection"],paths["settings"])
    c=row["charts"]
    assert c[0]["retained_reason"] == "DUPLICATE_UV_IDENTITIES"
    assert c[0]["output_complement_triangles"] == 50
    assert c[0]["library_result_error"] is None
    assert c[1]["retained_reason"] is None and c[1]["output_complement_triangles"] < 50
    d,buffers=gltfcheck.load_document(out)
    assert np.array_equal(api()._indices(d,buffers[0])[:50],faces[:50])


@pytest.mark.parametrize("field",["source_face_ids_sha256","target_complement_triangles","locked_render_vertices","library_scale"])
def test_independent_uv_chart_report_verifier_refuses_false_chart_evidence(run_case,field):
    done,source,out,report,_,paths=run_case(ids=(),settings=uv_mode_settings())
    assert done.returncode == 0,done.stderr
    row=json.loads(report.read_text())
    row["charts"][0][field] = "forged" if field.endswith("sha256") else -1
    report.write_text(json.dumps(row))
    with pytest.raises(DccContractError):
        api().verify_files(source,out,report,paths["protection"],paths["settings"])


def test_independent_uv_chart_verifier_refuses_missing_postflight_warning(run_case):
    done,source,out,report,_,paths=run_case(ids=(),settings=uv_mode_settings())
    assert done.returncode == 0,done.stderr
    row=json.loads(report.read_text()); row.pop("source_surface_postflight")
    report.write_text(json.dumps(row))
    with pytest.raises(DccContractError):
        api().verify_files(source,out,report,paths["protection"],paths["settings"])


def test_real_wasm_uv_chart_global_xyz_lock_reaches_other_chart_interior(run_case):
    doc,binary,faces=stacked_grid_scene()
    positions=gltfcheck.read_accessor(doc,[binary],0,"fixture").astype("<f4")
    # Inclined first patch touches the second flat patch only at its corner,
    # which is an INTERIOR render vertex in the other chart, not a UV boundary.
    p=positions[:36].copy()
    positions[:36,:2]=p[:,:2]+np.float32(.4)
    positions[:36,2]=p[:,0]+p[:,1]
    positions[36:]=p
    assert np.array_equal(positions[0],positions[50])
    view=doc["bufferViews"][0]; start=view["byteOffset"]
    binary=binary[:start]+positions.tobytes()+binary[start+view["byteLength"]:]
    done,source,out,report,_,paths=run_case(ids=(0,),scene=(doc,binary,faces),settings=uv_mode_settings())
    assert done.returncode == 0,done.stderr
    row=api().verify_files(source,out,report,paths["protection"],paths["settings"])
    assert row["charts"][1]["locked_render_vertices"] == 21
    boundary=[36+y*6+x for y in range(6) for x in range(6) if x in (0,5) or y in (0,5)]
    expected=sorted([*boundary,50])
    assert row["charts"][1]["locked_source_vertex_ids_sha256"] == digest(np.asarray(expected,dtype="<u4").tobytes())
    d,buffers=gltfcheck.load_document(out)
    assert 50 in api()._indices(d,buffers[0])[1:]


@pytest.mark.parametrize("frozen",[(),(0,50)])
def test_real_wasm_uv_chart_minimum_nonempty_target_is_truthful_shortfall(run_case,frozen):
    target=max(1,len(frozen))
    done,source,out,report,_,paths=run_case(ids=frozen,scene=stacked_grid_scene(),settings=uv_mode_settings(target))
    assert done.returncode == 0,done.stderr
    row=api().verify_files(source,out,report,paths["protection"],paths["settings"])
    assert [c["target_complement_triangles"] for c in row["charts"]] == [1,1]
    assert row["target_shortfall"] == row["actual_triangles"]-target > 0


def test_real_wasm_uv_chart_all_frozen_calls_none_and_keeps_exact_prefix(run_case):
    done,source,out,report,faces,paths=run_case(ids=tuple(range(50)),settings=uv_mode_settings(50))
    assert done.returncode == 0,done.stderr
    row=api().verify_files(source,out,report,paths["protection"],paths["settings"])
    chart=row["charts"][0]
    assert chart["retained_reason"] == "ALL_FACES_FROZEN"
    assert chart["output_complement_triangles"] == chart["target_complement_triangles"] == 0
    assert chart["library_result_error"] is None and chart["library_scale"] is None
    d,buffers=gltfcheck.load_document(out)
    assert np.array_equal(api()._indices(d,buffers[0]),faces)


@pytest.mark.parametrize("mutation",[
    {"preserve_uv_boundaries":False},{"position_weight":True},{"position_weight":101},
    {"solver_domain":"uv"},{"schema":"af-meshoptimizer-js-settings/2"}])
def test_runner_refuses_unsupported_uv_chart_settings_before_output(run_case,mutation):
    done,_,out,report,_,_=run_case(settings={**uv_mode_settings(),**mutation})
    assert done.returncode == 1 and "settings" in done.stderr
    assert not out.exists() and not report.exists()


@pytest.mark.parametrize("counts,budget,expected",[
    ([0,1,9],5,[0,1,4]),([5,5,5],7,[3,2,2]),([2,2],0,[1,1]),
    ([0,0],0,[0,0]),([1,1],2,[1,1]),([3,7],10,[3,7])])
def test_uv_chart_target_apportionment_has_deterministic_capacity_and_ties(counts,budget,expected):
    assert api()._chart_targets(counts,budget) == expected


def locked_copy_fixture():
    # Reviewer counterexample: index7 is interior to chart2 and coincides in
    # XYZ with frozen index0. Index8 is an UNUSED coincident row and must be ignored.
    positions=np.asarray([[.5,.5,0],[.7,.5,1],[.5,.7,1],[0,0,0],[1,0,0],
                          [1,1,0],[0,1,0],[.5,.5,0],[.5,.5,0]],dtype="<f4")
    uv=np.asarray([[2,2],[3,2],[2,3],[0,0],[1,0],[1,1],[0,1],[.5,.5],[8,8]],dtype="<f4")
    before=np.asarray([[0,1,2],[3,4,7],[4,5,7],[5,6,7],[6,3,7]],dtype="<u4")
    after=np.asarray([[0,1,2],[3,4,5],[6,3,5]],dtype="<u4")
    doc,binary,faces=small_scene(positions,before)
    view=doc["bufferViews"][2]; start=view["byteOffset"]
    binary=binary[:start]+uv.tobytes()+binary[start+view["byteLength"]:]
    return (doc,binary,faces),positions,uv,before,after


def test_independent_uv_chart_verifier_refuses_forged_dropped_used_locked_copy(run_case):
    scene,positions,uv,before,after=locked_copy_fixture()
    done,source,out,report,_,paths=run_case(ids=(0,),scene=scene,settings=uv_mode_settings(3))
    assert done.returncode == 0,done.stderr
    m=api()
    original=m.verify_files(source,out,report,paths["protection"],paths["settings"])
    # The real WASM output preserves all used locks despite a requested reduction.
    assert original["actual_triangles"] == 5
    assert original["locked_render_vertices"] == 9  # includes unused row8
    assert original["locked_vertex_retention"]["source_used_locked_vertices"] == 8
    assert m.geometric_topology(after,positions)["overused_edges"] == 0
    assert m.uv_orientation(before,after,uv)["counts"]["reversed_triangles"] == 0
    assert m.uv_boundaries(before,after,positions)["status"] == "PRESERVED"
    d,buffers=gltfcheck.load_document(out)
    prefix=buffers[0][:d["bufferViews"][-1]["byteOffset"]]
    d["accessors"][-1]["count"]=after.size
    d["bufferViews"][-1]["byteLength"]=after.nbytes
    d["buffers"][0]["byteLength"]=len(prefix)+after.nbytes
    out.write_bytes(encode(d,prefix+after.tobytes()))
    # Forge every previous measurement truthfully: only the new retention
    # invariant distinguishes this UV/geometry/boundary-preserving substitution.
    row=json.loads(report.read_text())
    row.update(output_sha256=sha256_file(out),actual_triangles=3,target_shortfall=0,
               output_topology=m.geometric_topology(after,positions),
               uv_orientation=m.uv_orientation(before,after,uv))
    row.update(m._verify_chart_report(row,before,after,positions,uv,[0],
        {tuple(p) for p in positions},m.Settings.from_document(json.loads(paths["settings"].read_text()))))
    report.write_text(json.dumps(row))
    with pytest.raises(DccContractError,match="locked render") as caught:
        m.verify_files(source,out,report,paths["protection"],paths["settings"])
    assert caught.value.diagnostic["missing_render_ids"] == [7]


@pytest.mark.parametrize("large",[False,True])
def test_runner_locked_vertex_guard_refuses_missing_used_and_ignores_unused(tmp_path,large):
    if not NODE:
        pytest.skip("Node required")
    _,_,_,before,after=locked_copy_fixture()
    if large:
        before=np.arange(300,dtype="<u4").reshape(-1,3)
        after=before[:1]
    lock_count=301 if large else 9
    script=tmp_path/"lock-check.mjs"
    script.write_text("import {validateLockedVertices} from "+json.dumps(api().RUNNER.as_uri())+";\n"+
        "const input=new Uint32Array("+json.dumps(before.reshape(-1).tolist())+");\n"+
        "const output=new Uint32Array("+json.dumps(after.reshape(-1).tolist())+");\n"+
        f"const locks=new Uint8Array({lock_count}).fill(1);\n"+
        "validateLockedVertices(input,input,locks);\n"+
        "try {validateLockedVertices(input,output,locks);} catch(e) {console.log(JSON.stringify(e.diagnostic));process.exitCode=1;}\n")
    done=subprocess.run([NODE,str(script)],capture_output=True,text=True)
    assert done.returncode == 1 and done.stdout,done.stderr
    diagnostic=json.loads(done.stdout)
    assert diagnostic["missing_render_ids"] == (list(range(3,259)) if large else [7])
    assert diagnostic["source_used_locked_vertices"] == (300 if large else 8)
    assert diagnostic["missing_count"] == (297 if large else 1)
    assert diagnostic["truncated"] == large
    assert diagnostic["status"] == "REFUSED" and diagnostic["acceptance_gate"] is False
    api().locked_vertex_retention(before,before,np.ones(lock_count,dtype=bool))
    with pytest.raises(DccContractError) as caught:
        api().locked_vertex_retention(before,after,np.ones(lock_count,dtype=bool))
    assert caught.value.diagnostic == diagnostic


def opposite_ear_scene():
    # Two charts make a closed triangular bipyramid. Simplifying each to its
    # boundary triangle produces opposite coincident faces across the seam.
    p=np.asarray([[3,0,0],[4,0,0],[3,1,0],
        [0,0,0],[1,0,0],[0,1,0],[.25,.25,.001],
        [0,0,0],[1,0,0],[0,1,0],[.25,.25,-.001]],dtype="<f4")
    f=np.asarray([[0,1,2],[3,4,6],[4,5,6],[5,3,6],[8,7,10],[9,8,10],[7,9,10]],dtype="<u4")
    return small_scene(p,f)


def test_real_wasm_uv_chart_restores_opposite_seam_ears_without_solver_rerun(run_case):
    done,source,out,report,faces,paths=run_case(ids=(0,),scene=opposite_ear_scene(),settings=uv_mode_settings(3))
    assert done.returncode == 0,done.stderr
    row=api().verify_files(source,out,report,paths["protection"],paths["settings"])
    restoration=row["topology_restoration"]
    assert restoration["status"] == "RESTORED" and restoration["restored_chart_ids"] == [1,2]
    assert restoration["pass_count"] == 1 and restoration["proposal_triangles"] == 3
    assert row["actual_triangles"] == 7 and row["target_shortfall"] == 4
    assert row["source_surface_postflight"] == "UV_CHART_REQUIRES_SOURCE_SURFACE_POSTFLIGHT"
    d,b=gltfcheck.load_document(out)
    assert np.array_equal(api()._indices(d,b[0]),faces)
    for c in row["charts"][1:]:
        assert c["retained_reason"] == "GLOBAL_GEOMETRIC_TOPOLOGY_CONFLICT"
        assert c["attempted_complement_triangles"] == 1
        assert len(c["attempted_complement_indices"]) == 3
        assert c["output_complement_triangles"] == 3


@pytest.mark.parametrize("mutation",["payload","reason","history","attempted_hash"])
def test_independent_restoration_verifier_refuses_forged_evidence(run_case,mutation):
    done,source,out,report,_,paths=run_case(ids=(0,),scene=opposite_ear_scene(),settings=uv_mode_settings(3))
    assert done.returncode == 0,done.stderr
    row=json.loads(report.read_text())
    if mutation == "payload": row["charts"][1]["attempted_complement_indices"][0]=1000000
    if mutation == "reason": row["charts"][1]["retained_reason"]=None
    if mutation == "history": row["topology_restoration"]["restored_chart_ids"]=[1]
    if mutation == "attempted_hash": row["charts"][1]["attempted_indices_sha256"]="0"*64
    report.write_text(json.dumps(row))
    with pytest.raises(DccContractError):
        api().verify_files(source,out,report,paths["protection"],paths["settings"])


def run_restoration_check(tmp_path,positions,before,proposal,frozen=()):
    if not NODE:
        pytest.skip("Node required")
    script=tmp_path/"restoration.mjs"
    args=','.join('new '+kind+'('+json.dumps(np.asarray(value).reshape(-1).tolist())+')'
        for kind,value in [('Uint32Array',before),('Uint32Array',proposal),('Float32Array',positions)])
    script.write_text('import {restoreUVChartTopology} from '+json.dumps(api().RUNNER.as_uri())+';\n'+
        'const r=restoreUVChartTopology('+args+','+json.dumps(list(frozen))+');\n'+
        'console.log(JSON.stringify({indices:Array.from(r.indices),report:r.report}));\n')
    done=subprocess.run([NODE,str(script)],capture_output=True,text=True)
    assert done.returncode == 0,done.stderr
    return json.loads(done.stdout)


def test_topology_restoration_cascade_is_monotone_and_preserves_exact_sources(tmp_path):
    # A/B proposal first duplicates the outer ring. Restoring A introduces a
    # duplicate with C's proposed face; C's subdivided original then resolves it.
    p=[[0,0,0],[1,0,0],[0,1,0],[.25,.25,1],[.4,.1,.5],
       [0,0,0],[1,0,0],[0,1,0],[.25,.25,-1]]
    before=[[0,1,4],[1,3,4],[3,0,4],[1,2,3],[2,0,3],[6,5,8],[7,6,8],[5,7,8]]
    # T shares only one ring corner, so C does not already overuse the initial
    # A/B proposal's ring edge. This isolates a genuinely second-pass conflict.
    a,b,c=np.asarray(p)[[1,3,4]]
    p.extend([a.tolist(),((a+b)/2).tolist(),b.tolist(),((b+c)/2).tolist(),c.tolist(),((c+a)/2).tolist(),((a+b+c)/3).tolist()])
    before.extend([[9+i,9+(i+1)%6,15] for i in range(6)])
    proposal=[[0,1,2],[6,5,7],[9,11,13]]
    result=run_restoration_check(tmp_path,p,before,proposal)
    assert result["report"]["restored_chart_ids"] == [0,1,2]
    assert [x["newly_restored_chart_ids"] for x in result["report"]["passes"]] == [[0,1],[2]]
    assert result["indices"] == np.asarray(before).reshape(-1).tolist()
    py_indices,py_report=api().restore_uv_chart_topology(before,proposal,np.asarray(p,dtype="<f4"),[])
    assert py_report == result["report"]
    assert np.array_equal(py_indices,before)


def test_topology_restoration_uses_uncapped_culprit_set(tmp_path):
    p,before,proposal=[],[],[]
    for pair in range(270):
        offset=len(p);x=pair*2
        p.extend([[x,0,0],[x+1,0,0],[x,1,0],[x+.25,.25,1],
                  [x,0,0],[x+1,0,0],[x,1,0],[x+.25,.25,-1]])
        before.extend([[offset+i for i in face] for face in [[0,1,3],[1,2,3],[2,0,3],[5,4,7],[6,5,7],[4,6,7]]])
        proposal.extend([[offset,offset+1,offset+2],[offset+5,offset+4,offset+6]])
    result=run_restoration_check(tmp_path,p,before,proposal)
    assert result["report"]["pass_count"] == 1
    assert len(result["report"]["passes"][0]["implicated_chart_ids"]) == 540
    assert result["indices"] == np.asarray(before).reshape(-1).tolist()


@pytest.mark.parametrize("proposal,reason",[
    ([[0,1,2]],"DEGENERATE_GEOMETRIC_FACE"),
    ([[0,1,6],[1,0,7],[0,1,8]],"OVERUSED_GEOMETRIC_EDGE")])
def test_topology_restoration_handles_degenerate_or_overused_proposals(tmp_path,proposal,reason):
    doc,binary,before=fixture_scene()
    p=gltfcheck.read_accessor(doc,[binary],0,"fixture").astype("<f4")
    result=run_restoration_check(tmp_path,p,before,proposal)
    assert reason in result["report"]["passes"][0]["reason_types"]
    assert result["report"]["restored_chart_ids"] == [0]
    assert result["indices"] == before.reshape(-1).tolist()
    expected,report=api().restore_uv_chart_topology(before,proposal,p,[])
    assert report == result["report"] and np.array_equal(expected,before)

