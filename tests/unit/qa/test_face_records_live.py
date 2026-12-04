"""Region acceptance and baseline records: the LIVE resolvers (record_not_live).  Every negative is a record that WOULD fool a reader that believed what it saw.

Scratch repo only: a real Chronicle in tmp_path, a stand-in identity scope, stand-in iteration receipts, a stand-in visual contract, source file and capture manifest, and a SCAFFOLD
trusted-tool registry whose tools are two tiny files (the real registry is empty; see test_the_real_registry_is_empty_so_nothing_real_can_be_reviewed_or_verified).
No Relay hash, no Blender, no Unity.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from factory.chronicle import iteration as IT
from factory.chronicle.writer import Chronicle
from factory.qa import face_appearance as APP
from factory.qa import face_assembly as FA
from tests.unit.qa import face_fixtures as FX
from factory.qa import face_fidelity as FF
from factory.qa import face_geometry_rederive as GR
from factory.qa import face_local_defects as FLD
from factory.qa import face_records as FR
from tests.unit.qa import appearance_fixtures as A
from tests.unit.qa import fidelity_fixtures as X
from factory.qa import operation_ledger as OL
from factory.supervisor import attest
from factory.supervisor import lease as L
from tests.unit.chronicle.region_glb import NODES_COMPLETE, make_glb

_REAL_VERIFY_PATHS = attest.verify_paths                         # captured before any scaffold stub replaces it

REPO = Path(__file__).resolve().parents[3]
SRC_BYTES = b"approved-meshy-source-bytes"
SRC = hashlib.sha256(SRC_BYTES).hexdigest()
SRC_PATH = "builds/_vault/src/model.glb"
CTRL = "c" * 64
OTHER = "d" * 64
IFACE_BYTES = b"scaffold-topology-interface"
IFACE = hashlib.sha256(IFACE_BYTES).hexdigest()
IFACE_PATH = "builds/_work/iface/interface.glb"
PLAN, WRITER = "plan-test-1", "writer-test-1"
THRESHOLDS = {"matched_view_max": {"depth_p95_norm": 0.01}, "normal_p99_deg_max": 8.0, "material_mismatch_max": 0.0}
CAMERAS = [{"name": n, "projection": "orthographic", "position": [0, 0, 5], "target": [0, 0, 0], "up": [0, 1, 0], "ortho_scale": 2.0, "resolution": [8, 8], "length_scale": 1.0}
           for n in ("front", "profile")]
APPEARANCE_THRESHOLDS = X.APPEARANCE_THRESHOLDS
REG_ID = "5" * 64
PRODUCER_PARAMS = {"control_set_hash": CTRL, "index_maps": {"left": {"sha256": "1" * 64}, "right": {"sha256": "2" * 64}},
                   "registration": {"kind": "budget_to_source", "registration_id": REG_ID, "scale": 0.9519},
                   "protected_region_proof": {"identical": True}, "interface_role": "APPROVED_DERIVATIVE_TOPOLOGY_CARRIER", "synthetic_control": False}
TOOL_FILES = {"producer": "scaffold_tools/producer.py", "fidelity": "scaffold_tools/fidelity.py"}
STAGES = {"producer": FR.PRODUCER_STAGE, "fidelity": FR.FIDELITY_STAGE}


_ITS = []                                                    # the stand-in plan/writer receipts; a test mutates them in place


def _iteration(kind, iid, parent=None, **over):
    d = {"iteration_id": iid, "kind": kind, "state": IT.OPEN, "parent": parent, "product": "relay", "mission": None, "lineage_id": "relay-v1", "target_sha256": None,
         "source_sha256": "NONE", "scope": "baseline scaffold", "lesson_set_digest": "d" * 64, "work": None, "recipe_set": {}, "invocations": None}
    d.update(over)
    return d


_COMMITTED = {}                                              # the stand-in for the registry's committed (HEAD) bytes


def _fake_verify_paths(parent_path, child_path):
    """Stand-in for the launcher's transaction-attestation verifier in SCAFFOLD runs only; the real verifier is exercised separately against handwritten halves."""
    parent, child = attest.load(parent_path) or {}, attest.load(child_path) or {}
    ok = parent.get("scaffold_marker") == "launched-by-lb_qa" and child.get("run_id") == parent.get("run_id")
    return {"transaction_attestation": attest.PASS if ok else attest.UNPROVEN, "stage_returncode": parent.get("child_returncode"), "run_id": parent.get("run_id"),
            "problems": [] if ok else ["scaffold: halves do not correlate"], "evidence_contradicts": []}


def write_registry(root, tools=None):
    """Write the scaffold registry with PINS computed from the tool files, and snapshot it as the 'committed' bytes."""
    entries = []
    for k in TOOL_FILES:
        t = {"kind": k, "name": f"scaffold-{k}", "version": "1", "stage": STAGES[k], "code_files": [TOOL_FILES[k]]}
        t["code_sha256"] = OL.code_sha(root, t)
        entries.append(t)
    doc = {"schema": "af-trusted-operations/1", "tools": entries if tools is None else tools}
    raw = json.dumps(doc).encode("utf-8")
    (Path(root) / FR.REGISTRY).write_bytes(raw)
    _COMMITTED["registry"] = raw


def build_repo(tmp_path, monkeypatch):
    """The scratch repo (also used by the record_not_live category tests)."""
    monkeypatch.setattr(FR, "scope", lambda repo_root, product: {"product": "relay", "lineage": "relay-v1"})
    _ITS[:] = [_iteration("plan", PLAN), _iteration("writer", WRITER, parent=PLAN)]
    monkeypatch.setattr(FR, "_iterations", lambda repo_root, product: [dict(d) for d in _ITS])
    monkeypatch.setattr(OL, "_git_head_bytes", lambda repo_root, rel: _COMMITTED.get("registry") if rel == FR.REGISTRY else None)
    monkeypatch.setattr(attest, "verify_paths", _fake_verify_paths)
    monkeypatch.setitem(L._HELD, L.BLENDER, 1)                               # the scratch launcher "holds the lease"
    (tmp_path / "contracts/identity/visual").mkdir(parents=True)
    (tmp_path / "contracts/assembly").mkdir(parents=True)
    (tmp_path / FR.ASSEMBLY_CONTRACT).write_text(json.dumps({"interface_inputs": [{"role": "eye_topology_interface", "sha256": IFACE}]}), encoding="utf-8")
    for rel, data in ((SRC_PATH, SRC_BYTES), (IFACE_PATH, IFACE_BYTES)):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(data)
    (tmp_path / "scaffold_tools").mkdir()
    for kind, rel in TOOL_FILES.items():
        (tmp_path / rel).write_text(f"# scaffold {kind} tool" + chr(10), encoding="utf-8")
    write_registry(tmp_path)
    _contract(tmp_path, operational=True)
    (tmp_path / "avatar-projects/relay").mkdir(parents=True)
    (tmp_path / "builds/_work/relay-v1").mkdir(parents=True)
    return tmp_path


@pytest.fixture
def repo(tmp_path, monkeypatch):
    return build_repo(tmp_path, monkeypatch)


CLS = FF.CLASS_SOURCE_COPY
LOCAL_THRESHOLDS = X.LOCAL_THRESHOLDS


def _class_block(thresholds=THRESHOLDS):
    block = {"appearance_thresholds": APPEARANCE_THRESHOLDS, "local_defect_thresholds": LOCAL_THRESHOLDS}
    if thresholds:
        block["thresholds"] = thresholds
    return block


def _contract(root, *, operational, thresholds=THRESHOLDS, source_path=SRC_PATH):
    doc = {"schema": "af-visual-identity/1", "status": "OPERATIONAL" if operational else "DRAFT_UNMEASURED",
           "operational_use": "ALLOWED" if operational else "REFUSED", "source": {"path": source_path, "sha256": SRC}, "missing_for_operational_use": []}
    if thresholds:
        doc["threshold_classes"] = {CLS: _class_block(thresholds), "optimized_carrier": None}
    else:
        doc["threshold_classes"] = {CLS: _class_block(None), "optimized_carrier": None}
    (Path(root) / FR.CONTRACT).write_text(json.dumps(doc), encoding="utf-8")


def _rule(root, sha, ruling="REJECTED"):
    p = Path(root) / "avatar-projects/relay/candidate-rulings.json"
    cur = json.loads(p.read_text("utf-8")) if p.is_file() else {"schema": "af-relay-candidate-rulings/1", "rulings": []}
    cur["rulings"].append({"sha256": sha, "ruling": ruling, "basis": "test", "label": "t"})
    p.write_text(json.dumps(cur), encoding="utf-8")


def _packet(root, side, name, *, result="FOCUSED_DIAGNOSTIC_PASS", src=SRC, ctrl=CTRL, synthetic=False):
    d = Path(root) / "builds/_dev/relay" / name
    d.mkdir(parents=True)
    glb = d / "relay-eye-author.glb"
    marker = {"schema": "region-packet/1", "packet_kind": "REGION_ONLY", "authored_sides": [side], "result_kind": "FOCUSED_DIAGNOSTIC_PENDING",
              "certifiable": False, "source_sha256": src, "control_set_hash": ctrl}
    sha = make_glb(glb, ["Relay_RegionWindow", f"Relay_{side.title()}Eye"], marker=marker)
    doc = {**marker, "result_kind": result, "candidate_sha256": sha, "synthetic_control": synthetic}
    (d / "region-packet.json").write_text(json.dumps(doc), encoding="utf-8")
    return glb, sha


def _gary(root, gate, sha, verdict=FR.APPROVE, *, status="VERIFIED", actor="gary", admitted_by="lead", n=[0]):
    n[0] += 1
    return Chronicle(root, "relay").append(
        FR.EVENT, actor_type=actor, status=status, subject={"sha256": sha}, logical_key=f"verdict:{gate}:{sha}:{verdict}:{n[0]}", kind="verdict", gate=gate,
        user_quote=f"{verdict} test-challenge", evidence_path=f"chronicle/relay/test-evidence/{n[0]}.json",
        evidence_source="RUNTIME_LOG", decision={"verdict": verdict, "by": "Gary Barrios", "utc": "2026-10-08T00:00:00Z", "scope": "test scope for these bytes"},
        admitted_by=admitted_by)[0]


def _accepted_pair(root):
    out = {}
    for side in ("left", "right"):
        glb, sha = _packet(root, side, side)
        _gary(root, FR.GATE_REGION[side], sha)
        FR.region_accept(root, "relay", glb, side=side)
        out[side] = (glb, sha)
    return out


def _candidate(root, nodes=NODES_COMPLETE, name="cand"):
    p = Path(root) / "builds/_work/relay-v1" / name / "face.glb"
    p.parent.mkdir(parents=True, exist_ok=True)
    FX.scaffold_candidate(p, nodes)             # a tiny REAL mesh on Relay_Body (when named) so the receipt's reconstruction check has bytes to re-read
    return p, _with_registration(p)


def _with_registration(p):
    """Give the JSON-only scaffold candidate a REAL-shaped producer registration (asset.extras.relay_face_metadata); returns the new file sha256."""
    FX.rewrite_glb(p, lambda js: js["asset"].setdefault("extras", {}).__setitem__("relay_face_metadata", X.registration_meta(SRC)))        # keeps the BIN chunk
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(root, p):
    return Path(p).relative_to(root).as_posix()


def _complete(root, kind, *, inputs, outputs, parameters, name, operation_id="op-1", plan_id=PLAN, writer_id=WRITER, code_sha=None, tool_name=None, version="1",
              mode="ledger", att_marker="launched-by-lb_qa", att_rc=0, att_launcher=None):
    """What a (scaffold) registered tool + the launcher would leave behind. mode: 'ledger' (admit_launched, verified), 'no_ledger' (a record file only - a handwritten
    operation JSON), 'bypass' (a forged canonical row appended WITHOUT verification). Returns the receipt's {path, sha256} reference to the operation record."""
    tool = FR.registered_tools(root, kind)[0] if FR.registered_tools(root, kind) else {"name": "x", "code_files": [TOOL_FILES[kind]], "stage": STAGES[kind]}
    base = Path(root) / "builds/_work/relay-v1"
    inv = base / f"{name}.invocation.json"
    inv.write_text(json.dumps({"tool": tool["name"], "operation_id": operation_id, "authorized": True}), encoding="utf-8")
    inv_ref = {"path": _rel(root, inv), "sha256": hashlib.sha256(inv.read_bytes()).hexdigest()}
    rec = {"schema": "af-operation-record/2", "kind": kind, "tool": {"name": tool_name or tool["name"], "version": version, "code_sha256": code_sha or OL.code_sha(root, tool)},
           "stage": STAGES[kind], "operation_id": operation_id, "plan_id": plan_id, "writer_id": writer_id, "product": "relay", "lineage": "relay-v1",
           "parameters": parameters, "inputs": inputs, "outputs": outputs, "invocation": inv_ref}
    rp = base / name
    rp.write_text(json.dumps(rec), encoding="utf-8")
    rsha = hashlib.sha256(rp.read_bytes()).hexdigest()
    parent = {"schema": "af-transaction-attestation/1", "half": "parent", "run_id": operation_id, "stage": STAGES[kind], "launcher": att_launcher or OL.LAUNCHER,
              "child_returncode": att_rc, "scaffold_marker": att_marker, "launcher_pid": os.getpid(),
              "af_operation": {"operation_id": operation_id, "plan_id": plan_id, "writer_id": writer_id, "invocation_sha256": inv_ref["sha256"], "record_sha256": rsha}}
    child = {"schema": "af-transaction-attestation/1", "half": "child", "run_id": operation_id}
    pp, cp = base / f"{name}.parent-attestation.json", base / f"{name}.child-attestation.json"
    pp.write_text(json.dumps(parent), encoding="utf-8")
    cp.write_text(json.dumps(child), encoding="utf-8")
    ref = {"path": _rel(root, rp), "sha256": rsha}
    kw = dict(record_path=rp, invocation_path=inv, attestation_parent=pp, attestation_child=cp)
    if mode == "ledger":
        attest.note_launch(pp, cp)                                   # the scaffold launcher "spawned" this exact pair in THIS process
        OL.admit_launched(root, "relay", kind, **kw)
    elif mode == "bypass":                                           # a row appended WITHOUT the writer's checks: the READER must still refuse on its own
        OL._append(root, "relay", OL.build_entry(root, "relay", kind, **kw))
    return ref


def _item(root, role, path, sha=None, **extra):
    path = Path(path)
    rel = path.as_posix() if not path.is_absolute() else _rel(root, path)
    return {"role": role, "path": rel, "sha256": sha or hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest(), **extra}


def _producer_receipt(root, pair, cand, csha, name="producer-receipt.json", *, record=True, mode="ledger", op_over=None, in_mod=None, out_mod=None, **over):
    inputs = [_item(root, "source", SRC_PATH), _item(root, "interface", IFACE_PATH), _item(root, "left_packet", pair["left"][0]), _item(root, "right_packet", pair["right"][0])]
    outputs = [_item(root, "candidate", cand)]
    if in_mod:
        inputs = in_mod(inputs)
    if out_mod:
        outputs = out_mod(outputs)
    recon = None
    if "Relay_Body" in FA.glb_node_names(cand) and FX.sha_file(cand) == csha:
        recon = FX.scaffold_reconstruction(cand, source_sha=SRC, interface_sha=IFACE, registration_id=REG_ID, synthetic=False)
    params = dict(PRODUCER_PARAMS, **({"reconstruction": recon} if recon else {}))
    ref = _complete(root, "producer", inputs=inputs, outputs=outputs, parameters=params, name="producer-op.json", mode=mode, **(op_over or {})) if record else \
        {"path": "builds/_work/relay-v1/missing-op.json", "sha256": "0" * 64}
    doc = {"schema": "face-producer-receipt/2", "product": "relay", "lineage": "relay-v1", "candidate_path": _rel(root, cand),
           "candidate_sha256": csha, "left_packet_sha256": pair["left"][1], "right_packet_sha256": pair["right"][1], "source_sha256": SRC, "control_set_hash": CTRL,
           "interface_sha256": IFACE, "inputs": [{"role": "source", "sha256": SRC}, {"role": "interface", "sha256": IFACE}, {"role": "left_packet", "sha256": pair["left"][1]}, {"role": "right_packet", "sha256": pair["right"][1]}],
           "operation": {"stage": FR.PRODUCER_STAGE, "plan_id": PLAN, "writer_id": WRITER, "operation_id": "op-1"}, "operation_record": ref, "synthetic_control": False,
           "source": {"path": SRC_PATH, "sha256": SRC}, "index_maps": {"left": {"sha256": "1" * 64}, "right": {"sha256": "2" * 64}},
           "registration": dict(PRODUCER_PARAMS["registration"]), "protected_region_proof": {"identical": True}, "interface_role": "APPROVED_DERIVATIVE_TOPOLOGY_CARRIER"}
    if recon:
        doc["reconstruction"] = recon
    doc.update(over)
    p = Path(root) / "builds/_work/relay-v1" / name
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def _reviewed(root, **over):
    pair = _accepted_pair(root)
    cand, csha = _candidate(root)
    rec = _producer_receipt(root, pair, cand, csha, **over)
    from tests.unit.qa.test_approval_readiness import evidence
    evidence(root, "relay", "face", subject=cand)
    FR.baseline_review(root, "relay", cand, producer_receipt=rec)
    return pair, cand, csha, rec


def _mask_fn(H, W):
    """The synthetic transition mask: a small block inside the view, so a boundary (and its continuity pixel pairs) exists."""
    m = np.zeros((H, W), bool)
    m[H // 4:H // 2, W // 4:W // 2] = True
    return m


def _geo_fcap(path, role, cam, **meta):
    """A REAL (flat) geometry capture: depth 1 and a +z normal on every pixel, the same visibility as the synthetic appearance capture (coverage everywhere).  `meta` carries the
    bindings the measurement writes (source_sha256 for a source capture; candidate_sha256 / registration_id for a candidate capture)."""
    n = FF.normalize_camera(cam)
    H, W = n["H"], n["W"]
    arrs = {"depth": np.ones((H, W), np.float32), "normal": np.tile(np.array([0.0, 0.0, 1.0], np.float32), (H, W, 1)), "material": np.zeros((H, W), np.int32)}
    return FF.write_fcap(path, arrs, {"role": role, "camera": cam["name"], "camera_sha256": FF._canon_sha(cam), "tool": FF.TOOL_NAME, "tool_version": FF.TOOL_VERSION,
                                      "material_names": ["material_0"], "resolution": [W, H], **meta})


def _manifest(root, *, start=SRC, end=SRC, unchanged=True, cams=CAMERAS):
    d = Path(root) / "builds/_work/relay-source-capture"
    d.mkdir(parents=True, exist_ok=True)
    images, masks = [], []
    for c in cams:
        f = d / f"{c['name']}.src.fcap"
        sha = _geo_fcap(f, "source", c, source_sha256=SRC)
        images.append({"file": f.name, "camera": c["name"], "mode": FF.CAPTURE_MODE, "sha256": sha})
        n = FF.normalize_camera(c)
        mf = d / f"{c['name']}.mask.fcap"
        msha = FF.write_fcap(mf, {"mask": _mask_fn(n["H"], n["W"]).astype(np.uint8)}, {"role": "transition_mask", "camera": c["name"], "camera_sha256": FF._canon_sha(c)})
        masks.append({"file": mf.name, "camera": c["name"], "region": "transition", "sha256": msha})
    cont = X.synthetic_continuity({c["name"]: _mask_fn(*[FF.normalize_camera(c)[k] for k in ("H", "W")]) for c in cams})
    cman = {"version": FF.CONTINUITY_VERSION, "definition_sha256": FF._canon_sha(cont["definition"]), "definition": cont["definition"], "masks": []}
    for c in cams:
        for key in ("guard", "ring"):
            f = d / f"{c['name']}.{key}.fcap"
            cman["masks"].append({"file": f.name, "camera": c["name"], "region": key,
                                  "sha256": FF.write_fcap(f, {"mask": cont[key][c["name"]].astype(np.uint8)}, {"role": f"continuity_{key}", "camera": c["name"]})})
    csha_ = FF._canon_sha({"version": cman["version"], "definition_sha256": cman["definition_sha256"], "masks": [[m["camera"], m["region"], m["sha256"]] for m in cman["masks"]]})
    p = d / "manifest.json"
    app = A.synthetic_capture(d / "appearance", cams, "source", SRC, mask_fn=_mask_fn)
    for cap in app["captures"]:
        cap["file"] = f"appearance/{cap['file']}"
    p.write_text(json.dumps({"source": {"sha256_start": start, "sha256_end": end, "unchanged": unchanged}, "cameras": cams, "images": images, "masks": masks, "continuity": cman, "appearance": app,
                             "frozen": {"continuity_sha256": csha_, "appearance_thresholds_sha256": FR._canon_sha(APPEARANCE_THRESHOLDS), "local_defect_thresholds_sha256": FR._canon_sha(LOCAL_THRESHOLDS),
                                        "threshold_class": CLS, "threshold_class_sha256": FF.threshold_class_sha(CLS, _class_block())}}), encoding="utf-8")
    return p


def _fidelity_receipt(root, cand, csha, name="fidelity-receipt.json", *, record=True, mode="ledger", in_mod=None, out_mod=None, manifest=None, meas=None, normal=None, mismatch=None, **over):
    man = manifest or (Path(root) / "builds/_work/relay-source-capture/manifest.json")
    if not man.is_file():
        man = _manifest(root)
    mdoc = json.loads(man.read_text("utf-8"))
    cams = mdoc["cameras"]
    d = Path(root) / "builds/_work/relay-fidelity"
    d.mkdir(parents=True, exist_ok=True)
    reg = FF.resolve_registration(root, cand, source_sha=SRC, cand_sha=csha)
    cam_ev, ex_p99, mis = [], [], []
    imgs = {i["camera"]: i for i in mdoc["images"]}
    msks = {m["camera"]: m for m in mdoc["masks"]}
    for c in cams:
        cf = d / f"{c['name']}.cand.fcap"
        csha_geo = _geo_fcap(cf, "candidate", c, candidate_sha256=csha, registration_id=reg["registration_id"])
        sf = man.parent / imgs[c["name"]]["file"]
        # the numbers are produced by the SAME pure function the measurement and the reader use, from the bound capture files (not typed in)
        sa, sm = FF.read_fcap(sf)
        ka, km = FF.read_fcap(cf)
        mk = FF.read_fcap(man.parent / msks[c["name"]]["file"])[0]["mask"].astype(bool)
        real = GR.recompute_camera(sa, sm, ka, km, c, mk, mdoc.get("material_equivalence"), FF.continuity_masks(mdoc, man.parent, c["name"]))
        ex_p99.append(real["boundary_normal_jump_excess_p99_deg"])
        mis.append(real["boundary_material_mismatch"])
        cam_ev.append({"name": c["name"], "source_capture": {"path": _rel(root, sf), "sha256": hashlib.sha256(sf.read_bytes()).hexdigest()},
                       "candidate_capture": {"path": _rel(root, cf), "sha256": csha_geo},
                       "measurements": dict(meas if meas is not None else real)})
    normal = FF._num(max(ex_p99)) if normal is None else normal
    mismatch = FF._num(max(mis)) if mismatch is None else mismatch
    cand_app = A.synthetic_capture(d / "appearance", cams, "candidate", csha, mask_fn=_mask_fn)
    for cap in cand_app["captures"]:
        cap["file"] = _rel(root, d / "appearance" / cap["file"])
    cand_app["bindings"]["registration_id"], cand_app["bindings"]["registration_matrix_sha256"] = reg["registration_id"], reg["matrix_sha256"]
    cand_app["binding_sha256"] = FR._canon_sha(cand_app["bindings"])
    appearance = APP.build_evidence(root, APPEARANCE_THRESHOLDS, cams, mdoc["appearance"], man.parent, cand_app, Path(root))
    src_geo = {i["camera"]: {"path": man.parent / i["file"], "sha256": FF._file_sha(man.parent / i["file"])} for i in mdoc["images"]}      # the FILE'S bytes (a forged manifest hash is the reader's finding)
    cand_geo = {c["name"]: {"path": Path(root) / c["candidate_capture"]["path"], "sha256": c["candidate_capture"]["sha256"]} for c in cam_ev}
    local = FLD.build_evidence(LOCAL_THRESHOLDS, cams, FLD.measure_entries(cams, src_geo, cand_geo, APP.entries_from_manifest(mdoc["appearance"], man.parent),
                                                                          APP.entries_from_manifest(cand_app, Path(root)), LOCAL_THRESHOLDS["spec"]))
    ev = {"cameras": cam_ev, "continuity": {"version": FF.CONTINUITY_VERSION, "definition_sha256": mdoc["continuity"]["definition_sha256"], "frozen_sha256": mdoc["frozen"]["continuity_sha256"]},
          "appearance": appearance, "local_defects": local, "registration": reg, "normal_continuity": {"p99_deg": normal}, "material_continuity": {"mismatch_fraction": mismatch}}
    path = Path(root) / "builds/_work/relay-v1" / name
    mref = {"path": _rel(root, man), "sha256": hashlib.sha256(man.read_bytes()).hexdigest()}
    doc = {"schema": "face-fidelity-receipt/2", "product": "relay", "lineage": "relay-v1", "candidate": {"path": _rel(root, cand), "sha256": csha},
           "source": {"path": SRC_PATH, "sha256": SRC}, "capture_manifest": mref, "camera_set_sha256": FR._canon_sha(cams),
           "thresholds": THRESHOLDS, "thresholds_sha256": FR._canon_sha(THRESHOLDS), "threshold_class": {"name": CLS, "sha256": FF.threshold_class_sha(CLS, _class_block())}, "evidence": ev,
           "operation": {"stage": FR.FIDELITY_STAGE, "plan_id": PLAN, "writer_id": WRITER, "operation_id": "m-1"}, "operation_record": {"path": "x", "sha256": "0" * 64},
           "synthetic_control": False}
    doc.update(over)
    path.write_text(json.dumps(doc), encoding="utf-8")                  # the output item points INTO this file, so it exists before the completion is admitted
    if record:
        ref = _complete(root, "fidelity", name="fidelity-op.json", operation_id="m-1", mode=mode,
                        inputs=in_mod([_item(root, "candidate", cand), _item(root, "source", SRC_PATH), _item(root, "capture_manifest", man)]) if in_mod else
                        [_item(root, "candidate", cand), _item(root, "source", SRC_PATH), _item(root, "capture_manifest", man)],
                        outputs=out_mod([{"role": "evidence", "path": _rel(root, path), "sha256": FR._canon_sha(doc["evidence"]), "json_pointer": "evidence"}]) if out_mod else
                        [{"role": "evidence", "path": _rel(root, path), "sha256": FR._canon_sha(doc["evidence"]), "json_pointer": "evidence"}],
                        parameters={"thresholds_sha256": doc["thresholds_sha256"], "camera_set_sha256": doc["camera_set_sha256"],
                                    "appearance_thresholds_sha256": appearance["thresholds_sha256"], "registration_id": reg["registration_id"],
                                    "local_defect_thresholds_sha256": local["thresholds_sha256"], "threshold_class": CLS,
                                    "threshold_class_sha256": FF.threshold_class_sha(CLS, _class_block())})
        doc["operation_record"] = ref
        path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _verified(repo):
    pair, cand, csha, rec = _reviewed(repo)
    FR.record_fidelity_receipt(repo, "relay", _fidelity_receipt(repo, cand, csha))
    _gary(repo, FR.GATE_BASELINE, csha)
    FR.baseline_verify(repo, "relay", csha)
    return pair, cand, csha


# ------------------------------------------------------------------ the positive walk (SCAFFOLD registry in a scratch repo; NOT Relay evidence)
def test_the_scaffold_walk_reaches_a_verified_baseline_only_through_every_step(repo):
    pair, cand, csha, rec = _reviewed(repo)
    r = FR.resolve_baseline(repo, "relay", csha)
    assert r["state"] == "COMPLETE_ASSEMBLY_REVIEW_REQUIRED" and r["is_baseline"] is False and r["authority"] == {"current": False, "certified": False, "promoted": False}
    assert FR.current_baseline(repo, "relay") is None
    with pytest.raises(FR.RecordRefused, match="no live exact-candidate fidelity receipt"):
        FR.baseline_verify(repo, "relay", csha)
    FR.record_fidelity_receipt(repo, "relay", _fidelity_receipt(repo, cand, csha))
    with pytest.raises(FR.RecordRefused, match="no live VERIFIED_APPROVAL"):
        FR.baseline_verify(repo, "relay", csha)
    _gary(repo, FR.GATE_BASELINE, csha)
    FR.baseline_verify(repo, "relay", csha)
    r = FR.resolve_baseline(repo, "relay", csha)
    assert r["is_baseline"] is True and r["state"] == "VERIFIED_COMPLETE_BASELINE" and r["authority"] == {"current": True, "certified": False, "promoted": False}
    assert FR.current_baseline(repo, "relay") == {"sha256": csha, "state": "VERIFIED_COMPLETE_BASELINE"}


# ------------------------------------------------------------------ the REAL registry is empty: nothing real can be reviewed or verified
def test_the_real_registry_is_empty_so_nothing_real_can_be_reviewed_or_verified():
    doc = json.loads((REPO / FR.REGISTRY).read_text("utf-8"))
    assert doc["tools"] == [] and FR.registered_tools(REPO, "producer") == [] and FR.registered_tools(REPO, "fidelity") == []
    from factory.qa import operations as OPS
    for kind, op in (("producer", "complete_face_producer"), ("fidelity", "fidelity_measurement_tool")):
        with pytest.raises((OPS.OperationUnavailable, FR.RecordRefused)):          # unavailable (committed and empty) or refused (an uncommitted local edit): never available
            FR.require_trusted_tool(REPO, kind)
        assert op in OPS.UNAVAILABLE


def test_the_real_contract_allow_lists_exactly_the_codex_reviewed_interface_hash():
    doc = json.loads((REPO / FR.ASSEMBLY_CONTRACT).read_text("utf-8"))
    assert [x["sha256"] for x in doc["interface_inputs"]] == ["13c7ab8d79817466b7293703f1806da913d72f4b366905edcfb93d2dd32cc353"]


def test_with_an_empty_registry_baseline_review_and_fidelity_record_are_unavailable_even_for_a_perfect_scaffold(repo):
    from factory.qa import operations as OPS
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo)
    rec = _producer_receipt(repo, pair, cand, csha)
    fid = _fidelity_receipt(repo, cand, csha)
    write_registry(repo, tools=[])                                    # a reviewed (committed) EMPTY registry
    with pytest.raises(OPS.OperationUnavailable, match="GAP-3"):
        FR.baseline_review(repo, "relay", cand, producer_receipt=rec)
    with pytest.raises(OPS.OperationUnavailable, match="GAP-5"):
        FR.record_fidelity_receipt(repo, "relay", fid)
    assert not (repo / "chronicle/relay/events.jsonl").read_text("utf-8").count("baseline_review")


# ------------------------------------------------------------------ verdict resolver
def test_record_not_live__a_verdict_for_another_hash_or_gate_says_nothing_about_this_packet(repo):
    glb, sha = _packet(repo, "right", "r")
    _gary(repo, FR.GATE_REGION["right"], OTHER)                  # right gate, wrong bytes
    _gary(repo, FR.GATE_REGION["left"], sha)                     # right bytes, wrong gate
    with pytest.raises(FR.RecordRefused, match="PENDING"):
        FR.region_accept(repo, "relay", glb, side="right")


@pytest.mark.parametrize("kw", [dict(status="REPORTED"), dict(actor="lead"), dict(admitted_by="worker_x")])
def test_record_not_live__a_verdict_that_is_not_a_verified_console_answer_from_gary_is_pending(repo, kw):
    glb, sha = _packet(repo, "right", "r")
    try:
        _gary(repo, FR.GATE_REGION["right"], sha, **kw)
    except Exception:
        pass                                                      # an inadmissible admitter cannot even land; either way nothing is accepted
    with pytest.raises(FR.RecordRefused):
        FR.region_accept(repo, "relay", glb, side="right")


def test_record_not_live__the_latest_verdict_wins_and_a_later_refusal_voids_an_earlier_approval(repo):
    pair = _accepted_pair(repo)
    sha = pair["right"][1]
    assert FR.resolve_region_acceptance(repo, "relay", "right", sha)["accepted"] is True
    _gary(repo, FR.GATE_REGION["right"], sha, FR.REJECT)
    r = FR.resolve_region_acceptance(repo, "relay", "right", sha)
    assert r["accepted"] is False and any("REJECTED" in w for w in r["why"])


def test_record_not_live__a_machine_cannot_supersede_garys_refusal(repo):
    glb, sha = _packet(repo, "right", "r")
    rej = _gary(repo, FR.GATE_REGION["right"], sha, FR.REJECT)
    Chronicle(repo, "relay").append("superseded", actor_type="lead", status="VERIFIED", subject={"sha256": sha}, logical_key="mach", supersedes=[rej["event_id"]])
    assert FR.resolve_verdict(repo, "relay", FR.GATE_REGION["right"], sha)["resolution"] == "REJECTED"


def test_a_machine_may_withdraw_an_approval_and_that_moves_toward_red(repo):
    pair = _accepted_pair(repo)
    sha = pair["left"][1]
    ap = FR.resolve_verdict(repo, "relay", FR.GATE_REGION["left"], sha)["event_id"]
    Chronicle(repo, "relay").append("superseded", actor_type="lead", status="VERIFIED", subject={"sha256": sha}, logical_key="withdraw", supersedes=[ap])
    assert FR.resolve_verdict(repo, "relay", FR.GATE_REGION["left"], sha)["resolution"] == "SUPERSEDED"
    assert FR.resolve_region_acceptance(repo, "relay", "left", sha)["accepted"] is False


def test_a_prefix_is_not_a_hash(repo):
    with pytest.raises(FR.RecordRefused, match="64-character"):
        FR.resolve_verdict(repo, "relay", FR.GATE_BASELINE, "a" * 12)


# ------------------------------------------------------------------ region acceptance
def test_record_not_live__no_verdict_no_acceptance(repo):
    glb, sha = _packet(repo, "left", "l")
    with pytest.raises(FR.RecordRefused, match="no live VERIFIED_APPROVAL"):
        FR.region_accept(repo, "relay", glb, side="left")
    assert FR.resolve_region_acceptance(repo, "relay", "left", sha)["accepted"] is False


@pytest.mark.parametrize("kw,why", [(dict(result="FOCUSED_DIAGNOSTIC_FAIL"), "not FOCUSED_DIAGNOSTIC_PASS"), (dict(synthetic=True), "synthetic"),
                                    (dict(src=OTHER), "approved Meshy source")])
def test_a_packet_that_is_not_reviewable_or_not_for_the_approved_source_is_refused_even_with_an_approval(repo, kw, why):
    glb, sha = _packet(repo, "left", "l", **kw)
    _gary(repo, FR.GATE_REGION["left"], sha)
    with pytest.raises(FR.RecordRefused, match=why):
        FR.region_accept(repo, "relay", glb, side="left")


def test_a_side_the_packet_did_not_author_cannot_be_accepted(repo):
    glb, sha = _packet(repo, "left", "l")
    _gary(repo, FR.GATE_REGION["right"], sha)
    with pytest.raises(FR.RecordRefused, match="authored"):
        FR.region_accept(repo, "relay", glb, side="right")


def test_record_not_live__a_standing_rejection_of_the_same_bytes_refuses_acceptance(repo):
    glb, sha = _packet(repo, "left", "l")
    _gary(repo, FR.GATE_REGION["left"], sha)
    _rule(repo, sha)
    with pytest.raises(FR.RecordRefused, match="REJECTED"):
        FR.region_accept(repo, "relay", glb, side="left")


def test_record_not_live__changed_packet_bytes_make_the_acceptance_stale(repo):
    pair = _accepted_pair(repo)
    glb, sha = pair["left"]
    glb.write_bytes(glb.read_bytes() + b"\0\0\0\0")
    r = FR.resolve_region_acceptance(repo, "relay", "left", sha)
    assert r["accepted"] is False and any("stale" in w or "sidecar" in w for w in r["why"])


def test_record_not_live__the_same_packet_cannot_be_accepted_for_the_other_side(repo):
    pair = _accepted_pair(repo)
    assert FR.resolve_region_acceptance(repo, "relay", "right", pair["left"][1])["accepted"] is False


def test_an_unknown_hash_is_not_accepted(repo):
    assert FR.resolve_region_acceptance(repo, "relay", "left", OTHER)["accepted"] is False


# ------------------------------------------------------------------ P1-1: a handwritten producer receipt is NOT authority
def test_must_fail__a_structurally_valid_handwritten_producer_receipt_for_an_arbitrary_glb_refuses(repo):
    """Codex's reproduction: accepted packet hashes, valid-looking plan/writer ids, a complete GLB nobody produced. The receipt validates against the schema and still authorises nothing."""
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo, name="arbitrary")
    handwritten = _producer_receipt(repo, pair, cand, csha, record=False)
    _doc, _sha, schema_problems = FR._load_json_file(handwritten, "face-producer-receipt")
    assert schema_problems == []                                       # it IS well-formed
    with pytest.raises(FR.RecordRefused, match="operation record"):
        FR.baseline_review(repo, "relay", cand, producer_receipt=handwritten)
    r = FR.resolve_baseline(repo, "relay", csha)
    assert r["state"] == "NONE" and r["reviewable"] is False


def _ruled_surface(repo):
    f = repo / "builds/_work/rejected/surface.glb"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"a-rejected-surface")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    _rule(repo, sha)
    return f, sha


def _scenario(repo, how):
    """(candidate, producer_receipt) for one way an operation can fail to be evidence.  'bypass' forges a canonical ledger row WITHOUT verification, so the READER must refuse on its own."""
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo)
    kw = {}
    surface = None
    if how == "no_ledger":
        kw = dict(mode="no_ledger")
    elif how == "home_made_tool":
        kw = dict(mode="bypass", op_over={"tool_name": "home-made"})
    elif how == "duplicate_role":
        kw = dict(mode="bypass", in_mod=lambda i: i + [dict(i[0])])
    elif how == "extra_role":
        surface = _ruled_surface(repo)
        kw = dict(mode="bypass", in_mod=lambda i: i + [_item(repo, "rejected_surface", surface[0])])
    elif how == "missing_role":
        kw = dict(mode="bypass", in_mod=lambda i: [x for x in i if x["role"] != "interface"])
    elif how == "unexpected_output":
        extra = repo / "builds/_work/relay-v1/extra-output.bin"
        extra.write_bytes(b"extra")
        kw = dict(mode="bypass", out_mod=lambda o: o + [_item(repo, "side_effect", extra)])
    elif how == "duplicate_output":
        kw = dict(mode="bypass", out_mod=lambda o: o + [dict(o[0])])
    elif how == "attestation_not_pass":
        kw = dict(mode="bypass", op_over={"att_marker": "forged"})
    elif how == "stage_failed":
        kw = dict(mode="bypass", op_over={"att_rc": 1})
    elif how == "not_launched_by_lb_qa":
        kw = dict(mode="bypass", op_over={"att_launcher": "tools/home_made.py"})
    elif how == "plan_unrecorded_in_op":
        kw = dict(mode="bypass", op_over={"plan_id": "plan-nope"})
    rec = _producer_receipt(repo, pair, cand, csha, **kw)
    doc = json.loads(rec.read_text("utf-8"))
    base = repo / "builds/_work/relay-v1"
    if how == "dirty_code":
        (repo / TOOL_FILES["producer"]).write_text("# edited, unreviewed" + chr(10), encoding="utf-8")
    elif how == "registry_pin_edited_locally":
        (repo / TOOL_FILES["producer"]).write_text("# edited, unreviewed" + chr(10), encoding="utf-8")
        reg = json.loads((repo / FR.REGISTRY).read_text("utf-8"))
        for t in reg["tools"]:
            if t["kind"] == "producer":
                t["code_sha256"] = OL.code_sha(repo, t)                    # the local edit re-pins the dirty code
        (repo / FR.REGISTRY).write_text(json.dumps(reg), encoding="utf-8")   # ... but the COMMITTED bytes are unchanged
    elif how == "registry_entry_without_pin":
        reg = json.loads(_COMMITTED["registry"].decode("utf-8"))
        for t in reg["tools"]:
            t.pop("code_sha256", None)
        write_registry(repo, tools=reg["tools"])
    elif how == "record_edited":
        opp = repo / doc["operation_record"]["path"]
        opp.write_text(opp.read_text("utf-8") + " ", encoding="utf-8")
    elif how == "invocation_edited":
        inv = base / "producer-op.json.invocation.json"
        inv.write_text(inv.read_text("utf-8") + " ", encoding="utf-8")
    elif how == "attestation_half_edited":
        pa = base / "producer-op.json.parent-attestation.json"
        pa.write_text(pa.read_text("utf-8") + " ", encoding="utf-8")
    elif how == "receipt_record_ref_other":
        doc["operation_record"] = {"path": doc["operation_record"]["path"], "sha256": "7" * 64}
        rec.write_text(json.dumps(doc), encoding="utf-8")
    elif how == "receipt_operation_id_other":
        doc["operation"]["operation_id"] = "op-2"
        rec.write_text(json.dumps(doc), encoding="utf-8")
    elif how == "input_changed":
        (repo / IFACE_PATH).write_bytes(IFACE_BYTES + b"!")
    elif how == "plan_tampered":
        _ITS[0]["state"] = IT.TAMPERED
    elif how == "plan_legacy":
        _ITS[0]["state"] = IT.LEGACY
    elif how == "writer_other_lineage":
        _ITS[1]["lineage_id"] = "relay-v0"
    elif how == "writer_wrong_parent":
        _ITS[1]["parent"] = "plan-else"
    elif how == "writer_authority_drift":
        _ITS[1]["scope"] = "a different scope"
    elif how == "plan_other_source":
        _ITS[0]["source_sha256"] = OTHER
        _ITS[1]["source_sha256"] = OTHER
    elif how == "no_scope":
        _ITS[0]["scope"] = ""
    elif how == "plan_unrecorded":
        _ITS[:] = [d for d in _ITS if d["kind"] != "plan"]
    return cand, rec


SCENARIOS = [
    ("no_ledger", "no canonical completion row"),
    ("home_made_tool", "no reviewed, pinned producer tool"),
    ("dirty_code", "dirty or unreviewed tool code"),
    ("registry_pin_edited_locally", "differs from its committed bytes"),
    ("registry_entry_without_pin", "carry no reviewed code_sha256 pin"),
    ("duplicate_role", "duplicated"),
    ("extra_role", "not allowed"),
    ("missing_role", "is missing"),
    ("unexpected_output", "not allowed"),
    ("duplicate_output", "duplicated"),
    ("attestation_not_pass", "launcher attestation is"),
    ("stage_failed", "return code is 1"),
    ("not_launched_by_lb_qa", "not written by tools/lb_qa.py"),
    ("plan_unrecorded_in_op", "differ from the receipt|not a recorded iteration"),
    ("record_edited", "not the record the completion binds"),
    ("invocation_edited", "invocation file"),
    ("attestation_half_edited", "attestation half changed"),
    ("receipt_record_ref_other", "not the record the canonical completion bound"),
    ("receipt_operation_id_other", "no canonical completion row"),
    ("input_changed", "changed since the operation"),
    ("plan_tampered", "TAMPERED"),
    ("plan_legacy", "LEGACY"),
    ("writer_other_lineage", "relay-v0"),
    ("writer_wrong_parent", "not a child of plan"),
    ("writer_authority_drift", "does not carry its plan's authority"),
    ("plan_other_source", "bound to source"),
    ("plan_unrecorded", "not a recorded iteration"),
    ("no_scope", "records no scope"),
]


@pytest.mark.parametrize("how,why", SCENARIOS)
def test_record_not_live__an_operation_is_evidence_only_through_the_canonical_ledger(repo, how, why):
    """Every row of SCENARIOS is a way a plain operation JSON, a stale pin, a wrong role set or a bad plan/writer could be mistaken for a completed registered operation."""
    cand, rec = _scenario(repo, how)
    with pytest.raises(FR.RecordRefused, match=why):
        FR.baseline_review(repo, "relay", cand, producer_receipt=rec)
    assert FR.resolve_baseline(repo, "relay", hashlib.sha256(cand.read_bytes()).hexdigest())["reviewable"] is False


def test_must_fail__a_handwritten_operation_record_with_the_correct_current_code_hash_but_no_canonical_execution_receipt(repo):
    """Codex's reproduction: compute the tool's current code hash, hand-write the record, point the receipt at it."""
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo)
    rec = _producer_receipt(repo, pair, cand, csha, mode="no_ledger")
    ref = json.loads(rec.read_text("utf-8"))["operation_record"]
    written = json.loads((repo / ref["path"]).read_text("utf-8"))
    tool = FR.registered_tools(repo, "producer")[0]
    assert written["tool"]["code_sha256"] == OL.code_sha(repo, tool) == tool["code_sha256"]        # the code hash IS correct
    assert FR._load_json_file(repo / ref["path"], "af-operation-record")[2] == []                    # and the record IS well-formed
    with pytest.raises(FR.RecordRefused, match="no canonical completion row"):
        FR.baseline_review(repo, "relay", cand, producer_receipt=rec)
    assert FR.resolve_baseline(repo, "relay", csha)["state"] == "NONE"


@pytest.mark.parametrize("how", ["duplicate_role", "extra_role", "missing_role", "unexpected_output", "duplicate_output", "attestation_not_pass", "stage_failed",
                                 "not_launched_by_lb_qa", "plan_unrecorded_in_op", "home_made_tool"])
def test_admit_launched_itself_refuses_what_the_reader_would_refuse(repo, how):
    """The only writer of the ledger verifies before it admits: the forged 'bypass' rows above cannot be produced through it."""
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo)
    kw = {"duplicate_role": dict(in_mod=lambda i: i + [dict(i[0])]),
          "extra_role": dict(in_mod=lambda i: i + [_item(repo, "rejected_surface", _ruled_surface(repo)[0])]),
          "missing_role": dict(in_mod=lambda i: [x for x in i if x["role"] != "interface"]),
          "unexpected_output": dict(out_mod=lambda o: o + [_item(repo, "side_effect", cand)]),
          "duplicate_output": dict(out_mod=lambda o: o + [dict(o[0])]),
          "attestation_not_pass": dict(op_over={"att_marker": "forged"}), "stage_failed": dict(op_over={"att_rc": 1}),
          "not_launched_by_lb_qa": dict(op_over={"att_launcher": "tools/home_made.py"}), "plan_unrecorded_in_op": dict(op_over={"plan_id": "plan-nope"}),
          "home_made_tool": dict(op_over={"tool_name": "home-made"})}[how]
    with pytest.raises(OL.LedgerRefused, match="not admitted"):
        _producer_receipt(repo, pair, cand, csha, **kw)
    assert "operation_completed" not in ((repo / "chronicle/relay/events.jsonl").read_text("utf-8") if (repo / "chronicle/relay/events.jsonl").exists() else "")


def test_a_ruled_extra_producer_input_is_refused_by_the_ledger_join_not_only_by_the_role_set(repo):
    """Codex added a ruled `rejected_surface` input to a valid producer record and baseline-review still said reviewable: now both the role set and the rulings join refuse."""
    cand, rec = _scenario(repo, "extra_role")
    entry = OL.resolve_completion(repo, "relay", "producer", "op-1")[1]
    joined = "; ".join(entry)
    assert "role 'rejected_surface' is not allowed" in joined and "standing refusal ruling" in joined


def test_the_real_attestation_verifier_does_not_pass_handwritten_halves():
    """SPARSE halves only (a missing token/pid/lease flag).  This is NOT the forgery that matters: a COMPLETE, consistent handwritten pair does make the real verifier say PASS, which is
    why attestation is not authenticity - see test_a_complete_internally_consistent_forged_attestation_pair_passes_the_real_verifier_and_is_still_refused."""
    parent = {"schema": attest.SCHEMA, "half": "parent", "run_id": "op-1", "stage": FR.PRODUCER_STAGE, "launcher": OL.LAUNCHER, "child_returncode": 0}
    child = {"schema": attest.SCHEMA, "half": "child", "run_id": "op-1", "stage": FR.PRODUCER_STAGE}
    assert attest.verify(parent, child)["transaction_attestation"] != attest.PASS


def test_the_ledger_has_exactly_one_writer_of_the_completion_kind():
    src = (REPO / "factory/qa/operation_ledger.py").read_text("utf-8")
    assert src.count('kind="operation_completed"') == 1
    other = [f for f in (REPO / "factory").rglob("*.py") if f.name != "operation_ledger.py" and 'kind="operation_completed"' in f.read_text("utf-8")]
    assert other == []


def test_emptying_the_registry_voids_a_review_and_a_baseline_already_recorded(repo):
    pair, cand, csha = _verified(repo)
    assert FR.resolve_baseline(repo, "relay", csha)["is_baseline"] is True
    write_registry(repo, tools=[])                                   # a REVIEWED (committed) removal
    r = FR.resolve_baseline(repo, "relay", csha)
    assert r["is_baseline"] is False and r["reviewable"] is False and any("no reviewed, pinned" in p for p in r["problems"])


def test_baseline_review_takes_no_loose_packet_hashes(repo):
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo)
    with pytest.raises(TypeError):
        FR.baseline_review(repo, "relay", cand, left_packet_sha256=pair["left"][1], right_packet_sha256=pair["right"][1])


@pytest.mark.parametrize("over,why", [
    (dict(interface_sha256=OTHER, inputs=[]), "exact Codex-reviewed topology interface"),
    (dict(inputs=[{"role": "mystery", "sha256": OTHER}]), "not one of the bound"),
    (dict(source_sha256=OTHER), "not the approved Meshy source"),
    (dict(synthetic_control=True), "synthetic"),
    (dict(lineage="relay-v0"), "not relay/relay-v1"),
    (dict(left_packet_sha256=OTHER), "not currently REGION_ACCEPTED"),
    (dict(control_set_hash="e" * 64), "different source or control set"),
])
def test_record_not_live__a_producer_receipt_with_any_unbound_field_is_refused(repo, over, why):
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo)
    rec = _producer_receipt(repo, pair, cand, csha, **over)
    with pytest.raises(FR.RecordRefused, match=why):
        FR.baseline_review(repo, "relay", cand, producer_receipt=rec)


def test_a_v1_style_receipt_does_not_validate_as_a_producer_receipt(repo):
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo)
    rec = _producer_receipt(repo, pair, cand, csha)
    doc = json.loads(rec.read_text("utf-8"))
    doc["schema"] = "face-producer-receipt/1"
    doc.pop("operation_record")
    rec.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(FR.RecordRefused, match="schema"):
        FR.baseline_review(repo, "relay", cand, producer_receipt=rec)


def test_a_ruled_input_or_interface_is_refused(repo):
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo)
    _rule(repo, IFACE)
    with pytest.raises(OL.LedgerRefused, match="standing refusal ruling"):
        _producer_receipt(repo, pair, cand, csha)                      # the writer refuses ...
    with pytest.raises(FR.RecordRefused, match="standing refusal ruling"):
        FR.baseline_review(repo, "relay", cand, producer_receipt=_producer_receipt(repo, pair, cand, csha, mode="bypass"))     # ... and so does the reader of a forged row


def test_a_receipt_for_other_candidate_bytes_is_refused(repo):
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo)
    other, osha = _candidate(repo, name="other")
    other.write_bytes(other.read_bytes() + b"\x20\x20\x20\x20")
    rec = _producer_receipt(repo, pair, cand, csha)
    with pytest.raises(FR.RecordRefused, match="different candidate"):
        FR.baseline_review(repo, "relay", other, producer_receipt=rec)


def test_record_not_live__one_accepted_side_is_not_a_baseline(repo):
    glb, sha = _packet(repo, "left", "l")
    _gary(repo, FR.GATE_REGION["left"], sha)
    FR.region_accept(repo, "relay", glb, side="left")
    cand, csha = _candidate(repo)
    rglb, rsha = _packet(repo, "right", "r")
    rec = _producer_receipt(repo, {"left": (glb, sha), "right": (rglb, rsha)}, cand, csha)
    with pytest.raises(FR.RecordRefused, match="right packet"):
        FR.baseline_review(repo, "relay", cand, producer_receipt=rec)


def test_a_region_packet_and_a_face_missing_an_eye_are_never_reviewable_as_a_complete_face(repo):
    pair = _accepted_pair(repo)
    for nodes in (["Relay_Body", "Relay_RightEye"], ["Relay_Body", "Relay_LeftEye", "Relay_RightEye", "Relay_RightEye"]):
        cand, csha = _candidate(repo, nodes, name="n%d" % len(nodes))
        with pytest.raises(FR.RecordRefused, match="not a reviewable complete face"):
            FR.baseline_review(repo, "relay", cand, producer_receipt=_producer_receipt(repo, pair, cand, csha))
    with pytest.raises(FR.RecordRefused, match="not a reviewable complete face"):
        FR.baseline_review(repo, "relay", pair["left"][0], producer_receipt=_producer_receipt(repo, pair, pair["left"][0], pair["left"][1]))


def test_a_rejected_candidate_cannot_be_reviewed_as_a_baseline(repo):
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo)
    _rule(repo, csha)
    with pytest.raises(FR.RecordRefused, match="REJECTED"):
        FR.baseline_review(repo, "relay", cand, producer_receipt=_producer_receipt(repo, pair, cand, csha, mode="bypass"))


def test_record_not_live__a_review_row_alone_is_not_a_baseline_and_carries_no_authority(repo):
    pair, cand, csha, rec = _reviewed(repo)
    r = FR.resolve_baseline(repo, "relay", csha)
    assert r["is_baseline"] is False and r["authority"]["current"] is False and "reviewed, not verified" in "; ".join(r["problems"])


def test_a_hash_with_no_record_is_state_none(repo):
    r = FR.resolve_baseline(repo, "relay", OTHER)
    assert r["state"] == "NONE" and r["is_baseline"] is False


def test_record_not_live__a_review_row_forged_without_a_valid_receipt_is_not_reviewable(repo):
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo, name="forged")
    Chronicle(repo, "relay").append(FR.EVENT, actor_type="lead", status="VERIFIED", subject={"sha256": csha}, logical_key="forged-review", kind="baseline_review",
                                    state="COMPLETE_ASSEMBLY_REVIEW_REQUIRED", product="relay", lineage="relay-v1", candidate_path=_rel(repo, cand),
                                    producer_receipt_path="nowhere.json", producer_receipt_sha256="0" * 64, synthetic_control=False, admitted_by="lead")
    r = FR.resolve_baseline(repo, "relay", csha)
    assert r["reviewable"] is False and r["is_baseline"] is False and r["problems"]


def test_record_not_live__a_verified_row_forged_without_a_fidelity_receipt_is_not_a_baseline(repo):
    pair, cand, csha, rec = _reviewed(repo)
    _gary(repo, FR.GATE_BASELINE, csha)
    review = FR.resolve_baseline(repo, "relay", csha)["review"]
    verdict = FR.resolve_verdict(repo, "relay", FR.GATE_BASELINE, csha)
    Chronicle(repo, "relay").append(FR.EVENT, actor_type="lead", status="VERIFIED", subject={"sha256": csha}, logical_key="forged-verified", kind="baseline_verified",
                                    state="VERIFIED_COMPLETE_BASELINE", product="relay", lineage="relay-v1", review_event_id=review["event_id"], fidelity_event_id="made-up",
                                    verdict_ref=verdict["event_id"], synthetic_control=False, admitted_by="lead")
    r = FR.resolve_baseline(repo, "relay", csha)
    assert r["is_baseline"] is False and any("fidelity" in p for p in r["problems"])
    assert FR.current_baseline(repo, "relay") is None


# ------------------------------------------------------------------ P1-2: handwritten fidelity evidence (booleans or invented numbers) is NOT authority
def test_must_fail__a_structurally_valid_handwritten_fidelity_receipt_refuses(repo):
    """No tool ran. The receipt has every camera, plausible numbers and (in the old shape) ok=true booleans; without a registered tool's operation record it cannot be recorded."""
    pair, cand, csha, rec = _reviewed(repo)
    handwritten = _fidelity_receipt(repo, cand, csha, record=False)
    assert FR._load_json_file(handwritten, "face-fidelity-receipt")[2] == []
    with pytest.raises(FR.RecordRefused, match="operation record"):
        FR.record_fidelity_receipt(repo, "relay", handwritten)


def test_must_fail__all_true_booleans_carry_no_weight_and_are_not_the_schema(repo):
    pair, cand, csha, rec = _reviewed(repo)
    fid = _fidelity_receipt(repo, cand, csha)
    doc = json.loads(fid.read_text("utf-8"))
    doc["schema"] = "face-fidelity-receipt/1"
    doc["results"] = {"normal_continuity": {"ok": True}, "material_continuity": {"ok": True}, "matched_views": [{"camera": "front", "ok": True}, {"camera": "profile", "ok": True}]}
    for k in ("evidence", "thresholds", "operation_record", "candidate", "source", "operation"):
        doc.pop(k)
    fid.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(FR.RecordRefused, match="schema"):
        FR.record_fidelity_receipt(repo, "relay", fid)


@pytest.mark.parametrize("kw,why", [
    (dict(meas={"depth_p95_norm": 0.5}), "exceeds the frozen limit"),
    (dict(meas={"other": 0.1}), "no numeric measurement"),
    (dict(normal=30.0), "normal_continuity p99_deg 30.0 exceeds"),
    (dict(mismatch=0.2), "material_continuity mismatch_fraction 0.2 exceeds"),
])
def test_pass_and_fail_are_recomputed_from_the_numbers_never_asserted(repo, kw, why):
    pair, cand, csha, rec = _reviewed(repo)
    with pytest.raises(FR.RecordRefused, match=why):
        FR.record_fidelity_receipt(repo, "relay", _fidelity_receipt(repo, cand, csha, **kw))


@pytest.mark.parametrize("over,why", [
    (dict(thresholds_sha256="1" * 64), "frozen thresholds changed"),
    (dict(camera_set_sha256="2" * 64), "camera set changed"),
    (dict(source={"path": SRC_PATH, "sha256": OTHER}), "not the approved Meshy source"),
    (dict(synthetic_control=True), "synthetic"),
])
def test_record_not_live__a_fidelity_receipt_with_any_unbound_field_is_refused(repo, over, why):
    pair, cand, csha, rec = _reviewed(repo)
    with pytest.raises(FR.RecordRefused, match=why):
        FR.record_fidelity_receipt(repo, "relay", _fidelity_receipt(repo, cand, csha, **over))


def test_the_evidence_must_cover_every_camera_and_every_capture_must_still_hash(repo):
    pair, cand, csha, rec = _reviewed(repo)
    fid = _fidelity_receipt(repo, cand, csha)
    doc = json.loads(fid.read_text("utf-8"))
    doc["evidence"]["cameras"] = doc["evidence"]["cameras"][:1]
    fid.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(FR.RecordRefused, match="does not cover the camera set"):
        FR.record_fidelity_receipt(repo, "relay", fid)
    fid = _fidelity_receipt(repo, cand, csha, name="again.json")
    (repo / "builds/_work/relay-fidelity/front.cand.fcap").write_bytes(b"swapped")
    with pytest.raises(FR.RecordRefused, match="candidate capture for camera 'front' changed"):
        FR.record_fidelity_receipt(repo, "relay", fid)


def test_a_fidelity_receipt_without_frozen_thresholds_or_under_a_draft_contract_is_refused(repo):
    pair, cand, csha, rec = _reviewed(repo)
    fid = _fidelity_receipt(repo, cand, csha)
    _contract(repo, operational=True, thresholds=None)
    with pytest.raises(FR.RecordRefused, match="no frozen thresholds|lacks frozen block"):
        FR.record_fidelity_receipt(repo, "relay", fid)
    _contract(repo, operational=False)
    with pytest.raises(FR.RecordRefused, match="UNMEASURED"):
        FR.record_fidelity_receipt(repo, "relay", fid)


# ------------------------------------------------------------------ P1-3: the manifest must be bound to the approved source BYTES
@pytest.mark.parametrize("kw", [dict(start=OTHER), dict(end=OTHER), dict(unchanged=False)])
def test_record_not_live__a_manifest_not_bound_to_the_approved_source_bytes_refuses(repo, kw):
    pair, cand, csha, rec = _reviewed(repo)
    man = _manifest(repo, **kw)
    with pytest.raises(FR.RecordRefused, match="manifest is not bound to the approved source bytes"):
        FR.record_fidelity_receipt(repo, "relay", _fidelity_receipt(repo, cand, csha, manifest=man))


def test_a_manifest_with_no_source_block_or_a_source_capture_it_never_recorded_refuses(repo):
    pair, cand, csha, rec = _reviewed(repo)
    man = _manifest(repo)
    d = json.loads(man.read_text("utf-8"))
    d.pop("source")
    man.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(FR.RecordRefused, match="not bound to the approved source bytes"):
        FR.record_fidelity_receipt(repo, "relay", _fidelity_receipt(repo, cand, csha, manifest=man))
    man = _manifest(repo)
    fid = _fidelity_receipt(repo, cand, csha, manifest=man, name="f2.json")
    d = json.loads(man.read_text("utf-8"))
    d["images"] = [dict(i, sha256="9" * 64) for i in d["images"]]
    man.write_text(json.dumps(d), encoding="utf-8")
    fid2 = _fidelity_receipt(repo, cand, csha, manifest=man, name="f3.json")
    with pytest.raises(FR.RecordRefused, match="not one the manifest recorded"):
        FR.record_fidelity_receipt(repo, "relay", fid2)


# ------------------------------------------------------------------ P1-3: missing or changed Meshy source bytes void acceptance, review and baseline
@pytest.mark.parametrize("how", ["missing", "changed", "contract_path_wrong"])
def test_record_not_live__missing_or_changed_meshy_source_bytes_void_acceptance_review_and_baseline(repo, how):
    pair, cand, csha = _verified(repo)
    assert FR.resolve_baseline(repo, "relay", csha)["is_baseline"] is True
    assert FR.resolve_region_acceptance(repo, "relay", "left", pair["left"][1])["accepted"] is True
    src = repo / SRC_PATH
    if how == "missing":
        src.unlink()
    elif how == "changed":
        src.write_bytes(SRC_BYTES + b"!")
    else:
        _contract(repo, operational=True, source_path="builds/_vault/src/elsewhere.glb")
    left = FR.resolve_region_acceptance(repo, "relay", "left", pair["left"][1])
    assert left["accepted"] is False and any("approved Meshy source" in w or "approved source" in w for w in left["why"])
    r = FR.resolve_baseline(repo, "relay", csha)
    assert r["is_baseline"] is False and r["reviewable"] is False and r["problems"]
    assert FR.current_baseline(repo, "relay") is None
    with pytest.raises(FR.RecordRefused, match="approved"):
        FR.approved_source(repo)
    glb, sha = _packet(repo, "right", "again")
    _gary(repo, FR.GATE_REGION["right"], sha)
    with pytest.raises(FR.RecordRefused, match="approved"):
        FR.region_accept(repo, "relay", glb, side="right")


# ------------------------------------------------------------------ every dependency of a recorded baseline is live
def _void(repo, how, monkeypatch, pair, cand, csha):
    if how == "candidate_bytes":
        cand.write_bytes(cand.read_bytes() + b"\x20\x20\x20\x20")
    elif how == "manifest_bytes":
        m = repo / "builds/_work/relay-source-capture/manifest.json"
        m.write_text(m.read_text("utf-8") + " ", encoding="utf-8")
    elif how == "thresholds":
        _contract(repo, operational=True, thresholds={"matched_view_max": {"depth_p95_norm": 0.001}, "normal_p99_deg_max": 8.0, "material_mismatch_max": 0.0})
    elif how == "contract_draft":
        _contract(repo, operational=False)
    elif how == "fidelity_receipt_bytes":
        f = repo / "builds/_work/relay-v1/fidelity-receipt.json"
        f.write_text(f.read_text("utf-8") + " ", encoding="utf-8")
    elif how == "capture_swapped":
        (repo / "builds/_work/relay-fidelity/profile.cand.fcap").write_bytes(b"swapped")
    elif how == "fidelity_superseded":
        fid = FR.resolve_baseline(repo, "relay", csha)["fidelity"]
        Chronicle(repo, "relay").append("superseded", actor_type="lead", status="VERIFIED", subject={"sha256": csha}, logical_key="sup-fid", supersedes=[fid["event_id"]])
    elif how == "producer_receipt_bytes":
        f = repo / "builds/_work/relay-v1/producer-receipt.json"
        f.write_text(f.read_text("utf-8") + " ", encoding="utf-8")
    elif how == "producer_tool_code":
        (repo / TOOL_FILES["producer"]).write_text("# changed\n", encoding="utf-8")
    elif how == "fidelity_tool_code":
        (repo / TOOL_FILES["fidelity"]).write_text("# changed\n", encoding="utf-8")
    elif how == "interface_bytes":
        (repo / IFACE_PATH).write_bytes(IFACE_BYTES + b"!")
    elif how == "region_voided":
        _gary(repo, FR.GATE_REGION["right"], pair["right"][1], FR.REJECT)
    elif how == "interface_ruled":
        _rule(repo, IFACE)
    elif how == "candidate_ruled":
        _rule(repo, csha)
    elif how == "gary_refuses":
        _gary(repo, FR.GATE_BASELINE, csha, FR.CHANGE)
    elif how == "plan_tampered":
        _ITS[0]["state"] = IT.TAMPERED
    elif how == "plan_gone":
        monkeypatch.setattr(FR, "_iterations", lambda repo_root, product: [])
    else:
        raise AssertionError(how)


@pytest.mark.parametrize("how", ["candidate_bytes", "manifest_bytes", "thresholds", "contract_draft", "fidelity_receipt_bytes", "capture_swapped", "fidelity_superseded",
                                 "producer_receipt_bytes", "producer_tool_code", "fidelity_tool_code", "interface_bytes", "region_voided", "interface_ruled", "candidate_ruled",
                                 "gary_refuses", "plan_tampered", "plan_gone"])
def test_record_not_live__changing_or_superseding_any_dependency_voids_the_baseline(repo, monkeypatch, how):
    pair, cand, csha = _verified(repo)
    assert FR.resolve_baseline(repo, "relay", csha)["is_baseline"] is True
    _void(repo, how, monkeypatch, pair, cand, csha)
    r = FR.resolve_baseline(repo, "relay", csha)
    assert r["is_baseline"] is False and r["problems"], how
    assert FR.current_baseline(repo, "relay") is None


def test_record_not_live__garys_approval_and_an_operational_contract_are_not_measured_fidelity(repo):
    pair, cand, csha, rec = _reviewed(repo)
    _gary(repo, FR.GATE_BASELINE, csha)
    with pytest.raises(FR.RecordRefused, match="measured fidelity is mandatory and Gary's visual verdict does not substitute"):
        FR.baseline_verify(repo, "relay", csha)


def test_an_approval_of_other_bytes_does_not_verify_this_candidate(repo):
    pair, cand, csha, rec = _reviewed(repo)
    FR.record_fidelity_receipt(repo, "relay", _fidelity_receipt(repo, cand, csha))
    _gary(repo, FR.GATE_BASELINE, OTHER)
    with pytest.raises(FR.RecordRefused, match="no live VERIFIED_APPROVAL"):
        FR.baseline_verify(repo, "relay", csha)


def test_a_fidelity_receipt_for_another_candidate_is_not_this_candidates_measurement(repo):
    pair, cand, csha, rec = _reviewed(repo)
    other, _same = _candidate(repo, name="measured-other")
    other.write_bytes(other.read_bytes() + b"    ")                       # different bytes -> a different candidate hash
    osha = hashlib.sha256(other.read_bytes()).hexdigest()
    assert osha != csha
    FR.record_fidelity_receipt(repo, "relay", _fidelity_receipt(repo, other, osha, name="other-fid.json"))
    _gary(repo, FR.GATE_BASELINE, csha)
    with pytest.raises(FR.RecordRefused, match="no live exact-candidate fidelity receipt"):
        FR.baseline_verify(repo, "relay", csha)


def test_record_not_live__a_record_for_another_lineage_is_not_this_lineages_baseline(repo, monkeypatch):
    pair, cand, csha = _verified(repo)
    monkeypatch.setattr(FR, "scope", lambda repo_root, product: {"product": "relay", "lineage": "relay-v2"})
    r = FR.resolve_baseline(repo, "relay", csha)
    assert r["is_baseline"] is False and any("relay-v1" in p and "relay-v2" in p for p in r["problems"])


def test_a_tampered_chronicle_reads_nothing_as_live(repo):
    pair, cand, csha = _verified(repo)
    p = repo / "chronicle/relay/events.jsonl"
    p.write_text(p.read_text("utf-8").replace("Gary Barrios", "Somebody Else", 1), encoding="utf-8")
    with pytest.raises(FR.RecordRefused, match="failed verification"):
        FR.resolve_baseline(repo, "relay", csha)


# ------------------------------------------------------------------ the ceremony
class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_the_verdict_ceremony_refuses_every_non_console_path(repo):
    with pytest.raises(FR.RecordRefused, match="only with --interactive"):
        FR.record_gary_verdict(repo, "relay", FR.GATE_BASELINE, "a" * 64, interactive=False)
    with pytest.raises(FR.RecordRefused, match="not an ordinary local console"):
        FR.record_gary_verdict(repo, "relay", FR.GATE_BASELINE, "a" * 64, interactive=True, stdin=io.StringIO("x\n"), stdout=io.StringIO(),
                               env={}, ancestry=[{"pid": 1, "name": "self"}])
    with pytest.raises(FR.RecordRefused, match="not an ordinary local console"):
        FR.record_gary_verdict(repo, "relay", FR.GATE_BASELINE, "a" * 64, interactive=True, stdin=_Tty("x\n"), stdout=_Tty(), env={"CLAUDECODE": "1"},
                               ancestry=[{"pid": 1, "name": "self"}])


def test_the_verdict_ceremony_records_only_the_exact_typed_answer(repo):
    kw = dict(interactive=True, env={}, ancestry=[{"pid": 1, "name": "self"}], challenge="abc123")
    with pytest.raises(FR.RecordRefused, match="nothing was recorded"):
        FR.record_gary_verdict(repo, "relay", FR.GATE_BASELINE, "a" * 64, stdin=_Tty("APPROVE_VISUAL wrong\n"), stdout=_Tty(), **kw)
    assert not (repo / "chronicle/relay/events.jsonl").exists()
    out = FR.record_gary_verdict(repo, "relay", FR.GATE_BASELINE, "a" * 64, stdin=_Tty("APPROVE_VISUAL abc123\n"), stdout=_Tty(), **kw)
    assert out["verdict"] == "APPROVE_VISUAL" and out["resolution"] == "VERIFIED_APPROVAL"
    row = Chronicle(repo, "relay").by_type(FR.EVENT)[0]
    assert row["actor_type"] == "gary" and row["status"] == "VERIFIED" and row["admitted_by"] == "lead"


def test_a_region_gate_needs_its_own_side_and_the_baseline_gate_takes_none(repo):
    kw = dict(interactive=True, env={}, ancestry=[{"pid": 1, "name": "self"}], stdin=_Tty("x\n"), stdout=_Tty())
    with pytest.raises(FR.RecordRefused, match="needs --side"):
        FR.record_gary_verdict(repo, "relay", FR.GATE_REGION["left"], "a" * 64, **kw)
    with pytest.raises(FR.RecordRefused, match="does not belong"):
        FR.record_gary_verdict(repo, "relay", FR.GATE_REGION["left"], "a" * 64, side="right", **kw)


def test_the_module_has_exactly_one_writer_of_an_actor_gary_row():
    src = Path(FR.__file__).read_text("utf-8")
    assert src.count('actor_type="gary"') == 1


def test_a_real_git_commit_is_what_makes_a_registry_reviewed(tmp_path):
    """No monkeypatch: with real git, the registry counts only while its working bytes equal HEAD's."""
    import subprocess
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@t"], ["git", "config", "user.name", "t"]):
        subprocess.run(cmd, cwd=tmp_path, check=True)
    (tmp_path / "contracts/assembly").mkdir(parents=True)
    (tmp_path / "tool.py").write_text("# t", encoding="utf-8")
    tool = {"kind": "producer", "name": "t", "version": "1", "stage": FR.PRODUCER_STAGE, "code_files": ["tool.py"]}
    tool["code_sha256"] = OL.code_sha(tmp_path, tool)
    reg = tmp_path / FR.REGISTRY
    reg.write_text(json.dumps({"schema": "af-trusted-operations/1", "tools": [tool]}), encoding="utf-8")
    assert OL.registry_state(tmp_path)["problem"] and "no committed" in OL.registry_state(tmp_path)["problem"]        # uncommitted: not reviewed
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "reviewed"], cwd=tmp_path, check=True)
    assert OL.registry_state(tmp_path)["problem"] is None and len(OL.registered_tools(tmp_path, "producer")) == 1
    tool["code_sha256"] = "0" * 63 + "1"                                                                           # a local edit of the pin
    reg.write_text(json.dumps({"schema": "af-trusted-operations/1", "tools": [tool]}), encoding="utf-8")
    assert "differs from its committed bytes" in OL.registry_state(tmp_path)["problem"] and OL.registered_tools(tmp_path, "producer") == []


# ======================================================================================================================= the admission boundary (Codex NO-GO on b76179d1)
def _forged_pair(root, kind, op_id, rec_path, inv_path):
    """Codex's reproduction: a COMPLETE, internally consistent handwritten parent/child pair - shared fabricated token, matching pid/run/stage, lease flag true, in-window
    timestamps, return code 0 - plus an af_operation binding.  Nothing here was ever spawned."""
    base = Path(root) / "builds/_work/relay-v1"
    token, pid = "forger:deadbeef0001", 424242
    parent = {"schema": attest.SCHEMA, "half": "parent", "run_id": op_id, "lane": f"lb_qa:{STAGES[kind]}", "stage": STAGES[kind], "launcher": OL.LAUNCHER, "launcher_pid": os.getpid(),
              "spawned_child_pid": pid, "resource": L.BLENDER, "transaction_token": token, "transaction_token_sha256": attest.token_digest(token),
              "lease_held_by_this_process_at_spawn": True, "child_returncode": 0, "started_utc": "2026-10-08T10:00:00Z", "finished_utc": "2026-10-08T10:00:30Z",
              "af_operation": {"operation_id": op_id, "invocation_sha256": hashlib.sha256(Path(inv_path).read_bytes()).hexdigest(),
                               "record_sha256": hashlib.sha256(Path(rec_path).read_bytes()).hexdigest()}}
    child = {"schema": attest.SCHEMA, "half": "child", "run_id": op_id, "stage": STAGES[kind], "child_pid": pid, "inherited_transaction": token,
             "inherited_transaction_sha256": attest.token_digest(token), "recorded_utc": "2026-10-08T10:00:10Z"}
    pp, cp = base / "forged.parent-attestation.json", base / "forged.child-attestation.json"
    pp.write_text(json.dumps(parent), encoding="utf-8")
    cp.write_text(json.dumps(child), encoding="utf-8")
    return pp, cp, parent, child


def _handwritten_record(root, kind, op_id="op-forged"):
    """A handwritten operation record carrying the CORRECT current code hash, and a handwritten invocation."""
    tool = FR.registered_tools(root, kind)[0]
    base = Path(root) / "builds/_work/relay-v1"
    cand, csha = _candidate(root)
    pair = _accepted_pair(root)
    inv = base / "forged.invocation.json"
    inv.write_text(json.dumps({"tool": tool["name"], "operation_id": op_id, "authorized": True}), encoding="utf-8")
    inv_ref = {"path": _rel(root, inv), "sha256": hashlib.sha256(inv.read_bytes()).hexdigest()}
    rec = {"schema": "af-operation-record/2", "kind": kind, "tool": {"name": tool["name"], "version": "1", "code_sha256": OL.code_sha(root, tool)}, "stage": STAGES[kind],
           "operation_id": op_id, "plan_id": PLAN, "writer_id": WRITER, "product": "relay", "lineage": "relay-v1", "parameters": {"control_set_hash": CTRL},
           "inputs": [_item(root, "source", SRC_PATH), _item(root, "interface", IFACE_PATH), _item(root, "left_packet", pair["left"][0]), _item(root, "right_packet", pair["right"][0])],
           "outputs": [_item(root, "candidate", cand)], "invocation": inv_ref}
    rp = base / "forged-op.json"
    rp.write_text(json.dumps(rec), encoding="utf-8")
    return rp, inv, rec


def _remove_forged_rows(root):
    p = Path(root) / "chronicle/relay/events.jsonl"
    keep = [ln for ln in p.read_text("utf-8").splitlines() if '"operation_id": "op-forged"' not in ln and '"operation_id":"op-forged"' not in ln]
    p.write_text(chr(10).join(keep) + (chr(10) if keep else ""), encoding="utf-8")


def test_a_complete_internally_consistent_forged_attestation_pair_passes_the_real_verifier_but_the_writer_does_not_admit_it(repo, monkeypatch):
    """(1) the REAL attest.verify says PASS for a fully handwritten pair - attestation correlates two files, it is not authenticity (so it is described that way);
    (2) the supported writer (admit_launched) still refuses it, even in a process holding the lease, because this process did not spawn it."""
    monkeypatch.setattr(attest, "verify_paths", _REAL_VERIFY_PATHS)
    rp, inv, rec = _handwritten_record(repo, "producer")
    pp, cp, parent, child = _forged_pair(repo, "producer", "op-forged", rp, inv)
    assert attest.verify(parent, child)["transaction_attestation"] == attest.PASS
    assert attest.verify_paths(pp, cp)["transaction_attestation"] == attest.PASS
    assert rec["tool"]["code_sha256"] == OL.code_sha(repo, FR.registered_tools(repo, "producer")[0])   # ... and the record carries the correct current code hash
    with pytest.raises(OL.LedgerRefused, match="merely sits in the workspace"):
        OL.admit_launched(repo, "relay", "producer", record_path=rp, invocation_path=inv, attestation_parent=pp, attestation_child=cp)
    assert OL.resolve_completion(repo, "relay", "producer", "op-forged")[0] is None


def test_KNOWN_LIMIT_same_user_code_that_appends_a_complete_row_directly_is_trusted_and_accepted(repo, monkeypatch):
    """THE ACKNOWLEDGED GAP, pinned so nobody mistakes the ledger for non-forgeable provenance.  Code running as this OS user that bypasses admit_launched and appends a row for a complete
    handwritten pair is accepted by the reader.  This is a workflow invariant against accidental, stale, incomplete or out-of-chain files; the only fix is a broker under another OS identity
    that launches the stage and owns the write path (not built).  If such a boundary is ever added this test must be replaced by its must-fail twin."""
    monkeypatch.setattr(attest, "verify_paths", _REAL_VERIFY_PATHS)
    rp, inv, rec = _handwritten_record(repo, "producer")
    pp, cp, _, _ = _forged_pair(repo, "producer", "op-forged", rp, inv)
    OL._append(repo, "relay", OL.build_entry(repo, "relay", "producer", record_path=rp, invocation_path=inv, attestation_parent=pp, attestation_child=cp))
    entry, problems = OL.resolve_completion(repo, "relay", "producer", "op-forged")
    assert entry is not None and problems == []


@pytest.mark.parametrize("how", ["stale_record_bytes", "stale_invocation", "stale_attestation_half", "incomplete_missing_child_half", "incomplete_record_deleted",
                                 "out_of_chain_plan", "no_ledger_row"])
def test_accidental_stale_incomplete_unrecorded_and_out_of_chain_records_are_not_evidence(repo, how):
    """The ledger's actual job: files that drifted, vanished, were never admitted, or belong to no live plan are refused on read."""
    pair = _accepted_pair(repo)
    cand, csha = _candidate(repo)
    base = repo / "builds/_work/relay-v1"
    if how == "no_ledger_row":
        _producer_receipt(repo, pair, cand, csha, mode="no_ledger")
    elif how == "out_of_chain_plan":
        _producer_receipt(repo, pair, cand, csha)
        _ITS[:] = [d for d in _ITS if d["kind"] != "writer"]                    # the writer the operation names is no longer a live receipt
    else:
        _producer_receipt(repo, pair, cand, csha)
        if how == "stale_record_bytes":
            f = base / "producer-op.json"
            f.write_text(f.read_text("utf-8") + " ", encoding="utf-8")
        elif how == "stale_invocation":
            f = base / "producer-op.json.invocation.json"
            f.write_text(f.read_text("utf-8") + " ", encoding="utf-8")
        elif how == "stale_attestation_half":
            f = base / "producer-op.json.parent-attestation.json"
            f.write_text(f.read_text("utf-8") + " ", encoding="utf-8")
        elif how == "incomplete_missing_child_half":
            (base / "producer-op.json.child-attestation.json").unlink()
        elif how == "incomplete_record_deleted":
            (base / "producer-op.json").unlink()
    entry, problems = OL.resolve_completion(repo, "relay", "producer", "op-1")
    assert problems, how


def test_a_registry_with_unpinned_tools_trusts_nothing_and_the_real_registry_is_empty(repo):
    doc = json.loads((repo / FR.REGISTRY).read_text("utf-8"))
    for t in doc["tools"]:
        t.pop("code_sha256")
    raw = json.dumps(doc).encode("utf-8")
    (repo / FR.REGISTRY).write_bytes(raw)
    _COMMITTED["registry"] = raw
    assert OL.registered_tools(repo, "producer") == [] and "no reviewed code_sha256 pin" in OL.registry_state(repo)["problem"]
    real = json.loads((REPO / FR.REGISTRY).read_text("utf-8"))
    assert real["tools"] == [] and not real.get("admission")


def test_a_launch_pair_edited_after_the_spawn_is_not_admitted(repo):
    """note_launch records the bytes the launcher produced; an edit afterwards breaks the match."""
    rp, inv, rec = _handwritten_record(repo, "producer")
    pp, cp, parent, _ = _forged_pair(repo, "producer", "op-forged", rp, inv)
    attest.note_launch(pp, cp)
    assert attest.launched_by_this_process(pp, cp) is True
    parent["extra"] = "edited"
    pp.write_text(json.dumps(parent), encoding="utf-8")
    assert attest.launched_by_this_process(pp, cp) is False
    with pytest.raises(OL.LedgerRefused, match="merely sits in the workspace"):
        OL.admit_launched(repo, "relay", "producer", record_path=rp, invocation_path=inv, attestation_parent=pp, attestation_child=cp)


def test_lb_qa_admits_a_registered_stage_only_through_the_launcher_hook(repo):
    """Unregistered stages admit nothing; a registered stage that cannot be admitted is a reported refusal (run_stage turns ok false); only lb_qa calls admit_launched."""
    from tools import lb_qa
    assert lb_qa.admit_registered_operation(repo, "some_unregistered_stage", "relay", [], Path("p"), Path("c"), returncode=0) is None
    got = lb_qa.admit_registered_operation(repo, FR.PRODUCER_STAGE, "relay", [], Path("p"), Path("c"), returncode=0)
    assert got["admitted"] is False and "needs a resolvable product" in got["reason"]
    flags = ["--af-operation-record", "x", "--af-operation-invocation", "y"]
    assert lb_qa.admit_registered_operation(repo, FR.PRODUCER_STAGE, "relay", flags, Path("p"), Path("c"), returncode=3)["admitted"] is False
    src = (REPO / "tools/lb_qa.py").read_text("utf-8")
    assert src.count("admit_registered_operation(") == 2 and '"operation_admission": operation_admission' in src
    callers = [f.as_posix() for f in (REPO / "factory").rglob("*.py") if "admit_launched(" in f.read_text("utf-8") and f.name != "operation_ledger.py"]
    assert callers == []
    assert not (REPO / "factory/qa/admission.py").exists()
