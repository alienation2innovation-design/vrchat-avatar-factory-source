"""Source-capture driver controls.  SYNTHETIC world only; nothing here is Relay evidence and the real registry / contract are untouched."""
from __future__ import annotations

import json
import shutil
import sys
import types

import numpy as np
import pytest

from factory.qa import face_fidelity as FF
from factory.qa import face_masks as FM
from tests.unit.qa import appearance_fixtures as AF
from tests.unit.qa import fidelity_fixtures as X
from tests.unit.qa import relay_world_fixtures as W
from tools import relay_fidelity_cameras as RC
from tools import relay_fidelity_capture as CAP

APPEARANCE = "factory.qa.face_appearance"


@pytest.fixture()
def env(tmp_path):
    root = tmp_path / "repo"
    w = W.write_world(root / "builds/_work/iface")
    reg = W.reg_file(root / "builds/_work/iface")
    src_rel = "builds/_vault/src/model.glb"
    (root / "builds/_vault/src").mkdir(parents=True)
    shutil.copy(w["source"], root / src_rel)
    (root / "contracts/assembly").mkdir(parents=True)
    (root / "contracts/assembly/relay-face-assembly.json").write_text(json.dumps({"interface_inputs": [{"role": "eye_topology_interface", "sha256": w["iface_sha"]}]}))
    doc = RC.build_proposal(w["source"], w["interface"], w["topology"], reg, expected_source_sha=w["src_sha"], resolution=96)
    defs = doc["cameras"]["definitions"]

    def contract(operational):
        c = {"schema": "af-visual-identity/1", "status": "OPERATIONAL" if operational else "DRAFT_UNMEASURED", "operational_use": "ALLOWED" if operational else "REFUSED",
             "source": {"path": src_rel, "sha256": w["src_sha"]}, "cameras": {"names": [d["name"] for d in defs], "definitions": defs}, "thresholds": X.THRESHOLDS,
             "missing_for_operational_use": []}
        if operational:
            thr = json.loads(json.dumps(AF.THR))
            thr["eye_views"] = {"eye_left_tight": {"opposite": "eye_right_tight", "mirror": "horizontal"}, "eye_right_tight": {"opposite": "eye_left_tight", "mirror": "horizontal"}}
            c.pop("thresholds")
            c["threshold_classes"] = X.classes(X.THRESHOLDS, thr, X.LOCAL_THRESHOLDS)
        p = root / ("contracts/identity/visual/" + ("op.json" if operational else "draft.json"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(c))
        return p
    P, F = W.source_mesh()[:2]
    parts = [{"name": "Relay_Body", "positions": P, "faces": F, "normals": FF.smooth_normals(P, F), "materials": np.full(len(F), "material_0")}]
    for name, x in (("Relay_LeftEye", 0.04), ("Relay_RightEye", -0.04)):
        ep, ef, en = X.uv_sphere(8, 12, 0.01, (x, 0.8, 0.05))
        parts.append({"name": name, "positions": ep, "faces": ef, "normals": en, "materials": np.full(len(ef), "material_0")})
    cand = root / "builds/_work/cand/candidate.glb"
    X.write_glb(cand, parts)
    return {"root": root, "w": w, "reg": reg, "src": root / src_rel, "op": contract(True), "draft": contract(False), "cand": cand, "defs": defs}


def _kw(env, contract, out, **over):
    kw = dict(contract_path=contract, source_path=env["src"], interface_path=env["w"]["interface"], topology_path=env["w"]["topology"],
              registration_path=env["reg"], out_dir=env["root"] / out, threshold_class=X.CLASS)
    kw.update(over)
    return kw


@pytest.fixture()
def fake_appearance(monkeypatch):
    calls = []
    mod = types.ModuleType(APPEARANCE)

    def capture_appearance(mesh_path, cameras, masks, out_dir):
        calls.append({"mesh": str(mesh_path), "cameras": [c["name"] for c in cameras], "masks": sorted(masks), "out": str(out_dir)})
        return {"schema": "fake-appearance/0", "cameras": [c["name"] for c in cameras]}
    mod.capture_appearance = capture_appearance
    monkeypatch.setitem(sys.modules, APPEARANCE, mod)
    return calls


@pytest.fixture()
def no_appearance_module(monkeypatch):
    monkeypatch.setitem(sys.modules, APPEARANCE, None)           # `import` of a None entry raises ImportError


def test_draft_contract_is_refused_without_the_labelled_flag(env, fake_appearance):
    with pytest.raises(FF.FidelityRefused, match="UNMEASURED"):
        CAP.run(env["root"], **_kw(env, env["draft"], "out1"))
    assert not (env["root"] / "out1").exists()


def test_labelled_run_is_written_under_a_marked_path_and_can_never_satisfy_a_receipt(env):
    drv = CAP.run(env["root"], **_kw(env, env["draft"], "out2", calibration=True, no_appearance=True))
    assert "calibration" in drv["capture_manifest"]["path"].split("/")
    assert drv["calibration"] is True and drv["satisfies_real_receipt"] is False and drv["thresholds_sha256"] is None
    assert drv["appearance"]["state"] == "UNMEASURED"
    man = env["root"] / drv["capture_manifest"]["path"]
    with pytest.raises(FF.FidelityRefused, match="threshold"):
        FF.measure(env["root"], candidate_path=env["cand"], source_path=env["src"], contract_path=env["op"], capture_manifest_path=man, out_dir=env["root"] / "m1")


def test_missing_appearance_module_refuses_before_writing_anything(env, no_appearance_module):
    with pytest.raises(FF.FidelityRefused, match="appearance capture module"):
        CAP.run(env["root"], **_kw(env, env["op"], "out3"))
    with pytest.raises(FF.FidelityRefused, match="appearance capture module"):
        CAP.run(env["root"], **_kw(env, env["draft"], "out3b", calibration=True))
    assert not (env["root"] / "out3").exists() and not (env["root"] / "out3b").exists()


def test_real_run_binds_everything_and_the_manifest_is_consumable_by_measure(env, fake_appearance):
    drv = CAP.run(env["root"], **_kw(env, env["op"], "out4"))
    assert drv["calibration"] is False and drv["satisfies_real_receipt"] is True
    assert drv["source"]["unchanged"] and drv["source"]["sha256_start"] == drv["source"]["sha256_end"] == env["w"]["src_sha"]
    man_path = env["root"] / drv["capture_manifest"]["path"]
    man = json.loads(man_path.read_text())
    assert man["frozen"]["camera_set_sha256"] == drv["camera_set_sha256"] == FF._canon_sha(env["defs"])
    assert drv["masks"]["definition_sha256"] == FM._canon({k: v for k, v in json.loads((env["root"] / "out4/mask-definition.json").read_text()).items() if k != "definition_sha256"})
    # the manifest's own mask files hash to what the driver recorded per camera
    assert sorted(m["camera"] for m in man["masks"]) == sorted(drv["masks"]["per_camera"])
    assert drv["appearance"]["state"] == "CAPTURED" and drv["appearance"]["sha256"]
    assert man["frozen"]["threshold_class"] == X.CLASS and man["frozen"]["threshold_class_sha256"] == drv["threshold_class_sha256"] and drv["threshold_class"] == X.CLASS
    assert man["frozen"]["local_defect_thresholds_sha256"] == FF._canon_sha(X.LOCAL_THRESHOLDS) == drv["local_defect_thresholds_sha256"]
    # the capture is aperture-derived (continuity definition v2 with a millimetre guard band), so it binds the validated-aperture topology the rim gates need and freezes the guard / ring masks
    assert man["continuity"]["version"] == FF.CONTINUITY_VERSION and "guard_band_mm" in man["continuity"]["definition"]
    assert man["rim_inputs"]["topology"]["sha256"] == FF._file_sha(env["w"]["topology"])
    assert all(set(FF.continuity_masks(man, man_path.parent, c["name"])) == {"guard", "ring"} for c in env["defs"])
    # this synthetic candidate is the plain source head: it does not carry the topology's opening vertices (which index the INTERFACE), so the rim gates cannot be measured on it and
    # measure REFUSES instead of producing a receipt without them
    with pytest.raises(FF.FidelityRefused, match="rim gates cannot be measured on the candidate"):
        FF.measure(env["root"], candidate_path=env["cand"], source_path=env["src"], contract_path=env["op"], capture_manifest_path=man_path, out_dir=env["root"] / "m2",
                   registration=FF.IDENTITY_REGISTRATION, synthetic_control=True, threshold_class=X.CLASS)
    # the driver wrote an immutable binding file whose hash it reports
    assert FF._file_sha(env["root"] / drv["driver_manifest"]["path"]) == drv["driver_manifest"]["sha256"]


def test_a_real_capture_must_name_a_usable_threshold_class(env, fake_appearance):
    for cls, why in ((None, "no threshold class was named"), ("optimized_carrier", "EMPTY SLOT"), ("nonsense", "not a known threshold class")):
        with pytest.raises(FF.FidelityRefused, match=why):
            CAP.run(env["root"], **_kw(env, env["op"], "outc", threshold_class=cls))
    assert not (env["root"] / "outc").exists()                                                       # refused up front: nothing written


def test_real_run_rules_flags_and_paths(env, fake_appearance):
    with pytest.raises(FF.FidelityRefused, match="only for a labelled"):
        CAP.run(env["root"], **_kw(env, env["op"], "out5", no_appearance=True))
    with pytest.raises(FF.FidelityRefused, match="may not be written under"):
        CAP.run(env["root"], **_kw(env, env["op"], "out6/calibration"))
    with pytest.raises(FF.FidelityRefused, match="ONLY the contract's frozen camera"):
        CAP.run(env["root"], **_kw(env, env["op"], "out7", cameras=env["defs"]))


def test_the_interface_is_refused_as_the_reference_and_unsafe_masks_are_refused(env, fake_appearance):
    with pytest.raises(FF.FidelityRefused, match="(?i)interface|approved source"):
        CAP.run(env["root"], **_kw(env, env["op"], "out8", source_path=env["w"]["interface"]))
    with pytest.raises(FM.MaskRefused):
        CAP.run(env["root"], **_kw(env, env["draft"], "out9", calibration=True, no_appearance=True,
                                   topology_path=env["root"] / "missing-topology.json"))


def test_cli_exit_codes(env, fake_appearance, capsys):
    args = ["--repo-root", str(env["root"]), "--source", str(env["src"]), "--interface", str(env["w"]["interface"]), "--topology", str(env["w"]["topology"]),
            "--registration", str(env["reg"])]
    assert CAP.main(args + ["--contract", str(env["draft"]), "--out-dir", str(env["root"] / "c1")]) == 2
    assert CAP.main(args + ["--contract", str(env["op"]), "--out-dir", str(env["root"] / "c2")]) == 2             # a real capture must NAME its threshold class
    assert CAP.main(args + ["--contract", str(env["op"]), "--out-dir", str(env["root"] / "c2"), "--threshold-class", "optimized_carrier"]) == 2    # an EMPTY slot refuses
    assert CAP.main(args + ["--contract", str(env["op"]), "--out-dir", str(env["root"] / "c2"), "--threshold-class", X.CLASS]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["appearance"] == "CAPTURED"
