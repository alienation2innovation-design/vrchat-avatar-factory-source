"""v5h I4: run writers for real in headless Blender: each must exit 0, leave its output plus a stage report, and a copy with an injected SyntaxError must exit non-zero under --python-exit-code 1.
python -m tools.i4_writer_smoke <out_dir>"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BL = r"C:\Tools\Blender\4.5.12\blender.exe"


def run(script, args):
    r = __import__("factory.avatar.blender_lock", fromlist=["x"]).run_registered([BL, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script), "--", *args], capture_output=True, text=True, cwd=REPO)
    return r.returncode, (r.stdout + r.stderr)[-300:]


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    spec = out / "mv_spec.json"
    spec.write_text(json.dumps({"identity": "smoke", "items": [], "out": str(out / "mv.blend")}))
    cases.append(("blender_scripts/authoring/mv_scene.py", [str(spec)], out / "mv.blend"))
    spec2 = out / "bv_spec.json"
    spec2.write_text(json.dumps({"joins": [{"name": "j", "normal": [0, 0, 1], "center": [0, 0, 0], "radius": 0.05}], "defects": [], "identity": "smoke", "out": str(out / "bv.blend")}))
    cases.append(("blender_scripts/authoring/base_v1_scene.py", [str(spec2)], out / "bv.blend"))
    (out / "cuffdir").mkdir(exist_ok=True)
    cases.append(("blender_scripts/authoring/lordz_cuff_reference_proxy.py", [str(out / "cuffdir")], out / "cuffdir" / "proxy.blend"))
    res = []
    for rel, args, produced in cases:
        script = REPO / rel
        rc, tail = run(script, args)
        report = Path(str(produced) + ".stage.json") if False else None
        side = [p.name for p in out.glob(produced.name + "*")]
        # the injected-error control: same directory so the repo-relative imports resolve
        inj = script.with_name("_inject_" + script.name)
        inj.write_text(script.read_text("utf-8") + "\ndef broken(:\n    pass\n", "utf-8")
        try:
            rc2, tail2 = run(inj, args)
        finally:
            inj.unlink()
        res.append({"writer": rel, "exit_code": rc, "produced": produced.is_file(), "files_beside_output": side, "injected_syntax_error_exit_code": rc2, "ok": rc == 0 and produced.is_file() and Path(str(produced.with_suffix(".json"))).is_file() and rc2 != 0, "tail": tail if rc else ""})
    (out / "smoke.json").write_text(json.dumps(res, indent=1), "utf-8")
    for r in res:
        print(r["writer"], "exit", r["exit_code"], "out", r["produced"], "beside", r["files_beside_output"], "injected exit", r["injected_syntax_error_exit_code"], "OK" if r["ok"] else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1])
