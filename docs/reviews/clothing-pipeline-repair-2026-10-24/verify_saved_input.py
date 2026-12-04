"""Replay the known failure in memory; no writer, Blender, or candidate output.

python -B docs/reviews/clothing-pipeline-repair-2026-10-24/verify_saved_input.py
The old profile/envelope are loaded from the audited git base, not a mutable
Lead checkout. The old unsupported fit is used ONLY to isolate the envelope.
The repaired production path must refuse that unsupported fit first.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import types

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tools.phase import s6_profile as PR, s6t_envelope as EV, s6t_landmarks as LM
from tools.phase import s6_garment_derive as S6, s6_shell as SH, s6_hybrid as HY
from tools.phase import deformation_integrity as DI, garment_support as GS
from tools.phase.s6t_run import body_parts, weld_map

BASE = "1fe8e878600d0ed62b094e7030d6731b7d11dcc4"
PIECE = Path("C:/Users/developer/AppData/Local/Temp/claude/cycle2/a2")
OUT = Path(__file__).with_name("saved-input-verification.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def legacy_module(path):
    source = subprocess.check_output(["git", "show", BASE + ":" + path], cwd=REPO)
    module = types.ModuleType("audited_legacy_" + Path(path).stem)
    exec(compile(source, BASE + ":" + path, "exec"), module.__dict__)
    return module


def main():
    start = time.monotonic()
    receipt = json.loads((PIECE / "trousers.derivation.json").read_text())
    inputs = [PIECE / "trousers.derivation.json", PIECE / "trousers.source.npz", PIECE / "trousers.npz",
              Path(receipt["source_path"]), Path("C:/s/z1/lod-z2.npz"), Path("C:/s/y1/lod-r4.npz")]
    hashes = {str(p): sha(p) for p in inputs}
    assert sha(receipt["source_path"]) == receipt["source_sha256"]
    r = receipt["registration"]
    v, f, uv, tex = S6.load_generation(receipt["source_path"])
    v = LM.apply_piecewise(v, r["zmin_src"], r["piecewise"], *r["centre_src"], r["y0"])
    w, inv, g = weld_map(v, f)
    body = np.load("C:/s/z1/lod-z2.npz")
    bv, bf, parts = body["V"].astype(float), body["F"], body_parts()
    support = GS.trousers_support(bv, parts)
    keep, _ = SH.open_generation(w, g, r["anchors"], None)
    used = np.unique(g[keep].ravel())
    report = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "base": BASE, "inputs": hashes}
    try:
        PR.build(w[used], bv, parts, receipt["profile"]["params"])
    except PR.ProfileSupportError as exc:
        report["production_path"] = {"status": "REFUSED_UNSUPPORTED_BODY", "reason": str(exc), "details": exc.support}
    else:
        raise AssertionError("unsupported saved profile unexpectedly accepted")
    print("Repaired production path refused unsupported body data", flush=True)
    old_pr = legacy_module("tools/phase/s6_profile.py")
    model = old_pr.build(w[used], bv, support, receipt["profile"]["params"])
    profiled = old_pr.apply(w, model)
    h = r["hybrid"]
    bo = HY.BodyOffset(bv, bf)
    before, _ = HY.enforce_standoff(profiled, bv, bf, h["off_m"], h["z_full"], h["z_zero"], bo=bo, snap=h.get("snap"), eps=h.get("eps", 0))
    env, lc = h["envelope"], h["envelope"]["layer_cap"]
    layer = (lc["T0_m"], lc["z0"], lc["z1"])
    old_ev = legacy_module("tools/phase/s6t_envelope.py")
    old, _ = old_ev.cap_outer_standoff(before, bo, env["knots"], layer_cap=layer)
    try:
        DI.require_intact(before, old, g[keep], stage="old-envelope")
    except DI.DeformationError as exc:
        report["legacy_envelope"] = exc.report
    else:
        raise AssertionError("known destructive envelope was not caught")
    print("Original destructive envelope caught", flush=True)
    try:
        corrected, info = EV.cap_outer_standoff(before, bo, env["knots"], layer_cap=layer, faces=g[keep])
        report["repaired_envelope"] = {"status": "LOCAL_INTEGRITY_PASS_ONLY", "info": info,
            "integrity": DI.require_intact(before, corrected, g[keep], stage="repaired-envelope")}
    except DI.DeformationError as exc:
        report["repaired_envelope"] = {"status": "REFUSED_AT_DAMAGING_STAGE", "report": exc.report}
    report["inputs_unchanged"] = all(sha(p) == hashes[str(p)] for p in inputs)
    assert report["inputs_unchanged"]
    report["elapsed_seconds"] = round(time.monotonic() - start, 2)
    OUT.write_text(json.dumps(report, indent=2, default=lambda a: a.tolist()) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("inputs", "production_path")}), flush=True)


if __name__ == "__main__":
    main()
