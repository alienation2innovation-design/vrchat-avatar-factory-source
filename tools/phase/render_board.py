"""AC-2.5: the production render launcher.  Validates the spec (tools/phase/render_identity.spec_problems) BEFORE Blender starts, renders through tools/phase/s6t_look.py, and writes identity.json beside the boards.

    python -m tools.phase.render_board <spec.json> [--diagnostic]

A production spec names the candidate's body blend and, for every piece, its baked albedo and normal; anything less is refused with the reason.  `--diagnostic` renders a flat-clay board labelled DIAGNOSTIC (`*.DIAGNOSTIC.png`,
identity.satisfies_production_evidence = false): it can inspect a shape and can never satisfy production appearance evidence.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools.phase import render_identity as RI

LOOK = Path(__file__).resolve().parent / "s6t_look.py"
BLENDER = r"C:\Tools\Blender\4.5.12\blender.exe"


class RenderRefused(RuntimeError):
    pass


def _input_hashes(spec):
    paths = [spec.get("body"), spec.get("body_blend")]
    paths += [pc.get(k) for pc in spec.get("pieces", []) for k in ("npz", "albedo", "normal")]
    paths += [v.get("reference") for v in spec.get("views", [])]
    return {str(Path(p).resolve()): RI.sha256_file(p) if Path(p).is_file() else None for p in paths if p}


def render(spec_path, diagnostic=False):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    if diagnostic:
        spec["mode"] = "diagnostic"
    probs = RI.spec_problems(spec)
    if probs:
        raise RenderRefused("production render REFUSED (L-78): " + " | ".join(probs))
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    run_spec = out / "render.spec.json"
    run_spec.write_text(json.dumps(spec, indent=1), encoding="utf-8", newline="\n")
    inputs_before = _input_hashes(spec)
    from factory.avatar import blender_lock as BL
    with open(out / "render.log", "w") as f:
        r = BL.run_registered([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(LOOK), "--", str(run_spec)], label="render_board", wait=True, stdout=f, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        raise RenderRefused("Blender exited %s (see %s)" % (r.returncode, out / "render.log"))
    if inputs_before != _input_hashes(spec):
        raise RenderRefused("render inputs changed while Blender was running; no identity may certify these images")
    suffix = ".DIAGNOSTIC.png" if spec.get("mode") == "diagnostic" else ".png"
    files = {v["name"]: str(out / (v["name"] + suffix)) for v in spec["views"]}
    ident = RI.build_identity(spec, files, "CYCLES CPU principled cloth shader (s6t_look.py)", body_textures=_body_textures(spec))
    (out / "identity.json").write_text(json.dumps(ident, indent=1), encoding="utf-8", newline="\n")
    return ident


def _body_textures(spec):
    p = out = Path(spec["out"]) / "body_textures.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []


if __name__ == "__main__":
    ident = render(sys.argv[1], "--diagnostic" in sys.argv)
    print(json.dumps({"mode": ident["mode"], "views": [v["file"] for v in ident["views"]]}, indent=1))
