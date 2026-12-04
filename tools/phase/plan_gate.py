"""R-E: any tools/phase Blender WRITER that touches a lord-z candidate refuses without an OPEN lessons plan.

The tools/phase scripts were launched straight through `blender_lock.run_registered`, bypassing the plan/writer gate that `tools/lb_qa.run_stage` applies, so the arm-mechanics recipe and the
paused-program brief never reached them.  `check(cmd, repo_root)` is called from `run_registered`; it is the same `closed_parent_authorizes_writer` family: an OPEN plan whose authority is current,
or a refusal naming the command that opens one.

A command is gated when ALL hold: it runs a script under tools/phase, the script is not listed READ_ONLY (renders and measurements that write only evidence), and some argument (or the JSON spec an
argument points at) names a lord-z candidate.  Set AF_PLAN_GATE=off only inside a test that exercises something else.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

#: tools/phase scripts that never write a candidate (they read a blend and write evidence)
READ_ONLY = {"s4_deform_gate.py", "fbx_roundtrip.py", "phase_renders.py", "i0_render.py", "surface_distance.py", "unity_pose_render.py", "y1_dump.py"}
_LORD_Z = re.compile(r"lord[-_]?z", re.I)


class PlanGateRefused(RuntimeError):
    pass


def _script(cmd):
    parts = [str(c) for c in cmd]
    for i, c in enumerate(parts[:-1]):
        if c in ("--python", "-P"):
            return parts[i + 1]
    return None


def _touches_lord_z(cmd) -> bool:
    for a in map(str, cmd):
        if _LORD_Z.search(a):
            return True
        p = Path(a)
        if a.lower().endswith(".json") and p.is_file():
            try:
                if _LORD_Z.search(p.read_text(encoding="utf-8", errors="replace")[:20000]):
                    return True
            except OSError:
                pass
    return False


def is_gated(cmd) -> bool:
    s = _script(cmd)
    if not s:
        return False
    norm = s.replace("\\", "/")
    if "tools/phase/" not in norm or Path(norm).name in READ_ONLY:
        return False
    return _touches_lord_z(cmd)


def check(cmd, repo_root=None) -> None:
    if os.environ.get("AF_PLAN_GATE", "").lower() == "off" or not is_gated(cmd):
        return
    from factory.chronicle import iteration as IT
    root = repo_root or Path(__file__).resolve().parents[2]
    try:
        IT.require_open(root, "lord-z", kind="plan")
    except IT.IterationError as exc:
        raise PlanGateRefused(
            "REFUSED: tools/phase writer %s touches a lord-z candidate without an open plan: %s" % (Path(_script(cmd)).name, exc)) from exc
