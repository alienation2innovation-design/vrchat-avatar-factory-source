# preserve_remesh_probe.py  (DIAGNOSTIC ONLY -- lives in the scratchpad, not the repo)
"""Instrumented replay of preserve_remesh_stage.

Same work, same order, same process shape as the real stage. Adds:
  * Windows working-set / private-bytes (commit) and their PEAKS, read
    INSIDE this process at every patch and component boundary, so a
    transient spike inside patch k is still attributed to patch k.
  * system-wide available physical RAM at the same boundaries.
  * bpy datablock census (meshes/objects, and meshes with zero users --
    the orphans `bpy.data.objects.remove(...)` leaves behind).
  * per-patch and per-component wall time.

Every record is appended to a JSONL and fsync'd IMMEDIATELY, because the
lesson from run 11 is that a killed Blender leaves a zero-byte buffered
log and therefore no evidence at all.

Writes NO package and touches NO existing run directory. Read-only on
the patches it replays.

A safety ceiling aborts cleanly before the machine is endangered; the
abort is itself a recorded measurement, not a crash.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ["AF_PROBE_REPO"]).resolve()
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

HOLDER = assert_inherited_transaction("preserve_remesh_probe")

import bpy  # noqa: E402

from blender_scripts.authoring.preserve import job as J, remesh, bpyio  # noqa: E402
from factory.preserve import formats  # noqa: E402

GIB = 1024.0 ** 3
PRIVATE_CEILING_B = float(os.environ.get("AF_PROBE_CEILING_GIB", "12")) * GIB
AVAIL_FLOOR_B = float(os.environ.get("AF_PROBE_AVAIL_FLOOR_GIB", "4")) * GIB
OUT = Path(os.environ["AF_PROBE_OUT"])


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


class _MEMSTATUS(ctypes.Structure):
    _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def _resolve_meminfo():
    """Return (callable, handle, source). NEVER silently return zeros: an
    instrument that reports 0.0 because its call failed is the exact
    'reports more than it measured' defect this repo keeps meeting."""
    last = None
    for dll_name, func_name in (("kernel32", "K32GetProcessMemoryInfo"),
                                ("psapi", "GetProcessMemoryInfo")):
        try:
            dll = getattr(ctypes.WinDLL(dll_name, use_last_error=True), func_name)
        except (AttributeError, OSError) as exc:
            last = f"{dll_name}.{func_name}: {exc}"
            continue
        dll.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), wt.DWORD]
        dll.restype = wt.BOOL
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.GetCurrentProcess.argtypes = []
        handle = k32.GetCurrentProcess()
        probe = _PMC(); probe.cb = ctypes.sizeof(_PMC)
        if dll(handle, ctypes.byref(probe), probe.cb) and probe.WorkingSetSize > 0:
            return dll, handle, f"{dll_name}.{func_name}"
        last = f"{dll_name}.{func_name}: rc=0 err={ctypes.get_last_error()}"
    raise RuntimeError(f"no working process-memory counter: {last}")


_MEMINFO, _PROC_HANDLE, _MEM_SOURCE = _resolve_meminfo()
_GMS = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
_GMS.argtypes = [ctypes.POINTER(_MEMSTATUS)]
_GMS.restype = wt.BOOL


def _mem() -> dict:
    pmc = _PMC(); pmc.cb = ctypes.sizeof(_PMC)
    if not _MEMINFO(_PROC_HANDLE, ctypes.byref(pmc), pmc.cb):
        raise RuntimeError(f"{_MEM_SOURCE} failed: err={ctypes.get_last_error()}")
    ms = _MEMSTATUS(); ms.dwLength = ctypes.sizeof(_MEMSTATUS)
    if not _GMS(ctypes.byref(ms)):
        raise RuntimeError(f"GlobalMemoryStatusEx failed: err={ctypes.get_last_error()}")
    return {"ws_gib": round(pmc.WorkingSetSize / GIB, 4),
            "ws_peak_gib": round(pmc.PeakWorkingSetSize / GIB, 4),
            "private_gib": round(pmc.PrivateUsage / GIB, 4),
            "commit_gib": round(pmc.PagefileUsage / GIB, 4),
            "commit_peak_gib": round(pmc.PeakPagefileUsage / GIB, 4),
            "sys_avail_gib": round(ms.ullAvailPhys / GIB, 4),
            "sys_load_pct": int(ms.dwMemoryLoad),
            "_private_b": int(pmc.PrivateUsage), "_avail_b": int(ms.ullAvailPhys)}


def _datablocks() -> dict:
    meshes = list(bpy.data.meshes)
    return {"meshes": len(meshes), "objects": len(bpy.data.objects),
            "orphan_meshes": sum(1 for m in meshes if m.users == 0)}


_T0 = time.time()


def rec(event: str, **kw) -> dict:
    m = _mem()
    row = {"t_s": round(time.time() - _T0, 3), "event": event, **kw,
           **{k: v for k, v in m.items() if not k.startswith("_")}, **_datablocks()}
    with open(OUT, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    if m["_private_b"] > PRIVATE_CEILING_B or m["_avail_b"] < AVAIL_FLOOR_B:
        with open(OUT, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"t_s": round(time.time() - _T0, 3), "event": "SAFETY_ABORT",
                                 "why": "private-bytes ceiling or system-available floor crossed",
                                 "ceiling_gib": PRIVATE_CEILING_B / GIB,
                                 "avail_floor_gib": AVAIL_FLOOR_B / GIB, **row}) + "\n")
            fh.flush(); os.fsync(fh.fileno())
        sys.stderr.write("AF_PROBE_SAFETY_ABORT\n"); sys.stderr.flush()
        os._exit(9)
    return row


# ---- per-component instrumentation, by wrapping (the repo is untouched) ----
_ctx = {"patch": -1, "name": "", "comp": 0}
_real_obj = bpyio.object_from_arrays
_real_qf = remesh._quadriflow


def _obj_wrapped(name, V, F, face_int_attrs=None):
    _ctx["comp"] += 1
    rec("component_input", patch=_ctx["patch"], name=_ctx["name"], comp=_ctx["comp"],
        in_v=int(len(V)), in_f=int(len(F)))
    return _real_obj(name, V, F, face_int_attrs)


def _qf_wrapped(obj, target):
    t = time.time()
    rec("quadriflow_before", patch=_ctx["patch"], name=_ctx["name"], comp=_ctx["comp"], target=int(target))
    try:
        out = _real_qf(obj, target)
    finally:
        rec("quadriflow_after", patch=_ctx["patch"], name=_ctx["name"], comp=_ctx["comp"],
            target=int(target), qf_s=round(time.time() - t, 2))
    return out


# remesh.py calls these by module-global name, so rebinding on the module works.
bpyio.object_from_arrays = _obj_wrapped
remesh.bpyio = bpyio
remesh._quadriflow = _qf_wrapped


def main() -> None:
    job = J.load_job(J.job_path_from_argv())
    rec("start", holder=str(HOLDER), blender=bpy.app.version_string, mem_source=_MEM_SOURCE)
    arrays, meta = formats.read_package(Path(job["inputs"]["patches"]))
    rec("package_read", patches=len(meta["patches"]), digest=meta.get("digest"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rec("factory_settings")
    out_arrays, results = {}, []
    for k, patch in enumerate(meta["patches"]):
        _ctx.update({"patch": k, "name": patch["name"], "comp": 0})
        t = time.time()
        rec("patch_before", patch=k, name=patch["name"],
            target_faces=int(patch["target_faces"]), decimate_tris=int(patch["decimate_tris"]))
        Vq, Fq, quads, report = remesh.remesh_patch(
            arrays[f"V_{k}"], arrays[f"F_{k}"],
            target_faces=int(patch["target_faces"]),
            decimate_tris=int(patch["decimate_tris"]))
        out_arrays[f"Q_V_{k}"] = Vq; out_arrays[f"Q_F_{k}"] = Fq
        out_arrays[f"Q_QUADS_{k}"] = quads
        results.append({"name": patch["name"], "domain": patch["domain"], **report})
        rec("patch_after", patch=k, name=patch["name"], patch_s=round(time.time() - t, 2),
            out_faces=int(len(Fq)), out_verts=int(len(Vq)), components=int(report.get("components", 0)),
            preserved=int(report.get("preserved_components", 0)),
            out_arrays_mb=round(sum(a.nbytes for a in out_arrays.values()) / 1e6, 2))
    rec("done", patches=len(results))
    # deliberately writes NO package: this is a measurement, not a build


main()
