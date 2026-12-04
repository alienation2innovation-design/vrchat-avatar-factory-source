"""Read-only in-memory replay and floor ablations; never writes geometry."""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

REPO = Path("C:/Users/developer/.codex/worktrees/clothing-pipeline-repair/vrchat-avatar-factory")
OUT = Path(__file__).resolve().parent
SOURCE = REPO / "docs/reviews/trousers-wave-correction-2026-10-25/full-replay-01.json"
sys.path.insert(0, str(REPO))
from tools.phase import s6t_envelope as EV
from tools.phase import s6t_run as T
from tools.phase import deformation_integrity as DI


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def strain(before, after, faces):
    a, b = before[faces], after[faces]
    old = np.linalg.norm(a - np.roll(a, -1, axis=1), axis=2)
    new = np.linalg.norm(b - np.roll(b, -1, axis=1), axis=2)
    ends = np.stack([faces, np.roll(faces, -1, axis=1)], 2)
    sums, counts = np.zeros(len(before)), np.zeros(len(before))
    for side in (0, 1):
        np.add.at(sums, ends[:, :, side].ravel(), old.ravel())
        np.add.at(counts, ends[:, :, side].ravel(), 1.0)
    vs = sums / np.maximum(counts, 1)
    scale = np.maximum(old, np.maximum(vs[ends[:, :, 0]], vs[ends[:, :, 1]]))
    bad = (old > 1e-8) & (new > 4 * scale)
    return ends, old, new, scale, bad


source = json.loads(SOURCE.read_text(encoding="utf-8"))
report = {"kind": "READ_ONLY_ENVELOPE_CAUSAL_DIAGNOSTIC", "source_report_sha256": sha(SOURCE),
          "source_git_head": source["git_head"], "stages": [], "components": [], "cases": []}
tracked = {name: item for name, item in source["code"].items() if Path(item["path"]).is_file()}
changed = [name for name, item in tracked.items() if sha(item["path"]) != item["sha256"]]
if changed:
    raise RuntimeError("code no longer matches exact replay: " + repr(changed))
report["code"] = {name: item for name, item in tracked.items() if name in (
    "tools/phase/s6t_envelope.py", "tools/phase/s6t_run.py", "tools/phase/s6_profile.py",
    "tools/phase/s6_hybrid.py", "tools/phase/deformation_integrity.py")}
report["inputs"] = source["inputs"]
for name, item in source["inputs"].items():
    if sha(item["path"]) != item["sha256"]:
        raise RuntimeError("input changed: " + name)

captures = []
lines, start = inspect.getsourcelines(EV._cap_component)
floor_line = start + next(i for i, line in enumerate(lines) if "P += lift[:, None]" in line)


def local_trace(frame, event, arg):
    if event == "line" and frame.f_lineno == floor_line:
        loc = frame.f_locals
        captures.append({key: loc[key] for key in ("before", "used", "faces", "bo", "N", "i", "sd", "i2", "sd_after", "lift", "floor_m", "cell", "field_cell")})
        captures[-1]["prefloor"] = loc["P"].copy()
    return local_trace


def trace(frame, event, arg):
    return local_trace if frame.f_code is EV._cap_component.__code__ else None


original_check = T.check_deformation
failed = {}


def observe(before, after, faces, stage, out):
    try:
        measured = original_check(before, after, faces, stage, out)
        report["stages"].append(measured)
        return measured
    except DI.DeformationError as exc:
        report["stages"].append(exc.report)
        failed.update(before=before.copy(), after=after.copy(), faces=faces.copy(),
                      guard=copy.copy(T.GUARD), stage=stage)
        raise  # the original refusal is never suppressed


T.check_deformation = observe
T.COLLECT = None
T.SNAPS = None
started = time.perf_counter()
sys.settrace(trace)
try:
    T.run_t(**copy.deepcopy(source["parameters"]), dry_run=True)
    raise RuntimeError("expected the source replay's refusal")
except DI.DeformationError as exc:
    report["original_refusal"] = exc.report
finally:
    sys.settrace(None)
    T.check_deformation = original_check
report["replay_seconds"] = time.perf_counter() - started
if failed.get("stage") != "envelope":
    raise RuntimeError("first refusal is not envelope: " + repr(failed.get("stage")))

before, after, faces = (failed[name] for name in ("before", "after", "faces"))
ends, old, new, scale, bad = strain(before, after, faces)
pairs = sorted(set(tuple(sorted(pair)) for pair in ends[bad].tolist()))
report["offending_edges"] = []
for pair in pairs:
    indices = np.array(pair)
    face_rows, edge_columns = np.where(np.any(np.all(ends == indices, axis=2) | np.all(ends == indices[::-1], axis=2), axis=1)[:, None] & bad)
    detail = {"welded_vertices": pair, "before_m": before[indices], "after_m": after[indices],
              "before_length_mm": float(np.linalg.norm(np.diff(before[indices], axis=0)) * 1000),
              "after_length_mm": float(np.linalg.norm(np.diff(after[indices], axis=0)) * 1000),
              "adjacent_checked_face_rows": face_rows.tolist(), "local_scales_mm": (scale[face_rows, edge_columns] * 1000).tolist()}
    for component_id, capture in enumerate(captures):
        distances, local = cKDTree(capture["before"]).query(before[indices])
        if distances.max() > 1e-12:
            continue
        bo, i, i2 = capture["bo"], capture["i"][local], capture["i2"][local]
        detail.update(component=component_id, local_vertices=local.tolist(), prefloor_m=capture["prefloor"][local],
                      prefloor_length_mm=float(np.linalg.norm(np.diff(capture["prefloor"][local], axis=0)) * 1000),
                      initial_body_samples=bo.S[i], initial_normals=bo.N[i], final_body_samples=bo.S[i2], final_normals=bo.N[i2],
                      initial_normal_dot=float(bo.N[i][0] @ bo.N[i][1]), final_normal_dot=float(bo.N[i2][0] @ bo.N[i2][1]),
                      nearest_sample_separation_mm=float(np.linalg.norm(bo.S[i2][0] - bo.S[i2][1]) * 1000),
                      initial_standoff_mm=capture["sd"][local] * 1000, prefloor_standoff_mm=capture["sd_after"][local] * 1000,
                      final_lift_mm=capture["lift"][local] * 1000)
        break
    report["offending_edges"].append(detail)


def evaluate_case(name, component_vertices):
    candidate = after.copy()
    for capture, values in zip(captures, component_vertices):
        distances, indices = cKDTree(before).query(capture["before"])
        if distances.max() > 1e-12:
            raise RuntimeError("component mapping changed")
        candidate[indices] = values
    kwargs = T.stage_flatten("envelope")
    kwargs["collapse_budget_m2"] = max(0, failed["guard"]["collapse_budget_m2"] - failed["guard"]["collapse_spent_m2"])
    try:
        guard = DI.require_intact(before, candidate, faces, stage=name, **kwargs)
    except DI.DeformationError as exc:
        guard = exc.report
    residuals = []
    for capture, values in zip(captures, component_vertices):
        target = np.minimum(capture["sd"], capture["floor_m"])
        residual = np.maximum(target - capture["bo"].standoff(values), 0) * 1000
        residuals.append({"max_mm": float(residual.max()), "over_0p1mm": int((residual > .1).sum()), "over_0p5mm": int((residual > .5).sum())})
    report["cases"].append({"name": name, "guard": guard, "floor_residual": residuals})


evaluate_case("original_final_floor", [c["prefloor"] + c["lift"][:, None] * c["bo"].N[c["i2"]] for c in captures])
evaluate_case("causal_ablation_no_final_floor", [c["prefloor"] for c in captures])
initial_normal = []
smoothed_lift = []
for capture in captures:
    pre, b, N, bo = capture["prefloor"], capture["before"], capture["N"], capture["bo"]
    target = np.minimum(capture["sd"], capture["floor_m"])
    initial_sd = capture["sd"] + ((pre - b) * N).sum(1)
    initial_normal.append(pre + np.maximum(0, target - initial_sd)[:, None] * N)
    correction = capture["lift"][:, None] * bo.N[capture["i2"]]
    smoothed_lift.append(pre + EV.continuous_displacement(pre, correction, capture["field_cell"] or capture["cell"]))
evaluate_case("use_initial_normal_for_final_floor", initial_normal)
evaluate_case("interpolate_final_floor_vector_once", smoothed_lift)
report["code_unchanged"] = all(sha(item["path"]) == item["sha256"] for item in tracked.values())
report["inputs_unchanged"] = all(sha(item["path"]) == item["sha256"] for item in source["inputs"].values())
(OUT / "result.json").write_text(json.dumps(report, indent=2, default=json_default) + "\n", encoding="utf-8")
print(json.dumps({"report": str(OUT / "result.json"), "replay_seconds": report["replay_seconds"], "edge_count": len(pairs), "cases": [{"name": c["name"], "pass": c["guard"]["pass"], "problems": c["guard"]["problems"], "floor_residual": c["floor_residual"]} for c in report["cases"]]}, indent=2))
