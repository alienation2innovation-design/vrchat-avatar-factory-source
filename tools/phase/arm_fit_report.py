"""Read-only arm-fit preparation from a saved PoseDump.Run and its FBX binding.

Reuses factory.motion.achieved; does not solve a pose, alter an avatar, certify
motion or estimate human proportions. Targets are explicit measurements with
explicit tolerances, never inferred from pose names or muscle values. Absolute
and bind-relative elbow flexion remain different quantities. Missing SDK poses,
wearer calibration and runtime tracking stay UNVERIFIED.

CLI writes a NEW diagnostic file only; omit --out to print to stdout.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

from factory.motion import achieved as A

SCHEMA = "af-arm-fit-diagnostic/1"
EXTRA_DEFINITIONS = {
    "upperarm_mm": "UpperArm pivot to LowerArm pivot, world metres converted once to mm",
    "forearm_mm": "LowerArm pivot to Hand pivot; excludes the hand",
    "joint_chain_mm": "upperarm_mm + forearm_mm; excludes clavicle and hand",
    "shoulder_to_wrist_mm": "straight-line distance UpperArm pivot to Hand pivot",
    "upperarm_elevation_deg": "signed elevation above the plane perpendicular to captured root up",
    "reach_right_mm": "Hand minus UpperArm projected on captured root right",
    "reach_up_mm": "Hand minus UpperArm projected on captured root up",
    "reach_forward_mm": "Hand minus UpperArm projected on captured root forward",
    "shoulder_world_displacement_mm": "UpperArm pivot displacement from bind in world space; includes body/root motion",
    "shoulder_relative_to_chest_delta_mm": "change in UpperArm-minus-Chest vector from bind; includes chest rotation",
    "palm_normal_root": "geometric palm normal from Hand, MiddleProximal, IndexProximal and LittleProximal, projected on root right/up/forward; not controller alignment",
}
TARGET_METRICS = set(A.OUTPUTS) | (set(EXTRA_DEFINITIONS) - {"palm_normal_root"})


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vector(value, size, label):
    if not isinstance(value, (list, tuple)) or len(value) != size or not all(map(_number, value)):
        raise ValueError(f"{label}: expected {size} finite numbers")
    return list(value)


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]


def _norm(v):
    return math.sqrt(_dot(v, v))


def _axes(meta):
    axes = meta.get("axes")
    if not axes:
        return None
    out = {k: _vector(axes.get(k), 3, "axes." + k) for k in ("right", "up", "forward")}
    for k, v in out.items():
        if abs(_norm(v) - 1) > 1e-5:
            raise ValueError("axes must be unit vectors")
        for j, w in out.items():
            if j != k and abs(_dot(v, w)) > 1e-5:
                raise ValueError("axes must be orthogonal")
    if _dot(_cross(out["right"], out["up"]), out["forward"]) < 0.99999:
        raise ValueError("axes do not use PoseDump's Unity right/up/forward convention")
    return out


def _inputs(pos, rot, side):
    # PoseDump uses HumanBodyBones identifiers, not guessed object names.
    names = [side + ("Shoulder" if k == "UpperArmParent" else k) for k in A.SLOTS]
    pp, qq = [], []
    for name in names:
        pp.append(_vector(pos[name], 3, name) if name in pos else None)
        q = _vector(rot[name], 4, name + ".rotation") if name in rot else None
        if q is not None and abs(_norm(q) - 1) > 1e-4:
            raise ValueError(name + ": rotation must be a unit quaternion")
        qq.append(q)
    if any(pp[i] is None for i in (1, 2, 3)):
        raise ValueError(side + ": missing UpperArm, LowerArm or Hand position")
    if any(math.dist(pp[a], pp[b]) < 1e-9 for a, b in ((1, 2), (2, 3))):
        raise ValueError(side + ": zero-length arm segment")
    return pp, qq


def _side(bind, current, side, axes, bind_chest, chest):
    bp, br = bind
    pp, qq = current
    out = A.side_angles(bp, br, pp, qq, side)
    upper, fore, reach = _sub(pp[2], pp[1]), _sub(pp[3], pp[2]), _sub(pp[3], pp[1])
    out.update(upperarm_mm=_norm(upper)*1000, forearm_mm=_norm(fore)*1000,
               joint_chain_mm=(_norm(upper)+_norm(fore))*1000,
               shoulder_to_wrist_mm=_norm(reach)*1000,
               shoulder_world_displacement_mm=math.dist(pp[1], bp[1])*1000,
               shoulder_relative_to_chest_delta_mm=None, upperarm_elevation_deg=None,
               reach_right_mm=None, reach_up_mm=None, reach_forward_mm=None,
               palm_normal_root=None)
    if bind_chest is not None and chest is not None:
        out["shoulder_relative_to_chest_delta_mm"] = math.dist(_sub(pp[1], chest), _sub(bp[1], bind_chest))*1000
    if axes:
        out["upperarm_elevation_deg"] = math.degrees(math.asin(max(-1, min(1, _dot(upper, axes["up"])/_norm(upper)))))
        for axis in ("right", "up", "forward"):
            out[f"reach_{axis}_mm"] = _dot(reach, axes[axis])*1000
        if all(pp[i] is not None for i in (4, 5, 7)):
            normal = _cross(_sub(pp[5], pp[3]), _sub(pp[4], pp[7]))
            n = _norm(normal)
            if n > 1e-12:
                sign = 1 if side == "Right" else -1
                out["palm_normal_root"] = [sign * _dot(normal, axes[a])/n for a in ("right", "up", "forward")]
    return out


def _checks(rows, targets):
    by_name = {p["name"]: p for p in rows}
    result = []
    for t in targets:
        if (not isinstance(t, dict) or not isinstance(t.get("pose"), str) or not t["pose"]
                or t.get("side") not in A.SIDES or t.get("metric") not in TARGET_METRICS
                or not _number(t.get("value")) or not _number(t.get("tolerance")) or t["tolerance"] < 0):
            raise ValueError("targets require pose, Left/Right side, known scalar metric, finite value and nonnegative tolerance")
        value = by_name.get(t["pose"], {}).get("sides", {}).get(t["side"], {}).get(t["metric"])
        error = value - t["value"] if value is not None else None
        # Upper-arm swing/twist is one wrapped orientation. Forearm roll is
        # instead a SUM over two joints: don't collapse a distributed 360 deg
        # twist to zero and silently lose the deformation-relevant turn.
        circular = t["metric"] == "upperarm_roll_deg"
        if circular and error is not None:
            error = (error + 180) % 360 - 180
        result.append({**t, "achieved": value, "error": error,
                       "error_kind": "circular_orientation" if circular else "linear_quantity",
                       "status": "UNMEASURED" if error is None else "REACHED" if abs(error) <= t["tolerance"] + 1e-6 else "NOT_REACHED"})
    return result


def measure(meta, targets=()):
    """Pure measurements. Call build_report to establish the saved-run binding.

    No inferred nominal targets, fit result or motion certificate. Even a set of
    REACHED targets proves only the declared quantities in these saved poses.
    """
    axes = _axes(meta)
    bind = meta.get("bind")
    poses = meta.get("poses")
    if not isinstance(bind, dict) or not bind or not isinstance(poses, list) or not poses:
        raise ValueError("expected PoseDump bind and nonempty poses")
    bp = {k: v["pos"] for k, v in bind.items()}
    br = {k: v["rot"] for k, v in bind.items() if "rot" in v}
    bindings = {s: _inputs(bp, br, s) for s in A.SIDES}
    bc = _vector(bp["Chest"], 3, "bind.Chest") if "Chest" in bp else None

    def row(name, pos, rot):
        current = {s: _inputs(pos, rot, s) for s in A.SIDES}
        chest = _vector(pos["Chest"], 3, "Chest") if "Chest" in pos else None
        return {"name": name, "upperarm_pivot_separation_mm": math.dist(current["Left"][0][1], current["Right"][0][1])*1000,
                "wrist_pivot_separation_mm": math.dist(current["Left"][0][3], current["Right"][0][3])*1000,
                "sides": {s: _side(bindings[s], current[s], s, axes, bc, chest) for s in A.SIDES}}

    rows, names = [], set()
    for p in poses:
        name = p.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("poses must have unique nonempty names")
        names.add(name)
        rows.append(row(name, p["bones"], p.get("rot") or {}))
    definitions = copy.deepcopy(A.DEFINITIONS)
    definitions["elbow_flexion_deg"].update(
        zero="meta.bind before the humanoid solve",
        quantity="elbow_flexion_abs_deg minus meta.bind's elbow_flexion_abs_deg",
        note="A bind-relative angle; not geometric flexion from straight")
    return {"schema": SCHEMA, "use": "DIAGNOSTIC_ONLY", "wearer_fit": "UNVERIFIED",
            "runtime_ik": "UNVERIFIED", "effective_tpose": "UNVERIFIED", "effective_ikpose": "UNVERIFIED",
            "relative_to": "meta.bind before the humanoid solve; poses.rest is measured separately",
            "target_status": "EXPLICIT_DIAGNOSTIC_TARGETS" if targets else "NOT_SPECIFIED",
            "definitions": {**definitions, **EXTRA_DEFINITIONS,
                            "upperarm_pivot_separation_mm": "distance between UpperArm pivots; not skin/acromion width",
                            "wrist_pivot_separation_mm": "distance between Hand pivots in this pose; not T-pose wingspan"},
            "axes": axes, "bind": row("bind", bp, br), "poses": rows, "targets": _checks(rows, targets),
            "unknowns": ["Effective SDK T-Pose/IK-Pose and fingertip span",
                         "Wearer dimensions, arms/height measurement mode and runtime scale",
                         "Controller-to-hand alignment and tracked reach",
                         "Visible deformation, original-renderer motion and automatic correctives",
                         "Current Unity configuration and compiled capture identity; FBX binding alone cannot establish these"]}


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_report(meta_path, run_path, fbx_path, candidate_id, targets=()):
    """Re-hash saved evidence on each invocation. This is not live-config proof."""
    meta_path, run_path, fbx_path = map(lambda p: Path(p).resolve(), (meta_path, run_path, fbx_path))
    raw, run_raw = meta_path.read_bytes(), run_path.read_bytes()
    meta_sha, run_sha, fbx_sha = hashlib.sha256(raw).hexdigest(), hashlib.sha256(run_raw).hexdigest(), _sha(fbx_path)
    run = json.loads(run_raw)
    binding, ident = run.get("binding") or {}, run.get("identity") or {}
    if (run.get("schema") != "af-unity-run-manifest/1" or run.get("method") != "PoseDump.Run"
            or run.get("status") != "COMPLETED" or type(run.get("exit_status")) is not int or run["exit_status"] != 0
            or not run.get("run_id") or binding.get("run_id") != run["run_id"]
            or binding.get("status") != "BOUND" or binding.get("problems")
            or ident.get("avatar_id") != candidate_id or ident.get("candidate_sha256") != fbx_sha
            or binding.get("candidate_sha256") != fbx_sha
            or any(run.get(k) != fbx_sha for k in ("candidate_sha256_before", "candidate_sha256_after"))
            or Path(run.get("candidate", "")).resolve() != fbx_path):
        raise ValueError("not a completed PoseDump run on this unchanged candidate")
    if not any(f.get("path") and Path(f["path"]).resolve() == meta_path and f.get("sha256") == meta_sha
               for f in binding.get("files", [])):
        raise ValueError("dump path/bytes do not match this run's bound output")
    report = measure(json.loads(raw), targets)
    if (_sha(fbx_path), _sha(meta_path), _sha(run_path)) != (fbx_sha, meta_sha, run_sha):
        raise ValueError("input changed while measuring")
    report["identity"] = {"status": "SAVED_RUN_FILES_MATCH", "candidate_id": candidate_id,
                          "run_id": run["run_id"], "fbx": {"path": str(fbx_path), "sha256": fbx_sha},
                          "dump": {"path": str(meta_path), "sha256": meta_sha},
                          "run": {"path": str(run_path), "sha256": run_sha}}
    report["measurement_sources"] = [{"path": str(Path(p).resolve()), "sha256": _sha(p)} for p in (__file__, A.__file__)]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--fbx", required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--targets", help="JSON list of explicit diagnostic targets; no defaults")
    parser.add_argument("--out", help="new diagnostic JSON path; existing files are never overwritten")
    args = parser.parse_args(argv)
    try:
        targets = json.loads(Path(args.targets).read_text(encoding="utf-8")) if args.targets else []
        if not isinstance(targets, list):
            raise ValueError("targets must be a list")
        report = build_report(args.dump, args.run, args.fbx, args.candidate_id, targets)
        content = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out:
            with Path(args.out).open("x", encoding="utf-8") as stream:
                stream.write(content)
        else:
            print(content, end="")
        return 0  # a report was produced; never an avatar PASS
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, "Arm diagnostic refused: " + str(exc) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
