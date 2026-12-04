"""Read a Unity runtime-surface dump and find the ways it can lie.

WHY A RUNTIME DUMP. Every Blender-side instrument measures what the
weights SAY the skin will do. The headset shows what the runtime DID.
Between them sit an export, an import, a skinning algorithm, helper
bones that must be driven, and blendshapes that must be triggered --
and CLAUDE.md records each of them failing while every local report
was green. This module reads a dump the Unity bridge writes of the
ACTUAL runtime skin and refuses on four things that cannot be seen from
Blender.

SCHEMA `af-runtime-surface-dump/1` (the reader validates this):

    {
      "schema": "af-runtime-surface-dump/1",
      "units": "mm",
      "tolerance": <max runtime-vs-control distance explained by
                    float/import noise, same unit>,
      "candidate": {"sha256": "<the exact candidate>"},
      "export":    {"sha256": "<the exported package>",
                    "candidate_sha256": "<what it was exported from>"},
      "runtime":   {"loaded_export_sha256": "<what Unity loaded>"},
      "drivers":   [{"blendshape": "<name>", "driven_by": ["<sweep>", ...]}],
      "poses": [{
        "sweep": "<name>",
        "vertex_ids": [int, ...],
        "positions_runtime": [[x, y, z], ...],
        "positions_control": [[x, y, z], ...],   # manual LBS from the
                                                 # same weights and bones
        "blendshape_weights": {"<name>": float},
        "helpers": [{"name": "<bone>", "rotation_deg_vs_rest": float,
                     "source_rotation_deg": float}],
        "active_mechanisms": ["<what the runtime says was on>", ...]
      }]
    }

DETECTORS (each is INVALID; INVALID is never PASS):

  HELPER_UNDRIVEN     -- the source bone rotated > HELPER_SOURCE_DEG but
                         the helper < HELPER_MIN_DEG: a twist/corrective
                         helper that exists and does nothing.
  BLENDSHAPE_INACTIVE -- a declared driver blendshape stays at 0 across
                         EVERY pose declared to drive it.
  RUNTIME_CONTROL_DISAGREEMENT
                      -- runtime skin differs from the manual LBS control
                         by more than `tolerance` at some vertex, and the
                         pose records NO active mechanism (no
                         blendshape weight > 0, no helper rotating, no
                         `active_mechanisms` entry) that could explain
                         it. With a mechanism recorded, the difference is
                         EXPECTED and reported, not refused: a dual
                         quaternion runtime differs from an LBS control
                         by design.
  EXPORT_MISMATCH     -- the hash chain candidate -> export -> loaded
                         breaks, or a link is missing. The recorded
                         failure: a package seven hours older than the
                         fix it was supposed to carry.

A dump with no poses is INVALID (`NO_POSES`): nothing was measured.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SCHEMA = "af-runtime-surface-dump/1"

#: A helper counts as driven when it has rotated at least this much...
HELPER_MIN_DEG = 1.0
#: ...in a pose where its source rotated at least this much.
HELPER_SOURCE_DEG = 5.0
#: A blendshape weight at or below this is "at zero".
BLENDSHAPE_ZERO = 1e-6

PASS = "PASS"
INVALID = "INVALID"

HELPER_UNDRIVEN = "HELPER_UNDRIVEN"
BLENDSHAPE_INACTIVE = "BLENDSHAPE_INACTIVE"
RUNTIME_CONTROL_DISAGREEMENT = "RUNTIME_CONTROL_DISAGREEMENT"
EXPORT_MISMATCH = "EXPORT_MISMATCH"
NO_POSES = "NO_POSES"


class DumpError(ValueError):
    """The dump is not a readable `af-runtime-surface-dump/1`."""


@dataclass(frozen=True)
class Finding:
    detector: str
    pose: str | None
    detail: dict

    def to_json(self) -> dict:
        return {"detector": self.detector, "pose": self.pose, "detail": self.detail}


@dataclass(frozen=True)
class RuntimeVerdict:
    status: str
    findings: tuple[Finding, ...]
    explained_disagreements: tuple[Finding, ...]
    poses_read: int
    max_disagreement_by_pose: dict = field(default_factory=dict)

    @property
    def invalid(self) -> bool:
        return self.status == INVALID

    def to_json(self) -> dict:
        return {"status": self.status,
                "findings": [f.to_json() for f in self.findings],
                "explained_disagreements": [f.to_json() for f in
                                            self.explained_disagreements],
                "poses_read": self.poses_read,
                "max_disagreement_by_pose": self.max_disagreement_by_pose,
                "rule": "any finding is INVALID; INVALID is never PASS"}


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------

def _require(d: dict, key: str, where: str):
    if key not in d:
        raise DumpError(f"{where}: missing {key!r}")
    return d[key]


def read_dump(doc: dict) -> dict:
    """Validate shape and types; return the dump with numpy arrays.

    Nothing is defaulted: a missing hash is a missing hash, and the
    EXPORT_MISMATCH detector reports it. A missing structural field is
    a `DumpError`, because a detector run over a half-read dump is a
    detector that did not run.
    """
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise DumpError(f"not a {SCHEMA} document")
    units = _require(doc, "units", "dump")
    tol = float(_require(doc, "tolerance", "dump"))
    if tol < 0:
        raise DumpError("tolerance must be non-negative")
    poses = []
    for i, p in enumerate(_require(doc, "poses", "dump")):
        where = f"poses[{i}]"
        sweep = _require(p, "sweep", where)
        ids = np.asarray(_require(p, "vertex_ids", where), dtype=np.int64)
        rt = np.asarray(_require(p, "positions_runtime", where), dtype=np.float64)
        ct = np.asarray(_require(p, "positions_control", where), dtype=np.float64)
        if rt.shape != (len(ids), 3) or ct.shape != (len(ids), 3):
            raise DumpError(f"{where}: runtime/control shapes {rt.shape}/"
                            f"{ct.shape} do not match {len(ids)} vertex ids")
        if not (np.isfinite(rt).all() and np.isfinite(ct).all()):
            raise DumpError(f"{where}: non-finite positions")
        helpers = []
        for h in p.get("helpers", []) or []:
            helpers.append({"name": _require(h, "name", where + ".helpers"),
                            "rotation_deg_vs_rest": float(_require(
                                h, "rotation_deg_vs_rest", where + ".helpers")),
                            "source_rotation_deg": float(_require(
                                h, "source_rotation_deg", where + ".helpers"))})
        weights = {str(k): float(v) for k, v in
                   (p.get("blendshape_weights", {}) or {}).items()}
        poses.append({"sweep": str(sweep), "vertex_ids": ids,
                      "positions_runtime": rt, "positions_control": ct,
                      "blendshape_weights": weights, "helpers": helpers,
                      "active_mechanisms": list(p.get("active_mechanisms", [])
                                                or [])})
    drivers = []
    for d in doc.get("drivers", []) or []:
        drivers.append({"blendshape": str(_require(d, "blendshape", "drivers")),
                        "driven_by": list(_require(d, "driven_by", "drivers"))})
    return {"units": units, "tolerance": tol, "poses": poses, "drivers": drivers,
            "candidate": dict(doc.get("candidate", {}) or {}),
            "export": dict(doc.get("export", {}) or {}),
            "runtime": dict(doc.get("runtime", {}) or {})}


# --------------------------------------------------------------------------
# detectors
# --------------------------------------------------------------------------

def detect_helper_undriven(dump: dict) -> list[Finding]:
    out = []
    for p in dump["poses"]:
        for h in p["helpers"]:
            if (h["source_rotation_deg"] > HELPER_SOURCE_DEG
                    and h["rotation_deg_vs_rest"] < HELPER_MIN_DEG):
                out.append(Finding(HELPER_UNDRIVEN, p["sweep"], dict(h)))
    return out


def detect_blendshape_inactive(dump: dict) -> list[Finding]:
    out = []
    by_sweep = {p["sweep"]: p for p in dump["poses"]}
    for d in dump["drivers"]:
        driving = [s for s in d["driven_by"] if s in by_sweep]
        if not driving:
            # No driving pose was recorded, so the shape was never
            # exercised: that is unmeasured, and unmeasured is a finding.
            out.append(Finding(BLENDSHAPE_INACTIVE, None,
                               {"blendshape": d["blendshape"],
                                "why": "none of its driving poses is in the dump",
                                "driven_by": d["driven_by"]}))
            continue
        weights = {s: by_sweep[s]["blendshape_weights"].get(d["blendshape"], 0.0)
                   for s in driving}
        if all(abs(w) <= BLENDSHAPE_ZERO for w in weights.values()):
            out.append(Finding(BLENDSHAPE_INACTIVE, None,
                               {"blendshape": d["blendshape"],
                                "weights_in_driving_poses": weights}))
    return out


def _mechanisms_active(p: dict) -> list[str]:
    on = list(p["active_mechanisms"])
    on += [f"blendshape:{k}" for k, v in p["blendshape_weights"].items()
           if abs(v) > BLENDSHAPE_ZERO]
    on += [f"helper:{h['name']}" for h in p["helpers"]
           if h["rotation_deg_vs_rest"] >= HELPER_MIN_DEG]
    return on


def detect_runtime_control_disagreement(dump: dict):
    """(findings, explained, max_by_pose)."""
    findings, explained, maxes = [], [], {}
    tol = dump["tolerance"]
    for p in dump["poses"]:
        dist = np.linalg.norm(p["positions_runtime"] - p["positions_control"],
                              axis=1)
        worst = float(dist.max()) if len(dist) else 0.0
        maxes[p["sweep"]] = worst
        if worst <= tol:
            continue
        i = int(np.argmax(dist))
        detail = {"max_distance": worst, "tolerance": tol,
                  "vertex_id": int(p["vertex_ids"][i]),
                  "vertices_over": int((dist > tol).sum())}
        on = _mechanisms_active(p)
        if on:
            detail["active_mechanisms"] = on
            explained.append(Finding(RUNTIME_CONTROL_DISAGREEMENT, p["sweep"],
                                     detail))
        else:
            detail["active_mechanisms"] = []
            findings.append(Finding(RUNTIME_CONTROL_DISAGREEMENT, p["sweep"],
                                    detail))
    return findings, explained, maxes


def detect_export_mismatch(dump: dict) -> list[Finding]:
    cand = dump["candidate"].get("sha256")
    exp = dump["export"].get("sha256")
    exp_from = dump["export"].get("candidate_sha256")
    loaded = dump["runtime"].get("loaded_export_sha256")
    chain = {"candidate": cand, "export": exp, "export_from": exp_from,
             "loaded": loaded}
    missing = [k for k, v in chain.items() if not v]
    if missing:
        return [Finding(EXPORT_MISMATCH, None,
                        {"missing_links": missing, "chain": chain})]
    broken = []
    if exp_from != cand:
        broken.append("export was made from a different candidate")
    if loaded != exp:
        broken.append("runtime loaded a different export")
    if broken:
        return [Finding(EXPORT_MISMATCH, None, {"broken": broken, "chain": chain})]
    return []


def verify(doc: dict) -> RuntimeVerdict:
    """Run every detector. Any finding -> INVALID. No poses -> INVALID."""
    dump = read_dump(doc)
    findings: list[Finding] = []
    if not dump["poses"]:
        findings.append(Finding(NO_POSES, None, {"why": "nothing was measured"}))
    findings += detect_export_mismatch(dump)
    findings += detect_helper_undriven(dump)
    findings += detect_blendshape_inactive(dump)
    dis, explained, maxes = detect_runtime_control_disagreement(dump)
    findings += dis
    status = INVALID if findings else PASS
    return RuntimeVerdict(status, tuple(findings), tuple(explained),
                          len(dump["poses"]), maxes)
