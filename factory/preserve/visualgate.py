# factory/preserve/visualgate.py
"""evaluate_visual_regression (spec 7): buffers decide, RGB is evidence.

A refusal never returns a report. `VISUAL_REGRESSION_REFUSED` names the
first exceedance and lists every one in its evidence;
`GATE_UNCALIBRATED` is raised when the render noise lacks a buffer type
or a camera/region/measure has no threshold -- a missing bound is never
read as "no bound".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed
from factory.preserve import buffers as B
from factory.preserve.refusals import refuse

CLEAR = "VISUAL_REGRESSION_CLEAR"
SCHEMA = "af-preserve-visual-regression-report/1"


@dataclass(frozen=True, slots=True)
class VisualRegressionReport:
    source_sha256: str
    candidate_sha256: str
    camera_digest: str
    render_digest: str
    noise: dict
    per_camera: dict
    per_region: dict
    rgb_evidence: tuple
    verdict: str
    digest: str
    fidelity_digest: str | None = None


def _body(source_sha256, candidate_sha256, camera_digest, render_digest, noise, per_camera,
          per_region, rgb_paths, fidelity_digest, verdict) -> dict:
    return {"schema": SCHEMA, "source_sha256": source_sha256, "candidate_sha256": candidate_sha256,
            "camera_digest": camera_digest, "render_digest": render_digest, "noise": dict(noise),
            "per_camera": per_camera, "per_region": per_region, "rgb_evidence": list(rgb_paths),
            "fidelity_digest": fidelity_digest, "verdict": verdict}


def report_document(report: VisualRegressionReport) -> dict:
    """The sealed JSON body a receipt row's `evidence_sha256` names
    (`review._require_visual_clear` reads it back); its digest IS
    `report.digest`."""
    body = sealed.seal(_body(report.source_sha256, report.candidate_sha256, report.camera_digest,
                             report.render_digest, report.noise, report.per_camera, report.per_region,
                             report.rgb_evidence, report.fidelity_digest, report.verdict))
    if body["digest"] != report.digest:
        raise ValueError("the report's digest does not reproduce from its fields")
    return body


def _region_values(row: dict, region_id: str, region_index: dict) -> dict:
    """The measured values a threshold at `region_id` is judged against:
    the sub-region's own row through the correspondence buffer when the
    buffers carry one, else the whole-camera row."""
    per = row.get("per_region") or {}
    k = region_index.get(region_id)
    if k is not None and str(k) in per:
        local = dict(per[str(k)])
        local.setdefault("iou", row["iou"])          # silhouette is a whole-frame quantity
        return local
    return row


def evaluate_visual_regression(*, source_buffers: dict, candidate_buffers: dict, source_sha256: str,
                               candidate_sha256: str, camera_digest: str, render_digest: str,
                               noise: dict, fidelity, subregions, candidate_origin_face,
                               rgb_paths: tuple, thresholds: dict) -> VisualRegressionReport:
    for key in B.NOISE_KEYS:
        if key not in noise:
            refuse("GATE_UNCALIBRATED", f"render noise lacks {key!r}; run the no-op renders first",
                   missing=key)
    regions_a = None
    region_index: dict = {}
    if subregions is not None and candidate_origin_face is not None:
        from factory.preserve import subregions as SR
        regions_a = SR.region_of_candidate_faces(subregions, np.asarray(candidate_origin_face))
        region_index = {r.region_id: k for k, r in enumerate(subregions.regions)}
    per_camera = B.compare(source_buffers, candidate_buffers, noise=noise, regions_a=regions_a)
    exceedances = []
    per_region: dict = {}
    for cam, row in per_camera.items():
        cam_thr = thresholds.get(cam)
        if not cam_thr:
            refuse("GATE_UNCALIBRATED", f"no buffer thresholds for camera {cam!r}", camera=cam)
        for region_id, thr in cam_thr.items():
            values = _region_values(row, region_id, region_index)
            checks = [("depth_p95_m", values["depth_p95_m"], "le"), ("iou", values["iou"], "ge")]
            if "normal_p95_deg" in values:
                checks.append(("normal_p95_deg", values["normal_p95_deg"], "le"))
            for key, value, bound in checks:
                limit = thr.get(key)
                if limit is None:
                    refuse("GATE_UNCALIBRATED", f"no {key} threshold for {cam}/{region_id}",
                           camera=cam, region_id=region_id, key=key)
                ok = value <= limit if bound == "le" else value >= limit
                per_region.setdefault(cam, {}).setdefault(region_id, {})[key] = {
                    "value": float(value), "limit": float(limit), "pass": bool(ok)}
                if not ok:
                    exceedances.append({"camera": cam, "region_id": region_id, "key": key,
                                        "value": float(value), "limit": float(limit)})
    if exceedances:
        refuse("VISUAL_REGRESSION_REFUSED",
               f"{len(exceedances)} buffer exceedance(s), first at {exceedances[0]['camera']}/"
               f"{exceedances[0]['region_id']} {exceedances[0]['key']}",
               exceedances=exceedances, per_camera=per_camera)
    fidelity_digest = getattr(fidelity, "digest", None)
    body = _body(source_sha256, candidate_sha256, camera_digest, render_digest, noise, per_camera,
                 per_region, rgb_paths, fidelity_digest, CLEAR)
    return VisualRegressionReport(source_sha256, candidate_sha256, camera_digest, render_digest,
                                  dict(noise), per_camera, per_region, tuple(rgb_paths), CLEAR,
                                  sealed.digest_of(body), fidelity_digest)
