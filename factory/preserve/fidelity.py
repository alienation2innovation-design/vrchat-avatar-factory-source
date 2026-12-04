# factory/preserve/fidelity.py
"""evaluate_local_fidelity (spec 6, API 9): provenance first, then every
measure on every sub-region against per-source thresholds."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed
from factory.preserve import calibration as CAL, correspondence as C, instruments
from factory.preserve.refusals import refuse
from factory.preserve.subregions import SubRegionSet

MEASURE_ORDER = ("distance", "normals", "curvature", "ridges", "silhouette", "landmarks",
                 "boundary", "hits", "ownership", "protected")


@dataclass(frozen=True, slots=True)
class FidelityReport:
    source_sha256: str
    candidate_sha256: str
    classification_digest: str
    correspondence_digest: str
    calibration_digest: str
    rows: tuple
    failing: tuple
    not_applicable: tuple
    digest: str


def _passes(bound: str, value: float, threshold: float) -> bool:
    return value <= threshold if bound == "le" else value >= threshold


def evaluate_local_fidelity(source, candidate, *, source_sha256: str, candidate_sha256: str,
                            candidate_face_class, preserved_index_map, projected_vertices,
                            history: C.History, classification_digest: str,
                            subregions: SubRegionSet, feature: dict, cameras,
                            contracts: CAL.GateContracts, samples: int = 20000, seed: int = 0
                            ) -> FidelityReport:
    # the provenance gate runs FIRST: a candidate without correspondence is
    # refused before any distance is measured (spec 6.1)
    corr = C.correspond_protected(source_sha256, candidate_sha256, candidate_face_class,
                                  preserved_index_map, projected_vertices, history)
    if contracts.source_sha256 != source_sha256:
        refuse("GATE_UNCALIBRATED", "the gate contracts are for another source",
               contracts_source=contracts.source_sha256)
    keyed = {(t.measure, t.key, t.region_id): t for t in contracts.thresholds}
    rows, failing, not_applicable = [], [], []
    for name in MEASURE_ORDER:
        fn = instruments.MEASURES[name]
        for region in subregions.regions:
            ctx = instruments.MeasureContext(samples, seed, dict(feature), tuple(cameras))
            result = fn(source, candidate, region, ctx)
            keys = [k for (m, k, r) in keyed if m == name and r == region.region_id]
            if not result.applicable:
                # a measure with nothing to measure here is recorded, never passed
                not_applicable.append({"measure": name, "key": ",".join(keys) or name,
                                       "region_id": region.region_id, "why": result.scope.get("why")})
                continue
            if not keys:
                # the candidate produced a number the source's calibration never bounded
                refuse("GATE_UNCALIBRATED", f"measure {name!r} is applicable in "
                       f"{region.region_id!r} but has no threshold for this source",
                       measure=name, region_id=region.region_id)
            for k in keys:
                t = keyed[(name, k, region.region_id)]
                value = result.values.get(k)
                if value is None:
                    refuse("GATE_UNCALIBRATED", f"{name}.{k} was not produced for {region.region_id}",
                           measure=name, key=k, region_id=region.region_id)
                ok = _passes(t.bound, float(value), t.value)
                row = {"measure": name, "key": k, "region_id": region.region_id,
                       "value": float(value), "bound": t.bound, "threshold": t.value,
                       "floor": t.floor, "pass": bool(ok)}
                rows.append(row)
                if not ok:
                    failing.append(row)
    body = {"schema": "af-preserve-fidelity-report/1", "source_sha256": source_sha256,
            "candidate_sha256": candidate_sha256, "classification_digest": classification_digest,
            "correspondence_digest": corr.digest, "calibration_digest": contracts.calibration_digest,
            "rows": rows, "failing": failing, "not_applicable": not_applicable}
    report = FidelityReport(source_sha256, candidate_sha256, classification_digest, corr.digest,
                            contracts.calibration_digest, tuple(rows), tuple(failing),
                            tuple(not_applicable), sealed.digest_of(body))
    if failing:
        # no roll-up (spec 6.5): the refusal names every failing sub-region and measure
        refuse("FIDELITY_REFUSED", f"{len(failing)} gate row(s) failed in "
               f"{sorted({r['region_id'] for r in failing})}", failing=failing,
               report_digest=report.digest)
    return report
