"""Registration of a candidate to its source: FIT ON WHAT DID NOT MOVE.

2026-09-27, Lord Z `e98e90a6` vs the Meshy body: the registration probe's
default fitted its translation on the HEAD, the one region the face stages
had moved. The fit absorbed that move and shifted the whole body 6.7 mm, so
the arm -- which sat 0.7 mm from the source -- read 4-7 mm off and the old
"6-16 mm featureless tube" diagnosis looked confirmed. Fitted on the legs
or torso, two regions the process never touched, the offsets agree to
0.1 mm and the arm reads 0.68 / 1.55 mm (p50 / p99).

THE RULE. A registration is fitted on regions the process did not author,
and every region's residual is reported beside the offset so a reader can
see which regions the fit was allowed to explain. A fit whose chosen
region's residual is not the best of the report is REFUSED: it means the
fit region moved and the frame is wrong for everything else.

Pure numpy; no Blender, no avatar constants.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class RegistrationError(ValueError):
    pass


def translation_fit(source_points, candidate_points) -> np.ndarray:
    """Offset such that source ~= candidate + offset, least squares over
    CORRESPONDING points (same order). Translation only: a rotation or
    scale term would spend degrees of freedom on the very difference a
    registration is meant to expose."""
    S = np.asarray(source_points, dtype=np.float64)
    C = np.asarray(candidate_points, dtype=np.float64)
    if S.shape != C.shape or S.ndim != 2 or S.shape[1] != 3 or len(S) < 3:
        raise RegistrationError("need matching (n>=3, 3) point sets")
    return (S - C).mean(axis=0)


@dataclass(frozen=True)
class RegionResidual:
    region: str
    count: int
    p50: float
    p99: float
    max: float
    fitted_on: bool

    def to_json(self) -> dict:
        return {"region": self.region, "count": self.count,
                "p50": round(self.p50, 4), "p99": round(self.p99, 4),
                "max": round(self.max, 4), "fitted_on": self.fitted_on}


def per_region_residuals(source_points, candidate_points, regions, offset,
                         fit_region: str) -> list[RegionResidual]:
    """Distance of every candidate point (moved by `offset`) to its
    corresponding source point, summarised per region label."""
    S = np.asarray(source_points, dtype=np.float64)
    C = np.asarray(candidate_points, dtype=np.float64) + np.asarray(offset)
    regions = np.asarray(regions)
    d = np.linalg.norm(S - C, axis=1)
    out = []
    for name in sorted(set(regions.tolist())):
        m = regions == name
        v = d[m]
        out.append(RegionResidual(str(name), int(m.sum()), float(np.percentile(v, 50)),
                                  float(np.percentile(v, 99)), float(v.max()),
                                  str(name) == fit_region))
    return out


def register(source_points, candidate_points, regions, fit_region: str,
             tolerance: float = 0.0) -> dict:
    """Fit on one region, report every region, refuse a fit region that
    the report itself shows to have moved.

    `regions` labels each corresponding point pair. A translation fit
    always zeroes the residual of the region it was fitted on, so the fit
    region's own residual proves nothing. What exposes a moved fit region
    is CONSENSUS: every other region has its own best translation, and
    when their median disagrees with the fit region's offset by more than
    the regions' own internal scatter, it is the fit region that moved and
    the offset is wrong for the rest of the body -- the head-fit failure
    above, where legs, torso and arm all agreed with each other and not
    with the head.
    """
    S = np.asarray(source_points, dtype=np.float64)
    C = np.asarray(candidate_points, dtype=np.float64)
    regions = np.asarray(regions)
    m = regions == fit_region
    if m.sum() < 3:
        raise RegistrationError("fit region %r has %d points" % (fit_region, int(m.sum())))
    offset = translation_fit(S[m], C[m])
    rows = per_region_residuals(S, C, regions, offset, fit_region)
    # each region's own translation and its internal scatter about it
    own = {}
    for name in sorted(set(regions.tolist())):
        mm = regions == name
        o = translation_fit(S[mm], C[mm])
        scatter = float(np.percentile(np.linalg.norm((S[mm] - C[mm]) - o, axis=1), 50))
        own[str(name)] = {"offset": [float(x) for x in o], "internal_p50": round(scatter, 4)}
    others = [n for n in own if n != fit_region]
    refused = None
    consensus = None
    if others:
        consensus = np.median(np.array([own[n]["offset"] for n in others]), axis=0)
        # "agreement" is judged at the scatter of the LOOSEST region: a
        # region that is noisy about its own translation cannot be said to
        # disagree with another by less than that noise
        noise = max(v["internal_p50"] for v in own.values())
        gap = float(np.linalg.norm(np.asarray(offset) - consensus))
        if gap > 3.0 * noise + tolerance:
            refused = ("fit region %r sits %.3f from the consensus of %s (their scatter %.3f): "
                       "the fit region moved; fit on an unauthored region"
                       % (fit_region, gap, others, noise))
    return {"kind": "translation-only", "fit_region": fit_region,
            "offset": [float(x) for x in offset],
            "regions": [r.to_json() for r in rows],
            "agreement_threshold": (round(3.0 * max(v["internal_p50"] for v in own.values())
                                          + tolerance, 4)),
            "per_region_translation": own,
            "consensus_of_other_regions": ([float(x) for x in consensus]
                                           if consensus is not None else None),
            "refused": refused}
