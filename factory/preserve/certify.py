# factory/preserve/certify.py
"""Certify the preserve instruments against the synthetic fixtures."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from factory.motion import instrument
from factory.preserve import cameras, formats, instruments, subregions
from factory.preserve.refusals import refuse

FIX = Path("tests") / "fixtures" / "preserve" / "synthetic"
KEY = {"distance": "src_to_cand_p95_mm", "normals": "p95_deg", "curvature": "survival_ratio",
       "ridges": "survival_fraction", "silhouette": "min_iou", "landmarks": "max_mm",
       "boundary": "max_mm", "hits": "hit_fraction", "ownership": "shells", "protected": "max_mm"}
DEPTHS = (0.005, 0.01, 0.025)
#: The sub-region each measure is certified in. `distance` is certified in the
#: sub-region that CONTAINS its perturbation: a p95 over the whole sheet is
#: blind to a loss covering 4.5% of it (the `global_distance_hides_local_loss`
#: class the fixture exists to show), which is a property of the region, not
#: of the instrument. Every other measure reads the whole sheet.
BUMP_A_BOX = {"kind": "box", "min": [0.16, 0.18, -1], "max": [0.40, 0.42, 1]}
ALL_BOX = {"kind": "box", "min": [-1, -1, -1], "max": [2, 2, 2]}
REGION = {"distance": ("bump_a", "left", BUMP_A_BOX)}
#: `ridges` cannot be perturbed by a smoothing pass COUNT: one umbrella pass
#: already removes every crease (survival 0.0 at 1, 3, 8 and 20 passes), so the
#: series is the fully smoothed surface applied over a FRACTION of the ridge's
#: x-extent, which removes that fraction of the declared ridge edges.
RIDGE_FRACTIONS = (0.25, 0.5, 1.0)
#: `hits` has no geometric perturbation (a hit mask is bake output): its
#: sensitivity series and discrimination inputs are synthetic hit masks whose
#: fractions are the inputs, each MEASURED through `measure_hits`.
HIT_SERIES = ((0.2, 0.94), (0.4, 0.88), (1.0, 0.70))
HIT_INPUTS = {"identity": 1.0, "smoothed_20": 0.85, "local_loss_bump_a": 0.70}


def _load(repo_root: Path, name: str):
    return formats.read_package(Path(repo_root) / FIX / name)


def _region(V, F, measure: str = ""):
    rid, side, rule = REGION.get(measure, ("all", "centre", ALL_BOX))
    decl = {"schema": subregions.SUBREGIONS_SCHEMA, "source_sha256": "synthetic-source-" + "0" * 48,
            "regions": [{"id": rid, "side": side, "rule": rule}]}
    return subregions.resolve(decl, V, F).regions[0]


def _ctx(hit_fraction: float | None = None):
    from tests.fixtures.preserve.synthetic import gen
    V, F, fc, feats = gen.featured_sheet()
    feature = {"ridge_edges": feats["ridge_edges"], "ridge_dihedral_deg": 20.0,
               "feature_tolerance_m": 0.02, "landmarks": feats["landmarks"],
               "class_boundary": feats["class_boundary"], "candidate_owner_face": fc,
               "source_owner": fc, "protected_before": V,
               "protected_indices": np.arange(0, len(V), 7)}
    if hit_fraction is not None:
        n = 4096
        feature["hit_mask"] = np.arange(n) < int(hit_fraction * n)
        feature["texel_region"] = np.zeros(n, dtype=np.int64); feature["region_index"] = 0
    cams = cameras.camera_set([{"name": "front", "right": [1, 0, 0], "up": [0, 0, 1], "size_px": 256}])
    return instruments.MeasureContext(2000, 0, feature, cams)


def _value(measure: str, Vc, Fc, origin, hit_fraction=None) -> float:
    from tests.fixtures.preserve.synthetic import gen
    V, F, fc, feats = gen.featured_sheet()
    src = instruments.Surface(V, F, None)
    cand = instruments.Surface(Vc, Fc, origin)
    r = instruments.MEASURES[measure](src, cand, _region(V, F, measure), _ctx(hit_fraction))
    if not r.applicable:
        return float("nan")
    return float(r.values[KEY[measure]])


def _perturbations(measure: str):
    """Per-measure perturbation series: (label, fraction, builder)."""
    from tests.fixtures.preserve.synthetic import gen
    V, F, fc, feats = gen.featured_sheet()
    ident = np.arange(len(F))
    chain = feats["class_boundary"]

    def loss(d):
        return gen.local_loss(V, F, feats["landmarks"]["bump_a"], 0.12, d), F, ident

    def smooth(p):
        return gen.smoothed(V, F, p), F, ident

    def shift(d):
        Vb = V.copy(); Vb[chain, 0] += d
        return Vb, F, ident

    def ridge_smooth(frac):
        cut = gen.RIDGE_X0 + frac * (gen.RIDGE_X1 - gen.RIDGE_X0)
        return np.where((V[:, 0] < cut)[:, None], smooth(20)[0], V), F, ident
    if measure == "ridges":
        series = [(f"ridge_smoothed_{int(f * 100)}pct", f, ridge_smooth(f)) for f in RIDGE_FRACTIONS]
        disc = {"identity": (V, F, ident), "ridge_smoothed_50pct": ridge_smooth(0.5),
                "smoothed_20": smooth(20)}
    elif measure == "boundary":
        series = [("shift_2mm", 0.2, shift(0.002)), ("shift_5mm", 0.5, shift(0.005)),
                  ("shift_10mm", 1.0, shift(0.010))]
        disc = {"identity": (V, F, ident), "smoothed_20": smooth(20), "shift_10mm": shift(0.010)}
    elif measure == "ownership":
        Vd, Fd = gen.decimated_no_projection(V, F, 0.3)
        two = np.vstack([V, V + [0, 0, 1.0]]); Ftwo = np.vstack([F, F + len(V)])
        series = [("holed", 0.5, (Vd, Fd, np.zeros(len(Fd), dtype=np.int64))),
                  ("two_shells", 1.0, (two, Ftwo, np.concatenate([ident, ident])))]
        disc = {"identity": (V, F, ident), "holed": series[0][2], "two_shells": series[1][2]}
    else:
        series = [(f"loss_{int(d * 1000)}mm", d / DEPTHS[-1], loss(d)) for d in DEPTHS]
        disc = {"identity": (V, F, ident), "smoothed_20": smooth(20), "local_loss_bump_a": loss(DEPTHS[-1])}
    return (V, F, ident), series, disc


def observe(measure: str, repo_root: Path) -> dict:
    ident, series, disc = _perturbations(measure)
    if measure == "hits":
        baseline = _value(measure, *ident, 1.0)
        points = [{"fraction": frac, "value": _value(measure, *ident, mask)}
                  for frac, mask in HIT_SERIES]
        outputs = {label: _value(measure, *ident, mask) for label, mask in HIT_INPUTS.items()}
    else:
        baseline = _value(measure, *ident)
        points = [{"fraction": frac, "value": _value(measure, *arrays)}
                  for label, frac, arrays in series]
        outputs = {label: _value(measure, *arrays) for label, arrays in disc.items()}
    return {f"preserve.{measure}.positive": {"measured": [{"label": "identity", "measured": baseline}]},
            f"preserve.{measure}.sensitivity": {"baseline": baseline, "points": points},
            f"preserve.{measure}.discrimination": {"outputs": outputs}}


def certify_all(repo_root: Path, *, write_root: Path | None = None, only=None) -> dict:
    repo_root = Path(repo_root)
    out = {}
    for name in (only or tuple(instruments.MEASURES)):
        contract = instrument.load_contract(f"preserve.{name}", repo_root)
        cert = instrument.evaluate(contract, observe(name, repo_root), repo_root)
        instrument.write(write_root or repo_root, cert)
        out[f"preserve.{name}"] = cert
        if cert.get("result") != instrument.CERTIFIED:
            refuse("GATE_UNCALIBRATED", f"preserve.{name} is {cert.get('result')}: "
                   f"{'; '.join(cert.get('refusals') or cert.get('undemonstrated_because') or [])}",
                   instrument=f"preserve.{name}")
    return out
