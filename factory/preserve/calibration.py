# factory/preserve/calibration.py
"""Per-source calibration (spec 6.4): repeatability floors, feature ceilings."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from factory.fidelity import sealed
from factory.motion import instrument
from factory.motion.contracts import ContractError
from factory.preserve import instruments, mesh
from factory.preserve.refusals import refuse
from factory.preserve.subregions import SubRegionSet

GATE_POLICY_SCHEMA = "af-preserve-gate-policy/1"
CALIBRATION_SCHEMA = "af-preserve-calibration/1"
GATE_CONTRACTS_SCHEMA = "af-preserve-gate-contracts/1"

#: The repository the committed instrument contracts are read from when the
#: caller names none: the tree this package was imported from.
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class CalibrationPackage:
    source_sha256: str
    subregions_digest: str
    repeatability: dict
    import_control: dict
    ladder_record: dict | None
    feature_maps: dict
    render_noise: dict | None
    digest: str


@dataclass(frozen=True, slots=True)
class GateThreshold:
    measure: str
    key: str
    region_id: str
    bound: str
    value: float
    floor: float
    ceiling: float | None
    derivation: str


@dataclass(frozen=True, slots=True)
class GateContracts:
    source_sha256: str
    calibration_digest: str
    thresholds: tuple
    digest: str


def _numeric(values: dict) -> dict:
    return {k: float(v) for k, v in values.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)}


def _run_all(source, candidate, srs, feature, cams, samples, seed):
    out = {}
    for name, fn in instruments.MEASURES.items():
        out[name] = {}
        for region in srs.regions:
            ctx = instruments.MeasureContext(samples, seed, dict(feature), cams)
            r = fn(source, candidate, region, ctx)
            out[name][region.region_id] = _numeric(r.values) if r.applicable else None
    return out


def _declared_keys(measure: str, repo_root: Path) -> list:
    """The fact keys the instrument's COMMITTED contract declares it produces."""
    try:
        contract = instrument.load_contract(f"preserve.{measure}", repo_root)
    except ContractError as exc:
        refuse("GATE_UNCALIBRATED", f"no usable instrument contract for preserve.{measure}: {exc}",
               measure=measure)
    prefix = f"{measure}."
    return [k[len(prefix):] for k in (contract.get("produces") or {}).get("fact_keys") or []
            if k.startswith(prefix)]


def _certified_resolution(measure: str, repo_root: Path) -> float:
    """The tolerance the instrument's COMMITTED positive control certifies it
    reads truth within. A two-seed difference on an identical surface sits at
    the floating-point floor (1e-18 mm) while the reading itself is 1e-13 mm,
    so a threshold floored only by seed repeatability refuses the identity;
    the certified resolution is the honest lower bound."""
    try:
        contract = instrument.load_contract(f"preserve.{measure}", repo_root)
    except ContractError as exc:
        refuse("GATE_UNCALIBRATED", f"no usable instrument contract for preserve.{measure}: {exc}",
               measure=measure)
    tolerances = [float(c["expect"]["tolerance"]) for c in contract.get("controls") or []
                  if c.get("kind") == "positive" and (c.get("expect") or {}).get("tolerance") is not None]
    if not tolerances:
        refuse("GATE_UNCALIBRATED", f"preserve.{measure} declares no positive tolerance", measure=measure)
    return max(tolerances)


def _package(source_sha256, subregions_digest, repeat, import_control, ladder, feature_maps, noise):
    body = {"schema": CALIBRATION_SCHEMA, "source_sha256": source_sha256,
            "subregions_digest": subregions_digest, "repeatability": repeat,
            "import_control": import_control, "ladder_record": ladder,
            "feature_maps": feature_maps, "render_noise": noise}
    return CalibrationPackage(source_sha256, subregions_digest, repeat, import_control, ladder,
                              feature_maps, noise, sealed.digest_of(body))


def calibrate_source(source, srs: SubRegionSet, feature: dict, cameras, *, samples: int,
                     certificate_digest: str, source_normals,
                     repo_root: Path | None = None) -> CalibrationPackage:
    repo_root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    ident = instruments.Surface(source.V, source.F, np.arange(len(source.F)))
    a = _run_all(source, ident, srs, feature, cameras, samples, 0)
    b = _run_all(source, ident, srs, feature, cameras, samples, 1)
    repeat = {}
    unmeasured: dict[str, list] = {r.region_id: [] for r in srs.regions}
    for name in a:
        repeat[name] = {}
        for rid in a[name]:
            if a[name][rid] is None:
                # nothing to read on the source in this region, so nothing can
                # vary between seeds: exactly 0.0 for every declared fact key,
                # and the feature map says the measure was unmeasured here
                repeat[name][rid] = {k: 0.0 for k in _declared_keys(name, repo_root)}
                unmeasured[rid].append(name)
                continue
            repeat[name][rid] = {k: abs(a[name][rid][k] - b[name][rid].get(k, a[name][rid][k]))
                                 for k in a[name][rid]}
    if source_normals is not None:
        n = mesh.face_normals(source.V, source.F)
        dots = np.clip(np.einsum("ij,ij->i", n, np.asarray(source_normals)), -1, 1)
        normal_err = float(np.degrees(np.arccos(dots)).max())
        normal_why = "max angle between mesh.face_normals of the certified import and the source's stored normals"
    else:
        normal_err = None
        normal_why = "the source carries no stored normals, so the recomputation error is not measured"
    import_control = {"positional_error_m": 0.0, "certificate_digest": certificate_digest,
                      "normal_recomputation_deg": normal_err, "normal_recomputation_why": normal_why,
                      "why": "identity.import_certificate passes only exact declared transforms"}
    feature_maps = {}
    for region in srs.regions:
        rv = np.unique(source.F[region.faces])
        lm = [n for n, p in (feature.get("landmarks") or {}).items()
              if a["landmarks"][region.region_id] and n in a["landmarks"][region.region_id]]
        feature_maps[region.region_id] = {
            "curvature_energy": (a["curvature"][region.region_id] or {}).get("source_energy"),
            "ridge_edges": int((a["ridges"][region.region_id] or {}).get("ridge_edges", 0)),
            "landmarks": lm, "silhouette_cameras": [c.name for c in cameras],
            "area_m2": float(region.area_m2), "vertices": int(rv.size),
            "unmeasured_on_source": sorted(unmeasured[region.region_id])}
    return _package(srs.source_sha256, srs.digest, repeat, import_control, None, feature_maps, None)


def with_ladder_record(cal: CalibrationPackage, record: dict) -> CalibrationPackage:
    return _package(cal.source_sha256, cal.subregions_digest, cal.repeatability, cal.import_control,
                    record, cal.feature_maps, cal.render_noise)


def with_render_noise(cal: CalibrationPackage, noise: dict) -> CalibrationPackage:
    return _package(cal.source_sha256, cal.subregions_digest, cal.repeatability, cal.import_control,
                    cal.ladder_record, cal.feature_maps, noise)


def derive_gate_contracts(cal: CalibrationPackage, policy: dict,
                          repo_root: Path | None = None) -> GateContracts:
    if policy.get("schema") != GATE_POLICY_SCHEMA:
        refuse("GATE_UNCALIBRATED", f"gate policy schema is {policy.get('schema')!r}")
    repo_root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    thresholds = []
    for dotted, rule in policy["rules"].items():
        measure, key = dotted.split(".", 1)
        resolution = _certified_resolution(measure, repo_root)
        for rid, rep in cal.repeatability.get(measure, {}).items():
            if rep is None or key not in rep:
                continue
            # the floor is the larger of what two seeds disagreed by and what
            # the certified instrument resolves; a threshold below either asks
            # more of the instrument than it demonstrated
            floor = max(float(rep[key]), resolution)
            ceiling = None
            if "exact" in rule:
                value = float(rule["exact"])
                if "repeatability_multiple" in rule:
                    k = float(rule["repeatability_multiple"])
                    value = value - k * floor if rule["bound"] == "ge" else value + k * floor
                derivation = f"exact {rule['exact']}" + (
                    f" +/- {rule['repeatability_multiple']}x repeatability({floor:.6g})"
                    if "repeatability_multiple" in rule else "")
            elif "repeatability_multiple" in rule:
                k = float(rule["repeatability_multiple"])
                value = max(k * floor, floor)
                derivation = f"{k}x repeatability({floor:.6g})"
            else:
                refuse("GATE_UNCALIBRATED", f"policy rule {dotted} declares no derivation")
            derivation += (f"; floor=max(seed repeatability {float(rep[key]):.6g}, "
                           f"certified resolution {resolution:.6g})")
            if measure == "ridges" and key == "survival_fraction":
                edges = cal.feature_maps.get(rid, {}).get("ridge_edges", 0)
                ceiling = 1.0
                derivation += f"; {edges} ridge edges in region (complete survival)"
            thresholds.append(GateThreshold(measure, key, rid, rule["bound"], float(value),
                                            floor, ceiling, derivation))
    body = {"schema": GATE_CONTRACTS_SCHEMA, "source_sha256": cal.source_sha256,
            "calibration_digest": cal.digest, "thresholds": [asdict(t) for t in thresholds]}
    return GateContracts(cal.source_sha256, cal.digest, tuple(thresholds), sealed.digest_of(body))


def lookup(contracts: GateContracts, measure: str, key: str, region_id: str) -> GateThreshold:
    for t in contracts.thresholds:
        if t.measure == measure and t.key == key and t.region_id == region_id:
            return t
    refuse("GATE_UNCALIBRATED", f"no threshold for {measure}.{key} in region {region_id!r}",
           measure=measure, key=key, region_id=region_id)


def write_package(cal: CalibrationPackage, contracts: GateContracts, out_dir: Path) -> str:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cal_doc = sealed.seal({"schema": CALIBRATION_SCHEMA,
                           **{k: v for k, v in asdict(cal).items() if k != "digest"}})
    gc_doc = sealed.seal({"schema": GATE_CONTRACTS_SCHEMA, "source_sha256": contracts.source_sha256,
                          "calibration_digest": contracts.calibration_digest,
                          "thresholds": [asdict(t) for t in contracts.thresholds]})
    (out_dir / "calibration.json").write_text(json.dumps(cal_doc, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8", newline="\n")
    (out_dir / "gate-contracts.json").write_text(json.dumps(gc_doc, indent=2, sort_keys=True) + "\n",
                                                 encoding="utf-8", newline="\n")
    return gc_doc["digest"]


def read_package(out_dir: Path):
    out_dir = Path(out_dir)
    cal_doc = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
    gc_doc = json.loads((out_dir / "gate-contracts.json").read_text(encoding="utf-8"))
    sealed.verify_digest(cal_doc); sealed.verify_digest(gc_doc)
    cal = CalibrationPackage(cal_doc["source_sha256"], cal_doc["subregions_digest"], cal_doc["repeatability"],
                             cal_doc["import_control"], cal_doc["ladder_record"], cal_doc["feature_maps"],
                             cal_doc["render_noise"], cal_doc["digest"])
    gc = GateContracts(gc_doc["source_sha256"], gc_doc["calibration_digest"],
                       tuple(GateThreshold(**t) for t in gc_doc["thresholds"]), gc_doc["digest"])
    return cal, gc
