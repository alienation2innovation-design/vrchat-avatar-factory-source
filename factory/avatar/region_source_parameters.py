"""Region-generic source-bound parameter loading.

The torso contract is the first registered instance.  Its bytes remain equal
to the original torso parameter file while callers move to a region key.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.avatar import torso_source_parameters as torso


class RegionSourceParameterRefused(RuntimeError):
    pass


REGION_PATHS = {
    ("lord-z", "torso-back-pelvis"):
        Path("contracts/source/lord-z/regions/torso-back-pelvis.json"),
    **{("lord-z", region): Path(f"contracts/source/lord-z/regions/{region}.json")
       for region in ("neck-shoulders", "head", "arms", "hands", "legs",
                      "feet", "tail", "garments")},
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def path_for(product: str, region: str) -> Path:
    try:
        return REGION_PATHS[(str(product), str(region))]
    except KeyError as exc:
        raise RegionSourceParameterRefused(
            f"no parameter set for {product}/{region}") from exc


def load(*, repo_root, product: str, region: str, authority: dict) -> dict:
    path = Path(repo_root) / path_for(product, region)
    try:
        document = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegionSourceParameterRefused(
            f"region source parameters are unreadable: {exc}") from exc
    source = str(authority.get("glb_sha256") or "")
    problems = torso.binding_problems(document, source)
    if problems:
        raise RegionSourceParameterRefused("; ".join(problems))
    try:
        torso.require_stretch_reference(document, source)
    except torso.SourceParameterRefused as exc:
        raise RegionSourceParameterRefused(str(exc)) from exc
    return document | {
        "path": str(path), "sha256": _sha256(path),
        "product": str(product), "region": str(region),
    }


iter_measured_parameters = torso.iter_measured_parameters
value = torso.value
plan_spatial_kwargs = torso.plan_spatial_kwargs
require_stretch_reference = torso.require_stretch_reference
candidate_binding_problems = torso.candidate_binding_problems
build_source_rest_reference = torso.build_source_rest_reference
measure_source_rest_stretch = torso.measure_source_rest_stretch
