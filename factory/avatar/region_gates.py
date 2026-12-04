"""Region-generic gate dispatch backed by one frozen limits contract.

The torso implementation remains the governing first instance.  This adapter
deliberately delegates its problem wording and ordering so lifting the limits
cannot change a verdict or its evidence packet.
"""
from __future__ import annotations

import json
from pathlib import Path


CONTRACT = "contracts/workflow/avatar-region-limits.json"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_limits(repo_root: Path | str | None = None) -> dict:
    root = Path(repo_root) if repo_root is not None else _repo_root()
    data = json.loads((root / CONTRACT).read_text("utf-8"))
    if data.get("schema_version") != "avatar-region-limits/1":
        raise RuntimeError("unsupported or missing avatar region limits schema")
    shared = dict(data.get("shared") or {})
    for key in ("tri_alloc", "relief_rms_ratio"):
        if key in shared:
            shared[key] = tuple(shared[key])
    return {"shared": shared, "regions": data.get("regions") or {}}


LIMITS = load_limits()["shared"]


def interfaces(region: str, repo_root: Path | str | None = None) -> tuple[str, ...]:
    row = load_limits(repo_root)["regions"].get(region)
    if row is None:
        raise KeyError(f"unknown region gate profile: {region}")
    return tuple(row.get("interfaces") or ())


def problems(region: str, metrics: dict, repo_root: Path | str | None = None) -> list[str]:
    """Return the region gate problems; unknown profiles fail closed."""
    profile = load_limits(repo_root)
    if region not in profile["regions"]:
        raise KeyError(f"unknown region gate profile: {region}")
    if region == "torso-back-pelvis":
        from factory.avatar import c5_compat
        return c5_compat.torso_problems(metrics, limits=profile["shared"], bake_gates=False)
    if region == "neck-shoulders":
        from factory.avatar import neck_region
        return neck_region.neck_problems(metrics, profile["shared"], feature_rows=True, join_offset=False)
    row = profile["regions"][region]
    ex = row.get("extras") or {}
    if "pinned" in ex:                                    # a Part B region: the one gate evaluator, parameterised by the region's declared rings
        from factory.avatar import neck_region
        return neck_region.neck_problems(metrics, profile["shared"], declared=row["interfaces"], pinned=ex["pinned"], expected_components=ex.get("components", 1), feature_rows=True, join_offset=False)
    raise KeyError(f"region gate implementation is not registered: {region}")


def relief_problems(region: str, relief: dict, repo_root: Path | str | None = None) -> list[str]:
    profile = load_limits(repo_root)
    if region != "torso-back-pelvis" or region not in profile["regions"]:
        raise KeyError(f"unknown region relief profile: {region}")
    from factory.avatar import c5_compat
    return c5_compat.relief_problems(relief, limits=profile["shared"])
