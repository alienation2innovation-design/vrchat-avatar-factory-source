"""Region-generic Supervisor entry points and review contracts.

Only the torso implementation is registered while its byte-for-byte behavior is
being proven.  Other regions fail closed rather than silently selecting a
legacy builder.
"""
from __future__ import annotations

import json
from pathlib import Path


IMPLEMENTATIONS = {
    "torso-back-pelvis": "factory.supervisor.torso_job",
    "neck-shoulders": "factory.supervisor.neck_job",
    **{r: "factory.supervisor.segment_job" for r in ("upper-arms-elbows", "forearms-wrists", "thighs-knees", "lower-legs-ankles-feet", "tail", "head-face-ears")},
}


def implementation(region: str) -> str:
    try:
        return IMPLEMENTATIONS[region]
    except KeyError as exc:
        raise RuntimeError(f"no region job implementation is registered for {region}") from exc


def what_you_are_looking_at(region: str, *, missing: list[str] | tuple[str, ...],
                             authored_zones: list[str] | tuple[str, ...] = ()) -> dict:
    """Plain-language review legend required on every region queue item."""
    return {
        "region": region,
        "summary": f"This board shows only the {region} production region, not an assembled avatar.",
        "grey_or_undefined": "Grey or absent areas are outside this region or have no approved source surface; they are not missing pieces of this candidate.",
        "rows": {
            "source": "The approved, hash-bound source surface for this region.",
            "candidate_geometry": "The delivered candidate geometry under matched cameras and lighting.",
            "candidate_with_bake": "The same delivered candidate with its production detail bake applied.",
        },
        "red_silhouette": "Red marks geometry present on one side of the matched comparison and absent on the other; it is meaningful only where both rows define the same region.",
        "authored_zones": list(authored_zones),
        "deliberately_missing": list(missing),
    }


def shared_ring_problems(parameter_set: dict) -> list[str]:
    """Refuse a dependent region unless every imported neighbour ring is pinned."""
    problems: list[str] = []
    for name, ring in sorted((parameter_set.get("shared_rings") or {}).items()):
        if ring.get("status") != "FROZEN_PIN":
            problems.append(f"shared ring {name}: status {ring.get('status')!r}, need FROZEN_PIN")
        for field in ("owner_region", "owner_candidate_sha256", "vertices_sha256"):
            value = ring.get(field)
            if not isinstance(value, str) or not value.strip():
                problems.append(f"shared ring {name}: missing {field}")
        for field in ("owner_candidate_sha256", "vertices_sha256"):
            value = ring.get(field)
            if isinstance(value, str) and len(value) != 64:
                problems.append(f"shared ring {name}: {field} is not sha256")
    return problems


def require_shared_rings(parameter_set: dict) -> None:
    problems = shared_ring_problems(parameter_set)
    if problems:
        raise RuntimeError("dependent region writer refused: " + "; ".join(problems))


def dispatch(region: str, argv: list[str] | None = None) -> int:
    """Dispatch through the sole registered implementation."""
    module = __import__(implementation(region), fromlist=["main"])
    return int(module.main(argv) or 0)
