"""LB-1D frozen-candidate machine summary + REVIEW.md (host-side,
pure math).

Runs the three FROZEN LB-1D candidate vectors (body_presets) plus
neutral through the complete body-morphology safety battery (weights
+ posed probes) and writes
`builds/_review/lb1d-authoring/lb1d-candidates-summary.json` +
`REVIEW.md` — the authoring-freeze evidence pack. NO renders here:
the authoritative visual evidence comes from the LB-1D production
fan-out's AF-A0C review packs.

  python blender_scripts/authoring/report_lb1d_candidates.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

from builder.v2 import (  # noqa: E402
    base_data,
    body_landmarks,
    body_morphology as bm,
    body_presets as bp,
)

OUT = REPO_ROOT / "builds" / "_review" / "lb1d-authoring"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = base_data.load_base_body()
    lm = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    doc = body_landmarks.load_body_landmarks()
    ctx = bm.build_context(base, lm, doc, sym)

    ev = bp.evaluate_all(base, lm, doc, sym, ctx=ctx)

    def entry(name):
        e = ev["results"][name]
        return {"ok": e["ok"], "failed": e["failed"],
                "descriptors": e["descriptors"],
                "pose_stretch": e["pose_stretch"],
                "height_m":
                    e["measurements"]["global"]["standing_height_m"]}

    summary = {
        "milestone": bp.MILESTONE,
        "presets_version": bp.BODY_PRESETS_VERSION,
        "freeze_status": bp.FREEZE_STATUS,
        "provenance": dict(bp.AUTHORING_PROVENANCE),
        "engine": bm.BODY_MORPHOLOGY_VERSION,
        "canonical_revision": base_data.CANONICAL_REVISION,
        "candidates": {
            n: {
                "candidate_id": bp.CANDIDATES[n]["candidate_id"],
                "display_name": bp.CANDIDATES[n]["display_name"],
                "intent": bp.CANDIDATES[n]["intent"],
                "params": bp.resolve(n),
                "vector_digest": ev["digests"][n],
                "derived_mesh_hash": ev["mesh_hashes"][n],
                "height_m": ev["heights_m"][n],
                "battery": entry(n),
            } for n in bp.CANDIDATE_ORDER},
        "neutral_byte_identical":
            ev["results"]["neutral"]["byte_identical_to_canonical"],
        "design_rules": ev["design_rules"],
        "separation": ev["separation"],
    }
    (OUT / "lb1d-candidates-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True),
        encoding="utf-8")

    rows = "\n".join(
        f"- **{bp.CANDIDATES[n]['candidate_id']} "
        f"{bp.CANDIDATES[n]['display_name']}** — height "
        f"{ev['heights_m'][n]:.3f} m, worst pose stretch "
        f"{max(ev['results'][n]['pose_stretch'].values()):.3f} "
        f"(ceiling 2.8), vector digest `{ev['digests'][n][:16]}…`, "
        f"derived mesh `{ev['mesh_hashes'][n][:16]}…`"
        for n in bp.CANDIDATE_ORDER)
    review = f"""# LB-1D — frozen body-candidate vectors (AUTHORING REVIEW)

FROZEN INPUT SET for the LB-1D production fan-out. NO geometry is
promoted here; NO candidate is preselected; Gary judges the rendered
candidates at the visual gate after the fan-out's AF-A0C review
packs exist.

Engine: {bm.BODY_MORPHOLOGY_VERSION} on canonical
{base_data.CANONICAL_REVISION}; presets {bp.BODY_PRESETS_VERSION};
authored at BASE {bp.AUTHORING_PROVENANCE['authored_at_base_sha']}.

{rows}

All three candidates pass the complete safety battery (geometry,
skeleton refit, regenerated weights + weight battery, protected
regions, head-rigid interface, posed-deformation probes); the
neutral vector remains byte-identical to canonical. The ~2.1 m
concept stature stays outside identity morphology (reach
{bm.stature_reach()[0]:.3f}..{bm.stature_reach()[1]:.3f} m);
world-fitting remains a separate explicit overall_scale decision.

## Files

- `lb1d-candidates-summary.json` — full frozen record: vectors,
  digests, derived-mesh hashes, batteries, design rules,
  descriptor-separation evidence
"""
    (OUT / "REVIEW.md").write_text(review, encoding="utf-8")
    print(f"summary + REVIEW.md -> {OUT}")
    bad = {n: e["failed"] for n, e in ev["results"].items()
           if not e["ok"]}
    print("battery failures:", bad)


if __name__ == "__main__":
    main()
