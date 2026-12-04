"""AF-RC1 first correction wave — the Beeruz convergence proof.

Runs ONE controlled wave against the LB-2R2 champion:

  1. measure the champion against the art-direction bands;
  2. turn every out-of-band target into a BOUNDED, region-owned
     correction proposal;
  3. build one CHALLENGER per proposal, each differing from the
     champion in exactly one region's own parameter file;
  4. measure every challenger the same way;
  5. apply champion/challenger logic — the targeted region must
     improve and no protected region may materially regress;
  6. record the whole wave in the immutable campaign ledger.

  python blender_scripts/authoring/rc1_correction_wave.py [--out <dir>]

WHAT THIS IS NOT

It is not a promotion, and it is not an approval. A challenger that
wins becomes the ENGINEERING champion — the best-measuring candidate —
and an engineering champion is still an unapproved head. Gary is the
visual gate. Nothing canonical is written: each challenger builds from
its own copy of the region files through `AF_RC1_FELINE_REGION_DIR`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _path in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from builder.v2 import feline_anatomy  # noqa: E402
from factory.rc1 import contracts as C  # noqa: E402
from factory.rc1 import corrections as X  # noqa: E402
from factory.rc1 import errormap as E  # noqa: E402
from factory.rc1 import ledger as L  # noqa: E402
from factory.rc1 import targets as T  # noqa: E402

DEFAULT_OUT = (REPO_ROOT / "builds" / "_review"
               / "reference-convergence" / "correction-wave-001")
CANONICAL = (REPO_ROOT / "blender_scripts" / "builder" / "v2" / "data"
             / "production_base")

#: Regions eligible for correction in this wave, per the mission.
ELIGIBLE = ("cranium", "eyes", "muzzle", "chin", "jaw", "ears")

#: Runs a build in a FRESH interpreter against a given region set and
#: prints the observed spec plus the geometry hash. A subprocess is
#: required, not stylistic: `feline_anatomy` reads its region files at
#: import time, so a candidate set can only be loaded by a process that
#: has not already imported the canonical one.
_PROBE = r"""
import sys, json, hashlib
sys.path.insert(0, %(scripts)r)
sys.path.insert(0, %(root)r)
from builder.v2 import beeruz_assembly as B, feline_head2 as H
from builder.v2 import feline_anatomy as fa
from factory.rc1 import targets as T
avatar = B.build_beeruz_avatar(head_module=H, with_weights=False)
payload = json.dumps({'verts': [[round(c, 9) for c in v]
                                for v in avatar['verts']],
                      'faces': [list(f) for f in avatar['faces']]},
                     sort_keys=True, separators=(',', ':'))
print(json.dumps({
    'observed': T.observe(avatar),
    'geometry_hash': hashlib.sha256(payload.encode()).hexdigest(),
    'region_dir': str(fa.REGION_DIR),
    'using_candidate_regions': fa.USING_CANDIDATE_REGIONS,
    'anatomy_checks_failed': sum(1 for c in fa.validate()
                                 if not c['ok']),
}))
"""


def probe(region_dir: Path | None) -> dict:
    env = dict(os.environ)
    if region_dir is not None:
        env[feline_anatomy.REGION_DIR_ENV] = str(region_dir)
    else:
        env.pop(feline_anatomy.REGION_DIR_ENV, None)
    script = _PROBE % {"scripts": str(REPO_ROOT / "blender_scripts"),
                       "root": str(REPO_ROOT)}
    result = subprocess.run([sys.executable, "-c", script],
                            cwd=REPO_ROOT, env=env,
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(
            f"probe failed for {region_dir}:\n{result.stderr[-3000:]}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def error_map_from(spec: dict, observed: dict, parent=None) -> dict:
    """A band verdict rendered into the error map's shape.

    The comparator's regional metrics need two rasterised candidates;
    the band verdicts are the world-space equivalent and are what this
    wave is judged on, because no reference-conditioned camera exists
    yet. The band error IS the region's error here, and that is stated
    rather than disguised.
    """
    verdicts = T.band_verdicts(spec, observed)
    regions: dict = {}
    for name, entry in verdicts["targets"].items():
        region = entry["region"]
        bucket = regions.setdefault(region, [])
        if entry.get("verdict") in ("WITHIN", "BELOW", "ABOVE"):
            bucket.append(entry)
    metrics = {"regions": {}}
    for region in C.REGION_ORDER:
        entries = regions.get(region.value, [])
        if not entries:
            metrics["regions"][region.value] = {
                "confidence": C.Confidence.UNKNOWN.value,
                "reason": "no measurable banded target in this region",
            }
            continue
        worst = max(entries, key=lambda e: e["band_error"])
        metrics["regions"][region.value] = {
            "confidence": C.Confidence.MEASURED.value,
            "boundary_mean_norm": sum(e["band_error"]
                                      for e in entries),
            "area_ratio": (1.0 if worst["verdict"] == "WITHIN"
                           else (1.0 + worst["band_error"]
                                 if worst["verdict"] == "ABOVE"
                                 else 1.0 - worst["band_error"])),
            "worst_target": worst.get("name", worst.get("region")),
            "targets": {e.get("name", i): e
                        for i, e in enumerate(entries)},
        }
    thresholds = dict(E.DEFAULT_THRESHOLDS)
    # a band error of zero is WITHIN; anything above is out of band, so
    # the fail threshold here is the band itself, not a pixel figure
    thresholds["fail_above"] = {
        "value": 0.0,
        "state": C.ThresholdState.EXPERIMENTAL.value,
        "evidence_needed": "the band IS the gate for world-space "
                           "targets; a non-zero band error means the "
                           "target is outside the authored range",
    }
    return E.build_error_map(metrics, thresholds, parent=parent), \
        verdicts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    if CANONICAL.resolve() == out or CANONICAL.resolve() in out.parents:
        raise SystemExit("refusing to write into canonical data")
    out.mkdir(parents=True, exist_ok=True)

    spec = T.build_target_spec()
    target_digest = T.target_digest(spec)

    champion = probe(None)
    champion_map, champion_verdicts = error_map_from(
        spec, champion["observed"])

    proposals, unaddressable = X.propose(champion_verdicts,
                                         regions=ELIGIBLE)
    wave = {
        "schema_version": X.CORRECTIONS_VERSION,
        "champion": {
            "geometry_hash": champion["geometry_hash"],
            "region_dir": champion["region_dir"],
            "outside_band": champion_verdicts["outside_band"],
            "total_band_error": sum(
                e.get("band_error", 0.0)
                for e in champion_verdicts["targets"].values()),
        },
        "target_digest": target_digest,
        "eligible_regions": list(ELIGIBLE),
        "proposals": [],
        "unaddressable": unaddressable,
        "challengers": {},
    }

    challenger_maps = {}
    for proposal in proposals:
        planned = X.plan(proposal)
        wave["proposals"].append(planned)
        name = X.challenger_id(planned)
        region_set = out / "challengers" / name / "regions"
        applied = X.apply_correction(
            feline_anatomy.CANONICAL_REGION_DIR, region_set, planned)
        result = probe(region_set)
        if result["anatomy_checks_failed"]:
            wave["challengers"][name] = {
                "correction": applied,
                "rejected": True,
                "reason": (f"the corrected region set fails "
                           f"{result['anatomy_checks_failed']} of the "
                           f"anatomy contract's own self-checks; a "
                           f"correction may not break the contract it "
                           f"is trying to satisfy"),
            }
            continue
        challenger_map, challenger_verdicts = error_map_from(
            spec, result["observed"], parent=champion_map)
        challenger_maps[planned["region"]] = challenger_map
        wave["challengers"][name] = {
            "correction": applied,
            "geometry_hash": result["geometry_hash"],
            "using_candidate_regions":
                result["using_candidate_regions"],
            "geometry_actually_changed":
                result["geometry_hash"] != champion["geometry_hash"],
            "outside_band": challenger_verdicts["outside_band"],
            "total_band_error": sum(
                e.get("band_error", 0.0)
                for e in challenger_verdicts["targets"].values()),
            "target_before": champion_verdicts["targets"][
                planned["target"]],
            "target_after": challenger_verdicts["targets"][
                planned["target"]],
        }

    ranked = (E.rank_challengers(champion_map, challenger_maps)
              if challenger_maps else None)
    wave["ranking"] = ranked
    if ranked:
        for name, entry in wave["challengers"].items():
            region = entry.get("correction", {}).get("region")
            decision = ranked["decisions"].get(region)
            if decision:
                entry["decision"] = decision

    # ---- the combined challenger --------------------------------
    # Accepted challengers that touch DIFFERENT region files may be
    # combined. The result is a new candidate and is measured again:
    # independent improvements are not assumed to compose.
    accepted_plans = [
        planned for planned in wave["proposals"]
        if ranked and planned["region"] in ranked["accepted"]
        and wave["challengers"].get(X.challenger_id(planned), {})
        .get("decision", {}).get("accepted")]
    if len(accepted_plans) >= 2:
        combined_set = out / "challengers" / "combined" / "regions"
        combined = X.combine(feline_anatomy.CANONICAL_REGION_DIR,
                             combined_set, accepted_plans)
        result = probe(combined_set)
        combined_map, combined_verdicts = error_map_from(
            spec, result["observed"], parent=champion_map)
        regressions = E.detect_regressions(combined_map, champion_map)
        champion_total = wave["champion"]["total_band_error"]
        combined_total = sum(
            e.get("band_error", 0.0)
            for e in combined_verdicts["targets"].values())
        singles = {
            X.challenger_id(p): wave["challengers"][
                X.challenger_id(p)]["total_band_error"]
            for p in accepted_plans}
        best_single = min(singles.values()) if singles else None
        wave["combined_challenger"] = {
            "correction": combined,
            "geometry_hash": result["geometry_hash"],
            "anatomy_checks_failed": result["anatomy_checks_failed"],
            "outside_band": combined_verdicts["outside_band"],
            "total_band_error": combined_total,
            "champion_total_band_error": champion_total,
            "best_single_challenger_band_error": best_single,
            "single_challenger_band_errors": singles,
            "regressions": regressions,
            "improves_on_champion": combined_total < champion_total,
            "improves_on_every_single": (
                best_single is not None
                and combined_total < best_single),
            "composed_as_expected": not regressions,
            "note": "measured independently, not inferred from the "
                    "single-region results",
        }

    wave["engineering_champion"] = (
        "unchanged — no challenger was accepted"
        if not ranked or not ranked["accepted"]
        else f"challenger(s) {ranked['accepted']} improved their "
             f"region without breaking a protected one")
    if wave.get("combined_challenger", {}).get(
            "improves_on_every_single"):
        wave["engineering_champion"] = (
            "the COMBINED challenger measures best; it is the "
            "engineering champion, which is not an approval")
    wave["authority"] = (
        "An accepted challenger becomes the ENGINEERING champion — the "
        "best-MEASURING candidate. That is not an approval and not a "
        "promotion. feline-head-2.0.0 and every candidate here remain "
        "unapproved; Gary is the visual gate.")

    (out / "wave.json").write_text(
        json.dumps(wave, indent=2, sort_keys=True), encoding="utf-8")

    # Immutable record. The dry-run campaign is CLOSED
    # (HUMAN_REVIEW_REQUIRED) and correctly refuses further
    # iterations, so a correction wave is its own campaign — which is
    # also the honest description: the dry run proved the instrument,
    # this wave uses it.
    campaign_root = out.parent / "campaign"
    name = "beeruz-head-rc1-wave-001"
    rights = {"mode": C.RightsMode.OWNED_ORIGINAL.value,
              "exact_reproduction": False,
              "originality_constraint":
                  "protected-character similarity review REQUIRED; a "
                  "high similarity score may never override it"}
    if not (campaign_root / name / "campaign.json").exists():
        L.open_campaign(
            campaign_root, name, target_digest=target_digest,
            rights=rights,
            note="AF-RC1 first correction wave. Candidate-only: an "
                 "accepted challenger is the ENGINEERING champion, "
                 "which is not an approval and not a promotion.")
    if not L.is_stopped(campaign_root / name):
        L.append_iteration(campaign_root / name, {
            "parent_candidate_sha": champion["geometry_hash"],
            "target_digest": target_digest,
            "camera_digest": None,
            "geometry_hash": champion["geometry_hash"],
            "parameter_changes": {
                k: v.get("correction", {}).get("applied_fraction")
                for k, v in wave["challengers"].items()},
            "render_hashes": {},
            "metric_report": {"champion_outside_band":
                              wave["champion"]["outside_band"]},
            "regression_report": (ranked["decisions"] if ranked
                                  else []),
            "worker_tasks": sorted(wave["challengers"]),
            "qa_state": "pending",
            "decision": {"outcome": wave["engineering_champion"],
                         "human_gate": "NOT REQUESTED"},
            "parent_iteration": None,
        })
        L.stop(campaign_root / name,
               C.StopReason.HUMAN_REVIEW_REQUIRED,
               note="one bounded wave measured; whether to continue "
                    "converging is a decision for Gary",
               detail={"engineering_champion":
                       wave["engineering_champion"],
                       "still_outside_band":
                           wave.get("combined_challenger", {})
                           .get("outside_band")})

    print(json.dumps({
        "champion_outside_band": wave["champion"]["outside_band"],
        "champion_total_band_error":
            wave["champion"]["total_band_error"],
        "proposals": [p["target"] for p in wave["proposals"]],
        "unaddressable": [u["target"] for u in unaddressable],
        "challengers": {
            k: {"accepted": v.get("decision", {}).get("accepted"),
                "reason": v.get("decision", {}).get("reason")
                          or v.get("reason"),
                "total_band_error": v.get("total_band_error")}
            for k, v in wave["challengers"].items()},
        "combined_challenger": {
            k: v for k, v in
            wave.get("combined_challenger", {}).items()
            if k in ("total_band_error",
                     "champion_total_band_error",
                     "best_single_challenger_band_error",
                     "outside_band", "improves_on_champion",
                     "improves_on_every_single",
                     "composed_as_expected")},
        "engineering_champion": wave["engineering_champion"],
        "out": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
