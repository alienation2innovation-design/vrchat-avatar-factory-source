"""AF-RC1 DRY RUN driver — the mission's hard acceptance gate.

Runs the whole convergence engine over the historical corpus and the
synthetic ablations, and writes the evidence pack. Pure Python: the
comparator rasterises the mesh itself, so no Blender is needed and the
whole sweep is seconds. The heavy Blender renders are a separate,
later step (`rc1_render_review.py`).

  python blender_scripts/authoring/rc1_dry_run.py [--out <dir>]

Writes into `builds/_review/reference-convergence/`:

  dry-run.json      the consolidated verdict and every number behind it
  historical.json   every head this project has built, scored
  synthetic.json    the single-region ablations and their attribution
  campaign/         an immutable ledger of the run

NOTHING HERE MUTATES A PRODUCTION CANDIDATE. The corpus is built from
frozen presets, the ablations return new vertex arrays, and no
canonical path is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _path in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from builder.v2 import (  # noqa: E402
    beeruz_assembly, feline_head, feline_head2, head_presets,
)
from factory.rc1 import contracts as C  # noqa: E402
from factory.rc1 import dryrun as D  # noqa: E402
from factory.rc1 import ledger as L  # noqa: E402
from factory.rc1 import reference as REF  # noqa: E402
from factory.rc1 import targets as T  # noqa: E402

DEFAULT_OUT = (REPO_ROOT / "builds" / "_review"
               / "reference-convergence")
CANONICAL = (REPO_ROOT / "blender_scripts" / "builder" / "v2" / "data"
             / "production_base")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    if CANONICAL.resolve() == out or CANONICAL.resolve() in out.parents:
        raise SystemExit("refusing to write into canonical data")
    return out


def build_corpus() -> dict:
    """Every head architecture this project has actually built.

    `feline_head.PARAMS` still holds the rejected 1.0.0 vector;
    1.1.0 is reached by applying `head_presets.SHARED_CORRECTION` on
    top of it. That is verified by a unit test, so the corpus cannot
    silently start comparing the wrong heads.
    """
    corrected = dict(feline_head.PARAMS)
    corrected.update(head_presets.SHARED_CORRECTION)
    cases = {
        "lb2-1.0.0-REJECTED-capsule-rabbit-ears":
            (feline_head, None),
        "lb2r1-1.1.0-REJECTED-blunt-pig-bat":
            (feline_head, corrected),
        "lb2r1-a-balanced-sphynx":
            (feline_head,
             head_presets.resolve("lb2r1_a_balanced_sphynx")),
        "lb2r1-b-regal-deity":
            (feline_head, head_presets.resolve("lb2r1_b_regal_deity")),
        "lb2r1-c-strong-feline":
            (feline_head,
             head_presets.resolve("lb2r1_c_strong_feline")),
        "lb2r2-baseline-WIP-NOT-APPROVED":
            (feline_head2, None),
    }
    corpus = {}
    for label, (module, params) in cases.items():
        corpus[label] = beeruz_assembly.build_beeruz_avatar(
            head_module=module, head_params=params, with_weights=False)
    return corpus


def beeruz_package():
    registry = json.loads(
        (REPO_ROOT / "assets" / "REGISTRY.json").read_text(
            encoding="utf-8"))
    record_paths = ["assets/REGISTRY.json",
                    "assets/reference/lord-beeruz/MANIFEST.json"]
    rights = REF.derive_rights_from_registry(
        registry, "lord-beeruz-references", record_paths)
    package = REF.build_package_from_manifest(
        REPO_ROOT / "assets" / "reference" / "lord-beeruz"
        / "MANIFEST.json", rights,
        campaign="beeruz-head-rc1-proof")
    return package, rights


def main() -> None:
    out = parse_args()
    out.mkdir(parents=True, exist_ok=True)

    package, rights = beeruz_package()
    bindings = REF.verify_bindings(
        package,
        root=REPO_ROOT / "assets" / "reference" / "lord-beeruz")
    if bindings:
        raise SystemExit(
            f"reference bindings failed: {bindings}")
    permit = REF.assert_convergence_permitted(package)

    spec = T.build_target_spec(package)
    corpus = build_corpus()
    baseline = corpus["lb2r2-baseline-WIP-NOT-APPROVED"]

    historical = D.run_historical(corpus, spec)
    synthetic = D.run_synthetic(baseline)
    report = D.dry_run_report(synthetic, historical)

    report["rights"] = permit
    report["reference_package_digest"] = REF.package_digest(package)
    report["excluded_from_design_target"] = [
        {"path": entry["path"], "sha256": entry["sha256"],
         "reason": entry["exclusion_reason"],
         "in_design_targets": False}
        for entry in REF.excluded_views(package)]
    report["target_digest"] = T.target_digest(spec)
    report["not_an_approval"] = (
        "A PASS here means regional attribution is trustworthy enough "
        "to aim a bounded correction with. It says nothing about "
        "whether any head looks good. feline-head-2.0.0 remains an "
        "unapproved WIP candidate and LB-3 stays blocked.")

    (out / "historical.json").write_text(
        json.dumps(historical, indent=2, sort_keys=True),
        encoding="utf-8")
    (out / "synthetic.json").write_text(
        json.dumps(synthetic, indent=2, sort_keys=True),
        encoding="utf-8")
    (out / "dry-run.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    # an immutable record of the run itself
    campaign_root = out / "campaign"
    campaign_root.mkdir(parents=True, exist_ok=True)
    name = "beeruz-head-rc1-proof"
    if not (campaign_root / name / "campaign.json").exists():
        L.open_campaign(campaign_root, name,
                        target_digest=report["target_digest"],
                        rights=rights,
                        note="AF-RC1 dry run: metric trust only. No "
                             "candidate is promoted and no visual "
                             "approval is recorded.")
        L.append_iteration(campaign_root / name, {
            "parent_candidate_sha": "LB-2R2 WIP checkpoint",
            "target_digest": report["target_digest"],
            "camera_digest": None,
            "geometry_hash": None,
            "parameter_changes": {},
            "render_hashes": {},
            "metric_report": {"synthetic": synthetic["passed"],
                              "historical_ranking":
                                  historical["ranking"]},
            "regression_report": [],
            "worker_tasks": sorted(
                p.stem for p in (REPO_ROOT / "agents" / "tasks")
                .glob("af-rc1-*.json")),
            "qa_state": "pending",
            "decision": {
                "outcome": "dry run recorded",
                "dry_run_passed": report["passed"],
                "human_gate": "NOT REQUESTED"},
            "parent_iteration": None,
        })
        L.stop(campaign_root / name,
               C.StopReason.HUMAN_REVIEW_REQUIRED,
               note="dry run complete; a convergence campaign is a "
                    "separate decision for Gary")

    print(json.dumps({
        "dry_run_passed": report["passed"],
        "reasons_for_failure": report["reasons_for_failure"],
        "control_unchanged_rebuild_max_error":
            synthetic["control_unchanged_rebuild_max_error"],
        "synthetic_caught": synthetic["caught"],
        "synthetic_missed": synthetic["missed"],
        "worst_margin": synthetic["worst_margin"],
        "ears_falsely_blamed": synthetic["ears_falsely_blamed"],
        "historical_ranking": historical["ranking"],
        "rights_mode": permit["mode"],
        "out": str(out),
    }, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
