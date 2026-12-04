"""AF-RC1 independent QA audit (AF-A0C philosophy, RC1 subject).

The clean-room lane (`tools/af/qa.py`) audits a GEOMETRY candidate by
rebuilding it twice from pristine checkouts. AF-RC1 is not a geometry
candidate — it is the measuring instrument — so the questions are
different, but the stance is the same: verify independently, repair
nothing, and refuse to pass a check that cannot be completed.

WHAT IT VERIFIES

  contract        the frozen vocabulary still enforces its five rules
  determinism     every AF-RC1 producer digests identically on a
                  second, independent run in a fresh process
  rights          fail-closed behaviour on the REAL tracked records,
                  and that no derivation path reaches a reproduction
                  licence
  bindings        every tracked reference still hashes to its record
  exclusion       the EXCLUDED image never reaches a design target
  ledger          iteration evidence cannot be overwritten or edited
                  undetectably
  dry run         reproduces, with the same verdict and the same
                  attributions
  ownership       every AF-RC1 task's branch touched only what its
                  manifest declared
  canonical       nothing outside the declared namespaces moved, and
                  the production revision pointer is untouched

QA MAY NOT REPAIR SOURCE. A failure is reported, never fixed here.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _path in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts"),
              str(REPO_ROOT / "tools" / "af")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from factory.gitenv import git_env  # noqa: E402

QA_RC1_VERSION = "af-rc1-qa-0.1.0"

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "qa-af-rc1"

#: Paths AF-RC1 must never have touched.
CANONICAL_WITNESSES = (
    "blender_scripts/builder/v2/data/production_base/provenance.json",
    "blender_scripts/builder/v2/data/production_base/base_body.json",
    "blender_scripts/builder/v2/promotion.py",
    "blender_scripts/authoring/promote_base.py",
    "config/factory.toml",
    "assets/REGISTRY.json",
    "assets/reference/lord-beeruz/MANIFEST.json",
)

AF_RC1_TASKS = ("af-rc1-reference-contract", "af-rc1-target-spec",
                "af-rc1-camera-calibration", "af-rc1-comparator",
                "af-rc1-error-controller", "af-rc1-iteration-ledger",
                "af-rc1-param-ownership")


class Audit:
    def __init__(self):
        self.checks: list[dict] = []

    def check(self, name: str, ok, detail=None, note: str = ""):
        self.checks.append({"name": name, "ok": bool(ok),
                            "detail": detail, "note": note})
        return bool(ok)

    def incomplete(self, name: str, why: str):
        """A check that could not be run is NOT a pass."""
        self.checks.append({"name": name, "ok": False,
                            "incomplete": True, "note": why})

    @property
    def failed(self):
        return [c for c in self.checks if not c["ok"]]


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT,
                          capture_output=True, text=True,
                          env=git_env(),
                          check=True).stdout.strip()


def _subprocess_digest(script: str) -> str:
    """Run a producer in a FRESH interpreter and return its digest.

    A second call inside this process could share memoised state; a
    separate process cannot, which is what makes this an independent
    determinism witness rather than a repeat.
    """
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=REPO_ROOT,
        capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[-2000:])
    return result.stdout.strip()


# ---------------------------------------------------------------------


def audit_contract(audit: Audit) -> None:
    from factory.rc1 import contracts as C

    try:
        C.measurement("x_value", 1.0, C.Basis.WORLD_M,
                      C.Confidence.UNKNOWN, source="s", provenance="p")
        audit.check("contract/unknown_carries_no_value", False,
                    note="an UNKNOWN measurement accepted a value")
    except C.ConfidenceError:
        audit.check("contract/unknown_carries_no_value", True)

    try:
        C.require_comparable(C.Basis.IMAGE_PX, C.Basis.WORLD_M, "x")
        audit.check("contract/image_world_firewall", False,
                    note="image and world space compared silently")
    except C.BasisError:
        audit.check("contract/image_world_firewall", True)

    try:
        C.require_likeness_convergence(C.RightsMode.OWNED_ORIGINAL,
                                       True)
        audit.check("contract/likeness_fail_closed", False,
                    note="OWNED_ORIGINAL granted likeness convergence")
    except C.RightsError:
        audit.check("contract/likeness_fail_closed", True)

    audit.check("contract/digest_normalises_negative_zero",
                C.digest({"x": -0.0}) == C.digest({"x": 0.0}))
    audit.check("contract/region_vocabulary_complete",
                set(C.REGION_ORDER) == set(C.Region))
    try:
        C.region_for_head_vertex("a_region_nobody_mapped")
        audit.check("contract/unmapped_region_raises", False,
                    note="an unmapped head region was silently "
                         "ignored and would vanish from every error "
                         "map")
    except C.RC1Error:
        audit.check("contract/unmapped_region_raises", True)

    try:
        observed = C.assert_gate_dependencies()
        audit.check("contract/gate_dependencies_pinned", True,
                    detail=observed)
    except C.RC1Error as error:
        audit.check("contract/gate_dependencies_pinned", False,
                    note=str(error))


def audit_rights_and_references(audit: Audit) -> dict:
    from factory.rc1 import contracts as C
    from factory.rc1 import reference as REF

    registry = json.loads(
        (REPO_ROOT / "assets" / "REGISTRY.json").read_text(
            encoding="utf-8"))
    record_paths = ["assets/REGISTRY.json",
                    "assets/reference/lord-beeruz/MANIFEST.json"]

    before = C.file_digest(REPO_ROOT / "assets" / "reference"
                           / "lord-beeruz" / "MANIFEST.json")
    rights = REF.derive_rights_from_registry(
        registry, "lord-beeruz-references", record_paths)
    package = REF.build_package_from_manifest(
        REPO_ROOT / "assets" / "reference" / "lord-beeruz"
        / "MANIFEST.json", rights, campaign="qa-af-rc1")
    after = C.file_digest(REPO_ROOT / "assets" / "reference"
                          / "lord-beeruz" / "MANIFEST.json")

    audit.check("rights/ingestion_does_not_modify_assets",
                before == after)
    audit.check("rights/beeruz_is_owned_original_not_licensed",
                rights["mode"] == C.RightsMode.OWNED_ORIGINAL.value
                and rights["exact_reproduction"] is False,
                detail=rights)
    audit.check("rights/beeruz_not_commercially_cleared",
                rights["commercial_use_cleared"] is False)
    audit.check("rights/originality_constraint_present",
                bool(rights["originality_constraint"]))

    reachable = []
    for key in registry.get("assets", registry):
        derived = REF.derive_rights_from_registry(registry, key,
                                                  record_paths)
        if derived["mode"] == \
                C.RightsMode.LICENSED_EXACT_REPRODUCTION.value \
                or derived["exact_reproduction"]:
            reachable.append(key)
    audit.check("rights/no_registry_entry_derives_a_licence",
                not reachable, detail=reachable)

    try:
        REF.assert_convergence_permitted(package, likeness=True)
        audit.check("rights/likeness_refused_for_beeruz", False,
                    note="likeness convergence was permitted")
    except C.RightsError:
        audit.check("rights/likeness_refused_for_beeruz", True)

    failures = REF.verify_bindings(
        package,
        root=REPO_ROOT / "assets" / "reference" / "lord-beeruz")
    audit.check("references/all_hashes_bind", not failures,
                detail=failures)

    excluded = REF.excluded_views(package)
    targets = {e["sha256"] for e in REF.design_target_views(package)}
    leaked = [e["path"] for e in excluded if e["sha256"] in targets]
    audit.check("references/excluded_never_a_design_target",
                not leaked, detail={"excluded": len(excluded),
                                    "leaked": leaked})
    audit.check("references/exclusion_carries_a_reason",
                all(e["exclusion_reason"] for e in excluded))
    return rights


def audit_determinism(audit: Audit) -> None:
    """Every producer, re-run in a FRESH interpreter."""
    producers = {
        "target_spec": (
            "import sys; sys.path.insert(0,'blender_scripts');"
            "from factory.rc1 import targets as T;"
            "print(T.target_digest(T.build_target_spec()))"),
        "observed_baseline": (
            "import sys; sys.path.insert(0,'blender_scripts');"
            "from builder.v2 import beeruz_assembly as B, feline_head2 as H;"
            "from factory.rc1 import targets as T, contracts as C;"
            "print(C.digest(T.observe(B.build_beeruz_avatar("
            "head_module=H, with_weights=False))))"),
        "camera": (
            "import sys; sys.path.insert(0,'blender_scripts');"
            "import numpy as np;"
            "from builder.v2 import beeruz_assembly as B, feline_head2 as H;"
            "from factory.rc1 import camera as K;"
            "a=B.build_beeruz_avatar(head_module=H, with_weights=False);"
            "v=np.asarray(a['verts']);"
            "h=[i for i,n in enumerate(a['regions']) if n!='body'];"
            "P=v[h];r=np.random.default_rng(7);"
            "p=sorted(r.choice(len(P),12,replace=False).tolist());L=P[p];"
            "t=K.camera('front',yaw_deg=20.0,pitch_deg=-5.0,"
            "subject_scale=1.5,target=L.mean(axis=0));"
            "im=K.project(t,L);"
            "e=[K.correspondence('lm%02d'%i,L[i],im[i]) for i in range(len(L))];"
            "print(K.calibrate_view('front',e)['digest'])"),
        "synthetic_dry_run": (
            "import sys; sys.path.insert(0,'blender_scripts');"
            "from builder.v2 import beeruz_assembly as B, feline_head2 as H;"
            "from factory.rc1 import dryrun as D, contracts as C;"
            "a=B.build_beeruz_avatar(head_module=H, with_weights=False);"
            "print(C.digest(D.run_synthetic(a)))"),
        "geometry": (
            "import sys,json,hashlib; sys.path.insert(0,'blender_scripts');"
            "from builder.v2 import beeruz_assembly as B, feline_head2 as H;"
            "a=B.build_beeruz_avatar(head_module=H);"
            "p=json.dumps({'verts':[[round(c,9) for c in v] for v in a['verts']],"
            "'faces':[list(f) for f in a['faces']]},sort_keys=True,"
            "separators=(',',':'));"
            "print(hashlib.sha256(p.encode()).hexdigest())"),
    }
    for name, script in producers.items():
        try:
            first = _subprocess_digest(script)
            second = _subprocess_digest(script)
        except RuntimeError as error:
            audit.incomplete(f"determinism/{name}", str(error))
            continue
        audit.check(f"determinism/{name}", first == second,
                    detail={"first": first, "second": second})


def audit_ledger_immutability(audit: Audit, scratch: Path) -> None:
    from factory.rc1 import contracts as C
    from factory.rc1 import ledger as L

    root = scratch / "ledger"
    root.mkdir(parents=True, exist_ok=True)
    name = "qa-probe"
    if (root / name / "campaign.json").exists():
        import shutil
        shutil.rmtree(root / name)
    L.open_campaign(root, name, target_digest="a" * 64,
                    rights={"mode": C.RightsMode.OWNED_ORIGINAL.value})
    record = {field: None for field in L.REQUIRED_FIELDS}
    record["decision"] = "qa probe"
    record["parent_iteration"] = None
    L.append_iteration(root / name, record)

    try:
        L.append_iteration(root / name, dict(record), index=0)
        audit.check("ledger/overwrite_refused", False,
                    note="an iteration was overwritten")
    except C.ImmutabilityError:
        audit.check("ledger/overwrite_refused", True)

    audit.check("ledger/clean_campaign_verifies",
                L.verify_campaign(root / name) == [])

    path = root / name / "iteration-000" / L.ITERATION_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    data["geometry_hash"] = "tampered"
    path.write_text(json.dumps(data), encoding="utf-8")
    problems = L.verify_campaign(root / name)
    audit.check("ledger/tampering_is_detected", bool(problems),
                detail=problems)

    try:
        L.stop(root / name, C.StopReason.CONVERGED,
               note="Gary approved this")
        audit.check("ledger/no_approval_authority", False,
                    note="the ledger recorded a human approval")
    except L.LedgerError:
        audit.check("ledger/no_approval_authority", True)


def audit_dry_run(audit: Audit) -> dict | None:
    path = (REPO_ROOT / "builds" / "_review" / "reference-convergence"
            / "dry-run.json")
    if not path.exists():
        audit.incomplete("dryrun/report_present",
                         f"{path} has not been produced")
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    synthetic = report["synthetic"]
    audit.check("dryrun/passed", report["passed"],
                detail=report["reasons_for_failure"])
    audit.check("dryrun/control_rebuild_is_exactly_zero",
                synthetic["control_unchanged_rebuild_max_error"] == 0.0)
    audit.check("dryrun/every_defect_attributed",
                not synthetic["missed"], detail=synthetic["missed"])
    audit.check("dryrun/no_false_ear_blame",
                not synthetic["ears_falsely_blamed"],
                detail=synthetic["ears_falsely_blamed"])
    audit.check("dryrun/margins_adequate",
                sorted(synthetic["margin_ok"]) ==
                sorted(synthetic["results"]),
                detail=synthetic["worst_margin"])

    historical = report.get("historical")
    if historical:
        heads = historical["heads"]
        baseline_key = next(
            (k for k in heads if "lb2r2" in k), None)
        if baseline_key is None:
            audit.incomplete("dryrun/baseline_in_corpus",
                             "no lb2r2 head in the corpus")
        else:
            baseline = heads[baseline_key]["total_band_error"]
            worse = [k for k, v in heads.items()
                     if k != baseline_key
                     and v["total_band_error"] <= baseline]
            audit.check("dryrun/rejected_heads_score_worse",
                        not worse, detail=worse)
            audit.check("dryrun/baseline_is_not_declared_good",
                        bool(heads[baseline_key]["outside_band"]),
                        note="the WIP baseline must still read as "
                             "outside the bands; it is not approved")
    else:
        audit.incomplete("dryrun/historical_present",
                         "no historical corpus in the report")
    return report


def audit_ownership(audit: Audit) -> None:
    """Every AF-RC1 branch touched only what its manifest declared."""
    import manifest as M

    for task in AF_RC1_TASKS:
        path = REPO_ROOT / "agents" / "tasks" / f"{task}.json"
        if not path.exists():
            audit.incomplete(f"ownership/{task}",
                             "manifest is missing")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        errors = M.validate_manifest(data)
        audit.check(f"ownership/{task}/manifest_valid", not errors,
                    detail=errors)
        branch = data["branch"]
        try:
            touched = _git("diff", "--name-only",
                           f"{data['base_sha']}..{branch}").splitlines()
            violations = M.diff_scope_violations(data, REPO_ROOT,
                                                 branch)
        except Exception as error:              # noqa: BLE001
            # an unanswerable diff must never read as a clean one
            audit.incomplete(f"ownership/{task}/diff_scope",
                             f"{type(error).__name__}: {error}")
            continue
        audit.check(f"ownership/{task}/diff_scope", not violations,
                    detail={"touched": touched,
                            "violations": violations})

    manifests = []
    for task in AF_RC1_TASKS:
        path = REPO_ROOT / "agents" / "tasks" / f"{task}.json"
        if path.exists():
            manifests.append(json.loads(
                path.read_text(encoding="utf-8")))
    conflicts = M.namespace_conflicts(manifests)
    audit.check("ownership/no_namespace_conflicts", not conflicts,
                detail=conflicts)


def audit_canonical_safety(audit: Audit, base_sha: str) -> None:
    """Nothing canonical moved across the whole AF-RC1 wave."""
    for witness in CANONICAL_WITNESSES:
        path = REPO_ROOT / witness
        if not path.exists():
            audit.incomplete(f"canonical/{witness}", "missing")
            continue
        try:
            changed = _git("diff", "--name-only",
                           f"{base_sha}..HEAD", "--",
                           witness).strip()
        except subprocess.CalledProcessError as error:
            audit.incomplete(f"canonical/{witness}", str(error))
            continue
        audit.check(f"canonical/{witness}/unchanged", changed == "",
                    detail=changed)

    provenance = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
                  / "data" / "production_base" / "provenance.json")
    if provenance.exists():
        revision = json.loads(
            provenance.read_text(encoding="utf-8")).get(
                "geometry_revision")
        audit.check("canonical/production_revision_pointer",
                    revision == "lb1-r9-body", detail=revision)
    else:
        audit.incomplete("canonical/production_revision_pointer",
                         "provenance.json is missing")

    dirty = _git("status", "--porcelain=v1")
    audit.check("canonical/working_tree_clean", dirty == "",
                detail=dirty.splitlines())


def audit_no_approval_recorded(audit: Audit) -> None:
    """AF-RC1 must not have recorded a visual approval anywhere."""
    campaign = (REPO_ROOT / "builds" / "_review"
                / "reference-convergence" / "campaign")
    if not campaign.exists():
        audit.incomplete("authority/campaign_present",
                         "no campaign was recorded")
        return
    claims = []
    for path in campaign.rglob("*.json"):
        text = path.read_text(encoding="utf-8").lower()
        for phrase in ("gary approved", "visually approved",
                       "promoted to production", "gate passed"):
            if phrase in text:
                claims.append({"file": str(
                    path.relative_to(REPO_ROOT)), "phrase": phrase})
    audit.check("authority/no_approval_claimed", not claims,
                detail=claims)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--base-sha", default="bd2f9de")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    audit = Audit()
    audit_contract(audit)
    rights = audit_rights_and_references(audit)
    audit_determinism(audit)
    audit_ledger_immutability(audit, out / "scratch")
    audit_dry_run(audit)
    audit_ownership(audit)
    audit_canonical_safety(audit, args.base_sha)
    audit_no_approval_recorded(audit)

    verdict = "PASS" if not audit.failed else "FAIL"
    record = {
        "schema_version": QA_RC1_VERSION,
        "verdict": verdict,
        "checks_run": len(audit.checks),
        "checks_failed": len(audit.failed),
        "failed": audit.failed,
        "checks": audit.checks,
        "beeruz_rights": rights,
        "stance": "Independent verification. QA repairs nothing, and "
                  "a check that could not be completed is recorded as "
                  "a FAILURE, never as a pass.",
        "scope": "AF-RC1 is the measuring instrument, not a geometry "
                 "candidate. This audit does not and cannot say any "
                 "head looks good; that is Gary's gate.",
    }
    (out / "qa-af-rc1.json").write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"verdict": verdict,
                      "checks_run": len(audit.checks),
                      "checks_failed": len(audit.failed),
                      "failed": [c["name"] for c in audit.failed],
                      "out": str(out)}, indent=2))
    if audit.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
