"""Generic governed RECIPE_REPLAY family runner, for ANY avatar project.

    python -m tools.af.region_family run --avatar <token> --action <writer id> \\
        --source <source id> [--timeout S]

The Lord Z replay families (`tools/af/lord_z_replay_deform.py`,
`lord_z_replay_hands.py`) each hard-code their product, lineage, action,
source and staging root. This runner derives every one of those from the
product's OWN project package (`avatar-projects/<product>/PROJECT.json`),
so another avatar's RECIPE_REPLAY family runs under the same authority, the
same receipt and the same postflight -- and nothing here names a product.

THERE IS NO DEFAULT PRODUCT. `--avatar` is required; the token is resolved
through the identity contracts (`factory.avatar.identity.resolve_product`,
alias-aware) and must be claimed by one. An unknown name, a name no project
package serves, an action that is not a SCHEDULABLE RECIPE_REPLAY writer of
THAT package, a source that package does not declare (or that its writer does
not consume), and a source whose recorded product or lineage differs all
refuse with a typed `RegionFamilyError` BEFORE any staging directory, lease
or file exists. The writer iteration (`tools.lb_qa.require_product_authority`)
is also checked before the staging directory is created.

WHAT A FAMILY IS. The writer's `acceptance.recipe.families[]`, in order. Each
stage is a Blender CLI stage with a bound `script` and `params`; the runner
adds only keys the family declares rebindable (`script`, `subject`, `out`,
and for a later family `input_blend`/`input_sha256`). `subject` is the
approved source for the first production stage and the previous production
stage's deliverable after it. A stage may name `refusals_report` (a JSON file
in its out dir whose `refusals` must be empty). A family that needs MEASURED
values (`measured_keys`) or a host stage is not generic: it refuses here and
keeps its dedicated adapter.

STAGING. `writers.<action>.replay_root`, else the package's `replay_root`,
else `builds/_work/<product>-<action>/`; always under `builds/_work/`. Each
run writes one new `<action>-<UTC>` directory there, never an existing one,
and never promotes. The receipt certifies what was executed and consumed;
appearance is judged by a human, never here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

JOB_SCHEMA = "af-region-family-job/1"
RECEIPT_SCHEMA = "af-region-family-receipt/1"
RESULT_SCHEMA = "af-region-family-result/1"
#: the lb_qa stage label this runner presents to the authority gate
STAGE_LABEL = "region_family"
LAUNCHER = "tools/af/region_family.py"
WORK_ROOT = PurePosixPath("builds/_work")
REPLAY_DERIVATION = "RECIPE_REPLAY"
#: rebinding keys every generic family must declare: the runner writes the
#: stage's script into its job and binds its subject and output directory
REQUIRED_REBINDING = ("script", "subject", "out")
#: and a family after the first also binds its predecessor's deliverable
CHAIN_REBINDING = ("input_blend", "input_sha256")


# --- typed refusals -------------------------------------------------------------

class RegionFamilyError(Exception):
    """The family cannot run honestly; nothing was created."""


class IdentityRefused(RegionFamilyError):
    """--avatar is omitted, unknown, blocked or pins another lineage."""


class NoProjectPackage(RegionFamilyError):
    """The resolved product has no (loadable) PROJECT.json."""


class NotAWriter(RegionFamilyError):
    """The action is not a writer of that product's package."""


class NotSchedulable(RegionFamilyError):
    """The writer exists but is not SCHEDULABLE."""


class NotRecipeReplay(RegionFamilyError):
    """The writer's derivation is not RECIPE_REPLAY (or binds no valid recipe)."""


class UnknownSource(RegionFamilyError):
    """The source id is not declared in THAT product's package."""


class SourceNotBound(RegionFamilyError):
    """The source is declared, but the writer does not consume it."""


class SourceMismatch(RegionFamilyError):
    """The source records another product/lineage, or its bytes are not the record."""


class LineageUnknown(RegionFamilyError):
    """Neither the package nor the identity contract names a lineage."""


class FamilyNotRunnable(RegionFamilyError):
    """A bound family needs something the generic runner cannot supply."""


class StagingRefused(RegionFamilyError):
    """The staging root is outside builds/_work or the run dir exists."""


class AuthorityRefused(RegionFamilyError):
    """No live writer iteration authorises this job."""


# --- resolution: pure, writes nothing ------------------------------------------

def _repo_rel(path, repo_root) -> str:
    try:
        return Path(path).resolve().relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def family_problems(families) -> list:
    """What stops the GENERIC runner from executing these bound families."""
    problems = []
    for index, fam in enumerate(families):
        name = fam.get("family")
        if not fam.get("snapshot_paths"):
            problems.append(f"family {name!r} names no snapshot_paths (the stage code "
                            f"snapshot must be declared, never inferred)")
        keys = set(fam.get("rebinding_keys") or [])
        want = REQUIRED_REBINDING + (CHAIN_REBINDING if index else ())
        missing = [k for k in want if k not in keys]
        if missing:
            problems.append(f"family {name!r} does not declare rebinding keys {missing}")
        if fam.get("measured_keys"):
            problems.append(f"family {name!r} needs measured values "
                            f"{sorted(fam['measured_keys'])}; the generic runner supplies "
                            f"none -- run it through its dedicated adapter")
        for stage in fam.get("stages") or []:
            if not str(stage.get("script") or "").strip():
                problems.append(f"stage {name}.{stage.get('stage')} names no script (a "
                                f"host stage is not generic)")
    return problems


def staging_root_for(repo_root, project: dict, writer: dict, product: str,
                     action: str) -> Path:
    """The run root the PACKAGE declares, else builds/_work/<product>-<action>/."""
    rel = writer.get("replay_root") or project.get("replay_root") \
        or f"{WORK_ROOT}/{product}-{action}"
    text = str(rel).replace("\\", "/").rstrip("/")
    pure = PurePosixPath(text)
    if pure.is_absolute() or ":" in text or ".." in pure.parts \
            or pure.parts[:2] != WORK_ROOT.parts or len(pure.parts) < 3:
        raise StagingRefused(f"replay_root {rel!r} is not a directory under {WORK_ROOT}/")
    return Path(repo_root) / pure


def resolve(repo_root, token, action, source_id) -> dict:
    """Everything a run needs, derived from the identity contracts and the
    product's package, or a typed refusal. Writes nothing."""
    from factory.avatar import identity as I
    from factory.avatar import project as P
    if token is None or not str(token).strip():
        raise IdentityRefused("no --avatar given: the family runner has no default "
                              "product and never falls back to one")
    try:
        found = I.resolve_product(repo_root, token)
    except I.IdentityError as exc:
        raise IdentityRefused(f"--avatar {token!r} resolves to no product: {exc}")
    if found.get("matched_as") == "unclaimed" or not found.get("contract_path"):
        raise IdentityRefused(f"--avatar {token!r} is unknown: no identity contract under "
                              f"contracts/identity claims it")
    product = found["product_id"]
    if not P.package_path(repo_root, product).is_file():
        raise NoProjectPackage(f"product {product!r} (asked as {token!r}) has no project "
                               f"package at {_repo_rel(P.package_path(repo_root, product), repo_root)}")
    try:
        project = P.load_project(repo_root, product)
    except P.ProjectError as exc:
        raise NoProjectPackage(f"the project package of {product!r} cannot be loaded: {exc}")
    if project.get("product_id") != product:
        raise NoProjectPackage(f"the package found for {product!r} declares "
                               f"{project.get('product_id')!r}")
    if not action or not str(action).strip():
        raise NotAWriter("no --action given: a writer id of the product's package is required")
    writer = (project.get("writers") or {}).get(action)
    where = _repo_rel(project["_path"], repo_root)
    if writer is None:
        raise NotAWriter(f"action {action!r} is not a writer of {product!r} ({where}); "
                         f"writers are default-deny")
    if writer.get("status") != "SCHEDULABLE":
        raise NotSchedulable(f"writer {action!r} of {product!r} is {writer.get('status')}, "
                             f"not SCHEDULABLE: {writer.get('why') or 'no why recorded'}")
    if writer.get("derivation") != REPLAY_DERIVATION:
        raise NotRecipeReplay(f"writer {action!r} of {product!r} derives "
                              f"{writer.get('derivation')}, not {REPLAY_DERIVATION}")
    bad = P.recipe_problems(writer.get("acceptance"))
    if bad:
        raise NotRecipeReplay(f"writer {action!r} binds no valid recipe: {'; '.join(bad)}")
    if not source_id or not str(source_id).strip():
        raise UnknownSource("no --source given: a source id declared in the product's "
                            "package is required")
    declared = [s.get("id") for s in project.get("sources") or []]
    if source_id not in declared:
        raise UnknownSource(f"source {source_id!r} is not declared in {product!r}'s project "
                            f"package ({where}); a source of another product never binds here")
    if source_id not in (writer.get("source_ids") or []):
        raise SourceNotBound(f"source {source_id!r} is declared by {product!r} but writer "
                             f"{action!r} consumes {writer.get('source_ids')}")
    src = P.source(project, source_id)
    lineage = project.get("lineage_id") or found.get("current_lineage_id")
    if not lineage:
        raise LineageUnknown(f"neither {where} nor the identity contract "
                             f"{found.get('contract_path')} names a lineage for {product!r}")
    pinned = found.get("lineage_id")
    if pinned and pinned != lineage:
        raise IdentityRefused(f"--avatar {token!r} pins lineage {pinned!r}; the package's "
                              f"lineage is {lineage!r}")
    for key in ("product", "product_id", "avatar_id"):
        recorded = src.get(key)
        if recorded is None:
            continue
        try:
            owner = I.resolve_product(repo_root, recorded)["product_id"]
        except I.IdentityError:
            owner = recorded
        if owner != product:
            raise SourceMismatch(f"source {source_id!r} records {key} {recorded!r}, which is "
                                 f"not {product!r}")
    if src.get("lineage_id") not in (None, lineage):
        raise SourceMismatch(f"source {source_id!r} records lineage {src.get('lineage_id')!r}, "
                             f"not {lineage!r}")
    try:
        bound = P.verify_source(repo_root, src)
    except P.ProjectError as exc:
        raise SourceMismatch(str(exc))
    families = writer["acceptance"]["recipe"]["families"]
    bad = family_problems(families)
    if bad:
        raise FamilyNotRunnable(f"writer {action!r}: {'; '.join(bad)}")
    return {"requested": str(token), "identity": found, "product": product,
            "lineage_id": lineage, "action": action, "project": project,
            "project_rel": where, "writer": writer, "source": bound,
            "families": families,
            "staging_root": staging_root_for(repo_root, project, writer, product, action)}


def build_job(resolution: dict, staging: Path, operation_id: str, repo_root=REPO_ROOT) -> dict:
    """The job for one run, stamped with the work the package derives. Pure:
    it records the RESOLVED product and the token that was asked for, and
    carries nothing -- no approval, no verdict -- from any other lineage."""
    from factory.chronicle import iteration as LI
    found, src = resolution["identity"], resolution["source"]
    staging = Path(staging)
    job = {"schema": JOB_SCHEMA,
           "avatar_id": resolution["product"],
           "requested_avatar": {"token": resolution["requested"],
                                "matched_as": found.get("matched_as"),
                                "resolved_product": resolution["product"],
                                "identity_contract": {"path": found.get("contract_path"),
                                                      "sha256": found.get("contract_sha256")}},
           "lineage_id": resolution["lineage_id"],
           "candidate_lineage": resolution["staging_root"].name,
           "project": {"path": resolution["project_rel"],
                       "sha256": resolution["project"]["_sha256"]},
           "action": resolution["action"], "operation_id": operation_id,
           "source": {"id": src["id"], "path": src["path"], "sha256": src["sha256"]},
           "subject": {"path": src["path"], "sha256": src["sha256"]},
           "repo_root": str(repo_root), "staging": str(staging),
           "receipt": str(staging / "receipt.json")}
    try:
        return LI.stamp_work(repo_root, job)
    except LI.IterationError as exc:
        raise SourceMismatch(f"the package's work for {resolution['action']!r} cannot be "
                             f"stamped: {exc}")


def require_authority(resolution: dict, job: dict, repo_root) -> dict:
    """The live writer iteration for this job, held BEFORE staging exists."""
    from tools import lb_qa
    try:
        authority = lb_qa.require_product_authority(STAGE_LABEL, [], repo_root,
                                                    resolution["product"], job=job)
    except SystemExit as exc:
        raise AuthorityRefused(str(exc))
    if authority is None:
        raise AuthorityRefused(f"no authority gate applied to {resolution['product']!r}; "
                               f"a governed family never runs ungated")
    return authority


# --- execution --------------------------------------------------------------------

def _launch_stage(script, argv, **kw):
    """One Blender stage under the lease and attestation, labelled as ours."""
    from tools.af import lord_z_replay as R
    return R.run_cli_stage(script, argv, lane_prefix=STAGE_LABEL, launcher=LAUNCHER, **kw)


def _run_family(fam, index, staging, run_id, timeout, repo_root, subject, previous):
    from tools.af import lord_z_replay as R
    from tools.af import lord_z_replay_hands as H
    clean = H.require_clean(fam, repo_root)
    code_dir = staging / "_code" / fam["family"]
    R.snapshot_code(fam, code_dir, repo_root)
    fam_dir = staging / fam["family"]
    runner = H.Runner(fam, fam_dir, code_dir, run_id, timeout, repo_root,
                      stage_fn=lambda *a, **k: _launch_stage(*a, **k))
    current, produced = Path(subject), None
    for bs in fam["stages"]:
        stage = bs["stage"]
        extra = {"subject": current.as_posix(), "out": (fam_dir / stage).as_posix()}
        if index:
            extra.update(input_blend=Path(previous[0]).as_posix(), input_sha256=previous[1])
        check = H._refusals_in(bs["refusals_report"]) if bs.get("refusals_report") else None
        runner.blender(stage, extra, source_path=current, check=check)
        if runner.halted:
            break
        if bs["role"] == "production":
            out = fam_dir / stage / fam["deliverable"]
            if not out.is_file():
                runner.halted = f"production stage {stage} left no {fam['deliverable']}"
                break
            current = produced = out
    deliverable = None
    if produced is not None and not runner.halted:
        deliverable = {"path": produced.as_posix(), "sha256": R.sha256_file(produced)}
    return {"family": fam["family"], "code_commit": fam["code_commit"], "clean_paths": clean,
            "input": {"path": Path(subject).as_posix(),
                      "sha256": previous[1] if index else R.sha256_file(subject)},
            "stages": runner.records, "halted": runner.halted, "deliverable": deliverable}


def run(*, avatar, action, source_id, timeout=7200, repo_root=REPO_ROOT) -> dict:
    from tools import lb_qa
    from tools.af import lord_z_replay as R
    repo_root = Path(repo_root)
    resolution = resolve(repo_root, avatar, action, source_id)
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    staging = resolution["staging_root"] / f"{action}-{run_id}"
    if staging.exists():
        raise StagingRefused(f"{staging} exists; a run never writes into an existing directory")
    operation_id = f"{resolution['product']}-{action}-{run_id}"
    job = build_job(resolution, staging, operation_id, repo_root)
    authority = require_authority(resolution, job, repo_root)

    staging.mkdir(parents=True)
    (staging / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    started = time.time()
    src_path = repo_root / job["subject"]["path"]
    src_sha = job["subject"]["sha256"]
    before = R.sha256_file(src_path)
    if before != src_sha:
        raise SourceMismatch(f"the source {src_path} hashes {before[:12]}, not the bound "
                             f"{src_sha[:12]}")
    families, subject, previous = [], src_path, None
    for index, fam in enumerate(job["acceptance"]["recipe"]["families"]):
        record = _run_family(fam, index, staging, run_id, timeout, repo_root, subject, previous)
        families.append(record)
        if record["halted"] or record["deliverable"] is None:
            break
        previous = (record["deliverable"]["path"], record["deliverable"]["sha256"])
        subject = Path(previous[0])
    after = R.sha256_file(src_path)
    halted = next((f["halted"] for f in families if f["halted"]), None)
    candidate = families[-1]["deliverable"] if families and not halted else None
    receipt = {"schema": RECEIPT_SCHEMA, "operation_id": operation_id,
               "avatar_id": resolution["product"], "lineage_id": resolution["lineage_id"],
               "action": action, "candidate_lineage": job["candidate_lineage"],
               "writer_iteration": authority.get("iteration_id"),
               "candidate": candidate,
               "recipe_replay": {"source_guard": {"before": before, "after": after},
                                 "families": families},
               "not_a_verdict": "certifies what was executed and consumed; appearance and "
                                "motion are proved separately, and a human judges appearance"}
    (staging / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str),
                                          encoding="utf-8")
    postflight = lb_qa.source_postflight(job, started)
    result = {"schema": RESULT_SCHEMA, "staging": staging.as_posix(),
              "operation_id": operation_id, "avatar_id": resolution["product"],
              "requested_avatar": resolution["requested"], "action": action,
              "halted": halted, "candidate": candidate, "source_postflight": postflight,
              "stages": [{"family": f["family"], "stage": r["stage"], "role": r["role"],
                          "stage_outcome": r["stage_outcome"],
                          "problems": (r["report"] or {}).get("problems")}
                         for f in families for r in f["stages"]]}
    (staging / "result.json").write_text(json.dumps(result, indent=2, default=str),
                                         encoding="utf-8")
    return result


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="region_family", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run one RECIPE_REPLAY writer of one product")
    p.add_argument("--avatar", required=True,
                   help="product token (canonical id or any alias); there is no default")
    p.add_argument("--action", required=True, help="a SCHEDULABLE RECIPE_REPLAY writer id")
    p.add_argument("--source", required=True, help="a source id declared in that package")
    p.add_argument("--timeout", type=int, default=7200)
    return ap


def main(argv=None, *, repo_root=REPO_ROOT) -> int:
    a = parser().parse_args(argv)
    try:
        result = run(avatar=a.avatar, action=a.action, source_id=a.source,
                     timeout=a.timeout, repo_root=repo_root)
    except RegionFamilyError as exc:
        print(json.dumps({"result": "REFUSED", "refusal": type(exc).__name__,
                          "why": str(exc)}, indent=2))
        return 1
    print(json.dumps(result, indent=2, default=str))
    return 0 if (result["halted"] is None
                 and result["source_postflight"]["verdict"] == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
