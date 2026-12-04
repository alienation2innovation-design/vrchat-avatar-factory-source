"""LB-QA driver -- declared authoring and read-only QA stage directories.

    python tools/lb_qa.py <stage> [--host] [--timeout N] [-- <args...>]

WHY THIS FILE EXISTS. `census.launcher_coverage()` measured 73 sanctioned
Blender writers, 40 of them reachable only through a launcher that owns
the transaction and 29 not. Twenty-one of those 29 live in the flat
`blender_scripts/authoring/` directory, which no launcher owned. They
were run by hand -- `blender --background --python <path>` -- with no
lease, no inherited-transaction token, and nothing an operator could
look at to see that a Blender transaction was open. This is the launcher
that directory never had.

THE LAUNCHER OWNS THE TRANSACTION, NOT THE SCRIPT. Blender opens the
`.blend` before the `--python` script's first line and flushes after its
last, so a lease taken inside the script protects the middle of the
mutation and leaves both ends open. This process is the only thing alive
for the whole open-mutate-save cycle, so it holds the capacity-1 lease
across the subprocess and stamps the inherited-transaction token onto the
child's environment. `census.launchers()` requires BOTH: a lease without
the token leaves the child unable to prove it, and a token without the
lease is a claim. `transaction_env()` itself refuses to mint a token when
this process does not hold the lease, so the two cannot drift apart.

TWO RUN MODES, BECAUSE THIS DIRECTORY HAS TWO KINDS OF SCRIPT. Most of
these are in-Blender packs run as `blender --background --python x.py --
<args>`. A few are HOST-side entrypoints that spawn their own Blender:
`beeruz_prerig_audit.py` makes a working copy and then re-invokes itself
with `--in-blender` (line 188-191). Launching that one under `--python`
would run the host half INSIDE Blender and spawn a second, nested
Blender. `--host` runs it as an ordinary Python process instead; the
lease is held exactly the same way, and because the child inherits this
process's environment its own Blender spawn carries the token down
without needing to know about it.

WHY ARGUMENTS ARE PASSED THROUGH RATHER THAN GENERATED. `tools/lb_face.py`
writes a `<stage>.job.json` and passes `--job`, because every `fN_*.py`
stage accepts exactly that. The flat directory has no such convention:
`qa_axilla.py` takes `prepare|render [--out DIR]`, `qa_lb2r1_full.py`
takes `--candidate <preset> --out <dir>`, and `beeruz_prerig_audit.py`
takes `--job`. A launcher that invented one job protocol would break the
scripts that do not speak it, so this one transports arguments and does
not interpret them.

WHAT THIS FILE DOES NOT DO. It does not promote, publish or approve
anything, it does not edit the scripts it runs, and it does not decide
whether a stage's output is good -- Gary is the visual gate. It also
makes no claim that a stage it can launch is a stage that SHOULD be
launched; it is a transaction owner, not a scheduler.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

from factory.supervisor import attest  # noqa: E402
from factory.supervisor.lease import WriterLease, transaction_env  # noqa: E402

STAGE_DIR = REPO_ROOT / "blender_scripts" / "authoring"

#: Every directory this launcher owns. The flat `authoring/` QA scripts
#: plus the six sub-packages whose writers document the same
#: `blender --background --factory-startup --python <script>` shape and
#: had no launcher at all.
#:
#: `connector/` is the sixth (2026-09-22). Its two writers --
#: `extract_connector.py` (socket.blend) and `assemble_region.py`
#: (attached.blend) -- were only ever run by hand with exactly that
#: command shape (docs/r14/ASSEMBLY-0.4.0-LEFT-2026-09-13.md sec 6), so
#: no launcher owned their transaction and the write-path census could
#: not account for them. Declaring the directory here is what gives
#: them an owner; it does not make them stages that SHOULD be run, and
#: it does not take the lease inside them.
#:
#: A SET, NOT SIX REBINDINGS OF ONE GLOBAL. `census._stage_dirs()` uses
#: `finditer`, so writing `STAGE_DIR = ...` six times in this file
#: would have been credited -- and would have been a module global
#: assigned six times for no reason a reader could infer, purely
#: because a regex counts. `census.STAGE_DIRS_RE` reads this instead.
STAGE_DIRS = (
    REPO_ROOT / "blender_scripts" / "qa",
    REPO_ROOT / "blender_scripts" / "authoring",
    REPO_ROOT / "blender_scripts" / "authoring" / "hand",
    REPO_ROOT / "blender_scripts" / "authoring" / "palm",
    REPO_ROOT / "blender_scripts" / "authoring" / "limb",
    REPO_ROOT / "blender_scripts" / "authoring" / "thumb",
    REPO_ROOT / "blender_scripts" / "authoring" / "thumbflesh",
    REPO_ROOT / "blender_scripts" / "authoring" / "connector",
)

#: Blender's own exit code when a `--python` script raises. Blender
#: otherwise exits 0 on an uncaught exception, which is how a crashed
#: stage has previously been read as a pass.
PYTHON_EXIT_CODE = 17

DEFAULT_TIMEOUT = 7200


def blender_exe() -> str:
    """The PINNED Blender, never PATH."""
    cfg = tomllib.loads(
        (REPO_ROOT / "config" / "factory.toml").read_text(encoding="utf-8"))
    exe = cfg["blender"]["exe"]
    if not Path(exe).is_file():
        raise SystemExit(f"pinned Blender missing: {exe}")
    return exe


def resolve_stage(stage: str, stage_dir=None) -> Path:
    """`<a declared stage dir> / f"{stage}.py"`, and PROVABLY nothing else.

    Coverage in `census.launcher_coverage()` is granted per stage
    DIRECTORY, and the reason that is treated as proof rather than as a
    guess is stated in the census itself: "the launcher resolves
    STAGE_DIR / f'{stage}.py' and can reach nothing else". A stage name
    carrying a separator or a `..` would make that sentence false --
    `lb_qa.py ../lb_rig/g2_weights` would launch a module in a directory
    this launcher does not declare, and the census would still credit
    coverage to `blender_scripts/authoring`. So the assumption is
    enforced here rather than assumed, and the escape is refused.

    WITH SEVERAL DECLARED DIRECTORIES the sentence needs one more
    clause, and it is the clause that keeps the evidence honest: a
    stage name resolving in TWO of them is REFUSED, not resolved by
    first-match. First-match would make which module runs depend on the
    order of a tuple, and "can reach nothing else" would quietly become
    "reaches whichever one I happened to list first".
    """
    dirs = ([Path(stage_dir)] if stage_dir is not None
            else [Path(d) for d in STAGE_DIRS])
    if not stage or stage != Path(stage).name or stage.endswith(".py"):
        raise SystemExit(
            f"a stage is a bare module name in one of "
            f"{[d.name for d in dirs]}, not a path: got {stage!r}. This "
            f"launcher declares its stage directories and may not be "
            f"used to reach outside them.")
    found = []
    for candidate_dir in dirs:
        script = (candidate_dir / f"{stage}.py").resolve()
        if script.parent != candidate_dir.resolve():
            raise SystemExit(f"stage escapes {candidate_dir}: {script}")
        if script.is_file():
            found.append(script)
    if len(found) > 1:
        raise SystemExit(
            f"{stage!r} resolves in {len(found)} declared stage "
            f"directories: {[str(f) for f in found]}. Refusing rather "
            f"than picking one -- an ambiguous stage name is not "
            f"provable containment, and first-match would make the "
            f"answer depend on tuple order.")
    if not found:
        raise SystemExit(
            f"no such stage {stage!r} in {[str(d) for d in dirs]}")
    return found[0]


def stages(stage_dir=None) -> list:
    """Every stage this launcher can run. Not every one it should."""
    dirs = ([Path(stage_dir)] if stage_dir is not None
            else [Path(d) for d in STAGE_DIRS])
    return sorted({p.stem for d in dirs for p in d.glob("*.py")
                   if p.stem != "__init__"})


def validate_source_binding(script, passthrough, source_path):
    """Bind a read-only probe's attested source to what it opens."""
    script = Path(script)
    source = Path(source_path) if source_path is not None else None
    qa_dir = (REPO_ROOT / "blender_scripts" / "qa").resolve()
    if script.resolve().parent != qa_dir:
        return source
    if source is None:
        raise SystemExit(
            "read-only QA probes require --source so both child and "
            "parent attest the candidate they inspect")
    if not source.is_file():
        raise SystemExit(f"attested --source is not a file: {source}")
    values = list(passthrough)
    if "--blend" in values:
        position = values.index("--blend")
        if position + 1 >= len(values):
            raise SystemExit("probe --blend has no path")
        opened = Path(values[position + 1])
        if opened.resolve() != source.resolve():
            raise SystemExit(
                f"--source {source} is different from probe --blend "
                f"{opened}; refusing an attestation for a file the "
                "probe will not open")
    return source


#: The stage that writes Lord Z. Every job it runs is Lord Z work.
LORD_Z_STAGE = "lord_z_component_stage"
LORD_Z_PRODUCT = "lord-z"


def _declared_job(passthrough):
    """(job dict | None, error | None) for a `--job <path>` passthrough."""
    values = list(passthrough)
    if "--job" not in values:
        return None, None
    position = values.index("--job")
    if position + 1 >= len(values):
        return None, "--job has no path"
    try:
        return json.loads(Path(values[position + 1]).read_text(
            encoding="utf-8")), None
    except (OSError, ValueError) as exc:
        return None, f"the job file cannot be read: {exc}"


def _declared_product(job, repo_root):
    """The PRODUCT a job declares (resolved through every name of it), or
    None when it declares none or a name that resolves to no product."""
    declared = None
    if isinstance(job, dict):
        declared = job.get("avatar_id") or job.get("product")
    if not declared:
        return None
    from factory.chronicle import lessons as LL
    try:
        return LL.product_scope(repo_root, declared)["product"]
    except LL.LessonError:
        return None


def _require_open_writer(stage, product, job, error, repo_root, label):
    """The live writer iteration for `product`, or a refusal naming why."""
    from factory.chronicle import iteration as LI
    from factory.chronicle import lessons as LL
    if job is None:
        raise SystemExit(f"REFUSED: {stage} is {label} work and "
                         f"{error or 'no --job was given'}; nothing is "
                         f"launched")
    try:
        return LI.require_production_writer(repo_root, product, stage,
                                            expect=LI.job_expectations(repo_root, job),
                                            region=(job or {}).get("region"))
    except (LI.IterationError, LL.LessonError) as exc:
        raise SystemExit(f"REFUSED: {stage} is {label} work without live "
                         f"authority: {exc}")


def require_lord_z_authority(stage, passthrough, repo_root=REPO_ROOT):
    """Fail closed BEFORE the lease, the attestation dir or any subprocess.
    Returns the live writer iteration, or None when the gate does not apply
    (which is also what tells `run_stage` not to postflight).

    Applies to `lord_z_component_stage` and to ANY stage whose `--job`
    declares product lord-z (by any of its names). Everything else is
    untouched. Lord Z work needs a live writer iteration whose OPEN plan
    binds this job's product, lineage, the live final target and -- when
    the job names a subject -- that subject's sha256
    (factory/chronicle/iteration.py). A Lord Z stage whose job cannot be
    read refuses: it cannot state what it would write.

    The Lord Z instance of `require_product_authority`, kept because a
    `lord_z_*` stage is Lord Z work WHATEVER its job declares.
    """
    job, error = _declared_job(passthrough)
    # a lord_z_* stage is Lord Z work whatever its job declares: a job that
    # omitted the product (or named an alias) used to skip this gate
    applies = stage == LORD_Z_STAGE or str(stage).startswith("lord_z")
    if not applies:
        applies = _declared_product(job, repo_root) == LORD_Z_PRODUCT
    if not applies:
        return None
    return _require_open_writer(stage, LORD_Z_PRODUCT, job, error, repo_root,
                                "Lord Z")


def require_product_authority(stage, passthrough, repo_root=REPO_ROOT,
                              product=None, *, job=None):
    """`require_lord_z_authority` for ANY product with a project package.

    `product` is the product the CALLER says it writes (any of its names);
    there is no default and no fallback -- an omitted product refuses. For
    lord-z this is exactly `require_lord_z_authority`. For another product
    the same open-plan/writer checks apply when it has a PROJECT.json
    (`factory/avatar/project.py`); a product with no package returns None,
    as lb_qa always has for one (no gate, no postflight). A job that
    declares a DIFFERENT product than the caller's refuses: a launch cannot
    borrow another product's authority.

    `job` may be passed in memory, so a caller can hold the gate BEFORE it
    creates the directory the job file would live in; otherwise it is read
    from the `--job` passthrough, as `run_stage` does.
    """
    from factory.chronicle import iteration as LI
    from factory.chronicle import lessons as LL
    if not product or not str(product).strip():
        raise SystemExit(f"REFUSED: {stage} names no product; the product "
                         f"authority gate has no default product")
    try:
        resolved = LL.product_scope(repo_root, product)["product"]
    except LL.LessonError as exc:
        raise SystemExit(f"REFUSED: {stage}: {product!r} resolves to no "
                         f"product: {exc}")
    if job is None:
        job, error = _declared_job(passthrough)
    else:
        error = None if isinstance(job, dict) else "the job is not an object"
        job = job if isinstance(job, dict) else None
    declared = _declared_product(job, repo_root)
    if declared is not None and declared != resolved:
        raise SystemExit(f"REFUSED: {stage} is {resolved!r} work and its job "
                         f"declares product {declared!r}; a launch cannot "
                         f"borrow another product's authority")
    # rig measurement / rig / export / assembly: a DIAGNOSTIC or REVIEW_ONLY
    # preview candidate is never a production input. Held here because every
    # such stage passes this gate, both at launch and inside the stage.
    from factory.avatar import livepreview as _LP
    if stage in _LP.DOWNSTREAM_STAGES and isinstance(job, dict):
        try:
            _LP.require_production_inputs(repo_root, resolved, _LP.input_hashes(job), where=stage)
        except _LP.PreviewRefused as exc:
            raise SystemExit(f"REFUSED: {exc}")
    # a REGION_ONLY / focused eye-author packet is never an input to ANY stage: its marker travels with the bytes (so a copy outside builds/_dev is
    # still refused), every {path, sha256} pin and every pinned profile is followed, and a hash a recorded preview marks REGION_ONLY is refused by hash.
    if isinstance(job, dict):
        from factory.qa import packet_guard as _PG
        try:
            _PG.assert_job_inputs(job, what=f"{stage} job")
        except _PG.RegionOnlyRefused as exc:
            raise SystemExit(f"REFUSED: {exc}")
        for _h in sorted(_LP.input_hashes(job)):
            _why = _PG.sha_ruling_refusals(repo_root, resolved, _h) if stage in _LP.DOWNSTREAM_STAGES else (
                ["REGION_ONLY diagnostic packet (recorded by a preview of exactly these bytes)"] if _PG.sha_is_region_only(repo_root, resolved, _h) else [])
            if _why:
                raise SystemExit(f"REFUSED: {stage}: input {_h[:12]} is not an eligible production input: {'; '.join(_why)}")
    # a FAST_LOOP output (builds/_dev, FAST_LOOP.json) is never a downstream construction input
    if isinstance(job, dict) and job.get("construction_source") is not None:
        from factory.iterate import guard as _FG
        try:
            _FG.assert_inputs_certifiable(job["construction_source"], what=f"{stage} construction_source")
        except _FG.FastLoopRefused as exc:
            raise SystemExit(f"REFUSED: {exc}")
    if resolved != LORD_Z_PRODUCT and not LI._has_package(repo_root, resolved):
        from factory.avatar import project as P
        if P.tagged_avatar_authoring(job):
            raise SystemExit(f"REFUSED: {stage} declares avatar/Meshy authoring for {resolved!r} "
                             "without a PROJECT.json; register its writer and source-comparison obligation")
        return None
    label = "Lord Z" if resolved == LORD_Z_PRODUCT else f"{resolved!r}"
    # MANDATORY WHOLE-AVATAR BASELINE: eyes, hands, rigging, export, Unity and certification stages need a verified whole-avatar carrier and its human visual verdict
    from factory.avatar import carrier_baseline as _CB
    if _CB.stage_requires_baseline(stage, repo_root):
        try:
            _CB.authorize_stage(repo_root, resolved, stage, job=job, where=stage)
        except _CB.BaselineRefused as exc:
            raise SystemExit(f"REFUSED: {exc}")
    # THE ACTIVE MISSION must hold for this product: a stale appearance target, a plan bound to superseded authority, or a checkout/branch named for another product refuses authoring.
    # Applied where a project package carries the appearance policy (a product with an appearance policy has a defined mission); products without one keep the existing plan gates.
    from factory.avatar import active_mission as _AM
    try:
        import json as _json
        _pj = repo_root / "avatar-projects" / resolved / "PROJECT.json"
        if _pj.is_file() and "appearance_policy" in _json.loads(_pj.read_text("utf-8")):
            _AM.require_current(repo_root, resolved)
    except _AM.ActiveMissionRefused as exc:
        raise SystemExit(f"REFUSED: {stage}: {exc}")
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - an unknown mission is a refusal: an unreadable project file or a failing derivation never lets a stage continue (audit 2026-11-12 O1)
        raise SystemExit(f"REFUSED: {stage}: cannot establish the active mission of {resolved!r} ({type(exc).__name__}: {str(exc)[:200]}); "
                         "repair what could not be read before any writer runs")
    # APPEARANCE AUTHORITY: a writer job that touches appearance must bind the project's exact reviewed appearance candidate and may not substitute a motif, swatch, tile, scale or approximation.
    from factory.avatar import appearance_authority as _AA
    if isinstance(job, dict):
        try:
            _AA.require(repo_root, resolved, job, where=stage)
        except _AA.AppearanceAuthorityRefused as exc:
            raise SystemExit(f"REFUSED: {exc}")
    # GARMENT COVERAGE (factory-wide, Gary 2026-10-11): export, Unity, certification, promotion, release and human-test stages of a product with a garment policy need COMPLETED_GARMENT coverage;
    # a painted region, extracted shell, texture overlay or preserved legacy mesh never satisfies it.
    from factory.avatar import garment_construction as _GCN
    from factory.avatar import livepreview as _LPV
    try:
        _GCN.require_for_job(repo_root, resolved, stage, _LPV.input_hashes(job) if isinstance(job, dict) else set())
    except _GCN.GarmentCoverageRefused as exc:
        raise SystemExit(f"REFUSED: {exc}")
    # BODY FIRST, THEN THE OUTFIT IN LAYERS (Gary 2026-10-12): garment production needs BASE_APPROVED regions in the frozen base and a layer contract; covered-face removal is assembly-only
    from factory.avatar import build_order as _BO
    try:
        _BO.require_for_job(repo_root, resolved, stage, job if isinstance(job, dict) else None)
    except _BO.BuildOrderRefused as exc:
        raise SystemExit(f"REFUSED: {exc}")
    return _require_open_writer(stage, resolved, job, error, repo_root, label)


NO_PROOF = "the stage exited 0 and supplied no receipt/consumption proof"


def source_postflight(job, started) -> dict:
    """{verdict: PASS|FAIL, problems} for a Lord Z child that exited 0.

    Run HERE, at the boundary every Lord Z launch shares, from artifacts:
    the receipt the job names is only a pointer to a candidate and a proof,
    each re-hashed inside the staging (factory/qa/sourcegate.py). A geometry
    derivation that supplied no receipt fails; a READ_ONLY one consumes no
    source and is held to the no-blend rule only."""
    from factory.qa import sourcegate
    job = job if isinstance(job, dict) else {}
    staging = job.get("staging")
    if not staging:
        return {"verdict": "FAIL",
                "problems": ["the job names no staging: its output cannot be "
                             "located, so nothing it produced can be proved"]}
    receipt = None
    if job.get("derivation") != "READ_ONLY":
        # every derivation that writes supplies a receipt (geometry AND target
        # authoring); only READ_ONLY is held to the no-blend rule alone
        path = Path(job["receipt"]) if job.get("receipt") else None
        if path is None or not path.is_file():
            return {"verdict": "FAIL", "problems": [NO_PROOF]}
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return {"verdict": "FAIL",
                    "problems": [f"the receipt {path} is not readable JSON: {exc}"]}
    problems = sourcegate.postflight(job, receipt, staging, started=started)
    return {"verdict": "PASS" if not problems else "FAIL", "problems": problems}


def admit_registered_operation(repo_root, stage, product, passthrough, parent_path, child_path, *, returncode):
    """Admit this stage's operation to the canonical ledger when (and only when) the REVIEWED registry registers the stage. None for every other stage - which is every stage today,
    because the registry is empty. A registered stage that fails to admit is reported and turns `ok` false; the stage's own exit code is never read as admission."""
    from factory.qa import operation_ledger as OL
    kind = OL.registered_stage(repo_root, stage)
    if kind is None:
        return None
    flags = {}
    for name in ("--af-operation-record", "--af-operation-invocation"):
        if name in passthrough and passthrough.index(name) + 1 < len(passthrough):
            flags[name] = passthrough[passthrough.index(name) + 1]
    try:
        if returncode != 0:
            raise OL.LedgerRefused(f"the stage returned {returncode}; a failed stage is not admitted")
        if product is None or len(flags) != 2:
            raise OL.LedgerRefused("a registered operation stage needs a resolvable product and --af-operation-record / --af-operation-invocation")
        row = OL.admit_launched(repo_root, product, kind, record_path=repo_root / flags["--af-operation-record"], invocation_path=repo_root / flags["--af-operation-invocation"],
                                attestation_parent=parent_path, attestation_child=child_path)
        return {"admitted": True, "kind": kind, "event_id": row[0].get("event_id") if isinstance(row, tuple) and row and isinstance(row[0], dict) else None}
    except (OL.LedgerRefused, OSError, ValueError) as exc:
        return {"admitted": False, "kind": kind, "reason": str(exc)}


def run_stage(stage: str, passthrough=(), *, host: bool = False,
              timeout: int = DEFAULT_TIMEOUT, quiet: bool = False,
              repo_root: Path = REPO_ROOT, stage_dir=None,
              run_id=None, source_path=None) -> dict:
    """Run one stage inside a transaction this process owns.

    `stage_dir` is injectable ONLY so a test can point the host path at
    a trivial probe script and prove the child really receives the
    token. Production callers use the default; `census.launchers()`
    reads the module-level `STAGE_DIR`, which is what grants coverage,
    and an argument cannot widen that.
    """
    # AUTHORITY FIRST: before the stage resolves, the lease is taken, the
    # attestation directory exists or anything is spawned.
    from factory.avatar import project as P
    declared_job, _ = _declared_job(passthrough)
    if P.tagged_avatar_authoring(declared_job) and not _declared_product(declared_job, repo_root):
        raise SystemExit(f"REFUSED: {stage} declares avatar/Meshy authoring without a resolvable product; "
                         "register its PROJECT.json and source-comparison obligation")
    authority = require_lord_z_authority(stage, passthrough, repo_root)
    if authority is None:
        # every OTHER product with a project package is held to the same
        # open-plan/writer gate and the same postflight; a job naming no
        # packaged product stays ungated, as it always was
        declared = _declared_product(_declared_job(passthrough)[0], repo_root)
        if declared is not None and declared != LORD_Z_PRODUCT:
            authority = require_product_authority(stage, passthrough,
                                                  repo_root, declared)
    # the job the postflight judges is read HERE, before anything is
    # spawned -- never re-read after a child that could have rewritten it
    lord_z_job = (_declared_job(passthrough)[0] if authority is not None
                  else None)
    script = resolve_stage(stage, stage_dir)
    source_path = validate_source_binding(script, passthrough, source_path)
    started = time.time()

    # THE LEASE SPANS THE WHOLE SUBPROCESS. Not part of it: Blender's
    # open and its flush both happen outside the stage script's own
    # first and last lines.
    # ADOPTION OF ONE SHARED PROTOCOL, NOT A SECOND IMPLEMENTATION.
    # Token creation, PID correlation and the child's half all belong to
    # `attest.spawn_blender`; this launcher supplies only what is
    # task-specific -- which stage, which arguments, where the
    # attestation lands. The lease is still taken here because the
    # launcher is the only thing alive for the whole open-mutate-save
    # cycle, and `transaction_env()` inside the shared spawn still
    # refuses if it is not held.
    run_id = run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    preview_key = None
    try:  # records the pending operation only; the prior CURRENT preview is untouched
        from factory.avatar import livepreview
        _p = _declared_product(declared_job, repo_root)
        if _p is not None and isinstance(declared_job, dict) and declared_job.get("lineage_id"):
            preview_key = livepreview.note_writer_started(repo_root, _p, declared_job["lineage_id"], stage)
            # CAPACITY ONE: a read-only viewer never runs beside a Blender writer.
            blocked = [r for r in livepreview.release_blender_for_writer(repo_root, _p) if r["blocked"]]
            if blocked:
                raise SystemExit(f"REFUSED: {stage}: a live-preview viewer {blocked[0]['preview_id']} is still "
                                 "open and its recorded process identity could not be closed; close it, then retry")
    except SystemExit:
        raise
    except Exception:
        pass
    attest_dir = (repo_root / "builds" / "_attest" / "lb_qa" / stage /
                  run_id)
    attestation = None
    operation_admission = None
    with WriterLease(repo_root, holder=f"lb_qa:{stage}") as writer:
        if host:
            # HOST MODE IS NOT A BLENDER TRANSACTION. The stage spawns
            # its own Blender later, so there is no child of THIS
            # process to correlate against and the shared spawn does not
            # apply. `transaction_env()` still refuses without the
            # lease, so the token is real -- but nothing downstream
            # acknowledges it, and the result says so rather than
            # reporting a derived-looking field it did not derive.
            env = transaction_env()
            command = [sys.executable, str(script), *passthrough]
            proc = subprocess.run(command, capture_output=True, text=True,
                                  timeout=timeout, env=env)
            held = writer.held
            owner = env.get("AF_BLENDER_TRANSACTION")
        else:
            proc, parent_record, child_path = attest.spawn_blender(
                blender_exe=blender_exe(), script=script,
                args=list(passthrough), run_id=run_id,
                lane=f"lb_qa:{stage}", stage=stage,
                launcher="tools/lb_qa.py", source_path=source_path,
                out_dir=attest_dir, repo_root=repo_root, timeout=timeout,
                python_exit_code=PYTHON_EXIT_CODE)
            proc.stdout = proc.stdout_text
            proc.stderr = ""
            command = parent_record["command"]
            # DERIVED by correlating both halves, never asserted here.
            # These two fields used to read `writer.held` and the env
            # var this same process had just stamped -- a launcher
            # vouching for itself, which is precisely what a second
            # process cannot check.
            attestation = attest.verify_paths(
                attest_dir / f"{stage}.parent-attestation.json", child_path)
            held = attestation["lease_held_across_subprocess"]
            owner = attestation["transaction_owner"]
            # A REGISTERED operation stage is admitted to the canonical operation ledger HERE, inside the owned transaction (the lease is still held), by the launcher.
            # The attestation above is cooperative evidence only and the ledger is a workflow invariant, not a security boundary (same-user code is trusted).
            operation_admission = admit_registered_operation(
                repo_root, stage, _declared_product(declared_job, repo_root), passthrough, attest_dir / f"{stage}.parent-attestation.json", child_path,
                returncode=proc.returncode)

    elapsed = round(time.time() - started, 1)
    result = {"stage": stage, "script": script.as_posix(), "started": started,
              "mode": "host" if host else "blender",
              "returncode": proc.returncode, "seconds": elapsed,
              "run_id": run_id,
              # --- OWNERSHIP: was the subprocess safely supervised ---
              # THE SHARED VOCABULARY, not a private literal. Host mode
              # was spelling "UNPROVEN" here while `verify()` could only
              # emit PASS or FAIL -- two state machines wearing one
              # field name. They are one now.
              "transaction_attestation": (
                  attestation["transaction_attestation"] if attestation
                  else attest.UNPROVEN),
              "lease_held_across_subprocess": held,
              "transaction_owner": owner,
              "attestation": attestation,
              "attestation_is_derived": attestation is not None,
              "operation_admission": operation_admission,
              # --- EXECUTION: did the stage's work succeed -----------
              # Reported separately and on purpose. A stage can exit 17
              # on stale input inside a perfectly owned transaction, and
              # `ok` has never meant anything about supervision.
              "stage_returncode": proc.returncode,
              "stage_outcome": "PASS" if proc.returncode == 0 else "FAIL",
              "command": command,
              "source_path": (source_path.as_posix()
                              if source_path is not None else None),
              "ok": proc.returncode == 0 and not (operation_admission and not operation_admission.get("admitted"))}
    # --- CONSUMPTION: did a Lord Z stage prove what it consumed ----------
    # A zero exit code is the child's own claim. For Lord Z work the launch
    # succeeds only when the artifacts it left prove the bound work was
    # consumed; `stage_returncode` / `stage_outcome` stay the child's own.
    if authority is None:
        result["source_postflight"] = {"verdict": "NOT_APPLICABLE", "problems": []}
    elif proc.returncode != 0:
        result["source_postflight"] = {"verdict": "NOT_RUN", "problems": []}
    else:
        result["source_postflight"] = source_postflight(lord_z_job, started)
        if result["source_postflight"]["verdict"] != "PASS":
            result["ok"] = False
    from factory.qa import packet_guard as _PG
    if result["ok"] and _PG.marker_in_result(result):  # a stage result carrying a REGION_ONLY / focused marker is never a successful stage
        result["ok"] = False
        result["stage_outcome"] = "FAIL"
        result["region_only"] = True
    if not result["ok"] and not quiet:
        sys.stderr.write(proc.stdout[-6000:] + "\n")
        sys.stderr.write(proc.stderr[-6000:] + "\n")
    result["live_preview"] = _live_preview_after(declared_job, result, repo_root, source_path)
    if preview_key and not result["ok"]:
        try:
            livepreview.note_writer_failed(repo_root, _p, preview_key, f"stage exit {result['returncode']}")
        except Exception:
            pass
    return result


def _live_preview_after(job, result, repo_root, source_path):
    """Standing requirement: a meaningful result opens/refreshes the viewer.

    Best effort and read-only: a failure to open (or a viewer closed later)
    never changes `ok`, the receipt or any gate. Live visibility is not
    approval.
    """
    if not result["ok"] or not isinstance(job, dict) or not job.get("staging"):
        return {"state": "NOT_APPLICABLE"}
    try:
        from factory.avatar import livepreview
        product = _declared_product(job, repo_root)
        if product is None:
            return {"state": "NOT_APPLICABLE"}
        staging = Path(job["staging"])
        staging = staging if staging.is_absolute() else Path(repo_root) / staging
        out = livepreview.after_stage(repo_root, stage=result["stage"], staging=staging,
                                      product=product, source_path=source_path,
                                      started=result.get("started"))
        return out or {"state": "NO_RECEIPT"}
    except Exception as exc:  # never fails the stage
        return {"state": "AVAILABLE", "opened": False, "error": str(exc)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="lb_qa",
        description="Run a declared authoring/read-only QA stage inside "
                    "an owned capacity-1 Blender transaction.")
    parser.add_argument("stage", nargs="?",
                        help="bare module name in blender_scripts/authoring/")
    parser.add_argument("--host", action="store_true",
                        help="run as a host Python process instead of "
                             "inside Blender, for stages that spawn "
                             "their own Blender (beeruz_prerig_audit)")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--source",
        help="source .blend whose full hash is bound into both attestations")
    parser.add_argument("--list", action="store_true",
                        help="print the stages this launcher can run")
    args, passthrough = parser.parse_known_args(argv)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    if args.list:
        print(json.dumps({"stage_dir": STAGE_DIR.as_posix(),
                          "stages": stages()}, indent=2))
        return 0
    if not args.stage:
        parser.error("a stage is required (or --list)")

    result = run_stage(args.stage, passthrough, host=args.host,
                       timeout=args.timeout, quiet=args.quiet,
                       source_path=args.source)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
