"""Measure an avatar's MOTION, into the evidence `certify-motion` reads.

    python tools/lb_motion.py measure lord-zyvrax
    python tools/lb_motion.py measure lord-zyvrax --artifact Android

WHY A DRIVER AND NOT A BLENDER COMMAND LINE. The generation a
certificate is issued against is the sha256 of the master the sweeps
were measured on, and a certificate whose evidence carries a different
one is refused. Typing the blend path on a command line makes that
binding depend on the operator pointing at the right file; here the
promoted master is RESOLVED from the same pointer the build manifest
cites, hashed, and the hash is what stamps every report. There is no
argument that can make the two disagree.

WHAT IT REFUSES. A blend whose bytes do not hash to what the pointer
records. That is the whole point: measuring the wrong file and
labelling the result with the right generation is worse than not
measuring at all, because the evidence then looks current.

NEGATIVE CONTROLS ARE COLLECTED, NOT INVENTED. `certify-motion` will
not issue a certificate unless every gate that names a build it is
known to fail still fails it. Those builds are the superseded masters
and the published Quest tiers, and their measured facts already exist
in `c9_verify.json`. This driver copies them into the evidence
directory under the names the gates use; it never computes them, and a
control it cannot find stays absent rather than being filled in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
from factory.supervisor import attest  # noqa: E402
from factory.supervisor.lease import (  # noqa: E402
    WriterLease, transaction_env)
sys.path.insert(0, str(REPO_ROOT))

from factory.avatar import certify as certify_mod  # noqa: E402
from factory.avatar import manifest as manifest_mod  # noqa: E402
from factory.avatar import parity as parity_mod  # noqa: E402
from factory.motion import certificate as cert_mod  # noqa: E402
from factory.motion import runs as runs_mod  # noqa: E402
from factory.motion.gates import GATE_LIBRARY  # noqa: E402
from factory.blender_locator import locate_blender  # noqa: E402

RUNNER = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
          / "run_sweeps.py")

#: Where the facts each negative control needs already live. The gates
#: name these builds in their `fails_on`; `c9_verify` measured all of
#: them in one run, against the same code, which is what makes the
#: comparison meaningful.
CONTROL_SOURCE = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
                  / "0.9.0-pc-corrected" / "c9_verify.json")

#: Committed synthetic control fixtures ({control_tag, control_facts}).
SYNTHETIC_CONTROLS = (REPO_ROOT / "tests" / "fixtures" / "motion"
                      / "no-webbing-control.json",)

#: `c9_verify` records a build under one name and some gates name it
#: under another. Mapping them here rather than renaming either keeps
#: both records readable: the gate says which build it was written
#: against, and the evidence says what it measured.
CONTROL_ALIASES = {
    "pc_corrected_published": ("pc_corrected(published)",),
}


def platform_of(artifact: str) -> str:
    """The `platform_builds` key an artifact's descriptor lives under.

    `master` and the Windows derivative both read the manifest as
    written, which `for_platform` calls `pc`. Resolved through the
    factory's own advertised-to-build map so this file does not become
    a second place that knows the platform names.
    """
    key = parity_mod.ADVERTISED_TO_BUILD.get(artifact)
    return key or "pc"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_master(repo_root: Path, manifest: dict,
                   require_manifest_blend=True) -> dict:
    """The promoted master, its generation, and proof they agree.

    Resolved through the SAME provenance block the build manifest
    cites, so this driver and `certify-motion` cannot end up looking
    at two different files. The master IS the pointer's file
    (`check_source` has already hashed it against the pointer's
    claim); with `require_manifest_blend` the manifest's
    `blend_source` must be that same file, which is the rule for
    measuring the master. A `--blend` measurement of a candidate does
    not need the manifest to name the master -- while a candidate is
    under test the manifest names the candidate, as it must for Unity
    to assemble it -- so that check is skipped there and the pointer's
    own file is what the candidate is compared against.
    """
    provenance = parity_mod.provenance_block(manifest)
    link = parity_mod.check_source(repo_root, provenance)
    generation = link.get("generation")
    if not generation:
        raise SystemExit(
            "REFUSED: the SOURCE link resolves no generation, so "
            "there is nothing to stamp this evidence with: "
            + (link.get("why") or "no reason recorded"))
    pointer_blend = repo_root / link["declared"]
    if require_manifest_blend:
        blend = repo_root / manifest["avatar"]["blend_source"]
        if not blend.is_file():
            raise SystemExit(f"REFUSED: no master blend at {blend}")
        measured = sha256_file(blend)
        if measured != link.get("source_sha256"):
            raise SystemExit(
                f"REFUSED: {blend} hashes to {measured[:12]} but the "
                f"master pointer records "
                f"{str(link.get('source_sha256'))[:12]}. Measuring one "
                f"file and stamping the evidence with another build's "
                f"generation is worse than not measuring at all.")
    else:
        blend, measured = pointer_blend, link["source_sha256"]
    return {"blend": blend, "sha256": measured,
            "generation": generation, "link": link}


def collect_controls(out_dir: Path) -> dict:
    """The facts each named control build measured, copied not computed.

    A control that is not on disk stays ABSENT. `check_negative_controls`
    then reports the gate as undemonstrated, which is the true state:
    nothing here may invent a number for a build nobody measured.
    """
    if not CONTROL_SOURCE.is_file():
        return {"written": None, "controls": [],
                "why": f"{CONTROL_SOURCE} is absent"}
    data = json.loads(CONTROL_SOURCE.read_text(encoding="utf-8"))
    facts = data.get("facts") or {}
    controls = {}
    for name, block in sorted(facts.items()):
        controls[name] = block
        for alias in CONTROL_ALIASES.get(name, ()):
            controls[alias] = block
    # SYNTHETIC CONTROLS, committed with their construction. A gate whose
    # failing build never existed (no build in this lineage is webbed) is
    # demonstrated by a fixture that names how it was made and what it read.
    for fixture in SYNTHETIC_CONTROLS:
        if fixture.is_file():
            doc = json.loads(fixture.read_text(encoding="utf-8"))
            if doc.get("control_tag") and isinstance(doc.get("control_facts"), dict):
                controls[doc["control_tag"]] = doc["control_facts"]
    # PER-CONTROL PROVENANCE, recorded beside the facts and never inside
    # them. A control's numbers were measured under some finger-curl driver
    # (or none) on some blend (present or not); the certificate reports
    # which gates are demonstrated by a control measured under the CURRENT
    # driver and which lean on a legacy or unre-measurable one. The record
    # changes no verdict: `certificate.issue` strips it before the
    # controls are evaluated.
    provenance = control_provenance(
        sorted(controls), data, {
            "source_file": CONTROL_SOURCE,
            "fixtures": SYNTHETIC_CONTROLS})
    controls_out = dict(controls)
    controls_out[PROVENANCE_KEY] = provenance
    path = out_dir / "negative-controls.json"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(controls_out, indent=2, sort_keys=True)
                     + "\n")
    return {"written": path.as_posix(),
            "controls": sorted(controls),
            "provenance": provenance,
            "source": CONTROL_SOURCE.as_posix()}


#: The reserved key under which `collect_controls` stores provenance inside
#: negative-controls.json. `factory.motion.certificate.PROVENANCE_KEY` is the
#: same string and `issue` removes it before evaluating anything.
PROVENANCE_KEY = cert_mod.PROVENANCE_KEY

#: The driver every hand fact in `c9_verify.json` was measured under: it
#: predates hand-curl-driver/2 (commit 99bd661a), so it is the original
#: distance-to-wrist election.
LEGACY_DRIVER = "distance_to_wrist"

#: Controls that exist on disk (or existed) but are NOT in c9_verify, so
#: `collect_controls` does not supply them. Recorded so a gate that leans on
#: one says so instead of silently reading as "never had a control".
KNOWN_UNSUPPLIED_CONTROLS = {
    "pc_wave3_c15_solved": {
        "blend": "builds/_work/lord-beeruz/1.7.0-pc-wave3/c15_solved.blend",
        "gates": ["no_digit_interpenetration"],
        "why": "not in c9_verify.json, so collect_controls never supplies "
               "it",
    },
}

#: What a RE-MEASURE under each driver found, where one was made. Cited, not
#: computed here: the numbers are the curl-driver lane's
#: (builds/_work/arm-v4-lanes/curl-driver/SUMMARY.json, controls/). A control
#: whose current-driver value no longer trips its gate does not demonstrate
#: that gate under the current driver, whatever `fails_on` records.
REMEASURED = {
    ("no_digit_interpenetration", "pc_wave3_c15_solved"): {
        "legacy_driver_value": 2, "current_driver_value": 0,
        "fires_under_current_driver": False,
        "evidence": "builds/_work/arm-v4-lanes/curl-driver/controls/"
                    "pc_wave3_c15_solved.{distance_to_wrist,"
                    "anatomical_flexion}"},
    ("posed_deformation_spike", "pc_corrected(published)"): {
        "legacy_driver_value": 183.488, "current_driver_value": 12.30,
        "fires_under_current_driver": False,
        "evidence": "the recorded 183.488 is the REST stray-edge figure; "
                    "the posed spike re-measures 12.30 mm under both "
                    "drivers (limit 20)"},
    ("posed_deformation_spike", "pc_corrected_published"): {
        "legacy_driver_value": 183.488, "current_driver_value": 12.30,
        "fires_under_current_driver": False,
        "evidence": "alias of pc_corrected(published)"},
}


def _sha_or_none(path):
    try:
        return sha256_file(Path(path)) if Path(path).is_file() else None
    except OSError:
        return None


def _rel(path):
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except (ValueError, OSError):
        return Path(path).as_posix()


def control_provenance(names, c9_data, sources) -> dict:
    """One provenance record per control the certificate will see, plus one
    per KNOWN control that is not supplied.

    A record says: which driver the recorded numbers came from, whether the
    control can be re-measured (its blend is on disk), the blend and its
    sha256, the source file and its sha256, and which driver-dependent gates
    it stands behind. Nothing here is computed from geometry.
    """
    builds = (c9_data or {}).get("builds") or {}
    source_file = sources["source_file"]
    source_sha = _sha_or_none(source_file)
    fixture_names = {}
    for fixture in sources.get("fixtures") or ():
        if Path(fixture).is_file():
            doc = json.loads(Path(fixture).read_text(encoding="utf-8"))
            if doc.get("control_tag"):
                fixture_names[doc["control_tag"]] = (
                    Path(fixture), doc.get("scratch_copy"),
                    doc.get("scratch_copy_sha256"))
    records = {}

    def gates_for(control):
        return sorted(name for name, gate in GATE_LIBRARY.items()
                      if control in gate.fails_on
                      and name in cert_mod.DRIVER_DEPENDENT_GATES)

    for name in names:
        if name in fixture_names:
            fixture, scratch, scratch_sha = fixture_names[name]
            blend = REPO_ROOT / scratch if scratch else None
            present = bool(blend and blend.is_file())
            records[name] = {
                "control": name, "kind": "synthetic",
                "driver": "driver_independent",
                "driver_dependent_gates": gates_for(name),
                "source_file": _rel(fixture),
                "source_sha256": _sha_or_none(fixture),
                "blend": scratch, "blend_present": present,
                "blend_sha256_recorded": scratch_sha,
                "remeasurable": present}
            continue
        c9_name = name
        for canonical, aliases in CONTROL_ALIASES.items():
            if name in aliases:
                c9_name = canonical
        blend = builds.get(c9_name)
        present = bool(blend and Path(blend).is_file())
        records[name] = {
            "control": name, "kind": "recorded_build",
            "driver": LEGACY_DRIVER,
            "driver_dependent_gates": gates_for(name),
            "source_file": _rel(source_file),
            "source_sha256": source_sha,
            "blend": (Path(blend).as_posix() if blend else None),
            "blend_present": present,
            "blend_sha256": _sha_or_none(blend) if present else None,
            "remeasurable": present}
    for name, known in KNOWN_UNSUPPLIED_CONTROLS.items():
        if name in records:
            continue
        blend = REPO_ROOT / known["blend"]
        records[name] = {
            "control": name, "kind": "recorded_build", "supplied": False,
            "driver": LEGACY_DRIVER,
            "driver_dependent_gates": list(known["gates"]),
            "why": known["why"], "source_file": None,
            "source_sha256": None, "blend": known["blend"],
            "blend_present": blend.is_file(),
            "blend_sha256": _sha_or_none(blend),
            "remeasurable": blend.is_file()}
    for (gate, control), found in REMEASURED.items():
        if control in records:
            records[control].setdefault("remeasured", {})[gate] = found
    return {"schema": "af-control-provenance/1",
            "legacy_driver": LEGACY_DRIVER, "records": records}


def evidence_dir_for(repo_root: Path, avatar_id: str, artifact: str,
                     target_sha: str, master_sha: str) -> Path:
    """Where evidence for *target_sha* may be written.

    EVIDENCE IS NAMED FOR WHAT IT MEASURED. `resolve_master` already
    refuses to measure one file and stamp it with another build's
    generation -- "worse than not measuring at all". The `--blend`
    override used to walk straight past that: it measured whatever it
    was handed, then wrote the numbers into the MASTER's evidence
    directory under the master's sha and generation. A later reader saw
    one build's geometry filed under another build's name, and nothing
    in the record said so.

    So the artifact directory is reserved for the artifact. Anything
    else lands in a directory named for its own content hash, which
    cannot collide and cannot be mistaken for the master.
    """
    base = certify_mod.motion_evidence_dir(repo_root, avatar_id, artifact)
    if target_sha == master_sha:
        return base
    return certify_mod.candidate_evidence_dir(repo_root, avatar_id, target_sha,
                                              artifact)


def _anatomy_avatar_id(repo_root: Path, manifest: dict, avatar_id: str) -> str:
    """The avatar id whose anatomy contract these sweeps load: the token
    itself when a contract is named for it or an identity contract claims it,
    otherwise the id of the contract the manifest DECLARES (never a guess:
    no declaration, or one that is not a file, leaves the token and the
    sweeps refuse as before)."""
    from factory.motion import contracts as contracts_mod
    resolved = contracts_mod.resolve_anatomy_id(repo_root, avatar_id)
    if resolved["matched_as"] not in ("unclaimed", "refused") \
            and resolved.get("avatar_id"):
        return resolved["avatar_id"]
    declared = (manifest.get("rig") or {}).get("anatomy_contract")
    path = Path(repo_root) / declared if declared else None
    if path is None or not path.is_file():
        return avatar_id
    return json.loads(path.read_text(encoding="utf-8")).get("avatar_id") or avatar_id


def sweep_identity(repo_root: Path, manifest: dict,
                   avatar_id: str) -> dict:
    """The CANDIDATE and the ANATOMY, kept apart and checked.

    `avatar_id` is the candidate lineage; its own manifest is
    `manifests/<avatar_id>.json` and its descriptor (eye_look) governs
    the eyes. The anatomy avatar is a different thing -- the contract
    the manifest declares -- and used to be handed to the sweeps in the
    candidate's place, so the eye sweep loaded the anatomy avatar's
    manifest. Refuses (SystemExit, message names both sides) when the
    manifest is not the lineage's, or when the anatomy loaded is not
    the contract the manifest declares.
    """
    from factory.motion import contracts as contracts_mod
    from factory.motion import sweep as sweep_mod

    anatomy_avatar = _anatomy_avatar_id(repo_root, manifest, avatar_id)
    resolved = contracts_mod.resolve_anatomy_id(repo_root, anatomy_avatar)
    path = Path(resolved["path"])
    if not path.is_file():
        raise SystemExit(
            f"REFUSED: no anatomy contract at {path} for "
            f"{anatomy_avatar!r} (candidate {avatar_id!r}).")
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        checked = sweep_mod.check_sweep_identity(
            manifest, avatar_id, anatomy_avatar, anatomy_path=path,
            anatomy_contract=data)
    except sweep_mod.SweepConfigError as exc:
        raise SystemExit(str(exc))
    checked["manifest_path"] = manifest_mod.manifest_path(
        repo_root, avatar_id)
    return checked


def _drop_empty_run(out_dir) -> None:
    """A refused attempt produced no evidence: do not leave an empty run directory that reads as a failed run."""
    try:
        if not any(Path(out_dir).iterdir()):
            Path(out_dir).rmdir()
    except OSError:
        pass


def measure(repo_root: Path, avatar_id: str, artifact="master",
            armature=None, timeout=3600, blend=None,
            reference=None, run_id=None) -> dict:
    manifest = manifest_mod.load(
        manifest_mod.manifest_path(repo_root, avatar_id), repo_root)
    master = resolve_master(repo_root, manifest,
                            require_manifest_blend=blend is None)
    target = Path(blend) if blend else master["blend"]
    if not target.is_file():
        raise SystemExit(f"REFUSED: no blend to measure at {target}")
    target_sha = sha256_file(target)
    measuring_master = target_sha == master["sha256"]
    base_dir = evidence_dir_for(repo_root, avatar_id, artifact,
                                target_sha, master["sha256"])
    # RESOLVED BEFORE THE LEASE IS TAKEN, as it always was. This is not
    # the toml read the other launchers do: `locate_blender()` version-
    # PROBES the pinned Blender by running it, and that probe has no
    # business happening inside the capacity-1 window.
    blender = locate_blender().exe.as_posix()
    # STAMPED WITH THE GENERATION OF THE BYTES MEASURED. A candidate's
    # reports used to carry the MASTER's generation while sitting in a
    # directory named for the candidate's hash; `certify-motion
    # --candidate` then refused every one of them as measured on the
    # wrong generation, correctly. The stamp is the candidate's own.
    from factory.avatar import ledger as ledger_mod
    generation = (master["generation"] if measuring_master
                  else ledger_mod.generation_id(target_sha))
    # THE ANATOMY IS THE ONE THE MANIFEST DECLARES. A test lineage (e.g.
    # lord-z-arm-v4) is not its own product and no contract is named for
    # it; `certify-motion` already joins it through the manifest's
    # `rig.anatomy_contract`, and the sweeps must measure against the SAME
    # anatomy, so the launcher passes that contract's own avatar id.
    identity = sweep_identity(repo_root, manifest, avatar_id)
    sweep_avatar = identity["anatomy_avatar"]
    # A FRESH, IMMUTABLE RUN DIRECTORY. A rerun used to overwrite the
    # files an earlier certificate had been issued from (Gary,
    # 2026-09-29: "overwritten master evidence cannot silently support
    # old claims"). `create_run` refuses an existing run directory; the
    # earlier run stays exactly as it was and `CURRENT-RUN.json` moves
    # only when this run finishes ok.
    base_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_id or runs_mod.new_run_id()
    out_dir = runs_mod.create_run(base_dir, run_id)
    # THE CANDIDATE TRAVELS SEPARATELY FROM THE ANATOMY: --lineage and
    # --manifest name the candidate (its descriptor governs the eyes),
    # --anatomy-avatar names the contract.
    stage_args = ["--blend", str(target),
                  "--anatomy-avatar", sweep_avatar,
                  "--lineage", avatar_id,
                  "--manifest", str(identity["manifest_path"]),
                  "--out", str(out_dir),
                  "--generation", generation]
    if armature:
        stage_args += ["--armature", armature]

    # THE ELBOW IS SCORED ABOUT THE CANDIDATE'S AUTHORED HINGE. A manifest that declares `arm_mechanics` (the approved-arm process evidence)
    # binds one: it is verified here (the whole chain, lineage, and that THIS blend is the verified candidate/derivative) and sealed into the run
    # directory, and the sweep re-validates it against the blend it actually opens. Verification failing REFUSES the run: there is no fallback to
    # the contract's generic local axis for a candidate that has an authored hinge. A manifest with no `arm_mechanics` is unchanged.
    if manifest.get("arm_mechanics"):
        from factory.motion import elbowhinge
        try:
            binding = elbowhinge.bind_candidate_hinge(repo_root, manifest, target_sha)
        except elbowhinge.HingeBindingError as exc:
            _drop_empty_run(out_dir)
            raise SystemExit(f"REFUSED: the candidate-bound elbow hinge cannot be established: {exc}")
        hinge_dir = out_dir / "_hinge"          # a subdirectory: `certify.load_sweeps` globs only the run directory itself
        hinge_dir.mkdir(parents=True, exist_ok=True)
        binding_path = hinge_dir / "elbow-hinge-binding.json"
        binding_path.write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        stage_args += ["--hinge-binding", str(binding_path), "--hinge-binding-sha256", binding["binding_sha256"]]

    # A DERIVATIVE IS SCORED AGAINST THE MASTER'S COUNTS. Defaulted
    # rather than required, because forgetting it would silently score
    # a Quest reduction against itself and report that it kept 100% of
    # its own digits -- the exact reading `digit_density` exists to
    # refuse. A master has no reference and passes none.
    if artifact != "master" and reference is None:
        reference = (runs_mod.effective_dir(certify_mod.motion_evidence_dir(
            repo_root, avatar_id, "master")) / "facts.json")
    if reference:
        stage_args += ["--reference", str(reference)]

    # WHICH PLATFORM'S DESCRIPTOR TO READ. The PC shell and the Quest
    # shell are different objects with different names, and asking the
    # eye survey for the wrong one returns `missing_object` -- zero
    # samples, and seven eye gates UNMEASURED on a derivative whose
    # eyes are present and correct.
    platform = platform_of(artifact)
    stage_args += ["--platform", platform]

    # SCORED AGAINST A MOBILE TIER, or not. Read from the manifest's
    # own `platform_builds.<platform>.mobile` block rather than from a
    # list of platform names here: the manifest is what declares that
    # a build targets a mobile ceiling, and a second list would be a
    # second place to forget.
    mobile = ((manifest.get("platform_builds") or {})
              .get(platform) or {}).get("mobile")
    if artifact != "master" and mobile:
        stage_args += ["--mobile-budget"]

    started = time.time()
    # ADOPTION OF THE SHARED PROTOCOL, not a second implementation.
    # Token creation, PID correlation, the child's half and the timing
    # window belong to `attest.spawn_blender`; this launcher supplies
    # only what is task-specific. The lease is still taken here because
    # the launcher is the only thing alive for the whole
    # open-mutate-save cycle, and the shared spawn's `transaction_env()`
    # still refuses if it is not held.
    # NOT THE EVIDENCE DIRECTORY ITSELF. `certify.load_sweeps` globs
    # `*.json` in out_dir and would read an attestation half as a
    # malformed sweep; a subdirectory is invisible to that non-recursive
    # glob.
    attest_dir = out_dir / "_attest"
    lease = WriterLease(REPO_ROOT, holder=f"lb_motion:{artifact}")
    try:
        lease.acquire()
    except BaseException:
        # A refused attempt produced no evidence: do not leave an empty run
        # directory that reads as a failed run (25 of them accumulated while
        # a retry loop waited for the lease).
        try:
            if not any(out_dir.iterdir()):
                out_dir.rmdir()
        except OSError:
            pass
        raise
    try:
        ran, parent_record, child_path = attest.spawn_blender(
            blender_exe=blender, script=RUNNER, args=stage_args,
            run_id=run_id, lane=f"lb_motion:{artifact}",
            stage="run_sweeps", launcher="tools/lb_motion.py",
            # THE BLEND ACTUALLY MEASURED, not the master pointer's --
            # the same file `target_sha` was taken from, so the child's
            # independent hash is of the file this run opened.
            source_path=target,
            out_dir=attest_dir, repo_root=REPO_ROOT, timeout=timeout,
            python_exit_code=17)
        ran.stdout = ran.stdout_text
        ran.stderr = ""
    finally:
        lease.release()
    # DERIVED from both halves. Ownership never reads the return code: a
    # stage can exit 17 on stale input inside a perfectly owned
    # transaction, and calling that unowned would erase the fact that
    # the safety mechanism worked.
    attestation = attest.verify_paths(
        attest_dir / "run_sweeps.parent-attestation.json", child_path)
    command = parent_record["command"]
    elapsed = round(time.time() - started, 1)

    log = out_dir / "run_sweeps.log"
    log.write_text(
        f"$ {' '.join(command)}\nrc={ran.returncode} "
        f"seconds={elapsed}\n--- stdout ---\n{ran.stdout}\n"
        f"--- stderr ---\n{ran.stderr}\n", encoding="utf-8")

    announced = None
    if "<<<LBMOTION>>>" in ran.stdout:
        chunk = ran.stdout.split("<<<LBMOTION>>>", 1)[1]
        announced = json.loads(chunk.split("<<<END>>>", 1)[0])

    controls = collect_controls(out_dir) if announced else None
    ok = ran.returncode == 0 and announced is not None
    closed = runs_mod.finalize_run(
        base_dir, out_dir, run_id, REPO_ROOT, target_sha,
        target_kind="master" if measuring_master else "candidate",
        avatar_id=avatar_id, artifact=artifact, ok=ok,
        extra={"generation": generation, "returncode": ran.returncode,
               "blend": target.as_posix()})
    return {
        "evidence_base": base_dir.as_posix(),
        "run_manifest": closed["manifest_path"],
        "run_manifest_sha256": closed["manifest_sha256"],
        "run_is_current": closed["current"],
        "stage": "lb_motion.measure",
        "avatar": avatar_id,
        "artifact": artifact,
        "blend": target.as_posix(),
        "generation": master["generation"],
        #: THE SHA OF WHAT WAS ACTUALLY HASHED. Previously this copied
        #: the master pointer's sha even when `--blend` measured
        #: something else entirely.
        "source_sha256": target_sha,
        "measured_is_master": measuring_master,
        "master_sha256": master["sha256"],
        "evidence_dir": out_dir.as_posix(),
        "sweep_identity": {k: (str(v) if isinstance(v, Path) else v)
                           for k, v in identity.items()},
        "returncode": ran.returncode,
        "seconds": elapsed,
        "log": log.as_posix(),
        "ok": ok,
        "negative_controls": controls,
        "announced": announced,
        "run_id": run_id,
        # --- OWNERSHIP: was the subprocess safely supervised ---
        "transaction_attestation": attestation["transaction_attestation"],
        "transaction_owner": attestation["transaction_owner"],
        "lease_held_across_subprocess":
            attestation["lease_held_across_subprocess"],
        "attestation_is_derived": True,
        "attestation": attestation,
        # --- EXECUTION: did the stage work succeed -------------
        "stage_returncode": ran.returncode,
        "stage_outcome": "PASS" if ran.returncode == 0 else "FAIL",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["measure"])
    parser.add_argument("avatar")
    parser.add_argument("--artifact", default="master")
    parser.add_argument("--armature")
    parser.add_argument("--blend",
                        help="measure THIS blend instead of the "
                             "promoted master. For a derivative, "
                             "whose bytes are not the master's.")
    parser.add_argument("--reference",
                        help="the master's facts.json. Defaults to "
                             "this avatar's master evidence for any "
                             "artifact that is not the master.")
    parser.add_argument("--run-id",
                        help="name the fresh run directory (default: UTC "
                             "timestamp + random suffix). An existing run "
                             "id is REFUSED; runs are never overwritten.")
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args(argv)

    result = measure(REPO_ROOT, args.avatar, args.artifact,
                     args.armature, args.timeout, args.blend,
                     args.reference, run_id=args.run_id)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
