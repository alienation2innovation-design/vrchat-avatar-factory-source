"""The orchestrator, and the one command Gary runs.

    factory vrchat status      observe and report. Changes nothing.
    factory vrchat plan        observe and say what it WOULD do.
    factory vrchat bootstrap   do it. Idempotent. Resumable.

WHY `bootstrap` REFUSES TO RUN FROM A CLAUDE SESSION

``factory.generation.netguard`` already refuses live egress when an
assistant session is driving, on a principle this repo has enforced
since AF-C1: *a sanctioned session cannot mint its own sanction.* That
rule was written for money. It applies at least as strongly to
installing software, elevating through UAC and signing into accounts.

So the execution path checks for the same session markers and refuses,
naming what to run instead. ``status`` and ``plan`` are always allowed,
because observing changes nothing. This is not politeness -- it is the
same lock, on the same door, for the same reason.

The consequence, stated plainly rather than discovered later: **Claude
builds and proves this capability; Gary runs it.** One command, from an
ordinary PowerShell, as many times as he likes.

WHAT COUNTS AS AN INTERRUPTION

Everything. A killed process, a closed window, a reboot, a UAC dialog
dismissed. The next run re-probes the machine and re-derives the plan,
so an interrupted step is simply outstanding again, and every step is
idempotent. Nothing is skipped because a file said it was done.
"""
from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path

from factory.vrchat import plan as planner
from factory.vrchat import probe as probes
from factory.vrchat import report as reporting
from factory.vrchat import steps as step_defs
from factory.vrchat import unitycli
from factory.vrchat import vpm as vpm_mod
from factory.vrchat.state import BootstrapState, RunLock, utc_now

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PINS = REPO_ROOT / "config" / "vrchat-environment.toml"

#: Same list netguard uses, and deliberately a copy rather than an
#: import: this module must keep refusing even if the generation
#: package is not installed.
SESSION_ENV_KEYS = (
    "GARY_OS_DEV_SESSION",
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SSE_PORT",
)

EXIT_OK = 0
EXIT_NOT_READY = 1
EXIT_USAGE = 2


class BootstrapRefused(RuntimeError):
    """Execution was refused. Carries every reason at once."""

    def __init__(self, reasons) -> None:
        self.reasons = tuple(reasons)
        super().__init__("; ".join(self.reasons))


def load_pins(path: Path | str = DEFAULT_PINS) -> dict:
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BootstrapRefused([f"cannot read {path}: {exc}"]) from None
    except tomllib.TOMLDecodeError as exc:
        raise BootstrapRefused(
            [f"{path} is not valid TOML: {exc}"]) from None
    pins = data.get("vrchat")
    if not isinstance(pins, dict):
        raise BootstrapRefused([f"{path} has no [vrchat] section"])
    for required in ("unity", "dotnet", "vpm", "project", "vcc", "state"):
        if required not in pins:
            raise BootstrapRefused(
                [f"{path} is missing [vrchat.{required}]"])
    return pins


def execution_refusals(env=None, modules=None) -> list[str]:
    """Why this process may not install anything. Empty means allowed."""
    env = os.environ if env is None else env
    modules = sys.modules if modules is None else modules
    reasons = []
    markers = [key for key in SESSION_ENV_KEYS if env.get(key)]
    if markers:
        reasons.append(
            "an assistant session is driving this process ("
            + ", ".join(markers)
            + "), and a session may not install software, elevate "
              "through UAC, or sign in on Gary's behalf. Run "
              "`af-vrchat.cmd bootstrap` from an ordinary PowerShell. "
              "`status` and `plan` work anywhere.")
    if "pytest" in modules:
        reasons.append(
            "a test session may not install software; use the fake "
            "runner, or mark the test live_install")
    return reasons


def _guard_frozen(repo_root: Path) -> dict:
    """All eight frozen Beeruz artefacts, before and after.

    Bootstrapping an environment has no business touching avatar
    milestones, which is exactly why it is proved rather than assumed.
    """
    import hashlib

    work = repo_root / "builds" / "_work" / "lord-beeruz"
    out: dict = {"checked": 0, "unchanged": True, "files": {}}
    if not work.is_dir():
        out["note"] = "no frozen work directory on this machine"
        return out

    def sha(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 22), b""):
                digest.update(chunk)
        return digest.hexdigest()

    for version in ("0.2.0-pc-retopo", "0.3.0-pc-rig", "0.4.0-pc-face"):
        manifest_path = work / version / "FROZEN.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for relative, entry in sorted(manifest["files"].items()):
            target = work / version / relative
            got = sha(target) if target.is_file() else None
            same = got == entry["sha256"]
            out["files"][f"{version}/{relative}"] = {
                "expected": entry["sha256"], "got": got, "match": same}
            out["checked"] += 1
            out["unchanged"] = out["unchanged"] and same
        # The approved 0.1.0 master is pinned INSIDE each freeze rather
        # than by a manifest of its own, and it is the artefact the whole
        # chain descends from. Walking only the manifests checks seven
        # files; the established guard in tools/lb_unity.py checks eight.
        master = manifest.get("master_0_1_0") or {}
        master_path = master.get("blend")
        master_sha = master.get("sha256")
        # Derived from the manifest, never written out here. `factory/`
        # is vendor-neutral by rule -- only the provider packages may
        # name a generator -- and the approved master's filename carries
        # the name of the service that produced it. Reading it at
        # runtime keeps the source clean AND means this keeps working if
        # a future master comes from somewhere else.
        key = f"0.1.0-master/{Path(master_path).name}" if master_path \
            else None
        if master_path and master_sha and key not in out["files"]:
            target = Path(master_path)
            got = sha(target) if target.is_file() else None
            same = got == master_sha
            out["files"][key] = {"expected": master_sha, "got": got,
                                 "match": same}
            out["checked"] += 1
            out["unchanged"] = out["unchanged"] and same
    return out


def observe(pins: dict, repo_root: Path, *, run=probes.run_command,
            which=None, exists=None, list_editors=None, env=None,
            network: bool = True,
            interrupted: bool = False) -> dict:
    """Probe everything, then verify the installer we may be about to run."""
    import shutil as _shutil

    found = probes.probe_all(
        pins, repo_root, run=run,
        which=_shutil.which if which is None else which,
        exists=exists, list_editors=list_editors, env=env,
        network=network, interrupted=interrupted)
    installer = found["vcc_installer"]
    if installer.present and installer.path:
        installer.detail["signature"] = probes.verify_installer_signature(
            installer.path, run=run)
        # A file whose signature will not verify is not a candidate,
        # whatever its filename says.
        if not installer.detail["signature"].get("trusted"):
            installer.satisfied = False
    return found


def run(command: str, *, pins_path: Path | str = DEFAULT_PINS,
        repo_root: Path = REPO_ROOT, execute: bool | None = None,
        runner=probes.run_command, env=None, modules=None,
        writer=print, exists=None, list_editors=None, which=None,
        machine_env=None,
        accept_module_eula: bool = False) -> tuple[int, dict]:
    """One entry point for status, plan and bootstrap."""
    pins = load_pins(pins_path)
    consent = None
    if accept_module_eula:
        # PER-RUN CONSENT. The pin stays false on disk; this applies to
        # this invocation and nothing else, so a later run cannot accept
        # licence terms Gary did not intend to accept again.
        pins = {**pins, "unity": {**pins["unity"],
                                  "accept_module_eula": True}}
        consent = {"module_eula": True,
                   "given_by": "--accept-module-eula (this run only)",
                   "at_utc": utc_now(),
                   "pin_unchanged": True}
    state_dir = repo_root / pins["state"]["dir"]
    state = BootstrapState(state_dir / "state.json")

    wants_execution = command == "bootstrap" if execute is None else execute
    refusals = execution_refusals(env=env, modules=modules) \
        if wants_execution else []

    frozen_before = _guard_frozen(repo_root)
    # The Unity CLI's release catalog and dry run reach Unity's
    # servers. A session may not make those calls on Gary's behalf, for
    # the same reason it may not install software -- so `status` and
    # `plan` from an assistant session report the editor as
    # undetermined instead of quietly going out to the network.
    seams = {"exists": exists, "list_editors": list_editors,
             "which": which, "env": machine_env,
             "network": not execution_refusals(env=env, modules=modules),
             # A previous editor install that WE cut off leaves a
             # partial download in the CLI's cache. Saying so here is
             # what turns the retry into `--resume` instead of another
             # 2.8 GB from the beginning.
             "interrupted": unitycli.was_interrupted(
                 state.data.get("history", []), "unity-editor",
                 probes.TIMEOUT_RETURNCODE)}
    found = observe(pins, repo_root, run=runner, **seams)
    module_eula = None if accept_module_eula else state.module_eula
    outstanding = planner.plan_steps(found, pins, repo_root,
                                     module_eula=module_eula)
    reasons = planner.blocking_reasons(found, pins)

    executed: list = []
    gate: dict | None = None

    if wants_execution and refusals:
        reasons = list(reasons) + refusals
    elif wants_execution:
        # ONE EXECUTION AT A TIME. A Unity Editor install takes tens of
        # minutes; a second bootstrap starting mid-download would set
        # two installers on the same editor directory, and neither could
        # tell that the other was working, because "not installed yet"
        # looks identical either way.
        lock = RunLock(state_dir / "run.lock")
        if not lock.acquire(mode=command):
            holder = lock.holder() or {}
            reasons = list(reasons) + [
                f"another bootstrap is already running here "
                f"(pid {holder.get('pid')}, started "
                f"{holder.get('since_utc')}). Refusing to start a "
                f"second installer against the same machine -- let it "
                f"finish, or close it and run this again."]
        else:
            try:
                state.begin_run(mode=command, argv=list(sys.argv[1:]))
                gate, executed, found, outstanding, reasons = _execute(
                    outstanding, pins, repo_root, state, runner, writer,
                    found, reasons, seams)
            finally:
                lock.release()

    summary = planner.summarise(found, outstanding, reasons)

    # A PERSISTED GATE THE CURRENT PLAN NO LONGER DEMANDS IS STALE, and
    # it clears itself. This used to require the plan to be completely
    # empty, which meant a gate written by an earlier, wrong design
    # survived every rerun and kept telling Gary to do something the
    # bootstrap no longer needs -- with no way out but deleting
    # state.json by hand. Re-planning is the authority on what is
    # outstanding; the checkpoint is a record, not a claim.
    if gate is None and state.gate is not None:
        wanted = {s.human_gate for s in outstanding if s.human_gate}
        if not outstanding or state.gate.get("gate") not in wanted:
            state.clear_gate()

    if accept_module_eula and found["unity"].detail.get(
            "android_module"):
        # Accepted, installed, done. The requirement is history.
        state.clear_module_eula()

    frozen_after = _guard_frozen(repo_root)
    frozen = {
        "before": frozen_before, "after": frozen_after,
        "unchanged_through_bootstrap": (
            frozen_before.get("files") == frozen_after.get("files")),
    }

    record = reporting.build_report(
        found=found, pins=pins, summary=summary, repo_root=repo_root,
        frozen=frozen, state_dir=state_dir,
        history=state.data.get("history", []),
        gate=gate or state.gate, executed=executed)

    # Attached BEFORE the report is written, or the file on disk would
    # disagree with what was printed -- and the file is the one Gary
    # keeps.
    record["deferred_steps"] = planner.deferred_steps(found, pins)
    if consent:
        record["consent"] = consent
    if state.module_eula:
        record["module_eula_required"] = state.module_eula

    if command != "plan":
        reporting.write_report(record, state_dir / "environment.json")
    if wants_execution:
        state.finish_run(summary)

    if command == "plan":
        record["planned_steps"] = [s.as_dict() for s in outstanding]

    return (EXIT_OK if summary["ready"] else EXIT_NOT_READY), record


def vpm_check(*, pins_path: Path | str = DEFAULT_PINS,
              repo_root: Path = REPO_ROOT,
              runner=probes.run_command, env=None, modules=None,
              exists=None, which=None, machine_env=None,
              execute: bool | None = None) -> tuple[int, dict]:
    """Prove -- on the real machine -- that this repo can run VPM.

    Three questions, in order, each one a prerequisite of the next:

      1. does the SELECTED .NET 8 host run at all?
      2. does `dotnet tool restore` bring the pinned VPM package down?
      3. does `dotnet tool run vpm --version` actually execute?

    Question 3 is the one App Control decides, and it is the reason this
    command exists as something Gary runs rather than something a test
    asserts. A mock can prove the argv is right; only this machine can
    prove Windows will run it.

    It restores a NuGet package, so it is execution, not observation,
    and it refuses from an assistant session for the same reason
    `bootstrap` does.

    NOTHING IS INSTALLED BEYOND THE PINNED TOOL, and Unity is never
    touched: a VPM that cannot run makes every later step meaningless,
    so this stops at the answer instead of pressing on.
    """
    pins = load_pins(pins_path)
    repo_root = Path(repo_root)
    state_dir = repo_root / pins["state"]["dir"]
    state_dir.mkdir(parents=True, exist_ok=True)
    log_path = state_dir / "vpm-check.log"

    wants_execution = True if execute is None else execute
    refusals = execution_refusals(env=env, modules=modules) \
        if wants_execution else []

    frozen_before = _guard_frozen(repo_root)
    seams = {"exists": exists, "list_editors": lambda: [],
             "which": which, "env": machine_env}
    found = observe(pins, repo_root, run=runner, **seams)

    manifest = vpm_mod.read_manifest(repo_root)
    record = {
        "schema": "lb-env1-vpm-check/1",
        "timestamp_utc": utc_now(),
        "pinned": {
            "package_id": pins["vpm"]["package_id"],
            "version": pins["vpm"]["version"],
            "package_source": pins["vpm"].get("package_source"),
            "manifest": pins["vpm"].get("manifest"),
        },
        "manifest": manifest,
        "dotnet": {
            "satisfied": found["dotnet"].satisfied,
            "path": found["dotnet"].path,
            "version": found["dotnet"].version,
            "selected_because":
                found["dotnet"].detail.get("selected_because"),
        },
        "checks": [],
        "refusals": list(refusals),
    }

    def note(name, ran, *, ok, note_text=""):
        entry = {"check": name, "ok": bool(ok),
                 "argv": list(ran.argv) if ran else [],
                 "cwd": ran.cwd if ran else None,
                 "returncode": ran.returncode if ran else None,
                 "stdout_tail": (ran.stdout or "")[-2000:] if ran else "",
                 "stderr_tail": (ran.stderr or "")[-2000:] if ran else ""}
        if ran is not None and ran.blocked:
            entry["blocked"] = ran.blocked
        if note_text:
            entry["note"] = note_text
        record["checks"].append(entry)
        if ran is not None:
            _log(log_path,
                 f"{name}: rc={ran.returncode} argv={' '.join(ran.argv)}")
        return entry

    if refusals:
        record["VPM_EXECUTION"] = "REFUSED"
        record["next_action"] = (
            "Run `.\\af-vrchat.cmd vpm-check` from an ordinary "
            "PowerShell. A session may not restore packages or install "
            "software on Gary's behalf.")
        return EXIT_NOT_READY, record

    if not manifest.get("present"):
        record["VPM_EXECUTION"] = "BLOCKED"
        record["why"] = manifest.get("why", "no local tool manifest")
        return EXIT_NOT_READY, record
    if not vpm_mod.manifest_matches_pin(manifest, pins):
        record["VPM_EXECUTION"] = "BLOCKED"
        record["why"] = (
            f"{manifest.get('path')} pins {manifest.get('package_id')} "
            f"{manifest.get('version')}, the environment pins "
            f"{pins['vpm']['package_id']} {pins['vpm']['version']}; "
            f"refusing to restore a version nobody chose")
        return EXIT_NOT_READY, record

    dotnet = found["dotnet"]
    if not dotnet.satisfied or not dotnet.path:
        record["VPM_EXECUTION"] = "BLOCKED"
        record["why"] = dotnet.detail.get(
            "why", "no .NET 8 SDK selected; run bootstrap first")
        return EXIT_NOT_READY, record

    child_env = probes.child_environment(dotnet, machine_env)

    # 1. the host itself
    ran = runner([dotnet.path, "--version"], env=child_env,
                 cwd=str(repo_root))
    entry = note("dotnet-host", ran, ok=ran.ok)
    if not ran.ok:
        record["VPM_EXECUTION"] = "BLOCKED"
        record["why"] = (
            "the selected .NET host itself would not run"
            + (" -- App Control refused it, which is a far larger "
               "finding than a blocked vpm" if ran.blocked else ""))
        record["frozen_masters"] = _frozen_pair(frozen_before, repo_root)
        return EXIT_NOT_READY, record

    # 2. the pinned restore
    ran = runner([dotnet.path, "tool", "restore"], env=child_env,
                 cwd=str(repo_root))
    note("tool-restore", ran, ok=ran.ok,
         note_text=f"restores {pins['vpm']['package_id']} "
                   f"{pins['vpm']['version']} named by "
                   f"{manifest.get('path')}")
    if not ran.ok:
        record["VPM_EXECUTION"] = "BLOCKED"
        record["why"] = ("`dotnet tool restore` failed; the pinned "
                         "package was not made available")
        record["frozen_masters"] = _frozen_pair(frozen_before, repo_root)
        return EXIT_NOT_READY, record

    # 3. the question App Control decides
    call = vpm_mod.local_tool_invocation(dotnet.path, repo_root)
    ran = runner(list(call.argv("--version")), env=child_env,
                 cwd=call.cwd)
    blocked = bool(ran.blocked) or (
        not ran.ok and vpm_mod.looks_policy_blocked(
            f"{ran.stdout}\n{ran.stderr}"))
    entry = note("tool-run-vpm", ran, ok=ran.ok and not blocked,
                 note_text=vpm_mod.MODE_WHY[vpm_mod.MODE_LOCAL_TOOL])
    entry["invocation"] = call.as_dict()

    record["frozen_masters"] = _frozen_pair(frozen_before, repo_root)

    if ran.ok and not blocked:
        record["VPM_EXECUTION"] = "USABLE"
        record["vpm_version"] = (ran.stdout or ran.stderr or "").strip()
        record["mode"] = vpm_mod.MODE_LOCAL_TOOL
        record["next_action"] = (
            "VPM runs. `.\\af-vrchat.cmd bootstrap` can now continue "
            "into Unity Hub and the pinned editor.")
        return EXIT_OK, record

    record["VPM_EXECUTION"] = "BLOCKED"
    if blocked and not ran.blocked:
        entry["blocked"] = vpm_mod.blocked_evidence(
            argv=list(ran.argv), cwd=ran.cwd, winerror=None,
            message="a child process was refused; see stderr",
            source="a child of the dotnet host, reported through stderr",
            stderr=f"{ran.stdout}\n{ran.stderr}")
    record["why"] = (
        "the pinned local tool would not execute on this machine"
        if blocked else
        "`dotnet tool run vpm` failed for a reason that is not a policy "
        "refusal; see the check's stderr")
    record["fallback"] = _vpm_fallback(pins, found, child_env, repo_root)
    record["next_action"] = (
        "This machine's App Control policy refuses the VPM package's "
        "code, not merely its apphost. The Avatar Factory will not "
        "weaken the policy. Unblocking this needs either an approved "
        "and signed VPM distribution, or an administrator adding a rule "
        "for it -- both decisions for whoever owns policy "
        "{0283ac0f-fff1-49ae-ada1-8a933130cad6}."
        if blocked else "See the failing check in this record.")
    return EXIT_NOT_READY, record


def _vpm_fallback(pins, found, child_env, repo_root) -> dict:
    """What is left when the SDK's own local-tool runner is refused.

    Only one honest answer, and it is written down rather than tried
    blind: the package is framework-dependent, so `dotnet <vpm.dll>` is
    the same officially supported execution model addressed directly.
    If the SDK's runner was refused because App Control blocks the
    package's MANAGED CODE, this changes nothing -- it is the same DLL.
    It is reported so the distinction is on the record, and it is
    version-pinned, out of a package cache, never a temp copy.
    """
    dll = vpm_mod.find_tool_dll(pins, child_env, exists=lambda p:
                                Path(p).is_file())
    out = {"considered": "dotnet <vpm.dll>",
           "official": True,
           "why": vpm_mod.MODE_WHY[vpm_mod.MODE_DOTNET_DLL],
           "resolved": dll}
    if not dll["found"]:
        out["verdict"] = (
            "the pinned entry-point DLL is not in any package cache, so "
            "this route cannot be pinned or reproduced here")
        return out
    out["argv"] = list(
        vpm_mod.dll_invocation(found["dotnet"].path, dll["path"]).prefix)
    out["verdict"] = (
        "available, and identical in substance: the same managed code "
        "through the same trusted host. If App Control refused the "
        "local tool it is refusing this code, and this route will not "
        "change that answer -- it is recorded so the difference between "
        "'the apphost is blocked' and 'the package is blocked' stays "
        "visible.")
    return out


def _frozen_pair(before: dict, repo_root: Path) -> dict:
    after = _guard_frozen(repo_root)
    return {"before": before, "after": after,
            "unchanged_through_check":
                before.get("files") == after.get("files")}


def _execute(outstanding, pins, repo_root, state, runner, writer, found,
             reasons, seams):
    """Run the plan until it is done or something needs a human."""
    executed: list = []
    log_path = repo_root / pins["state"]["dir"] / "bootstrap.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    _snapshot_existing(pins, repo_root, log_path)

    # RE-PLANNED AFTER EVERY STEP, not walked once.
    #
    # A step's argv carries the paths that were true when the plan was
    # derived, and installing something is precisely what makes them
    # untrue. `vpm-cli` puts vpm in the dotnet global tools directory,
    # which is not on this shell's PATH; a plan derived before that
    # would hand the next step the bare name `vpm` and it would not
    # resolve. Re-planning gives every step the absolute path the
    # observation just proved.
    #
    # Passing `env` is NOT sufficient on its own for this, and it is
    # worth being exact about why: on Windows, CreateProcess resolves
    # the executable name against the CALLING process's PATH, while the
    # environment block goes to the child. A tool that only appears in
    # the child's PATH is therefore still not launchable by bare name.
    # The absolute path is what actually works; the environment is what
    # the tool then needs once it is running.
    done: set = set()
    while outstanding:
        step = outstanding[0]
        if step.id in done:
            # It ran, it verified, and the planner still wants it.
            # Something disagrees with itself -- stop rather than spin.
            reasons = list(reasons) + [
                f"step `{step.id}` ran and verified but is still "
                f"outstanding; refusing to repeat it. See {log_path}."]
            break
        if step.human_gate:
            action = step_defs.GATE_ACTIONS.get(
                step.human_gate, "see the VRChat documentation")
            # The checkpoint is written BEFORE the stop, always.
            state.set_gate(step, action)
            _log(log_path, f"GATE {step.id}: {step.human_gate} -- {action}")
            return ({"step": step.id, "gate": step.human_gate,
                     "action": action, "since_utc": utc_now()},
                    executed, found, outstanding, reasons)

        # The step runs with the environment the CURRENT observation
        # implies: DOTNET_ROOT pointing at the dotnet actually selected,
        # and that directory plus the global tools directory in front of
        # PATH. This is what carries a freshly installed per-user SDK
        # into the very next step. `dotnet-install.ps1` prints
        #
        #     Adding to current process PATH: "...\\AppData\\Local
        #     \\Microsoft\\dotnet\\". Note: This change will not be
        #     visible if PowerShell was run as a child process.
        #
        # and it was not visible: the PATH edit died with the installer.
        # Handing the environment down explicitly is what survives, and
        # it touches nothing outside this process tree.
        child_env = probes.child_environment(found["dotnet"],
                                             seams.get("env"))
        writer(f"  -> {step.title}")
        _log(log_path, f"RUN  {step.id}: {' '.join(step.argv)}")
        if step.cwd:
            _log(log_path, f"CWD  {step.id}: {step.cwd}")
        if found["dotnet"].satisfied:
            _log(log_path,
                 f"ENV  {step.id}: DOTNET_ROOT="
                 f"{child_env.get('DOTNET_ROOT')}")
        # THE BUDGET COMES FROM THE STEP, not from the runner's
        # default. That default is five minutes, which is right for a
        # question and fatal for a download: it killed this very step
        # twice on 2026-08-31, at exactly 300 seconds, with 2.8 GB of
        # Unity Editor still to fetch.
        #
        # A long-running step also STREAMS. Forty minutes of silence is
        # indistinguishable from a hang, and an operator watching a
        # terminal deserves to see the thing is alive.
        heartbeat = pins.get("timeouts", {}).get("heartbeat_seconds")
        extra = {}
        if step.timeout is not None:
            extra["timeout"] = step.timeout
            _log(log_path,
                 f"BUDGET {step.id}: {step.timeout:.0f}s"
                 + (f", heartbeat {heartbeat}s" if step.stream and
                    heartbeat else ""))
        if step.stream:
            extra["on_line"] = _progress(log_path, writer, step.id)
            if heartbeat:
                extra["heartbeat"] = float(heartbeat)
                # An elevated step's output is in its capture file,
                # so that is where the heartbeat has to look. Only a
                # step that HAS one gets the reader -- an ordinary step
                # is still described by its own pipe.
                reader = _capture_progress(step)
                if reader is not None:
                    extra["progress"] = reader

        # An elevated step redirects into files, and PowerShell will
        # not create their directory for us -- `1> missing\dir\f.out`
        # raises and the command never runs. Make it here, unelevated,
        # so the evidence belongs to Gary rather than to Administrator.
        _prepare_capture(step)

        if step.action:
            ran = _perform(step, pins, repo_root, log_path)
        else:
            ran = runner(step.argv, env=child_env, cwd=step.cwd,
                         **extra)
        # AN ELEVATED STEP'S OUTPUT COMES BACK FROM FILES.
        # `Start-Process -Verb RunAs` opens a new console, so nothing
        # flows through our pipes -- which is exactly how a repair
        # reached Gary as a bare `rc 6` with empty stdout and stderr,
        # and cost a whole round trip to diagnose.
        ran = _recover_captured(step, ran)
        _log(log_path,
             f"EXIT {step.id}: {ran.returncode}\n"
             f"--- stdout ---\n{ran.stdout}\n"
             f"--- stderr ---\n{ran.stderr}")
        if not ran.ok and not ran.blocked:
            diagnosis = _diagnose(step, ran, found, runner, log_path,
                                 state)
            if diagnosis:
                executed_note = diagnosis
            else:
                executed_note = None
        else:
            executed_note = None
        if ran.returncode == probes.TIMEOUT_RETURNCODE:
            # Not a failure of the tool -- a decision of ours to stop
            # waiting. It is recorded distinctly because the retry is
            # different: `unity install` is offered `--resume`, and the
            # machine is re-probed first rather than blindly relaunched.
            _log(log_path,
                 f"TIMEOUT {step.id}: exceeded {step.timeout}s")
        if ran.blocked:
            # Windows refused to launch it. That is not a step that
            # failed, it is a step that was never allowed to start, and
            # the run stops here saying so rather than carrying on into
            # a Unity install that would need the same refused tool.
            _log(log_path,
                 f"BLOCKED {step.id}: {json.dumps(ran.blocked, indent=2)}")
            reasons = list(reasons) + [
                f"step `{step.id}` was refused by Windows App Control "
                f"before it could run: {ran.blocked.get('attempted')} "
                f"(WinError {ran.blocked.get('winerror')}). "
                f"{vpm_mod.GUIDANCE}"]
            executed.append({"step": step.id,
                             "returncode": ran.returncode,
                             "verified": False,
                             "blocked": ran.blocked})
            state.record_step(step, ran, verified=False)
            break

        # A FRESH OBSERVATION BEFORE ANYTHING ELSE, including after a
        # timeout. Whether the step finished, failed or was cut off, the
        # only thing that decides what happens next is the machine.
        found = observe(pins, repo_root, run=runner, **seams)
        verified = _verified(step, ran, found)
        state.record_step(step, ran, verified=verified)
        entry = {"step": step.id, "returncode": ran.returncode,
                 "verified": verified}
        if executed_note:
            entry["diagnosis"] = executed_note
        executed.append(entry)

        done.add(step.id)
        if not verified:
            # A STEP THAT EXITS 0 AND STILL FAILS ITS CHECK IS A
            # FAILURE, and it needs the same diagnosis as a non-zero
            # one. Live, `unity-editor-repair` returned 0 without
            # running Unity at all; because the diagnosis hung off the
            # exit code alone, nothing asked Unity what happened and no
            # licence gate appeared. The postcondition is the authority
            # on whether a step worked -- so it is the authority on
            # when to go looking for why it did not.
            if not executed_note and not ran.blocked:
                late = _diagnose(step, ran, found, runner, log_path,
                                 state)
                if late:
                    entry["diagnosis"] = late
            reasons = list(reasons) + [
                f"step `{step.id}` ({step.title}) exited "
                f"{ran.returncode} and did not satisfy its check. See "
                f"{log_path}."]
            break
        outstanding = planner.plan_steps(
            found, pins, repo_root, module_eula=state.module_eula)

    outstanding = planner.plan_steps(
        found, pins, repo_root, module_eula=state.module_eula)
    return None, executed, found, outstanding, reasons


def _perform(step, pins: dict, repo_root: Path, log_path: Path):
    """Run an internal repair, and report it exactly like a command.

    Same result shape, same log, same verification by re-probe. A repair
    that reported itself differently would be a repair nobody could
    audit.
    """
    from factory.vrchat.probe import Ran

    action = _ACTIONS.get(step.action)
    if action is None:
        return Ran((step.action or "?",), 2, "",
                   f"no such internal action: {step.action}")
    try:
        message = action(pins, repo_root)
    except OSError as exc:
        _log(log_path, f"ACTION {step.id}: failed -- {exc}")
        return Ran((step.action,), 1, "", str(exc))
    _log(log_path, f"ACTION {step.id}: {message}")
    return Ran((step.action,), 0, message, "")


def _adopt_nested_project(pins: dict, repo_root: Path) -> str:
    """Move <project>/<project> up to <project>. Nothing is deleted.

    Refuses if the outer directory holds anything besides the nested
    project. Being one level too deep is a path mistake; quietly
    discarding a file somebody put there would be a much worse one.
    """
    import shutil

    canonical = repo_root / pins["project"]["path"]
    nested = canonical / canonical.name
    if not (nested / "ProjectSettings").is_dir():
        raise OSError(f"no project to adopt at {nested}")

    strays = [p.name for p in canonical.iterdir()
              if p.name != canonical.name]
    if strays:
        raise OSError(
            f"{canonical} holds {strays} besides the nested project; "
            f"refusing to move anything until that is understood")

    staging = canonical.with_name(canonical.name + ".adopting")
    if staging.exists():
        raise OSError(f"{staging} already exists; a previous adoption "
                      f"did not finish, and it is not mine to clear")

    # Rename the outer out of the way, lift the real project into its
    # place, then remove the husk. Same volume, so each step is a
    # rename rather than a copy, and nothing is ever deleted before its
    # replacement is in place.
    canonical.rename(staging)
    (staging / canonical.name).rename(canonical)
    shutil.rmtree(staging, ignore_errors=True)
    return f"adopted {nested} -> {canonical}"


#: Internal repairs, by the name a Step carries.
_ACTIONS = {
    step_defs.ACTION_ADOPT_NESTED: _adopt_nested_project,
}


def _capture_progress(step):
    """A heartbeat that reads the file, for output the pipe never sees."""
    out_path = step.detail.get("captured_stdout")
    if not out_path:
        return None

    def describe() -> str:
        return unitycli.describe_progress(
            unitycli.read_captured(out_path))

    return describe


def _prepare_capture(step) -> None:
    """Make somewhere for an elevated step to write, before it runs."""
    for key in ("captured_stdout", "captured_stderr"):
        path = step.detail.get(key)
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)


def _recover_captured(step, ran):
    """Fill an elevated step's empty streams from the files it wrote."""
    from factory.vrchat.probe import Ran

    out_path = step.detail.get("captured_stdout")
    err_path = step.detail.get("captured_stderr")
    if not out_path and not err_path:
        return ran
    stdout = ran.stdout or unitycli.read_captured(out_path)
    stderr = ran.stderr or unitycli.read_captured(err_path)
    return Ran(ran.argv, ran.returncode, stdout, stderr,
               blocked=ran.blocked, cwd=ran.cwd)


def _diagnose(step, ran, found: dict, runner, log_path: Path, state):
    """Ask Unity what just went wrong, and act on a licence answer.

    `unity doctor --tail` is Unity's own record, and it is how the rc-6
    licence requirement was found after the elevated wrapper swallowed
    the output. Capturing it here makes that automatic rather than a
    thing somebody has to think of.
    """
    cli = found.get("unity_cli")
    if cli is None or not cli.satisfied or not cli.path:
        return None

    doctor = runner([cli.path, *unitycli.doctor_tail_argv()])
    lines = unitycli.redact_doctor(doctor.stdout)
    if lines:
        _log(log_path, "DIAGNOSIS {}: unity doctor --tail\n  {}".format(
            step.id, "\n  ".join(lines[-25:])))

    haystack = (ran.stdout, ran.stderr, "\n".join(lines))
    if not unitycli.needs_module_eula(*haystack):
        return {"unity_log_tail": lines[-25:]}

    # Unity stopped for module licence terms. Record it so the NEXT run
    # raises the gate instead of running the same install to be told the
    # same thing.
    resolved = (cli.detail.get("module_resolution") or {})
    evidence = {
        "message": unitycli.eula_message(*haystack),
        "subject": unitycli.eula_subject(resolved),
        "step": step.id,
    }
    state.note_module_eula(evidence)
    _log(log_path,
         f"MODULE-EULA {step.id}: {evidence['message']}")
    return {"unity_log_tail": lines[-25:], "module_eula": evidence}


def _verified(step, ran, found: dict) -> bool:
    """Did the step actually achieve what it exists to achieve?

    The finest available postcondition wins. `verifies_detail` exists
    because "the component is satisfied" is the wrong question for the
    Android module step: the editor is ALREADY satisfied when it runs,
    so checking that would report success for a step that changed
    nothing, get it re-planned, and trip the loop guard -- the
    `vpm-templates` defect one step further on.
    """
    if step.verifies_detail:
        component, key = step.verifies_detail
        return bool(found[component].detail.get(key))
    if step.verifies:
        return found[step.verifies].satisfied
    return ran.ok


def _progress(log_path: Path, writer, step_id: str):
    """Send a long step's output to the log AND the terminal, live."""
    def emit(stream: str, line: str) -> None:
        _log(log_path, f"..   {step_id} [{stream}] {line}")
        writer(f"     {line}")
    return emit


def _snapshot_existing(pins: dict, repo_root: Path, log_path: Path) -> None:
    """Copy any existing VPM/VCC project state before touching it.

    Cheap insurance. If a resolve goes wrong, the manifest that was
    there a moment ago is still on disk.
    """
    import shutil

    project = repo_root / pins["project"]["path"]
    manifest = project / "Packages" / "vpm-manifest.json"
    if not manifest.is_file():
        return
    backup_dir = repo_root / pins["state"]["dir"] / "snapshots"
    backup_dir.mkdir(parents=True, exist_ok=True)
    target = backup_dir / f"vpm-manifest.{utc_now().replace(':', '')}.json"
    shutil.copy2(manifest, target)
    _log(log_path, f"SNAPSHOT {manifest} -> {target}")


def _log(path: Path, message: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"[{utc_now()}] {message}\n")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="factory vrchat",
        description="Inspect, bootstrap or repair the VRChat creator "
                    "environment, then prove it.")
    parser.add_argument(
        "command",
        choices=("status", "plan", "bootstrap", "vpm-check"))
    parser.add_argument("--pins", default=str(DEFAULT_PINS))
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--json", action="store_true",
                        help="machine-readable only, no human summary")
    parser.add_argument(
        "--accept-module-eula", action="store_true",
        help="accept Unity's module licence terms for THIS RUN ONLY "
             "(passes Unity's own --accept-eula). Nothing is accepted "
             "without it, and the config pin is not changed.")
    args = parser.parse_args(argv)

    try:
        if args.command == "vpm-check":
            code, record = vpm_check(pins_path=args.pins,
                                     repo_root=Path(args.repo_root))
        else:
            code, record = run(
                args.command, pins_path=args.pins,
                repo_root=Path(args.repo_root),
                accept_module_eula=args.accept_module_eula)
    except BootstrapRefused as exc:
        print(json.dumps({"VRCHAT_ENVIRONMENT": "BLOCKED",
                          "refusals": list(exc.reasons)}, indent=2))
        return EXIT_USAGE

    if args.json:
        print(json.dumps(record, indent=2, sort_keys=True))
        return code

    print(json.dumps(record, indent=2, sort_keys=True))
    for line in reporting.module_eula_lines(record):
        print(line)
    if args.command == "vpm-check":
        for line in reporting.vpm_check_lines(record):
            print(line)
        return code
    for line in reporting.human_lines(record):
        print(line)
    if args.command == "plan":
        for step in record.get("planned_steps", []):
            gate = f"  [gate: {step['human_gate']}]" if step["human_gate"] \
                else ("  [UAC]" if step["requires_elevation"] else "")
            print(f"  {step['id']:<24} {step['title']}{gate}")
        # Known to be needed, not yet describable. Leaving
        # these out entirely would read as "not needed".
        for step in record.get("deferred_steps", []):
            print(f"  {step['id']:<24} {step['title']}"
                  f"  [deferred]")
            print(f"  {'':<24} {step['why']}")
        print()
    return code
