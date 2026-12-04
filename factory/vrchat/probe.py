"""Observe the machine. Change nothing.

Every probe here is read-only and takes an injectable runner, exactly
like ``factory.blender_locator.locate_blender``'s ``version_probe=``.
That is what lets the whole test matrix -- clean machine, missing .NET,
incompatible Unity, broken packages -- run without installing anything
or touching a real registry.

TWO RULES THIS MODULE KEEPS.

**Absent is a fact, not an error.** A missing Unity Hub is the normal
state of a clean machine and must be reported calmly so the planner can
act on it. Only a component that is present *and wrong* is a refusal,
and that refusal names expected against found.

**Nothing is inferred from a filename.** The VCC installer's version
comes from its own version resource and its trust from its Authenticode
signature, not from the digits someone put in the filename.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from factory.vrchat import unitycli
from factory.vrchat import vpm as vpm_mod

#: What a runner gives back. Deliberately not subprocess.CompletedProcess:
#: a fake in a test should be three obvious fields, not a stdlib object.
@dataclass(frozen=True)
class Ran:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    #: Set when the OS refused to LAUNCH the program -- an App Control
    #: / Code Integrity block, not a program that ran and failed. The
    #: difference matters: a non-zero exit is the tool talking to us,
    #: this is Windows declining to let it speak at all.
    blocked: dict | None = None
    cwd: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def as_dict(self) -> dict:
        out = {"argv": list(self.argv), "returncode": self.returncode,
               "stdout_tail": self.stdout[-2000:],
               "stderr_tail": self.stderr[-2000:]}
        if self.cwd:
            out["cwd"] = self.cwd
        if self.blocked:
            out["blocked"] = self.blocked
        return out


Runner = Callable[[Sequence[str]], Ran]
Which = Callable[[str], "str | None"]


#: Returned when Windows refuses to launch a program at all. Distinct
#: from 127 (not found) and from anything a real program would exit
#: with, so no caller can mistake a policy refusal for a tool's opinion.
BLOCKED_RETURNCODE = 126


#: Returned when a program was launched and then killed for taking too
#: long. Distinct from every other outcome, because "it was still
#: working when we shot it" and "it failed" call for different answers.
TIMEOUT_RETURNCODE = 124

#: The default budget, and it is a PROBE budget. Five minutes is right
#: for `winget list`, `vpm --version` and `unity --help`. It is
#: catastrophically wrong for a download, and applying it to one is
#: exactly how two Unity Editor installs were killed at 09:23:40 and
#: 09:53:00 on 2026-08-31, each after precisely 300 seconds, with 2.8 GB
#: still to fetch. Steps carry their own budget; see
#: `[vrchat.timeouts]` in config/vrchat-environment.toml.
PROBE_TIMEOUT = 300.0


def run_command(argv: Sequence[str], *, timeout: float | None = None,
                env=None, cwd=None, on_line=None,
                heartbeat: float | None = None,
                progress=None, watchdog=None) -> Ran:
    """The real runner. Never called from a unit test.

    ``watchdog(proc)`` (streaming path; given, it forces that path) is polled about once a second while the child runs and may stop it: it is how a caller
    ends a process that is sitting on a dialog (tools/runtime_probe/unity_run.LogWatchdog).  It does the stopping itself; this function only stops waiting.

    ``env`` is how a freshly installed per-user .NET reaches the step
    that needs it. The installer's own PATH edit dies with its process;
    passing the environment down explicitly is what survives.

    ``cwd`` is how a repo-owned local tool manifest stays in scope: the
    .NET SDK finds `.config/dotnet-tools.json` by walking UP from the
    working directory, so an invocation that does not say where it is
    running is an invocation that may silently use the wrong manifest.

    ``timeout`` defaults to the PROBE budget. A step that downloads
    gigabytes passes its own, because five minutes is a sane bound on a
    question and an absurd one on a 2.8 GB install.

    ``on_line`` turns this from "wait, then find out" into a running
    commentary: each line is delivered as it arrives, and with
    ``heartbeat`` set a synthetic line is emitted whenever the child has
    been quiet that long. Forty minutes of silence is indistinguishable
    from a hang, and the operator watching the terminal deserves better
    than that.

    NO OSError ESCAPES THIS FUNCTION. That is the whole reason it is
    written out rather than being a one-line wrapper. When Windows App
    Control refused `vpm.exe`, `subprocess.run` raised straight through
    a probe, out of the orchestrator, and printed a Python traceback at
    Gary -- losing the log line, the checkpoint, and any chance of
    saying what had actually happened. A refusal is evidence. It is
    caught here, shaped, and returned like any other result.

    THE ENCODING IS UTF-8 AND ERRORS ARE REPLACED, explicitly, because
    `text=True` alone means "the machine's locale encoding" -- cp1252
    here. Unity's own module listing contains bytes cp1252 cannot
    decode, and the decode raises INSIDE subprocess's reader thread,
    where nothing can catch it: the command appears to succeed and its
    entire output vanishes. A tool's output is evidence; a wrapper that
    silently drops it for having an accent in it is a wrapper that
    lies.
    """
    argv = [str(a) for a in argv]
    cwd = str(cwd) if cwd is not None else None
    timeout = PROBE_TIMEOUT if timeout is None else timeout

    if on_line is not None or watchdog is not None:
        return _run_streaming(argv, timeout=timeout, env=env, cwd=cwd,
                              on_line=on_line or (lambda *_: None), heartbeat=heartbeat,
                              progress=progress, watchdog=watchdog)
    try:
        proc = subprocess.run(argv, capture_output=True, text=True,
                              encoding="utf-8", errors="replace",
                              timeout=timeout, env=env, cwd=cwd)
    except FileNotFoundError:
        return Ran(tuple(argv), 127, "", f"not found: {argv[0]}",
                   cwd=cwd)
    except subprocess.TimeoutExpired:
        return Ran(tuple(argv), TIMEOUT_RETURNCODE, "",
                   f"timed out after {timeout}s", cwd=cwd)
    except OSError as exc:
        # Everything else the OS can say about "I will not start this":
        # App Control / Code Integrity (WinError 4551 here, 577, 1260),
        # and any other launch failure. Reported, never raised.
        winerror = getattr(exc, "winerror", None)
        message = str(exc)
        return Ran(
            tuple(argv), BLOCKED_RETURNCODE, "", message, cwd=cwd,
            blocked=vpm_mod.blocked_evidence(
                argv=argv, cwd=cwd, winerror=winerror, message=message,
                source=f"the executable this process launched directly: "
                       f"{argv[0]}"))
    return Ran(tuple(argv), proc.returncode, proc.stdout or "",
               proc.stderr or "", cwd=cwd)


def _run_streaming(argv: list, *, timeout: float, env, cwd, on_line,
                   heartbeat: float | None, progress=None, watchdog=None) -> Ran:
    """Same contract as `run_command`, but it talks while it works.

    stdout and stderr are read by SEPARATE threads and kept apart. They
    could have been merged into one pipe for a third of the code, and
    then every piece of evidence this repo has built on the difference
    between "the tool said" and "the tool complained" would have been
    quietly destroyed.

    THERE IS NO IDLE KILL HERE, and that is a decision rather than an
    omission. A CLI whose stdout is a pipe rather than a terminal may
    buffer, or print nothing at all until it finishes. Killing a working
    2.8 GB download because it had been quiet for a while would be the
    same bug this function exists to fix, wearing a better disguise. The
    bound is wall-clock and generous; the heartbeat is how a human can
    see it is alive.
    """
    import threading

    out_lines: list = []
    err_lines: list = []
    # Written by the reader threads, read by the waiter. A float
    # assignment is atomic under the GIL, and the worst a torn read
    # could do is delay one heartbeat by a beat.
    last_output = [time.monotonic()]

    def pump(stream, sink, name):
        try:
            for raw in stream:
                line = raw.rstrip("\n")
                sink.append(line)
                last_output[0] = time.monotonic()
                try:
                    on_line(name, line)
                except Exception:                       # noqa: BLE001
                    # A logging callback must never be able to kill the
                    # install it is only reporting on.
                    pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    try:
        proc = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            bufsize=1, env=env, cwd=cwd)
    except FileNotFoundError:
        return Ran(tuple(argv), 127, "", f"not found: {argv[0]}", cwd=cwd)
    except OSError as exc:
        winerror = getattr(exc, "winerror", None)
        message = str(exc)
        return Ran(
            tuple(argv), BLOCKED_RETURNCODE, "", message, cwd=cwd,
            blocked=vpm_mod.blocked_evidence(
                argv=argv, cwd=cwd, winerror=winerror, message=message,
                source=f"the executable this process launched directly: "
                       f"{argv[0]}"))

    readers = [
        threading.Thread(target=pump, args=(proc.stdout, out_lines,
                                            "stdout"), daemon=True),
        threading.Thread(target=pump, args=(proc.stderr, err_lines,
                                            "stderr"), daemon=True),
    ]
    for reader in readers:
        reader.start()

    started = time.monotonic()
    timed_out = False
    while True:
        try:
            proc.wait(timeout=_next_wake(heartbeat))
            break
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        if watchdog is not None:
            try:
                if watchdog(proc):
                    proc.wait(timeout=60)
                    break
            except Exception:                           # noqa: BLE001
                pass                                    # a broken watchdog never changes the run it watches
        if timeout is not None and now - started > timeout:
            timed_out = True
            proc.kill()
            proc.wait()
            break
        if heartbeat and now - last_output[0] >= heartbeat:
            last_output[0] = now
            # WHAT THE PIPE SEES IS NOT WHAT IS HAPPENING. An
            # elevated step redirects into files, so the pipe stays
            # empty and a healthy 1.7 GB install reports `0 lines so
            # far` for as long as it runs. `progress` is how the caller
            # reports what it can actually see.
            note = ""
            if progress is not None:
                try:
                    note = progress() or ""
                except Exception:                       # noqa: BLE001
                    note = ""
            if not note:
                note = (f"{len(out_lines) + len(err_lines)} "
                        f"lines so far")
            try:
                on_line("heartbeat",
                        f"still running ({int(now - started)}s "
                        f"elapsed, {note})")
            except Exception:                           # noqa: BLE001
                pass

    for reader in readers:
        reader.join(timeout=5.0)

    stdout = "\n".join(out_lines)
    stderr = "\n".join(err_lines)
    if timed_out:
        note = f"timed out after {timeout}s"
        return Ran(tuple(argv), TIMEOUT_RETURNCODE, stdout,
                   f"{stderr}\n{note}".strip(), cwd=cwd)
    return Ran(tuple(argv), proc.returncode, stdout, stderr, cwd=cwd)


def _next_wake(heartbeat: float | None) -> float:
    """How long to sleep before looking at the clock again."""
    return min(heartbeat, 1.0) if heartbeat else 1.0


@dataclass
class Found:
    """One component, as observed.

    ``present`` and ``satisfied`` are different questions. A Unity
    editor can be present and not satisfy the pin; a .NET runtime can be
    present while the SDK the CLI needs is not.
    """
    name: str
    present: bool = False
    satisfied: bool = False
    version: str | None = None
    path: str | None = None
    detail: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)
    #: The environment the winning route was PROVED to work under,
    #: carried so later invocations cannot run under conditions the
    #: probe never tested. DELIBERATELY NOT IN `detail` AND NEVER
    #: SERIALISED: it is a copy of the whole user environment, and the
    #: readiness record is a file Gary shares. `as_dict` omits it by
    #: construction rather than by a scrub that has to be remembered.
    runtime_env: dict | None = None

    def as_dict(self) -> dict:
        return {"name": self.name, "present": self.present,
                "satisfied": self.satisfied, "version": self.version,
                "path": self.path, "detail": self.detail}


# =====================================================================
# .NET SDK
# =====================================================================

_SDK_LINE = re.compile(r"^(\d+)\.(\d+)\.(\d+[^\s\[]*)\s+\[(.+)\]\s*$")

DOTNET_EXE = "dotnet.exe"


def _dedupe(paths) -> list:
    """Preserve order, drop repeats, compare the way Windows does."""
    seen, out = set(), []
    for item in paths:
        if not item:
            continue
        key = os.path.normcase(os.path.normpath(str(item)))
        if key in seen:
            continue
        seen.add(key)
        out.append(str(item))
    return out


def dotnet_candidates(env=None, *, which: Which | None = None,
                      exists: Callable[[str], bool] | None = None) -> list:
    """Every dotnet this machine might have. Exhaustive, not ranked.

    Order here carries NO priority -- selection is by capability, in
    :func:`probe_dotnet`. This function only has to fail to miss one.

    The per-user locations are not optional extras. ``dotnet-install.ps1``
    -- the official script, and the one this bootstrap runs because it
    needs no administrator -- installs to
    ``%LOCALAPPDATA%\\Microsoft\\dotnet`` and says so in its own output:

        Adding to current process PATH: "C:\\Users\\...\\AppData\\Local
        \\Microsoft\\dotnet\\". Note: This change will not be visible if
        PowerShell was run as a child process.

    That note is the entire defect this function exists to fix. The
    installer succeeded, exited 0, and put a working SDK 8.0.424 on the
    machine -- and the PATH it advertised died with its own process, so
    the next probe still saw only the Program Files dotnet, which has a
    .NET 6 runtime and no SDK at all.
    """
    env = os.environ if env is None else env
    exists = exists if exists is not None else (lambda p: Path(p).is_file())
    out = []

    root = env.get("DOTNET_ROOT")
    if root:
        out.append(str(Path(root) / DOTNET_EXE))

    # EVERY PATH entry, not merely the first match. A runtime-only
    # install earlier on PATH must not hide a real SDK later on it.
    for entry in (env.get("PATH") or "").split(os.pathsep):
        entry = entry.strip().strip('"')
        if entry:
            out.append(str(Path(entry) / DOTNET_EXE))

    if which is not None:
        out.append(which("dotnet"))

    local = env.get("LOCALAPPDATA")
    if local:
        out.append(str(Path(local) / "Microsoft" / "dotnet" / DOTNET_EXE))
    profile = env.get("USERPROFILE")
    if profile:
        out.append(str(Path(profile) / ".dotnet" / DOTNET_EXE))
    for key in ("ProgramFiles", "ProgramFiles(x86)"):
        base = env.get(key)
        if base:
            out.append(str(Path(base) / "dotnet" / DOTNET_EXE))

    return [p for p in _dedupe(out) if exists(p)]


def _parse_sdks(text: str) -> list:
    sdks = []
    for line in (text or "").splitlines():
        match = _SDK_LINE.match(line.strip())
        if match:
            sdks.append({
                "version": f"{match.group(1)}.{match.group(2)}."
                           f"{match.group(3)}",
                "major": int(match.group(1)),
                "location": match.group(4),
            })
    return sdks


def _per_user_dotnet_present(env=None, exists=None) -> bool:
    """Has a per-user installer already put a dotnet on this machine?"""
    env = os.environ if env is None else env
    exists = exists if exists is not None else (lambda p: Path(p).is_file())
    places = []
    local = env.get("LOCALAPPDATA")
    if local:
        places.append(Path(local) / "Microsoft" / "dotnet" / DOTNET_EXE)
    profile = env.get("USERPROFILE")
    if profile:
        places.append(Path(profile) / ".dotnet" / DOTNET_EXE)
    return any(exists(str(p)) for p in places)


def probe_dotnet(pins: dict, *, run: Runner = run_command,
                 which: Which = shutil.which,
                 exists: Callable[[str], bool] | None = None,
                 env=None) -> Found:
    """Find a dotnet that ACTUALLY HAS the pinned SDK. Not the first one.

    SELECTION IS BY CAPABILITY, NEVER BY POSITION. Every candidate is
    asked ``--list-sdks`` and the answer decides; being first on PATH
    earns nothing. This machine is the reason: ``C:\\Program Files
    \\dotnet\\dotnet.exe`` is first on PATH and carries a .NET 6
    runtime with no SDK whatsoever, while the SDK 8.0.424 that the
    bootstrap had just successfully installed sat in
    ``%LOCALAPPDATA%\\Microsoft\\dotnet`` where nothing was looking.
    The old probe called ``which("dotnet")``, asked that one executable,
    and reported the install had failed when it had in fact worked.

    Every candidate examined and every SDK it reported are recorded, so
    the choice can be audited rather than trusted.
    """
    wanted = int(pins["dotnet"]["sdk_major"])
    found = Found("dotnet-sdk", detail={"required_major": wanted})
    candidates = dotnet_candidates(env, which=which, exists=exists)
    found.detail["candidates_examined"] = candidates
    found.present = bool(candidates)

    if not candidates:
        found.detail["why"] = (
            "no dotnet executable found on PATH, under DOTNET_ROOT, or "
            "in any known per-user or Program Files location")
        found.detail["per_user_attempted"] = _per_user_dotnet_present(
            env, exists)
        return found

    examined, best = [], None
    for exe in candidates:
        ran = run([exe, "--list-sdks"])
        found.evidence.append(ran)
        sdks = _parse_sdks(ran.stdout)
        examined.append({"exe": exe,
                         "sdks": [s["version"] for s in sdks],
                         "returncode": ran.returncode})
        matching = [s for s in sdks if s["major"] == wanted]
        if not matching:
            continue
        # Highest patch of the pinned MAJOR line. The pin is a line, not
        # a patch, so Microsoft's servicing updates are welcome here.
        top = sorted(matching, key=lambda s: _version_key(s["version"]))[-1]
        if best is None or _version_key(top["version"]) > \
                _version_key(best[1]["version"]):
            best = (exe, top)

    found.detail["examined"] = examined
    found.detail["any_sdk_anywhere"] = any(e["sdks"] for e in examined)

    if best is None:
        seen = sorted({int(v.split(".")[0])
                       for e in examined for v in e["sdks"]})
        if seen:
            found.detail["why"] = (
                f"no .NET {wanted}.x SDK on this machine; the "
                f"{len(candidates)} dotnet executable(s) found report "
                f"SDK majors {seen}")
        else:
            found.detail["why"] = (
                f"{len(candidates)} dotnet executable(s) found and not "
                f"one reports an SDK; a runtime cannot run "
                f"`dotnet tool install`")
        # Has the per-user installer already had its turn without
        # producing what we need? Without this the planner would keep
        # choosing the same script forever and the winget fallback would
        # be unreachable code.
        found.detail["per_user_attempted"] = _per_user_dotnet_present(
            env, exists)
        return found

    exe, sdk = best
    found.satisfied = True
    found.path = exe                       # THE SELECTED EXECUTABLE
    found.version = sdk["version"]
    found.detail["sdk_dir"] = sdk["location"]
    found.detail["dotnet_root"] = str(Path(exe).parent)
    found.detail["selected_because"] = (
        f"it reports SDK {sdk['version']}, which satisfies the pinned "
        f"major {wanted}")
    return found


def global_tools_dir(env=None) -> str:
    """Where ``dotnet tool install --global`` puts its executables.

    Deliberately NOT derived from DOTNET_ROOT: the global tools path
    follows the CLI home (``DOTNET_CLI_HOME``, else the user profile),
    so a dotnet living in LOCALAPPDATA still installs its tools under
    ``%USERPROFILE%\\.dotnet\\tools``.
    """
    env = os.environ if env is None else env
    home = env.get("DOTNET_CLI_HOME") or env.get("USERPROFILE") \
        or str(Path.home())
    return str(Path(home) / ".dotnet" / "tools")


def child_environment(dotnet: Found, env=None) -> dict:
    """The environment a bootstrap step runs in. Never the user's own.

    A copy, with ``DOTNET_ROOT`` set to the SELECTED dotnet and both
    that directory and the global tools directory prepended to PATH.
    Nothing here writes to the registry, calls ``setx``, or changes
    anything outside this process tree -- the whole problem being fixed
    is that a PATH edit which does not outlive its own process is
    invisible, and the answer to that is to pass the environment down
    explicitly, not to start editing the machine.
    """
    out = dict(os.environ if env is None else env)
    if not dotnet.satisfied or not dotnet.path:
        return out
    root = str(Path(dotnet.path).parent)
    out["DOTNET_ROOT"] = root
    parts = [root, global_tools_dir(out)]
    parts += (out.get("PATH") or "").split(os.pathsep)
    out["PATH"] = os.pathsep.join(_dedupe(parts))
    return out


def _version_key(text: str) -> tuple:
    parts = re.split(r"[.\-+]", str(text))
    key = []
    for part in parts:
        key.append((0, int(part)) if part.isdigit() else (1, part))
    return tuple(key)


# =====================================================================
# VPM CLI
# =====================================================================

_VPM_VERSION = re.compile(r"(\d+\.\d+\.\d+[^\s]*)")


def _try_invocation(inv, run, *, child_env=None) -> tuple:
    """Run `<invocation> --version` and say what happened. Never raises.

    Returns (ran, version, blocked). `blocked` is set when Windows
    refused the launch outright OR when a child of ours was refused and
    said so on stderr -- two different mechanisms, one meaning.

    EVERY ROUTE IS TRIED UNDER THE ENVIRONMENT IT WOULD REALLY RUN IN.
    That is not a detail. The global apphost resolves its framework from
    the DEFAULT .NET location unless DOTNET_ROOT says otherwise, and on
    this machine the default location holds only a .NET 6 runtime while
    the SDK 8 sits per-user. Probed bare, the shim answers

        You must install or update .NET to run this application.
        .NET location: C:\\Program Files\\dotnet\\

    and probed with DOTNET_ROOT it answers `0.1.28`. A probe that judged
    it without the environment would be measuring its own omission.
    """
    ran = run(inv.argv("--version"), cwd=inv.cwd, env=child_env)
    if ran.blocked:
        evidence = dict(ran.blocked)
        evidence["source"] = (
            f"{inv.mode}: {vpm_mod.MODE_WHY.get(inv.mode, '')}")
        evidence["invocation"] = inv.as_dict()
        return ran, None, evidence
    combined = f"{ran.stdout}\n{ran.stderr}"
    if not ran.ok and vpm_mod.looks_policy_blocked(combined):
        # We launched something Windows allowed -- the dotnet host --
        # and IT was refused a child. The block is real; only the
        # messenger is different.
        evidence = vpm_mod.blocked_evidence(
            argv=list(inv.argv("--version")), cwd=inv.cwd,
            winerror=None,
            message="a child process was refused; see stderr",
            source=f"{inv.mode}: a child of {inv.prefix[0]}, reported "
                   f"through its stderr rather than as an OSError",
            stderr=combined)
        evidence["detected_from"] = "stderr text (heuristic)"
        evidence["invocation"] = inv.as_dict()
        return ran, None, evidence
    match = _VPM_VERSION.search(ran.stdout or ran.stderr or "")
    return ran, (match.group(1) if match else None), None


def probe_vpm(pins: dict, *, run: Runner = run_command,
              which: Which = shutil.which,
              exists: Callable[[str], bool] | None = None,
              env=None, repo_root: Path | None = None,
              dotnet: "Found | None" = None) -> Found:
    """Can this machine RUN vpm, and by which route?

    THE GLOBAL SHIM IS NOT AUTHORITATIVE. A `vpm.exe` on disk used to be
    taken as proof, and on this machine that proof was wrong: the file
    exists, the install that produced it exited 0, and Windows App
    Control refuses to launch it (Code Integrity event 3077). Installed
    and runnable are different questions, and only the second one
    matters to a pipeline that has to invoke it.

    So each route is TRIED, most preferred first, and the first that
    actually answers wins:

      1. local tool   `<dotnet> tool run vpm` from the repo root, using
                      the pinned `.config/dotnet-tools.json`. Executes
                      vpm.dll through the dotnet host; no apphost.
      2. dotnet dll   `<dotnet> <pinned vpm.dll>`. The same
                      framework-dependent model, addressed explicitly,
                      for when the SDK's own resolution cannot be used.
      3. global shim  the patched apphost. Tried last, and its refusal
                      is recorded as evidence rather than raised.

    A route that Windows refuses does not end the probe -- it is written
    down and the next route is tried. Only when every route is refused
    is the component BLOCKED, and then the record says exactly which
    executable was refused, with what error, from where.
    """
    found = Found("vpm", detail={"tool_id": pins["vpm"]["tool_id"]})
    exists = exists if exists is not None else (lambda p: Path(p).is_file())
    env = os.environ if env is None else env

    manifest = vpm_mod.read_manifest(repo_root) if repo_root is not None \
        else {"present": False, "why": "no repo root given to the probe"}
    found.detail["manifest"] = manifest
    if manifest.get("present") and not vpm_mod.manifest_matches_pin(
            manifest, pins):
        # A checked-in manifest that disagrees with the pin would let a
        # restore float to a version nobody chose. Name both and refuse.
        found.detail["manifest_mismatch"] = (
            f"{manifest.get('path')} pins "
            f"{manifest.get('package_id')} {manifest.get('version')}, "
            f"but config/vrchat-environment.toml pins "
            f"{pins['vpm']['package_id']} {pins['vpm']['version']}")

    dotnet_exe = dotnet.path if (dotnet is not None and dotnet.satisfied) \
        else None
    child_env = child_environment(dotnet, env) if dotnet_exe else None
    attempts: list = []
    blocks: list = []

    routes: list = []
    if dotnet_exe and repo_root is not None and manifest.get("present"):
        routes.append(vpm_mod.local_tool_invocation(dotnet_exe, repo_root))
    if dotnet_exe:
        dll = vpm_mod.find_tool_dll(pins, env, exists=exists)
        found.detail["tool_dll"] = dll
        if dll["found"]:
            routes.append(vpm_mod.dll_invocation(dotnet_exe, dll["path"]))
    shim = which("vpm") or str(
        Path(global_tools_dir(env)) / f"{vpm_mod.COMMAND}.exe")
    if exists(shim):
        found.present = True
        found.detail["global_shim"] = shim
        routes.append(vpm_mod.global_shim_invocation(shim))

    if not routes:
        found.detail["why"] = (
            "no way to run vpm: no pinned local tool manifest restored, "
            "no vpm.dll in any package cache, and no global shim")
        found.detail["attempts"] = attempts
        return found

    for inv in routes:
        ran, version, blocked = _try_invocation(
            inv, run, child_env=child_env)
        found.evidence.append(ran)
        attempts.append({"mode": inv.mode, "argv": list(ran.argv),
                         "cwd": inv.cwd, "returncode": ran.returncode,
                         "blocked": bool(blocked), "version": version})
        if blocked:
            blocks.append(blocked)
            continue
        if ran.ok and version:
            found.present = True
            found.satisfied = True
            found.version = version
            found.path = inv.prefix[0]
            found.detail["invocation"] = inv.as_dict()
            found.detail["mode"] = inv.mode
            found.runtime_env = child_env
            found.detail["attempts"] = attempts
            if blocks:
                # It works -- but say what was refused on the way, or
                # the App Control finding silently disappears the moment
                # a working route exists.
                found.detail["blocked_routes"] = blocks
            return found

    found.detail["attempts"] = attempts
    if blocks:
        found.detail["blocked_routes"] = blocks
        found.detail["policy_blocked"] = True
        found.detail["why"] = (
            "every way of running vpm was refused by Windows App "
            "Control; see blocked_routes for the exact executables, "
            "arguments and error codes")
    else:
        found.detail["why"] = (
            "vpm is present but no route reported a version")
    return found


# =====================================================================
# Official VPM templates
# =====================================================================

#: Every line VPM prints carries a timestamped level tag. Strip it once,
#: here, so no parser below has to know about it.
_VPM_LINE = re.compile(r"^\[\d\d:\d\d:\d\d\s+(INF|ERR|WRN|DBG)\]\s*(.*)$")

#: `vpm check template <name>` on a template that IS there. Gives the
#: package id and version, which is what makes "installed" checkable
#: rather than merely plausible.
_TEMPLATE_FOUND = re.compile(
    r"^Found\s+(\S+)\s+version\s+(\S+)\s+at\s+(.+?)\s*$")

#: What it prints when the template is NOT there -- while still exiting
#: 0. Measured on VPM 0.1.28:
#:     [ERR] Cannot find dir Avatars for Manifest
#:     [ERR] Template at Avatars does not exist
_TEMPLATE_ABSENT = ("does not exist", "cannot find dir")

#: What a CLI that has never heard of these subcommands says. If VPM
#: changes shape under us, that is a KNOWN unknown, not a missing
#: template.
_UNSUPPORTED = ("unrecognized command", "required command was not "
                "provided", "was not matched", "unrecognized option")

TEMPLATES_NOT_INSTALLED = "not_installed"
TEMPLATES_INSTALLED = "installed"
TEMPLATES_INCOMPLETE = "incomplete"
TEMPLATES_UNSUPPORTED = "unsupported"
TEMPLATES_UNKNOWN = "unknown"


def _vpm_lines(ran: "Ran") -> list:
    """Every message VPM printed, level tag stripped, in order."""
    out = []
    for raw in f"{ran.stdout}\n{ran.stderr}".splitlines():
        raw = raw.strip()
        if not raw:
            continue
        match = _VPM_LINE.match(raw)
        out.append({"level": match.group(1), "text": match.group(2)}
                   if match else {"level": "RAW", "text": raw})
    return out


def _looks_unsupported(lines: list) -> bool:
    joined = " ".join(entry["text"] for entry in lines).lower()
    return any(phrase in joined for phrase in _UNSUPPORTED)


def parse_template_listing(ran: "Ran") -> dict:
    r"""`vpm list templates` -> {name: path}.

    Measured shape on 0.1.28::

        [02:49:26 INF] Official Templates:
        [02:49:26 INF] Avatar: C:\Users\...\VRCTemplates\Avatar
        [02:49:26 INF] Avatar 2019: C:\Users\...\VRCTemplates\Avatar 2019

    Split on the first ``": "`` and not on the first colon: template
    names contain spaces and the paths that follow contain ``C:``.
    """
    found: dict = {}
    listing = False
    for entry in _vpm_lines(ran):
        text = entry["text"]
        if text.lower().startswith("official templates"):
            listing = True
            continue
        if not listing or entry["level"] == "ERR":
            continue
        name, sep, path = text.partition(": ")
        if sep and name and path:
            found[name.strip()] = path.strip()
    return found


def probe_templates(pins: dict, vpm: Found, *,
                    run: Runner = run_command,
                    exists: Callable[[str], bool] | None = None) -> Found:
    """Are the official VPM templates really installed?

    THE DEFECT THIS EXISTS TO FIX. The templates step used to declare no
    postcondition at all -- `verifies=""` -- so "it worked" meant "exit
    code 0", and the planner asked for it again because its gate was
    *the project does not exist yet*, which installing templates does
    not change. `vpm install templates` succeeded, exit 0, and the step
    came back on the very next plan. The loop guard caught it, which is
    the only reason it stopped rather than running forever.

    So this reads the state VPM ITSELF owns. Two of its own commands,
    then the directory they name:

        vpm list templates      -> Official Templates: <name>: <path>
        vpm check template X    -> Found com.vrchat.template.avatar
                                   version 1.2.0 at <path>

    AND NOT THE EXIT CODE. `vpm check template Avatars` -- a template
    that does not exist -- prints

        [ERR] Cannot find dir Avatars for Manifest
        [ERR] Template at Avatars does not exist

    and exits **0**, exactly as `vpm check hub` does. Every judgement
    here comes from the output and from the filesystem.

    Five outcomes, because "not installed" and "cannot tell" are
    different answers and only one of them means *install it*.
    """
    exists = exists if exists is not None else (lambda p: Path(p).is_file())
    wanted = str(pins["project"]["template"])
    found = Found("vpm-templates", detail={"required_template": wanted})

    if not vpm.satisfied or not vpm_prefix(vpm):
        found.detail["state"] = TEMPLATES_UNKNOWN
        found.detail["why"] = (
            "vpm is not usable yet, so its template state cannot be "
            "observed; nothing is assumed either way")
        return found

    listing_ran = run(vpm_argv(vpm, "list", "templates"),
                      cwd=vpm_cwd(vpm), env=vpm_env(vpm))
    found.evidence.append(listing_ran)
    found.detail["vpm_list_templates"] = listing_ran.as_dict()
    lines = _vpm_lines(listing_ran)

    if listing_ran.blocked:
        found.detail["state"] = TEMPLATES_UNKNOWN
        found.detail["blocked"] = listing_ran.blocked
        found.detail["why"] = "Windows refused to run vpm"
        return found
    if _looks_unsupported(lines):
        found.detail["state"] = TEMPLATES_UNSUPPORTED
        found.detail["why"] = (
            f"this vpm does not understand `list templates`; the "
            f"pinned CLI is {pins['vpm'].get('version')} and the one "
            f"answering does not match it")
        return found

    installed = parse_template_listing(listing_ran)
    found.detail["installed_templates"] = installed
    found.present = bool(installed)

    if not installed:
        found.detail["state"] = TEMPLATES_NOT_INSTALLED
        found.detail["why"] = "vpm list templates reported none installed"
        return found

    check_ran = run(vpm_argv(vpm, "check", "template", wanted),
                    cwd=vpm_cwd(vpm), env=vpm_env(vpm))
    found.evidence.append(check_ran)
    found.detail["vpm_check_template"] = check_ran.as_dict()
    check_lines = _vpm_lines(check_ran)

    if _looks_unsupported(check_lines):
        found.detail["state"] = TEMPLATES_UNSUPPORTED
        found.detail["why"] = "this vpm does not understand `check template`"
        return found

    # Every denial line, not merely the first. VPM prints two, and the
    # informative one is second:
    #   Cannot find dir Avatars for Manifest
    #   Template at Avatars does not exist
    denials = [e["text"] for e in check_lines
               if any(p in e["text"].lower() for p in _TEMPLATE_ABSENT)]
    denial = "; ".join(denials)
    if denial:
        # Templates exist, but not the one the pin names. That is a
        # different problem from "none installed" -- and it is how a
        # wrong pin shows up, rather than as a mystery later.
        found.detail["state"] = TEMPLATES_INCOMPLETE
        found.detail["why"] = (
            f"vpm has templates {sorted(installed)} but says of the "
            f"pinned `{wanted}`: {denial}")
        return found

    detail = next((_TEMPLATE_FOUND.match(e["text"]) for e in check_lines
                   if _TEMPLATE_FOUND.match(e["text"])), None)
    if detail is None:
        found.detail["state"] = TEMPLATES_UNKNOWN
        found.detail["why"] = (
            "vpm check template neither confirmed nor denied the "
            "template; refusing to guess from an exit code")
        return found

    package_id, version, path = (detail.group(1), detail.group(2),
                                 detail.group(3))
    found.detail["package_id"] = package_id
    found.detail["template_version"] = version
    found.path = path

    # Corroborate on disk. The CLI can report a template missing; it
    # should not be the only thing saying one is present, and a
    # half-extracted directory is exactly the state a manifest check
    # catches and a listing does not.
    manifest = str(Path(path) / "package.json")
    found.detail["manifest"] = manifest
    if not exists(manifest):
        found.detail["state"] = TEMPLATES_INCOMPLETE
        found.detail["why"] = (
            f"vpm reports {package_id} {version} at {path}, but its "
            f"package.json is not there; the template is incomplete")
        return found

    found.detail["state"] = TEMPLATES_INSTALLED
    found.present = True
    found.satisfied = True
    found.version = version
    return found


# =====================================================================
# The Unity CLI
# =====================================================================

CLI_NOT_INSTALLED = "not_installed"
CLI_INSTALLED = "installed"
CLI_VERSION_MISMATCH = "version_mismatch"
CLI_BLOCKED = "blocked"
CLI_UNKNOWN = "unknown"

_CLI_VERSION = re.compile(r"(\d+\.\d+\.\d+[A-Za-z0-9.\-+]*)")


def probe_unity_cli(pins: dict, *, run: Runner = run_command,
                    which: Which = shutil.which,
                    exists: Callable[[str], bool] | None = None,
                    env=None, network: bool = True,
                    interrupted: bool = False, management=None) -> Found:
    """Is Unity's CLI here, is it the pinned build, and what can it do?

    DISCOVERY DOES NOT START AT PATH. An MSIX package publishes an **app
    execution alias** -- a reparse point under
    ``%LOCALAPPDATA%\\Microsoft\\WindowsApps`` -- rather than putting a
    directory on PATH in the usual sense. That is where ``winget.EXE``
    itself lives on this machine. So: the alias directory, then every
    PATH entry, then ``which``, and winget's own opinion beside all of
    it. Relying on PATH position is the mistake that hid a working .NET
    SDK for an entire milestone.

    THREE SOURCES, AND THEY CAN DISAGREE. An executable that runs and
    reports a version is the strongest evidence; winget's package
    database is a useful second opinion and is recorded either way. It
    is read by TEXT, because ``winget list`` answers "not installed"
    with return code 2316632084.

    CAPABILITIES ARE CAPTURED, NOT ASSUMED. When the CLI is present its
    own ``--help`` pages are run and parsed, and the editor and module
    commands are derived from those. Nothing here carries a table of
    beta.6 flags copied out of documentation for another release.
    """
    exists = exists if exists is not None else (lambda p: Path(p).is_file())
    env = os.environ if env is None else env
    cli = pins["unity_cli"]
    found = Found("unity-cli", detail={
        "pinned": unitycli.provenance(pins),
        "state": CLI_UNKNOWN,
    })

    candidates = [c for c in unitycli.executable_candidates(env,
                                                            which=which)
                  if exists(c)]
    found.detail["candidates_examined"] = candidates

    winget_ran = run(unitycli.winget_list_argv(pins))
    found.evidence.append(winget_ran)
    winget_state = unitycli.parse_winget_list(winget_ran)
    found.detail["winget"] = {**winget_state,
                              "argv": list(winget_ran.argv),
                              "returncode": winget_ran.returncode}

    if not candidates:
        found.detail["state"] = CLI_NOT_INSTALLED
        found.detail["why"] = (
            f"no {unitycli.EXE} in the app execution alias directory, "
            f"on PATH, or anywhere `which` looks"
            + ("; winget agrees it is not installed"
               if winget_state.get("installed") is False else
               "; note that winget believes it IS installed, so the "
               "package may be present with no working alias"))
        return found

    for exe in candidates:
        ran = run([exe, "--version"])
        found.evidence.append(ran)
        if ran.blocked:
            found.present = True
            found.path = exe
            found.detail["state"] = CLI_BLOCKED
            found.detail["blocked"] = ran.blocked
            found.detail["why"] = (
                "Windows App Control refused to run the Unity CLI")
            return found
        if not ran.ok:
            continue
        match = _CLI_VERSION.search(ran.stdout or ran.stderr or "")
        if not match:
            continue
        found.present = True
        found.path = exe
        found.version = match.group(1)
        wanted = str(cli["cli_version"])
        if found.version != wanted:
            # Present and wrong is a refusal, not an upgrade. An
            # experimental CLI that has moved under us changes the
            # meaning of every flag derived below.
            found.detail["state"] = CLI_VERSION_MISMATCH
            found.detail["why"] = (
                f"this machine has Unity CLI {found.version}; the pin "
                f"is {wanted} (winget package "
                f"{cli['winget_version']}). Refusing to derive commands "
                f"from a build the pin does not describe")
            return found
        found.satisfied = True
        found.detail["state"] = CLI_INSTALLED
        found.detail["capabilities"] = _capture_cli_capabilities(exe, run)
        _ask_the_catalog(found, pins, exe, run, network)
        found.detail["licence"] = _observe_licence(exe, run, env)
        _derive_cli_commands(found, pins, interrupted=interrupted,
                             management=management)
        return found

    found.detail["state"] = CLI_NOT_INSTALLED
    found.detail["why"] = (
        f"{len(candidates)} candidate executable(s) exist but none "
        f"reported a version")
    return found


def _observe_licence(exe: str, run: Runner, env) -> dict:
    """Ask the CLI who is signed in and what licences it can see.

    OBSERVED, NEVER A PRECONDITION FOR INSTALLING. Unity's CLI downloads
    and installs editors on its own; a licence is what the Editor needs
    when it RUNS. This measurement exists so the gate can sit in front
    of the first operation that actually launches an Editor -- not in
    front of a download.

    Both calls are local to the licensing client rather than to Unity's
    servers, so they are always safe to make.
    """
    auth_ran = run([exe, *unitycli.auth_status_argv()])
    licence_ran = run([exe, *unitycli.licence_status_argv()])
    verdict = unitycli.classify_licence(
        unitycli.parse_json_object(auth_ran.stdout),
        unitycli.parse_json_object(licence_ran.stdout),
        auth_ran=auth_ran, licence_ran=licence_ran)
    if verdict["state"] == unitycli.LICENCE_CLIENT_UNAVAILABLE:
        verdict["diagnostics"] = unitycli.licensing_diagnostics(
            os.environ if env is None else env)
    return verdict


def _capture_cli_capabilities(exe: str, run: Runner) -> dict:
    """Run the CLI's own help pages and keep what they said.

    This is the whole answer to "do not guess beta.6 flags". The CLI is
    the authority on its own syntax, it is right here, and asking it
    costs five subprocess calls that change nothing.
    """
    captured = {}
    for name, args in unitycli.CAPABILITY_COMMANDS:
        ran = run([exe, *args])
        captured[name] = {"argv": list(ran.argv),
                          "returncode": ran.returncode,
                          "text": f"{ran.stdout}\n{ran.stderr}"}
    return unitycli.capability_record(captured)


def _ask_the_catalog(found: Found, pins: dict, exe: str, run: Runner,
                     network: bool) -> None:
    """The three live questions only the CLI can answer.

        releases --lts --since <year>      can it resolve this version?
        install <v> --dry-run             would installing it work?
        install <v> --list-components     what modules does it have?

    All three reach Unity's servers, so they are skipped when a session
    is driving -- the same rule that keeps a session from installing
    software. `status` and `plan` from an assistant session therefore
    report the editor as undetermined rather than quietly making live
    calls on Gary's behalf.

    The component list is asked ONLY once the editor exists, because
    this build answers `"Editor <v> is not installed."` until then --
    and that is an ordering fact, not a failure.
    """
    if not network:
        found.detail["catalog"] = {
            "asked": False,
            "why": "an assistant session is driving; the release "
                   "catalog and dry run reach Unity's servers and are "
                   "not consulted on Gary's behalf"}
        return

    releases_ran = run([exe, *unitycli.releases_argv(pins)])
    found.evidence.append(releases_ran)
    catalog = unitycli.parse_ndjson(releases_ran.stdout)
    entry = unitycli.catalog_entry(catalog, str(pins["unity"]["version"]))
    found.detail["catalog"] = {
        "asked": True, "argv": list(releases_ran.argv),
        "returncode": releases_ran.returncode,
        "rows": len(catalog), "entry": entry}

    dry_ran = run([exe, *unitycli.dry_run_argv(pins)])
    found.evidence.append(dry_ran)
    dry_run = unitycli.parse_json_object(dry_ran.stdout)
    found.detail["dry_run"] = {"argv": list(dry_ran.argv),
                               "returncode": dry_ran.returncode,
                               "payload": dry_run}
    found.detail["_catalog_rows"] = catalog
    found.detail["_dry_run"] = dry_run

    # Through the envelope, not off the top of it: alreadyInstalled
    # lives in `data`, and reading it raw would leave the component
    # list unasked on a machine that already has the editor.
    dry_body, _, _ = unitycli.unwrap(dry_run)
    already = bool(dry_body.get("alreadyInstalled")
                   or (entry or {}).get("installed"))
    found.detail["editor_already_installed"] = already
    if not already:
        found.detail["components"] = {
            "available": False, "editor_missing": True,
            "message": "not asked; the editor is not installed yet",
            "why": "component ids cannot be listed before the editor "
                   "exists on this build"}
        return

    # The canonical listing first. On this machine it comes back EMPTY,
    # because the CLI installed the editor without writing the
    # `modules.json` a Hub install leaves beside it -- the directory
    # holds only `Editor/`. That is a fact about the editor, not about
    # Android, so it is recorded and then worked around honestly.
    list_ran = run([exe, *unitycli.modules_list_argv(pins)])
    found.evidence.append(list_ran)
    listed = unitycli.parse_components(
        unitycli.parse_json_object(list_ran.stdout))
    listed["argv"] = list(list_ran.argv)
    found.detail["components"] = listed

    # Then the one that actually resolves: a dry run of the editor
    # install with the pinned module. It asks the release catalog rather
    # than the missing local file, reports `alreadyInstalled` for the
    # editor, and names every dependency it would pull.
    wanted = [str(m) for m in pins["unity"].get("modules", [])]
    resolved = {"resolved": False, "why": "no module is pinned"}
    for module in wanted:
        dry = run([exe, *unitycli.module_dry_run_argv(pins, module)])
        found.evidence.append(dry)
        resolved = unitycli.parse_module_dry_run(
            unitycli.parse_json_object(dry.stdout))
        resolved["argv"] = list(dry.argv)
        resolved["requested"] = module
        if resolved.get("resolved"):
            break
    found.detail["module_resolution"] = resolved


def _derive_cli_commands(found: Found, pins: dict, *,
                         interrupted: bool = False,
                         management=None) -> None:
    """Turn captured help and live answers into commands, or not."""
    caps = found.detail.get("capabilities") or {}
    editor = unitycli.derive_editor_argv(
        caps, pins,
        catalog=found.detail.pop("_catalog_rows", None),
        dry_run=found.detail.pop("_dry_run", None),
        interrupted=interrupted)
    resolved = found.detail.get("module_resolution")
    modules = unitycli.derive_module_argv(
        caps, pins, components=found.detail.get("components"),
        resolved=resolved, management=management)
    if modules.get("needs_repair"):
        found.detail["editor_repair"] = unitycli.derive_editor_repair_argv(
            caps, pins, management=management or {}, resolved=resolved)
    found.detail["editor_command"] = editor
    found.detail["module_command"] = modules
    found.detail["can_install_editor"] = editor["argv"] is not None
    found.detail["can_install_modules"] = modules["argv"] is not None


# =====================================================================
# Unity Hub and the Unity editor -- asked through vpm when it exists
# =====================================================================

def vpm_prefix(vpm: Found) -> tuple:
    """The argv prefix that runs vpm, whichever route won.

    Never `[vpm.path]`. When the winning route is the local tool, that
    path is the DOTNET HOST and running it alone does nothing useful --
    the command is `<dotnet> tool run vpm`. Every caller asks here so
    the shape of the invocation lives in exactly one place.
    """
    inv = vpm.detail.get("invocation") or {}
    prefix = inv.get("prefix")
    if prefix:
        return tuple(str(part) for part in prefix)
    return (str(vpm.path),) if vpm.path else ()


def vpm_cwd(vpm: Found) -> str | None:
    """Where vpm must run, so the pinned manifest is in scope."""
    return (vpm.detail.get("invocation") or {}).get("cwd")


def vpm_env(vpm: Found) -> dict | None:
    """The environment the winning route was PROVED to work under.

    Carried on the observation rather than rebuilt by each caller, so a
    later `vpm check hub` cannot run under conditions the probe never
    tested -- which is precisely how the apphost came to answer "you
    must install .NET" while a working .NET 8 sat on the machine.
    """
    return vpm.runtime_env


def vpm_argv(vpm: Found, *args) -> list:
    return list(vpm_prefix(vpm)) + [str(a) for a in args]


def probe_hub(pins: dict, vpm: Found, *, run: Runner = run_command,
              exists: Callable[[str], bool] | None = None) -> Found:
    """``vpm check hub``, read for what it SAYS -- never for its exit code.

    MEASURED ON THIS MACHINE, and the reason this function is shaped
    like this:

        > vpm check hub
        [02:05:31 INF] Could not find Unity Hub, please install it.
        exit 0

    `vpm check hub` exits **0** whether the Hub is there or not. Reading
    `returncode` reported a Unity Hub that does not exist, which would
    have skipped the Hub install and then failed at the editor step with
    something unrelated-looking.

    So: a recognised "not found" line means absent, and anything else is
    corroborated against the filesystem before it is believed. The CLI
    can report a component missing; it cannot, on its own, conjure one
    into existence.
    """
    exists = exists if exists is not None else (lambda p: Path(p).exists())
    found = Found("unity-hub")
    if vpm.satisfied and vpm_prefix(vpm):
        ran = run(vpm_argv(vpm, "check", "hub"), cwd=vpm_cwd(vpm),
                  env=vpm_env(vpm))
        found.evidence.append(ran)
        found.detail["vpm_check_hub"] = ran.as_dict()
        found.detail["asked"] = "vpm check hub, corroborated on disk"
        text = f"{ran.stdout}\n{ran.stderr}".lower()
        if not ran.ok or any(p in text for p in _HUB_ABSENT_PHRASES):
            found.detail["why"] = "vpm check hub reported the hub missing"
            return found
        path = _first_existing_path(ran.stdout, exists) or next(
            (c for c in _hub_candidates() if exists(c)), None)
        if path:
            found.present = found.satisfied = True
            found.path = path
            return found
        # It did not say missing, and nothing is on disk. Fail closed:
        # an unverifiable "present" is the failure mode this whole
        # function exists to prevent.
        found.detail["why"] = (
            "vpm check hub did not report the hub missing, but no Unity "
            "Hub executable is in any standard location; refusing to "
            "call it installed on an exit code alone")
        return found

    found.detail["asked"] = "filesystem (vpm not available yet)"
    for candidate in _hub_candidates():
        if exists(candidate):
            found.present = found.satisfied = True
            found.path = candidate
            return found
    found.detail["why"] = "Unity Hub not found in any standard location"
    return found


#: What `vpm check hub` says when the Hub is not installed. Measured,
#: not guessed -- see the docstring above. Only the NEGATIVE wording is
#: relied on, because that is the half this machine could demonstrate.
_HUB_ABSENT_PHRASES = ("could not find unity hub",
                       "unity hub is not installed",
                       "please install it")


def _hub_candidates() -> list[str]:
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    local = os.environ.get("LOCALAPPDATA", "")
    out = [str(Path(program_files) / "Unity Hub" / "Unity Hub.exe")]
    if local:
        out.append(str(Path(local) / "Programs" / "Unity Hub"
                       / "Unity Hub.exe"))
    return out


#: What `vpm check unity` says when it cannot see an editor -- while
#: still exiting 0, measured on VPM 0.1.28:
#:     [INF] Found No Supported Editors
#:     [INF] Unity is not installed.
_UNITY_ABSENT_PHRASES = ("found no supported editors",
                         "unity is not installed")

_UNITY_VERSION = re.compile(r"\b(\d{4}\.\d+\.\d+[abfp]\d+)\b")


def probe_unity(pins: dict, vpm: Found, *, run: Runner = run_command,
                list_editors: Callable[[], list] | None = None,
                cli: Found | None = None) -> Found:
    """Is the PINNED editor installed, and does it have Android support?

    An editor that is merely present is not an answer. This records
    every editor it can see, marks which one matches the pin, and
    refuses to nominate any other -- a newer Unity is a refusal, because
    VRChat's own documentation says content built on an unsupported
    editor may not load correctly.
    """
    wanted = str(pins["unity"]["version"])
    found = Found("unity-editor", detail={"required_version": wanted})

    editors = (list_editors() if list_editors is not None
               else _scan_editors())

    # ASK UNITY, DO NOT GUESS. The scan reads directories; Unity CLI
    # reports its own inventory, including the location and the modules
    # actually installed. Where they disagree the CLI wins, because it
    # is the thing that did the installing. The scan stays as the
    # fallback for a machine where the CLI cannot answer, and supplies
    # `modules_json` / `writable`, which the CLI does not report.
    editors = _merge_cli_editors(editors, cli, run, found)
    found.detail["installed_editors"] = editors

    if vpm.satisfied and vpm_prefix(vpm):
        ran = run(vpm_argv(vpm, "check", "unity"), cwd=vpm_cwd(vpm),
                  env=vpm_env(vpm))
        found.evidence.append(ran)
        found.detail["vpm_check_unity"] = ran.as_dict()
        # DOES VPM SEE WHAT UNITY CLI INSTALLED?
        #
        # This is the interoperability question, and it is measured
        # rather than assumed, because it decides whether Unity Hub is
        # needed at all. VPM finds editors through the Hub's registry;
        # an editor installed by the Unity CLI may or may not appear
        # there. If the editor is on disk and VPM cannot see it, the Hub
        # becomes a repair -- and if VPM can see it, the Hub is not on
        # the path to a built avatar and is not installed.
        #
        # Read from the OUTPUT. `vpm check unity` exits 0 either way:
        #     [INF] Found No Supported Editors
        #     [INF] Unity is not installed.
        text = f"{ran.stdout}\n{ran.stderr}".lower()
        denied = any(p in text for p in _UNITY_ABSENT_PHRASES)
        found.detail["vpm_sees_editor"] = (
            None if not text.strip() else not denied)

    # TWO DIRECTORIES CAN CLAIM ONE VERSION. Prefer the one Unity
    # actually manages: `modules.json` present, Android installed. The
    # bare Hub folder left behind by an earlier install is a decoy.
    candidates = [e for e in editors if e.get("version") == wanted]
    match = max(candidates, key=_editor_rank) if candidates else None
    if len(candidates) > 1:
        found.detail["duplicate_editor_dirs"] = [
            e.get("dir_name") or e.get("version") for e in candidates]
    others = sorted({e.get("version") for e in editors
                     if e.get("version") != wanted})
    found.present = bool(editors)
    if match:
        found.satisfied = True
        found.version = wanted
        found.path = match.get("path")
        found.detail["android_module"] = bool(match.get("android"))
        # Present is not the same as managed. The editor is usable for
        # building either way, so `satisfied` stays true -- marking it
        # unsatisfied would make the planner reinstall it, which is the
        # reinstall loop this is here to prevent. The repair is a
        # different step.
        if match.get("root"):
            found.detail["management"] = editor_management(match)
        if not match.get("android"):
            # Not a refusal of the editor, but the Quest pipeline needs
            # it, so it is reported as an outstanding install.
            found.detail["why_partial"] = (
                "the pinned editor is installed without Android Build "
                "Support; the Quest pipeline will need it")
    else:
        found.satisfied = False
        found.detail["why"] = (
            f"Unity {wanted} is not installed"
            + (f"; other editors present: {others}. They are NOT "
               f"candidates -- VRChat pins one editor and an unsupported "
               f"one can produce content that will not load."
               if others else ""))
    found.detail["unsupported_editors_present"] = others
    return found


def _merge_cli_editors(editors: list, cli, run, found) -> list:
    """Let `unity editors list` correct the directory scan."""
    if cli is None or not getattr(cli, "satisfied", False) or not cli.path:
        return editors
    ran = run([cli.path, *unitycli.editors_list_argv()])
    found.evidence.append(ran)
    reported = unitycli.parse_editors(
        unitycli.parse_json_object(ran.stdout))
    if not reported:
        found.detail["cli_editors"] = {
            "consulted": True, "usable": False,
            "why": "`unity editors list` named no installed editor"}
        return editors
    found.detail["cli_editors"] = {"consulted": True, "usable": True,
                                   "editors": reported}
    by_root = {str(e.get("root", "")).lower(): e for e in editors}
    merged = []
    for entry in reported:
        scanned = by_root.pop(str(entry.get("root", "")).lower(), {})
        merged.append({**scanned, **entry,
                       # Only the scan can answer these two.
                       "modules_json": scanned.get("modules_json"),
                       "writable": scanned.get("writable"),
                       "dir_name": scanned.get("dir_name")})
    # Anything on disk that Unity did not claim is still worth
    # reporting -- it is how the leftover Hub folder stays visible.
    merged.extend(by_root.values())
    return merged


def _editor_rank(editor: dict) -> tuple:
    """Managed beats unmanaged; with Android beats without."""
    return (bool(editor.get("modules_json")),
            bool(editor.get("android")),
            bool(editor.get("architecture")))


def _scan_editors() -> list[dict]:
    """Every Unity editor Unity Hub has installed, with its modules."""
    roots = []
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    roots.append(Path(program_files) / "Unity" / "Hub" / "Editor")
    secondary = _hub_secondary_install_path()
    if secondary:
        roots.append(Path(secondary))
    editors: list[dict] = []
    seen: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for child in children:
            exe = child / "Editor" / "Unity.exe"
            if not exe.is_file() or child.name in seen:
                continue
            seen.add(child.name)
            # A DIRECTORY NAME IS NOT A VERSION. Unity Hub installs to
            # `2022.3.22f1`; Unity CLI installs the same editor to
            # `2022.3.22f1-x86_64`. Matching the pin against the folder
            # name meant a CLI-installed editor never matched, and an
            # older empty Hub folder of the same version did -- so a
            # completed 1.7 GB Android install was reported as absent
            # because the probe was looking in the other directory.
            version, _, architecture = child.name.partition("-")
            editors.append({
                "version": version,
                "architecture": architecture or None,
                "dir_name": child.name,
                "path": str(exe),
                "root": str(child),
                "android": _has_android_module(child),
                # Unity's per-editor management metadata, and whether we
                # could write it if it were missing. Reported by the
                # scan so there is ONE source for it -- the editor probe
                # and the CLI probe both need it, and two filesystem
                # walks that could disagree is one too many.
                "modules_json": (child / "modules.json").is_file(),
                "writable": _really_writable(child),
            })
    return editors


def _hub_secondary_install_path() -> str | None:
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return None
    marker = Path(appdata) / "UnityHub" / "secondaryInstallPath.json"
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, str) and value else None


EDITOR_HEALTHY = "healthy"
EDITOR_INCOMPLETE = "incomplete"
EDITOR_UNKNOWN = "unknown"


def editor_management(entry: dict) -> dict:
    """Is this editor MANAGED, or merely present?

    "Unity.exe is on disk" is not the same as "Unity can add a module to
    it", and treating the first as the second is how a bootstrap ends up
    in a reinstall loop.

    Unity's per-editor management metadata is `modules.json`, written
    beside the editor at install time. Measured on this machine:

        2022.3.22f1   ['Editor']                       <- CLI installed
        6000.5.10f1   ['Editor', 'metadata.hub.json',
                       'modules.json']                 <- Hub installed

    The CLI's own install ended with

        Access to the path
        '...\\Unity\\Hub\\Editor\\2022.3.22f1\\modules.json' is denied.

    -- the editor payload went in through the elevated installer helper,
    and the CLI's own metadata write, unelevated, was refused by
    `C:\\Program Files`. So every command that reads that file finds
    nothing:

        install-modules -e 2022.3.22f1 -l        -> data: []
        install-modules -e 2022.3.22f1 -m android
            -> Missing module "android". Skipping..

    Taken from the editor scan's own entry, so the editor probe and the
    CLI probe can never disagree about it.
    """
    root = entry.get("root")
    present = bool(entry.get("modules_json"))
    writable = bool(entry.get("writable", True))
    out = {
        "root": root,
        "modules_json": str(Path(root) / "modules.json") if root else None,
        "modules_json_present": present,
        "writable": writable,
        "state": EDITOR_HEALTHY if present else EDITOR_INCOMPLETE,
    }
    if not present:
        out["why"] = (
            f"{out['modules_json']} is missing, so Unity has no module "
            f"metadata for this editor. `install-modules` answers "
            f"`Missing module` for everything, because there is no list "
            f"for it to read."
            + ("" if writable else
               " The directory is not writable by this process, which "
               "is why the original install could not create it: "
               "adding it needs elevation."))
    return out


def _really_writable(directory: Path) -> bool:
    """Can we actually create a file here?

    `os.access(path, os.W_OK)` is NOT the answer on Windows -- it reports
    the read-only attribute, not the ACL, and it cheerfully returns True
    for `C:\\Program Files\\Unity\\Hub\\Editor\\2022.3.22f1` where a
    real open() raises PermissionError. Measured, both ways round.
    """
    probe_file = directory / ".af-write-probe"
    try:
        with probe_file.open("w", encoding="utf-8"):
            pass
    except OSError:
        return False
    try:
        probe_file.unlink()
    except OSError:
        pass
    return True


def _has_android_module(editor_root: Path) -> bool:
    """Android Build Support ships as a playback engine directory."""
    candidate = (editor_root / "Editor" / "Data" / "PlaybackEngines"
                 / "AndroidPlayer")
    return candidate.is_dir()


def _first_existing_path(text: str, exists: Callable[[str], bool]):
    for line in (text or "").splitlines():
        candidate = line.strip().strip('"')
        if len(candidate) > 3 and exists(candidate):
            return candidate
    return None


# =====================================================================
# VRChat Creator Companion
# =====================================================================

def probe_vcc(pins: dict, *, exists: Callable[[str], bool] | None = None,
              read_version: Callable[[str], "str | None"] | None = None
              ) -> Found:
    exists = exists if exists is not None else (lambda p: Path(p).exists())
    found = Found("vcc")
    local = os.environ.get("LOCALAPPDATA", "")
    candidates = []
    if local:
        candidates.append(str(Path(local) / "Programs"
                              / "VRChat Creator Companion"
                              / "CreatorCompanion.exe"))
    for candidate in candidates:
        if exists(candidate):
            found.present = found.satisfied = True
            found.path = candidate
            if read_version is not None:
                found.version = read_version(candidate)
            return found
    found.detail["why"] = "VRChat Creator Companion is not installed"
    found.detail["looked_in"] = candidates
    return found


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_vcc_installer(pins: dict, *,
                           glob: Callable[[str, str], list] | None = None
                           ) -> Found:
    """Find the downloaded installer. Do NOT trust its filename.

    The filename is used to find candidates and for nothing else. What
    is reported is the newest match, its size and its sha256; the
    version and the signature come from the file itself, in
    :func:`verify_installer_signature`.
    """
    found = Found("vcc-installer")
    directory = Path(os.path.expanduser(
        pins["vcc"].get("installer_dir", "~/Downloads")))
    pattern = pins["vcc"]["installer_glob"]
    found.detail["searched"] = {"dir": str(directory), "glob": pattern}
    if glob is not None:
        matches = [Path(p) for p in glob(str(directory), pattern)]
    elif directory.is_dir():
        matches = sorted(directory.glob(pattern))
    else:
        matches = []
    if not matches:
        found.detail["why"] = (
            f"no file matching {pattern} in {directory}")
        return found
    newest = max(matches, key=lambda p: p.stat().st_mtime)
    found.present = True
    found.path = str(newest)
    found.detail["candidates"] = [str(p) for p in matches]
    found.detail["bytes"] = newest.stat().st_size
    found.detail["sha256"] = sha256_file(newest)
    found.satisfied = True
    return found


_SIG_FIELD = re.compile(r"^(\w+)=(.*)$")


def verify_installer_signature(installer: Path | str, *,
                               run: Runner = run_command) -> dict:
    """Authenticode status, signer and product version, from the file.

    Shelled out to PowerShell because ``Get-AuthenticodeSignature`` is
    the operating system's own answer to "is this trusted", and
    reimplementing certificate chain validation in Python to avoid one
    subprocess would be the wrong kind of clever.
    """
    installer = str(installer)
    script = (
        "$ErrorActionPreference='Stop';"
        f"$p='{installer}';"
        "$s=Get-AuthenticodeSignature -FilePath $p;"
        "$v=(Get-Item $p).VersionInfo;"
        "Write-Output ('Status=' + $s.Status);"
        "Write-Output ('StatusMessage=' + $s.StatusMessage);"
        "Write-Output ('Subject=' + $s.SignerCertificate.Subject);"
        "Write-Output ('Issuer=' + $s.SignerCertificate.Issuer);"
        "Write-Output ('Thumbprint=' + $s.SignerCertificate.Thumbprint);"
        "Write-Output ('NotAfter=' + $s.SignerCertificate.NotAfter);"
        "Write-Output ('ProductName=' + $v.ProductName);"
        "Write-Output ('ProductVersion=' + $v.ProductVersion);"
        "Write-Output ('FileVersion=' + $v.FileVersion);"
        "Write-Output ('CompanyName=' + $v.CompanyName)"
    )
    ran = run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
               script])
    fields: dict[str, Any] = {}
    for line in ran.stdout.splitlines():
        match = _SIG_FIELD.match(line.strip())
        if match:
            fields[match.group(1)] = match.group(2).strip()
    fields["_probe"] = ran.as_dict()
    fields["trusted"] = fields.get("Status") == "Valid"
    return fields


# =====================================================================
# The project
# =====================================================================

def _nested_project(project_dir: Path, read) -> dict:
    """A project at <project_dir>/<same name>, if one is really there.

    Reported as evidence, never adopted from here -- a probe observes.
    """
    nested = project_dir / project_dir.name
    out = {"path": str(nested), "present": False}
    try:
        version_text = read(nested / "ProjectSettings" /
                            "ProjectVersion.txt")
    except OSError:
        out["why"] = "nothing nested there either"
        return out
    match = _UNITY_VERSION.search(version_text)
    out["present"] = True
    out["version"] = match.group(1) if match else None
    try:
        manifest = json.loads(read(nested / "Packages" /
                                   "vpm-manifest.json"))
    except (OSError, json.JSONDecodeError) as exc:
        out["why"] = f"nested project has no readable manifest: {exc}"
        return out
    out["packages"] = sorted(manifest.get("locked", {}))
    out["adoptable"] = True
    return out


def probe_project(pins: dict, repo_root: Path, *,
                  read_text: Callable[[Path], str] | None = None) -> Found:
    """Does the Avatar project exist, and what does it actually contain?

    Package versions come from the project's own ``vpm-manifest.json``.
    Nothing here copies a version out of the pins: the pin says what is
    required, the project says what is installed, and the report shows
    both.
    """
    def _read(path: Path) -> str:
        if read_text is not None:
            return read_text(path)
        return path.read_text(encoding="utf-8")

    project_dir = repo_root / pins["project"]["path"]
    found = Found("project", detail={"path": str(project_dir),
                                     "template": pins["project"]["template"]})
    version_file = project_dir / "ProjectSettings" / "ProjectVersion.txt"
    manifest_file = project_dir / "Packages" / "vpm-manifest.json"

    try:
        version_text = _read(version_file)
    except OSError:
        found.detail["why"] = "no Unity project at the pinned path"
        # IS IT ONE LEVEL DEEPER? `vpm new -p <path>` takes the PARENT
        # and appends the project name, so passing the full path built
        # the project at <path>/<name>. That project is real and worth
        # adopting rather than rebuilding, so the observation says where
        # it is instead of only that the pinned path is empty.
        found.detail["nested"] = _nested_project(project_dir, _read)
        return found

    found.present = True
    found.path = str(project_dir)
    match = _UNITY_VERSION.search(version_text)
    found.version = match.group(1) if match else None
    wanted = str(pins["unity"]["version"])
    if found.version != wanted:
        found.detail["why"] = (
            f"the project is on Unity {found.version}, not the pinned "
            f"{wanted}")
        return found

    try:
        manifest = json.loads(_read(manifest_file))
    except (OSError, json.JSONDecodeError) as exc:
        found.detail["why"] = f"cannot read vpm-manifest.json: {exc}"
        return found

    locked = manifest.get("locked") or {}
    dependencies = manifest.get("dependencies") or {}
    installed = {}
    for name, entry in {**dependencies, **locked}.items():
        if isinstance(entry, dict):
            installed[name] = entry.get("version")
        else:
            installed[name] = entry
    found.detail["packages"] = installed
    required = list(pins["project"]["required_packages"])
    missing = [p for p in required if not installed.get(p)]
    found.detail["required_packages"] = required
    found.detail["missing_packages"] = missing
    if missing:
        found.detail["why"] = f"missing required packages: {missing}"
        return found
    found.satisfied = True
    return found


# =====================================================================
# Everything at once
# =====================================================================

def probe_all(pins: dict, repo_root: Path, *, run: Runner = run_command,
              which: Which = shutil.which,
              exists: Callable[[str], bool] | None = None,
              list_editors: Callable[[], list] | None = None,
              env=None, network: bool = True,
              interrupted: bool = False) -> dict[str, Found]:
    """The whole machine, observed once, in dependency order.

    ``exists`` and ``list_editors`` are seams for the same reason ``run``
    is one: three of these probes answer from the filesystem rather than
    from a command, and a test that could not describe those would only
    be able to exercise half the orchestrator.
    """
    dotnet = probe_dotnet(pins, run=run, which=which, exists=exists,
                          env=env)
    # The vpm probe needs the selected dotnet and the repo root: the
    # preferred route runs the pinned LOCAL tool through that exact
    # host, from the directory whose manifest is meant to be in scope.
    vpm = probe_vpm(pins, run=run, which=which, exists=exists, env=env,
                    repo_root=repo_root, dotnet=dotnet)
    templates = probe_templates(pins, vpm, run=run, exists=exists)
    # The editor's management state is needed BEFORE the CLI's module
    # command can be derived, and the editor probe runs later -- so it
    # is measured here, from the same scan the editor probe uses.
    editors = (list_editors() if list_editors is not None
               else _scan_editors())
    wanted = str(pins["unity"]["version"])
    same_version = [e for e in editors if e.get("version") == wanted]
    installed = (max(same_version, key=_editor_rank)
                 if same_version else None)
    management = (editor_management(installed)
                  if installed and installed.get("root") else None)

    unity_cli = probe_unity_cli(pins, run=run, which=which,
                                exists=exists, env=env,
                                network=network,
                                interrupted=interrupted,
                                management=management)
    hub = probe_hub(pins, vpm, run=run, exists=exists)
    unity = probe_unity(pins, vpm, run=run,
                        list_editors=(lambda: editors),
                        cli=unity_cli)
    vcc = probe_vcc(pins, exists=exists)
    installer = discover_vcc_installer(pins)
    project = probe_project(pins, repo_root)
    return {"dotnet": dotnet, "vpm": vpm, "templates": templates,
            "unity_cli": unity_cli, "hub": hub, "unity": unity,
            "vcc": vcc, "vcc_installer": installer, "project": project}
