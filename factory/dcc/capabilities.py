"""Read-only capability and licensing probes for external DCC tools.

WHAT THIS MODULE IS ALLOWED TO DO: read `config/dcc-tools.toml`, read
`assets/TECHNOLOGY.json`, ask a file whether it exists, and — only when
the caller hands it a version reader — let that reader run the pinned
executable with the pin's own version arguments. That is the whole list.

WHAT IT MAY NEVER DO, and every one of these has its own test: install
anything, fetch anything, open a network connection, accept terms,
sign in, activate a licence, start a subscription, or spend money.
Deciding whether to buy Wrap or ZBrush is Gary's, and a probe that can
nudge that decision by taking the first step is not a probe.

THERE IS NO FALLBACK TO AN ARBITRARY EXECUTABLE. An executable comes
from an explicit absolute path in the pin file or the tool is `ABSENT`.
The system path is never consulted, an empty `exe` never becomes the
current directory, and a relative name is refused at load rather than
resolved against whatever directory the process happens to sit in. This
is `factory.blender_locator`'s discipline — exact pin, exact version,
no range — applied to tools that are not installed at all yet.

TWO INDEPENDENT GATES STAND BETWEEN A FILE ON DISK AND `READY`:

1. the PIN says which executable and which exact version, and
2. the TECHNOLOGY REGISTRY says somebody read the licence, from a
   primary source, and that it permits the scope being asked for.

The registry gate is read FIRST, before the program is ever started.
An unread licence caps adoption at RESEARCH (`factory.techreg`), and a
RESEARCH record can never be READY — so the honest starting state for
both tools is a refusal, and it stays a refusal until a human does the
reading. `EVALUATION_ONLY` and `CANONICAL_COMMERCIAL` are different
words because they are different decisions: evaluation clearance never
implies sale-bound clearance, and the escalation re-asks the registry
whether this is a canonical output dependency at all.

FAILING TO MEASURE IS NOT PASSING. Unparsable output, a non-zero exit
and a reader that never finished are all `REFUSED`, carrying a scrubbed
excerpt so a human can see what happened without a licence key or token
landing in a log.
"""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Iterable

from factory import techreg
from factory.dcc.model import DccContractError, ToolObservation, ToolState

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "dcc-tools.toml"

#: Closed. `INTERACTIVE` records that a human drives the application;
#: an interactive success is not evidence of unattended automation, and
#: recording the difference is what stops the two being confused later.
MODES = ("INTERACTIVE", "UNATTENDED")

#: Closed, and ordered by how much they permit. `EVALUATION_ONLY`
#: output is not sale-bound and cannot reach Unity, publishing or the
#: human-test gate.
USE_SCOPES = ("EVALUATION_ONLY", "CANONICAL_COMMERCIAL")

#: Every key a pin row must carry, and the only keys it may carry. A
#: closed vocabulary is why a row cannot smuggle in something like an
#: acceptance flag: an unknown key is refused by name.
PIN_FIELDS = (
    "configured",
    "exe",
    "exe_sha256",
    "required_version",
    "version_args",
    "version_pattern",
    "mode",
    "use_scope",
    "technology_id",
)

#: The fields an UNCONFIGURED row must leave empty. A path recorded
#: beside `configured = false` is two answers to one question, and the
#: reader would have to guess which one was meant.
UNCONFIGURED_MUST_BE_EMPTY = ("exe", "exe_sha256", "required_version",
                              "version_pattern")

#: The DECLARED identity of a configured executable: lower-case sha256
#: hex, exactly 64 characters. It is declared HERE, in the pin file, and
#: nowhere else -- `factory.dcc.invocation.declare_executable` reads it
#: off the ToolPin and takes no digest from any caller, so nothing that
#: prepares or runs an attempt can substitute its own. The probe, the
#: plan and the receipt each re-measure the bytes against it.
EXE_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

#: Same id discipline as every other identifier in the repository.
CAPABILITY_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")

#: The record field naming the scopes a human reviewed and permitted.
#: Absent means nobody recorded one, which is a refusal, not a default.
PERMITTED_SCOPES_FIELD = "permitted_use_scopes"

#: Adoption states that can never be READY. RESEARCH means it has not
#: been adopted; REJECTED means the question was already answered.
ADOPTION_BLOCKS_READY = ("RESEARCH", "REJECTED")

#: How much of a failing program's output is quoted back, after
#: scrubbing. Long enough to diagnose, short enough not to be a log.
EXCERPT_LIMIT = 240

DEFAULT_VERSION_TIMEOUT_S = 60


@dataclass(frozen=True)
class ToolPin:
    """One line of `config/dcc-tools.toml`, validated.

    `exe is None` and `required_version is None` are the unconfigured
    shape. They are `None` rather than `""` so that nothing downstream
    can concatenate, join or `Path()` them into a location that exists.
    """

    capability: str
    configured: bool
    exe: Path | None
    required_version: str | None
    version_args: tuple[str, ...]
    version_pattern: str
    mode: str
    use_scope: str
    technology_id: str
    #: Declared sha256 of the executable's bytes. `None` is the
    #: unconfigured shape. A configured pin without one is refused by
    #: the loader, and a ToolPin built by hand without one is refused by
    #: the probe and by `declare_executable`: an executable nobody
    #: identified is not one this factory starts.
    exe_sha256: str | None = None


# ---------------------------------------------------------------------------
# the pin file
# ---------------------------------------------------------------------------

def _refuse(message: str) -> None:
    raise DccContractError(message)


def _is_absolute(raw: str) -> bool:
    """True only for a genuinely rooted location.

    Checked under both path flavours so the rule means the same thing
    when the suite runs somewhere other than Windows: a drive-qualified
    Windows path stays absolute, and a bare name stays relative.
    """
    return Path(raw).is_absolute() or PureWindowsPath(raw).is_absolute()


def _string(capability: str, row: dict, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str):
        _refuse(f"{capability}.{key} must be a string, not {value!r}")
    return value.strip()


def _pin_from_row(source: Path, capability: str, row: Any) -> ToolPin:
    if not CAPABILITY_ID_RE.match(capability):
        _refuse(f"{source}: tool key {capability!r} must match "
                f"{CAPABILITY_ID_RE.pattern}")
    if not isinstance(row, dict):
        _refuse(f"{source}: [tools.{capability}] must be a table")

    missing = [key for key in PIN_FIELDS if key not in row]
    if missing:
        _refuse(f"{source}: [tools.{capability}] is missing "
                f"{', '.join(missing)}; a half-filled pin is refused "
                f"rather than completed with a guess")
    unknown = sorted(key for key in row if key not in PIN_FIELDS)
    if unknown:
        _refuse(f"{source}: [tools.{capability}] carries unknown "
                f"{', '.join(unknown)}; the pin vocabulary is closed, and "
                f"this file configures a location and a version — it does "
                f"not record consent to anything")

    configured = row["configured"]
    if not isinstance(configured, bool):
        _refuse(f"{capability}.configured is {configured!r}; it is a "
                f"boolean, and a truthy string is not a decision")

    mode = _string(capability, row, "mode").upper()
    if mode not in MODES:
        _refuse(f"{capability}.mode is {row['mode']!r}; expected one of "
                f"{', '.join(MODES)}")
    use_scope = _string(capability, row, "use_scope").upper()
    if use_scope not in USE_SCOPES:
        _refuse(f"{capability}.use_scope is {row['use_scope']!r}; expected "
                f"one of {', '.join(USE_SCOPES)}")

    technology_id = _string(capability, row, "technology_id")
    if not CAPABILITY_ID_RE.match(technology_id):
        _refuse(f"{capability}.technology_id is {technology_id!r} and must "
                f"match {CAPABILITY_ID_RE.pattern}; it is the key the "
                f"technology registry files the licence record under")

    args = row["version_args"]
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        _refuse(f"{capability}.version_args must be an array of strings")
    version_args = tuple(args)

    exe_raw = _string(capability, row, "exe")
    exe_sha256 = _string(capability, row, "exe_sha256")
    required_version = _string(capability, row, "required_version")
    version_pattern = _string(capability, row, "version_pattern")

    if not configured:
        set_anyway = [key for key in UNCONFIGURED_MUST_BE_EMPTY
                      if _string(capability, row, key)]
        if version_args:
            set_anyway.append("version_args")
        if set_anyway:
            _refuse(f"{capability} has configured = false while "
                    f"{', '.join(sorted(set_anyway))} is set; that is two "
                    f"answers to one question. An unconfigured pin carries "
                    f"no path and no version")
        return ToolPin(
            capability=capability, configured=False, exe=None,
            required_version=None, version_args=(), version_pattern="",
            mode=mode, use_scope=use_scope, technology_id=technology_id)

    if not exe_raw:
        _refuse(f"{capability} has configured = true with an empty exe; an "
                f"empty path means 'not configured' and is never resolved "
                f"against the current directory")
    if not _is_absolute(exe_raw):
        _refuse(f"{capability}.exe is {exe_raw!r}, which is not absolute; "
                f"a bare name would be looked up relative to whatever "
                f"directory the process happens to be in, and there is no "
                f"fallback to an arbitrary executable")
    if not exe_sha256:
        _refuse(f"{capability} has configured = true with an empty "
                f"exe_sha256; the executable is identified by the sha256 "
                f"of its bytes, declared here and measured before every "
                f"launch. A path alone names a location, not a program")
    if not EXE_SHA256_RE.match(exe_sha256):
        _refuse(f"{capability}.exe_sha256 is {exe_sha256!r}, which is not a "
                f"lower-case 64-character sha256 hex digest; a malformed "
                f"identity is refused, never normalised")
    if not required_version:
        _refuse(f"{capability} has configured = true with an empty "
                f"required_version; the version is pinned exactly, the way "
                f"config/factory.toml pins Blender. There is no range")
    if not version_args:
        # NO VERSION COMMAND. Some programs cannot report their version
        # on the command line (AutoRemesher 1.2.0 prints an empty one).
        # Their identity is the digest alone; required_version is the
        # LABEL of those bytes, verified out of band. A pattern with
        # nothing to read is refused as two answers to one question.
        if version_pattern:
            _refuse(f"{capability} has an empty version_args and a "
                    f"version_pattern; with no version command there is "
                    f"no output to match, and the pattern would be a claim")
    else:
        if not version_pattern:
            _refuse(f"{capability} has configured = true with an empty "
                    f"version_pattern; without it the reported version cannot "
                    f"be read, and an unread version is not a match")
        try:
            compiled = re.compile(version_pattern)
        except re.error as exc:
            _refuse(f"{capability}.version_pattern is not a valid regex: {exc}")
        else:
            if compiled.groups < 1:
                _refuse(f"{capability}.version_pattern has no capturing group; "
                        f"one group must capture the version itself")

    return ToolPin(
        capability=capability, configured=True, exe=Path(exe_raw),
        required_version=required_version, version_args=version_args,
        version_pattern=version_pattern, mode=mode, use_scope=use_scope,
        technology_id=technology_id, exe_sha256=exe_sha256)


def load_pins(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, ToolPin]:
    """Read the pin file, or refuse. Absent is a refusal, not an empty pass."""
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise DccContractError(
            f"cannot read DCC tool pins at {source}: {exc}") from None
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise DccContractError(
            f"{source} is not valid TOML: {exc}") from None

    stray = sorted(key for key in document if key != "tools")
    if stray:
        raise DccContractError(
            f"{source} carries top-level {', '.join(stray)}; every pin "
            f"lives under [tools.<capability>]")
    tools = document.get("tools")
    if not isinstance(tools, dict) or not tools:
        raise DccContractError(
            f"{source} must define a non-empty [tools] table; a pin file "
            f"with no tools in it would report nothing and refuse nothing")
    return {capability: _pin_from_row(source, capability, row)
            for capability, row in sorted(tools.items())}


# ---------------------------------------------------------------------------
# the licensing gate
# ---------------------------------------------------------------------------

def _unclear_licence_fields(record: dict) -> list[str]:
    """Licence blocks whose status is UNKNOWN or UNVERIFIED."""
    unclear: list[str] = []
    for field in techreg.NAMED_LICENCE_BLOCKS:
        block = record.get(field)
        if isinstance(block, dict) and block.get("status") in techreg.UNCLEAR_STATUSES:
            unclear.append(field)
    deps = record.get("dependency_licenses")
    if isinstance(deps, list):
        for index, dep in enumerate(deps):
            if isinstance(dep, dict) and dep.get("status") in techreg.UNCLEAR_STATUSES:
                unclear.append(f"dependency_licenses[{index}]")
    return unclear


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def readiness_problems(record: Any, use_scope: str, *,
                       technology_id: str | None = None,
                       registry_path: str | Path | None = None) -> list[str]:
    """Every reason this technology may not be used at this scope.

    `[]` is the only clearance, and it is a statement about what the
    REGISTRY RECORDS, not about what the vendor's website says today.
    """
    technology_id = technology_id or "<unnamed>"
    if use_scope not in USE_SCOPES:
        return [f"use_scope {use_scope!r} is not one of "
                f"{', '.join(USE_SCOPES)}; an unrecognised scope grants "
                f"nothing"]

    if record is None:
        return [f"technology {technology_id!r} is not registered in the "
                f"technology registry; an unregistered technology is "
                f"refused, never skipped"]
    if not isinstance(record, dict):
        return [f"technology {technology_id!r} has a malformed registry "
                f"record; it must be an object"]

    problems: list[str] = [
        f"{violation['rule']} at {violation['field']}: {violation['message']}"
        for violation in techreg.check_record(technology_id, record)]

    unclear = _unclear_licence_fields(record)
    if unclear:
        problems.append(
            f"{', '.join(unclear)} is UNKNOWN or UNVERIFIED; an unread "
            f"licence caps adoption at RESEARCH and can never be READY. "
            f"Read the primary source and record it — do not accept terms "
            f"to find out")

    adoption = record.get("adoption_status")
    if adoption in ADOPTION_BLOCKS_READY:
        problems.append(
            f"adoption_status is {adoption}; a technology that has not "
            f"been adopted is not available for use, and REJECTED is an "
            f"answer that referencing it again does not re-open")

    permitted = record.get(PERMITTED_SCOPES_FIELD)
    if not isinstance(permitted, list) or use_scope not in permitted:
        problems.append(
            f"the record does not record {use_scope} among "
            f"{PERMITTED_SCOPES_FIELD} ({permitted!r}); a scope nobody "
            f"reviewed and wrote down is refused")

    if use_scope == "CANONICAL_COMMERCIAL":
        # SALE-BOUND OUTPUT ASKS A SECOND, HARDER QUESTION. Clearance to
        # evaluate says nothing about the right to sell what came out,
        # so the canonical gate is re-asked through the registry's own
        # enforcement point rather than re-implemented here.
        kwargs = {} if registry_path is None else {"registry_path": registry_path}
        try:
            techreg.check_technology_references(
                [technology_id], for_canonical_output=True, **kwargs)
        except techreg.TechnologyRegistryError as exc:
            problems.extend(
                f"{violation['rule']}: {violation['message']}"
                for violation in exc.errors)

    return _dedupe(problems)


# ---------------------------------------------------------------------------
# reading a version, without pretending
# ---------------------------------------------------------------------------

#: A value that follows one of these words is a credential, whatever
#: else the line says. Excerpts exist to explain a refusal, not to
#: archive somebody's licence key.
_CREDENTIAL_RE = re.compile(
    r"(?i)\b((?:api[_-]?key|licen[cs]e[_-]?key|serial(?:[_-]?number)?|"
    r"activation[_-]?code|token|password|passwd|secret|bearer|auth)"
    r"\s*[:=]\s*)(\S+)")

#: Anything long and opaque is treated the same way. A key that appears
#: without an introducing word is still a key.
_OPAQUE_RUN_RE = re.compile(r"\b[A-Za-z0-9+/=_-]{24,}\b")

REDACTED = "[redacted]"


def scrub(text: str) -> str:
    """Remove credential-shaped values from text destined for a reason."""
    cleaned = _CREDENTIAL_RE.sub(lambda m: m.group(1) + REDACTED, text)
    return _OPAQUE_RUN_RE.sub(REDACTED, cleaned)


def _as_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return "" if value is None else str(value)


def _read_completed(completed: Any) -> tuple[int, str, str]:
    """Accept a `CompletedProcess`-shaped result, or plain output text."""
    if isinstance(completed, (str, bytes)):
        return 0, _as_text(completed), ""
    return (
        int(getattr(completed, "returncode", 0) or 0),
        _as_text(getattr(completed, "stdout", "")),
        _as_text(getattr(completed, "stderr", "")),
    )


def _excerpt(stdout: str, stderr: str) -> str:
    joined = " ".join(part.strip() for part in (stdout, stderr) if part.strip())
    cleaned = scrub(joined)
    if len(cleaned) > EXCERPT_LIMIT:
        cleaned = cleaned[:EXCERPT_LIMIT] + "..."
    return cleaned or "<no output>"


def parse_version(output: str, pattern: str) -> str | None:
    """The captured version, or None. None is REFUSED, never assumed."""
    if not pattern:
        return None
    try:
        match = re.search(pattern, output)
    except re.error:
        return None
    return match.group(1).strip() if match else None


def default_version_runner(argv: list[str], *,
                           timeout_s: int = DEFAULT_VERSION_TIMEOUT_S):
    """Run one pinned executable with its own version arguments.

    Supplied for callers that opt in; it is NOT the default, because
    starting a third-party program is an action a caller should choose.
    The launcher is imported inside this function so that importing this
    module can never start anything, and no shell is involved.
    """
    import subprocess  # noqa: PLC0415 — deliberately not at module scope

    return subprocess.run(list(argv), capture_output=True, text=True,
                          timeout=timeout_s, shell=False)


# ---------------------------------------------------------------------------
# the probes
# ---------------------------------------------------------------------------

def _default_exists(path: Path) -> bool:
    return Path(path).is_file()


def observation(pin: ToolPin, state: ToolState, *reasons: str,
                observed_version: str | None = None) -> ToolObservation:
    return ToolObservation(
        capability=pin.capability,
        technology_id=pin.technology_id,
        state=state,
        exe=pin.exe,
        required_version=pin.required_version,
        observed_version=observed_version,
        mode=pin.mode,
        use_scope=pin.use_scope,
        reasons=tuple(reasons),
    )


def _registry_records(registry_path: str | Path
                      ) -> tuple[dict[str, dict] | None, list[str]]:
    try:
        registry = techreg.load_registry(registry_path)
    except techreg.TechnologyRegistryError as exc:
        return None, [f"{violation['rule']}: {violation['message']}"
                      for violation in exc.errors]
    return techreg.normalise(registry), []


def _default_digest(path: Path) -> str | None:
    """sha256 of the bytes at `path`, or None when there is no file to
    read. Junctions and symlinks are not followed: the pin names the
    file itself or nothing."""
    from factory.dcc.exchange import sha256_file
    from factory.dcc.invocation import has_reparse_point

    target = Path(path)
    if has_reparse_point(target) or not target.is_file():
        return None
    return sha256_file(target)


def identity_problems(pin: ToolPin, *,
                      digest: Callable[[Path], str | None] | None = None
                      ) -> tuple[str | None, list[str]]:
    """Measure the configured executable against its declared digest.

    Returns `(measured, problems)`. `measured` is the sha256 actually
    read from the bytes at the pinned path, or None when nothing could
    be read. `problems` is empty only when a well-formed declaration
    exists AND the bytes hash to it. Missing, malformed, unreadable and
    mismatched are four different sentences and each is refused.
    """
    declared = pin.exe_sha256
    if not declared:
        return None, [f"{pin.capability} declares no exe_sha256; an "
                      f"executable nobody identified is not started, not "
                      f"even to read its version"]
    if not EXE_SHA256_RE.match(declared):
        return None, [f"{pin.capability}.exe_sha256 is malformed: "
                      f"{declared!r}"]
    if pin.exe is None:
        return None, [f"{pin.capability} has no executable path to measure"]
    measured = (digest or _default_digest)(pin.exe)
    if measured is None:
        return None, [f"the executable identity of {pin.capability} could "
                      f"not be measured: no readable file at {pin.exe} "
                      f"(a junction or symlink is not followed)"]
    if measured != declared:
        return measured, [f"executable identity mismatch for "
                          f"{pin.capability}: {pin.exe} is declared as "
                          f"{declared} and its bytes hash to {measured}; "
                          f"same path, different program, and it is not "
                          f"started"]
    return measured, []


def probe_one(pin: ToolPin,
              registry_path: str | Path = techreg.DEFAULT_REGISTRY_PATH,
              runner: Callable[[list[str]], Any] | None = None,
              *, exists: Callable[[Path], bool] | None = None,
              digest: Callable[[Path], str | None] | None = None
              ) -> ToolObservation:
    """Observe one tool. Read-only, and honest about what it did not do.

    `runner=None` means "do not start anything"; the probe then reports
    at most `INSTALLED_UNVERIFIED`, because a file on disk is not a
    verified version.

    The executable's IDENTITY is measured before its licence is read
    and before it is started: bytes at the pinned path against the
    declared `exe_sha256`. A substituted program at the right path is
    `REFUSED` here and never launched, not even for `--version`.
    """
    if not pin.configured:
        return observation(
            pin, ToolState.ABSENT,
            f"{pin.capability} is not configured in the pin file; an empty "
            f"path is data meaning 'not configured', and it is never "
            f"resolved to the current directory or looked up as a name")

    is_file = exists or _default_exists
    if pin.exe is None or not is_file(pin.exe):
        return observation(
            pin, ToolState.ABSENT,
            f"the configured executable is missing: {pin.exe}. The pinned "
            f"location is the only one considered; nothing else is tried")

    _measured, identity = identity_problems(pin, digest=digest)
    if identity:
        return observation(pin, ToolState.REFUSED, *identity)

    # THE LICENCE IS READ BEFORE THE PROGRAM IS STARTED, so a tool whose
    # terms nobody has read is never launched just to find out its
    # version. Starting it is not free of consequence: first launch is
    # where an installer asks to accept terms or sign in.
    records, load_problems = _registry_records(registry_path)
    if load_problems:
        return observation(pin, ToolState.LICENSE_ACTION_REQUIRED, *load_problems)
    record = (records or {}).get(pin.technology_id)
    problems = readiness_problems(record, pin.use_scope,
                                  technology_id=pin.technology_id,
                                  registry_path=registry_path)
    if problems:
        return observation(pin, ToolState.LICENSE_ACTION_REQUIRED, *problems)

    if not pin.version_args:
        # identity_problems already proved the bytes are the declared
        # ones; there is no version command to run, so nothing is started
        return observation(
            pin, ToolState.READY,
            f"{pin.capability} declares no version command; READY rests on "
            f"the executable's bytes hashing to the pinned exe_sha256 "
            f"({_measured}), a stronger identity than a version string. "
            f"required_version {pin.required_version!r} is the label of "
            f"those bytes and is verified out of band, not from stdout",
            observed_version=None)

    if runner is None:
        return observation(
            pin, ToolState.INSTALLED_UNVERIFIED,
            f"the pinned executable is present at {pin.exe} and its version "
            f"is not verified, because no version reader was supplied and "
            f"this probe does not start programs on its own")

    argv = [str(pin.exe), *pin.version_args]
    try:
        completed = runner(argv)
    except Exception as exc:
        return observation(
            pin, ToolState.REFUSED,
            f"the version reader did not complete: "
            f"{scrub(f'{type(exc).__name__}: {exc}')}")

    returncode, stdout, stderr = _read_completed(completed)
    if returncode != 0:
        return observation(
            pin, ToolState.REFUSED,
            f"the version reader exited {returncode}: "
            f"{_excerpt(stdout, stderr)}")

    version = parse_version(f"{stdout}\n{stderr}", pin.version_pattern)
    if version is None:
        return observation(
            pin, ToolState.REFUSED,
            f"could not read a version from the output of {pin.exe}; "
            f"failing to measure is not passing. Output: "
            f"{_excerpt(stdout, stderr)}")

    if version != pin.required_version:
        return observation(
            pin, ToolState.VERSION_MISMATCH,
            f"required exactly {pin.required_version}, found {version}; the "
            f"pin is authoritative and there is no version range",
            observed_version=version)

    return observation(pin, ToolState.READY, observed_version=version)


def probe_all(config_path: str | Path = DEFAULT_CONFIG_PATH,
              registry_path: str | Path = techreg.DEFAULT_REGISTRY_PATH,
              runner: Callable[[list[str]], Any] | None = None,
              *, exists: Callable[[Path], bool] | None = None
              ) -> tuple[ToolObservation, ...]:
    """Observe every pinned tool, in a stable order."""
    pins = load_pins(config_path)
    return tuple(probe_one(pins[capability], registry_path, runner,
                           exists=exists)
                 for capability in sorted(pins))
