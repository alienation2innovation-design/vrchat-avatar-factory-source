"""Plan, launch and MEASURE one invocation of an external tool.

THE RECEIPT IS WRITTEN BY THE ADAPTER AROUND THE PROCESS, NEVER BY THE
TOOL. Every field in it is something this module observed: the
executable's bytes by digest, the version the program actually
reported, the exact argument vector that was passed, the environment
allow-list that was applied, when the process started and ended, how
it exited, the digests of its captured stdout and stderr, and every
declared output by digest and size. A receipt the tool could write
would be the tool grading itself, so a file the tool leaves at the
receipt's path is moved aside as evidence and the run is refused.

TWO KINDS OF REFUSAL, AND THEY LOOK DIFFERENT ON PURPOSE.

*Before launch* -- a shell string, an argument naming a file the plan
never declared, an output that would land outside the attempt, an
executable whose bytes or version are not the pinned ones, an input
whose digest moved between `prepare` and `invoke` -- RAISES
`DccContractError` and writes nothing. A receipt is a measurement of a
process, and no process ran.

*After the run* -- a declared output the tool did not produce, a file
written into the immutable exchange or into the adapter's own
directory, an operator handoff with no instruction, a process the
adapter had to kill -- is recorded in the receipt with outcome
`REFUSED` and the reasons in `refusals[]`, because bytes were spent and
the record of them is evidence. Neither kind is `FAILED`. `FAILED` is
reserved for a tool that RAN TO COMPLETION and reported failure itself.

`OPERATOR_ACTION_REQUIRED` is the fourth outcome. An interactive tool
exits `OPERATOR_ACTION_EXIT_CODE` (75, sysexits' EX_TEMPFAIL: "try
again later", which is exactly what a human handoff is) and leaves an
instruction file in its work directory. The receipt carries that
instruction. It is not a success -- nothing may be sealed from it --
and it is not a failure -- nothing is retried because of it.
`is_success`, `is_failure` and `is_operator_action` are three separate
questions so that no caller can collapse them.

CONTAINMENT IS CHECKED ON RESOLVED PATHS. A junction or symlink that
sits textually inside the attempt and points elsewhere is refused
without being followed; the check is local to this module rather than
imported from the Unity clone code, because the DCC adapter may not
depend on `factory.unity`.

Nothing here imports the Blender Python module, launches Blender or
takes the writer lease. The tool under test in the unit suite is a
Python script started through `sys.executable`; no real DCC
application is present on any machine this repository runs on.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Iterable, Mapping

from factory.dcc.attempts import ATTEMPT_MANIFEST, AttemptRecord, read_attempt
from factory.dcc.capabilities import ToolPin, parse_version, scrub
from factory.dcc.exchange import (read_exchange_record, repo_relative,
                                  sha256_file, verify_exchange,
                                  write_json_exclusive)
from factory.dcc.model import Artifact, DccContractError
from factory.dcc.schema import validate

# ----------------------------------------------------------- vocabulary

RECEIPT_SCHEMA = "dcc-invocation-receipt/0.1.0"
PLAN_SCHEMA = "dcc-invocation-plan/0.1.0"

#: The receipt's closed outcome set, mirrored from the schema.
COMPLETED = "COMPLETED"
FAILED = "FAILED"
OPERATOR_ACTION_REQUIRED = "OPERATOR_ACTION_REQUIRED"
REFUSED = "REFUSED"
OUTCOMES = (COMPLETED, FAILED, OPERATOR_ACTION_REQUIRED, REFUSED)

#: sysexits.h EX_TEMPFAIL. An interactive tool exits with this to hand
#: back to a human; anything else non-zero is a failure of its own.
OPERATOR_ACTION_EXIT_CODE = 75

#: Where an interactive tool leaves its instruction, relative to its
#: work directory. Required whenever it exits 75; an unexplained handoff
#: is refused.
OPERATOR_INSTRUCTION_FILE = "operator-instruction.txt"

#: Inside one attempt: the tool's cwd and the only place its declared
#: outputs may land, and the adapter's own directory, which the tool may
#: not write into at all.
WORK_DIRECTORY = "work"
ADAPTER_DIRECTORY = "adapter"

#: Files the adapter itself owns inside ADAPTER_DIRECTORY. Anything else
#: found there after the run was written by the tool.
PLAN_NAME = "invocation-plan.json"
RECEIPT_NAME = "invocation-receipt.json"
STDOUT_NAME = "stdout.log"
STDERR_NAME = "stderr.log"
ADAPTER_OWNED = frozenset({PLAN_NAME, RECEIPT_NAME, STDOUT_NAME, STDERR_NAME})

#: Where a file the tool wrote into the adapter directory is moved. Kept
#: as evidence; never read as a receipt.
TOOL_WRITTEN_DIRECTORY = "tool-written.ignored"

DEFAULT_TIMEOUT_S = 3600
VERSION_TIMEOUT_S = 60

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

#: A version that describes a SET rather than a point. Any of these in
#: a pinned version means the pin does not name one executable.
_FLOATING_MARKERS = ("*", ">", "<", "~", "^", "||", " - ", "+")
_FLOATING_WORDS = frozenset({"latest", "stable", "current", "nightly",
                             "head", "main", "master", "any"})
_FLOATING_X_RE = re.compile(r"(^|[.\-])x($|[.\-])", re.IGNORECASE)


# --------------------------------------------------------------- values


@dataclass(frozen=True)
class ExecutableIdentity:
    """The executable the plan will accept: a path, its digest, and the
    exact version it must report. Declared at `prepare`, re-measured at
    `invoke`."""

    path: Path
    sha256: str
    version: str


@dataclass(frozen=True)
class InvocationPlan:
    """Everything `invoke` will check, bound at `prepare`.

    `argv` and `environment_allowlist` are tuples so the plan is
    hashable and cannot be appended to after it is written. `inputs`
    are the exchange artifacts this invocation may read, by digest;
    `outputs` are `(role, repo-relative path)` pairs the tool must
    produce, all inside `work_dir`.
    """

    repo_root: Path
    attempt: AttemptRecord
    capability: str
    technology_id: str
    executable: ExecutableIdentity
    version_args: tuple[str, ...]
    version_pattern: str
    argv: tuple[str, ...]
    environment_allowlist: tuple[str, ...]
    inputs: tuple[Artifact, ...]
    input_manifest_path: Path
    input_manifest_sha256: str
    outputs: tuple[tuple[str, str], ...]
    work_dir: Path
    adapter_dir: Path
    timeout_s: int
    prepared_utc: str

    @property
    def work_dir_relative(self) -> str:
        return repo_relative(self.repo_root, self.work_dir)

    @property
    def receipt_path(self) -> Path:
        return self.adapter_dir / RECEIPT_NAME

    def to_document(self) -> dict:
        return {
            "schema": PLAN_SCHEMA,
            "attempt_path": repo_relative(self.repo_root, self.attempt.path),
            "capability": self.capability,
            "technology_id": self.technology_id,
            "executable": {"path": str(self.executable.path),
                           "sha256": self.executable.sha256,
                           "version": self.executable.version},
            "version_args": list(self.version_args),
            "version_pattern": self.version_pattern,
            "argv": list(self.argv),
            "environment_allowlist": list(self.environment_allowlist),
            "inputs": [asdict(row) for row in self.inputs],
            "input_manifest_path": repo_relative(self.repo_root,
                                                 self.input_manifest_path),
            "input_manifest_sha256": self.input_manifest_sha256,
            "outputs": [{"role": role, "path": path}
                        for role, path in self.outputs],
            "work_dir": repo_relative(self.repo_root, self.work_dir),
            "adapter_dir": repo_relative(self.repo_root, self.adapter_dir),
            "timeout_s": self.timeout_s,
            "prepared_utc": self.prepared_utc,
        }


@dataclass(frozen=True)
class InvocationReceipt:
    """The written receipt, as values. `document` is what is on disk."""

    path: Path
    document: dict
    outcome: str
    operator_instruction: str | None

    @property
    def refusals(self) -> tuple[str, ...]:
        return tuple(self.document.get("refusals", []))

    @property
    def artifacts(self) -> tuple[Artifact, ...]:
        return tuple(Artifact(**row) for row in self.document["artifacts"])


def is_success(receipt: InvocationReceipt) -> bool:
    """Exactly COMPLETED. Not OPERATOR_ACTION_REQUIRED."""
    return receipt.outcome == COMPLETED


def is_failure(receipt: InvocationReceipt) -> bool:
    """Exactly FAILED: the tool ran and reported failure itself. Not
    OPERATOR_ACTION_REQUIRED, and not REFUSED either -- a refusal is the
    adapter's verdict about the run, not the tool's."""
    return receipt.outcome == FAILED


def is_operator_action(receipt: InvocationReceipt) -> bool:
    return receipt.outcome == OPERATOR_ACTION_REQUIRED


# ------------------------------------------------------------ plumbing


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def has_reparse_point(path) -> bool:
    """A junction or symlink at exactly this path, without following it."""
    try:
        info = Path(path).lstat()
    except OSError:
        return False
    attributes = getattr(info, "st_file_attributes", None)
    if attributes is not None:
        return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    return stat.S_ISLNK(info.st_mode)


def contained(root, candidate, what: str = "path") -> Path:
    """Resolve `candidate` and refuse anything that leaves `root`.

    The RESOLVED path is what is compared, so `a/../../x` cannot pass
    by looking relative. Then the lexical path is compared with the
    resolved one: if they differ, some component is a junction or
    symlink, and the first such component between the candidate and
    the root is named in the refusal. A link pointing at a sibling
    inside the root is refused too -- a redirect inside the tree is
    still a redirect, and the bytes are not where the path says.
    """
    base = Path(root).resolve()
    raw = Path(candidate)
    lexical = raw if raw.is_absolute() else base / raw
    lexical = Path(os.path.normpath(str(lexical)))
    resolved = lexical.resolve()

    if resolved != base and base not in resolved.parents:
        raise DccContractError(
            f"{what} resolves outside {base}: {candidate!s} -> {resolved}; "
            f"containment is checked on the resolved path, never on the "
            f"string")

    if lexical != resolved:
        for parent in [lexical, *lexical.parents]:
            if parent == base:
                break
            if has_reparse_point(parent):
                raise DccContractError(
                    f"{what} passes through a junction or symlink at "
                    f"{parent}, so the path is textually inside {base} and "
                    f"the bytes are somewhere else; refused without "
                    f"following it")
    return resolved


def exact_version(version, what: str) -> str:
    """The version string, if it names exactly one release."""
    if not isinstance(version, str) or not version.strip():
        raise DccContractError(
            f"{what} is empty; the version is pinned exactly and there "
            f"is no default")
    text = version.strip()
    lowered = text.lower()
    if lowered in _FLOATING_WORDS or any(m in text for m in _FLOATING_MARKERS) \
            or _FLOATING_X_RE.search(text):
        raise DccContractError(
            f"{what} is {version!r}, which names a range or a moving "
            f"target rather than one exact version; the pin is exact and "
            f"there is no range")
    return text


def filtered_environment(allowlist: Iterable[str],
                         source: Mapping[str, str] | None = None) -> dict:
    """Only the named variables, taken from `source`, in order.

    A name that is not set in `source` is simply absent from the child;
    nothing is invented. The allow-list itself must be well-formed --
    strings, unique, shaped like variable names -- because a malformed
    entry is a rule nobody can read.
    """
    if isinstance(allowlist, (str, bytes)) or not isinstance(
            allowlist, Iterable):
        raise DccContractError(
            f"the environment allow-list must be a sequence of variable "
            f"names, not {type(allowlist).__name__}")
    names = list(allowlist)
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not ENV_NAME_RE.match(name):
            raise DccContractError(
                f"environment allow-list entry {name!r} is not a variable "
                f"name")
        if name in seen:
            raise DccContractError(
                f"environment allow-list names {name!r} twice")
        seen.add(name)
    origin = os.environ if source is None else source
    return {name: origin[name] for name in names if name in origin}


def _hex_digest(value, what: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.match(value.strip()):
        raise DccContractError(
            f"{what} is missing or is not a sha256 hex digest: {value!r}; "
            f"an executable without a declared digest is an executable "
            f"nothing identified")
    return value.strip()


def declare_executable(pin: ToolPin) -> ExecutableIdentity:
    """Bind the pinned executable by path, DECLARED digest and exact
    version. The digest is `pin.exe_sha256` and nothing else: there is
    no parameter for it, so no caller -- CLI, gateway, agent, test --
    can hand this function a digest of its own choosing. The pin file
    is the one place an executable's identity is declared;
    `plan_invocation` measures the bytes against it at prepare,
    `run_invocation` measures again before launch and again after."""
    if not isinstance(pin, ToolPin):
        raise DccContractError(
            f"the executable identity comes from a ToolPin, not "
            f"{type(pin).__name__}")
    if not pin.configured or pin.exe is None or pin.required_version is None:
        raise DccContractError(
            f"{pin.capability} is not configured in the pin file; an "
            f"unconfigured tool has no executable to declare")
    version = exact_version(pin.required_version,
                            f"{pin.capability}.required_version")
    return ExecutableIdentity(path=Path(pin.exe),
                              sha256=_hex_digest(
                                  pin.exe_sha256,
                                  f"{pin.capability}.exe_sha256 (declared in "
                                  f"the pin file)"),
                              version=version)


def _measure_executable(identity: ExecutableIdentity, when: str) -> str:
    exe = identity.path
    if has_reparse_point(exe):
        raise DccContractError(
            f"the executable {exe} is a junction or symlink; the pin must "
            f"name the file itself")
    if not exe.is_file():
        raise DccContractError(
            f"the pinned executable is missing at {when}: {exe}; the "
            f"pinned location is the only one considered")
    found = sha256_file(exe)
    if found != identity.sha256:
        raise DccContractError(
            f"executable sha256 mismatch at {when}: {exe} was declared as "
            f"{identity.sha256} and its bytes hash to {found}; same path, "
            f"different program")
    return found


# ------------------------------------------------------------- planning


def _is_path_like(root: Path, work_dir: Path, token: str) -> Path | None:
    """The absolute path a token names, or None for an opaque token.

    An absolute path of either flavour is always a claim. A relative
    token is a claim when it contains a separator or when it names
    something that exists relative to the work directory. A bare flag
    like `--fast` is opaque.
    """
    if not token:
        return None
    if Path(token).is_absolute() or PureWindowsPath(token).is_absolute():
        return Path(token)
    # `--input=C:\x` and `key=../y`: the value after the first `=` is
    # judged on its own, so the flag form cannot smuggle a path past
    # the check that the bare form would fail. Decided BEFORE the
    # separator test, because `--in=C:\x` contains a separator and
    # would otherwise be joined under the work directory as a name.
    head, equals, value = token.partition("=")
    if equals and head and "/" not in head and "\\" not in head:
        return _is_path_like(root, work_dir, value)
    if "/" in token or "\\" in token or token in (".", ".."):
        return work_dir / token
    if (work_dir / token).exists():
        return work_dir / token
    return None


def _checked_argv(argv, executable: ExecutableIdentity, root: Path,
                  attempt_root: Path, work_dir: Path,
                  inputs: tuple[Artifact, ...]) -> tuple[str, ...]:
    if isinstance(argv, (str, bytes)):
        raise DccContractError(
            "argv is a shell string; the contract takes an argument VECTOR "
            "and never a command line, because a string is parsed by a "
            "shell and a vector is not")
    try:
        vector = list(argv)
    except TypeError:
        raise DccContractError(
            f"argv must be a sequence of strings, not "
            f"{type(argv).__name__}") from None
    if not vector:
        raise DccContractError("argv is empty; there is nothing to run")
    for index, token in enumerate(vector):
        if not isinstance(token, str):
            raise DccContractError(
                f"argv[{index}] is {type(token).__name__}, not str; every "
                f"argument is passed exactly as written")

    exe_resolved = executable.path.resolve()
    first = Path(vector[0])
    if not first.is_absolute() or first.resolve() != exe_resolved:
        raise DccContractError(
            f"argv[0] is {vector[0]!r} and the declared executable is "
            f"{executable.path}; the vector starts with the pinned program "
            f"and nothing is looked up on PATH")

    declared = {(root / row.path).resolve() for row in inputs}
    for index, token in enumerate(vector[1:], start=1):
        claim = _is_path_like(root, work_dir, token)
        if claim is None:
            continue
        lexical = Path(os.path.normpath(str(claim)))
        resolved = lexical.resolve()
        if resolved == exe_resolved:
            continue
        if resolved in declared:
            # a declared input may not be reached through a link either
            contained(root, claim, f"argv[{index}]")
            continue
        try:
            contained(attempt_root, claim, f"argv[{index}]")
        except DccContractError:
            raise DccContractError(
                f"argv[{index}] names {token!r}, which is neither a "
                f"declared input of this plan nor inside the attempt "
                f"{attempt_root}; a path the tool can read or write must "
                f"be declared, and naming the approved master is not "
                f"declaring it") from None
    return tuple(vector)


def _checked_inputs(exchange, roles) -> tuple[Artifact, ...]:
    if isinstance(roles, (str, bytes)):
        raise DccContractError("inputs must be a sequence of exchange roles")
    wanted = list(roles or [])
    if not wanted:
        raise DccContractError(
            "a plan declares at least one input role; an invocation with "
            "nothing to read has nothing bound to it")
    rows: list[Artifact] = []
    seen: set[str] = set()
    for role in wanted:
        if not isinstance(role, str) or not role:
            raise DccContractError(f"input role {role!r} is not a role name")
        if role in seen:
            raise DccContractError(f"input role {role!r} is listed twice")
        seen.add(role)
        artifact = exchange.artifact(role)  # refuses an undeclared role
        on_disk = exchange.repo_root / artifact.path
        found = sha256_file(on_disk)
        if found != artifact.sha256:
            raise DccContractError(
                f"input {role!r} ({artifact.path}) has changed since the "
                f"exchange was sealed: declared {artifact.sha256}, found "
                f"{found}")
        rows.append(artifact)
    return tuple(rows)


def _checked_outputs(outputs, root: Path, attempt_root: Path,
                     work_dir: Path) -> tuple[tuple[str, str], ...]:
    if not isinstance(outputs, Mapping) or not outputs:
        raise DccContractError(
            "a plan declares at least one output as {role: relative path}; "
            "a run expected to produce nothing cannot be told apart from a "
            "run that produced nothing")
    rows: list[tuple[str, str]] = []
    taken: set[Path] = set()
    for role, relative in outputs.items():
        if not isinstance(role, str) or not role.strip():
            raise DccContractError(f"output role {role!r} is not a role name")
        if not isinstance(relative, str) or not relative.strip():
            raise DccContractError(
                f"output {role!r} has no path")
        as_path = Path(relative)
        if as_path.is_absolute() or PureWindowsPath(relative).is_absolute() \
                or as_path.anchor or PureWindowsPath(relative).anchor \
                or ".." in as_path.parts:
            raise DccContractError(
                f"output {role!r} is {relative!r}; outputs are named "
                f"relative to the work directory and stay inside it")
        target = contained(work_dir, as_path, f"output {role!r}")
        if target == work_dir:
            raise DccContractError(f"output {role!r} names the work directory")
        if target in taken:
            raise DccContractError(
                f"two outputs would land on {target.name}; each output is "
                f"one file")
        taken.add(target)
        rows.append((role, repo_relative(root, target)))
    return tuple(rows)


def plan_invocation(repo_root, attempt: AttemptRecord, pin: ToolPin, *,
                    argv, environment_allowlist,
                    inputs, outputs, timeout_s: int | None = None
                    ) -> InvocationPlan:
    """Bind everything `run_invocation` will check, and write the plan.

    There is deliberately NO `executable_sha256` parameter: the declared
    digest is the pin's, and a keyword for it would be a caller
    override. Order matters: the executable is declared and MEASURED first, the
    inputs are re-hashed against the sealed exchange, the outputs are
    contained, and only then is the argument vector judged against
    those declarations -- so every refusal names the rule it broke
    rather than a consequence of it.
    """
    root = Path(repo_root).resolve()
    if not isinstance(attempt, AttemptRecord):
        raise DccContractError(
            f"plan_invocation needs an AttemptRecord, not "
            f"{type(attempt).__name__}")
    attempt_root = contained(root, attempt.path, "attempt root")
    if not (attempt_root / ATTEMPT_MANIFEST).is_file():
        raise DccContractError(
            f"{attempt_root} is not an attempt; open one with "
            f"create_attempt first")
    if attempt.return_manifest_path.exists():
        raise DccContractError(
            f"attempt {attempt.attempt_id!r} is already sealed; a new run "
            f"is a new attempt")

    adapter_dir = attempt_root / ADAPTER_DIRECTORY
    work_dir = attempt_root / WORK_DIRECTORY
    if (adapter_dir / PLAN_NAME).exists():
        raise DccContractError(
            f"attempt {attempt.attempt_id!r} already carries a plan at "
            f"{adapter_dir / PLAN_NAME}; one attempt is one invocation")

    identity = declare_executable(pin)
    _measure_executable(identity, "prepare")
    allowlist = _names_only(environment_allowlist)

    manifest_path = contained(root, root / attempt.exchange_path,
                              "input manifest")
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != attempt.exchange_sha256:
        raise DccContractError(
            f"the input manifest {attempt.exchange_path} hashes to "
            f"{manifest_sha} and the attempt was opened against "
            f"{attempt.exchange_sha256}")
    exchange = read_exchange_record(root, manifest_path)

    bound_inputs = _checked_inputs(exchange, inputs)
    bound_outputs = _checked_outputs(outputs, root, attempt_root, work_dir)
    vector = _checked_argv(argv, identity, root, attempt_root, work_dir,
                           bound_inputs)

    if timeout_s is None:
        timeout_s = DEFAULT_TIMEOUT_S
    if not isinstance(timeout_s, int) or timeout_s <= 0:
        raise DccContractError(
            f"timeout_s must be a positive integer, not {timeout_s!r}")

    plan = InvocationPlan(
        repo_root=root, attempt=attempt, capability=pin.capability,
        technology_id=pin.technology_id, executable=identity,
        version_args=tuple(pin.version_args),
        version_pattern=pin.version_pattern,
        argv=vector, environment_allowlist=allowlist, inputs=bound_inputs,
        input_manifest_path=manifest_path, input_manifest_sha256=manifest_sha,
        outputs=bound_outputs, work_dir=work_dir, adapter_dir=adapter_dir,
        timeout_s=timeout_s, prepared_utc=utc_now())
    write_plan(plan)
    return plan


def _names_only(allowlist) -> tuple[str, ...]:
    """The validated allow-list names, whether or not they are set now.

    The plan records the RULE, not the values: which names may pass.
    The values are read from the host at `invoke`, and the receipt
    records the same names, so a reader can tell what was allowed
    without a secret ever being written down.
    """
    if isinstance(allowlist, (str, bytes)):
        raise DccContractError(
            "the environment allow-list must be a sequence of variable "
            "names, not a single string")
    names = list(allowlist)
    filtered_environment(names, {})  # validates shape and uniqueness
    return tuple(names)


def write_plan(plan: InvocationPlan) -> Path:
    plan.adapter_dir.mkdir(parents=True, exist_ok=True)
    plan.work_dir.mkdir(parents=True, exist_ok=True)
    return write_json_exclusive(plan.adapter_dir / PLAN_NAME,
                                plan.to_document())


def load_plan(repo_root, attempt_path) -> InvocationPlan:
    """Read a written plan back into the same values."""
    root = Path(repo_root).resolve()
    attempt_root = contained(root, attempt_path, "attempt root")
    path = attempt_root / ADAPTER_DIRECTORY / PLAN_NAME
    if not path.is_file():
        raise DccContractError(
            f"attempt {attempt_root.name!r} has no invocation plan at "
            f"{path}; run prepare first")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as problem:
        raise DccContractError(f"{path} is not valid JSON: {problem}") from None
    if document.get("schema") != PLAN_SCHEMA:
        raise DccContractError(f"{path} is not a {PLAN_SCHEMA} document")
    attempt = read_attempt(root, attempt_root)
    exe = document["executable"]
    return InvocationPlan(
        repo_root=root, attempt=attempt,
        capability=document["capability"],
        technology_id=document["technology_id"],
        executable=ExecutableIdentity(path=Path(exe["path"]),
                                      sha256=exe["sha256"],
                                      version=exe["version"]),
        version_args=tuple(document["version_args"]),
        version_pattern=document["version_pattern"],
        argv=tuple(document["argv"]),
        environment_allowlist=tuple(document["environment_allowlist"]),
        inputs=tuple(Artifact(**row) for row in document["inputs"]),
        input_manifest_path=root / document["input_manifest_path"],
        input_manifest_sha256=document["input_manifest_sha256"],
        outputs=tuple((row["role"], row["path"]) for row in document["outputs"]),
        work_dir=root / document["work_dir"],
        adapter_dir=root / document["adapter_dir"],
        timeout_s=int(document["timeout_s"]),
        prepared_utc=document["prepared_utc"])


# -------------------------------------------------------------- running


VERSION_BY_STDOUT = "stdout"
VERSION_BY_DIGEST = "digest"


def _observe_version(plan: InvocationPlan, env: dict) -> tuple[str, str]:
    """Run the pinned program with the pin's version arguments and read
    the version it reports. Exact match or refusal; the main run never
    starts otherwise. Returns (version, evidence).

    A pin with NO version command (empty version_args) is not run for a
    version at all -- running it bare would start the program's GUI --
    and the version recorded is the pin's LABEL for bytes whose identity
    the digest already proved, with evidence "digest" so a reader of the
    receipt never mistakes it for something the program said.
    """
    if not plan.version_args:
        return plan.executable.version, VERSION_BY_DIGEST
    argv = [str(plan.executable.path), *plan.version_args]
    try:
        completed = subprocess.run(argv, capture_output=True, text=True,
                                   timeout=VERSION_TIMEOUT_S, shell=False,
                                   env=env, cwd=str(plan.work_dir))
    except (OSError, subprocess.SubprocessError) as problem:
        raise DccContractError(
            f"the version read of {plan.executable.path} did not complete: "
            f"{scrub(f'{type(problem).__name__}: {problem}')}") from None
    if completed.returncode != 0:
        raise DccContractError(
            f"the version read of {plan.executable.path} exited "
            f"{completed.returncode}: "
            f"{scrub((completed.stdout + completed.stderr).strip()[:240])}")
    version = parse_version(f"{completed.stdout}\n{completed.stderr}",
                            plan.version_pattern)
    if version is None:
        raise DccContractError(
            f"could not read a version from {plan.executable.path}; "
            f"failing to measure is not passing")
    if version != plan.executable.version:
        raise DccContractError(
            f"version mismatch: the pin requires exactly "
            f"{plan.executable.version} and {plan.executable.path} reports "
            f"{version}; there is no range")
    return version, VERSION_BY_STDOUT


def _preflight(plan: InvocationPlan) -> None:
    """Everything that must be true before a process starts."""
    if plan.receipt_path.exists():
        raise DccContractError(
            f"attempt {plan.attempt.attempt_id!r} already has a receipt at "
            f"{plan.receipt_path}; one attempt is one invocation and a "
            f"retry is a new attempt id")
    if (plan.adapter_dir / STDOUT_NAME).exists():
        raise DccContractError(
            f"attempt {plan.attempt.attempt_id!r} already ran: "
            f"{plan.adapter_dir / STDOUT_NAME} exists")
    if not (plan.adapter_dir / PLAN_NAME).is_file():
        raise DccContractError(
            f"the plan file is missing from {plan.adapter_dir}; a run "
            f"without its written plan cannot be audited")

    pre_run = _measure_executable(plan.executable, "invoke")

    found = sha256_file(plan.input_manifest_path) \
        if plan.input_manifest_path.is_file() else None
    if found != plan.input_manifest_sha256:
        raise DccContractError(
            f"the input manifest changed between prepare and invoke: "
            f"{plan.input_manifest_path} was {plan.input_manifest_sha256} "
            f"and is now {found}")
    for row in plan.inputs:
        _check_input_unchanged(plan, row, "between prepare and invoke")
    # every output path is re-contained: the tree may have grown a link
    for role, relative in plan.outputs:
        contained(plan.work_dir, plan.repo_root / relative, f"output {role!r}")
    return pre_run


def _post_run_executable(plan: InvocationPlan, refusals: list[str]
                         ) -> str | None:
    """Re-hash the executable AFTER the run. A program that rewrote
    itself, or was swapped while it ran, has an identity the receipt
    cannot vouch for; the artifacts it produced are refused with it.
    Recorded rather than raised: the process already ran."""
    exe = plan.executable.path
    try:
        if has_reparse_point(exe) or not exe.is_file():
            refusals.append(
                f"the executable {exe} is no longer a plain file after the "
                f"run; its post-run identity could not be measured")
            return None
        post = sha256_file(exe)
    except OSError as problem:
        refusals.append(
            f"the executable {exe} could not be re-read after the run: "
            f"{scrub(f'{type(problem).__name__}: {problem}')}")
        return None
    if post != plan.executable.sha256:
        refusals.append(
            f"executable sha256 changed during the run: {exe} was declared "
            f"and measured as {plan.executable.sha256} before launch and "
            f"its bytes hash to {post} afterwards; same path, different "
            f"program, so nothing it produced is accepted")
    return post


def _check_input_unchanged(plan: InvocationPlan, row: Artifact,
                           when: str) -> None:
    on_disk = plan.repo_root / row.path
    found = sha256_file(on_disk) if on_disk.is_file() else None
    if found != row.sha256:
        raise DccContractError(
            f"immutable input {row.role!r} ({row.path}) changed {when}: "
            f"declared {row.sha256}, found {found}")


def _snapshot(directory: Path) -> dict[str, str]:
    """Relative path -> digest for every file under `directory`."""
    seen: dict[str, str] = {}
    if not directory.is_dir():
        return seen
    for found in sorted(directory.rglob("*")):
        if found.is_file():
            seen[found.relative_to(directory).as_posix()] = sha256_file(found)
    return seen


def _quarantine_tool_writes(plan: InvocationPlan, before: dict[str, str],
                            refusals: list[str]) -> None:
    """Anything in the adapter directory the adapter did not write."""
    after = _snapshot(plan.adapter_dir)
    quarantine = plan.adapter_dir / TOOL_WRITTEN_DIRECTORY
    for relative, digest in after.items():
        if relative in (STDOUT_NAME, STDERR_NAME):
            continue
        if relative.startswith(TOOL_WRITTEN_DIRECTORY + "/"):
            continue
        if before.get(relative) == digest:
            continue
        source = plan.adapter_dir / relative
        quarantine.mkdir(parents=True, exist_ok=True)
        destination = quarantine / relative.replace("/", "__")
        shutil.move(str(source), str(destination))
        refusals.append(
            f"the tool wrote {relative} into the adapter directory "
            f"{ADAPTER_DIRECTORY}/, which only the adapter may write; the "
            f"file is kept at {TOOL_WRITTEN_DIRECTORY}/{destination.name} as "
            f"evidence and is not read as a receipt")


def _collect_outputs(plan: InvocationPlan, refusals: list[str]) -> list[dict]:
    """Every declared output, measured. A missing or empty one is a
    refusal by role; the ones that exist are still recorded."""
    rows: list[dict] = []
    for role, relative in plan.outputs:
        on_disk = plan.repo_root / relative
        try:
            contained(plan.work_dir, on_disk, f"output {role!r}")
        except DccContractError as problem:
            refusals.append(str(problem))
            continue
        if not on_disk.is_file():
            refusals.append(
                f"declared output {role!r} ({relative}) was not produced; "
                f"the exit code is not the verdict")
            continue
        size = on_disk.stat().st_size
        if size == 0:
            refusals.append(
                f"declared output {role!r} ({relative}) is zero bytes; an "
                f"empty export is a failed export")
            continue
        rows.append({"role": role, "path": relative,
                     "sha256": sha256_file(on_disk), "bytes": size})
    return rows


def _operator_instruction(plan: InvocationPlan, refusals: list[str]
                          ) -> str | None:
    path = plan.work_dir / OPERATOR_INSTRUCTION_FILE
    if not path.is_file():
        refusals.append(
            f"the tool exited {OPERATOR_ACTION_EXIT_CODE} "
            f"(OPERATOR_ACTION_REQUIRED) without writing "
            f"{WORK_DIRECTORY}/{OPERATOR_INSTRUCTION_FILE}; an operator "
            f"handoff with no instruction is refused")
        return None
    text = scrub(path.read_text(encoding="utf-8", errors="replace")).strip()
    if not text:
        refusals.append(
            f"{WORK_DIRECTORY}/{OPERATOR_INSTRUCTION_FILE} is empty; an "
            f"operator handoff with no instruction is refused")
        return None
    return text


def run_invocation(plan: InvocationPlan, *, timeout_s: int | None = None
                   ) -> InvocationReceipt:
    """Start the pinned program with the exact vector, measure it, and
    write the receipt. See the module docstring for which refusals
    raise and which are recorded."""
    pre_run = _preflight(plan)
    env = filtered_environment(plan.environment_allowlist)
    observed_version, version_evidence = _observe_version(plan, env)

    before_adapter = _snapshot(plan.adapter_dir)
    stdout_path = plan.adapter_dir / STDOUT_NAME
    stderr_path = plan.adapter_dir / STDERR_NAME
    limit = plan.timeout_s if timeout_s is None else timeout_s
    refusals: list[str] = []

    started = utc_now()
    exit_code: int | None = None
    with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
        try:
            completed = subprocess.run(
                list(plan.argv), stdout=out, stderr=err, env=env,
                cwd=str(plan.work_dir), timeout=limit, shell=False)
            exit_code = int(completed.returncode)
        except subprocess.TimeoutExpired:
            refusals.append(
                f"the process timed out after {limit} s and was killed by "
                f"the adapter; exit_code is null because nothing about the "
                f"tool's own verdict was measured")
        except OSError as problem:
            refusals.append(
                f"the process could not be started: "
                f"{scrub(f'{type(problem).__name__}: {problem}')}")
    ended = utc_now()

    # ---- post-run containment, in an order that names the worst first
    post_run = _post_run_executable(plan, refusals)
    _quarantine_tool_writes(plan, before_adapter, refusals)
    for row in plan.inputs:
        try:
            _check_input_unchanged(plan, row, "during the run")
        except DccContractError as problem:
            refusals.append(str(problem))
    try:
        verify_exchange(plan.repo_root, plan.input_manifest_path)
    except DccContractError as problem:
        refusals.append(
            f"the immutable exchange package no longer verifies after the "
            f"run, so the tool wrote outside the attempt: {problem}")

    artifacts: list[dict] = []
    operator_instruction: str | None = None
    if exit_code == 0:
        artifacts = _collect_outputs(plan, refusals)
    elif exit_code == OPERATOR_ACTION_EXIT_CODE:
        operator_instruction = _operator_instruction(plan, refusals)

    if refusals:
        outcome = REFUSED
        operator_instruction = None
    elif exit_code == 0:
        outcome = COMPLETED
    elif exit_code == OPERATOR_ACTION_EXIT_CODE:
        outcome = OPERATOR_ACTION_REQUIRED
    else:
        outcome = FAILED

    document = {
        "schema": RECEIPT_SCHEMA,
        "attempt_id": plan.attempt.attempt_id,
        "capability": plan.capability,
        "technology_id": plan.technology_id,
        "outcome": outcome,
        "executable": {"path": str(plan.executable.path),
                       "sha256": plan.executable.sha256,
                       "sha256_declared_by": "pin",
                       "sha256_pre_run": pre_run,
                       "sha256_post_run": post_run,
                       "version": observed_version,
                       "version_evidence": version_evidence},
        "argv": list(plan.argv),
        "environment_allowlist": list(plan.environment_allowlist),
        "input_manifest_sha256": plan.input_manifest_sha256,
        "started_utc": started,
        "ended_utc": ended,
        "exit_code": exit_code,
        "stdout_sha256": sha256_file(stdout_path),
        "stderr_sha256": sha256_file(stderr_path),
        "artifacts": artifacts if outcome == COMPLETED else [],
    }
    if operator_instruction is not None:
        document["operator_instruction"] = operator_instruction
    if refusals:
        document["refusals"] = refusals
    validate(document, "invocation_receipt")
    _check_consistent(document)
    path = write_json_exclusive(plan.receipt_path, document)
    return InvocationReceipt(path=path, document=document, outcome=outcome,
                             operator_instruction=operator_instruction)


# -------------------------------------------------------- reading back


def _check_consistent(document: dict) -> None:
    """The outcome and the measurements must tell one story.

    Schema validation cannot say that COMPLETED needs exit 0 and at
    least one artifact, or that OPERATOR_ACTION_REQUIRED needs exit 75
    and an instruction. An edited receipt is caught here.
    """
    outcome = document["outcome"]
    exit_code = document["exit_code"]
    artifacts = document["artifacts"]
    refusals = document.get("refusals", [])
    instruction = document.get("operator_instruction")
    problems: list[str] = []
    if outcome == COMPLETED:
        if exit_code != 0:
            problems.append(f"COMPLETED with exit_code {exit_code!r}")
        if not artifacts:
            problems.append("COMPLETED with no artifacts")
        if refusals:
            problems.append("COMPLETED beside refusals")
        if instruction is not None:
            problems.append("COMPLETED with an operator_instruction")
    elif outcome == OPERATOR_ACTION_REQUIRED:
        if exit_code != OPERATOR_ACTION_EXIT_CODE:
            problems.append(
                f"OPERATOR_ACTION_REQUIRED with exit_code {exit_code!r}")
        if not instruction:
            problems.append("OPERATOR_ACTION_REQUIRED without an instruction")
        if artifacts:
            problems.append("OPERATOR_ACTION_REQUIRED with artifacts")
        if refusals:
            problems.append("OPERATOR_ACTION_REQUIRED beside refusals")
    elif outcome == REFUSED:
        if not refusals:
            problems.append("REFUSED with no refusals")
        if artifacts:
            problems.append("REFUSED with artifacts")
        if instruction is not None:
            problems.append("REFUSED with an operator_instruction")
    elif outcome == FAILED:
        if exit_code in (0, OPERATOR_ACTION_EXIT_CODE, None):
            problems.append(f"FAILED with exit_code {exit_code!r}")
        if artifacts or refusals or instruction is not None:
            problems.append("FAILED with artifacts, refusals or an instruction")
    else:  # pragma: no cover - the schema closes the enum
        problems.append(f"unknown outcome {outcome!r}")
    if problems:
        raise DccContractError(
            f"invocation receipt is not self-consistent: "
            f"{'; '.join(problems)}")


def read_receipt(repo_root, attempt_path) -> InvocationReceipt:
    """Load a receipt and validate it. Does not re-read the artifacts."""
    root = Path(repo_root).resolve()
    attempt_root = contained(root, attempt_path, "attempt root")
    path = attempt_root / ADAPTER_DIRECTORY / RECEIPT_NAME
    if not path.is_file():
        raise DccContractError(
            f"attempt {attempt_root.name!r} has no invocation receipt at "
            f"{path}; nothing has been invoked")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as problem:
        raise DccContractError(f"{path} is not valid JSON: {problem}") from None
    validate(document, "invocation_receipt")
    _check_consistent(document)
    if document["attempt_id"] != attempt_root.name:
        raise DccContractError(
            f"the receipt at {path} names attempt "
            f"{document['attempt_id']!r} and sits in {attempt_root.name!r}")
    return InvocationReceipt(path=path, document=document,
                             outcome=document["outcome"],
                             operator_instruction=document.get(
                                 "operator_instruction"))


def verify_receipt(repo_root, attempt_path) -> dict:
    """Re-validate the receipt and re-hash every artifact, the stdout
    and stderr captures and the plan's inputs. A stored digest is a
    claim; only the bytes say what they are."""
    root = Path(repo_root).resolve()
    receipt = read_receipt(root, attempt_path)
    attempt_root = receipt.path.parent.parent
    adapter_dir = receipt.path.parent
    document = receipt.document

    for name, key in ((STDOUT_NAME, "stdout_sha256"),
                      (STDERR_NAME, "stderr_sha256")):
        capture = adapter_dir / name
        if not capture.is_file():
            raise DccContractError(
                f"the receipt hashes {name} and it is missing from "
                f"{adapter_dir}")
        found = sha256_file(capture)
        if found != document[key]:
            raise DccContractError(
                f"{name} has changed since the receipt was written: the "
                f"receipt says {document[key]} and the bytes are {found}")

    work_dir = attempt_root / WORK_DIRECTORY
    for row in document["artifacts"]:
        on_disk = contained(work_dir, root / row["path"],
                            f"artifact {row['role']!r}")
        if not on_disk.is_file():
            raise DccContractError(
                f"the receipt declares {row['path']} and it is missing")
        found = sha256_file(on_disk)
        if found != row["sha256"]:
            raise DccContractError(
                f"{row['path']} has changed since the receipt was written: "
                f"the receipt says {row['sha256']} and the bytes are {found}")
        size = on_disk.stat().st_size
        if size != row["bytes"]:
            raise DccContractError(
                f"{row['path']} is {size} bytes and the receipt says "
                f"{row['bytes']}")

    plan = load_plan(root, attempt_root)
    if plan.input_manifest_sha256 != document["input_manifest_sha256"]:
        raise DccContractError(
            f"the receipt names input manifest "
            f"{document['input_manifest_sha256']} and the plan names "
            f"{plan.input_manifest_sha256}")
    if list(plan.argv) != document["argv"]:
        raise DccContractError(
            "the receipt's argv is not the plan's argv")
    return document
