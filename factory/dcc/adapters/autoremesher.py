"""The AutoRemesher capability adapter: a bounded topology CANDIDATE,
proposed inside an isolated attempt, never an owner and never canon.

AutoRemesher (huxingyi/autoremesher, tag 1.2.0, commit
d9ef96bd72f0b134dd7e51acf5904f32a5679704) is a Qt application with a
headless mode: `--input` switches it on, `--output` is then required,
and `--report` writes a small text report. Its six numeric settings are
the whole of what it can be told. It remeshes every isolated mesh
separately, discards the input's group names, and writes one OBJ whose
first line is `# AutoRemesher 1.2.0`. Everything this module knows
about the tool was read from that source at that commit; nothing here
was measured against a running binary, because no AutoRemesher binary
exists on any machine this repository runs on and none may be
downloaded, installed or started by this lane.

WHAT THIS MODULE IS. A thin, typed layer over the generic contract in
`factory.dcc.adapter`:

    plan_spec(...)                  -> gateway.InvocationSpec
    adapter.prepare(.., **spec)     -> InvocationPlan         (generic)
    pin_settings(plan, ..)          -> remesh-settings.json   (this module)
    adapter.invoke(plan)            -> InvocationReceipt      (generic)
    adapter.seal(plan, receipt, ..) -> return.json            (generic)
    verify_autoremesher_return(..)  -> adapter.verify FIRST, then the
                                       remesh-specific walls

`plan_spec` builds the argument vector the generic contract will judge
and run; it does not run it. `pin_settings` writes every setting and
the triangle budget into the attempt's adapter directory, with mode
`x`, so the request is pinned beside the plan rather than only inside
argv. `verify_autoremesher_return` reads the SEALED copies under the
attempt's `return/` directory -- never the tool's originals in `work/`
-- and only after `adapter.verify` has proven those copies carry the
bytes the receipt measured.

THE WALLS, each named in its refusal so a caller can tell them apart:

    [settings-not-pinned]  no remesh-settings.json beside the plan
    [budget-disagrees]     the pinned budget is not the one being applied
    [missing-report]       the return carries no report
    [malformed-report]     the report is not the 1.2.0 format
    [report-disagrees]     report counts != the OBJ's own counts. A
                           report that says one thing while the mesh
                           says another is a forgery signal.
    [missing-mesh]         the return carries no remeshed mesh
    [wrong-header]         the OBJ does not begin `# AutoRemesher`, or,
                           for a pin with no version command, is not
                           exactly `# AutoRemesher <pin label>` -- the
                           header is the version observation then
    [malformed-obj]        the OBJ cannot be read
    [empty-output]         0 faces
    [over-budget]          quads*2 + triangles + ngon triangles > budget
    [extra-mesh]           more components than owners, or 2+ `o` names
    [merge-owners]         fewer components than owners
    [mirror]               a component's centroid x-sign is the opposite
                           of every expected nonzero sign, OR its shape
                           signature has the opposite chirality to the
                           owner it matches (the bilateral rule)
    [mirror-ambiguous]     an owner whose chirality is undetermined has a
                           look-alike partner (same extents), so no
                           geometry can tell a mirror from a swap; the
                           sign rule alone is refused as evidence
    [shape-signature]      a matched component's extents or centroid
                           drifted past SIGNATURE_TOLERANCE, or no owner
                           signatures were pinned
    [frame-drift]          the bounding box moved on some axis (a unit
                           scale or an axis swap)
    [boundary-loss]        an expected open-boundary vertex has no output
                           vertex within tolerance

All of them are collected and raised ONCE as `AutoRemesherRefused`, the
way `ingest.IngestRefused` does, so a caller fixing one wall at a time
sees every wall. The generic contract's own refusals -- a rewritten
input, a forged receipt, a missing declared output, a timeout, an
executable whose bytes are not the pin's -- are made by the generic
contract, before or around the process, and this module never reaches
them: `adapter.verify` refuses first.

WHAT A VERIFIED RETURN IS NOT. A quad percentage is not a visual
approval. Gary judges appearance by looking; a remeshed candidate goes
to review, not to promotion. Nothing here approves, promotes, publishes
or requests a headset test, and nothing here starts a process, takes the
writer lease, or opens a `.blend`.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from factory.dcc import adapter
from factory.dcc import invocation as inv
from factory.dcc.attempts import AttemptRecord, read_attempt
from factory.dcc.capabilities import ToolPin
from factory.dcc.exchange import (ExchangeRecord, read_exchange_record,
                                  repo_relative, write_json_exclusive)
from factory.dcc.model import DccContractError

# ----------------------------------------------------------- vocabulary

CAPABILITY = "autoremesher"
TECHNOLOGY_ID = "autoremesher"

#: mainwindow.cpp writes `# <APP_NAME> <APP_HUMAN_VER>`; the version is
#: the pin's business, so only the name is required here.
EXPECTED_OBJ_HEADER = "# AutoRemesher"

#: Declared outputs, relative to the attempt's work directory, the way
#: `adapter.prepare`'s `outputs` expects them.
OUTPUT_ROLES: dict[str, str] = {"remeshed_mesh": "remeshed.obj",
                                "report": "report.txt"}
MESH_ROLE = "remeshed_mesh"
REPORT_ROLE = "report"

#: The six CLI settings, in the README's order, with their flags.
SETTING_FLAGS: tuple[tuple[str, str], ...] = (
    ("target_quads", "--target-quads"),
    ("edge_scaling", "--edge-scaling"),
    ("sharp_edge_degrees", "--sharp-edge"),
    ("smooth_normal_degrees", "--smooth-normal"),
    ("adaptivity", "--adaptivity"),
    ("anisotropy", "--anisotropy"),
)

#: What the adapter pins beside the plan, and its schema tag.
SETTINGS_NAME = "remesh-settings.json"
SETTINGS_SCHEMA = "af-autoremesher-settings/1"

#: The ranges the pinned binary's own `--help` states (measured on
#: autoremesher.exe 103bd621..., 2026-09-19): edge-scaling 1.0-4.0,
#: sharp-edge 30.0-180.0, smooth-normal 0.0-180.0, adaptivity 0.0-1.0,
#: anisotropy 0.0-1.0. A request outside them is refused here rather
#: than silently clamped by the tool.
SETTING_RANGES = {
    "edge_scaling": (1.0, 4.0),
    "sharp_edge_degrees": (30.0, 180.0),
    "smooth_normal_degrees": (0.0, 180.0),
    "adaptivity": (0.0, 1.0),
    "anisotropy": (0.0, 1.0),
}

#: The expectations the return is judged against, DERIVED from the input
#: mesh at prepare time and pinned beside the settings. The gateway's
#: `verify` reads them back from the attempt; it takes none from a caller.
EXPECTATIONS_NAME = "remesh-expectations.json"
EXPECTATIONS_SCHEMA = "af-autoremesher-expectations/1"

#: Shape-signature thresholds. `CHIRALITY_DECISIVE` is the smallest
#: |mixed third moment| that counts as a determined hand; below it the
#: owner is UNDETERMINED, and an undetermined owner with a look-alike
#: partner is refused rather than passed on centroid signs.
#: `AXIS_DISTINCT` is the smallest relative gap between principal
#: extents for the axes to be trusted at all (a sphere has none).
#: `SIGNATURE_TOLERANCE` is the relative drift allowed in a matched
#: component's extents and centroid after remeshing.
CHIRALITY_DECISIVE = 0.02
AXIS_DISTINCT = 0.05
SIGNATURE_TOLERANCE = 0.10

#: Names only, never values: the generic contract reads the host's
#: values at invoke. Enough for a Qt application started headless on
#: Windows and nothing that reaches a network or a credential store.
ENVIRONMENT_ALLOWLIST: tuple[str, ...] = (
    "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "PATHEXT", "COMSPEC",
    "QT_QPA_PLATFORM")

#: Bounded. A remesh that has not finished in half an hour is not one
#: this factory waits for; the generic contract kills it and records a
#: REFUSED receipt with a null exit code.
DEFAULT_TIMEOUT_S = 1800

VERIFIED = "VERIFIED"
VERIFICATION_SCHEMA = "af-autoremesher-verification/1"

WHAT_THIS_IS_NOT = (
    "a visual approval, a promotion, a publishing step or a human-test "
    "claim. A quad percentage is not a visual approval and a passing "
    "topology statistic says nothing about how the surface looks: Gary "
    "judges appearance by looking. This candidate goes to review; "
    "promotion and publishing are separate human decisions, and a headset "
    "test runs through its own gate")

_REPORT_HEADER = ("AutoRemesher Report", "===================")
_REPORT_SETTINGS: tuple[tuple[str, str, type], ...] = (
    ("Input file", "input_file", str),
    ("Output file", "output_file", str),
    ("Target quads", "target_quads", int),
    ("Edge scaling", "edge_scaling", float),
    ("Sharp edge degrees", "sharp_edge_degrees", float),
    ("Smooth normal degrees", "smooth_normal_degrees", float),
    ("Adaptivity", "adaptivity", float),
    ("Anisotropy", "anisotropy", float),
)
_REPORT_RESULTS: tuple[tuple[str, str, type], ...] = (
    ("Quads", "quads", int),
    ("Non-quads", "non_quads", int),
    ("Vertices", "vertices", int),
    ("Total time", "total_time_s", float),
)
_INT_RE = re.compile(r"^[+-]?\d+$")
_FACE_TOKEN_RE = re.compile(r"^(-?\d+)(?:/(-?\d*)(?:/(-?\d*))?)?$")


class AutoRemesherRefused(DccContractError):
    """Every remesh-specific reason the return is refused, at once."""

    def __init__(self, refusals: Sequence[str]):
        self.refusals = tuple(str(reason) for reason in refusals)
        super().__init__("; ".join(self.refusals))


# ------------------------------------------------------------- settings


def _finite_float(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DccContractError(
            f"{name} must be a number, not {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise DccContractError(f"{name} is {value!r}; NaN and inf are refused")
    if number < 0:
        raise DccContractError(f"{name} is {value!r}; negative values are refused")
    return number


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DccContractError(
            f"{name} must be an int, not {type(value).__name__}")
    if value <= 0:
        raise DccContractError(f"{name} is {value}; it must be positive")
    return value


@dataclass(frozen=True)
class RemeshSettings:
    """Exactly the six CLI settings of AutoRemesher 1.2.0's headless
    mode, validated on construction. Degrees are bounded to [0, 180];
    the scalars must be finite and non-negative; the target is a
    positive int (a bool is not an int here)."""

    target_quads: int
    edge_scaling: float
    sharp_edge_degrees: float
    smooth_normal_degrees: float
    adaptivity: float
    anisotropy: float

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _positive_int("target_quads", self.target_quads)
        for name, (low, high) in SETTING_RANGES.items():
            value = _finite_float(name, getattr(self, name))
            if not low <= value <= high:
                raise DccContractError(
                    f"{name} is {value!r}; AutoRemesher 1.2.0 accepts "
                    f"[{low}, {high}] (its own --help, measured on the "
                    f"pinned binary), and a value it would clamp or reject "
                    f"is not a setting that was applied")

    def as_argv_tail(self) -> list[str]:
        """The flag/value pairs, README order, exactly as passed."""
        tail: list[str] = []
        for name, flag in SETTING_FLAGS:
            value = getattr(self, name)
            tail += [flag, str(value) if name == "target_quads"
                     else repr(float(value))]
        return tail

    def to_document(self) -> dict:
        return {name: (int(getattr(self, name)) if name == "target_quads"
                       else float(getattr(self, name)))
                for name, _flag in SETTING_FLAGS}


# ------------------------------------------------------------ planning


def _budget(value) -> int:
    return _positive_int("triangle_budget", value)


def _refuse_over_budget(settings: RemeshSettings, triangle_budget: int) -> None:
    """A quad is two triangles. A target the budget cannot hold is
    refused at planning time, before an attempt exists."""
    wanted = settings.target_quads * 2
    if wanted > triangle_budget:
        raise DccContractError(
            f"target_quads {settings.target_quads} is {wanted} triangles "
            f"and the triangle_budget is {triangle_budget}; a quad is two "
            f"triangles, so the target cannot fit the budget")


def plan_spec(exchange, settings: RemeshSettings, *, pin: ToolPin,
              input_role: str, triangle_budget: int,
              wrapper_role: str | None = None,
              timeout_s: int = DEFAULT_TIMEOUT_S) -> "gateway.InvocationSpec":
    """The `InvocationSpec` for one remesh of `input_role`.

    `argv` is a CALLABLE taking the opened `AttemptRecord`, because the
    output paths live inside the attempt and the attempt does not exist
    until `adapter.prepare` opens it. It returns

        [pin.exe, "--input", <exchange file of input_role>,
         "--output", <work>/remeshed.obj, "--report", <work>/report.txt,
         *settings.as_argv_tail()]

    There is no executable digest here and no parameter for one: the
    identity is the pin's `exe_sha256`, measured by the generic contract
    at prepare and again at invoke.

    `wrapper_role` exists for the unit suite ONLY. When given it names an
    exchange role whose file is inserted after argv[0] and is added to
    `inputs`, so a script started through `sys.executable` is bound by
    digest like every other input. A real pin has no wrapper: argv[0] is
    the AutoRemesher executable and `--input` follows it directly.

    `exchange` is an `ExchangeRecord` (the roles are checked now) or a
    manifest path (the roles are checked when the attempt is opened). In
    both cases the callable binds the input to the ATTEMPT'S OWN
    exchange and refuses an attempt opened against a different one.
    """
    if not isinstance(settings, RemeshSettings):
        raise DccContractError(
            f"settings must be a RemeshSettings, not {type(settings).__name__}")
    if not isinstance(pin, ToolPin):
        raise DccContractError(
            f"the executable identity comes from a ToolPin, not "
            f"{type(pin).__name__}")
    if pin.capability != CAPABILITY:
        raise DccContractError(
            f"the pin is for capability {pin.capability!r}, not {CAPABILITY!r}")
    if not isinstance(input_role, str) or not input_role.strip():
        raise DccContractError("input_role must name an exchange role")
    if wrapper_role is not None and (
            not isinstance(wrapper_role, str) or not wrapper_role.strip()
            or wrapper_role == input_role):
        raise DccContractError(
            f"wrapper_role {wrapper_role!r} must be a distinct exchange role")
    budget = _budget(triangle_budget)
    _refuse_over_budget(settings, budget)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, int) \
            or timeout_s <= 0:
        raise DccContractError(
            f"timeout_s must be a positive integer, not {timeout_s!r}")

    declared_manifest: Path | None = None
    if isinstance(exchange, ExchangeRecord):
        exchange.artifact(input_role)           # refuses an undeclared role
        if wrapper_role is not None:
            exchange.artifact(wrapper_role)
        declared_manifest = exchange.manifest_path.resolve()
    elif isinstance(exchange, (str, Path)):
        declared_manifest = Path(exchange).resolve()
    else:
        raise DccContractError(
            f"exchange must be an ExchangeRecord or a manifest path, not "
            f"{type(exchange).__name__}")

    tail = settings.as_argv_tail()
    executable = str(pin.exe) if pin.exe is not None else ""

    def argv(attempt: AttemptRecord) -> list[str]:
        if not isinstance(attempt, AttemptRecord):
            raise DccContractError(
                f"the argv callable takes the opened AttemptRecord, not "
                f"{type(attempt).__name__}")
        root = Path(attempt.repo_root).resolve()
        manifest = inv.contained(root, root / attempt.exchange_path,
                                 "attempt exchange manifest")
        if declared_manifest is not None and manifest != declared_manifest:
            raise DccContractError(
                f"attempt {attempt.attempt_id!r} was opened against exchange "
                f"{manifest} and this plan was built for {declared_manifest}; "
                f"the input is bound to the attempt's own exchange")
        record = read_exchange_record(root, manifest)
        work = Path(attempt.path) / inv.WORK_DIRECTORY
        vector = [executable]
        if wrapper_role is not None:
            vector.append(str(record.file(wrapper_role)))
        vector += ["--input", str(record.file(input_role)),
                   "--output", str(work / OUTPUT_ROLES[MESH_ROLE]),
                   "--report", str(work / OUTPUT_ROLES[REPORT_ROLE]),
                   *tail]
        return vector

    inputs = [input_role] if wrapper_role is None else [input_role, wrapper_role]
    # Imported here, not at module top: the gateway imports this module
    # to route `verify`, and a top-level import back would be a cycle.
    from factory.dcc import gateway

    return gateway.InvocationSpec(
        argv=argv, outputs=dict(OUTPUT_ROLES), inputs=inputs,
        environment_allowlist=list(ENVIRONMENT_ALLOWLIST),
        timeout_s=timeout_s)


def pin_settings(plan: inv.InvocationPlan, settings: RemeshSettings,
                 triangle_budget: int) -> Path:
    """Write `remesh-settings.json` into the attempt's adapter directory,
    mode `x`, after `adapter.prepare` and before `adapter.invoke`.

    The settings must be the ones the plan's argv actually carries: a
    pin that says one thing while the vector says another would be a
    record of a request that was never made. The generic contract's
    post-run quarantine leaves this file alone because it was present,
    unchanged, before the process started.
    """
    if not isinstance(plan, inv.InvocationPlan):
        raise DccContractError(
            f"pin_settings takes an InvocationPlan, not {type(plan).__name__}")
    if not isinstance(settings, RemeshSettings):
        raise DccContractError(
            f"settings must be a RemeshSettings, not {type(settings).__name__}")
    budget = _budget(triangle_budget)
    _refuse_over_budget(settings, budget)
    tail = settings.as_argv_tail()
    if list(plan.argv[-len(tail):]) != tail:
        raise DccContractError(
            f"the plan's argv ends {list(plan.argv[-len(tail):])} and the "
            f"settings being pinned are {tail}; the pinned settings must be "
            f"the ones the plan bound")
    if plan.receipt_path.exists():
        raise DccContractError(
            f"attempt {plan.attempt.attempt_id!r} already ran; settings are "
            f"pinned before the invocation, not after it")
    target = plan.adapter_dir / SETTINGS_NAME
    if target.exists():
        raise DccContractError(
            f"attempt {plan.attempt.attempt_id!r} already pins its settings "
            f"at {target}; a pinned request is never rewritten, and a "
            f"different request is a new attempt")
    document = {
        "schema": SETTINGS_SCHEMA,
        "capability": CAPABILITY,
        "attempt_id": plan.attempt.attempt_id,
        "exchange_sha256": plan.attempt.exchange_sha256,
        "triangle_budget": budget,
        "settings": settings.to_document(),
        "argv_tail": tail,
        "pinned_utc": inv.utc_now(),
    }
    return write_json_exclusive(target, document)


# --------------------------------------------------------------- report


def _report_value(key: str, raw: str, kind: type):
    text = raw.strip()
    if kind is str:
        if not text:
            raise DccContractError(f"report line {key!r} has no value")
        return text
    if kind is int:
        if not _INT_RE.match(text):
            raise DccContractError(
                f"report line {key!r} is {raw.strip()!r}, not an integer count")
        return int(text)
    try:
        number = float(text)
    except ValueError:
        raise DccContractError(
            f"report line {key!r} is {raw.strip()!r}, not a number") from None
    if not math.isfinite(number):
        raise DccContractError(f"report line {key!r} is {raw.strip()!r}")
    return number


def parse_report(text: str) -> dict:
    """The 1.2.0 report, parsed strictly.

    The header, every settings line, the `Results:` marker and every
    result line are required exactly once; counts must be integers;
    `Total time` must end in `seconds`. Anything else is refused.
    """
    if not isinstance(text, str):
        raise DccContractError(
            f"parse_report takes the report text, not {type(text).__name__}")
    lines = [line.rstrip("\r") for line in text.split("\n")]
    if len(lines) < 2 or (lines[0].strip(), lines[1].strip()) != _REPORT_HEADER:
        raise DccContractError(
            f"the report does not begin with the AutoRemesher header "
            f"{_REPORT_HEADER[0]!r}; not a 1.2.0 report")

    seen: dict[str, str] = {}
    results_at: int | None = None
    for index, line in enumerate(lines[2:], start=2):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == "Results:":
            if results_at is not None:
                raise DccContractError("the report names 'Results:' twice")
            results_at = index
            continue
        key, colon, value = stripped.partition(":")
        key = key.strip()
        if not colon or not key:
            raise DccContractError(
                f"report line {index + 1} is not 'Key: value': {stripped!r}")
        if key in seen:
            raise DccContractError(f"the report names {key!r} twice")
        seen[key] = value
    if results_at is None:
        raise DccContractError("the report has no 'Results:' block")

    parsed: dict = {}
    for label, name, kind in _REPORT_SETTINGS + _REPORT_RESULTS:
        if label not in seen:
            raise DccContractError(f"the report has no {label!r} line")
        raw = seen[label]
        if label == "Total time":
            value = raw.strip()
            if not value.endswith(" seconds"):
                raise DccContractError(
                    f"report line 'Total time' is {value!r}; the format is "
                    f"'<double> seconds'")
            raw = value[: -len(" seconds")]
        parsed[name] = _report_value(label, raw, kind)
    unknown = set(seen) - {label for label, _n, _k in
                           _REPORT_SETTINGS + _REPORT_RESULTS}
    if unknown:
        raise DccContractError(
            f"the report carries lines the 1.2.0 format does not: "
            f"{sorted(unknown)}")
    return parsed


# ------------------------------------------------------------------ OBJ


@dataclass(frozen=True)
class ObjMesh:
    """What `read_obj` read: vertices as written, faces as 0-based index
    tuples, the first comment line as `header`, and the `o` / `g` names
    in file order. Face membership of names is NOT kept; the real tool
    discards names anyway, and the count of names is what verification
    asks."""

    vertices: tuple[tuple[float, float, float], ...]
    faces: tuple[tuple[int, ...], ...]
    header: str = ""
    object_names: tuple[str, ...] = ()
    group_names: tuple[str, ...] = ()


def read_obj(path) -> ObjMesh:
    """A small OBJ reader that tolerates nothing it does not understand
    in the lines it cares about.

    `v` needs exactly three finite floats; `f` needs at least three
    indices in the `v`, `v/vt`, `v//vn` or `v/vt/vn` forms, 1-based and
    inside the vertices read so far; negative (relative) indices are
    refused. `o` and `g` are recorded. `vt`, `vn`, `s`, `usemtl`,
    `mtllib`, `l`, `p` and comments are ignored. A file that is empty,
    contains a NUL byte, is not UTF-8, or has no `v` line at all is not
    an OBJ and is refused.
    """
    file = Path(path)
    if not file.is_file():
        raise DccContractError(f"OBJ file does not exist: {file}")
    data = file.read_bytes()
    if not data:
        raise DccContractError(f"{file} is empty; not an OBJ")
    if b"\x00" in data:
        raise DccContractError(f"{file} contains binary data; not an OBJ")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as problem:
        raise DccContractError(
            f"{file} is not UTF-8 text; not an OBJ ({problem.reason} at "
            f"byte {problem.start})") from None

    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    objects: list[str] = []
    groups: list[str] = []
    header = ""
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if number == 1:
                header = line
            continue
        parts = line.split()
        keyword, rest = parts[0], parts[1:]
        if keyword == "v":
            if len(rest) != 3:
                raise DccContractError(
                    f"{file}:{number}: a vertex has 3 coordinates, not "
                    f"{len(rest)}")
            coords = []
            for token in rest:
                try:
                    value = float(token)
                except ValueError:
                    raise DccContractError(
                        f"{file}:{number}: {token!r} is not a number") from None
                if not math.isfinite(value):
                    raise DccContractError(
                        f"{file}:{number}: coordinates must be finite, "
                        f"not {token!r}")
                coords.append(value)
            vertices.append((coords[0], coords[1], coords[2]))
        elif keyword == "f":
            if len(rest) < 3:
                raise DccContractError(
                    f"{file}:{number}: a face has at least 3 indices, not "
                    f"{len(rest)}")
            indices: list[int] = []
            for token in rest:
                match = _FACE_TOKEN_RE.match(token)
                if not match:
                    raise DccContractError(
                        f"{file}:{number}: face token {token!r} is not one "
                        f"of the forms v, v/vt, v//vn, v/vt/vn, or is not an "
                        f"integer index")
                index = int(match.group(1))
                if index < 0:
                    raise DccContractError(
                        f"{file}:{number}: negative (relative) face index "
                        f"{index}; refused")
                if index == 0:
                    raise DccContractError(
                        f"{file}:{number}: face index 0; OBJ indices are "
                        f"1-based")
                if index > len(vertices):
                    raise DccContractError(
                        f"{file}:{number}: face index {index} but only "
                        f"{len(vertices)} vertices have been read")
                indices.append(index - 1)
            faces.append(tuple(indices))
        elif keyword == "o":
            objects.append(" ".join(rest))
        elif keyword == "g":
            groups.append(" ".join(rest))
        # anything else is ignored
    if not vertices:
        raise DccContractError(f"{file} has no vertex ('v') line; not an OBJ")
    return ObjMesh(vertices=tuple(vertices), faces=tuple(faces),
                   header=header, object_names=tuple(objects),
                   group_names=tuple(groups))


def write_obj(mesh: ObjMesh, path) -> Path:
    """Write an `ObjMesh` so that `read_obj` reads it back equal:
    header first, then `o` and `g` names, vertices with `repr` floats,
    faces 1-based."""
    if not isinstance(mesh, ObjMesh):
        raise DccContractError(
            f"write_obj takes an ObjMesh, not {type(mesh).__name__}")
    lines: list[str] = []
    if mesh.header:
        lines.append(mesh.header)
    lines += [f"o {name}" for name in mesh.object_names]
    lines += [f"g {name}" for name in mesh.group_names]
    lines += [f"v {x!r} {y!r} {z!r}" for x, y, z in mesh.vertices]
    lines += ["f " + " ".join(str(i + 1) for i in face) for face in mesh.faces]
    target = Path(path)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    return target


# ------------------------------------------------------------ topology


def topology_statistics(mesh: ObjMesh) -> dict:
    """Counts a verifier can compare with a report and with the input.

    Components are found by union-find over vertices that share a face;
    a vertex no face uses is counted in `unreferenced_vertices` and is
    not a component. `boundary_edge_count` is the number of edges used
    by exactly one face. `triangle_equivalent` is what the output costs
    against a triangle budget: quads * 2 + triangles + (n - 2) per n-gon.
    """
    if not isinstance(mesh, ObjMesh):
        raise DccContractError(
            f"topology_statistics takes an ObjMesh, not {type(mesh).__name__}")
    count = len(mesh.vertices)
    parent = list(range(count))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edge_use: dict[tuple[int, int], int] = {}
    referenced = [False] * count
    quads = triangles = ngons = ngon_triangles = 0
    for face in mesh.faces:
        n = len(face)
        if n == 4:
            quads += 1
        elif n == 3:
            triangles += 1
        else:
            ngons += 1
            ngon_triangles += n - 2
        for a, b in zip(face, face[1:] + face[:1]):
            referenced[a] = referenced[b] = True
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
            key = (a, b) if a < b else (b, a)
            edge_use[key] = edge_use.get(key, 0) + 1

    members: dict[int, list[int]] = {}
    for v in range(count):
        if referenced[v]:
            members.setdefault(find(v), []).append(v)
    components = []
    for root in sorted(members):
        rows = members[root]
        centroid = tuple(sum(mesh.vertices[v][axis] for v in rows) / len(rows)
                         for axis in range(3))
        components.append({"vertex_count": len(rows), "centroid": centroid})

    xs = [v[0] for v in mesh.vertices]
    ys = [v[1] for v in mesh.vertices]
    zs = [v[2] for v in mesh.vertices]
    faces = len(mesh.faces)
    return {
        "vertices": count,
        "unreferenced_vertices": count - sum(referenced),
        "faces": faces,
        "quads": quads,
        "triangles": triangles,
        "ngons": ngons,
        "quad_fraction": (quads / faces) if faces else 0.0,
        "triangle_equivalent": quads * 2 + triangles + ngon_triangles,
        "connected_components": len(components),
        "boundary_edge_count": sum(1 for n in edge_use.values() if n == 1),
        "bbox_min": (min(xs), min(ys), min(zs)),
        "bbox_max": (max(xs), max(ys), max(zs)),
        "components": components,
        "object_names": mesh.object_names,
        "group_names": mesh.group_names,
        "header": mesh.header,
    }


# ------------------------------------------------------- expectations


def _point3(value, what: str) -> tuple[float, float, float]:
    try:
        x, y, z = value
    except (TypeError, ValueError):
        raise DccContractError(f"{what} must be an (x, y, z) triple") from None
    coords = tuple(float(c) for c in (x, y, z))
    if not all(math.isfinite(c) for c in coords):
        raise DccContractError(f"{what} must be finite: {value!r}")
    return coords  # type: ignore[return-value]


@dataclass(frozen=True)
class ReturnExpectations:
    """What the INPUT was, so the output can be judged against it.

    `owner_components` is how many separated owner meshes went in;
    `owner_centroid_x_signs` the sign of each one's centroid x (0 for
    on-axis); `input_bbox` the input's bounding box; `boundary_loops`
    the open-boundary vertex rings that must survive, possibly none.
    """

    owner_components: int
    owner_centroid_x_signs: tuple[int, ...]
    triangle_budget: int
    input_bbox: tuple[tuple[float, float, float], tuple[float, float, float]]
    boundary_loops: list = field(default_factory=list)
    bbox_tolerance: float = 1e-3
    boundary_tolerance: float = 1e-3
    #: One signature per owner component, from `component_signatures` of
    #: the INPUT. Empty means nothing was pinned, which the verifier
    #: refuses: the bilateral rule needs the owner's hand to compare with.
    owner_signatures: tuple = ()

    def __post_init__(self) -> None:
        _positive_int("owner_components", self.owner_components)
        signatures = tuple(self.owner_signatures)
        object.__setattr__(self, "owner_signatures", signatures)
        if signatures and len(signatures) != self.owner_components:
            raise DccContractError(
                f"owner_signatures has {len(signatures)} entries and "
                f"owner_components is {self.owner_components}")
        for row in signatures:
            if not isinstance(row, dict) or not {"centroid", "extents",
                                                   "chirality"} <= set(row):
                raise DccContractError(
                    "each owner signature is a dict with centroid, extents "
                    "and chirality (from component_signatures)")
        signs = tuple(self.owner_centroid_x_signs)
        if len(signs) != self.owner_components:
            raise DccContractError(
                f"owner_centroid_x_signs has {len(signs)} entries and "
                f"owner_components is {self.owner_components}")
        for sign in signs:
            if isinstance(sign, bool) or sign not in (-1, 0, 1):
                raise DccContractError(
                    f"owner_centroid_x_signs entries are -1, 0 or 1, not "
                    f"{sign!r}")
        _budget(self.triangle_budget)
        try:
            low, high = self.input_bbox
        except (TypeError, ValueError):
            raise DccContractError(
                "input_bbox must be ((minx, miny, minz), (maxx, maxy, maxz))"
            ) from None
        low = _point3(low, "input_bbox min")
        high = _point3(high, "input_bbox max")
        if any(a > b for a, b in zip(low, high)):
            raise DccContractError(
                f"input_bbox min {low} exceeds max {high} on some axis")
        for ring_index, ring in enumerate(self.boundary_loops):
            for point in ring:
                _point3(point, f"boundary_loops[{ring_index}] vertex")
        for name in ("bbox_tolerance", "boundary_tolerance"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or value < 0:
                raise DccContractError(
                    f"{name} must be a finite non-negative number, not "
                    f"{value!r}")


def boundary_loops(mesh: ObjMesh) -> list[list[tuple[float, float, float]]]:
    """The open-boundary vertex rings of a mesh, as coordinates.

    A boundary edge is one used by exactly one face. Rings are walked
    along boundary adjacency; a boundary vertex with other than two
    boundary neighbours (a T-junction or a pinch) is refused, because a
    ring that cannot be walked is not a ring anyone can preserve. Rings
    are returned in a canonical order (by their lowest vertex index,
    started there, oriented towards the smaller neighbour) so the same
    mesh always yields the same list.
    """
    if not isinstance(mesh, ObjMesh):
        raise DccContractError(
            f"boundary_loops takes an ObjMesh, not {type(mesh).__name__}")
    edge_use: dict[tuple[int, int], int] = {}
    for face in mesh.faces:
        n = len(face)
        for i in range(n):
            a, b = face[i], face[(i + 1) % n]
            key = (a, b) if a < b else (b, a)
            edge_use[key] = edge_use.get(key, 0) + 1
    neighbours: dict[int, set[int]] = {}
    for (a, b), n in edge_use.items():
        if n == 1:
            neighbours.setdefault(a, set()).add(b)
            neighbours.setdefault(b, set()).add(a)
    bad = sorted(v for v, ns in neighbours.items() if len(ns) != 2)
    if bad:
        raise DccContractError(
            f"boundary vertices {bad[:8]} have other than two boundary "
            f"neighbours; the open boundary is not a set of simple rings")
    rings: list[list[int]] = []
    seen: set[int] = set()
    for start in sorted(neighbours):
        if start in seen:
            continue
        ring = [start]
        seen.add(start)
        previous, current = start, min(neighbours[start])
        while current != start:
            ring.append(current)
            seen.add(current)
            nxt = next(iter(neighbours[current] - {previous}))
            previous, current = current, nxt
        rings.append(ring)
    return [[tuple(mesh.vertices[v]) for v in ring] for ring in rings]


def expectations_for_input(mesh: ObjMesh, *, triangle_budget: int,
                           bbox_tolerance: float = 1e-3,
                           boundary_tolerance: float = 1e-3
                           ) -> "ReturnExpectations":
    """Derive what a return must preserve from the INPUT mesh itself:
    its owner components (one per connected component), the x-sign of
    each component's centroid, its bounding box, and its open-boundary
    rings. Nothing here is asserted by a caller; it is measured."""
    stats = topology_statistics(mesh)
    if stats["faces"] == 0:
        raise DccContractError(
            "the input mesh has no faces; there is nothing to remesh and "
            "nothing to expect")
    return ReturnExpectations(
        owner_components=stats["connected_components"],
        owner_centroid_x_signs=tuple(_sign(c["centroid"][0])
                                     for c in stats["components"]),
        triangle_budget=_budget(triangle_budget),
        input_bbox=(tuple(stats["bbox_min"]), tuple(stats["bbox_max"])),
        boundary_loops=boundary_loops(mesh),
        bbox_tolerance=bbox_tolerance,
        boundary_tolerance=boundary_tolerance,
        owner_signatures=tuple(component_signatures(mesh)))


def _expectations_document(expected: "ReturnExpectations") -> dict:
    return {
        "owner_components": expected.owner_components,
        "owner_centroid_x_signs": list(expected.owner_centroid_x_signs),
        "triangle_budget": expected.triangle_budget,
        "input_bbox": [list(expected.input_bbox[0]), list(expected.input_bbox[1])],
        "boundary_loops": [[list(p) for p in ring]
                           for ring in expected.boundary_loops],
        "bbox_tolerance": expected.bbox_tolerance,
        "boundary_tolerance": expected.boundary_tolerance,
        "owner_signatures": [dict(row) for row in expected.owner_signatures],
    }


def pin_expectations(plan: inv.InvocationPlan,
                     expected: "ReturnExpectations") -> Path:
    """Write `remesh-expectations.json` beside the settings, mode `x`,
    before the invocation. The budget must be the pinned budget."""
    if not isinstance(plan, inv.InvocationPlan):
        raise DccContractError(
            f"pin_expectations takes an InvocationPlan, not "
            f"{type(plan).__name__}")
    if not isinstance(expected, ReturnExpectations):
        raise DccContractError(
            f"expected must be a ReturnExpectations, not "
            f"{type(expected).__name__}")
    settings_path = plan.adapter_dir / SETTINGS_NAME
    if not settings_path.is_file():
        raise DccContractError(
            f"pin the settings first: {settings_path} is missing")
    pinned = json.loads(_read_text(settings_path))
    if pinned.get("triangle_budget") != expected.triangle_budget:
        raise DccContractError(
            f"[budget-disagrees] the pinned settings carry triangle_budget "
            f"{pinned.get('triangle_budget')!r} and the expectations "
            f"{expected.triangle_budget}; one attempt has one budget")
    if plan.receipt_path.exists():
        raise DccContractError(
            f"attempt {plan.attempt.attempt_id!r} already ran; expectations "
            f"are pinned before the invocation, not after it")
    target = plan.adapter_dir / EXPECTATIONS_NAME
    if target.exists():
        raise DccContractError(
            f"attempt {plan.attempt.attempt_id!r} already pins its "
            f"expectations at {target}; a different expectation is a new "
            f"attempt")
    document = {
        "schema": EXPECTATIONS_SCHEMA,
        "capability": CAPABILITY,
        "attempt_id": plan.attempt.attempt_id,
        "exchange_sha256": plan.attempt.exchange_sha256,
        "expectations": _expectations_document(expected),
        "pinned_utc": inv.utc_now(),
    }
    return write_json_exclusive(target, document)


def expectations_from_attempt(repo_root, attempt_path) -> "ReturnExpectations":
    """Read the pinned expectations back. Missing is a refusal: an
    attempt nobody pinned an expectation for has nothing to be judged
    against, and the gateway will not accept one from a caller."""
    root = Path(repo_root).resolve()
    attempt_root = inv.contained(root, attempt_path, "attempt root")
    attempt = read_attempt(root, attempt_root)
    target = attempt_root / inv.ADAPTER_DIRECTORY / EXPECTATIONS_NAME
    if not target.is_file():
        raise DccContractError(
            f"[expectations-not-pinned] {inv.ADAPTER_DIRECTORY}/"
            f"{EXPECTATIONS_NAME} is missing from attempt "
            f"{attempt.attempt_id!r}; pin_expectations writes it before the "
            f"invocation and the gateway reads it back")
    document = json.loads(_read_text(target))
    if document.get("schema") != EXPECTATIONS_SCHEMA \
            or document.get("attempt_id") != attempt.attempt_id \
            or document.get("exchange_sha256") != attempt.exchange_sha256:
        raise DccContractError(
            f"[expectations-not-pinned] {target} is not this attempt's "
            f"{EXPECTATIONS_SCHEMA} record")
    body = document.get("expectations")
    if not isinstance(body, dict):
        raise DccContractError(f"{target} carries no expectations object")
    try:
        return ReturnExpectations(
            owner_components=body["owner_components"],
            owner_centroid_x_signs=tuple(body["owner_centroid_x_signs"]),
            triangle_budget=body["triangle_budget"],
            input_bbox=(tuple(body["input_bbox"][0]), tuple(body["input_bbox"][1])),
            boundary_loops=[[tuple(p) for p in ring]
                            for ring in body.get("boundary_loops", [])],
            bbox_tolerance=body.get("bbox_tolerance", 1e-3),
            boundary_tolerance=body.get("boundary_tolerance", 1e-3),
            owner_signatures=tuple(body.get("owner_signatures", [])))
    except (KeyError, TypeError, ValueError) as problem:
        raise DccContractError(
            f"{target} is not a readable expectations record: "
            f"{type(problem).__name__}: {problem}") from None


def verify_from_attempt(repo_root, attempt_path) -> dict:
    """The gateway's route: expectations from the attempt, never from
    the caller, then the full verifier."""
    expected = expectations_from_attempt(repo_root, attempt_path)
    return verify_autoremesher_return(repo_root, attempt_path,
                                      expected=expected)


# ------------------------------------------------------- shape signature


def component_face_groups(mesh: ObjMesh) -> list[list[int]]:
    """Face indices per connected component (union-find over shared
    vertices), ordered by the component's lowest face index."""
    if not isinstance(mesh, ObjMesh):
        raise DccContractError(
            f"component_face_groups takes an ObjMesh, not {type(mesh).__name__}")
    parent = list(range(len(mesh.vertices)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for face in mesh.faces:
        root = find(face[0])
        for v in face[1:]:
            other = find(v)
            if other != root:
                parent[other] = root
    groups: dict[int, list[int]] = {}
    for index, face in enumerate(mesh.faces):
        groups.setdefault(find(face[0]), []).append(index)
    return [groups[key] for key in sorted(groups, key=lambda k: groups[k][0])]


def shape_signature(mesh: ObjMesh, face_indices: Sequence[int]) -> dict:
    """Area-weighted signature of one component.

    Face centroids weighted by face area approximate a surface integral,
    so the signature depends on the SHAPE and not on how densely the
    surface was sampled -- which is what a remesher changes. `extents`
    are the principal standard deviations, largest first. `chirality` is
    the sign of the mixed third moment E[u v w]/(s1 s2 s3) with u, v the
    two largest axes and w = u x v: invariant to eigenvector sign choices
    (flipping u or v flips w too), and it flips under reflection. It is
    0 -- UNDETERMINED, never a pass -- when the axes are degenerate or
    the moment is below CHIRALITY_DECISIVE.
    """
    import numpy as np

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    points, weights = [], []
    for index in face_indices:
        face = mesh.faces[index]
        for i in range(1, len(face) - 1):
            a, b, c = vertices[face[0]], vertices[face[i]], vertices[face[i + 1]]
            area = 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))
            if area > 0:
                points.append((a + b + c) / 3.0)
                weights.append(area)
    if not points or sum(weights) <= 0:
        raise DccContractError("a component with no area has no shape signature")
    P = np.asarray(points)
    W = np.asarray(weights)
    W = W / W.sum()
    centroid = (P * W[:, None]).sum(axis=0)
    X = P - centroid
    covariance = (X * W[:, None]).T @ X
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = np.clip(values[order], 0, None)
    vectors = vectors[:, order]
    extents = np.sqrt(values)
    s1, s2, s3 = (float(x) for x in extents)
    chirality = 0
    mixed = 0.0
    axes_distinct = s1 > 0 and (s1 - s2) > AXIS_DISTINCT * s1 and (s2 - s3) > AXIS_DISTINCT * s1
    if axes_distinct and s3 > 0:
        u, v = vectors[:, 0], vectors[:, 1]
        w = np.cross(u, v)
        mixed = float(((X @ u) * (X @ v) * (X @ w) * W).sum() / (s1 * s2 * s3))
        if abs(mixed) >= CHIRALITY_DECISIVE:
            chirality = 1 if mixed > 0 else -1
    return {
        "centroid": [float(x) for x in centroid],
        "extents": [s1, s2, s3],
        "mixed_third_moment": mixed,
        "axes_distinct": bool(axes_distinct),
        "chirality": chirality,
        "area": float(sum(weights)),
    }


def component_signatures(mesh: ObjMesh) -> list[dict]:
    """One `shape_signature` per connected component, in
    `component_face_groups` order."""
    return [shape_signature(mesh, group) for group in component_face_groups(mesh)]


def _look_alike(a: dict, b: dict, tolerance: float) -> bool:
    ea, eb = a["extents"], b["extents"]
    scale = max(ea[0], eb[0], 1e-12)
    return all(abs(x - y) <= tolerance * scale for x, y in zip(ea, eb))


def _signature_refusals(mesh: ObjMesh, expected: "ReturnExpectations") -> list[str]:
    """The bilateral rule. Each pinned owner is matched to the nearest
    unmatched output component by centroid; the match must keep the
    owner's extents and centroid within tolerance, and its chirality
    must not be the opposite hand. An owner whose chirality could not be
    determined AND who has a look-alike partner is refused outright: for
    that pair no geometry distinguishes a mirror from a swap, and the
    centroid-sign rule is not evidence."""
    import math as _math

    refusals: list[str] = []
    owners = list(expected.owner_signatures)
    if not owners:
        return ["[shape-signature] no owner signatures were pinned for this "
                "attempt; expectations_for_input records them from the input "
                "and the bilateral rule cannot run without them"]
    try:
        found = component_signatures(mesh)
    except DccContractError as problem:
        return [f"[shape-signature] {problem}"]

    tolerance = SIGNATURE_TOLERANCE
    for i, owner in enumerate(owners):
        if owner["chirality"] == 0:
            partners = [j for j, other in enumerate(owners)
                        if j != i and _look_alike(owner, other, tolerance)]
            if partners:
                refusals.append(
                    f"[mirror-ambiguous] owner {i} has undetermined chirality "
                    f"(mixed third moment below {CHIRALITY_DECISIVE} or degenerate "
                    f"axes) and look-alike partner(s) {partners} with the same "
                    f"extents; a mirrored pair and a swapped pair are the same "
                    f"geometry, so ownership cannot be certified on centroid "
                    f"signs and is refused")

    taken: set[int] = set()
    for i, owner in enumerate(owners):
        scale = max(owner["extents"][0], 1e-12)
        best, best_d = None, _math.inf
        for j, candidate in enumerate(found):
            if j in taken:
                continue
            d = _math.dist(owner["centroid"], candidate["centroid"])
            if d < best_d:
                best, best_d = j, d
        if best is None:
            refusals.append(f"[shape-signature] owner {i} has no output component "
                            f"left to match")
            continue
        taken.add(best)
        candidate = found[best]
        if best_d > tolerance * scale:
            refusals.append(
                f"[shape-signature] owner {i} centroid moved {best_d:.4f} "
                f"(> {tolerance} x extent {scale:.4f}) to output component {best}")
        if not _look_alike(owner, candidate, tolerance):
            refusals.append(
                f"[shape-signature] output component {best} has extents "
                f"{[round(x, 4) for x in candidate['extents']]} and owner {i} had "
                f"{[round(x, 4) for x in owner['extents']]}; the shape changed by "
                f"more than {tolerance} relative")
        if owner["chirality"] and candidate["chirality"] \
                and owner["chirality"] != candidate["chirality"]:
            refusals.append(
                f"[mirror] output component {best} has chirality "
                f"{candidate['chirality']:+d} and owner {i} had "
                f"{owner['chirality']:+d}; same extents, same place, opposite hand")
        if owner["chirality"] and candidate["chirality"] == 0:
            refusals.append(
                f"[shape-signature] owner {i} had a determined chirality "
                f"{owner['chirality']:+d} and output component {best} has none "
                f"(mixed third moment {candidate['mixed_third_moment']:.4f}); a "
                f"remesh that erased the hand is not preserving the form")
    return refusals


# ------------------------------------------------------------ the walls


def _sign(value: float) -> int:
    return 0 if value == 0 else (1 if value > 0 else -1)


def _mirror_refusals(components: list[dict], expected: ReturnExpectations
                     ) -> list[str]:
    """A component whose centroid x-sign is the opposite of EVERY
    expected nonzero sign cannot be any owner's descendant. With owners
    on both sides of x this rule is blind to a swap; the frame-drift
    rule carries that case when the owners differ in extent."""
    signs = [s for s in expected.owner_centroid_x_signs if s != 0]
    if not signs:
        return []
    out: list[str] = []
    for index, component in enumerate(components):
        cx = component["centroid"][0]
        found = _sign(cx)
        if found != 0 and all(found == -s for s in signs):
            out.append(
                f"[mirror] component {index} has centroid x = {cx:.6f} "
                f"(sign {found:+d}) and every expected owner centroid has "
                f"sign {signs[0]:+d}; the output is mirrored across x")
    return out


def _frame_refusals(stats: dict, expected: ReturnExpectations) -> list[str]:
    out: list[str] = []
    low, high = expected.input_bbox
    for axis, name in enumerate("xyz"):
        for label, got, want in (("min", stats["bbox_min"][axis], low[axis]),
                                 ("max", stats["bbox_max"][axis], high[axis])):
            drift = abs(got - want)
            if drift > expected.bbox_tolerance:
                out.append(
                    f"[frame-drift] axis {name} {label}: output {got!r} vs "
                    f"input {want!r} (drift {drift:.6g} > tolerance "
                    f"{expected.bbox_tolerance!r}); a unit scale or an axis "
                    f"swap moved the coordinate frame")
    return out


def _boundary_refusals(mesh: ObjMesh, expected: ReturnExpectations
                       ) -> tuple[list[str], int]:
    """Every expected ring vertex needs an output vertex within
    tolerance. A grid hash keyed on the tolerance keeps this linear."""
    out: list[str] = []
    checked = 0
    if not expected.boundary_loops:
        return out, checked
    cell = expected.boundary_tolerance if expected.boundary_tolerance > 0 \
        else 1e-9
    grid: dict[tuple[int, int, int], list[tuple[float, float, float]]] = {}
    for vertex in mesh.vertices:
        key = tuple(math.floor(c / cell) for c in vertex)
        grid.setdefault(key, []).append(vertex)  # type: ignore[arg-type]
    tolerance_sq = expected.boundary_tolerance ** 2
    for ring_index, ring in enumerate(expected.boundary_loops):
        lost: list[tuple[float, float, float]] = []
        for point in ring:
            px, py, pz = _point3(point, "boundary vertex")
            checked += 1
            kx, ky, kz = (math.floor(c / cell) for c in (px, py, pz))
            hit = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for vx, vy, vz in grid.get((kx + dx, ky + dy, kz + dz),
                                                   ()):
                            if ((vx - px) ** 2 + (vy - py) ** 2
                                    + (vz - pz) ** 2) <= tolerance_sq:
                                hit = True
                                break
                        if hit:
                            break
                    if hit:
                        break
                if hit:
                    break
            if not hit:
                lost.append((px, py, pz))
        if lost:
            shown = ", ".join(str(p) for p in lost[:3])
            more = f" and {len(lost) - 3} more" if len(lost) > 3 else ""
            out.append(
                f"[boundary-loss] boundary ring {ring_index} lost "
                f"{len(lost)} of {len(ring)} vertices: no output vertex "
                f"within {expected.boundary_tolerance!r} of {shown}{more}; "
                f"an interface the next stage must meet has moved")
    return out, checked


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as problem:
        raise DccContractError(
            f"{path} is not UTF-8 text ({problem.reason} at byte "
            f"{problem.start})") from None


def verify_autoremesher_return(repo_root, attempt_path, *,
                               expected: ReturnExpectations) -> dict:
    """Judge a sealed AutoRemesher return, or refuse with every wall.

    `adapter.verify` runs FIRST and its refusals are raised unchanged:
    the receipt, the return and their correspondence are proven before a
    single remesh-specific byte is read. Everything after that reads
    the sealed copies under `return/`.
    """
    if not isinstance(expected, ReturnExpectations):
        raise DccContractError(
            f"expected must be a ReturnExpectations, not "
            f"{type(expected).__name__}")
    root = Path(repo_root).resolve()
    attempt_root = inv.contained(root, attempt_path, "attempt root")
    attempt = read_attempt(root, attempt_root)
    if attempt.capability != CAPABILITY:
        raise DccContractError(
            f"attempt {attempt.attempt_id!r} was opened for capability "
            f"{attempt.capability!r}, not {CAPABILITY!r}")

    generic = adapter.verify(root, attempt_root)      # raises on any divergence
    returned = {row["role"]: root / row["path"]
                for row in generic.return_manifest["artifacts"]}
    for path in returned.values():
        inv.contained(attempt.return_directory, path, "returned artifact")

    refusals: list[str] = []

    # ---- the pinned request
    pinned: dict | None = None
    settings_path = attempt_root / inv.ADAPTER_DIRECTORY / SETTINGS_NAME
    if not settings_path.is_file():
        refusals.append(
            f"[settings-not-pinned] {inv.ADAPTER_DIRECTORY}/{SETTINGS_NAME} "
            f"is missing from attempt {attempt.attempt_id!r}; the settings "
            f"and the budget are pinned beside the plan by pin_settings, "
            f"and an unpinned request cannot be checked against its result")
    else:
        try:
            pinned = json.loads(_read_text(settings_path))
        except (json.JSONDecodeError, DccContractError) as problem:
            refusals.append(f"[settings-not-pinned] {settings_path} is not "
                            f"readable: {problem}")
            pinned = None
        if pinned is not None:
            if pinned.get("schema") != SETTINGS_SCHEMA \
                    or pinned.get("attempt_id") != attempt.attempt_id:
                refusals.append(
                    f"[settings-not-pinned] {settings_path} is not this "
                    f"attempt's {SETTINGS_SCHEMA} record")
                pinned = None
            elif pinned.get("triangle_budget") != expected.triangle_budget:
                refusals.append(
                    f"[budget-disagrees] the pinned triangle_budget is "
                    f"{pinned.get('triangle_budget')!r} and the expectation "
                    f"applies {expected.triangle_budget}; the budget the plan "
                    f"was made against is the budget it is judged by")

    # ---- the report
    report: dict | None = None
    if REPORT_ROLE not in returned:
        refusals.append(
            f"[missing-report] the return carries roles {sorted(returned)} "
            f"and no {REPORT_ROLE!r}; the tool's report is a declared output")
    else:
        try:
            report = parse_report(_read_text(returned[REPORT_ROLE]))
        except DccContractError as problem:
            refusals.append(f"[malformed-report] {problem}")
        if report is not None and pinned is not None:
            wanted = pinned.get("settings", {})
            for name, _flag in SETTING_FLAGS:
                if name in wanted and report.get(name) != wanted[name]:
                    refusals.append(
                        f"[report-disagrees] the report says {name} = "
                        f"{report.get(name)!r} and the pinned request was "
                        f"{wanted[name]!r}; the tool reported a different "
                        f"request than the one made")

    # ---- the mesh
    mesh: ObjMesh | None = None
    stats: dict | None = None
    if MESH_ROLE not in returned:
        refusals.append(
            f"[missing-mesh] the return carries roles {sorted(returned)} and "
            f"no {MESH_ROLE!r}; there is nothing to judge")
    else:
        mesh_path = returned[MESH_ROLE]
        first = mesh_path.read_bytes().split(b"\n", 1)[0].decode(
            "utf-8", errors="replace").strip()
        if not first.startswith(EXPECTED_OBJ_HEADER):
            refusals.append(
                f"[wrong-header] the OBJ begins {first[:60]!r}, not "
                f"{EXPECTED_OBJ_HEADER!r}; AutoRemesher writes its name on "
                f"the first line and this file was written by something else")
        else:
            # THE HEADER IS THE VERSION OBSERVATION. The real binary prints
            # no version on its command line (measured: `--version` ->
            # "AutoRemesher "), so its pin declares no version command and
            # the receipt carries the pin's label with evidence "digest".
            # The only place the program states its version is this line,
            # and it must be the label the pinned bytes were declared as.
            executable = generic.receipt.get("executable", {})
            if executable.get("version_evidence") == "digest":
                wanted = f"{EXPECTED_OBJ_HEADER} {executable.get('version')}"
                if first != wanted:
                    refusals.append(
                        f"[wrong-header] the OBJ header is {first!r} and the pin "
                        f"labels these bytes {executable.get('version')!r} "
                        f"({wanted!r} expected); the program's own output is "
                        f"the version observation for a binary with no "
                        f"version command, and it disagrees with the pin")
        try:
            mesh = read_obj(mesh_path)
        except DccContractError as problem:
            refusals.append(f"[malformed-obj] {problem}")
    boundary_checked = 0
    if mesh is not None:
        stats = topology_statistics(mesh)
        if stats["faces"] == 0:
            refusals.append(
                f"[empty-output] the remeshed OBJ has {stats['vertices']} "
                f"vertices and 0 faces; an empty remesh is a failed remesh")
        if report is not None:
            non_quads = stats["triangles"] + stats["ngons"]
            for label, said, found in (("Quads", report["quads"], stats["quads"]),
                                       ("Non-quads", report["non_quads"], non_quads),
                                       ("Vertices", report["vertices"],
                                        stats["vertices"])):
                if said != found:
                    refusals.append(
                        f"[report-disagrees] the report says {label}: {said} "
                        f"and the OBJ has {found}; a report that says one "
                        f"thing while the mesh says another is a forgery "
                        f"signal")
        cost = stats["triangle_equivalent"]
        if cost > expected.triangle_budget:
            refusals.append(
                f"[over-budget] the output costs {cost} triangles "
                f"({stats['quads']} quads * 2 + {stats['triangles']} "
                f"triangles + {cost - stats['quads'] * 2 - stats['triangles']} "
                f"from n-gons) and the triangle_budget is "
                f"{expected.triangle_budget}")
        if stats["faces"] > 0:
            found = stats["connected_components"]
            names = stats["object_names"]
            if found > expected.owner_components or len(names) > 1:
                refusals.append(
                    f"[extra-mesh] the output has {found} connected "
                    f"components and {len(names)} object names {list(names)} "
                    f"for {expected.owner_components} owner mesh(es); a "
                    f"remesh proposes topology for the owners it was given "
                    f"and adds nothing")
            elif found < expected.owner_components:
                refusals.append(
                    f"[merge-owners] the output has {found} connected "
                    f"component(s) for {expected.owner_components} owner "
                    f"mesh(es); separate owners came back joined, which is "
                    f"ownership merging and is never a remesh's to decide")
            refusals += _mirror_refusals(stats["components"], expected)
        refusals += _frame_refusals(stats, expected)
        lost, boundary_checked = _boundary_refusals(mesh, expected)
        refusals += lost
        refusals += _signature_refusals(mesh, expected)

    if refusals:
        raise AutoRemesherRefused(refusals)

    assert stats is not None and report is not None  # every wall passed
    return {
        "schema": VERIFICATION_SCHEMA,
        "verdict": VERIFIED,
        "capability": CAPABILITY,
        "attempt_id": attempt.attempt_id,
        "attempt_path": repo_relative(root, attempt_root),
        "exchange_sha256": attempt.exchange_sha256,
        "generic_verification": {
            "verdict": generic.verdict,
            "outcome": generic.outcome,
            "artifacts_verified": generic.artifacts_verified},
        "settings": dict((pinned or {}).get("settings", {})),
        "triangle_budget": expected.triangle_budget,
        "triangle_equivalent": stats["triangle_equivalent"],
        "statistics": stats,
        "report": report,
        "owner_components": expected.owner_components,
        "boundary_loops_checked": len(expected.boundary_loops),
        "boundary_vertices_checked": boundary_checked,
        "changes_made": False,
        "what_this_is_not": WHAT_THIS_IS_NOT,
    }
