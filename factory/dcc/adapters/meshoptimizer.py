"""The meshoptimizer capability adapter: PROTECTED simplification and LOD
candidates through gltfpack, over the generic contract. A budget stage,
never a sculpting stage.

meshoptimizer (zeux/meshoptimizer, tag v1.2, commit
9d9890c73011d75920af614485296d1e03e95448) is a C++ LIBRARY. Its only
released executable is gltfpack (`gltf/gltfpack.cpp`): `gltfpack
[options] -i input -o output`, input `.obj` / `.gltf` / `.glb`, output
`.gltf` or `.glb` ONLY, and `gltfpack -v` alone prints `gltfpack 1.2`
to STDERR. Reading an OBJ (parseobj.cpp), `g <name>` groups become named
glTF NODES and `usemtl <name>` materials become named glTF materials; a
`.mtl` is optional and the `usemtl` name is the material identity here.
Everything this module knows about the tool was read from that source
at that commit; nothing was measured against a running binary, because
no gltfpack binary exists on any machine this repository runs on and
none may be downloaded, installed or started by this lane.

WHAT gltfpack CAN BE TOLD, and what this adapter pins:

    -si R    simplification ratio in (0, 1]
    -se E    error limit in [0, 1], a fraction of the mesh extent
             (gltfpack's default 0.01)
    -slb     lock border vertices              REQUIRED
    -kn      keep named nodes                  REQUIRED (owners stay apart)
    -km      keep named materials              REQUIRED (materials stay apart)
    -noq     disable quantization              REQUIRED (positions stay
             float32; no extension appears)
    -sp      permissive simplification         EXPERIMENTAL library path;
             refused unless `allow_experimental=True` is passed explicitly
    -r FILE  a JSON report {"generator", "scene", "render", "data"}

    -sa      aggressive / sloppy: "disregards quality"       NEVER emitted
    -svd / -ssd  temporary switches marked "avoid production usage"
                                                             NEVER emitted

WHAT gltfpack CANNOT BE TOLD. Per-vertex locks, priorities, protect
flags, attribute weights, Regularize / Prune and the library's
`result_error` have no command-line switch. `-slb` is a per-MESH border
lock and NOT a per-vertex lock; nothing about a frozen wrist interface,
a piece of jewellery, a garment border or a fold reaches the tool. So
the FACTORY enforces protections POST HOC: `expectations_for_input`
builds a `protection.ProtectionMap` from the INPUT before the run and
pins it in the attempt, and `verify_meshoptimizer_return` judges the
sealed `.glb` against it after the run. The `accumulated_error` in a
verified result is the factory's own VERTEX-TO-VERTEX measurement
(nearest input vertex to each output vertex; max and mean), not a
surface distance and not the library's `result_error`, which gltfpack
does not expose.

WHAT THIS MODULE IS. A thin, typed layer over `factory.dcc.adapter`:

    plan_spec(...)                     -> gateway.InvocationSpec
    lod_plan_specs(...)                -> one spec per LOD level
    adapter.prepare(.., **spec)        -> InvocationPlan          (generic)
    pin_settings(plan, ..)             -> simplify-settings.json  (this module)
    pin_expectations(plan, ..)         -> simplify-expectations.json
    adapter.invoke(plan)               -> InvocationReceipt        (generic)
    adapter.seal(plan, receipt, ..)    -> return.json              (generic)
    verify_from_attempt(root, attempt) -> adapter.verify FIRST, then the
                                          simplification-specific walls,
                                          expectations read back from the
                                          attempt and never from a caller

ONE ATTEMPT IS ONE INVOCATION. An LOD chain is several attempts:
`lod_plan_specs` returns one spec per level, each with its own output
roles (`lod{n}_scene`, `lod{n}_report`), its own work files and its own
ratio, and each is prepared, pinned, invoked, sealed and verified on
its own. Nothing here runs two levels in one process.

THE WALLS, each named in its refusal:

    [settings-not-pinned]      no simplify-settings.json beside the plan
    [budget-disagrees]         the pinned budget is not the one applied
    [settings-disagree]        the pinned ratio / error are not the
                               expectation's
    [input-mismatch]           the plan's input is not the one the
                               expectations were derived from
    [missing-report]           the return carries no report
    [malformed-report]         the report is not the gltfpack JSON shape
    [report-disagrees]         report nodeCount / materialCount != the
                               scene's own counts
    [target-not-reported]      report triangleCount != the scene's
                               triangle count. The tool "can stop short
                               of the target"; that is allowed ONLY when
                               the report and the scene agree, and the
                               shortfall is then recorded as
                               `target_shortfall`
    [missing-scene]            the return carries no scene
    [malformed-scene]          the .glb cannot be read
    [extensions-present]       any extensionsRequired / extensionsUsed
                               (we ran with -noq)
    [empty-output]             0 triangles
    [over-budget]              triangles > triangle_budget
    [frame-drift]              the bounding box moved more than the
                               error limit allows (a unit scale, an axis
                               swap, a mirror)
    [owner-merged] [material-changed] [protected-moved] [crack]
    [intersections-increased] [priority-lost] [fold-flattened]
                               from protection.verify_protection

All of them are collected and raised ONCE as `MeshoptimizerRefused`,
so a caller fixing one wall at a time sees every wall. The generic
contract's refusals -- a rewritten input, a forged receipt, a missing
declared output, a timeout, an executable whose bytes are not the
pin's -- are made by the generic contract, and `adapter.verify` refuses
first.

WHAT A VERIFIED RETURN IS NOT. A triangle count under budget with every
protection intact is not a visual approval. A simplified candidate is a
budget candidate for review; Gary judges appearance by looking, and
this stage may never be recorded as authoring or as sculpting. Nothing
here approves, promotes, publishes or asks for a headset test, and
nothing here starts a process, takes the writer lease, or opens a
`.blend`.
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from factory.dcc import adapter
from factory.dcc import gltf, gltfcheck
from factory.dcc import invocation as inv
from factory.dcc import protection
from factory.dcc.attempts import AttemptRecord, read_attempt
from factory.dcc.capabilities import ToolPin
from factory.dcc.exchange import (ExchangeRecord, read_exchange_record,
                                  repo_relative, sha256_file,
                                  write_json_exclusive)
from factory.dcc.model import DccContractError

# ----------------------------------------------------------- vocabulary

CAPABILITY = "meshoptimizer"
TECHNOLOGY_ID = "meshoptimizer"
SOURCE_COMMIT = "9d9890c73011d75920af614485296d1e03e95448"

#: gltfpack's `-r` report begins its generator string with this.
EXPECTED_GENERATOR_PREFIX = "gltfpack "

OUTPUT_ROLES: dict[str, str] = {"simplified_scene": "simplified.glb",
                                "report": "report.json"}
SCENE_ROLE = "simplified_scene"
REPORT_ROLE = "report"

#: Switches this adapter will never place in an argument vector.
NEVER_EMITTED_SWITCHES: tuple[str, ...] = ("-sa", "-svd", "-ssd")

SETTINGS_NAME = "simplify-settings.json"
SETTINGS_SCHEMA = "af-meshoptimizer-settings/1"
EXPECTATIONS_NAME = "simplify-expectations.json"
EXPECTATIONS_SCHEMA = "af-meshoptimizer-expectations/1"
VERIFICATION_SCHEMA = "af-meshoptimizer-verification/1"
VERIFIED = "VERIFIED"

#: The slack over `input_triangles * ratio` past which an output counts
#: as having stopped short of its target.
SHORTFALL_SLACK = 0.05

ENVIRONMENT_ALLOWLIST: tuple[str, ...] = (
    "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "PATHEXT", "COMSPEC")

DEFAULT_TIMEOUT_S = 1800

WHAT_THIS_IS_NOT = (
    "a visual approval, a promotion, a publishing step, a human-test "
    "claim, or a sculpting or authoring stage. A triangle count under "
    "budget with every protection intact says nothing about how the "
    "surface looks: Gary judges appearance by looking. This candidate goes "
    "to review; promotion and publishing are separate human decisions, "
    "and a headset test runs through its own gate")

_REPORT_SCENE_KEYS = ("nodeCount", "meshCount", "materialCount",
                      "textureCount", "animationCount")
_REPORT_RENDER_KEYS = ("drawCount", "instanceCount", "triangleCount")
_FACE_TOKEN_RE = re.compile(r"^(-?\d+)(?:/(-?\d*)(?:/(-?\d*))?)?$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class MeshoptimizerRefused(DccContractError):
    """Every simplification-specific reason the return is refused, at once."""

    def __init__(self, refusals: Sequence[str]):
        self.refusals = tuple(str(reason) for reason in refusals)
        super().__init__("; ".join(self.refusals))


# ------------------------------------------------------------- settings


def _unit_float(name: str, value, *, low_open: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DccContractError(
            f"{name} must be a number, not {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise DccContractError(f"{name} is {value!r}; NaN and inf are refused")
    if (number <= 0.0 if low_open else number < 0.0) or number > 1.0:
        span = "(0, 1]" if low_open else "[0, 1]"
        raise DccContractError(
            f"{name} is {value!r}; gltfpack takes {span} and a value it would "
            f"clamp is not a setting that was applied")
    return number


def _flag(name: str, value) -> bool:
    if not isinstance(value, bool):
        raise DccContractError(f"{name} must be a bool, not {type(value).__name__}")
    return value


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DccContractError(
            f"{name} must be an int, not {type(value).__name__}")
    if value <= 0:
        raise DccContractError(f"{name} is {value}; it must be positive")
    return value


@dataclass(frozen=True)
class SimplifySettings:
    """Exactly the gltfpack switches this adapter emits, validated on
    construction. `lock_borders`, `keep_nodes` and `keep_materials` must
    stay True and `quantize` must stay False -- the other values would
    let the tool merge owners, merge materials or move positions, so
    they are REFUSED rather than emitted. `permissive` (`-sp`) is an
    experimental library path and is refused unless `allow_experimental`
    is passed True explicitly; both default to False."""

    ratio: float
    error: float = 0.01
    lock_borders: bool = True
    keep_nodes: bool = True
    keep_materials: bool = True
    quantize: bool = False
    permissive: bool = False
    allow_experimental: bool = False

    def __post_init__(self) -> None:
        _unit_float("ratio", self.ratio, low_open=True)
        _unit_float("error", self.error, low_open=False)
        for name in ("lock_borders", "keep_nodes", "keep_materials"):
            if not _flag(name, getattr(self, name)):
                raise DccContractError(
                    f"{name}=False is refused: without it gltfpack may "
                    f"{'move border vertices' if name == 'lock_borders' else 'merge owners' if name == 'keep_nodes' else 'merge materials'}, "
                    f"which is never a simplification's to decide")
        if _flag("quantize", self.quantize):
            raise DccContractError(
                "quantize=True is refused: -noq keeps positions float32 and "
                "keeps KHR_mesh_quantization out of the output")
        _flag("allow_experimental", self.allow_experimental)
        if _flag("permissive", self.permissive) and not self.allow_experimental:
            raise DccContractError(
                "permissive=True (-sp) is an EXPERIMENTAL meshoptimizer path, "
                "disabled by default; it is refused unless allow_experimental="
                "True is passed explicitly")

    def as_argv_tail(self) -> list[str]:
        """`-si R -se E -slb -kn -km -noq`, plus `-sp` only when permissive
        was explicitly allowed. Ratios and errors are `repr(float)`."""
        tail = ["-si", repr(float(self.ratio)), "-se", repr(float(self.error)),
                "-slb", "-kn", "-km", "-noq"]
        if self.permissive:
            tail.append("-sp")
        return tail

    def to_document(self) -> dict:
        return {"ratio": float(self.ratio), "error": float(self.error),
                "lock_borders": True, "keep_nodes": True, "keep_materials": True,
                "quantize": False, "permissive": bool(self.permissive),
                "allow_experimental": bool(self.allow_experimental)}

    @classmethod
    def from_document(cls, document: dict) -> "SimplifySettings":
        try:
            return cls(ratio=document["ratio"], error=document["error"],
                       lock_borders=document.get("lock_borders", True),
                       keep_nodes=document.get("keep_nodes", True),
                       keep_materials=document.get("keep_materials", True),
                       quantize=document.get("quantize", False),
                       permissive=document.get("permissive", False),
                       allow_experimental=document.get("allow_experimental", False))
        except (KeyError, TypeError) as problem:
            raise DccContractError(
                f"not a settings document: {type(problem).__name__}: {problem}"
            ) from None


# ------------------------------------------------------------ planning


def _check_plan_inputs(exchange, settings, pin, input_role, triangle_budget,
                       wrapper_role, timeout_s) -> tuple[Path | None, int]:
    if not isinstance(settings, SimplifySettings):
        raise DccContractError(
            f"settings must be a SimplifySettings, not {type(settings).__name__}")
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
    budget = _positive_int("triangle_budget", triangle_budget)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, int) or timeout_s <= 0:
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
    return declared_manifest, budget


def _spec(declared_manifest: Path | None, settings: SimplifySettings, pin: ToolPin,
          input_role: str, wrapper_role: str | None, output_roles: dict[str, str],
          scene_role: str, report_role: str, timeout_s: int):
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
        vector += ["-i", str(record.file(input_role)),
                   "-o", str(work / output_roles[scene_role]),
                   "-r", str(work / output_roles[report_role]),
                   *tail]
        return vector

    inputs = [input_role] if wrapper_role is None else [input_role, wrapper_role]
    # Imported here, not at module top: the gateway may import this
    # module to route `verify`, and a top-level import back is a cycle.
    from factory.dcc import gateway

    return gateway.InvocationSpec(
        argv=argv, outputs=dict(output_roles), inputs=inputs,
        environment_allowlist=list(ENVIRONMENT_ALLOWLIST), timeout_s=timeout_s)


def plan_spec(exchange, settings: SimplifySettings, *, pin: ToolPin,
              input_role: str, triangle_budget: int,
              wrapper_role: str | None = None,
              timeout_s: int = DEFAULT_TIMEOUT_S) -> "gateway.InvocationSpec":
    """The `InvocationSpec` for one simplification of `input_role`.

    `argv` is a CALLABLE taking the opened `AttemptRecord`, because the
    output paths live inside the attempt. It returns

        [pin.exe, "-i", <exchange file of input_role>,
         "-o", <work>/simplified.glb, "-r", <work>/report.json,
         *settings.as_argv_tail()]

    There is no executable digest here and no parameter for one: the
    identity is the pin's `exe_sha256`, measured by the generic contract
    at prepare and again at invoke. `wrapper_role` exists for the unit
    suite ONLY (a script started through `sys.executable`, bound by
    digest like every other input); a real pin has no wrapper.
    """
    declared, _budget = _check_plan_inputs(exchange, settings, pin, input_role,
                                           triangle_budget, wrapper_role, timeout_s)
    return _spec(declared, settings, pin, input_role, wrapper_role,
                 dict(OUTPUT_ROLES), SCENE_ROLE, REPORT_ROLE, timeout_s)


@dataclass(frozen=True)
class LodPlan:
    """One LOD level: its 1-based `level`, its ratio, the settings that
    carry it, its output roles, and the spec to prepare its OWN attempt
    with. Two levels are two attempts."""

    level: int
    ratio: float
    settings: SimplifySettings
    output_roles: dict[str, str]
    spec: object

    @property
    def scene_role(self) -> str:
        return f"lod{self.level}_scene"

    @property
    def report_role(self) -> str:
        return f"lod{self.level}_report"


def lod_roles(level: int) -> dict[str, str]:
    level = _positive_int("level", level)
    return {f"lod{level}_scene": f"lod{level}.glb",
            f"lod{level}_report": f"lod{level}-report.json"}


def lod_plan_specs(exchange, settings: SimplifySettings, *, pin: ToolPin,
                   input_role: str, triangle_budget: int,
                   lod_levels: Sequence[float], wrapper_role: str | None = None,
                   timeout_s: int = DEFAULT_TIMEOUT_S) -> tuple[LodPlan, ...]:
    """One spec per extra LOD level. `lod_levels` are ratios, each
    strictly below `settings.ratio` and strictly decreasing, so the
    chain is a chain. Level n writes `lod{n}.glb` and `lod{n}-report.json`
    under roles `lod{n}_scene` / `lod{n}_report`; each level is its own
    attempt (one attempt is one invocation)."""
    declared, _budget = _check_plan_inputs(exchange, settings, pin, input_role,
                                           triangle_budget, wrapper_role, timeout_s)
    levels = list(lod_levels)
    if not levels:
        raise DccContractError("lod_levels names no level; nothing to plan")
    previous = float(settings.ratio)
    plans: list[LodPlan] = []
    for number, ratio in enumerate(levels, start=1):
        value = _unit_float(f"lod_levels[{number - 1}] ratio", ratio, low_open=True)
        if number == 1 and value >= previous:
            raise DccContractError(
                f"LOD level 1 ratio {value!r} is not below the base ratio "
                f"{previous!r}; a level coarser than its base is not a level")
        if number > 1 and value >= previous:
            raise DccContractError(
                f"lod_levels must be strictly decreasing; level {number} ratio "
                f"{value!r} is not below level {number - 1} ratio {previous!r}")
        level_settings = SimplifySettings(
            ratio=value, error=settings.error, permissive=settings.permissive,
            allow_experimental=settings.allow_experimental)
        roles = lod_roles(number)
        spec = _spec(declared, level_settings, pin, input_role, wrapper_role,
                     roles, f"lod{number}_scene", f"lod{number}_report", timeout_s)
        plans.append(LodPlan(level=number, ratio=value, settings=level_settings,
                             output_roles=roles, spec=spec))
        previous = value
    return tuple(plans)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as problem:
        raise DccContractError(
            f"{path} is not UTF-8 text ({problem.reason} at byte "
            f"{problem.start})") from None


def pin_settings(plan: inv.InvocationPlan, settings: SimplifySettings,
                 triangle_budget: int, *, input_role: str,
                 scene_role: str = SCENE_ROLE, report_role: str = REPORT_ROLE,
                 lod_level: int = 0) -> Path:
    """Write `simplify-settings.json` into the attempt's adapter
    directory, mode `x`, after `adapter.prepare` and before
    `adapter.invoke`. The settings must be the ones the plan's argv
    carries, `-i` must be the exchange file of `input_role`, and `-o` /
    `-r` must be the declared outputs of `scene_role` / `report_role`."""
    if not isinstance(plan, inv.InvocationPlan):
        raise DccContractError(
            f"pin_settings takes an InvocationPlan, not {type(plan).__name__}")
    if not isinstance(settings, SimplifySettings):
        raise DccContractError(
            f"settings must be a SimplifySettings, not {type(settings).__name__}")
    budget = _positive_int("triangle_budget", triangle_budget)
    if isinstance(lod_level, bool) or not isinstance(lod_level, int) or lod_level < 0:
        raise DccContractError(f"lod_level must be a non-negative int, not {lod_level!r}")
    tail = settings.as_argv_tail()
    argv = list(plan.argv)
    if argv[-len(tail):] != tail:
        raise DccContractError(
            f"the plan's argv ends {argv[-len(tail):]} and the settings being "
            f"pinned are {tail}; the pinned settings must be the ones the plan "
            f"bound")
    declared_inputs = {row.role: (plan.repo_root / row.path).resolve()
                       for row in plan.inputs}
    if input_role not in declared_inputs:
        raise DccContractError(
            f"input_role {input_role!r} is not a declared input of the plan "
            f"({sorted(declared_inputs)})")
    try:
        bound_input = Path(argv[argv.index("-i") + 1]).resolve()
    except (ValueError, IndexError):
        raise DccContractError("the plan's argv carries no -i input") from None
    if bound_input != declared_inputs[input_role]:
        raise DccContractError(
            f"the plan's -i is {bound_input} and input_role {input_role!r} is "
            f"{declared_inputs[input_role]}; the pinned input must be the one "
            f"the plan bound")
    outputs = {role: (plan.repo_root / relative).resolve()
               for role, relative in plan.outputs}
    for role, flag in ((scene_role, "-o"), (report_role, "-r")):
        if role not in outputs:
            raise DccContractError(
                f"the plan declares outputs {sorted(outputs)} and no {role!r}; "
                f"the scene and the report are declared outputs")
        try:
            bound = Path(argv[argv.index(flag) + 1]).resolve()
        except (ValueError, IndexError):
            raise DccContractError(f"the plan's argv carries no {flag}") from None
        if bound != outputs[role]:
            raise DccContractError(
                f"the plan's {flag} is {bound} and output {role!r} is "
                f"{outputs[role]}")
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
        "source_commit": SOURCE_COMMIT,
        "attempt_id": plan.attempt.attempt_id,
        "exchange_sha256": plan.attempt.exchange_sha256,
        "triangle_budget": budget,
        "input_role": input_role,
        "scene_role": scene_role,
        "report_role": report_role,
        "lod_level": lod_level,
        "settings": settings.to_document(),
        "argv_tail": tail,
        "pinned_utc": inv.utc_now(),
    }
    return write_json_exclusive(target, document)


# --------------------------------------------------------------- report


def _count(mapping: dict, key: str, where: str) -> int:
    if key not in mapping:
        raise DccContractError(f"the report's {where} has no {key!r}")
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DccContractError(
            f"the report's {where}.{key} is {value!r}, not a non-negative "
            f"integer count")
    return value


def parse_report(text: str) -> dict:
    """gltfpack's `-r` JSON, parsed strictly: an object with `generator`
    (starting `gltfpack `), `scene` (nodeCount, meshCount, materialCount,
    textureCount, animationCount), `render` (drawCount, instanceCount,
    triangleCount) and `data` (an object; its keys are the tool's), every
    count a non-negative integer."""
    if not isinstance(text, str):
        raise DccContractError(
            f"parse_report takes the report text, not {type(text).__name__}")
    try:
        document = json.loads(text)
    except json.JSONDecodeError as problem:
        raise DccContractError(f"the report is not JSON: {problem}") from None
    if not isinstance(document, dict):
        raise DccContractError("the report is not a JSON object")
    generator = document.get("generator")
    if not isinstance(generator, str):
        raise DccContractError("the report has no 'generator' string")
    if not generator.startswith(EXPECTED_GENERATOR_PREFIX):
        raise DccContractError(
            f"the report's generator is {generator!r}, not "
            f"'{EXPECTED_GENERATOR_PREFIX}<version>'; not a gltfpack report")
    for key in ("scene", "render", "data"):
        if not isinstance(document.get(key), dict):
            raise DccContractError(f"the report has no {key!r} object")
    scene = {key: _count(document["scene"], key, "scene") for key in _REPORT_SCENE_KEYS}
    render = {key: _count(document["render"], key, "render") for key in _REPORT_RENDER_KEYS}
    return {"generator": generator, "scene": scene, "render": render,
            "data": dict(document["data"])}


# ------------------------------------------------------------------ OBJ


def read_input_indexed(path) -> protection.IndexedMesh:
    """The plan's input as an IndexedMesh: OBJ through `read_obj_indexed`,
    glTF (.glb/.gltf, which gltfpack also accepts) through the scene
    reader with node names as owners and material names as materials."""
    file = Path(path)
    if file.suffix.lower() in gltf.SUFFIXES:
        return indexed_mesh_from_scene(gltf.read_gltf(file))
    return read_obj_indexed(file)


def input_inventory(path) -> dict | None:
    """The scene inventory of a glTF input, or None for an OBJ input,
    which carries no transforms, skins, morph targets, animations or
    metadata to preserve."""
    file = Path(path)
    if file.suffix.lower() in gltf.SUFFIXES:
        return gltfcheck.inventory(file)
    return None


def read_obj_indexed(path) -> protection.IndexedMesh:
    """Read an OBJ into an `IndexedMesh`: `v` (three finite floats), `g`
    (the OWNER of the faces that follow), `usemtl` (their MATERIAL), `f`
    (the four index forms, 1-based, fan-triangulated the way fast_obj
    does for gltfpack). Every face must follow a `g` and a `usemtl`: an
    owner and a material identity are what the output is checked
    against, and a face without them has nothing to be checked with.
    Degenerate faces are refused."""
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
    faces: list[tuple[int, int, int]] = []
    owners: list[str] = []
    materials: list[str] = []
    group = material = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        keyword, rest = parts[0], parts[1:]
        if keyword == "v":
            if len(rest) != 3:
                raise DccContractError(
                    f"{file}:{number}: a vertex has 3 coordinates, not {len(rest)}")
            coords = []
            for token in rest:
                try:
                    value = float(token)
                except ValueError:
                    raise DccContractError(
                        f"{file}:{number}: {token!r} is not a number") from None
                if not math.isfinite(value):
                    raise DccContractError(
                        f"{file}:{number}: coordinates must be finite, not {token!r}")
                coords.append(value)
            vertices.append((coords[0], coords[1], coords[2]))
        elif keyword == "g":
            group = " ".join(rest)
            if not group:
                raise DccContractError(f"{file}:{number}: `g` without a name")
        elif keyword == "usemtl":
            material = " ".join(rest)
            if not material:
                raise DccContractError(f"{file}:{number}: `usemtl` without a name")
        elif keyword == "f":
            if group is None:
                raise DccContractError(
                    f"{file}:{number}: a face before any `g ` group; every face "
                    f"needs an owner")
            if material is None:
                raise DccContractError(
                    f"{file}:{number}: a face before any `usemtl`; every face "
                    f"needs a material identity")
            if len(rest) < 3:
                raise DccContractError(
                    f"{file}:{number}: a face has at least 3 indices, not {len(rest)}")
            indices: list[int] = []
            for token in rest:
                match = _FACE_TOKEN_RE.match(token)
                if not match:
                    raise DccContractError(
                        f"{file}:{number}: face token {token!r} is not one of "
                        f"the forms v, v/vt, v//vn, v/vt/vn, or is not an "
                        f"integer index")
                index = int(match.group(1))
                if index < 0:
                    raise DccContractError(
                        f"{file}:{number}: negative (relative) face index "
                        f"{index}; refused")
                if index == 0:
                    raise DccContractError(
                        f"{file}:{number}: face index 0; OBJ indices are 1-based")
                if index > len(vertices):
                    raise DccContractError(
                        f"{file}:{number}: face index {index} but only "
                        f"{len(vertices)} vertices have been read")
                indices.append(index - 1)
            for i in range(1, len(indices) - 1):
                triangle = (indices[0], indices[i], indices[i + 1])
                if len(set(triangle)) < 3:
                    raise DccContractError(
                        f"{file}:{number}: degenerate face {triangle}")
                faces.append(triangle)
                owners.append(group)
                materials.append(material)
    if not vertices:
        raise DccContractError(f"{file} has no vertex ('v') line; not an OBJ")
    if not faces:
        raise DccContractError(f"{file} has no face ('f') line; nothing to simplify")
    return protection.IndexedMesh(
        positions=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        face_owner=tuple(owners), face_material=tuple(materials))


def indexed_mesh_from_scene(scene: gltf.GltfScene) -> protection.IndexedMesh:
    """Flatten a read scene into one `IndexedMesh`: owner = node name,
    material = material name, positions widened to float64, and vertices
    at EXACTLY the same position WELDED within each node.

    The weld is not optional. gltfpack writes one vertex stream per
    primitive, so a material seam inside one owner is duplicated in the
    file -- the same source vertex appears in the skin primitive and in
    the cloth primitive -- while the input OBJ shared it. Unwelded, that
    seam reads as two open boundaries and as triangle pairs that touch
    without sharing an index, which is a crack and an intersection that
    are not there. Welding is exact (bit-identical float32) and never
    crosses owners: two owners that merely touch stay two owners, and
    two owners that came back sharing a vertex are the merge the
    protection checks refuse."""
    if not isinstance(scene, gltf.GltfScene):
        raise DccContractError(
            f"indexed_mesh_from_scene takes a GltfScene, not {type(scene).__name__}")
    positions: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    owners: list[str] = []
    materials: list[str] = []
    offset = 0
    by_node: dict[str, list[gltf.GltfPrimitive]] = {}
    for primitive in scene.primitives:
        by_node.setdefault(primitive.node, []).append(primitive)
    for node, primitives in by_node.items():
        stacked = np.vstack([p.positions for p in primitives]).astype(np.float64)
        unique, inverse = np.unique(stacked, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        base = 0
        for primitive in primitives:
            local = inverse[base: base + len(primitive.positions)]
            faces.append(local[primitive.triangles.astype(np.int64)] + offset)
            owners += [node] * len(primitive.triangles)
            materials += [primitive.material] * len(primitive.triangles)
            base += len(primitive.positions)
        positions.append(unique)
        offset += len(unique)
    return protection.IndexedMesh(
        positions=np.vstack(positions) if positions else np.zeros((0, 3)),
        faces=np.vstack(faces) if faces else np.zeros((0, 3), dtype=np.int64),
        face_owner=tuple(owners), face_material=tuple(materials))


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


def _tolerance(name: str, value, *, upper: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or value < 0 \
            or (upper is not None and value > upper):
        raise DccContractError(
            f"{name} must be a finite non-negative number"
            + (f" at most {upper}" if upper is not None else "") + f", not {value!r}")
    return float(value)


@dataclass(frozen=True)
class SimplifyExpectations:
    """What the INPUT was, so the output can be judged against it:
    the request (budget, ratio, error), the input's identity (role and
    sha256), its counts, box, owner shells, (owner, material) pairs and
    face shares, self-intersection count, the pinned protection map
    (as its document) and the tolerances."""

    triangle_budget: int
    ratio: float
    error: float
    input_role: str
    input_sha256: str
    input_triangles: int
    input_vertices: int
    input_bbox: tuple[tuple[float, float, float], tuple[float, float, float]]
    owner_components: dict[str, int]
    owner_materials: tuple[tuple[str, str], ...]
    material_shares: tuple[tuple[str, str, float], ...]
    self_intersections: int
    protection: dict
    locked_tolerance: float = 1e-4
    priority_tolerance: float = 1e-2
    bbox_tolerance: float = 1e-3
    material_share_tolerance: float = protection.DEFAULT_MATERIAL_SHARE_TOLERANCE
    shortfall_slack: float = SHORTFALL_SLACK
    #: The INPUT's scene inventory (gltfcheck.inventory) when the input
    #: is glTF; None for OBJ. Pinned so the verifier compares the output
    #: against what went in, not against a caller's description.
    input_inventory: dict | None = None

    def __post_init__(self) -> None:
        _positive_int("triangle_budget", self.triangle_budget)
        if self.input_inventory is not None and not (
                isinstance(self.input_inventory, dict)
                and self.input_inventory.get("schema") == "af-gltf-inventory/1"):
            raise DccContractError(
                "input_inventory must be a gltfcheck inventory record or None")
        _unit_float("ratio", self.ratio, low_open=True)
        _unit_float("error", self.error, low_open=False)
        if not isinstance(self.input_role, str) or not self.input_role.strip():
            raise DccContractError("input_role must name an exchange role")
        if not isinstance(self.input_sha256, str) or not _HEX64_RE.match(self.input_sha256):
            raise DccContractError(
                f"input_sha256 must be 64 lowercase hex characters, not "
                f"{self.input_sha256!r}")
        _positive_int("input_triangles", self.input_triangles)
        _positive_int("input_vertices", self.input_vertices)
        try:
            low, high = self.input_bbox
        except (TypeError, ValueError):
            raise DccContractError(
                "input_bbox must be ((minx, miny, minz), (maxx, maxy, maxz))") from None
        low = _point3(low, "input_bbox min")
        high = _point3(high, "input_bbox max")
        if any(a > b for a, b in zip(low, high)):
            raise DccContractError(f"input_bbox min {low} exceeds max {high}")
        object.__setattr__(self, "input_bbox", (low, high))
        if not isinstance(self.owner_components, dict) or not self.owner_components:
            raise DccContractError("owner_components must name at least one owner")
        object.__setattr__(self, "owner_materials",
                           tuple((str(o), str(m)) for o, m in self.owner_materials))
        object.__setattr__(self, "material_shares",
                           tuple((str(o), str(m), float(s))
                                 for o, m, s in self.material_shares))
        if isinstance(self.self_intersections, bool) \
                or not isinstance(self.self_intersections, int) \
                or self.self_intersections < 0:
            raise DccContractError("self_intersections must be a non-negative int")
        protection.ProtectionMap.from_document(self.protection)   # refuses junk
        for name in ("locked_tolerance", "priority_tolerance", "bbox_tolerance"):
            _tolerance(name, getattr(self, name))
        _tolerance("material_share_tolerance", self.material_share_tolerance, upper=1.0)
        _tolerance("shortfall_slack", self.shortfall_slack, upper=1.0)

    @property
    def target_triangles(self) -> int:
        return int(math.floor(self.input_triangles * self.ratio))

    def to_document(self) -> dict:
        return {
            "triangle_budget": self.triangle_budget,
            "ratio": self.ratio, "error": self.error,
            "input_role": self.input_role, "input_sha256": self.input_sha256,
            "input_triangles": self.input_triangles,
            "input_vertices": self.input_vertices,
            "input_bbox": [list(self.input_bbox[0]), list(self.input_bbox[1])],
            "owner_components": dict(self.owner_components),
            "owner_materials": [list(p) for p in self.owner_materials],
            "material_shares": [list(p) for p in self.material_shares],
            "self_intersections": self.self_intersections,
            "protection": self.protection,
            "locked_tolerance": self.locked_tolerance,
            "priority_tolerance": self.priority_tolerance,
            "bbox_tolerance": self.bbox_tolerance,
            "material_share_tolerance": self.material_share_tolerance,
            "shortfall_slack": self.shortfall_slack,
            "input_inventory": self.input_inventory,
            "input_inventory_digest": (gltfcheck.inventory_digest(self.input_inventory)
                                       if self.input_inventory else None),
        }

    @classmethod
    def from_document(cls, body) -> "SimplifyExpectations":
        if not isinstance(body, dict):
            raise DccContractError("expectations must be a JSON object")
        try:
            return cls(
                triangle_budget=body["triangle_budget"], ratio=body["ratio"],
                error=body["error"], input_role=body["input_role"],
                input_sha256=body["input_sha256"],
                input_triangles=body["input_triangles"],
                input_vertices=body["input_vertices"],
                input_bbox=(tuple(body["input_bbox"][0]), tuple(body["input_bbox"][1])),
                owner_components=dict(body["owner_components"]),
                owner_materials=tuple(tuple(p) for p in body["owner_materials"]),
                material_shares=tuple(tuple(p) for p in body["material_shares"]),
                self_intersections=body["self_intersections"],
                protection=body["protection"],
                locked_tolerance=body.get("locked_tolerance", 1e-4),
                priority_tolerance=body.get("priority_tolerance", 1e-2),
                bbox_tolerance=body.get("bbox_tolerance", 1e-3),
                material_share_tolerance=body.get(
                    "material_share_tolerance", protection.DEFAULT_MATERIAL_SHARE_TOLERANCE),
                shortfall_slack=body.get("shortfall_slack", SHORTFALL_SLACK),
                input_inventory=body.get("input_inventory"))
        except (KeyError, TypeError, ValueError) as problem:
            raise DccContractError(
                f"not a readable expectations record: "
                f"{type(problem).__name__}: {problem}") from None


def expectations_for_input(mesh: protection.IndexedMesh, *, triangle_budget: int,
                           settings: SimplifySettings, input_role: str,
                           input_sha256: str,
                           frozen_regions: Mapping[str, Iterable[int]],
                           priority_regions: Mapping[str, Iterable[int]],
                           fold_regions: Mapping[str, Iterable[int]] | None = None,
                           fold_min_dihedral_deg: float = protection.DEFAULT_FOLD_MIN_DIHEDRAL_DEG,
                           lock_boundaries: bool = True,
                           locked_tolerance: float = 1e-4,
                           priority_tolerance: float = 1e-2,
                           bbox_tolerance: float = 1e-3,
                           material_share_tolerance: float = protection.DEFAULT_MATERIAL_SHARE_TOLERANCE
                           ) -> SimplifyExpectations:
    """Derive what a return must preserve from the INPUT mesh itself:
    its protection map, owner shells, (owner, material) pairs and face
    shares, bounding box and self-intersection count. Nothing here is
    asserted by a caller but the regions; everything else is measured."""
    if not isinstance(mesh, protection.IndexedMesh):
        raise DccContractError(
            f"expectations_for_input takes an IndexedMesh, not {type(mesh).__name__}")
    if not isinstance(settings, SimplifySettings):
        raise DccContractError(
            f"settings must be a SimplifySettings, not {type(settings).__name__}")
    if mesh.face_count == 0:
        raise DccContractError(
            "the input mesh has no faces; there is nothing to simplify and "
            "nothing to expect")
    built = protection.build_protection(
        mesh, frozen_regions=frozen_regions, priority_regions=priority_regions,
        fold_regions=fold_regions, fold_min_dihedral_deg=fold_min_dihedral_deg,
        lock_boundaries=lock_boundaries)
    counts: dict[tuple[str, str], int] = {}
    for owner, material in zip(mesh.face_owner, mesh.face_material):
        counts[(owner, material)] = counts.get((owner, material), 0) + 1
    low, high = mesh.bbox
    return SimplifyExpectations(
        triangle_budget=_positive_int("triangle_budget", triangle_budget),
        ratio=float(settings.ratio), error=float(settings.error),
        input_role=input_role, input_sha256=input_sha256,
        input_triangles=mesh.face_count, input_vertices=mesh.vertex_count,
        input_bbox=(tuple(float(c) for c in low), tuple(float(c) for c in high)),
        owner_components=protection.components_by_owner(mesh),
        owner_materials=tuple(sorted(counts)),
        material_shares=tuple((o, m, counts[(o, m)] / mesh.face_count)
                              for o, m in sorted(counts)),
        self_intersections=protection.self_intersection_count(mesh),
        protection=built.to_document(),
        locked_tolerance=locked_tolerance, priority_tolerance=priority_tolerance,
        bbox_tolerance=bbox_tolerance,
        material_share_tolerance=material_share_tolerance)


def expectations_for_exchange(exchange: ExchangeRecord, input_role: str, *,
                              triangle_budget: int, settings: SimplifySettings,
                              **regions_and_tolerances) -> SimplifyExpectations:
    """`expectations_for_input` over the exchange's own copy of
    `input_role`, with its recorded digest re-measured from the file."""
    if not isinstance(exchange, ExchangeRecord):
        raise DccContractError(
            f"expectations_for_exchange takes an ExchangeRecord, not "
            f"{type(exchange).__name__}")
    artifact = exchange.artifact(input_role)
    file = exchange.file(input_role)
    digest = sha256_file(file)
    if digest != artifact.sha256:
        raise DccContractError(
            f"exchange artifact {input_role!r} hashes to {digest} and its "
            f"manifest says {artifact.sha256}; the input changed")
    expected = expectations_for_input(
        read_input_indexed(file), triangle_budget=triangle_budget,
        settings=settings, input_role=input_role, input_sha256=digest,
        **regions_and_tolerances)
    inventory = input_inventory(file)
    if inventory is not None:
        expected = dataclasses.replace(expected, input_inventory=inventory)
    return expected


def pin_expectations(plan: inv.InvocationPlan,
                     expected: SimplifyExpectations) -> Path:
    """Write `simplify-expectations.json` beside the settings, mode `x`,
    before the invocation. The budget, ratio, error and input role must
    be the pinned settings', and the input digest the plan's."""
    if not isinstance(plan, inv.InvocationPlan):
        raise DccContractError(
            f"pin_expectations takes an InvocationPlan, not {type(plan).__name__}")
    if not isinstance(expected, SimplifyExpectations):
        raise DccContractError(
            f"expected must be a SimplifyExpectations, not {type(expected).__name__}")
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
    settings = pinned.get("settings", {})
    if settings.get("ratio") != expected.ratio or settings.get("error") != expected.error:
        raise DccContractError(
            f"[settings-disagree] the pinned settings are ratio "
            f"{settings.get('ratio')!r} / error {settings.get('error')!r} and "
            f"the expectations were derived for {expected.ratio!r} / "
            f"{expected.error!r}")
    if pinned.get("input_role") != expected.input_role:
        raise DccContractError(
            f"[input-mismatch] the pinned input_role is {pinned.get('input_role')!r} "
            f"and the expectations were derived from {expected.input_role!r}")
    declared = {row.role: row.sha256 for row in plan.inputs}
    if declared.get(expected.input_role) != expected.input_sha256:
        raise DccContractError(
            f"[input-mismatch] the plan's input {expected.input_role!r} is "
            f"{declared.get(expected.input_role)} and the expectations were "
            f"derived from {expected.input_sha256}")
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
        "expectations": expected.to_document(),
        "pinned_utc": inv.utc_now(),
    }
    return write_json_exclusive(target, document)


def expectations_from_attempt(repo_root, attempt_path) -> SimplifyExpectations:
    """Read the pinned expectations back. Missing is a refusal: an
    attempt nobody pinned an expectation for has nothing to be judged
    against, and the gateway route takes none from a caller."""
    root = Path(repo_root).resolve()
    attempt_root = inv.contained(root, attempt_path, "attempt root")
    attempt = read_attempt(root, attempt_root)
    target = attempt_root / inv.ADAPTER_DIRECTORY / EXPECTATIONS_NAME
    if not target.is_file():
        raise DccContractError(
            f"[expectations-not-pinned] {inv.ADAPTER_DIRECTORY}/"
            f"{EXPECTATIONS_NAME} is missing from attempt "
            f"{attempt.attempt_id!r}; pin_expectations writes it before the "
            f"invocation and the verifier reads it back")
    document = json.loads(_read_text(target))
    if document.get("schema") != EXPECTATIONS_SCHEMA \
            or document.get("attempt_id") != attempt.attempt_id \
            or document.get("exchange_sha256") != attempt.exchange_sha256:
        raise DccContractError(
            f"[expectations-not-pinned] {target} is not this attempt's "
            f"{EXPECTATIONS_SCHEMA} record")
    return SimplifyExpectations.from_document(document.get("expectations"))


def verify_from_attempt(repo_root, attempt_path) -> dict:
    """The caller-free route: expectations from the attempt, never from
    the caller, then the full verifier."""
    expected = expectations_from_attempt(repo_root, attempt_path)
    return verify_meshoptimizer_return(repo_root, attempt_path, expected=expected)


# ------------------------------------------------------------ the walls


def _frame_refusals(mesh: protection.IndexedMesh, expected: SimplifyExpectations
                    ) -> list[str]:
    """The box may shrink or grow by what the error limit allows (a
    fraction of the input's extent) or by `bbox_tolerance`, whichever is
    larger; more is a unit scale, an axis swap or a mirror."""
    out: list[str] = []
    low, high = expected.input_bbox
    diagonal = math.dist(low, high)
    allowed = max(expected.bbox_tolerance, expected.error * diagonal)
    got_low, got_high = mesh.bbox
    for axis, name in enumerate("xyz"):
        for label, got, want in (("min", float(got_low[axis]), low[axis]),
                                 ("max", float(got_high[axis]), high[axis])):
            drift = abs(got - want)
            if drift > allowed:
                out.append(
                    f"[frame-drift] axis {name} {label}: output {got!r} vs "
                    f"input {want!r} (drift {drift:.6g} > allowed {allowed:.6g} = "
                    f"max(bbox_tolerance, error x extent)); a unit scale, an "
                    f"axis swap or a mirror moved the coordinate frame")
    return out


def _input_mesh_for(root: Path, attempt_root: Path, expected: SimplifyExpectations,
                    refusals: list[str]) -> protection.IndexedMesh | None:
    """The plan's own declared input, re-read and re-hashed."""
    try:
        plan = inv.load_plan(root, attempt_root)
    except DccContractError as problem:
        refusals.append(f"[input-mismatch] the attempt's plan cannot be read: {problem}")
        return None
    rows = {row.role: row for row in plan.inputs}
    row = rows.get(expected.input_role)
    if row is None:
        refusals.append(
            f"[input-mismatch] the plan declares inputs {sorted(rows)} and no "
            f"{expected.input_role!r}")
        return None
    file = root / row.path
    digest = sha256_file(file) if file.is_file() else None
    if row.sha256 != expected.input_sha256 or digest != expected.input_sha256:
        refusals.append(
            f"[input-mismatch] the plan's input {expected.input_role!r} is "
            f"{row.sha256} (on disk {digest}) and the expectations were "
            f"derived from {expected.input_sha256}; a return is judged "
            f"against the input it was made from")
        return None
    try:
        return read_input_indexed(file)
    except DccContractError as problem:
        refusals.append(f"[input-mismatch] the plan's input cannot be read: {problem}")
        return None


def verify_meshoptimizer_return(repo_root, attempt_path, *,
                                expected: SimplifyExpectations) -> dict:
    """Judge a sealed gltfpack return, or refuse with every wall.

    `adapter.verify` runs FIRST and its refusals are raised unchanged.
    Everything after that reads the sealed copies under `return/` and
    the plan's own declared input, never the tool's originals in `work/`.
    """
    if not isinstance(expected, SimplifyExpectations):
        raise DccContractError(
            f"expected must be a SimplifyExpectations, not {type(expected).__name__}")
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
    scene_role, report_role, lod_level = SCENE_ROLE, REPORT_ROLE, 0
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
            else:
                scene_role = str(pinned.get("scene_role", SCENE_ROLE))
                report_role = str(pinned.get("report_role", REPORT_ROLE))
                lod_level = int(pinned.get("lod_level", 0) or 0)
                if pinned.get("triangle_budget") != expected.triangle_budget:
                    refusals.append(
                        f"[budget-disagrees] the pinned triangle_budget is "
                        f"{pinned.get('triangle_budget')!r} and the expectation "
                        f"applies {expected.triangle_budget}; the budget the plan "
                        f"was made against is the budget it is judged by")
                settings = pinned.get("settings", {})
                if settings.get("ratio") != expected.ratio \
                        or settings.get("error") != expected.error:
                    refusals.append(
                        f"[settings-disagree] the pinned settings are ratio "
                        f"{settings.get('ratio')!r} / error {settings.get('error')!r} "
                        f"and the expectation was derived for {expected.ratio!r} / "
                        f"{expected.error!r}")
                if pinned.get("input_role") != expected.input_role:
                    refusals.append(
                        f"[input-mismatch] the pinned input_role is "
                        f"{pinned.get('input_role')!r} and the expectation's is "
                        f"{expected.input_role!r}")

    # ---- the report
    report: dict | None = None
    if report_role not in returned:
        refusals.append(
            f"[missing-report] the return carries roles {sorted(returned)} "
            f"and no {report_role!r}; the tool's -r report is a declared output")
    else:
        try:
            report = parse_report(_read_text(returned[report_role]))
        except DccContractError as problem:
            refusals.append(f"[malformed-report] {problem}")

    # ---- the scene
    scene: gltf.GltfScene | None = None
    if scene_role not in returned:
        refusals.append(
            f"[missing-scene] the return carries roles {sorted(returned)} and "
            f"no {scene_role!r}; there is nothing to judge")
    else:
        try:
            scene = gltf.read_gltf(returned[scene_role])
        except gltf.GltfExtensionsRefused as problem:
            refusals.append(f"[extensions-present] {problem}")
        except DccContractError as problem:
            refusals.append(f"[malformed-scene] {problem}")
    if scene is not None and (scene.extensions_used or scene.extensions_required):
        refusals.append(
            f"[extensions-present] the scene declares extensionsUsed "
            f"{list(scene.extensions_used)} / extensionsRequired "
            f"{list(scene.extensions_required)}; the plan ran with -noq and "
            f"a plain float32 glTF declares none")
        scene = None

    output_triangles = 0
    target_shortfall: dict | None = None
    preservation: dict = {}
    error_measure: dict = {}
    output_mesh: protection.IndexedMesh | None = None
    scene_summary: dict = {}
    target = expected.target_triangles
    if scene is not None:
        output_triangles = scene.triangle_count
        output_mesh = indexed_mesh_from_scene(scene)
        low, high = output_mesh.bbox
        scene_summary = {
            "node_names": list(scene.node_names),
            "material_names": list(scene.material_names),
            "primitives": len(scene.primitives),
            "meshes": scene.mesh_count,
            "vertices": scene.vertex_count,
            "triangles": output_triangles,
            "generator": scene.generator,
            "transformed": scene.transformed,
            "bbox_min": [float(c) for c in low] if output_mesh.vertex_count else None,
            "bbox_max": [float(c) for c in high] if output_mesh.vertex_count else None,
        }
        if output_triangles == 0:
            refusals.append(
                f"[empty-output] the scene has {scene.vertex_count} vertices "
                f"and 0 triangles; an empty simplification is a failed one")
        if output_triangles > expected.triangle_budget:
            refusals.append(
                f"[over-budget] the output has {output_triangles} triangles and "
                f"the triangle_budget is {expected.triangle_budget}")
        if report is not None:
            said = report["render"]["triangleCount"]
            if said != output_triangles:
                refusals.append(
                    f"[target-not-reported] the report says triangleCount "
                    f"{said} and the scene has {output_triangles}; the count "
                    f"the tool reached must be the count it reported")
            elif output_triangles > target * (1.0 + expected.shortfall_slack):
                target_shortfall = {
                    "target_triangles": target,
                    "achieved_triangles": output_triangles,
                    "excess_triangles": output_triangles - target,
                    "ratio_requested": expected.ratio,
                    "ratio_achieved": output_triangles / expected.input_triangles,
                    "reported_by_tool": True,
                    "note": ("gltfpack can stop short of the target when the "
                             "error limit or locked borders leave nothing to "
                             "collapse; allowed because the report and the "
                             "scene agree")}
            for key, got in (("nodeCount", len(scene.node_names)),
                             ("materialCount", len(scene.material_names))):
                if report["scene"][key] != got:
                    refusals.append(
                        f"[report-disagrees] the report says {key} "
                        f"{report['scene'][key]} and the scene has {got}; a "
                        f"report that says one thing while the scene says "
                        f"another is a forgery signal")
        if output_mesh.vertex_count:
            refusals += _frame_refusals(output_mesh, expected)

    # ---- the protections, against the plan's own input
    if output_mesh is not None and output_triangles > 0:
        input_mesh = _input_mesh_for(root, attempt_root, expected, refusals)
        if input_mesh is not None:
            built = protection.ProtectionMap.from_document(expected.protection)
            try:
                measured = protection.measure_preservation(
                    built, input_mesh, output_mesh,
                    locked_tolerance=expected.locked_tolerance,
                    priority_tolerance=expected.priority_tolerance,
                    material_share_tolerance=expected.material_share_tolerance)
            except DccContractError as problem:
                refusals.append(f"[input-mismatch] {problem}")
            else:
                refusals += measured.walls
                error_measure = measured.measurements.pop("accumulated_error")
                preservation = _plain(measured.measurements)
                preservation["walls"] = list(measured.walls)
                preservation["protection_counts"] = built.counts()
                if measured.measurements.get("self_intersections", (0, 0))[0] \
                        != expected.self_intersections:
                    refusals.append(
                        f"[input-mismatch] the input measures "
                        f"{measured.measurements['self_intersections'][0]} "
                        f"self-intersections now and the expectations recorded "
                        f"{expected.self_intersections}")

    # ---- the scene inventory: everything a simplifier must NOT change.
    # Compared against the INPUT's inventory pinned at prepare time; an
    # OBJ input carries none of it, and that is recorded, not assumed.
    scene_inventory: dict
    if expected.input_inventory is None:
        scene_inventory = {
            "checked": False,
            "why": "NOT_APPLICABLE: the input is an OBJ, which carries no node "
                   "transforms, skins, morph targets, animations or metadata to "
                   "preserve; owner and material identity are checked through the "
                   "protection map above",
        }
    elif scene_role in returned:
        try:
            after = gltfcheck.inventory(returned[scene_role])
        except DccContractError as problem:
            refusals.append(f"[malformed-scene] {problem}")
            scene_inventory = {"checked": False, "why": str(problem)}
        else:
            walls = gltfcheck.compare(expected.input_inventory, after,
                                      extras_expected_kept=False)
            refusals += walls
            scene_inventory = {
                "checked": True,
                "input_inventory_digest": gltfcheck.inventory_digest(expected.input_inventory),
                "output_inventory_digest": gltfcheck.inventory_digest(after),
                "walls": list(walls),
                "expected_losses": gltfcheck.expected_losses(expected.input_inventory),
                "what_this_proves": (
                    "the output still carries the input's hierarchy, transforms, "
                    "material assignments, attribute families, skins, morph "
                    "targets, animations and copyright within tolerance. It does "
                    "not prove the tool honoured any preventive protection"),
            }
    else:
        scene_inventory = {"checked": False, "why": "no scene to inventory"}

    if refusals:
        raise MeshoptimizerRefused(refusals)

    assert scene is not None and report is not None and pinned is not None
    return {
        "schema": VERIFICATION_SCHEMA,
        "verdict": VERIFIED,
        "capability": CAPABILITY,
        "source_commit": SOURCE_COMMIT,
        "attempt_id": attempt.attempt_id,
        "attempt_path": repo_relative(root, attempt_root),
        "exchange_sha256": attempt.exchange_sha256,
        "generic_verification": {
            "verdict": generic.verdict,
            "outcome": generic.outcome,
            "artifacts_verified": generic.artifacts_verified},
        "settings": dict(pinned.get("settings", {})),
        "scene_role": scene_role,
        "report_role": report_role,
        "lod_level": lod_level,
        "triangle_budget": expected.triangle_budget,
        "input_role": expected.input_role,
        "input_sha256": expected.input_sha256,
        "input_triangles": expected.input_triangles,
        "output_triangles": output_triangles,
        "target_triangles": target,
        "target_shortfall": target_shortfall,
        "report": report,
        "scene": scene_summary,
        "preservation": preservation,
        "scene_inventory": scene_inventory,
        "accumulated_error": dict(error_measure, note=(
            "vertex-to-vertex: nearest INPUT vertex to each output vertex, an "
            "overestimate of surface distance; gltfpack does not expose the "
            "library's result_error")),
        "changes_made": False,
        "what_this_is_not": WHAT_THIS_IS_NOT,
    }


def _plain(value):
    """JSON-plain copies of numpy scalars, tuples and nested dicts."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
