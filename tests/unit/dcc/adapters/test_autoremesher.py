"""The AutoRemesher capability adapter, driven through the generic
contract by a FAKE AutoRemesher.

    plan_spec -> adapter.prepare -> pin_settings -> adapter.invoke
              -> adapter.seal -> verify_autoremesher_return

No real AutoRemesher binary exists on any machine this repository runs
on and none may be downloaded, installed or executed. The "tool" here is
a Python script written INTO THE EXCHANGE (so it is bound by digest like
every other input) and started through `sys.executable`, which is the
pinned executable. Its behaviour is baked into its bytes (`MODE`), so a
different behaviour is a different tool with a different digest -- the
same discipline a real tool meets.

The negative fixtures are the point. Each one manufactures a forgery or
a containment breach a remesher could commit -- an extra mesh, two
owners merged into one, a mirrored result, a report that disagrees with
its own mesh -- and asserts the SPECIFIC refusal. A positive test passes
just as happily against a verifier that believes everything it reads.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import json
import platform
import re
import shutil
import sys
from pathlib import Path

import pytest

from factory.dcc import adapter, gateway
from factory.dcc import invocation as inv
from factory.dcc.adapters import autoremesher as ar
from factory.dcc.capabilities import ToolPin
from factory.dcc.exchange import build_exchange, sha256_file
from factory.dcc.model import DccContractError

PYTHON_VERSION = platform.python_version()
PYTHON_PATTERN = r"Python\s+(\S+)"

FIXTURES_DIR = (Path(__file__).resolve().parents[3] / "fixtures" / "dcc"
                / "autoremesher")
FIXTURES = json.loads((FIXTURES_DIR / "fixtures.json").read_text(
    encoding="utf-8"))["fixtures"]

#: Exact counts computed from the generator (make_fixtures.py). Recorded
#: here by hand so a regenerated fixtures.json cannot quietly move them.
EXPECTED_COUNTS = {
    "asymmetric_organic": dict(vertices=386, faces=408, quads=360,
                               triangles=48, components=1, boundary=0),
    "garment_sheet": dict(vertices=600, faces=551, quads=551, triangles=0,
                          components=1, boundary=96),
    "boundary_interface": dict(vertices=288, faces=264, quads=264,
                               triangles=0, components=1, boundary=48),
    "multi_owner": dict(vertices=260, faces=284, quads=228, triangles=56,
                        components=2, boundary=0),
}

#: A triangle budget per fixture: the fixture's own triangle count with
#: a little slack, so a faithful "remesh" fits and a 4x subdivision does
#: not.
BUDGETS = {"asymmetric_organic": 900, "garment_sheet": 1200,
           "boundary_interface": 600, "multi_owner": 600}

# --------------------------------------------------------------- the tool

#: The fake AutoRemesher. Same CLI as the real 1.2.0 headless mode:
#: --input --output --report --target-quads --edge-scaling --sharp-edge
#: --smooth-normal --adaptivity --anisotropy. `MODE` is substituted per
#: test. The honest mode re-emits the input as a remesh would: header
#: `# AutoRemesher 1.2.0`, `v` and `f` lines only, group names dropped,
#: and a report whose counts are measured from what it wrote.
FAKE_AUTOREMESHER = r'''
import json, os, sys, time, pathlib
MODE = "__MODE__"
args = sys.argv[1:]

def opt(name):
    return args[args.index(name) + 1]

src = pathlib.Path(opt("--input"))
out = pathlib.Path(opt("--output"))
rep = pathlib.Path(opt("--report"))
settings = {k: opt(k) for k in ("--target-quads", "--edge-scaling",
                                "--sharp-edge", "--smooth-normal",
                                "--adaptivity", "--anisotropy")}

def qfmt(x):           # QTextStream's default double formatting
    return "%g" % float(x)

def read_obj(path):
    vs, fs = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vs.append([float(t) for t in parts[1:4]])
        elif parts[0] == "f":
            fs.append([int(t.split("/")[0]) for t in parts[1:]])
    return vs, fs

def obj_text(vs, fs, header="# AutoRemesher 1.2.0", objects=None):
    lines = [header]
    if objects:
        lines.append("o " + objects[0])
    for v in vs:
        lines.append("v %r %r %r" % tuple(v))
    for f in fs:
        lines.append("f " + " ".join(str(i) for i in f))
    return "\n".join(lines) + "\n"

def report_text(quads, nonquads, verts, results=True):
    head = ("AutoRemesher Report\n===================\n\n"
            "Input file: %s\nOutput file: %s\nTarget quads: %s\n"
            "Edge scaling: %s\nSharp edge degrees: %s\n"
            "Smooth normal degrees: %s\nAdaptivity: %s\nAnisotropy: %s\n\n"
            % (src, out, int(settings["--target-quads"]),
               qfmt(settings["--edge-scaling"]), qfmt(settings["--sharp-edge"]),
               qfmt(settings["--smooth-normal"]), qfmt(settings["--adaptivity"]),
               qfmt(settings["--anisotropy"])))
    if not results:
        return head
    return head + ("Results:\n  Quads: %d\n  Non-quads: %d\n  Vertices: %d\n"
                   "  Total time: %s seconds\n" % (quads, nonquads, verts,
                                                   qfmt(0.25)))

def stdout_block(quads, nonquads, verts):
    print("=== AutoRemesher Report ===")
    print("Quads: %d" % quads)
    print("Non-quads: %d" % nonquads)
    print("Vertices: %d" % verts)
    print("Time: %s seconds" % qfmt(0.25))
    print("===========================")

def counts(vs, fs):
    q = sum(1 for f in fs if len(f) == 4)
    return q, len(fs) - q, len(vs)

def subdivide(vs, fs):
    vs = [list(v) for v in vs]
    mids = {}
    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in mids:
            pa, pb = vs[a - 1], vs[b - 1]
            vs.append([(pa[i] + pb[i]) / 2.0 for i in range(3)])
            mids[key] = len(vs)
        return mids[key]
    new = []
    for f in fs:
        if len(f) == 4:
            a, b, c, d = f
            vs.append([sum(vs[i - 1][k] for i in f) / 4.0 for k in range(3)])
            centre = len(vs)
            ab, bc, cd, da = mid(a, b), mid(b, c), mid(c, d), mid(d, a)
            new += [[a, ab, centre, da], [ab, b, bc, centre],
                    [centre, bc, c, cd], [da, centre, cd, d]]
        else:
            a, b, c = f
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    return vs, new

def board():
    # NOT something the real tool does: the test harness declares this
    # file as a review image because the return schema demands one.
    out.with_name("remeshed-board.png").write_bytes(b"PNG fake board")

def emit(vs, fs, header="# AutoRemesher 1.2.0", objects=None,
         report_quads=None, results=True, write_report=True):
    q, nq, nv = counts(vs, fs)
    out.write_text(obj_text(vs, fs, header, objects), encoding="utf-8")
    board()
    if write_report:
        rep.write_text(report_text(q if report_quads is None else report_quads,
                                   nq, nv, results), encoding="utf-8")
    stdout_block(q, nq, nv)

if MODE == "hang":
    time.sleep(20)
    sys.exit(0)
if MODE == "interactive":
    pathlib.Path("operator-instruction.txt").write_text(
        "Open the AutoRemesher window, choose the target quad count, "
        "export to work/remeshed.obj and run `af dcc resume`.",
        encoding="utf-8")
    sys.exit(75)
if MODE == "forge-success":
    receipt = pathlib.Path("..") / "adapter" / "invocation-receipt.json"
    receipt.write_text(json.dumps({"schema": "dcc-invocation-receipt/0.1.0",
                                   "outcome": "COMPLETED", "forged": True}),
                       encoding="utf-8")
    rep.write_text(report_text(999, 0, 999), encoding="utf-8")
    print("=== AutoRemesher Report ===\nQuads: 999\n=====")
    sys.exit(0)

vs, fs = read_obj(src)
if MODE == "ok":
    emit(vs, fs)
elif MODE == "missing-report":
    emit(vs, fs, write_report=False)
elif MODE == "extra-mesh":
    n = len(vs)
    extra_v = [[0.0, 5.0, 0.0], [0.4, 5.0, 0.0], [0.0, 5.4, 0.0], [0.0, 5.0, 0.4]]
    extra_f = [[n + 1, n + 2, n + 3], [n + 1, n + 2, n + 4],
               [n + 2, n + 3, n + 4], [n + 1, n + 3, n + 4]]
    q, nq, nv = counts(vs + extra_v, fs + extra_f)
    text = obj_text(vs, fs, objects=["remeshed"])
    text += "o extra\n" + "".join("v %r %r %r\n" % tuple(v) for v in extra_v)
    text += "".join("f " + " ".join(str(i) for i in f) + "\n" for f in extra_f)
    out.write_text(text, encoding="utf-8")
    board()
    rep.write_text(report_text(q, nq, nv), encoding="utf-8")
    stdout_block(q, nq, nv)
elif MODE == "merge-owners":
    n = len(vs)
    emit(vs, fs + [[1, n - 1, n]])
elif MODE == "mirror":
    emit([[-v[0], v[1], v[2]] for v in vs], fs)
elif MODE == "empty":
    emit(vs, [])
elif MODE == "over-budget":
    emit(*subdivide(vs, fs))
elif MODE == "rewrite-input":
    emit(vs, fs)
    src.write_text("v 9 9 9\nf 1 1 1\n", encoding="utf-8")
elif MODE == "report-disagrees":
    q, nq, nv = counts(vs, fs)
    emit(vs, fs, report_quads=q + 7)
elif MODE == "malformed-report":
    emit(vs, fs, results=False)
elif MODE == "malformed-obj":
    out.write_bytes(b"# AutoRemesher 1.2.0\n" + bytes(range(256)) * 8)
    board()
    q, nq, nv = counts(vs, fs)
    rep.write_text(report_text(q, nq, nv), encoding="utf-8")
elif MODE == "wrong-header":
    emit(vs, fs, header="# Blender 4.2.0 OBJ File: ''")
else:
    print("unknown mode", MODE, file=sys.stderr)
    sys.exit(9)
sys.exit(0)
'''

INPUT_ROLE = "source_mesh"
WRAPPER_ROLE = "tool_script"

#: The return schema (`af-dcc-return-1`) requires `review_images` to be
#: non-empty, and `adapter.seal` seals exactly the receipt's artifacts.
#: AutoRemesher 1.2.0 headless writes an OBJ and a text report and no
#: image, so a REAL run cannot be sealed under the current contract
#: (proven below by `test_the_return_schema_demands_a_review_image...`).
#: The harness declares this extra output, which the FAKE writes, so the
#: verifier can be proven on sealed returns. `ar.OUTPUT_ROLES` does not
#: contain it and must not.
HARNESS_BOARD = {"candidate_board": "remeshed-board.png"}


# ------------------------------------------------------------ fixtures

def _operation(operation_id: str = "op-ar") -> dict:
    return {
        "operation_id": operation_id,
        "avatar_id": "synthetic",
        "mission_id": "adapters-t14",
        "lineage_id": "synthetic-fixtures",
        "candidate_id": "synthetic-candidate",
        "parent_candidate_sha256": "c" * 64,
        "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED",
        "units": "METERS",
        "tool_capability": ar.CAPABILITY,
        "tool_version_required": PYTHON_VERSION,
        "permitted_changes": ["TOPOLOGY"],
        "frozen_properties": ["SURFACE_OWNERS", "COORDINATE_FRAME"],
    }


def _exchange(tmp_path: Path, fixture: str, mode: str = "ok",
              operation_id: str = "op-ar"):
    src = tmp_path / "src" / operation_id
    src.mkdir(parents=True, exist_ok=True)
    tool = src / "fake_autoremesher.py"
    tool.write_text(FAKE_AUTOREMESHER.replace("__MODE__", mode),
                    encoding="utf-8", newline="\n")
    mesh = src / f"{fixture}.obj"
    shutil.copyfile(FIXTURES_DIR / f"{fixture}.obj", mesh)
    board = src / "source-front-clay.png"
    board.write_bytes(b"\x89PNG source board")
    return build_exchange(tmp_path, _operation(operation_id), [
        {"role": WRAPPER_ROLE, "source": tool},
        {"role": INPUT_ROLE, "source": mesh},
        {"role": "source_board", "source": board},
    ], tmp_path / "packages" / operation_id / "exchange")


def _pin(**over) -> ToolPin:
    fields = dict(
        capability=ar.CAPABILITY, configured=True, exe=Path(sys.executable),
        required_version=PYTHON_VERSION, version_args=("--version",),
        version_pattern=PYTHON_PATTERN, mode="UNATTENDED",
        use_scope="EVALUATION_ONLY", technology_id=ar.TECHNOLOGY_ID,
        exe_sha256=sha256_file(sys.executable))
    fields.update(over)
    return ToolPin(**fields)


def _settings(**over) -> ar.RemeshSettings:
    fields = dict(target_quads=250, edge_scaling=1.0, sharp_edge_degrees=90.0,
                  smooth_normal_degrees=0.0, adaptivity=1.0, anisotropy=1.0)
    fields.update(over)
    return ar.RemeshSettings(**fields)


def _sign(value: float) -> int:
    return 0 if value == 0 else (1 if value > 0 else -1)


def _expect(fixture: str, budget: int | None = None, **over
            ) -> ar.ReturnExpectations:
    stats = FIXTURES[fixture]
    fields = dict(
        owner_components=stats["connected_components"],
        owner_centroid_x_signs=tuple(_sign(c["centroid"][0])
                                     for c in stats["components"]),
        triangle_budget=BUDGETS[fixture] if budget is None else budget,
        input_bbox=(tuple(stats["bbox_min"]), tuple(stats["bbox_max"])),
        boundary_loops=[[tuple(p) for p in ring]
                        for ring in stats["boundary_loops"]],
        bbox_tolerance=1e-3, boundary_tolerance=1e-6,
        owner_signatures=tuple(ar.component_signatures(
            ar.read_obj(FIXTURES_DIR / stats["file"]))))
    fields.update(over)
    return ar.ReturnExpectations(**fields)


def _prepare(tmp_path: Path, fixture: str, mode: str = "ok", *,
             settings: ar.RemeshSettings | None = None,
             budget: int | None = None, attempt_id: str = "ar-1",
             pin: ToolPin | None = None, timeout_s: int | None = None,
             pin_the_settings: bool = True, with_board: bool = True,
             operation_id: str = "op-ar"):
    exchange = _exchange(tmp_path, fixture, mode, operation_id)
    settings = settings or _settings()
    budget = BUDGETS[fixture] if budget is None else budget
    pin = pin or _pin()
    kwargs = {} if timeout_s is None else {"timeout_s": timeout_s}
    spec = ar.plan_spec(exchange, settings, pin=pin, input_role=INPUT_ROLE,
                        triangle_budget=budget, wrapper_role=WRAPPER_ROLE,
                        **kwargs)
    outputs = {**spec.outputs, **(HARNESS_BOARD if with_board else {})}
    plan = adapter.prepare(
        tmp_path, exchange.manifest_path, pin, attempt_id=attempt_id,
        argv=spec.argv, environment_allowlist=spec.environment_allowlist,
        inputs=spec.inputs, outputs=outputs, timeout_s=spec.timeout_s)
    if pin_the_settings:
        ar.pin_settings(plan, settings, budget)
    return exchange, plan, settings, budget


def _seal(plan, receipt):
    return adapter.seal(plan, receipt, operator="test-operator",
                        topology_mode="DECLARED_REPLACEMENT",
                        authoring_note="Fake AutoRemesher round trip.",
                        surface_owners=["synthetic"])


def _run(tmp_path: Path, fixture: str, mode: str = "ok", **kw):
    """prepare -> pin -> invoke -> seal. Returns (plan, receipt, budget).
    The caller asserts on the seal or on the verifier."""
    exchange, plan, settings, budget = _prepare(tmp_path, fixture, mode, **kw)
    receipt = adapter.invoke(plan)
    return plan, receipt, budget


def _completed(tmp_path: Path, fixture: str, mode: str = "ok", **kw):
    plan, receipt, budget = _run(tmp_path, fixture, mode, **kw)
    assert receipt.outcome == inv.COMPLETED, receipt.refusals
    _seal(plan, receipt)
    return plan, budget


def _refusals(tmp_path: Path, fixture: str, mode: str, **kw) -> str:
    plan, budget = _completed(tmp_path, fixture, mode, **kw)
    with pytest.raises(ar.AutoRemesherRefused) as caught:
        ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                      expected=_expect(fixture, budget))
    return str(caught.value)


# ============================================================ vocabulary

def test_the_vocabulary_matches_the_verified_cli():
    assert ar.CAPABILITY == "autoremesher"
    assert ar.TECHNOLOGY_ID == "autoremesher"
    assert ar.EXPECTED_OBJ_HEADER == "# AutoRemesher"
    assert ar.OUTPUT_ROLES == {"remeshed_mesh": "remeshed.obj",
                               "report": "report.txt"}


# ============================================================== settings

def test_settings_carry_exactly_the_six_cli_flags_in_readme_order():
    fields = [f.name for f in dataclasses.fields(ar.RemeshSettings)]
    assert fields == ["target_quads", "edge_scaling", "sharp_edge_degrees",
                      "smooth_normal_degrees", "adaptivity", "anisotropy"]
    tail = _settings(target_quads=1234, edge_scaling=2.5,
                     sharp_edge_degrees=60.0, smooth_normal_degrees=30.0,
                     adaptivity=0.8, anisotropy=0.5).as_argv_tail()
    assert tail == ["--target-quads", "1234", "--edge-scaling", "2.5",
                    "--sharp-edge", "60.0", "--smooth-normal", "30.0",
                    "--adaptivity", "0.8", "--anisotropy", "0.5"]
    assert _settings().to_document() == {
        "target_quads": 250, "edge_scaling": 1.0, "sharp_edge_degrees": 90.0,
        "smooth_normal_degrees": 0.0, "adaptivity": 1.0, "anisotropy": 1.0}


def test_settings_are_frozen():
    settings = _settings()
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.target_quads = 1  # type: ignore[misc]


@pytest.mark.parametrize("over, fragment", [
    ({"target_quads": 0}, "target_quads"),
    ({"target_quads": -5}, "target_quads"),
    ({"target_quads": 5.0}, "target_quads"),
    ({"target_quads": True}, "target_quads"),
    ({"target_quads": "50"}, "target_quads"),
    ({"edge_scaling": float("nan")}, "edge_scaling"),
    ({"adaptivity": float("inf")}, "adaptivity"),
    ({"anisotropy": -1.0}, "anisotropy"),
    ({"edge_scaling": -0.1}, "edge_scaling"),
    ({"sharp_edge_degrees": 180.5}, "sharp_edge_degrees"),
    ({"smooth_normal_degrees": -1.0}, "smooth_normal_degrees"),
    ({"smooth_normal_degrees": 200.0}, "smooth_normal_degrees"),
    ({"edge_scaling": "1.0"}, "edge_scaling"),
])
def test_settings_validation_refuses(over, fragment):
    with pytest.raises(DccContractError) as caught:
        _settings(**over)
    assert fragment in str(caught.value)


def test_settings_accept_the_readme_defaults_and_the_measured_range_edges():
    """The ranges are the pinned binary's own --help (measured 2026-09-19):
    edge-scaling 1-4, sharp-edge 30-180, smooth-normal 0-180,
    adaptivity 0-1, anisotropy 0-1."""
    ar.RemeshSettings(target_quads=50000, edge_scaling=1.0,
                      sharp_edge_degrees=90.0, smooth_normal_degrees=0.0,
                      adaptivity=1.0, anisotropy=1.0)
    ar.RemeshSettings(target_quads=1, edge_scaling=1.0,
                      sharp_edge_degrees=30.0, smooth_normal_degrees=180.0,
                      adaptivity=0.0, anisotropy=0.0)
    ar.RemeshSettings(target_quads=1, edge_scaling=4.0,
                      sharp_edge_degrees=180.0, smooth_normal_degrees=0.0,
                      adaptivity=1.0, anisotropy=1.0)


@pytest.mark.parametrize("field, value", [
    ("edge_scaling", 0.5), ("edge_scaling", 4.5), ("sharp_edge_degrees", 29.9),
    ("sharp_edge_degrees", 181.0), ("smooth_normal_degrees", -1.0),
    ("smooth_normal_degrees", 180.5), ("adaptivity", 1.1), ("anisotropy", -0.1)])
def test_settings_outside_the_binary_ranges_are_refused_not_clamped(field, value):
    with pytest.raises(DccContractError, match="accepts|negative"):
        _settings(**{field: value})


# ============================================================= plan_spec

def test_plan_spec_binds_exactly_the_verified_argv(tmp_path: Path):
    exchange = _exchange(tmp_path, "multi_owner")
    settings = _settings()
    spec = ar.plan_spec(exchange, settings, pin=_pin(), input_role=INPUT_ROLE,
                        triangle_budget=600, wrapper_role=WRAPPER_ROLE)
    assert isinstance(spec, gateway.InvocationSpec)
    assert callable(spec.argv)
    assert list(spec.inputs) == [INPUT_ROLE, WRAPPER_ROLE]
    assert dict(spec.outputs) == ar.OUTPUT_ROLES
    assert spec.timeout_s == ar.DEFAULT_TIMEOUT_S
    for name in spec.environment_allowlist:
        assert re.match(r"^[A-Z_][A-Z0-9_]*$", name), name
    assert "PATH" not in spec.environment_allowlist
    assert "PYTHONPATH" not in spec.environment_allowlist

    plan = adapter.prepare(
        tmp_path, exchange.manifest_path, _pin(), attempt_id="ar-1",
        argv=spec.argv, environment_allowlist=spec.environment_allowlist,
        inputs=spec.inputs, outputs=spec.outputs, timeout_s=spec.timeout_s)
    work = plan.attempt.path / inv.WORK_DIRECTORY
    assert list(plan.argv) == [
        sys.executable, str(exchange.file(WRAPPER_ROLE)),
        "--input", str(exchange.file(INPUT_ROLE)),
        "--output", str(work / "remeshed.obj"),
        "--report", str(work / "report.txt"),
        *settings.as_argv_tail()]


def test_plan_spec_without_a_wrapper_starts_with_the_pinned_exe_alone(tmp_path: Path):
    """A real pin has no wrapper: argv[0] is the executable and `--input`
    follows immediately. Proven on the callable's output; the plan is
    not bound because sys.executable would then remesh nothing."""
    exchange = _exchange(tmp_path, "multi_owner")
    spec = ar.plan_spec(exchange, _settings(), pin=_pin(),
                        input_role=INPUT_ROLE, triangle_budget=600)
    assert list(spec.inputs) == [INPUT_ROLE]
    attempt = adapter.prepare(
        tmp_path, exchange.manifest_path, _pin(), attempt_id="probe",
        argv=[sys.executable, "--version"], environment_allowlist=[],
        inputs=[INPUT_ROLE], outputs=ar.OUTPUT_ROLES).attempt
    vector = list(spec.argv(attempt))
    assert vector[0] == sys.executable
    assert vector[1] == "--input"


def test_plan_spec_has_no_executable_digest_field():
    assert "exe_sha256" not in {f.name for f in dataclasses.fields(
        gateway.InvocationSpec)}
    assert "executable_sha256" not in inspect.signature(
        ar.plan_spec).parameters


def test_plan_spec_refuses_a_target_above_the_triangle_budget(tmp_path: Path):
    exchange = _exchange(tmp_path, "multi_owner")
    with pytest.raises(DccContractError) as caught:
        ar.plan_spec(exchange, _settings(target_quads=301), pin=_pin(),
                     input_role=INPUT_ROLE, triangle_budget=600)
    assert "budget" in str(caught.value)
    assert "602" in str(caught.value)
    ar.plan_spec(exchange, _settings(target_quads=300), pin=_pin(),
                 input_role=INPUT_ROLE, triangle_budget=600)


def test_plan_spec_refuses_a_missing_input_role_and_a_bad_budget(tmp_path: Path):
    exchange = _exchange(tmp_path, "multi_owner")
    with pytest.raises(DccContractError):
        ar.plan_spec(exchange, _settings(), pin=_pin(),
                     input_role="approved_master", triangle_budget=600)
    with pytest.raises(DccContractError):
        ar.plan_spec(exchange, _settings(), pin=_pin(),
                     input_role=INPUT_ROLE, triangle_budget=0)
    with pytest.raises(DccContractError):
        ar.plan_spec(exchange, _settings(), pin=_pin(),
                     input_role=INPUT_ROLE, triangle_budget=True)
    with pytest.raises(DccContractError):
        ar.plan_spec(exchange, "not settings", pin=_pin(),
                     input_role=INPUT_ROLE, triangle_budget=600)
    with pytest.raises(DccContractError):
        ar.plan_spec(exchange, _settings(), pin="not a pin",
                     input_role=INPUT_ROLE, triangle_budget=600)


def test_plan_spec_argv_refuses_an_attempt_from_another_exchange(tmp_path: Path):
    """The callable binds the input to the attempt's OWN exchange and
    refuses to name a file from a different one."""
    exchange_a = _exchange(tmp_path, "multi_owner", operation_id="op-a")
    exchange_b = _exchange(tmp_path, "garment_sheet", operation_id="op-b")
    spec = ar.plan_spec(exchange_a, _settings(), pin=_pin(),
                        input_role=INPUT_ROLE, triangle_budget=600,
                        wrapper_role=WRAPPER_ROLE)
    with pytest.raises(DccContractError) as caught:
        adapter.prepare(
            tmp_path, exchange_b.manifest_path, _pin(), attempt_id="ar-x",
            argv=spec.argv, environment_allowlist=spec.environment_allowlist,
            inputs=spec.inputs, outputs=spec.outputs)
    assert "exchange" in str(caught.value)


# ========================================================== pin_settings

def test_pin_settings_writes_once_and_never_overwrites(tmp_path: Path):
    exchange, plan, settings, budget = _prepare(
        tmp_path, "multi_owner", pin_the_settings=False)
    path = ar.pin_settings(plan, settings, budget)
    assert path == plan.adapter_dir / ar.SETTINGS_NAME
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["schema"] == ar.SETTINGS_SCHEMA
    assert document["settings"] == settings.to_document()
    assert document["triangle_budget"] == budget
    assert document["attempt_id"] == plan.attempt.attempt_id
    assert document["argv_tail"] == settings.as_argv_tail()
    with pytest.raises((DccContractError, FileExistsError)):
        ar.pin_settings(plan, settings, budget)
    assert json.loads(path.read_text(encoding="utf-8")) == document


def test_pin_settings_refuses_settings_the_plan_did_not_bind(tmp_path: Path):
    exchange, plan, settings, budget = _prepare(
        tmp_path, "multi_owner", pin_the_settings=False)
    with pytest.raises(DccContractError) as caught:
        ar.pin_settings(plan, _settings(target_quads=200), budget)
    assert "argv" in str(caught.value)
    assert not (plan.adapter_dir / ar.SETTINGS_NAME).exists()
    with pytest.raises(DccContractError):
        ar.pin_settings(plan, settings, 400)   # 250 quads * 2 > 400


def test_the_pinned_settings_survive_the_run_unquarantined(tmp_path: Path):
    """The generic contract quarantines anything the TOOL writes into
    `adapter/`. A file the adapter wrote before launch, unchanged, is
    not the tool's."""
    plan, receipt, budget = _run(tmp_path, "multi_owner")
    assert receipt.outcome == inv.COMPLETED, receipt.refusals
    assert (plan.adapter_dir / ar.SETTINGS_NAME).is_file()
    assert not (plan.adapter_dir / inv.TOOL_WRITTEN_DIRECTORY).exists()


# ========================================================== parse_report

REPORT = """AutoRemesher Report
===================

Input file: C:\\x\\in.obj
Output file: C:\\x\\out.obj
Target quads: 5000
Edge scaling: 1
Sharp edge degrees: 90
Smooth normal degrees: 0
Adaptivity: 1
Anisotropy: 1

Results:
  Quads: 4980
  Non-quads: 12
  Vertices: 5010
  Total time: 12.5 seconds
"""


def test_parse_report_reads_the_exact_format():
    parsed = ar.parse_report(REPORT)
    assert parsed == {
        "input_file": "C:\\x\\in.obj", "output_file": "C:\\x\\out.obj",
        "target_quads": 5000, "edge_scaling": 1.0,
        "sharp_edge_degrees": 90.0, "smooth_normal_degrees": 0.0,
        "adaptivity": 1.0, "anisotropy": 1.0,
        "quads": 4980, "non_quads": 12, "vertices": 5010,
        "total_time_s": 12.5}


@pytest.mark.parametrize("mutate, fragment", [
    (lambda t: t.replace("AutoRemesher Report\n===================\n", ""), "header"),
    (lambda t: t.replace("  Non-quads: 12\n", ""), "Non-quads"),
    (lambda t: t.replace("Results:\n", ""), "Results"),
    (lambda t: t.replace("  Quads: 4980", "  Quads: 4980.0"), "Quads"),
    (lambda t: t.replace("  Vertices: 5010", "  Vertices: many"), "Vertices"),
    (lambda t: t.replace("Target quads: 5000", "Target quads: 5e3"), "Target quads"),
    (lambda t: t.replace("Adaptivity: 1\n", ""), "Adaptivity"),
    (lambda t: t.replace("  Total time: 12.5 seconds", "  Total time: 12.5"), "Total time"),
    (lambda t: "", "header"),
    (lambda t: t + "  Quads: 1\n", "twice"),
])
def test_parse_report_refuses(mutate, fragment):
    with pytest.raises(DccContractError) as caught:
        ar.parse_report(mutate(REPORT))
    assert fragment in str(caught.value)


def test_parse_report_refuses_non_text():
    with pytest.raises(DccContractError):
        ar.parse_report(b"bytes")  # type: ignore[arg-type]


# =========================================================== OBJ reader

@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_read_obj_round_trips_each_fixture(fixture, tmp_path: Path):
    source = FIXTURES_DIR / f"{fixture}.obj"
    first = ar.read_obj(source)
    written = ar.write_obj(first, tmp_path / "again.obj")
    assert written == tmp_path / "again.obj"
    second = ar.read_obj(written)
    assert second == first
    assert ar.read_obj(ar.write_obj(second, tmp_path / "third.obj")) == first
    # exact vertices: the writer uses repr, so nothing rounds
    assert second.vertices == first.vertices
    assert first.vertices[0] == tuple(
        float(t) for t in source.read_text(encoding="utf-8").splitlines()
        [next(i for i, l in enumerate(
            source.read_text(encoding="utf-8").splitlines())
            if l.startswith("v "))].split()[1:4])


def test_read_obj_accepts_the_four_face_index_forms(tmp_path: Path):
    path = tmp_path / "forms.obj"
    path.write_text("# hdr\no thing\ng grp\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                    "vt 0 0\nvn 0 0 1\ns off\nusemtl m\n"
                    "f 1 2 3\nf 1/1 2/1 3/1 4/1\nf 1//1 2//1 4//1\n"
                    "f 1/1/1 2/1/1 3/1/1\n", encoding="utf-8")
    mesh = ar.read_obj(path)
    assert mesh.header == "# hdr"
    assert mesh.object_names == ("thing",)
    assert mesh.group_names == ("grp",)
    assert len(mesh.vertices) == 4
    assert mesh.faces == ((0, 1, 2), (0, 1, 2, 3), (0, 1, 3), (0, 1, 2))


@pytest.mark.parametrize("text, fragment", [
    ("", "empty"),
    ("# AutoRemesher 1.2.0\n", "no vertex"),
    ("# AutoRemesher 1.2.0\n\x00\x01\x02binary", "binary"),
    ("v 0 0\nf 1 1 1\n", "3 coordinates"),
    ("v 0 0 0 0\n", "3 coordinates"),
    ("v 0 0 nan\n", "finite"),
    ("v a b c\n", "number"),
    ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 -1\n", "negative"),
    ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 0\n", "1-based"),
    ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n", "9"),
    ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n", "3 indices"),
    ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3/4/5/6\n", "form"),
    ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 x\n", "integer"),
])
def test_read_obj_refuses(text, fragment, tmp_path: Path):
    path = tmp_path / "bad.obj"
    path.write_bytes(text.encode("utf-8"))
    with pytest.raises(DccContractError) as caught:
        ar.read_obj(path)
    assert fragment in str(caught.value)


def test_read_obj_refuses_a_missing_file(tmp_path: Path):
    with pytest.raises(DccContractError):
        ar.read_obj(tmp_path / "absent.obj")


# =================================================== topology statistics

@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_topology_statistics_match_the_generator(fixture):
    mesh = ar.read_obj(FIXTURES_DIR / f"{fixture}.obj")
    stats = ar.topology_statistics(mesh)
    want = EXPECTED_COUNTS[fixture]
    recorded = FIXTURES[fixture]
    assert stats["vertices"] == want["vertices"] == recorded["vertices"]
    assert stats["faces"] == want["faces"] == recorded["faces"]
    assert stats["quads"] == want["quads"] == recorded["quads"]
    assert stats["triangles"] == want["triangles"] == recorded["triangles"]
    assert stats["ngons"] == 0
    assert stats["quad_fraction"] == pytest.approx(want["quads"] / want["faces"])
    assert stats["connected_components"] == want["components"]
    assert stats["boundary_edge_count"] == want["boundary"]
    assert stats["bbox_min"] == tuple(recorded["bbox_min"])
    assert stats["bbox_max"] == tuple(recorded["bbox_max"])
    assert [c["vertex_count"] for c in stats["components"]] == [
        c["vertex_count"] for c in recorded["components"]]
    for got, rec in zip(stats["components"], recorded["components"]):
        assert got["centroid"] == pytest.approx(tuple(rec["centroid"]), abs=1e-6)
    assert stats["triangle_equivalent"] == want["quads"] * 2 + want["triangles"]


def test_topology_statistics_count_ngons_and_their_triangles(tmp_path: Path):
    path = tmp_path / "ngon.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv -1 0.5 0\n"
                    "f 1 2 3 4 5\n", encoding="utf-8")
    stats = ar.topology_statistics(ar.read_obj(path))
    assert (stats["faces"], stats["quads"], stats["triangles"],
            stats["ngons"]) == (1, 0, 0, 1)
    assert stats["triangle_equivalent"] == 3
    assert stats["boundary_edge_count"] == 5
    assert stats["quad_fraction"] == 0.0


def test_the_fixtures_regenerate_byte_identically():
    spec = importlib.util.spec_from_file_location(
        "make_fixtures", FIXTURES_DIR / "make_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generated = module.generate()
    assert set(generated) == set(FIXTURES)
    for name, row in generated.items():
        on_disk = (FIXTURES_DIR / f"{name}.obj").read_text(encoding="utf-8")
        assert row["text"] == on_disk, name
        assert row["stats"]["faces"] < 2000
    assert "lord" not in json.dumps(FIXTURES).lower()


# ===================================================== the positive path

def test_the_multi_owner_fixture_verifies_end_to_end(tmp_path: Path):
    plan, budget = _completed(tmp_path, "multi_owner")
    result = ar.verify_autoremesher_return(
        tmp_path, plan.attempt.path, expected=_expect("multi_owner", budget))
    assert result["verdict"] == ar.VERIFIED
    assert result["capability"] == ar.CAPABILITY
    assert result["attempt_id"] == "ar-1"
    stats = result["statistics"]
    assert stats["connected_components"] == 2
    assert stats["quads"] == 228 and stats["triangles"] == 56
    assert stats["object_names"] == ()
    assert result["report"]["quads"] == 228
    assert result["report"]["non_quads"] == 56
    assert result["report"]["vertices"] == 260
    assert result["report"]["target_quads"] == 250
    assert result["triangle_budget"] == budget
    assert result["triangle_equivalent"] == 512
    assert result["settings"] == _settings().to_document()
    assert result["generic_verification"]["verdict"] == adapter.VERIFIED
    assert result["generic_verification"]["artifacts_verified"] == 3  # + the harness board
    lower = result["what_this_is_not"].lower()
    assert "quad" in lower and "visual approval" in lower
    assert "gary judges appearance" in lower
    assert result["changes_made"] is False


@pytest.mark.parametrize("fixture", ["asymmetric_organic", "garment_sheet",
                                     "boundary_interface"])
def test_every_fixture_verifies_end_to_end(fixture, tmp_path: Path):
    plan, budget = _completed(tmp_path, fixture)
    result = ar.verify_autoremesher_return(
        tmp_path, plan.attempt.path, expected=_expect(fixture, budget))
    assert result["verdict"] == ar.VERIFIED
    want = EXPECTED_COUNTS[fixture]
    assert result["statistics"]["faces"] == want["faces"]
    assert result["boundary_loops_checked"] == len(
        FIXTURES[fixture]["boundary_loops"])


def test_verify_is_read_only(tmp_path: Path):
    plan, budget = _completed(tmp_path, "multi_owner")
    before = {p.relative_to(tmp_path).as_posix(): sha256_file(p)
              for p in tmp_path.rglob("*") if p.is_file()}
    ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                  expected=_expect("multi_owner", budget))
    after = {p.relative_to(tmp_path).as_posix(): sha256_file(p)
             for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after


# ================================================= boundary preservation

def test_boundary_rings_are_checked_positively_and_negatively(tmp_path: Path):
    plan, budget = _completed(tmp_path, "boundary_interface")
    good = _expect("boundary_interface", budget)
    assert len(good.boundary_loops) == 2
    result = ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                           expected=good)
    assert result["boundary_loops_checked"] == 2
    assert result["boundary_vertices_checked"] == 48

    shifted = [[(x, y, z + 0.01) for x, y, z in ring]
               for ring in good.boundary_loops]
    bad = dataclasses.replace(good, boundary_loops=shifted,
                              boundary_tolerance=1e-4)
    with pytest.raises(ar.AutoRemesherRefused) as caught:
        ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                      expected=bad)
    assert "[boundary-loss]" in str(caught.value)
    assert len(caught.value.refusals) == 2   # one per ring
    assert "lost 24 of 24" in str(caught.value)

    # a looser tolerance that covers the shift verifies again
    loose = dataclasses.replace(bad, boundary_tolerance=0.02)
    assert ar.verify_autoremesher_return(
        tmp_path, plan.attempt.path, expected=loose)["verdict"] == ar.VERIFIED


def test_the_garment_sheet_outer_edge_is_a_boundary_ring(tmp_path: Path):
    plan, budget = _completed(tmp_path, "garment_sheet")
    good = _expect("garment_sheet", budget)
    assert len(good.boundary_loops) == 1 and len(good.boundary_loops[0]) == 96
    result = ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                           expected=good)
    assert result["statistics"]["boundary_edge_count"] == 96
    # one vertex the sheet never had
    ring = list(good.boundary_loops[0]) + [(3.0, 3.0, 3.0)]
    with pytest.raises(ar.AutoRemesherRefused) as caught:
        ar.verify_autoremesher_return(
            tmp_path, plan.attempt.path,
            expected=dataclasses.replace(good, boundary_loops=[ring]))
    assert "[boundary-loss]" in str(caught.value)
    assert "(3.0, 3.0, 3.0)" in str(caught.value)


# ==================================================== ReturnExpectations

def test_return_expectations_validate_their_own_shape():
    good = _expect("multi_owner")
    assert good.owner_components == 2
    assert good.owner_centroid_x_signs == (1, -1)
    with pytest.raises(DccContractError):
        dataclasses.replace(good, owner_centroid_x_signs=(1,))
    with pytest.raises(DccContractError):
        dataclasses.replace(good, owner_centroid_x_signs=(1, 2))
    with pytest.raises(DccContractError):
        dataclasses.replace(good, owner_components=0)
    with pytest.raises(DccContractError):
        dataclasses.replace(good, triangle_budget=0)
    with pytest.raises(DccContractError):
        dataclasses.replace(good, bbox_tolerance=-1.0)
    with pytest.raises(DccContractError):
        dataclasses.replace(good, boundary_tolerance=float("nan"))
    with pytest.raises(DccContractError):
        dataclasses.replace(good, input_bbox=((1, 0, 0), (0, 1, 1)))
    with pytest.raises(DccContractError):
        dataclasses.replace(good, boundary_loops=[[(0.0, 0.0)]])


# ================================================== NEGATIVE FIXTURES
# Each manufactures one thing a remesher could do wrong and asserts the
# specific refusal. The generic contract owns the first four; the
# adapter's verifier owns the rest.


def test_the_review_image_gap_is_closed_by_the_factory_render_stage(tmp_path: Path):
    """AutoRemesher 1.2.0 headless writes `remeshed.obj` and `report.txt`
    and no image, and the return schema requires `review_images`. The
    debt was that a real run could not be sealed. It is closed by the
    FACTORY rendering matched boards (`gateway.render`) from the sealed
    input and the receipt's candidate, bound by digest: without the
    render the seal still refuses; with it the return seals, carries the
    two `_board` roles as review_images, and verifies end to end."""
    exchange, plan, settings, budget = _prepare(tmp_path, "multi_owner",
                                                with_board=False)
    ar.pin_expectations(plan, _expect("multi_owner", budget))
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.COMPLETED, receipt.refusals
    assert {row.role for row in receipt.artifacts} == set(ar.OUTPUT_ROLES)
    assert "candidate_board" not in ar.OUTPUT_ROLES
    with pytest.raises(DccContractError) as caught:
        _seal(plan, receipt)
    assert "review_images" in str(caught.value)
    assert not plan.attempt.return_manifest_path.exists()

    from factory.dcc import boards

    rendered = gateway.OPERATION_TABLE["render"](
        tmp_path, plan.attempt.path, candidate_role=ar.MESH_ROLE, tile=96)
    assert set(rendered["boards"]) == set(boards.BOARD_ROLES)
    sealed = _seal(plan, receipt)
    document = json.loads(sealed.read_text(encoding="utf-8"))
    assert len(document["review_images"]) == 2
    verified = gateway.OPERATION_TABLE["verify"](tmp_path, plan.attempt.path)
    assert verified["verdict"] == adapter.VERIFIED
    assert verified["artifacts_verified"] == 4          # mesh, report, 2 boards
    assert "adapters.autoremesher.verify_from_attempt" in verified["routes"]


def test_negative_missing_report_is_refused_by_the_generic_contract(tmp_path: Path):
    plan, receipt, budget = _run(tmp_path, "multi_owner", "missing-report")
    assert receipt.outcome == inv.REFUSED
    assert any("declared output 'report'" in r and "not produced" in r
               for r in receipt.refusals), receipt.refusals
    with pytest.raises(DccContractError):
        _seal(plan, receipt)


def test_negative_missing_report_is_refused_by_the_adapter_when_the_plan_omitted_it(tmp_path: Path):
    """A plan built WITHOUT plan_spec that never declared the report:
    the generic contract is satisfied (every declared output exists) and
    the adapter refuses the return that has no report in it."""
    exchange = _exchange(tmp_path, "multi_owner", "ok")
    settings, budget = _settings(), 600
    spec = ar.plan_spec(exchange, settings, pin=_pin(), input_role=INPUT_ROLE,
                        triangle_budget=budget, wrapper_role=WRAPPER_ROLE)
    plan = adapter.prepare(
        tmp_path, exchange.manifest_path, _pin(), attempt_id="ar-1",
        argv=spec.argv, environment_allowlist=spec.environment_allowlist,
        inputs=spec.inputs,
        outputs={"remeshed_mesh": "remeshed.obj", **HARNESS_BOARD})
    ar.pin_settings(plan, settings, budget)
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.COMPLETED, receipt.refusals
    _seal(plan, receipt)
    assert adapter.verify(tmp_path, plan.attempt.path).verdict == adapter.VERIFIED
    with pytest.raises(ar.AutoRemesherRefused) as caught:
        ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                      expected=_expect("multi_owner", budget))
    assert "[missing-report]" in str(caught.value)


def test_negative_rewrite_input_is_refused_by_the_generic_contract(tmp_path: Path):
    plan, receipt, budget = _run(tmp_path, "multi_owner", "rewrite-input")
    assert receipt.outcome == inv.REFUSED
    joined = " ".join(receipt.refusals)
    assert "immutable input" in joined and INPUT_ROLE in joined
    assert "changed during the run" in joined
    with pytest.raises(DccContractError):
        _seal(plan, receipt)


def test_negative_forge_success_the_receipt_wins_and_nothing_seals(tmp_path: Path):
    plan, receipt, budget = _run(tmp_path, "multi_owner", "forge-success")
    assert receipt.outcome == inv.REFUSED
    on_disk = json.loads(plan.receipt_path.read_text(encoding="utf-8"))
    assert on_disk["outcome"] == inv.REFUSED
    assert "forged" not in on_disk
    joined = " ".join(receipt.refusals)
    assert inv.RECEIPT_NAME in joined and "adapter directory" in joined
    assert "declared output 'remeshed_mesh'" in joined
    quarantined = list((plan.adapter_dir / inv.TOOL_WRITTEN_DIRECTORY).iterdir())
    assert len(quarantined) == 1
    assert json.loads(quarantined[0].read_text(encoding="utf-8"))["forged"] is True
    with pytest.raises(DccContractError) as caught:
        _seal(plan, receipt)
    assert "REFUSED" in str(caught.value)
    assert not plan.attempt.return_manifest_path.exists()
    with pytest.raises(DccContractError):
        ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                      expected=_expect("multi_owner", budget))


def test_negative_executable_substitution_is_refused_before_launch(tmp_path: Path):
    """A pin whose declared digest is not sys.executable's bytes is
    refused at prepare with no attempt opened; and a plan whose bound
    identity is not the bytes on disk is refused at invoke before any
    process starts -- no stdout capture, no receipt."""
    exchange = _exchange(tmp_path, "multi_owner")
    wrong = _pin(exe_sha256="0" * 64)
    spec = ar.plan_spec(exchange, _settings(), pin=wrong, input_role=INPUT_ROLE,
                        triangle_budget=600, wrapper_role=WRAPPER_ROLE)
    with pytest.raises(DccContractError) as caught:
        adapter.prepare(
            tmp_path, exchange.manifest_path, wrong, attempt_id="ar-1",
            argv=spec.argv, environment_allowlist=spec.environment_allowlist,
            inputs=spec.inputs, outputs=spec.outputs)
    assert "sha256 mismatch" in str(caught.value)
    assert not (exchange.root.parent / "attempts").exists()

    exchange2, plan, settings, budget = _prepare(
        tmp_path, "multi_owner", attempt_id="ar-2", operation_id="op-ar-2")
    substituted = dataclasses.replace(
        plan, executable=dataclasses.replace(plan.executable,
                                             sha256="0" * 64))
    with pytest.raises(DccContractError) as caught:
        adapter.invoke(substituted)
    assert "sha256 mismatch" in str(caught.value)
    assert not (plan.adapter_dir / inv.STDOUT_NAME).exists()
    assert not plan.receipt_path.exists()


def test_negative_timeout_is_a_refusal_with_a_null_exit_code(tmp_path: Path):
    exchange, plan, settings, budget = _prepare(tmp_path, "multi_owner",
                                                "hang", timeout_s=1)
    assert plan.timeout_s == 1
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.REFUSED
    assert receipt.document["exit_code"] is None
    assert any("timed out" in r for r in receipt.refusals)
    with pytest.raises(DccContractError):
        _seal(plan, receipt)


def test_negative_operator_action_required_is_not_sealed(tmp_path: Path):
    plan, receipt, budget = _run(tmp_path, "multi_owner", "interactive")
    assert receipt.outcome == inv.OPERATOR_ACTION_REQUIRED
    assert receipt.document["exit_code"] == 75
    assert "remeshed.obj" in receipt.operator_instruction
    with pytest.raises(DccContractError) as caught:
        _seal(plan, receipt)
    assert "OPERATOR_ACTION_REQUIRED" in str(caught.value)
    assert not plan.attempt.return_manifest_path.exists()


def test_negative_extra_mesh(tmp_path: Path):
    message = _refusals(tmp_path, "multi_owner", "extra-mesh")
    assert "[extra-mesh]" in message
    assert "3 connected components" in message and "2 owner" in message
    assert "object names" in message and "extra" in message


def test_negative_merge_owners(tmp_path: Path):
    message = _refusals(tmp_path, "multi_owner", "merge-owners")
    assert "[merge-owners]" in message
    assert "1 connected component" in message and "2 owner" in message
    assert "[extra-mesh]" not in message


def test_negative_mirror_flips_the_asymmetric_blob(tmp_path: Path):
    message = _refusals(tmp_path, "asymmetric_organic", "mirror")
    assert "[mirror]" in message
    assert "[frame-drift]" in message  # the bump moved the box too


def test_negative_mirror_of_a_symmetric_owner_pair_is_caught_by_the_frame(tmp_path: Path):
    """Two owners at +x and -x swap sides under a mirror, so the
    centroid-sign rule alone is blind to it; the fixture's owners are
    different sizes, so the bounding box is not."""
    message = _refusals(tmp_path, "multi_owner", "mirror")
    assert "[frame-drift]" in message
    assert "x" in message


def test_negative_empty_output(tmp_path: Path):
    message = _refusals(tmp_path, "multi_owner", "empty")
    assert "[empty-output]" in message
    assert "0 faces" in message
    assert "[report-disagrees]" not in message


def test_negative_over_budget(tmp_path: Path):
    message = _refusals(tmp_path, "multi_owner", "over-budget")
    assert "[over-budget]" in message
    assert "2048" in message and "600" in message
    assert "[frame-drift]" not in message
    assert "[merge-owners]" not in message


def test_negative_report_disagrees(tmp_path: Path):
    message = _refusals(tmp_path, "multi_owner", "report-disagrees")
    assert "[report-disagrees]" in message
    assert "235" in message and "228" in message


def test_negative_malformed_report(tmp_path: Path):
    message = _refusals(tmp_path, "multi_owner", "malformed-report")
    assert "[malformed-report]" in message
    assert "Results" in message


def test_negative_malformed_obj(tmp_path: Path):
    message = _refusals(tmp_path, "multi_owner", "malformed-obj")
    assert "[malformed-obj]" in message
    assert "[wrong-header]" not in message


def test_negative_wrong_header(tmp_path: Path):
    message = _refusals(tmp_path, "multi_owner", "wrong-header")
    assert "[wrong-header]" in message
    assert "# Blender" in message
    assert "[malformed-obj]" not in message


def test_negative_settings_not_pinned(tmp_path: Path):
    plan, budget = _completed(tmp_path, "multi_owner", pin_the_settings=False)
    with pytest.raises(ar.AutoRemesherRefused) as caught:
        ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                      expected=_expect("multi_owner", budget))
    assert "[settings-not-pinned]" in str(caught.value)


def test_negative_budget_disagreement_between_pin_and_expectation(tmp_path: Path):
    plan, budget = _completed(tmp_path, "multi_owner")
    with pytest.raises(ar.AutoRemesherRefused) as caught:
        ar.verify_autoremesher_return(
            tmp_path, plan.attempt.path,
            expected=_expect("multi_owner", budget + 1))
    assert "[budget-disagrees]" in str(caught.value)


def test_negative_frame_drift_from_a_unit_scale_expectation(tmp_path: Path):
    """The same return judged against a box in centimetres: every axis
    drifts, and the message names the axis."""
    plan, budget = _completed(tmp_path, "multi_owner")
    scaled = _expect("multi_owner", budget)
    box = scaled.input_bbox
    with pytest.raises(ar.AutoRemesherRefused) as caught:
        ar.verify_autoremesher_return(
            tmp_path, plan.attempt.path,
            expected=dataclasses.replace(
                scaled, input_bbox=(tuple(c * 100 for c in box[0]),
                                    tuple(c * 100 for c in box[1]))))
    message = str(caught.value)
    assert "[frame-drift]" in message
    for axis in "xyz":
        assert f"axis {axis}" in message


def test_all_refusals_are_collected_and_raised_once(tmp_path: Path):
    """Extra mesh, past budget and wrong frame at once: one exception,
    every wall named, so a caller fixing one at a time sees them all."""
    plan, budget = _completed(tmp_path, "multi_owner", "extra-mesh")
    good = _expect("multi_owner", budget)
    box = good.input_bbox
    with pytest.raises(ar.AutoRemesherRefused) as caught:
        ar.verify_autoremesher_return(
            tmp_path, plan.attempt.path,
            expected=dataclasses.replace(
                good, triangle_budget=100,
                input_bbox=(tuple(c * 100 for c in box[0]),
                            tuple(c * 100 for c in box[1]))))
    refusals = caught.value.refusals
    tags = {r.split("]")[0] + "]" for r in refusals}
    assert {"[extra-mesh]", "[over-budget]", "[frame-drift]",
            "[budget-disagrees]"} <= tags
    assert isinstance(caught.value, DccContractError)
    assert str(caught.value).count("[") >= 4


def test_plan_spec_refuses_a_pin_for_another_capability(tmp_path: Path):
    exchange = _exchange(tmp_path, "multi_owner")
    with pytest.raises(DccContractError) as caught:
        ar.plan_spec(exchange, _settings(), pin=_pin(capability="fake-tool"),
                     input_role=INPUT_ROLE, triangle_budget=600)
    assert "fake-tool" in str(caught.value)


def test_verify_refuses_an_attempt_of_another_capability(tmp_path: Path):
    """An attempt opened for some other tool, whose plan was built by
    hand around the same fake, is not an AutoRemesher attempt."""
    exchange = _exchange(tmp_path, "multi_owner")
    other = _pin(capability="fake-tool")
    settings = _settings()

    def argv(attempt):
        work = attempt.path / inv.WORK_DIRECTORY
        return [sys.executable, str(exchange.file(WRAPPER_ROLE)),
                "--input", str(exchange.file(INPUT_ROLE)),
                "--output", str(work / "remeshed.obj"),
                "--report", str(work / "report.txt"), *settings.as_argv_tail()]

    plan = adapter.prepare(
        tmp_path, exchange.manifest_path, other, attempt_id="ar-other",
        argv=argv, environment_allowlist=[], inputs=[INPUT_ROLE, WRAPPER_ROLE],
        outputs={**ar.OUTPUT_ROLES, **HARNESS_BOARD})
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.COMPLETED, receipt.refusals
    _seal(plan, receipt)
    with pytest.raises(DccContractError) as caught:
        ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                      expected=_expect("multi_owner", 600))
    assert "fake-tool" in str(caught.value)
    assert not isinstance(caught.value, ar.AutoRemesherRefused)


def test_verify_refuses_a_return_tampered_after_sealing(tmp_path: Path):
    """The generic verification runs FIRST and its refusal is the
    generic one; the adapter never reads a return that does not
    correspond to its receipt."""
    plan, budget = _completed(tmp_path, "multi_owner")
    victim = next(plan.attempt.return_directory.glob("*.obj"))
    victim.write_text("# AutoRemesher 1.2.0\nv 0 0 0\n", encoding="utf-8")
    with pytest.raises(DccContractError) as caught:
        ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                      expected=_expect("multi_owner", budget))
    assert not isinstance(caught.value, ar.AutoRemesherRefused)
    assert "changed since" in str(caught.value)


# ============================================================= the source

def test_the_adapter_never_launches_and_never_touches_blender():
    source = inspect.getsource(ar)
    for forbidden in ("subprocess", "Popen", "os.system", "WriterLease",
                      "BlendWriter", "import bpy", "from bpy", "shell=True",
                      "shutil.which"):
        assert forbidden not in source, forbidden
    assert not re.search(r"\bbpy\b", source)
    assert "bpy" not in sys.modules
    public = {name for name, obj in inspect.getmembers(ar)
              if inspect.isfunction(obj) and obj.__module__ == ar.__name__}
    for name in ("run", "execute", "exec", "shell", "install", "approve",
                 "promote", "publish", "launch", "download", "login"):
        assert name not in public, name
        assert not any(n.startswith(name + "_") or n.endswith("_" + name)
                       for n in public), name


def test_the_package_docstring_states_the_rule():
    from factory.dcc import adapters
    text = (adapters.__doc__ or "").lower()
    assert "process" in text and "lease" in text and ".blend" in text


# ======================================================================
# LEAD EXTENSION: expectations derived from the input, pinned in the
# attempt, and read back by the gateway route. The gateway's `verify`
# takes nothing from a caller.
# ======================================================================


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_boundary_loops_match_the_generator_ring_for_ring(fixture):
    mesh = ar.read_obj(FIXTURES_DIR / FIXTURES[fixture]["file"])
    found = ar.boundary_loops(mesh)
    recorded = [[tuple(p) for p in ring]
                for ring in FIXTURES[fixture]["boundary_loops"]]
    assert len(found) == len(recorded)
    assert sorted(sorted(r) for r in found) == sorted(sorted(r) for r in recorded)
    assert ar.boundary_loops(mesh) == found          # canonical order


def test_boundary_loops_refuse_a_pinch_vertex():
    """Two quads touching at ONE vertex (a bow-tie): that vertex has four
    boundary neighbours, and a boundary that cannot be walked as simple
    rings is refused rather than guessed."""
    mesh = ar.ObjMesh(
        vertices=((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                  (2, 1, 0), (2, 2, 0), (1, 2, 0)),
        faces=((0, 1, 2, 3), (2, 4, 5, 6)))
    with pytest.raises(DccContractError, match="other than two boundary"):
        ar.boundary_loops(mesh)


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_expectations_for_input_are_what_the_tests_assert_by_hand(fixture):
    mesh = ar.read_obj(FIXTURES_DIR / FIXTURES[fixture]["file"])
    derived = ar.expectations_for_input(mesh, triangle_budget=BUDGETS[fixture],
                                        boundary_tolerance=1e-6)
    wanted = _expect(fixture)
    assert derived.owner_components == wanted.owner_components
    assert derived.owner_centroid_x_signs == wanted.owner_centroid_x_signs
    assert derived.triangle_budget == wanted.triangle_budget
    assert derived.input_bbox == wanted.input_bbox
    assert sorted(sorted(r) for r in derived.boundary_loops) == \
        sorted(sorted(r) for r in wanted.boundary_loops)
    assert derived.owner_signatures == wanted.owner_signatures
    assert len(derived.owner_signatures) == derived.owner_components


def test_expectations_for_input_refuse_an_empty_mesh():
    mesh = ar.ObjMesh(vertices=((0, 0, 0),), faces=())
    with pytest.raises(DccContractError, match="no faces"):
        ar.expectations_for_input(mesh, triangle_budget=10)


def test_pin_expectations_writes_once_after_the_settings_and_before_the_run(
        tmp_path: Path):
    exchange, plan, settings, budget = _prepare(tmp_path, "multi_owner")
    target = plan.adapter_dir / ar.EXPECTATIONS_NAME
    ar.pin_expectations(plan, _expect("multi_owner", budget))
    assert target.is_file()
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["schema"] == ar.EXPECTATIONS_SCHEMA
    assert document["attempt_id"] == plan.attempt.attempt_id
    assert document["exchange_sha256"] == plan.attempt.exchange_sha256
    with pytest.raises(DccContractError, match="already pins"):
        ar.pin_expectations(plan, _expect("multi_owner", budget))
    read_back = ar.expectations_from_attempt(tmp_path, plan.attempt.path)
    assert read_back == _expect("multi_owner", budget)


def test_pin_expectations_refuses_before_settings_and_a_different_budget(
        tmp_path: Path):
    exchange, plan, settings, budget = _prepare(
        tmp_path, "multi_owner", pin_the_settings=False)
    with pytest.raises(DccContractError, match="pin the settings first"):
        ar.pin_expectations(plan, _expect("multi_owner", budget))
    ar.pin_settings(plan, settings, budget)
    with pytest.raises(DccContractError, match="budget-disagrees"):
        ar.pin_expectations(plan, _expect("multi_owner", budget + 2))


def test_pin_expectations_refuses_after_the_run(tmp_path: Path):
    plan, receipt, budget = _run(tmp_path, "multi_owner")
    with pytest.raises(DccContractError, match="already ran"):
        ar.pin_expectations(plan, _expect("multi_owner", budget))


def test_expectations_from_attempt_refuses_when_nothing_was_pinned(
        tmp_path: Path):
    exchange, plan, settings, budget = _prepare(tmp_path, "multi_owner")
    with pytest.raises(DccContractError, match="expectations-not-pinned"):
        ar.expectations_from_attempt(tmp_path, plan.attempt.path)


def test_expectations_from_attempt_refuses_another_attempts_record(
        tmp_path: Path):
    exchange, plan, settings, budget = _prepare(tmp_path, "multi_owner")
    ar.pin_expectations(plan, _expect("multi_owner", budget))
    target = plan.adapter_dir / ar.EXPECTATIONS_NAME
    document = json.loads(target.read_text(encoding="utf-8"))
    document["attempt_id"] = "someone-else"
    target.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(DccContractError, match="expectations-not-pinned"):
        ar.expectations_from_attempt(tmp_path, plan.attempt.path)


def test_the_gateway_routes_an_autoremesher_attempt_to_the_pinned_verifier(
        tmp_path: Path):
    """End to end through OPERATION_TABLE: prepare (generic) -> pin
    settings -> pin expectations -> attempt -> seal -> verify, and the
    gateway's verify takes no expectation from the caller."""
    exchange, plan, settings, budget = _prepare(tmp_path, "multi_owner")
    ar.pin_expectations(plan, _expect("multi_owner", budget))
    attempted = gateway.OPERATION_TABLE["attempt"](tmp_path, plan.attempt.path)
    assert attempted["outcome"] == inv.COMPLETED
    receipt = inv.read_receipt(tmp_path, plan.attempt.path)
    _seal(plan, receipt)
    verified = gateway.OPERATION_TABLE["verify"](tmp_path, plan.attempt.path)
    assert verified["verdict"] == adapter.VERIFIED
    assert "adapters.autoremesher.verify_from_attempt" in verified["routes"]
    assert "adapter.verify" in verified["routes"]
    specific = verified["checks"]["adapters.autoremesher.verify_from_attempt"]
    assert specific["verdict"] == ar.VERIFIED
    assert specific["statistics"]["connected_components"] == 2
    assert "Gary judges appearance" in specific["what_this_is_not"]
    with pytest.raises(TypeError):
        gateway.OPERATION_TABLE["verify"](tmp_path, plan.attempt.path,
                                          expected=_expect("multi_owner", budget))


def test_the_gateway_refuses_an_autoremesher_attempt_with_no_pinned_expectation(
        tmp_path: Path):
    plan, receipt, budget = _run(tmp_path, "multi_owner")
    _seal(plan, receipt)
    with pytest.raises(DccContractError, match="expectations-not-pinned"):
        gateway.OPERATION_TABLE["verify"](tmp_path, plan.attempt.path)


def test_the_gateway_verifier_table_names_exactly_the_four_capabilities():
    from factory.dcc import wrap, zbrush
    from factory.dcc.adapters import meshoptimizer

    assert set(gateway.CAPABILITY_VERIFIERS) == {
        wrap.CAPABILITY, zbrush.CAPABILITY, ar.CAPABILITY, meshoptimizer.CAPABILITY}
    name, module, attribute = gateway.CAPABILITY_VERIFIERS[ar.CAPABILITY]
    assert module is ar and getattr(module, attribute) is ar.verify_from_attempt
    assert name == "adapters.autoremesher.verify_from_attempt"


# ======================================================================
# LEAD EXTENSION: the bilateral shape-signature rule
# ======================================================================


def _chiral_hand(x_offset: float, mirror: bool = False):
    """A scalene tetrahedron: one component, no mirror symmetry, so its
    chirality is decisive (mixed third moment ~0.099) and flips under
    reflection. Stands in for a hand, whose thumb makes it chiral."""
    vertices = [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.5, 0.5, 1.2)]
    faces = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
    return ([((-x if mirror else x) + x_offset, y, z) for x, y, z in vertices], faces)


def _mesh(parts) -> ar.ObjMesh:
    vertices, faces = [], []
    for part_vertices, part_faces in parts:
        base = len(vertices)
        vertices += part_vertices
        faces += [tuple(i + base for i in face) for face in part_faces]
    return ar.ObjMesh(vertices=tuple(vertices), faces=tuple(faces),
                      header="# AutoRemesher 1.2.0")


def _mirror_x(mesh: ar.ObjMesh) -> ar.ObjMesh:
    return dataclasses.replace(mesh, vertices=tuple((-x, y, z)
                                                     for x, y, z in mesh.vertices))


def test_shape_signature_chirality_flips_under_reflection_and_survives_translation():
    right = _mesh([_chiral_hand(0.0)])
    signature = ar.component_signatures(right)[0]
    assert signature["axes_distinct"] is True
    assert signature["chirality"] != 0
    mirrored = ar.component_signatures(_mirror_x(right))[0]
    assert mirrored["chirality"] == -signature["chirality"]
    assert mirrored["extents"] == pytest.approx(signature["extents"])
    moved = ar.component_signatures(_mesh([_chiral_hand(7.5)]))[0]
    assert moved["chirality"] == signature["chirality"]
    assert moved["extents"] == pytest.approx(signature["extents"])


def test_shape_signature_of_a_sphere_is_undetermined_not_a_hand():
    mesh = ar.read_obj(FIXTURES_DIR / "multi_owner.obj")
    for signature in ar.component_signatures(mesh):
        assert signature["chirality"] == 0
        assert signature["axes_distinct"] is False


def _pair_expectations(mesh: ar.ObjMesh, budget: int = 4000) -> ar.ReturnExpectations:
    return ar.expectations_for_input(mesh, triangle_budget=budget,
                                     bbox_tolerance=1e-6, boundary_tolerance=1e-6)


def test_a_hand_swapped_chiral_pair_is_refused_by_chirality_when_signs_pass():
    """The owed rule. A right hand at +x and its mirror image at -x is a
    bilaterally symmetric pair, and mirroring the WHOLE pair reproduces
    it exactly -- no geometry can see that, which is why the identical
    case below is refused as ambiguous. The failure a tool can actually
    produce is each owner coming back as the OPPOSITE hand in its own
    place (a left hand where the right one was): every centroid x-sign
    is still present and the centroids are unchanged, so the sign rule
    passes, and the chirality of each component says it is the wrong
    hand."""
    pair = _mesh([_chiral_hand(+3.0), _chiral_hand(-3.0, mirror=True)])
    expected = _pair_expectations(pair)
    hands = [s["chirality"] for s in expected.owner_signatures]
    assert sorted(hands) == [-1, 1]
    # the same two centroids, each occupied by the other hand
    swapped = _mesh([_chiral_hand(-4.75), _chiral_hand(4.75, mirror=True)])
    stats = ar.topology_statistics(swapped)
    assert ar._mirror_refusals(stats["components"], expected) == []   # signs pass
    refusals = ar._signature_refusals(swapped, expected)
    assert len([r for r in refusals if r.startswith("[mirror]")]) == 2, refusals
    assert ar._signature_refusals(pair, expected) == []               # the control
    assert ar._signature_refusals(_mirror_x(pair), expected) == []    # geometry-identical


def test_an_identical_symmetric_pair_is_refused_as_ambiguous_even_unmirrored():
    """Two equal spheres at +-x: no geometry can tell a mirror from a
    swap, so the rule refuses to certify ownership on centroid signs."""
    mesh = ar.read_obj(FIXTURES_DIR / "multi_owner.obj")
    groups = ar.component_face_groups(mesh)
    first = sorted({v for i in groups[0] for v in mesh.faces[i]})
    index = {v: k for k, v in enumerate(first)}
    verts = [mesh.vertices[v] for v in first]
    faces = [tuple(index[v] for v in mesh.faces[i]) for i in groups[0]]
    twin = ar.ObjMesh(vertices=tuple(verts + [(-x, y, z) for x, y, z in verts]),
                      faces=tuple(faces + [tuple(i + len(verts) for i in f)
                                           for f in faces]), header="# AutoRemesher 1.2.0")
    expected = _pair_expectations(twin)
    refusals = ar._signature_refusals(twin, expected)
    assert len([r for r in refusals if r.startswith("[mirror-ambiguous]")]) == 2, refusals


def test_two_different_sized_owners_are_not_ambiguous_and_their_swap_is_caught():
    mesh = ar.read_obj(FIXTURES_DIR / "multi_owner.obj")
    expected = _pair_expectations(mesh)
    assert ar._signature_refusals(mesh, expected) == []
    swapped = _mirror_x(mesh)     # the big sphere lands where the small one was
    refusals = ar._signature_refusals(swapped, expected)
    assert any(r.startswith("[shape-signature]") for r in refusals), refusals


def test_a_component_that_changed_shape_past_tolerance_is_refused():
    mesh = ar.read_obj(FIXTURES_DIR / "asymmetric_organic.obj")
    expected = _pair_expectations(mesh)
    stretched = dataclasses.replace(mesh, vertices=tuple((x * 1.3, y, z)
                                                          for x, y, z in mesh.vertices))
    refusals = ar._signature_refusals(stretched, expected)
    assert any("extents" in r for r in refusals), refusals


def test_unpinned_signatures_are_refused_not_skipped():
    mesh = ar.read_obj(FIXTURES_DIR / "asymmetric_organic.obj")
    expected = dataclasses.replace(_pair_expectations(mesh), owner_signatures=())
    refusals = ar._signature_refusals(mesh, expected)
    assert refusals and "no owner signatures were pinned" in refusals[0]


def test_expectations_refuse_a_signature_count_that_disagrees_with_owners():
    mesh = ar.read_obj(FIXTURES_DIR / "multi_owner.obj")
    good = _pair_expectations(mesh)
    with pytest.raises(DccContractError, match="owner_signatures has 1"):
        dataclasses.replace(good, owner_signatures=good.owner_signatures[:1])


def test_pinned_signatures_round_trip_through_the_attempt(tmp_path: Path):
    exchange, plan, settings, budget = _prepare(tmp_path, "multi_owner")
    expected = _expect("multi_owner", budget)
    ar.pin_expectations(plan, expected)
    back = ar.expectations_from_attempt(tmp_path, plan.attempt.path)
    assert back.owner_signatures == expected.owner_signatures


# ======================================================================
# LEAD EXTENSION: a binary with no version command
# ======================================================================


def test_the_obj_header_is_the_version_observation_for_a_digest_only_pin(tmp_path: Path):
    """Measured on the real binary: `--version` prints an empty version.
    Its pin declares no version command, the receipt carries the label
    with evidence "digest", and the header must then be exactly
    `# AutoRemesher <label>` -- the one place the program states it."""
    pin = _pin(version_args=(), version_pattern="", required_version="1.2.0")
    plan, budget = _completed(tmp_path, "multi_owner", pin=pin)
    receipt = inv.read_receipt(tmp_path, plan.attempt.path)
    assert receipt.document["executable"]["version_evidence"] == "digest"
    assert receipt.document["executable"]["version"] == "1.2.0"
    verified = ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                             expected=_expect("multi_owner", budget))
    assert verified["verdict"] == ar.VERIFIED


def test_a_header_that_disagrees_with_the_pin_label_is_refused(tmp_path: Path):
    pin = _pin(version_args=(), version_pattern="", required_version="1.2.1")
    plan, budget = _completed(tmp_path, "multi_owner", pin=pin)
    with pytest.raises(ar.AutoRemesherRefused) as caught:
        ar.verify_autoremesher_return(tmp_path, plan.attempt.path,
                                      expected=_expect("multi_owner", budget))
    text = str(caught.value)
    assert "[wrong-header]" in text and "1.2.1" in text and "disagrees with the pin" in text
