"""The invocation mechanics: plan, launch, measure, refuse.

EVERY TEST DRIVES A FAKE CLI. None of the ten adapter tools is
installed and none may be; the "tool" here is a tiny Python script
written into `tmp_path` and started through `sys.executable`. The
executable identity under test is therefore the interpreter's own --
by digest, by exact version -- which is exactly the discipline a real
tool will meet.

The mutation fixtures at the bottom are the point of the module. Each
one manufactures a forgery -- a substituted executable, an omitted
output, a tool that grades itself -- and asserts that the receipt
refuses it. A positive test passes just as happily against a receipt
writer that believes everything it is told.
"""
from __future__ import annotations

import dataclasses
import json
import os
import platform
import sys
from pathlib import Path
from unittest import mock

import pytest

from factory.dcc import invocation as inv
from factory.dcc.attempts import create_attempt
from factory.dcc.capabilities import ToolPin
from factory.dcc.exchange import build_exchange, sha256_file
from factory.dcc.model import DccContractError
from factory.dcc.schema import validate

IS_WINDOWS = os.name == "nt"

# --------------------------------------------------------------- the tool

#: The fake CLI. Its behaviour is chosen by `--mode`, and every mode is
#: one story about what a real tool might do. It NEVER writes a receipt
#: in the honest modes; the `forge` mode writes one on purpose, so the
#: adapter can be shown ignoring it.
FAKE_TOOL = r'''
import json, os, sys, time, pathlib

args = sys.argv[1:]
if args == ["--version"]:
    print("FakeTool 1.2.3")
    sys.exit(0)

def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default

mode = opt("--mode", "ok")
src = opt("--in")
out = opt("--out")
board = opt("--board")

def produce():
    text = pathlib.Path(src).read_text(encoding="utf-8") if src else ""
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text(text + "v 0 1 0\n", encoding="utf-8")
    if board:
        pathlib.Path(board).write_bytes(b"PNG fake board")

if mode == "ok":
    produce()
    print("done")
    sys.exit(0)
if mode == "env":
    produce()
    print("LEAK=" + repr(os.environ.get("AF_T11_LEAK")))
    print("ALLOWED=" + repr(os.environ.get("AF_T11_ALLOWED")))
    sys.exit(0)
if mode == "omit":
    print("claims success, writes nothing")
    sys.exit(0)
if mode == "forge":
    receipt = pathlib.Path("..") / "adapter" / "invocation-receipt.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({"outcome": "COMPLETED", "forged": True}),
                       encoding="utf-8")
    sys.exit(0)
if mode == "stray":
    produce()
    pathlib.Path("..", "adapter", "notes.txt").write_text("hi", encoding="utf-8")
    sys.exit(0)
if mode == "escape-exchange":
    produce()
    # work -> attempt -> attempts -> <operation> -> exchange
    target = pathlib.Path("..", "..", "..", "exchange", "planted.txt")
    target.write_text("written outside the attempt", encoding="utf-8")
    sys.exit(0)
if mode == "rewrite-input":
    produce()
    pathlib.Path(src).write_text("v 9 9 9 rewritten", encoding="utf-8")
    sys.exit(0)
if mode == "self-substitute":
    # the running executable rewrites ITSELF: same path, different bytes.
    # Appended, so the batch interpreter still finds its next line.
    produce()
    with open(opt("--self"), "a", encoding="ascii") as handle:
        handle.write("rem substituted while running" + chr(13) + chr(10))
    sys.exit(0)
if mode == "interactive":
    pathlib.Path("operator-instruction.txt").write_text(
        "Open the project, place the landmarks, export to work/out.obj, "
        "then run `af dcc resume`.", encoding="utf-8")
    sys.exit(75)
if mode == "interactive-silent":
    sys.exit(75)
if mode == "fail":
    print("boom", file=sys.stderr)
    sys.exit(3)
if mode == "hang":
    time.sleep(30)
    sys.exit(0)
if mode == "empty-output":
    pathlib.Path(out).write_text("", encoding="utf-8")
    if board:
        pathlib.Path(board).write_bytes(b"PNG")
    sys.exit(0)
print("unknown mode", mode, file=sys.stderr)
sys.exit(9)
'''

PYTHON_VERSION = platform.python_version()
PYTHON_PATTERN = r"Python\s+(\S+)"


def _operation(operation_id: str = "op-a") -> dict:
    return {
        "operation_id": operation_id,
        "avatar_id": "lord-z",
        "mission_id": "lord-z-phase-2",
        "lineage_id": "lord-z-full-rebuild-v1",
        "candidate_id": "lord-z-dcc-pilot",
        "parent_candidate_sha256": "b" * 64,
        "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED",
        "units": "METERS",
        "tool_capability": "FAKE_TOOL",
        "tool_version_required": PYTHON_VERSION,
        "permitted_changes": ["VERTEX_POSITIONS"],
        "frozen_properties": ["VERTEX_ORDER"],
    }


def _exchange(tmp_path: Path, operation_id: str = "op-a"):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    tool = src / "fake_tool.py"
    tool.write_text(FAKE_TOOL, encoding="utf-8", newline="\n")
    mesh = src / "target.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\n", encoding="utf-8", newline="\n")
    board = src / "target-front-clay.png"
    board.write_bytes(b"\x89PNG target board")
    destination = tmp_path / "packages" / operation_id / "exchange"
    return build_exchange(tmp_path, _operation(operation_id), [
        {"role": "tool_script", "source": tool},
        {"role": "target_mesh", "source": mesh},
        {"role": "target_board", "source": board},
    ], destination)


def _pin(exchange, **over) -> ToolPin:
    fields = dict(
        capability="fake-tool",
        configured=True,
        exe=Path(sys.executable),
        required_version=PYTHON_VERSION,
        version_args=("--version",),
        version_pattern=PYTHON_PATTERN,
        mode="UNATTENDED",
        use_scope="EVALUATION_ONLY",
        technology_id="fake-tool",
        exe_sha256=sha256_file(sys.executable),
    )
    fields.update(over)
    if "exe" in over and "exe_sha256" not in over:
        exe = Path(fields["exe"])
        fields["exe_sha256"] = sha256_file(exe) if exe.is_file() else None
    return ToolPin(**fields)


def _python_sha() -> str:
    return sha256_file(sys.executable)


def _argv(exchange, attempt, mode: str = "ok", *extra) -> list:
    return [
        sys.executable, str(exchange.file("tool_script")),
        "--in", str(exchange.file("target_mesh")),
        "--out", str(attempt.path / inv.WORK_DIRECTORY / "out.obj"),
        "--board", str(attempt.path / inv.WORK_DIRECTORY / "out-board.png"),
        "--mode", mode, *extra,
    ]


OUTPUTS = {"game_resolution_mesh": "out.obj", "candidate_board": "out-board.png"}


def _plan(tmp_path: Path, mode: str = "ok", *, attempt_id: str = "a-1",
          pin_over: dict | None = None, sha: str | None = None,
          argv=None, outputs=None, allowlist=(), inputs=None, extra=()):
    exchange = _exchange(tmp_path)
    pin = _pin(exchange, **(pin_over or {}))
    attempt = create_attempt(tmp_path, exchange.manifest_path,
                             pin.capability, attempt_id)
    if argv is None:
        argv = _argv(exchange, attempt, mode, *extra)
    plan = inv.plan_invocation(
        tmp_path, attempt, pin,
        argv=argv,
        environment_allowlist=list(allowlist),
        inputs=["tool_script", "target_mesh"] if inputs is None else inputs,
        outputs=OUTPUTS if outputs is None else outputs)
    return exchange, attempt, plan


# ===================================================================
# containment
# ===================================================================

def test_contained_accepts_a_path_inside_the_root(tmp_path: Path):
    inside = tmp_path / "a" / "b.txt"
    assert inv.contained(tmp_path, inside, "x") == inside.resolve()
    assert inv.contained(tmp_path, "a/b.txt", "x") == inside.resolve()


def test_contained_refuses_dotdot_and_absolute_escapes(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(DccContractError):
        inv.contained(root, "../escaped.txt", "x")
    with pytest.raises(DccContractError):
        inv.contained(root, root / "a" / ".." / ".." / "escaped.txt", "x")
    with pytest.raises(DccContractError):
        inv.contained(root, tmp_path / "elsewhere.txt", "x")


def _junction(link: Path, target: Path) -> None:
    if IS_WINDOWS:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:  # pragma: no cover - posix path of the same rule
        os.symlink(target, link, target_is_directory=True)


def test_contained_refuses_a_junction_that_points_out_of_the_root(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("x", encoding="utf-8")
    _junction(root / "link", outside)
    assert (root / "link" / "secret.txt").is_file()  # textually inside
    with pytest.raises(DccContractError) as caught:
        inv.contained(root, root / "link" / "secret.txt", "input")
    assert "junction" in str(caught.value) or "outside" in str(caught.value)


def test_contained_refuses_a_junction_that_points_at_a_sibling(tmp_path: Path):
    """A redirect INSIDE the tree is still a redirect."""
    root = tmp_path / "root"
    (root / "real").mkdir(parents=True)
    (root / "real" / "f.txt").write_text("x", encoding="utf-8")
    _junction(root / "link", root / "real")
    with pytest.raises(DccContractError) as caught:
        inv.contained(root, root / "link" / "f.txt", "input")
    assert "junction" in str(caught.value)


# ===================================================================
# exact versions and the environment allow-list
# ===================================================================

@pytest.mark.parametrize("floating", [
    ">=1.2.3", "1.2.*", "latest", "1.x", "~1.2", "^1.2", "1.0 - 2.0",
    "", "  ", "1.2.3 || 2.0", ">1", "<=3", "*", "1.2.3+",
])
def test_floating_versions_are_refused(floating: str):
    with pytest.raises(DccContractError):
        inv.exact_version(floating, "required_version")


@pytest.mark.parametrize("exact", ["1.2.3", "2025.11", "3.12.10", "4.2.0-LTS",
                                   "v7", "2024b"])
def test_exact_versions_pass_unchanged(exact: str):
    assert inv.exact_version(exact, "required_version") == exact


def test_filtered_environment_passes_only_named_variables():
    source = {"AF_T11_ALLOWED": "yes", "AF_T11_LEAK": "secret", "PATH": "p",
              "SYSTEMROOT": "C:/W"}
    child = inv.filtered_environment(["AF_T11_ALLOWED", "SYSTEMROOT"], source)
    assert child == {"AF_T11_ALLOWED": "yes", "SYSTEMROOT": "C:/W"}


def test_filtered_environment_does_not_invent_a_missing_variable():
    child = inv.filtered_environment(["NOT_SET_ANYWHERE_T11"], {"A": "1"})
    assert child == {}


@pytest.mark.parametrize("bad", [["A", "A"], [""], [None], ["A B"], "PATH"])
def test_filtered_environment_refuses_a_malformed_allowlist(bad):
    with pytest.raises(DccContractError):
        inv.filtered_environment(bad, {"A": "1", "PATH": "p"})


# ===================================================================
# the declared executable
# ===================================================================

def test_declare_executable_binds_path_hash_and_exact_version(tmp_path: Path):
    exchange = _exchange(tmp_path)
    identity = inv.declare_executable(_pin(exchange))
    assert identity.path == Path(sys.executable)
    assert identity.sha256 == _python_sha()          # the PIN's declaration
    assert identity.version == PYTHON_VERSION


def test_declare_executable_takes_no_digest_from_a_caller(tmp_path: Path):
    """THE CALLER OVERRIDE IS GONE BY SIGNATURE. A digest handed in as a
    positional or keyword argument is a TypeError, not a value that
    might win an argument with the pin file."""
    exchange = _exchange(tmp_path)
    with pytest.raises(TypeError):
        inv.declare_executable(_pin(exchange), _python_sha())
    with pytest.raises(TypeError):
        inv.declare_executable(_pin(exchange), sha256=_python_sha())
    with pytest.raises(TypeError):
        inv.declare_executable(_pin(exchange), executable_sha256="0" * 64)


@pytest.mark.parametrize("missing", ["", None, "   ", "abc", "Z" * 64,
                                     ("A" * 64)])
def test_declare_executable_refuses_a_missing_or_malformed_pin_digest(
        tmp_path, missing):
    """Missing and malformed are refused at the pin, by name. Upper-case
    hex is malformed: an identity is never normalised into matching."""
    exchange = _exchange(tmp_path)
    with pytest.raises(DccContractError) as caught:
        inv.declare_executable(_pin(exchange, exe_sha256=missing))
    assert "exe_sha256" in str(caught.value)


def test_declare_executable_refuses_an_unconfigured_pin(tmp_path: Path):
    exchange = _exchange(tmp_path)
    pin = _pin(exchange, configured=False, exe=None, required_version=None,
               version_args=(), version_pattern="", exe_sha256=None)
    with pytest.raises(DccContractError):
        inv.declare_executable(pin)


def test_declare_executable_refuses_a_floating_pin_version(tmp_path: Path):
    exchange = _exchange(tmp_path)
    with pytest.raises(DccContractError):
        inv.declare_executable(_pin(exchange, required_version=">=3.0"))


# ===================================================================
# planning
# ===================================================================

def test_a_plan_binds_everything_it_will_later_check(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path, allowlist=["AF_T11_ALLOWED"])
    assert plan.attempt.attempt_id == "a-1"
    assert plan.executable.sha256 == _python_sha()
    assert plan.argv[0] == sys.executable
    assert isinstance(plan.argv, tuple)
    assert plan.environment_allowlist == ("AF_T11_ALLOWED",)
    assert {row.role for row in plan.inputs} == {"tool_script", "target_mesh"}
    assert plan.input_manifest_sha256 == sha256_file(exchange.manifest_path)
    assert plan.input_manifest_sha256 == attempt.exchange_sha256
    assert dict(plan.outputs) == {
        "game_resolution_mesh": f"{plan.work_dir_relative}/out.obj",
        "candidate_board": f"{plan.work_dir_relative}/out-board.png"}
    assert plan.work_dir.is_dir()
    assert plan.adapter_dir.is_dir()
    assert (plan.adapter_dir / inv.PLAN_NAME).is_file()


def test_a_plan_round_trips_through_its_file(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path)
    loaded = inv.load_plan(tmp_path, attempt.path)
    assert loaded == plan


def test_a_shell_string_is_refused(tmp_path: Path):
    exchange = _exchange(tmp_path)
    pin = _pin(exchange)
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    shell = f"{sys.executable} {exchange.file('tool_script')} --mode ok"
    with pytest.raises(DccContractError) as caught:
        inv.plan_invocation(tmp_path, attempt, pin, argv=shell,
                            environment_allowlist=[], inputs=["tool_script"],
                            outputs=OUTPUTS)
    assert "shell" in str(caught.value).lower()


@pytest.mark.parametrize("bad_argv", [
    [], (), [None], [1, 2], [b"bytes"], ["--only-flags"],
])
def test_a_non_string_or_empty_vector_is_refused(tmp_path: Path, bad_argv):
    with pytest.raises(DccContractError):
        _plan(tmp_path, argv=list(bad_argv) if bad_argv != () else ())


def test_argv0_must_be_the_declared_executable(tmp_path: Path):
    exchange = _exchange(tmp_path)
    other = tmp_path / "other.exe"
    other.write_text("not python", encoding="utf-8")
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    argv = _argv(exchange, attempt)
    argv[0] = str(other)
    with pytest.raises(DccContractError) as caught:
        inv.plan_invocation(tmp_path, attempt, _pin(exchange), argv=argv,
                            environment_allowlist=[],
                            inputs=["tool_script", "target_mesh"],
                            outputs=OUTPUTS)
    assert "argv[0]" in str(caught.value)


def test_an_argv_path_outside_repo_and_attempt_is_refused(tmp_path: Path):
    outside = tmp_path.parent / "t11-outside-input.obj"
    outside.write_text("v 0 0 0\n", encoding="utf-8")
    try:
        with pytest.raises(DccContractError) as caught:
            _plan(tmp_path, extra=("--extra", str(outside)))
        assert "declared input" in str(caught.value) or "outside" in str(caught.value)
    finally:
        outside.unlink()


def test_an_argv_path_inside_the_repo_but_undeclared_is_refused(tmp_path: Path):
    """The approved master sits in the repository; naming it is not
    the same as declaring it."""
    exchange = _exchange(tmp_path)
    master = tmp_path / "approved-master.obj"
    master.write_text("v 9 9 9\n", encoding="utf-8")
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    argv = _argv(exchange, attempt, "ok", "--extra", str(master))
    with pytest.raises(DccContractError) as caught:
        inv.plan_invocation(tmp_path, attempt, _pin(exchange), argv=argv,
                            environment_allowlist=[],
                            inputs=["tool_script", "target_mesh"],
                            outputs=OUTPUTS)
    assert "declared input" in str(caught.value)


@pytest.mark.parametrize("form", ["--ref={path}", "ref={path}", "--ref=../../../exchange/x"])
def test_a_flag_equals_path_token_is_judged_on_its_value(tmp_path: Path, form):
    """`--flag=<path>` cannot smuggle what `--flag <path>` would fail."""
    exchange = _exchange(tmp_path)
    master = tmp_path / "approved-master.obj"
    master.write_text("v 9 9 9\n", encoding="utf-8")
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    argv = _argv(exchange, attempt, "ok", form.format(path=master))
    with pytest.raises(DccContractError):
        inv.plan_invocation(tmp_path, attempt, _pin(exchange), argv=argv,
                            environment_allowlist=[],
                            inputs=["tool_script", "target_mesh"],
                            outputs=OUTPUTS)


def test_a_flag_equals_declared_input_is_accepted(tmp_path: Path):
    exchange = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    argv = _argv(exchange, attempt, "ok",
                 f"--ref={exchange.file('target_mesh')}", "--threads=4")
    plan = inv.plan_invocation(tmp_path, attempt, _pin(exchange), argv=argv,
                               environment_allowlist=[],
                               inputs=["tool_script", "target_mesh"],
                               outputs=OUTPUTS)
    assert plan.argv[-1] == "--threads=4"


def test_a_declared_exchange_artifact_not_listed_as_input_is_refused(tmp_path: Path):
    """`target_board` is IN the exchange; the plan just did not list it."""
    exchange = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    argv = _argv(exchange, attempt, "ok", "--ref",
                 str(exchange.file("target_board")))
    with pytest.raises(DccContractError):
        inv.plan_invocation(tmp_path, attempt, _pin(exchange), argv=argv,
                            environment_allowlist=[],
                            inputs=["tool_script", "target_mesh"],
                            outputs=OUTPUTS)


def test_an_input_role_the_exchange_does_not_declare_is_refused(tmp_path: Path):
    with pytest.raises(DccContractError):
        _plan(tmp_path, inputs=["tool_script", "target_mesh", "landmarks"])


def test_an_argv_that_omits_the_tool_script_input_is_still_fine(tmp_path: Path):
    """Inputs may be declared and unused; the refusal is the reverse."""
    exchange = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    argv = [sys.executable, str(exchange.file("tool_script")), "--mode", "omit"]
    plan = inv.plan_invocation(tmp_path, attempt, _pin(exchange), argv=argv,
                               environment_allowlist=[],
                               inputs=["tool_script", "target_mesh"],
                               outputs=OUTPUTS)
    assert len(plan.inputs) == 2


@pytest.mark.parametrize("bad_outputs", [
    {}, {"m": "../escaped.obj"}, {"m": "C:/escaped.obj"}, {"m": "/escaped.obj"},
    {"m": ""}, {"": "x.obj"}, {"m": "a.obj", "n": "a.obj"},
    {"m": "../adapter/invocation-receipt.json"},
])
def test_outputs_must_be_distinct_relative_and_inside_the_work_dir(tmp_path, bad_outputs):
    with pytest.raises(DccContractError):
        _plan(tmp_path, outputs=bad_outputs)


def test_an_output_declared_in_the_adapter_directory_is_refused(tmp_path: Path):
    """`work/../adapter/x` is inside the attempt and still not the
    tool's to write."""
    with pytest.raises(DccContractError):
        _plan(tmp_path, outputs={"m": f"../{inv.ADAPTER_DIRECTORY}/x.obj"})


def test_a_wrong_declared_executable_hash_is_refused_at_prepare(tmp_path: Path):
    """The pin declares one program; the bytes at its path are another."""
    with pytest.raises(DccContractError) as caught:
        _plan(tmp_path, pin_over={"exe_sha256": "0" * 64})
    assert "sha256" in str(caught.value)
    assert "0" * 64 in str(caught.value) and _python_sha() in str(caught.value)


def test_plan_invocation_takes_no_digest_from_a_caller(tmp_path: Path):
    exchange = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    with pytest.raises(TypeError):
        inv.plan_invocation(
            tmp_path, attempt, _pin(exchange), executable_sha256=_python_sha(),
            argv=_argv(exchange, attempt), environment_allowlist=[],
            inputs=["tool_script", "target_mesh"], outputs=OUTPUTS)
    assert not (attempt.path / inv.ADAPTER_DIRECTORY / inv.PLAN_NAME).exists()


def test_a_floating_pin_version_is_refused_at_prepare(tmp_path: Path):
    with pytest.raises(DccContractError):
        _plan(tmp_path, pin_over={"required_version": "3.*"})


def test_a_second_plan_for_the_same_attempt_is_refused(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path)
    with pytest.raises(DccContractError):
        inv.plan_invocation(tmp_path, attempt, _pin(exchange),
                            argv=list(plan.argv), environment_allowlist=[],
                            inputs=["tool_script", "target_mesh"],
                            outputs=OUTPUTS)


# ===================================================================
# running: the receipt is a measurement around the process
# ===================================================================

def test_a_completed_run_writes_a_valid_receipt(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path)
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.COMPLETED
    assert inv.is_success(receipt) is True
    assert inv.is_failure(receipt) is False
    assert inv.is_operator_action(receipt) is False

    document = receipt.document
    validate(document, "invocation_receipt")  # never a schema error
    assert document["schema"] == "dcc-invocation-receipt/0.1.0"
    assert document["attempt_id"] == "a-1"
    assert document["capability"] == "fake-tool"
    assert document["technology_id"] == "fake-tool"
    assert document["exit_code"] == 0
    assert document["executable"] == {
        "path": sys.executable,
        "sha256": _python_sha(),                 # declared, from the pin
        "sha256_declared_by": "pin",
        "sha256_pre_run": _python_sha(),         # measured before launch
        "sha256_post_run": _python_sha(),        # measured after the run
        "version": PYTHON_VERSION,
        "version_evidence": "stdout"}
    assert document["argv"] == list(plan.argv)
    assert document["input_manifest_sha256"] == attempt.exchange_sha256
    assert document["started_utc"] <= document["ended_utc"]
    assert document["started_utc"].endswith("Z")
    assert "operator_instruction" not in document
    assert document.get("refusals", []) == []

    # stdout/stderr are FILES inside the attempt and the receipt hashes them
    stdout = plan.adapter_dir / inv.STDOUT_NAME
    stderr = plan.adapter_dir / inv.STDERR_NAME
    assert "done" in stdout.read_text(encoding="utf-8")
    assert document["stdout_sha256"] == sha256_file(stdout)
    assert document["stderr_sha256"] == sha256_file(stderr)

    # every returned artifact by role/path/sha256/bytes, re-hashable
    by_role = {row["role"]: row for row in document["artifacts"]}
    assert set(by_role) == set(OUTPUTS)
    for row in by_role.values():
        on_disk = tmp_path / row["path"]
        assert on_disk.is_file()
        assert row["sha256"] == sha256_file(on_disk)
        assert row["bytes"] == on_disk.stat().st_size > 0
        assert not Path(row["path"]).is_absolute()

    # the receipt on disk is the receipt in memory
    on_disk = json.loads(receipt.path.read_text(encoding="utf-8"))
    assert on_disk == document
    assert receipt.path == plan.adapter_dir / inv.RECEIPT_NAME
    assert b"\r\n" not in receipt.path.read_bytes()


def test_the_receipt_is_written_by_the_adapter_and_only_once(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path)
    inv.run_invocation(plan)
    with pytest.raises(DccContractError):
        inv.run_invocation(plan)


def test_only_allowlisted_variables_reach_the_tool(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AF_T11_LEAK", "must-not-arrive")
    monkeypatch.setenv("AF_T11_ALLOWED", "arrives")
    exchange, attempt, plan = _plan(tmp_path, "env", allowlist=["AF_T11_ALLOWED"])
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.COMPLETED
    stdout = (plan.adapter_dir / inv.STDOUT_NAME).read_text(encoding="utf-8")
    assert "LEAK=None" in stdout
    assert "ALLOWED='arrives'" in stdout
    assert receipt.document["environment_allowlist"] == ["AF_T11_ALLOWED"]


def test_a_nonzero_exit_is_failed_not_refused_and_not_success(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path, "fail")
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.FAILED
    assert receipt.document["exit_code"] == 3
    assert receipt.document["artifacts"] == []
    assert inv.is_failure(receipt) is True
    assert inv.is_success(receipt) is False
    validate(receipt.document, "invocation_receipt")
    assert "boom" in (plan.adapter_dir / inv.STDERR_NAME).read_text(encoding="utf-8")


def test_a_timeout_is_a_refusal_with_a_null_exit_code(tmp_path: Path):
    """The adapter killed it, so nothing was measured about the tool's
    own verdict; `exit_code` is null and the outcome is REFUSED, never
    FAILED and never COMPLETED."""
    exchange, attempt, plan = _plan(tmp_path, "hang")
    receipt = inv.run_invocation(plan, timeout_s=1)
    assert receipt.outcome == inv.REFUSED
    assert receipt.document["exit_code"] is None
    assert any("timed out" in r for r in receipt.document["refusals"])
    assert inv.is_failure(receipt) is False
    assert inv.is_success(receipt) is False
    validate(receipt.document, "invocation_receipt")


# ---------------------------------------------------- operator handoff

def test_operator_action_required_is_neither_failure_nor_success(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path, "interactive")
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.OPERATOR_ACTION_REQUIRED
    assert receipt.document["exit_code"] == inv.OPERATOR_ACTION_EXIT_CODE == 75
    assert inv.is_operator_action(receipt) is True
    assert inv.is_success(receipt) is False
    assert inv.is_failure(receipt) is False
    assert "landmarks" in receipt.document["operator_instruction"]
    assert receipt.operator_instruction == receipt.document["operator_instruction"]
    assert receipt.document["artifacts"] == []
    validate(receipt.document, "invocation_receipt")


def test_operator_exit_without_an_instruction_is_refused(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path, "interactive-silent")
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.REFUSED
    assert "operator" in " ".join(receipt.document["refusals"]).lower()
    assert "operator_instruction" not in receipt.document
    assert inv.is_operator_action(receipt) is False


# ===================================================================
# MUTATION FIXTURES. Each one manufactures a forgery.
# ===================================================================

def test_mutation_executable_substitution_is_refused_before_launch(tmp_path: Path):
    """Same path, different bytes. The plan was made against v1."""
    exchange = _exchange(tmp_path)
    fake_exe = tmp_path / "Tools" / "tool.exe"
    fake_exe.parent.mkdir()
    fake_exe.write_bytes(b"executable v1")
    pin = _pin(exchange, exe=fake_exe, required_version="1.2.3",
               version_pattern=r"FakeTool\s+(\S+)")
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    plan = inv.plan_invocation(
        tmp_path, attempt, pin,
        argv=[str(fake_exe), "--mode", "ok"], environment_allowlist=[],
        inputs=["tool_script"], outputs=OUTPUTS)

    fake_exe.write_bytes(b"executable v2 -- substituted")
    with pytest.raises(DccContractError) as caught:
        inv.run_invocation(plan)
    assert "sha256" in str(caught.value)
    # nothing was launched: no stdout capture exists and no receipt exists
    assert not (plan.adapter_dir / inv.STDOUT_NAME).exists()
    assert not (plan.adapter_dir / inv.RECEIPT_NAME).exists()


def test_mutation_executable_substituted_during_the_run_is_refused(tmp_path: Path):
    """SAME PATH, DIFFERENT BYTES, AFTER LAUNCH. The pinned program is a
    batch wrapper around the fake tool; the tool's `self-substitute`
    mode rewrites the wrapper while it is the running executable. The
    pre-run digest matched, the process exited 0 and produced every
    output -- and the receipt is REFUSED, because the program that
    finished is not the program that was declared, and nothing it made
    is accepted. The three digests are all on the receipt."""
    if os.name != "nt":
        pytest.skip("the self-substituting wrapper is a Windows batch file")
    exchange = _exchange(tmp_path)
    wrapper = tmp_path / "Tools" / "tool.cmd"
    wrapper.parent.mkdir()
    wrapper.write_text(
        "@echo off\r\n"
        "if \"%~1\"==\"--version\" (echo FakeTool 1.2.3& exit /b 0)\r\n"
        f"\"{sys.executable}\" %*\r\n"
        "exit /b %ERRORLEVEL%\r\n", encoding="ascii")
    declared = sha256_file(wrapper)
    pin = _pin(exchange, exe=wrapper, required_version="1.2.3",
               version_pattern=r"FakeTool\s+(\S+)")
    assert pin.exe_sha256 == declared
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    argv = [str(wrapper), str(exchange.file("tool_script")),
            "--in", str(exchange.file("target_mesh")),
            "--out", str(attempt.path / inv.WORK_DIRECTORY / "out.obj"),
            "--board", str(attempt.path / inv.WORK_DIRECTORY / "out-board.png"),
            "--mode", "self-substitute", "--self", str(wrapper)]
    plan = inv.plan_invocation(
        tmp_path, attempt, pin, argv=argv, environment_allowlist=["SYSTEMROOT",
        "COMSPEC", "PATH", "PATHEXT", "TEMP", "TMP", "SYSTEMDRIVE"],
        inputs=["tool_script", "target_mesh"], outputs=OUTPUTS)

    receipt = inv.run_invocation(plan)
    document = receipt.document
    assert document["exit_code"] == 0, document
    assert (attempt.path / inv.WORK_DIRECTORY / "out.obj").is_file()
    exe = document["executable"]
    assert exe["sha256"] == declared
    assert exe["sha256_pre_run"] == declared
    assert exe["sha256_post_run"] != declared
    assert exe["sha256_post_run"] == sha256_file(wrapper)
    assert receipt.outcome == inv.REFUSED
    assert document["artifacts"] == []
    assert any("changed during the run" in r for r in document["refusals"])
    validate(document, "invocation_receipt")


def test_mutation_executable_removed_during_the_run_is_refused(tmp_path: Path):
    """No file to re-hash afterwards is a refusal, not a pass."""
    exchange, attempt, plan = _plan(tmp_path)
    original = inv._post_run_executable

    def vanished(plan_, refusals):
        return original(dataclasses.replace(
            plan_, executable=dataclasses.replace(
                plan_.executable, path=tmp_path / "gone.exe")), refusals)

    with mock.patch.object(inv, "_post_run_executable", vanished):
        receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.REFUSED
    assert receipt.document["executable"]["sha256_post_run"] is None
    assert any("could not be measured" in r for r in receipt.document["refusals"])


def test_mutation_executable_removed_between_prepare_and_invoke(tmp_path: Path):
    exchange = _exchange(tmp_path)
    fake_exe = tmp_path / "Tools" / "tool.exe"
    fake_exe.parent.mkdir()
    fake_exe.write_bytes(b"executable v1")
    pin = _pin(exchange, exe=fake_exe, required_version="1.2.3",
               version_pattern=r"FakeTool\s+(\S+)")
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    plan = inv.plan_invocation(
        tmp_path, attempt, pin,
        argv=[str(fake_exe), "--mode", "ok"], environment_allowlist=[],
        inputs=["tool_script"], outputs=OUTPUTS)
    fake_exe.unlink()
    with pytest.raises(DccContractError):
        inv.run_invocation(plan)
    assert not (plan.adapter_dir / inv.RECEIPT_NAME).exists()


def test_mutation_observed_version_must_match_the_pin_exactly(tmp_path: Path):
    """The hash matches and the program reports a different version;
    the pin wins and the main run never starts."""
    exchange, attempt, plan = _plan(
        tmp_path, pin_over={"required_version": "3.0.0"})
    with pytest.raises(DccContractError) as caught:
        inv.run_invocation(plan)
    assert "3.0.0" in str(caught.value) and PYTHON_VERSION in str(caught.value)
    assert not (plan.adapter_dir / inv.STDOUT_NAME).exists()


def test_mutation_an_input_changed_between_prepare_and_invoke_is_refused(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path)
    victim = exchange.file("target_mesh")
    victim.write_text("v 9 9 9\n", encoding="utf-8")
    with pytest.raises(DccContractError) as caught:
        inv.run_invocation(plan)
    assert "target_mesh" in str(caught.value) or "target.obj" in str(caught.value)
    assert not (plan.adapter_dir / inv.STDOUT_NAME).exists()


def test_mutation_the_input_manifest_changed_between_prepare_and_invoke(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path)
    text = exchange.manifest_path.read_text(encoding="utf-8")
    exchange.manifest_path.write_text(text.replace("lord-z-dcc-pilot", "lord-z-other"),
                                      encoding="utf-8")
    with pytest.raises(DccContractError):
        inv.run_invocation(plan)


def test_mutation_output_omission_is_refused_not_completed(tmp_path: Path):
    """Exit 0, nothing written. The exit code is not the verdict."""
    exchange, attempt, plan = _plan(tmp_path, "omit")
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.REFUSED
    assert receipt.document["exit_code"] == 0
    assert receipt.document["artifacts"] == []
    joined = " ".join(receipt.document["refusals"])
    assert "game_resolution_mesh" in joined and "candidate_board" in joined
    assert inv.is_success(receipt) is False
    assert inv.is_failure(receipt) is False
    validate(receipt.document, "invocation_receipt")


def test_mutation_a_partial_return_is_refused_whole(tmp_path: Path):
    """One of two declared outputs. The one that exists is not
    promoted to a success on its own."""
    exchange, attempt, plan = _plan(
        tmp_path, "ok", outputs={"game_resolution_mesh": "out.obj",
                                 "candidate_board": "out-board.png",
                                 "report": "report.json"})
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.REFUSED
    assert "report" in " ".join(receipt.document["refusals"])


def test_mutation_a_zero_byte_output_is_an_omission(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path, "empty-output")
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.REFUSED
    assert "game_resolution_mesh" in " ".join(receipt.document["refusals"])


def test_mutation_a_tool_written_receipt_is_ignored_and_refused(tmp_path: Path):
    """The tool exits 0, writes nothing, and writes its OWN receipt
    claiming COMPLETED at the adapter's receipt path. The adapter's
    receipt is the only receipt, and it says REFUSED."""
    exchange, attempt, plan = _plan(tmp_path, "forge")
    forged_path = plan.adapter_dir / inv.RECEIPT_NAME
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.REFUSED
    assert receipt.path == forged_path
    on_disk = json.loads(forged_path.read_text(encoding="utf-8"))
    assert on_disk["outcome"] == inv.REFUSED
    assert "forged" not in on_disk
    validate(on_disk, "invocation_receipt")
    joined = " ".join(on_disk["refusals"])
    assert "wrote" in joined and inv.ADAPTER_DIRECTORY in joined
    # the forgery is preserved as evidence, never read as a receipt
    quarantined = list((plan.adapter_dir / inv.TOOL_WRITTEN_DIRECTORY).iterdir())
    assert len(quarantined) == 1
    assert json.loads(quarantined[0].read_text(encoding="utf-8"))["forged"] is True


def test_mutation_a_stray_file_in_the_adapter_directory_is_refused(tmp_path: Path):
    """Every declared output exists AND the tool wrote where only the
    adapter may write. Containment beats a complete return."""
    exchange, attempt, plan = _plan(tmp_path, "stray")
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.REFUSED
    assert "notes.txt" in " ".join(receipt.document["refusals"])


def test_mutation_an_escape_path_in_argv_is_refused_at_plan_time(tmp_path: Path):
    """A path inside the repository but outside both the declared
    inputs and the attempt -- the exchange package itself."""
    exchange = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, exchange.manifest_path, "fake-tool", "a-1")
    for planted in (str(exchange.root / "planted.txt"),
                    "../../../exchange/planted.txt"):
        argv = _argv(exchange, attempt, "ok", "--escape-to", planted)
        with pytest.raises(DccContractError):
            inv.plan_invocation(tmp_path, attempt, _pin(exchange), argv=argv,
                                environment_allowlist=[],
                                inputs=["tool_script", "target_mesh"],
                                outputs=OUTPUTS)


def test_mutation_a_write_into_the_exchange_package_is_refused(tmp_path: Path):
    """The outputs are all present and correct; the tool ALSO found its
    own way to a file inside the immutable exchange. That is an output
    outside the attempt root and the whole run is refused."""
    exchange, attempt, plan = _plan(tmp_path, "escape-exchange")
    receipt = inv.run_invocation(plan)
    assert (exchange.root / "planted.txt").is_file(),         "the fixture must actually have escaped"
    assert receipt.outcome == inv.REFUSED
    assert "exchange" in " ".join(receipt.document["refusals"]).lower()
    assert inv.is_success(receipt) is False
    # the outputs it did produce are NOT promoted onto a REFUSED receipt:
    # the bytes stay in work/ as evidence and the artifact list is empty
    assert receipt.document["artifacts"] == []
    assert (plan.work_dir / "out.obj").is_file()
    validate(receipt.document, "invocation_receipt")


def test_mutation_a_tool_that_rewrites_its_input_is_refused(tmp_path: Path):
    """`--in` is a declared, digest-bound input. The tool produced every
    output and ALSO overwrote the input it was given."""
    exchange, attempt, plan = _plan(tmp_path, "rewrite-input")
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.REFUSED
    joined = " ".join(receipt.document["refusals"])
    assert "target_mesh" in joined or "target.obj" in joined


# ===================================================================
# reading it back
# ===================================================================

def test_verify_receipt_rehashes_every_artifact(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path)
    receipt = inv.run_invocation(plan)
    assert inv.verify_receipt(tmp_path, attempt.path)["outcome"] == inv.COMPLETED
    mesh = tmp_path / receipt.document["artifacts"][0]["path"]
    mesh.write_text("v 5 5 5\n", encoding="utf-8")
    with pytest.raises(DccContractError):
        inv.verify_receipt(tmp_path, attempt.path)


def test_verify_receipt_refuses_a_receipt_edited_after_the_fact(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path, "omit")
    receipt = inv.run_invocation(plan)
    document = dict(receipt.document, outcome=inv.COMPLETED)
    document.pop("refusals", None)
    receipt.path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(DccContractError):
        inv.verify_receipt(tmp_path, attempt.path)


def test_verify_receipt_refuses_a_missing_receipt(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path)
    with pytest.raises(DccContractError):
        inv.verify_receipt(tmp_path, attempt.path)


def test_verify_receipt_refuses_a_schema_invalid_receipt(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path)
    receipt = inv.run_invocation(plan)
    document = dict(receipt.document)
    document["argv"] = "python fake_tool.py"  # a shell string
    receipt.path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(DccContractError):
        inv.verify_receipt(tmp_path, attempt.path)


def test_a_pin_with_no_version_command_is_not_run_for_a_version(tmp_path: Path):
    """AutoRemesher 1.2.0 prints an empty version. Such a pin declares
    version_args = () and the invocation must NOT start the program bare
    (that opens its GUI); the receipt records the pin's label with
    version_evidence "digest" because the bytes, not stdout, identified it."""
    exchange, attempt, plan = _plan(tmp_path, pin_over={
        "version_args": (), "version_pattern": "", "required_version": "9.9.9"})
    receipt = inv.run_invocation(plan)
    assert receipt.outcome == inv.COMPLETED
    exe = receipt.document["executable"]
    assert exe["version"] == "9.9.9"
    assert exe["version_evidence"] == "digest"
    assert exe["sha256"] == exe["sha256_pre_run"] == exe["sha256_post_run"]
    validate(receipt.document, "invocation_receipt")


def test_a_pin_with_a_version_command_records_stdout_evidence(tmp_path: Path):
    exchange, attempt, plan = _plan(tmp_path)
    receipt = inv.run_invocation(plan)
    assert receipt.document["executable"]["version_evidence"] == "stdout"
