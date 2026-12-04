"""The five-phase adapter contract, driven end to end by a fake CLI.

    probe -> prepare -> invoke -> seal -> verify

The tool is a Python script in `tmp_path` run through `sys.executable`,
so the suite passes on a machine with none of the ten adapter tools
present -- which is every machine this repository has. `probe` is the
existing read-only capability probe plus a measured executable digest;
`prepare` opens the attempt and binds the plan; `invoke` measures the
process and writes the receipt; `seal` and `verify` delegate to the
attempt module and add the receipt's own re-validation.

An interactive tool's `OPERATOR_ACTION_REQUIRED` runs through every
phase here too, and the assertions on it are the point: it is not a
failure, it is not a success, and it cannot be sealed as either.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import pytest

from factory.dcc import adapter
from factory.dcc import invocation as inv
from factory.dcc.attempts import AttemptRecord
from factory.dcc.capabilities import ToolPin
from factory.dcc.exchange import build_exchange, sha256_file
from factory.dcc.model import DccContractError, ToolState
from factory.dcc.schema import validate

PYTHON_VERSION = platform.python_version()
PYTHON_PATTERN = r"Python\s+(\S+)"

FAKE_TOOL = r'''
import sys, pathlib
args = sys.argv[1:]
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default
mode = opt("--mode", "ok")
src, out, board = opt("--in"), opt("--out"), opt("--board")
if mode == "ok":
    text = pathlib.Path(src).read_text(encoding="utf-8")
    pathlib.Path(out).write_text(text + "v 0 1 0\n", encoding="utf-8")
    pathlib.Path(board).write_bytes(b"PNG candidate board")
    sys.exit(0)
if mode == "interactive":
    pathlib.Path("operator-instruction.txt").write_text(
        "Open work/project.fake, place the landmarks, export to "
        "work/out.obj and work/out-board.png, then run `af dcc resume a-1`.",
        encoding="utf-8")
    sys.exit(75)
if mode == "omit":
    sys.exit(0)
if mode == "fail":
    sys.exit(2)
sys.exit(9)
'''


# ------------------------------------------------------------ fixtures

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
    return build_exchange(tmp_path, _operation(operation_id), [
        {"role": "tool_script", "source": tool},
        {"role": "target_mesh", "source": mesh},
        {"role": "target_board", "source": board},
    ], tmp_path / "packages" / operation_id / "exchange")


def _pin(**over) -> ToolPin:
    fields = dict(
        capability="fake-tool", configured=True, exe=Path(sys.executable),
        required_version=PYTHON_VERSION, version_args=("--version",),
        version_pattern=PYTHON_PATTERN, mode="UNATTENDED",
        use_scope="EVALUATION_ONLY", technology_id="fake-tool",
        exe_sha256=sha256_file(sys.executable))
    fields.update(over)
    if "exe" in over and "exe_sha256" not in over:
        # a fixture that pins another file declares THAT file's bytes
        exe = fields["exe"]
        fields["exe_sha256"] = (sha256_file(Path(exe))
                                if exe is not None and Path(exe).is_file()
                                else None)
    return ToolPin(**fields)


def _licence(status: str = "VERIFIED_PRIMARY_SOURCE") -> dict:
    block = {"license": "MIT", "status": status,
             "reviewed_by": "Lead (test fixture)",
             "retrieved_utc": "2026-09-19T00:00:00Z"}
    if status == "VERIFIED_PRIMARY_SOURCE":
        block["evidence_url"] = "https://example.invalid/LICENSE"
    if status == "NOT_APPLICABLE":
        block["license"] = None
    return block


def _registry(tmp_path: Path, *, cleared: bool = True) -> Path:
    record = {
        "technology_id": "fake-tool",
        "name": "Fake Tool",
        "source_url": "https://example.invalid/fake-tool",
        "pinned_version": PYTHON_VERSION,
        "classification": "SOURCE_AUTHORING",
        "code_license": _licence(),
        "model_license": _licence("NOT_APPLICABLE"),
        "dataset_license": _licence("NOT_APPLICABLE"),
        "dependency_licenses": [],
        "commercial_use": "yes",
        "redistribution": "Output only.",
        "attribution": "None required.",
        "contamination_risk": "NONE",
        "supported_os": ["Windows"],
        "role_in_factory": "Test fixture CLI.",
        "canonical_output_dependency": False,
        "adoption_status": "ACCEPTED",
        "evidence": [],
        "last_license_review": "2026-09-19",
        "permitted_use_scopes": ["EVALUATION_ONLY"],
    }
    if not cleared:
        record.update(adoption_status="RESEARCH", permitted_use_scopes=[],
                      code_license=_licence("UNVERIFIED"),
                      commercial_use="UNKNOWN", contamination_risk="UNKNOWN",
                      pinned_version=None)
    document = {"schema_version": "af-technology-registry/1",
                "title": "test fixture", "authored_by": "test",
                "authored_utc": "2026-09-19T00:00:00Z",
                "technologies": {"fake-tool": record}}
    path = tmp_path / ("registry-cleared.json" if cleared else "registry-research.json")
    path.write_text(json.dumps(document, indent=2), encoding="utf-8", newline="\n")
    return path


def _runner(argv):
    import subprocess
    return subprocess.run(list(argv), capture_output=True, text=True,
                          timeout=60, shell=False)


def _argv(exchange, attempt: AttemptRecord, mode: str = "ok") -> list:
    work = attempt.path / inv.WORK_DIRECTORY
    return [sys.executable, str(exchange.file("tool_script")),
            "--in", str(exchange.file("target_mesh")),
            "--out", str(work / "out.obj"),
            "--board", str(work / "out-board.png"),
            "--mode", mode]


OUTPUTS = {"game_resolution_mesh": "out.obj", "candidate_board": "out-board.png"}
INPUTS = ["tool_script", "target_mesh"]


def _prepare(tmp_path: Path, mode: str = "ok", attempt_id: str = "a-1",
             pin: ToolPin | None = None):
    exchange = _exchange(tmp_path)
    pin = pin or _pin()
    plan = adapter.prepare(
        tmp_path, exchange.manifest_path, pin, attempt_id=attempt_id,
        argv=lambda attempt: _argv(exchange, attempt, mode),
        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)
    return exchange, plan


def _seal(plan, receipt):
    return adapter.seal(plan, receipt, operator="test-operator",
                        topology_mode="PRESERVED",
                        authoring_note="Fake tool round trip.")


# ================================================================ probe

def test_probe_is_the_capability_probe_plus_a_measured_digest(tmp_path: Path):
    record = adapter.probe(_pin(), _registry(tmp_path), _runner)
    assert record.observation.state is ToolState.READY
    assert record.observation.observed_version == PYTHON_VERSION
    assert record.executable_sha256 == sha256_file(sys.executable)
    assert record.ready is True


def test_probe_refuses_an_unread_licence_and_measures_nothing(tmp_path: Path):
    record = adapter.probe(_pin(), _registry(tmp_path, cleared=False), _runner)
    assert record.observation.state is ToolState.LICENSE_ACTION_REQUIRED
    assert record.ready is False


def test_probe_reports_absent_with_no_digest(tmp_path: Path):
    pin = _pin(exe=tmp_path / "Tools" / "missing.exe")
    record = adapter.probe(pin, _registry(tmp_path), _runner)
    assert record.observation.state is ToolState.ABSENT
    assert record.executable_sha256 is None
    assert record.ready is False


def test_probe_reports_a_version_mismatch_and_is_not_ready(tmp_path: Path):
    record = adapter.probe(_pin(required_version="3.0.0"),
                           _registry(tmp_path), _runner)
    assert record.observation.state is ToolState.VERSION_MISMATCH
    assert record.ready is False


def test_probe_never_installs_or_fetches(tmp_path: Path, monkeypatch):
    """The probe starts exactly the pinned executable with the pin's
    version arguments and nothing else."""
    seen = []

    def recording(argv):
        seen.append(list(argv))
        return _runner(argv)

    adapter.probe(_pin(), _registry(tmp_path), recording)
    assert seen == [[sys.executable, "--version"]]


# ============================================================== prepare

def test_prepare_opens_an_attempt_and_writes_the_plan(tmp_path: Path):
    exchange, plan = _prepare(tmp_path)
    assert isinstance(plan, inv.InvocationPlan)
    assert plan.attempt.capability == "fake-tool"
    assert plan.attempt.exchange_sha256 == sha256_file(exchange.manifest_path)
    assert (plan.attempt.path / "attempt.json").is_file()
    assert (plan.adapter_dir / inv.PLAN_NAME).is_file()
    assert inv.load_plan(tmp_path, plan.attempt.path) == plan


def test_prepare_accepts_a_literal_argv_when_the_attempt_path_is_not_needed(tmp_path: Path):
    exchange = _exchange(tmp_path)
    plan = adapter.prepare(
        tmp_path, exchange.manifest_path, _pin(), attempt_id="a-1",
        argv=[sys.executable, str(exchange.file("tool_script")), "--mode", "omit"],
        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)
    assert plan.argv[-1] == "omit"


def test_prepare_refuses_an_unconfigured_pin_before_opening_an_attempt(tmp_path: Path):
    exchange = _exchange(tmp_path)
    pin = _pin(configured=False, exe=None, required_version=None,
               version_args=(), version_pattern="")
    with pytest.raises(DccContractError):
        adapter.prepare(tmp_path, exchange.manifest_path, pin, attempt_id="a-1", argv=["x"],
                        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)
    assert not (exchange.root.parent / "attempts").exists()


def test_prepare_refuses_a_shell_string(tmp_path: Path):
    exchange = _exchange(tmp_path)
    with pytest.raises(DccContractError):
        adapter.prepare(tmp_path, exchange.manifest_path, _pin(), attempt_id="a-1",
                        argv=f"{sys.executable} tool.py --mode ok",
                        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)


def test_prepare_refuses_a_pin_that_declares_no_executable_hash(tmp_path: Path):
    """The identity lives on the pin. A configured pin without one is
    refused before an attempt is opened."""
    exchange = _exchange(tmp_path)
    with pytest.raises(DccContractError) as caught:
        adapter.prepare(tmp_path, exchange.manifest_path, _pin(exe_sha256=None),
                        attempt_id="a-1", argv=lambda a: _argv(exchange, a),
                        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)
    assert "exe_sha256" in str(caught.value)
    assert not (exchange.root.parent / "attempts").exists()


def test_prepare_takes_no_executable_hash_from_a_caller(tmp_path: Path):
    """No keyword exists for it. A caller cannot override the pin."""
    exchange = _exchange(tmp_path)
    with pytest.raises(TypeError):
        adapter.prepare(tmp_path, exchange.manifest_path, _pin(), attempt_id="a-1",
                        executable_sha256=sha256_file(sys.executable),
                        argv=lambda a: _argv(exchange, a),
                        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)
    assert not (exchange.root.parent / "attempts").exists()


def test_prepare_refuses_a_pin_whose_declared_hash_is_not_the_bytes(tmp_path: Path):
    """Same path, different program: refused at prepare, no attempt."""
    exchange = _exchange(tmp_path)
    with pytest.raises(DccContractError) as caught:
        adapter.prepare(tmp_path, exchange.manifest_path, _pin(exe_sha256="0" * 64),
                        attempt_id="a-1", argv=lambda a: _argv(exchange, a),
                        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)
    assert "sha256 mismatch" in str(caught.value)
    assert not (exchange.root.parent / "attempts").exists()


def test_probe_reports_declared_measured_and_whether_they_agree(tmp_path: Path):
    record = adapter.probe(_pin(), registry_path=_registry(tmp_path))
    assert record.executable_sha256 == sha256_file(sys.executable)
    assert record.declared_sha256 == sha256_file(sys.executable)
    assert record.identity == "MATCH"
    wrong = adapter.probe(_pin(exe_sha256="0" * 64), registry_path=_registry(tmp_path))
    assert wrong.identity == "MISMATCH"
    assert wrong.ready is False
    assert wrong.observation.state.value == "REFUSED"
    assert any("identity mismatch" in r for r in wrong.observation.reasons)


def test_prepare_refuses_a_floating_version(tmp_path: Path):
    exchange = _exchange(tmp_path)
    with pytest.raises(DccContractError):
        adapter.prepare(tmp_path, exchange.manifest_path,
                        _pin(required_version=">=3.12"), attempt_id="a-1",
                        argv=lambda a: _argv(exchange, a),
                        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)


def test_prepare_refuses_a_tampered_exchange(tmp_path: Path):
    exchange = _exchange(tmp_path)
    exchange.file("target_mesh").write_text("v 9 9 9\n", encoding="utf-8")
    with pytest.raises(DccContractError):
        adapter.prepare(tmp_path, exchange.manifest_path, _pin(), attempt_id="a-1",
                        argv=lambda a: _argv(exchange, a),
                        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)


def test_a_retry_is_a_new_attempt_id(tmp_path: Path):
    exchange, first = _prepare(tmp_path, attempt_id="a-1")
    with pytest.raises(DccContractError):
        adapter.prepare(tmp_path, exchange.manifest_path, _pin(), attempt_id="a-1",
                        argv=lambda a: _argv(exchange, a),
                        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)
    second = adapter.prepare(
        tmp_path, exchange.manifest_path, _pin(), attempt_id="a-2",
        argv=lambda a: _argv(exchange, a),
        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)
    assert second.attempt.path != first.attempt.path


# =============================================== the whole contract

def test_a_fake_tool_completes_a_sealed_and_verified_attempt(tmp_path: Path):
    record = adapter.probe(_pin(), _registry(tmp_path), _runner)
    assert record.ready

    exchange, plan = _prepare(tmp_path)
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.COMPLETED
    validate(receipt.document, "invocation_receipt")

    sealed = _seal(plan, receipt)
    assert sealed == plan.attempt.return_manifest_path
    return_doc = json.loads(sealed.read_text(encoding="utf-8"))
    assert return_doc["exchange_sha256"] == plan.attempt.exchange_sha256
    assert return_doc["attempt_id"] == "a-1"
    assert return_doc["tool"] == "fake-tool"
    assert return_doc["tool_version"] == PYTHON_VERSION
    assert {row["role"] for row in return_doc["artifacts"]} == set(OUTPUTS)
    assert return_doc["review_images"]

    report = adapter.verify(tmp_path, plan.attempt.path)
    assert report.verdict == adapter.VERIFIED
    assert report.attempt_id == "a-1"
    assert report.outcome == inv.COMPLETED
    assert report.artifacts_verified == len(OUTPUTS)
    # the sealed return carries the SAME bytes the invocation produced
    by_role = {row["role"]: row["sha256"] for row in receipt.document["artifacts"]}
    for row in return_doc["artifacts"]:
        assert row["sha256"] == by_role[row["role"]]


def test_invoke_reloads_the_plan_from_disk_when_given_the_attempt(tmp_path: Path):
    """Interactive tools span processes; the second process has only
    the attempt path."""
    exchange, plan = _prepare(tmp_path)
    receipt = adapter.invoke(inv.load_plan(tmp_path, plan.attempt.path))
    assert receipt.outcome == inv.COMPLETED


# ============================================ OPERATOR_ACTION_REQUIRED

def test_operator_action_required_is_neither_failure_nor_success(tmp_path: Path):
    exchange, plan = _prepare(tmp_path, "interactive")
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.OPERATOR_ACTION_REQUIRED
    assert receipt.document["exit_code"] == inv.OPERATOR_ACTION_EXIT_CODE
    assert inv.is_operator_action(receipt) is True
    assert inv.is_success(receipt) is False
    assert inv.is_failure(receipt) is False
    instruction = receipt.document["operator_instruction"]
    for word in ("work/project.fake", "landmarks", "work/out.obj",
                 "af dcc resume a-1"):
        assert word in instruction
    validate(receipt.document, "invocation_receipt")


def test_operator_action_required_cannot_be_sealed_as_a_return(tmp_path: Path):
    exchange, plan = _prepare(tmp_path, "interactive")
    receipt = adapter.invoke(plan)
    with pytest.raises(DccContractError) as caught:
        _seal(plan, receipt)
    message = str(caught.value)
    assert "OPERATOR_ACTION_REQUIRED" in message
    assert "not a failure" in message and "not" in message
    assert not plan.attempt.return_manifest_path.exists()


def test_operator_action_required_is_not_a_verified_attempt(tmp_path: Path):
    exchange, plan = _prepare(tmp_path, "interactive")
    adapter.invoke(plan)
    with pytest.raises(DccContractError):
        adapter.verify(tmp_path, plan.attempt.path)


def test_a_failed_run_cannot_be_sealed(tmp_path: Path):
    exchange, plan = _prepare(tmp_path, "fail")
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.FAILED
    with pytest.raises(DccContractError):
        _seal(plan, receipt)


def test_a_refused_run_cannot_be_sealed(tmp_path: Path):
    exchange, plan = _prepare(tmp_path, "omit")
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.REFUSED
    with pytest.raises(DccContractError):
        _seal(plan, receipt)


def test_seal_refuses_a_receipt_from_a_different_attempt(tmp_path: Path):
    exchange, plan_a = _prepare(tmp_path, attempt_id="a-1")
    receipt_a = adapter.invoke(plan_a)
    plan_b = adapter.prepare(
        tmp_path, exchange.manifest_path, _pin(), attempt_id="a-2",
        argv=lambda a: _argv(exchange, a),
        environment_allowlist=[], inputs=INPUTS, outputs=OUTPUTS)
    with pytest.raises(DccContractError):
        _seal(plan_b, receipt_a)


# =============================================================== verify

def test_verify_refuses_a_returned_artifact_changed_after_sealing(tmp_path: Path):
    exchange, plan = _prepare(tmp_path)
    receipt = adapter.invoke(plan)
    _seal(plan, receipt)
    victim = next(plan.attempt.return_directory.glob("*.obj"))
    victim.write_text("v 5 5 5\n", encoding="utf-8")
    with pytest.raises(DccContractError):
        adapter.verify(tmp_path, plan.attempt.path)


def test_verify_refuses_a_return_whose_bytes_are_not_the_invocations(tmp_path: Path):
    """return.json and the file agree with EACH OTHER, and neither
    agrees with the receipt: a different file was slid into the return
    and the manifest rewritten to match. The receipt is the measurement
    of what the tool produced, and the return must carry those bytes."""
    exchange, plan = _prepare(tmp_path)
    receipt = adapter.invoke(plan)
    sealed = _seal(plan, receipt)
    victim = next(plan.attempt.return_directory.glob("*.obj"))
    victim.write_text("v 5 5 5\nsubstituted\n", encoding="utf-8")
    document = json.loads(sealed.read_text(encoding="utf-8"))
    for row in document["artifacts"]:
        if row["path"].endswith(".obj"):
            row["sha256"] = sha256_file(victim)
            row["bytes"] = victim.stat().st_size
    sealed.write_text(json.dumps(document, indent=2), encoding="utf-8")
    with pytest.raises(DccContractError) as caught:
        adapter.verify(tmp_path, plan.attempt.path)
    assert "receipt" in str(caught.value).lower()


def test_verify_refuses_an_edited_receipt(tmp_path: Path):
    exchange, plan = _prepare(tmp_path)
    receipt = adapter.invoke(plan)
    _seal(plan, receipt)
    document = dict(receipt.document, exit_code=1)
    receipt.path.write_text(json.dumps(document), encoding="utf-8")
    # the receipt still validates and still re-hashes; the return still
    # verifies -- but the receipt is not COMPLETED-consistent any more
    with pytest.raises(DccContractError):
        adapter.verify(tmp_path, plan.attempt.path)


def test_verify_refuses_an_attempt_with_no_return(tmp_path: Path):
    exchange, plan = _prepare(tmp_path)
    adapter.invoke(plan)
    with pytest.raises(DccContractError):
        adapter.verify(tmp_path, plan.attempt.path)


def test_verify_refuses_an_attempt_with_no_receipt(tmp_path: Path):
    exchange, plan = _prepare(tmp_path)
    with pytest.raises(DccContractError):
        adapter.verify(tmp_path, plan.attempt.path)


# ============================================================ the phases

def test_the_contract_names_exactly_five_phases():
    assert adapter.PHASES == ("probe", "prepare", "invoke", "seal", "verify")
    for phase in adapter.PHASES:
        assert callable(getattr(adapter, phase))


def test_the_adapter_is_host_side_only():
    """No bpy, no shell. The receipt is a measurement, not a launch."""
    import inspect
    for module in (adapter, inv):
        source = inspect.getsource(module)
        assert "import bpy" not in source
        assert "from bpy" not in source
        assert "shell=True" not in source
        assert "os.system" not in source
