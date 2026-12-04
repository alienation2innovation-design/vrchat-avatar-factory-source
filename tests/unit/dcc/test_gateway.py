"""The typed DCC gateway: nine operations, nothing else, every one of
them a route into a module that already exists.

    capabilities  prepare  attempt  seal  verify  compare  ingest  status

Half of this file is NEGATIVE. The gateway is what an MCP facade or an
agent will be handed, so what it CANNOT do is the property under test:
no shell, no arbitrary code, no install, no sign-in, no purchase, no
terms acceptance, no `.blend` save, no promotion, no publishing, no
approval. Those are asserted against the operation TABLE rather than by
calling them, because a function that does not exist cannot be reached
by a caller that misspells its intent.

Every tool here is a fake driven through `sys.executable` in `tmp_path`;
`ingest` hands its authorization to a fake launcher and the assertions
check that the gateway itself never touched a `.blend`.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import platform
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from factory.dcc import adapter, attempts, gateway, ingest as ingest_mod
from factory.dcc import invocation as inv
from factory.dcc import wrap, zbrush
from factory.dcc.attempts import AttemptRecord, create_attempt
from factory.dcc.capabilities import ToolPin
from factory.dcc.exchange import build_exchange, sha256_file
from factory.dcc.model import DccContractError, ToolState

REPO_ROOT = Path(__file__).resolve().parents[3]
IS_WINDOWS = os.name == "nt"

PYTHON_VERSION = platform.python_version()
PYTHON_PATTERN = r"Python\s+(\S+)"

MISSION = "lord-z-phase-2"
LINEAGE = "lord-z-full-rebuild-v1"
PARENT = "b" * 64

FAKE_TOOL = r'''
import sys, pathlib
args = sys.argv[1:]
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default
mode = opt("--mode", "ok")
src, out, board = opt("--in"), opt("--out"), opt("--board")
if mode in ("ok", "other"):
    text = pathlib.Path(src).read_text(encoding="utf-8")
    extra = "v 0 1 0\n" if mode == "ok" else "v 0 2 0\n"
    pathlib.Path(out).write_text(text + extra, encoding="utf-8")
    pathlib.Path(board).write_bytes(b"PNG candidate board")
    sys.exit(0)
if mode == "interactive":
    pathlib.Path("operator-instruction.txt").write_text(
        "Open work/project.fake, place the landmarks, export to "
        "work/out.obj and work/out-board.png, then resume the attempt.",
        encoding="utf-8")
    sys.exit(75)
if mode == "omit":
    sys.exit(0)
if mode == "fail":
    sys.exit(2)
sys.exit(9)
'''

OUTPUTS = {"game_resolution_mesh": "out.obj", "candidate_board": "out-board.png"}
INPUTS = ("tool_script", "target_mesh")


# ------------------------------------------------------------ fixtures

def _operation(operation_id: str = "op-a") -> dict:
    return {
        "operation_id": operation_id,
        "avatar_id": "lord-z",
        "mission_id": MISSION,
        "lineage_id": LINEAGE,
        "candidate_id": "lord-z-dcc-pilot",
        "parent_candidate_sha256": PARENT,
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
    name = "registry-cleared.json" if cleared else "registry-research.json"
    path = tmp_path / name
    path.write_text(json.dumps(document, indent=2), encoding="utf-8",
                    newline="\n")
    return path


def _runner(argv):
    import subprocess
    return subprocess.run(list(argv), capture_output=True, text=True,
                          timeout=60, shell=False)


def _argv(exchange, record: AttemptRecord, mode: str = "ok") -> list:
    work = record.path / inv.WORK_DIRECTORY
    return [sys.executable, str(exchange.file("tool_script")),
            "--in", str(exchange.file("target_mesh")),
            "--out", str(work / "out.obj"),
            "--board", str(work / "out-board.png"),
            "--mode", mode]


def _spec(exchange, mode: str = "ok") -> gateway.InvocationSpec:
    return gateway.InvocationSpec(
        argv=lambda record: _argv(exchange, record, mode),
        outputs=OUTPUTS, inputs=INPUTS)


def _prepared(tmp_path: Path, mode: str = "ok", attempt_id: str = "a-1",
              exchange=None):
    exchange = exchange or _exchange(tmp_path)
    result = gateway.prepare(tmp_path, exchange.manifest_path, _pin(),
                             attempt_id=attempt_id,
                             invocation=_spec(exchange, mode))
    return exchange, tmp_path / result["attempt_path"]


def _sealed(tmp_path: Path, mode: str = "ok", attempt_id: str = "a-1",
            exchange=None, owners=("body", "eye")):
    exchange, attempt_root = _prepared(tmp_path, mode, attempt_id, exchange)
    gateway.attempt(tmp_path, attempt_root)
    gateway.seal(tmp_path, attempt_root, operator="test-operator",
                 topology_mode="PRESERVED",
                 authoring_note="Fake tool round trip.",
                 surface_owners=owners)
    return exchange, attempt_root


def _ready_probe(*, state=ToolState.READY, use_scope="EVALUATION_ONLY",
                 technology_id="fake-tool"):
    class _Observed:
        pass

    def probe(capability):
        observed = _Observed()
        observed.capability = capability
        observed.technology_id = technology_id
        observed.state = state
        observed.use_scope = use_scope
        observed.reasons = ()
        return observed

    return probe


def _live(**over) -> ingest_mod.LiveState:
    values = {
        "mission_id": MISSION,
        "lineage_id": LINEAGE,
        "parent_candidate_sha256": PARENT,
        "active_operation_ids": frozenset({"op-a"}),
        "mission_authority": ingest_mod.RESOLVED,
        "probe": _ready_probe(),
        "derived_from": ("a hand-built LiveState; tests only",),
    }
    values.update(over)
    return ingest_mod.LiveState(**values)


class _Launcher:
    """Records what it was handed and launches nothing."""

    def __init__(self, result=None):
        self.calls = []
        self.result = result if result is not None else {"launched": "fake"}

    def __call__(self, request):
        self.calls.append(request)
        return self.result


def _tree_digest(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): sha256_file(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


def _junction(link: Path, target: Path) -> None:
    if IS_WINDOWS:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:  # pragma: no cover - posix path of the same rule
        os.symlink(target, link, target_is_directory=True)


# ====================================================== the table

EXPECTED = ("capabilities", "prepare", "attempt", "render", "seal",
            "verify", "compare", "ingest", "status")

NEVER = ("run", "execute", "exec", "shell", "python", "eval", "install",
         "login", "sign_in", "signin", "purchase", "buy", "accept_terms",
         "save_blend", "open_blend", "promote", "publish", "approve",
         "shown", "human_test")


def test_the_operation_table_is_exactly_the_nine_names():
    assert tuple(gateway.OPERATIONS) == EXPECTED
    assert set(gateway.OPERATION_TABLE) == set(EXPECTED)
    for name in EXPECTED:
        assert callable(gateway.OPERATION_TABLE[name])
        assert gateway.OPERATION_TABLE[name] is getattr(gateway, name)


def test_no_public_function_exists_outside_the_table():
    """Not 'the forbidden names are absent' -- 'nothing else is present'.
    A gateway grows an execution channel by growing a function."""
    public = {
        name for name, member in inspect.getmembers(gateway, inspect.isfunction)
        if member.__module__ == gateway.__name__ and not name.startswith("_")
    }
    assert public == set(EXPECTED)


@pytest.mark.parametrize("name", NEVER)
def test_forbidden_operations_do_not_exist(name):
    assert name not in gateway.OPERATION_TABLE
    member = getattr(gateway, name, None)
    assert member is None or not callable(member), name


def test_the_gateway_is_host_side_only():
    source = Path(gateway.__file__).read_text(encoding="utf-8")
    for token in ("import bpy", "from bpy", "subprocess", "os.system",
                  "shutil.which", "Popen"):
        assert token not in source, token
    assert "bpy" not in sys.modules


# =================================================== capabilities

def test_capabilities_is_a_read_only_probe_that_starts_nothing(tmp_path: Path):
    result = gateway.capabilities(tmp_path, pins={"fake-tool": _pin()},
                                  registry_path=_registry(tmp_path))
    assert result["operation"] == "capabilities"
    assert result["changes_made"] is False
    assert result["ready_count"] == 0
    (row,) = result["tools"]
    assert row["capability"] == "fake-tool"
    assert row["state"] == ToolState.INSTALLED_UNVERIFIED.value
    assert row["executable_sha256"] == sha256_file(sys.executable)
    assert "what_this_is_not" in result


def test_capabilities_with_a_version_reader_runs_only_the_pinned_probe(tmp_path: Path):
    seen = []

    def recording(argv):
        seen.append(list(argv))
        return _runner(argv)

    result = gateway.capabilities(tmp_path, pins={"fake-tool": _pin()},
                                  registry_path=_registry(tmp_path),
                                  runner=recording)
    assert seen == [[sys.executable, "--version"]]
    assert result["ready_count"] == 1
    assert result["tools"][0]["state"] == ToolState.READY.value


def test_capabilities_refuses_a_shell_string_runner(tmp_path: Path):
    with pytest.raises(DccContractError):
        gateway.capabilities(tmp_path, pins={"fake-tool": _pin()},
                             registry_path=_registry(tmp_path),
                             runner="python --version")


# ======================================================== prepare

def test_prepare_opens_an_attempt_through_the_adapter(tmp_path: Path):
    exchange = _exchange(tmp_path)
    result = gateway.prepare(tmp_path, exchange.manifest_path, _pin(),
                             attempt_id="a-1", invocation=_spec(exchange))
    assert result["operation"] == "prepare"
    assert result["route"] == "adapter.prepare"
    assert result["changes_made"] is True
    assert result["attempt_id"] == "a-1"
    attempt_root = tmp_path / result["attempt_path"]
    assert (attempt_root / attempts.ATTEMPT_MANIFEST).is_file()
    assert (attempt_root / inv.ADAPTER_DIRECTORY / inv.PLAN_NAME).is_file()
    plan = inv.load_plan(tmp_path, attempt_root)
    assert plan.attempt.exchange_sha256 == sha256_file(exchange.manifest_path)
    assert list(plan.argv) == result["argv"]


def test_prepare_refuses_a_shell_string_for_argv(tmp_path: Path):
    exchange = _exchange(tmp_path)
    spec = gateway.InvocationSpec(
        argv=f"{sys.executable} tool.py --mode ok", outputs=OUTPUTS,
        inputs=INPUTS)
    with pytest.raises(DccContractError):
        gateway.prepare(tmp_path, exchange.manifest_path, _pin(),
                        attempt_id="a-1", invocation=spec)
    assert not (exchange.root.parent / "attempts").exists()


def test_prepare_refuses_a_string_where_a_typed_spec_is_expected(tmp_path: Path):
    exchange = _exchange(tmp_path)
    with pytest.raises(DccContractError):
        gateway.prepare(tmp_path, exchange.manifest_path, _pin(),
                        attempt_id="a-1",
                        invocation=f"{sys.executable} tool.py")
    assert not (exchange.root.parent / "attempts").exists()


def test_prepare_refuses_an_unattended_pin_without_an_invocation(tmp_path: Path):
    exchange = _exchange(tmp_path)
    with pytest.raises(DccContractError):
        gateway.prepare(tmp_path, exchange.manifest_path, _pin(),
                        attempt_id="a-1")


def test_prepare_refuses_an_exchange_outside_the_repository(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    exchange = _exchange(tmp_path)  # lives beside the repo, not inside it
    with pytest.raises(DccContractError):
        gateway.prepare(root, exchange.manifest_path, _pin(),
                        attempt_id="a-1", invocation=_spec(exchange))


def test_prepare_routes_an_interactive_capability_to_its_packet_writer(
        tmp_path: Path, monkeypatch):
    """The Wrap and ZBrush packet writers are existing modules; the
    gateway reaches them only for a READY pin and hands them nothing
    but the exchange, the attempt id and the operator."""
    exchange = _exchange(tmp_path)
    calls = []

    def fake_writer(repo_root, exchange_path, attempt_id, *, operator=None):
        calls.append((Path(repo_root), Path(exchange_path), attempt_id,
                      operator))
        record = create_attempt(repo_root, exchange_path, wrap.CAPABILITY,
                                attempt_id)
        return wrap.OperatorPacket(
            attempt=record, path=record.path / wrap.PACKET_NAME,
            instructions={"schema": wrap.PACKET_SCHEMA})

    monkeypatch.setattr(wrap, "prepare_wrap_attempt", fake_writer)
    pin = _pin(capability=wrap.CAPABILITY, mode="INTERACTIVE")
    result = gateway.prepare(
        tmp_path, exchange.manifest_path, pin, attempt_id="w-1",
        packet=gateway.PacketSpec(operator="gary"),
        registry_path=_registry(tmp_path), runner=_runner)
    assert result["route"] == "wrap.prepare_wrap_attempt"
    assert result["changes_made"] is True
    assert calls == [(tmp_path.resolve(), exchange.manifest_path, "w-1",
                      "gary")]


def test_prepare_does_not_write_a_packet_for_a_tool_that_is_not_ready(
        tmp_path: Path, monkeypatch):
    exchange = _exchange(tmp_path)
    called = []
    monkeypatch.setattr(wrap, "prepare_wrap_attempt",
                        lambda *a, **k: called.append(1))
    pin = _pin(capability=wrap.CAPABILITY, mode="INTERACTIVE")
    with pytest.raises(DccContractError) as caught:
        gateway.prepare(tmp_path, exchange.manifest_path, pin,
                        attempt_id="w-1", packet=gateway.PacketSpec(),
                        registry_path=_registry(tmp_path), runner=None)
    assert "READY" in str(caught.value)
    assert called == []


def test_prepare_refuses_a_packet_with_an_argument_vector(tmp_path: Path):
    exchange = _exchange(tmp_path)
    pin = _pin(capability=zbrush.CAPABILITY, mode="INTERACTIVE")
    with pytest.raises(DccContractError):
        gateway.prepare(tmp_path, exchange.manifest_path, pin,
                        attempt_id="z-1",
                        packet=gateway.PacketSpec(defect_brief="x"),
                        invocation=_spec(exchange),
                        registry_path=_registry(tmp_path), runner=_runner)


# ======================================================== attempt

def test_attempt_runs_the_prepared_plan_and_writes_the_receipt(tmp_path: Path):
    exchange, attempt_root = _prepared(tmp_path)
    result = gateway.attempt(tmp_path, attempt_root)
    assert result["operation"] == "attempt"
    assert result["route"] == "adapter.invoke"
    assert result["changes_made"] is True
    assert result["outcome"] == inv.COMPLETED
    assert result["is_success"] is True
    assert result["is_failure"] is False
    assert result["is_operator_action"] is False
    assert set(result["artifacts"]) == set(OUTPUTS)
    assert (tmp_path / result["receipt_path"]).is_file()


def test_attempt_reports_an_operator_handoff_as_neither_success_nor_failure(
        tmp_path: Path):
    exchange, attempt_root = _prepared(tmp_path, "interactive")
    result = gateway.attempt(tmp_path, attempt_root)
    assert result["outcome"] == inv.OPERATOR_ACTION_REQUIRED
    assert result["is_success"] is False
    assert result["is_failure"] is False
    assert result["is_operator_action"] is True
    assert "landmarks" in result["operator_instruction"]


def test_attempt_refuses_an_attempt_with_no_plan(tmp_path: Path):
    exchange = _exchange(tmp_path)
    record = create_attempt(tmp_path, exchange.manifest_path, "fake-tool",
                            "bare")
    with pytest.raises(DccContractError):
        gateway.attempt(tmp_path, record.path)


def test_attempt_refuses_a_second_run_of_the_same_attempt(tmp_path: Path):
    exchange, attempt_root = _prepared(tmp_path)
    gateway.attempt(tmp_path, attempt_root)
    with pytest.raises(DccContractError):
        gateway.attempt(tmp_path, attempt_root)


# =========================================================== seal

def test_seal_routes_a_completed_invocation_through_the_adapter(tmp_path: Path):
    exchange, attempt_root = _prepared(tmp_path)
    gateway.attempt(tmp_path, attempt_root)
    result = gateway.seal(tmp_path, attempt_root, operator="test-operator",
                          topology_mode="PRESERVED",
                          authoring_note="Fake tool round trip.")
    assert result["operation"] == "seal"
    assert result["route"] == "adapter.seal"
    assert result["changes_made"] is True
    sealed = tmp_path / result["return_path"]
    assert sealed == attempt_root / attempts.RETURN_MANIFEST
    document = json.loads(sealed.read_text(encoding="utf-8"))
    assert document["attempt_id"] == "a-1"
    assert {row["role"] for row in document["artifacts"]} == set(OUTPUTS)


def test_seal_refuses_an_operator_handoff(tmp_path: Path):
    exchange, attempt_root = _prepared(tmp_path, "interactive")
    gateway.attempt(tmp_path, attempt_root)
    with pytest.raises(DccContractError, match="OPERATOR_ACTION_REQUIRED"):
        gateway.seal(tmp_path, attempt_root, operator="x",
                     topology_mode="PRESERVED", authoring_note="y")
    assert not (attempt_root / attempts.RETURN_MANIFEST).exists()


def test_seal_refuses_a_file_list_for_an_adapter_attempt(tmp_path: Path):
    """The adapter seals what the invocation measured. A caller-supplied
    file list would slide other bytes in under the receipt."""
    exchange, attempt_root = _prepared(tmp_path)
    gateway.attempt(tmp_path, attempt_root)
    extra = tmp_path / "other.obj"
    extra.write_text("v 9 9 9\n", encoding="utf-8")
    with pytest.raises(DccContractError):
        gateway.seal(tmp_path, attempt_root, operator="x",
                     topology_mode="PRESERVED", authoring_note="y",
                     files={"game_resolution_mesh": extra})


def test_seal_routes_an_operator_return_through_attempts(tmp_path: Path):
    exchange = _exchange(tmp_path)
    record = create_attempt(tmp_path, exchange.manifest_path, wrap.CAPABILITY,
                            "w-1")
    out = tmp_path / "from-wrap"
    out.mkdir()
    mesh = out / "wrapped.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\n", encoding="utf-8")
    board = out / "candidate-front-clay.png"
    board.write_bytes(b"PNG candidate board")
    result = gateway.seal(tmp_path, record.path, operator="gary",
                          topology_mode="PRESERVED",
                          authoring_note="Wrapped the organic surface.",
                          files={"wrapped_organic_mesh": mesh,
                                 "candidate_board": board})
    assert result["route"] == "attempts.seal_return"
    document = json.loads((record.path / attempts.RETURN_MANIFEST)
                          .read_text(encoding="utf-8"))
    assert document["exchange_sha256"] == record.exchange_sha256
    assert document["tool"] == wrap.CAPABILITY


def test_seal_refuses_an_operator_return_reaching_outside_the_repository(
        tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    exchange = _exchange(root)
    record = create_attempt(root, exchange.manifest_path, wrap.CAPABILITY,
                            "w-1")
    outside = tmp_path / "escaped.obj"
    outside.write_text("v 0 0 0\n", encoding="utf-8")
    with pytest.raises(DccContractError):
        gateway.seal(root, record.path, operator="gary",
                     topology_mode="PRESERVED", authoring_note="n",
                     files={"wrapped_organic_mesh": outside})
    assert not record.return_manifest_path.exists()


# ========================================================= verify

def test_verify_re_reads_an_adapter_attempt(tmp_path: Path):
    exchange, attempt_root = _sealed(tmp_path)
    result = gateway.verify(tmp_path, attempt_root)
    assert result["operation"] == "verify"
    assert result["verdict"] == adapter.VERIFIED
    assert result["changes_made"] is False
    assert "adapter.verify" in result["routes"]
    assert result["artifacts_verified"] == len(OUTPUTS)
    assert "visual" in result["what_this_is_not"].lower()


def test_verify_refuses_a_tampered_return(tmp_path: Path):
    exchange, attempt_root = _sealed(tmp_path)
    returned = next((attempt_root / attempts.RETURN_DIRECTORY).glob("*.obj"))
    returned.write_text("v 9 9 9\n", encoding="utf-8")
    with pytest.raises(DccContractError):
        gateway.verify(tmp_path, attempt_root)


def test_verify_refuses_an_unsealed_attempt(tmp_path: Path):
    exchange, attempt_root = _prepared(tmp_path)
    gateway.attempt(tmp_path, attempt_root)
    with pytest.raises(DccContractError):
        gateway.verify(tmp_path, attempt_root)


def test_verify_routes_a_wrap_attempt_to_the_wrap_verifier(tmp_path: Path,
                                                            monkeypatch):
    exchange = _exchange(tmp_path)
    record = create_attempt(tmp_path, exchange.manifest_path, wrap.CAPABILITY,
                            "w-1")
    mesh = tmp_path / "wrapped.obj"
    mesh.write_text("v 0 0 0\n", encoding="utf-8")
    board = tmp_path / "candidate-front-clay.png"
    board.write_bytes(b"PNG candidate board")
    gateway.seal(tmp_path, record.path, operator="gary",
                 topology_mode="PRESERVED", authoring_note="n",
                 files={"wrapped_organic_mesh": mesh,
                        "candidate_board": board})
    calls = []

    def fake_verify(repo_root, attempt_path):
        calls.append((Path(repo_root), Path(attempt_path)))
        return {"verdict": wrap.VERDICT, "visual_approval": wrap.VISUAL_APPROVAL}

    monkeypatch.setattr(wrap, "verify_wrap_return", fake_verify)
    result = gateway.verify(tmp_path, record.path)
    assert calls == [(tmp_path.resolve(), record.path.resolve())]
    assert result["routes"] == ["wrap.verify_wrap_return"]
    assert result["checks"]["wrap.verify_wrap_return"]["verdict"] == wrap.VERDICT


# ======================================================== compare

def test_compare_diffs_two_sealed_returns_by_digest_and_changes_nothing(
        tmp_path: Path):
    exchange, first = _sealed(tmp_path, "ok", "a-1")
    _, second = _sealed(tmp_path, "other", "a-2", exchange=exchange)
    before = _tree_digest(tmp_path / "packages")

    result = gateway.compare(tmp_path, first, second)

    assert result["operation"] == "compare"
    assert result["changes_made"] is False
    assert result["same_exchange"] is True
    assert result["differ"] == ["game_resolution_mesh"]
    assert result["identical"] == ["candidate_board"]
    assert result["only_in_a"] == [] and result["only_in_b"] == []
    assert _tree_digest(tmp_path / "packages") == before
    assert "visual" in result["what_this_is_not"].lower()


def test_compare_refuses_an_unsealed_attempt(tmp_path: Path):
    exchange, first = _sealed(tmp_path, "ok", "a-1")
    _, second = _prepared(tmp_path, "ok", "a-2", exchange=exchange)
    with pytest.raises(DccContractError):
        gateway.compare(tmp_path, first, second)


def test_compare_refuses_a_tampered_return(tmp_path: Path):
    exchange, first = _sealed(tmp_path, "ok", "a-1")
    _, second = _sealed(tmp_path, "other", "a-2", exchange=exchange)
    tampered = next((second / attempts.RETURN_DIRECTORY).glob("*.obj"))
    tampered.write_text("v 9 9 9\n", encoding="utf-8")
    with pytest.raises(DccContractError):
        gateway.compare(tmp_path, first, second)


# ========================================================= status

def test_status_derives_the_phase_from_disk(tmp_path: Path):
    exchange, attempt_root = _prepared(tmp_path)
    prepared = gateway.status(tmp_path, attempt_root)
    assert prepared["operation"] == "status"
    assert prepared["changes_made"] is False
    assert prepared["phase"] == "PREPARED"
    assert prepared["has_plan"] is True
    assert prepared["has_receipt"] is False
    assert prepared["sealed"] is False

    gateway.attempt(tmp_path, attempt_root)
    invoked = gateway.status(tmp_path, attempt_root)
    assert invoked["phase"] == "INVOKED"
    assert invoked["receipt_outcome"] == inv.COMPLETED

    gateway.seal(tmp_path, attempt_root, operator="x",
                 topology_mode="PRESERVED", authoring_note="y")
    sealed = gateway.status(tmp_path, attempt_root)
    assert sealed["phase"] == "SEALED"
    assert sealed["sealed"] is True


def test_status_reports_an_open_attempt_with_nothing_bound(tmp_path: Path):
    exchange = _exchange(tmp_path)
    record = create_attempt(tmp_path, exchange.manifest_path, "fake-tool",
                            "bare")
    result = gateway.status(tmp_path, record.path)
    assert result["phase"] == "OPEN"
    assert result["has_plan"] is False and result["has_packet"] is False


def test_status_refuses_a_directory_that_is_not_an_attempt(tmp_path: Path):
    (tmp_path / "nothing").mkdir()
    with pytest.raises(DccContractError):
        gateway.status(tmp_path, tmp_path / "nothing")


# ========================================================= ingest

def test_ingest_authorizes_and_hands_the_launcher_the_importer(tmp_path: Path):
    exchange, attempt_root = _sealed(tmp_path)
    source = tmp_path / "source.blend"
    source.write_bytes(b"BLENDER-fake-source")
    source_digest = sha256_file(source)
    output = tmp_path / "out" / "candidate.blend"
    launcher = _Launcher()

    result = gateway.ingest(
        tmp_path, attempt_root / attempts.RETURN_MANIFEST, ingest_id="i-1",
        source_blend=source, output_blend=output, launcher=launcher,
        live_state=_live())

    assert result["operation"] == "ingest"
    assert result["route"] == "ingest.authorize_ingest -> launcher"
    assert result["changes_made"] is True
    assert result["use_scope"] == "EVALUATION_ONLY"
    assert set(result["forbidden_downstream"]) == {"unity", "publish",
                                                   "human_test"}
    (request,) = launcher.calls
    assert isinstance(request, gateway.IngestRequest)
    assert request.importer == gateway.IMPORTER
    assert request.importer.is_file()
    assert request.importer.name == "dcc_ingest.py"
    assert request.source_blend == source.resolve()
    assert request.output_blend == output.resolve()
    assert isinstance(request.authorization, ingest_mod.IngestAuthorization)
    written = json.loads(request.authorization_path.read_text(encoding="utf-8"))
    assert written["attempt_id"] == "a-1"
    assert written["return_sha256"] == sha256_file(
        attempt_root / attempts.RETURN_MANIFEST)
    assert written["surface_owners"] == ["body", "eye"]
    assert set(written["forbidden_downstream"]) == {"unity", "publish",
                                                    "human_test"}
    # the gateway itself opened no .blend and wrote no .blend
    assert not output.exists()
    assert sha256_file(source) == source_digest
    assert result["importer_receipt"] is None
    assert result["importer_receipt_present"] is False


def test_ingest_refuses_an_unverified_return_before_the_launcher(tmp_path: Path):
    exchange, attempt_root = _sealed(tmp_path)
    returned = next((attempt_root / attempts.RETURN_DIRECTORY).glob("*.obj"))
    returned.write_text("v 9 9 9\n", encoding="utf-8")
    source = tmp_path / "source.blend"
    source.write_bytes(b"x")
    launcher = _Launcher()
    with pytest.raises(DccContractError):
        gateway.ingest(tmp_path, attempt_root / attempts.RETURN_MANIFEST,
                       ingest_id="i-1", source_blend=source,
                       output_blend=tmp_path / "o.blend", launcher=launcher,
                       live_state=_live())
    assert launcher.calls == []
    assert not (attempt_root / "ingest").exists()


def test_ingest_refuses_an_attempt_with_no_sealed_return(tmp_path: Path):
    exchange, attempt_root = _prepared(tmp_path)
    gateway.attempt(tmp_path, attempt_root)
    source = tmp_path / "source.blend"
    source.write_bytes(b"x")
    launcher = _Launcher()
    with pytest.raises(DccContractError):
        gateway.ingest(tmp_path, attempt_root / attempts.RETURN_MANIFEST,
                       ingest_id="i-1", source_blend=source,
                       output_blend=tmp_path / "o.blend", launcher=launcher,
                       live_state=_live())
    assert launcher.calls == []


def test_ingest_refuses_while_repository_authority_is_unresolved(tmp_path: Path):
    """The only live producer, run against THIS repository, reports
    UNRESOLVED. The gateway does not get a different answer."""
    state = ingest_mod.live_state_from_repository(REPO_ROOT)
    assert state.mission_authority == ingest_mod.UNRESOLVED
    exchange, attempt_root = _sealed(tmp_path)
    source = tmp_path / "source.blend"
    source.write_bytes(b"x")
    launcher = _Launcher()
    # exactly as produced: refused
    with pytest.raises(ingest_mod.IngestRefused):
        gateway.ingest(tmp_path, attempt_root / attempts.RETURN_MANIFEST,
                       ingest_id="i-1", source_blend=source,
                       output_blend=tmp_path / "o.blend", launcher=launcher,
                       live_state=state)
    # with a probe that can answer for the fake tool, so every other
    # wall is down and the authority wall is the one named
    with_probe = replace(state, probe=_ready_probe())
    with pytest.raises(ingest_mod.IngestRefused) as caught:
        gateway.ingest(tmp_path, attempt_root / attempts.RETURN_MANIFEST,
                       ingest_id="i-2", source_blend=source,
                       output_blend=tmp_path / "o.blend", launcher=launcher,
                       live_state=with_probe)
    assert ingest_mod.UNRESOLVED in str(caught.value)
    assert launcher.calls == []
    assert not (attempt_root / gateway.INGEST_DIRECTORY).exists()


def test_ingest_without_a_live_state_uses_the_repository_producer_and_refuses(
        tmp_path: Path):
    exchange, attempt_root = _sealed(tmp_path)
    source = tmp_path / "source.blend"
    source.write_bytes(b"x")
    launcher = _Launcher()
    with pytest.raises(ingest_mod.IngestRefused):
        gateway.ingest(tmp_path, attempt_root / attempts.RETURN_MANIFEST,
                       ingest_id="i-1", source_blend=source,
                       output_blend=tmp_path / "o.blend", launcher=launcher)
    assert launcher.calls == []


def test_ingest_refuses_a_shell_string_as_a_launcher(tmp_path: Path):
    exchange, attempt_root = _sealed(tmp_path)
    source = tmp_path / "source.blend"
    source.write_bytes(b"x")
    with pytest.raises(DccContractError):
        gateway.ingest(tmp_path, attempt_root / attempts.RETURN_MANIFEST,
                       ingest_id="i-1", source_blend=source,
                       output_blend=tmp_path / "o.blend",
                       launcher="blender --background --python ingest.py",
                       live_state=_live())


def test_ingest_never_overwrites_an_existing_output_blend(tmp_path: Path):
    exchange, attempt_root = _sealed(tmp_path)
    source = tmp_path / "source.blend"
    source.write_bytes(b"x")
    output = tmp_path / "existing.blend"
    output.write_bytes(b"do not touch")
    launcher = _Launcher()
    with pytest.raises(DccContractError):
        gateway.ingest(tmp_path, attempt_root / attempts.RETURN_MANIFEST,
                       ingest_id="i-1", source_blend=source,
                       output_blend=output, launcher=launcher,
                       live_state=_live())
    assert launcher.calls == []
    assert output.read_bytes() == b"do not touch"


def test_ingest_reads_the_importer_receipt_only_if_the_launcher_left_one(
        tmp_path: Path):
    """A launcher's return value is not the importer's receipt."""
    exchange, attempt_root = _sealed(tmp_path)
    source = tmp_path / "source.blend"
    source.write_bytes(b"x")

    def leaves_receipt(request):
        request.receipt_path.parent.mkdir(parents=True, exist_ok=True)
        request.receipt_path.write_text(
            json.dumps({"stage": "dcc_ingest", "fake": True}),
            encoding="utf-8", newline="\n")
        return 0

    result = gateway.ingest(
        tmp_path, attempt_root / attempts.RETURN_MANIFEST, ingest_id="i-1",
        source_blend=source, output_blend=tmp_path / "o.blend",
        launcher=leaves_receipt, live_state=_live())
    assert result["importer_receipt_present"] is True
    assert result["importer_receipt"] == {"stage": "dcc_ingest", "fake": True}
    assert result["launcher_result"] == 0


def test_a_second_ingest_of_the_same_id_is_refused(tmp_path: Path):
    exchange, attempt_root = _sealed(tmp_path)
    source = tmp_path / "source.blend"
    source.write_bytes(b"x")
    common = dict(ingest_id="i-1", source_blend=source, live_state=_live())
    gateway.ingest(tmp_path, attempt_root / attempts.RETURN_MANIFEST,
                   output_blend=tmp_path / "one.blend", launcher=_Launcher(),
                   **common)
    launcher = _Launcher()
    with pytest.raises(DccContractError):
        gateway.ingest(tmp_path, attempt_root / attempts.RETURN_MANIFEST,
                       output_blend=tmp_path / "two.blend", launcher=launcher,
                       **common)
    assert launcher.calls == []


# ============================================== path containment

def _escapes(tmp_path: Path) -> list:
    return [tmp_path.parent / "elsewhere", Path("..") / "elsewhere",
            Path("builds") / ".." / ".." / "escaped"]


@pytest.mark.parametrize("index", range(3))
def test_status_verify_attempt_refuse_paths_outside_the_repository(
        tmp_path: Path, index: int):
    root = tmp_path / "repo"
    root.mkdir()
    escape = _escapes(root)[index]
    for operation in (gateway.status, gateway.verify, gateway.attempt):
        with pytest.raises(DccContractError):
            operation(root, escape)


@pytest.mark.parametrize("index", range(3))
def test_seal_and_compare_refuse_paths_outside_the_repository(
        tmp_path: Path, index: int):
    root = tmp_path / "repo"
    root.mkdir()
    exchange, sealed = _sealed(root)
    escape = _escapes(root)[index]
    with pytest.raises(DccContractError):
        gateway.seal(root, escape, operator="x", topology_mode="PRESERVED",
                     authoring_note="y")
    with pytest.raises(DccContractError):
        gateway.compare(root, escape, sealed)
    with pytest.raises(DccContractError):
        gateway.compare(root, sealed, escape)


@pytest.mark.parametrize("index", range(3))
def test_ingest_refuses_every_escaping_path(tmp_path: Path, index: int):
    root = tmp_path / "repo"
    root.mkdir()
    exchange, sealed = _sealed(root)
    source = root / "source.blend"
    source.write_bytes(b"x")
    escape = _escapes(root)[index]
    launcher = _Launcher()
    good = dict(ingest_id="i-1", launcher=launcher, live_state=_live())
    with pytest.raises(DccContractError):
        gateway.ingest(root, escape, source_blend=source,
                       output_blend=root / "o.blend", **good)
    with pytest.raises(DccContractError):
        gateway.ingest(root, sealed / attempts.RETURN_MANIFEST,
                       source_blend=escape, output_blend=root / "o.blend",
                       **good)
    with pytest.raises(DccContractError):
        gateway.ingest(root, sealed / attempts.RETURN_MANIFEST,
                       source_blend=source, output_blend=escape, **good)
    assert launcher.calls == []


def test_a_junction_inside_the_repository_is_refused(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    exchange, sealed = _sealed(root)
    outside = tmp_path / "outside"
    outside.mkdir()
    _junction(root / "link", outside)
    with pytest.raises(DccContractError):
        gateway.status(root, root / "link")
    _junction(root / "alias", sealed)
    with pytest.raises(DccContractError) as caught:
        gateway.status(root, root / "alias")
    assert "junction" in str(caught.value) or "symlink" in str(caught.value)


# ==================================================== every result

def test_every_result_says_what_it_changed_and_what_it_is_not(tmp_path: Path):
    exchange = _exchange(tmp_path)
    results = []
    results.append(gateway.capabilities(
        tmp_path, pins={"fake-tool": _pin()},
        registry_path=_registry(tmp_path)))
    results.append(gateway.prepare(tmp_path, exchange.manifest_path, _pin(),
                                   attempt_id="a-1",
                                   invocation=_spec(exchange)))
    attempt_root = tmp_path / results[-1]["attempt_path"]
    results.append(gateway.attempt(tmp_path, attempt_root))
    results.append(gateway.seal(tmp_path, attempt_root, operator="x",
                                topology_mode="PRESERVED",
                                authoring_note="y",
                                surface_owners=["body"]))
    results.append(gateway.verify(tmp_path, attempt_root))
    results.append(gateway.status(tmp_path, attempt_root))
    _, second = _sealed(tmp_path, "other", "a-2", exchange=exchange)
    results.append(gateway.compare(tmp_path, attempt_root, second))
    source = tmp_path / "source.blend"
    source.write_bytes(b"x")
    results.append(gateway.ingest(
        tmp_path, attempt_root / attempts.RETURN_MANIFEST, ingest_id="i-1",
        source_blend=source, output_blend=tmp_path / "o.blend",
        launcher=_Launcher(), live_state=_live()))

    assert [r["operation"] for r in results] == [
        "capabilities", "prepare", "attempt", "seal", "verify", "status",
        "compare", "ingest"]
    for result in results:
        assert isinstance(result["changes_made"], bool), result["operation"]
        text = result["what_this_is_not"].lower()
        for word in ("visual", "promot", "publish", "human"):
            assert word in text, (result["operation"], word)
        json.dumps(result)  # every result is a plain document
