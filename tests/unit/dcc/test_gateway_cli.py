"""`tools/af/dcc.py` and `factory dcc gateway` -- the nine verbs are the
gateway's nine, dispatched through its table, and nothing else.

THE CLI ADDS NO OPERATION. Every handler looks its verb up in
`gateway.OPERATION_TABLE`; a handler that called a gateway function by
attribute would still be inside the table, but one that called anything
else would not, and the source is read to prove neither happens.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
from pathlib import Path

import pytest

from factory.cli import main as factory_main
from factory.dcc import gateway
from factory.dcc.model import DccContractError

REPO_ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = REPO_ROOT / "tools" / "af" / "dcc.py"


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("af_dcc_under_test", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------- the verbs


def test_the_verbs_are_exactly_the_gateway_operations(cli):
    assert cli.command_names() == gateway.OPERATIONS
    assert tuple(cli.HANDLERS) == gateway.OPERATIONS
    parser = cli.build_parser()
    actions = [a for a in parser._actions if hasattr(a, "choices")
               and a.choices and a.dest == "command"]
    assert set(actions[0].choices) == set(gateway.OPERATIONS)


def test_every_handler_dispatches_through_the_table_and_nothing_else():
    text = LAUNCHER.read_text(encoding="utf-8")
    tree = ast.parse(text)
    handlers = {n.name: n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name.startswith("_run_")}
    assert set(handlers) == {f"_run_{op}" for op in gateway.OPERATIONS}
    for name, fn in handlers.items():
        verb = name[len("_run_"):]
        subscripts = [n for n in ast.walk(fn) if isinstance(n, ast.Subscript)
                      and isinstance(n.value, ast.Attribute)
                      and n.value.attr == "OPERATION_TABLE"]
        assert len(subscripts) == 1, f"{name} must index OPERATION_TABLE once"
        assert subscripts[0].slice.value == verb
        # no `gateway.<something>(` call that bypasses the table
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and isinstance(node.func.value, ast.Name) \
                    and node.func.value.id == "gateway":
                assert node.func.attr in ("PacketSpec", "InvocationSpec"), \
                    f"{name} calls gateway.{node.func.attr} directly"


@pytest.mark.parametrize("banned", [
    "run", "execute", "exec", "shell", "python", "eval", "install", "login",
    "sign-in", "purchase", "buy", "accept-terms", "save-blend", "promote",
    "publish", "upload", "approve", "shown", "human-test"])
def test_no_forbidden_verb_exists(cli, banned):
    assert banned not in cli.command_names()
    text = LAUNCHER.read_text(encoding="utf-8")
    assert not re.search(rf'add_parser\(\s*"{re.escape(banned)}"', text)


def test_no_approval_shaped_verb_at_all(cli):
    for name in cli.command_names():
        assert "approv" not in name and "shown" not in name


# ---------------------------------------------------------- exit codes


def test_no_verb_is_a_usage_error(cli, capsys):
    assert cli.main([]) == 2
    capsys.readouterr()


def test_a_gateway_refusal_is_exit_one_with_the_reason(cli, capsys):
    code = cli.main(["status", "no-such-attempt", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["refused"] is True
    assert payload["layer"] == "gateway"
    assert "not an attempt" in payload["reason"]
    assert "Gary judges appearance" in payload["what_this_is_not"]


def test_a_path_outside_the_repository_is_refused(cli, capsys, tmp_path):
    outside = tmp_path / "attempt"
    outside.mkdir()
    (outside / "attempt.json").write_text("{}", encoding="utf-8")
    code = cli.main(["status", str(outside), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["refused"] is True


def test_capabilities_exits_one_when_nothing_is_ready(cli, capsys):
    code = cli.main(["capabilities", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["operation"] == "capabilities"
    assert payload["ready_count"] == 0
    assert payload["changes_made"] is False
    assert payload["started_anything"] is False


# ------------------------------------------------------------- prepare


def test_an_unpinned_capability_is_refused_before_anything_opens(
        cli, capsys, tmp_path):
    code = cli.main(["prepare", "not-a-tool", str(tmp_path / "x.json"),
                     "--attempt", "a1", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert "not pinned" in payload["reason"]
    assert list(tmp_path.iterdir()) == []


def test_a_spec_with_a_key_outside_the_closed_set_is_refused(cli, tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"argv": ["x"], "outputs": {"r": "o.obj"},
                                "shell": "rm -rf /"}), encoding="utf-8")
    with pytest.raises(DccContractError, match="outside the closed set"):
        cli._invocation_spec(str(spec))


@pytest.mark.parametrize("key", ["executable_sha256", "exe_sha256", "sha256"])
def test_a_spec_that_declares_an_executable_digest_is_a_caller_override(
        cli, tmp_path, key):
    """Refused BY NAME, with the reason, not as a generic unknown key:
    the identity is declared once, in the pin file."""
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({key: "0" * 64, "argv": ["x"],
                                "outputs": {"r": "o.obj"}}), encoding="utf-8")
    with pytest.raises(DccContractError, match="never taken from a caller"):
        cli._invocation_spec(str(spec))
    assert key not in cli.SPEC_KEYS
    assert "executable_sha256" not in cli.SPEC_KEYS


def test_a_spec_whose_argv_is_a_command_line_is_refused(cli, tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"argv": "tool --in a --out b",
                                "outputs": {"r": "o.obj"}}), encoding="utf-8")
    with pytest.raises(DccContractError, match="not an argument vector"):
        cli._invocation_spec(str(spec))


def test_a_spec_missing_its_required_keys_is_refused(cli, tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"argv": ["x"]}), encoding="utf-8")
    with pytest.raises(DccContractError, match="missing"):
        cli._invocation_spec(str(spec))


def test_a_well_formed_spec_becomes_an_invocation_spec(cli, tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"argv": ["--in", "a", "--out", "b"],
                                "outputs": {"mesh": "work/out.obj"},
                                "timeout_s": 30}), encoding="utf-8")
    value = cli._invocation_spec(str(spec))
    assert isinstance(value, gateway.InvocationSpec)
    assert list(value.argv) == ["--in", "a", "--out", "b"]
    assert value.timeout_s == 30
    assert not hasattr(value, "executable_sha256")


def test_role_files_are_role_equals_path(cli):
    assert cli._role_files([]) is None
    assert cli._role_files(["mesh=a.obj", "report=r.json"]) == {
        "mesh": "a.obj", "report": "r.json"}
    with pytest.raises(DccContractError, match="ROLE=PATH"):
        cli._role_files(["mesh"])


# -------------------------------------------------------------- ingest


def test_the_launcher_refuses_any_script_but_the_importer(cli, tmp_path):
    """Before it locates Blender and before it takes the lease."""
    request = gateway.IngestRequest(
        repo_root=REPO_ROOT, importer=tmp_path / "other.py",
        authorization_path=tmp_path / "authorization.json",
        authorization=None, source_blend=tmp_path / "s.blend",
        output_blend=tmp_path / "o.blend", receipt_path=tmp_path / "r.json")
    with pytest.raises(DccContractError, match="nothing else"):
        cli._leased_importer_launcher(request, timeout_s=1)


def test_the_launcher_names_the_gateway_importer(cli):
    assert cli.IMPORTER.resolve() == gateway.IMPORTER.resolve()


def test_ingest_refuses_an_unsealed_return_without_starting_blender(
        cli, capsys, tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(cli, "_leased_importer_launcher",
                        lambda *a, **k: started.append(1))
    code = cli.main(["ingest", str(REPO_ROOT / "README.md"),
                     "--ingest-id", "i1", "--source-blend", "s.blend",
                     "--output-blend", "o.blend", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["refused"] is True
    assert started == []


# ---------------------------------------------------- factory dcc gateway


def test_factory_dcc_gateway_routes_to_the_launcher(capsys):
    code = factory_main(["dcc", "gateway", "capabilities", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["operation"] == "capabilities"


def test_factory_dcc_gateway_with_no_operation_is_usage(capsys):
    assert factory_main(["dcc", "gateway"]) == 2
    capsys.readouterr()
