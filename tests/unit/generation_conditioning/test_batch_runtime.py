"""The batch runtime script, checked WITHOUT torch.

`generate_batch.py` runs inside an isolated interpreter this test
process cannot import from: it imports torch and the upstream package
at module scope of `main()`, and neither exists here. So the properties
that matter are checked structurally, on its source, which is enough to
catch every one of the mistakes that would actually hurt:

* reseeding that is not per-request, which would make request k depend
  on request k-1 and quietly stop the batch being comparable to the
  control;
* loading the model inside the loop, which would delete the only reason
  this file exists;
* a failure in one request losing the records of the others;
* and the file drifting into a second owner of `generate.py`.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

RUNTIME = (Path(__file__).resolve().parents[3] / "factory" / "generation"
           / "providers" / "hunyuan" / "runtime")
BATCH = RUNTIME / "generate_batch.py"
ONESHOT = RUNTIME / "generate.py"


@pytest.fixture(scope="module")
def tree():
    return ast.parse(BATCH.read_text(encoding="utf-8"))


def _function(tree, name):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name}() is missing from generate_batch.py")


def _calls(node):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


def _call_names(node):
    names = []
    for call in _calls(node):
        if isinstance(call.func, ast.Attribute):
            names.append(call.func.attr)
        elif isinstance(call.func, ast.Name):
            names.append(call.func.id)
    return names


def test_the_batch_script_exists_beside_the_one_shot_one():
    """`runtime_env.run_script` resolves any script in this directory,
    so a new sibling needs no change to any existing file."""
    assert BATCH.is_file()
    assert ONESHOT.is_file()
    assert BATCH.parent == ONESHOT.parent


def test_it_does_not_import_the_one_shot_script(tree):
    """Duplication is correct here: `generate.py` is a stdin-driven
    script, not a library, and it runs under an interpreter that has
    torch while the factory's does not. Importing it would couple the
    control row to the experiment."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert "generate" != (node.module or "")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "generate"


def test_it_imports_nothing_from_the_factory(tree):
    """It runs in the isolated interpreter, which does not have the
    factory on its path and must never be given it."""
    for node in ast.walk(tree):
        module = getattr(node, "module", None)
        if isinstance(node, ast.ImportFrom) and module:
            assert not module.startswith("factory")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("factory")


def test_the_model_is_loaded_exactly_once_and_outside_the_loop(tree):
    """The entire reason this file exists. `from_pretrained` must appear
    in `main`, never in `run_one`."""
    main = _function(tree, "main")
    run_one = _function(tree, "run_one")
    assert _call_names(main).count("from_pretrained") == 1
    assert "from_pretrained" not in _call_names(run_one)
    # and the loop body must call run_one, not re-load
    loops = [n for n in ast.walk(main) if isinstance(n, ast.For)]
    assert any("run_one" in _call_names(loop) for loop in loops)


def test_each_request_is_reseeded(tree):
    """Without the reseed, request k inherits whatever RNG state
    request k-1 left behind, and a batch silently stops producing the
    same meshes as the same requests run singly."""
    run_one = _function(tree, "run_one")
    assert "manual_seed" in _call_names(run_one)
    main = _function(tree, "main")
    assert "manual_seed" not in _call_names(main)


def test_one_failure_cannot_lose_the_other_records(tree):
    """Each request is caught individually and every record is printed
    in the one reply."""
    run_one = _function(tree, "run_one")
    handlers = [n for n in ast.walk(run_one) if isinstance(n, ast.Try)]
    assert handlers, "run_one does not catch its own failures"
    source = BATCH.read_text(encoding="utf-8")
    assert 'out["records"].append(run_one(' in source


def test_it_exports_before_it_describes(tree):
    """Losing a generated mesh because a metadata call raised would
    throw away minutes of GPU time for a number nobody needed."""
    source = BATCH.read_text(encoding="utf-8")
    assert source.index('record["stage"] = "export"') < source.index(
        'record["stage"] = "describe"')


def test_it_refuses_cpu_and_never_claims_determinism():
    source = BATCH.read_text(encoding="utf-8")
    flat = " ".join(source.split())
    assert "not silently fall back to CPU" in flat
    assert "no CUDA device" in flat
    assert "back to CPU" in flat
    assert 'record["deterministic"] = False' in source
    assert "not deterministic" in flat


def test_duplicate_request_ids_are_refused():
    """Two requests writing one id would silently overwrite a record and
    make the ledger wrong in a way nothing downstream could detect."""
    source = BATCH.read_text(encoding="utf-8")
    assert "every request needs a unique id" in source


def test_load_and_generate_timings_are_both_recorded():
    source = BATCH.read_text(encoding="utf-8")
    assert 'out["load_seconds"]' in source
    assert 'record["generate_seconds"]' in source
    assert 'out["loads_avoided"]' in source
