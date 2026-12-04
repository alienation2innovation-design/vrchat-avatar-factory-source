"""Nested Lord Z writers: ONE transaction-coverage model, and a refusal
that actually runs.

At 04525dd5 `test_every_blend_writer_is_protected_or_classified` failed
on four nested writers --

    blender_scripts/authoring/lord_z/hand_integration.py
    blender_scripts/authoring/lord_z/wrist_corrected_candidate.py
    blender_scripts/authoring/lord_z/wrist_material_diagnostic.py
    blender_scripts/authoring/lord_z/wrist_geometry_diagnostic.py

-- and the delegated-dispatch census emptied coverage for EVERY nested
writer, because wrist_corrected_candidate (which produced candidate
d45eec0c) was not in the closed REGISTRY and imported the declared
leased helper render_common from outside a registered stage.

The four were not "unleased" in any sense that matters: three assert the
launcher's token through `common.transaction_owner`, and every
registered one runs only after `lord_z_component_stage.main()` has
asserted it. The census simply could not SEE that, because it credited a
nested writer only for the text `from factory.supervisor.lease import`.

The model now: a nested writer is PARENT-OWNED when `delegated_dispatch`
covers it (census.PARENT_OWNED_RULE). An unregistered one is not, stays
unleased, and fails the ratchet -- and at run time the real child-side
assertion refuses it without a token. Both halves are exercised here.
"""
from __future__ import annotations

import ast
import os
import pathlib
import sys
import types

import pytest

from factory.supervisor import census as C
from factory.supervisor import lease as L

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DISPATCHER = C.DELEGATED_DISPATCHER
NESTED = C.DELEGATED_NESTED_DIR

THE_FOUR = (
    NESTED + "hand_integration.py",
    NESTED + "wrist_corrected_candidate.py",
    NESTED + "wrist_material_diagnostic.py",
    NESTED + "wrist_geometry_diagnostic.py",
)

#: (module, callable) whose FIRST act is the child-side token assertion.
CHILD_ASSERTING = (
    ("wrist_corrected_candidate", "run_corrected_candidate"),
    ("wrist_material_diagnostic", "run_material_only"),
    ("wrist_geometry_diagnostic", "run_geometry_only"),
)


@pytest.fixture(scope="module")
def report():
    return C.delegated_dispatch(REPO_ROOT)


# ---------------------------------------------------------------------
# 1 - the census: the four are parent-owned, through the dispatcher only
# ---------------------------------------------------------------------

def test_the_dispatcher_census_has_no_problem(report):
    assert report["problems"] == [], report["problems"]
    assert report["dispatcher_covered"] is True
    assert report["dispatcher_asserts_first"] is True


def test_wrist_corrected_candidate_is_registered_exactly_as_integrated(report):
    registry = {(r["action"], r["component"]): (r["module"], r["callable"])
                for r in report["registry"]}
    assert registry[("wrist-corrected-candidate", "whole-character")] == (
        NESTED + "wrist_corrected_candidate.py", "run_corrected_candidate")
    text = (REPO_ROOT / DISPATCHER).read_text(encoding="utf-8")
    assert ("from blender_scripts.authoring.lord_z import "
            "wrist_corrected_candidate  # noqa: E402\n") in text
    assert ('    ("wrist-corrected-candidate", "whole-character"):\n'
            '        wrist_corrected_candidate.run_corrected_candidate,\n'
            ) in text


def test_the_four_are_parent_owned_and_not_unleased(report):
    owned = set(C.parent_owned_writers(REPO_ROOT, report=report))
    unleased = set(L.unleased_blend_writers(REPO_ROOT))
    for rel in THE_FOUR:
        assert rel in owned, rel
        assert rel not in unleased, rel


def test_the_four_are_not_excused_in_the_contract():
    """Parent ownership is PROVEN, so no contract row may also excuse
    them -- two answers for one module drift."""
    rows = L.write_path_classifications(REPO_ROOT)
    assert not set(THE_FOUR) & set(rows)


def test_the_contract_records_the_parent_owned_rule():
    import json
    contract = json.loads((REPO_ROOT / "contracts" / "pipeline"
                           / "blend-write-paths.json").read_text(encoding="utf-8"))
    assert contract["delegated_dispatch"]["parent_owned_rule"] == \
        C.PARENT_OWNED_RULE


def test_writers_owned_only_by_the_parent_are_named(report):
    """No second line of defence: registered, parent-owned, and the
    callable itself never asserts the token. hand_integration is one."""
    gap = set(report["parent_owned_without_child_assertion"])
    assert NESTED + "hand_integration.py" in gap
    for module, _ in CHILD_ASSERTING:
        assert NESTED + module + ".py" not in gap


def test_every_registered_callable_exists(report):
    """A registry entry naming a callable its module does not define
    makes the dispatcher raise AttributeError at IMPORT -- every Lord Z
    stage then fails before `main()` runs. That fails closed, so it is
    not a coverage hole, but it is a dispatcher nobody can launch."""
    assert report["registry_callables_missing"] == [], (
        "the committed dispatcher cannot be imported: "
        f"{report['registry_callables_missing']}")


# ---------------------------------------------------------------------
# 2 - negative fixtures on a mutated copy of the real dispatcher
# ---------------------------------------------------------------------

def _mutated(tmp_path, edit=None):
    text = (REPO_ROOT / DISPATCHER).read_text(encoding="utf-8")
    if edit:
        text = edit(text)
    (tmp_path / DISPATCHER).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / DISPATCHER).write_text(text, encoding="utf-8")
    (tmp_path / NESTED).mkdir(parents=True, exist_ok=True)
    tracked = [DISPATCHER]
    for path in sorted((REPO_ROOT / NESTED).glob("*.py")):
        (tmp_path / NESTED / path.name).write_text(
            path.read_text(encoding="utf-8"), encoding="utf-8")
        tracked.append(NESTED + path.name)
    contract = REPO_ROOT / "contracts" / "pipeline" / "blend-write-paths.json"
    (tmp_path / "contracts" / "pipeline").mkdir(parents=True, exist_ok=True)
    (tmp_path / "contracts" / "pipeline" / "blend-write-paths.json"
     ).write_text(contract.read_text(encoding="utf-8"), encoding="utf-8")
    return tracked


def _unregister_wrist_corrected(text):
    text = text.replace(
        "from blender_scripts.authoring.lord_z import "
        "wrist_corrected_candidate  # noqa: E402\n", "")
    return text.replace(
        '    ("wrist-corrected-candidate", "whole-character"):\n'
        '        wrist_corrected_candidate.run_corrected_candidate,\n', "")


def test_an_unregistered_nested_writer_is_not_parent_owned(tmp_path):
    """THE 04525dd5 SHAPE. Unregistered, the writer is uncovered, the
    census has problems, and a defective registry owns NOTHING."""
    tracked = _mutated(tmp_path, _unregister_wrist_corrected)
    rep = C.delegated_dispatch(tmp_path, tracked=tracked,
                               dispatcher_covered=True)
    assert NESTED + "wrist_corrected_candidate.py" in rep["uncovered"]
    assert any("wrist_corrected_candidate" in p for p in rep["problems"])
    assert C.parent_owned_writers(tmp_path, report=rep) == []


def test_a_dispatcher_that_reads_the_job_first_owns_nothing(tmp_path):
    def edit(text):
        old = ('    assert_inherited_transaction("lord_z_component_stage")\n'
               '    job = common.load_job(common.job_path_from_argv(argv))\n')
        assert old in text
        return text.replace(old, (
            '    job = common.load_job(common.job_path_from_argv(argv))\n'
            '    assert_inherited_transaction("lord_z_component_stage")\n'))
    tracked = _mutated(tmp_path, edit)
    rep = C.delegated_dispatch(tmp_path, tracked=tracked,
                               dispatcher_covered=True)
    assert rep["dispatcher_asserts_first"] is False
    assert C.parent_owned_writers(tmp_path, report=rep) == []


def test_a_launcher_that_cannot_reach_the_dispatcher_owns_nothing(tmp_path):
    tracked = _mutated(tmp_path)
    rep = C.delegated_dispatch(tmp_path, tracked=tracked,
                               dispatcher_covered=False)
    assert C.parent_owned_writers(tmp_path, report=rep) == []


def test_the_unmutated_copy_is_parent_owned(tmp_path):
    """POSITIVE CONTROL for the three mutations above."""
    tracked = _mutated(tmp_path)
    rep = C.delegated_dispatch(tmp_path, tracked=tracked,
                               dispatcher_covered=True)
    assert rep["problems"] == [], rep["problems"]
    assert set(THE_FOUR) <= set(C.parent_owned_writers(tmp_path, report=rep))


# ---------------------------------------------------------------------
# 3 - THE RUNTIME REFUSAL: the real child-side assertion, no census
# ---------------------------------------------------------------------

class _Recorder(types.ModuleType):
    """A stand-in `bpy`: records every attribute path that is CALLED, so
    the test can prove nothing was opened before the refusal."""

    def __init__(self, name, calls):
        super().__init__(name)
        self._calls = calls
        self._path = name

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        child = _Recorder(self._path + "." + attr, self._calls)
        return child

    def __call__(self, *a, **k):
        self._calls.append(self._path)
        return None


@pytest.fixture
def fake_blender(monkeypatch):
    calls: list = []
    for name in ("bpy", "bmesh", "mathutils"):
        monkeypatch.setitem(sys.modules, name, _Recorder(name, calls))
    return calls


def _callable(module, name):
    import importlib
    mod = importlib.import_module(f"blender_scripts.authoring.lord_z.{module}")
    return getattr(mod, name)


@pytest.mark.parametrize("module,name", CHILD_ASSERTING,
                         ids=[m for m, _ in CHILD_ASSERTING])
def test_a_direct_call_without_the_token_refuses_before_blender(
        module, name, fake_blender, monkeypatch, tmp_path):
    """Run by hand -- not through lb_qa, not through the dispatcher --
    the writer stops at the token assertion: LeaseError, no staging
    directory, no bpy call at all."""
    monkeypatch.delenv(L.TRANSACTION_ENV, raising=False)
    staging = tmp_path / "staging"
    job = {"staging": str(staging), "repo_root": str(tmp_path),
           "subject": {"path": str(tmp_path / "absent.blend")}}
    with pytest.raises(L.LeaseError):
        _callable(module, name)(job)
    assert fake_blender == [], fake_blender
    assert not staging.exists()


@pytest.mark.parametrize("module,name", CHILD_ASSERTING,
                         ids=[m for m, _ in CHILD_ASSERTING])
def test_with_the_token_the_same_call_passes_the_assertion(
        module, name, fake_blender, monkeypatch, tmp_path):
    """POSITIVE CONTROL. With an inherited token the assertion passes and
    the writer proceeds to its job -- here it stops on the fixture's
    absent subject, which proves the refusal above was the token and not
    a broken import or a malformed job."""
    monkeypatch.setenv(L.TRANSACTION_ENV, "lb_qa:lord_z_component_stage:1:x")
    job = {"staging": str(tmp_path / "staging"), "repo_root": str(tmp_path),
           "subject": {"path": str(tmp_path / "absent.blend")}}
    with pytest.raises(Exception) as caught:
        _callable(module, name)(job)
    assert not isinstance(caught.value, L.LeaseError), caught.value


def test_the_dispatcher_refuses_an_unregistered_key():
    """The dispatch site is a membership test on REGISTRY that RAISES,
    checked on the real source, since the committed dispatcher cannot be
    imported (see test_every_registered_callable_exists)."""
    tree = ast.parse((REPO_ROOT / DISPATCHER).read_text(encoding="utf-8"))
    dispatch = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "dispatch")
    guard = next(n for n in ast.walk(dispatch)
                 if isinstance(n, ast.If)
                 and isinstance(n.test, ast.Compare)
                 and isinstance(n.test.ops[0], ast.NotIn)
                 and getattr(n.test.comparators[0], "id", None) == "REGISTRY")
    assert isinstance(guard.body[0], ast.Raise)
