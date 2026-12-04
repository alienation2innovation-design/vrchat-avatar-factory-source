"""E0 authority is quarantined, and the obligation is not the lane's to declare.

TWO SEPARATE CLAIMS ARE PINNED HERE, and conflating them is what let the
first version of this repair be bypassed.

The first is that E0 authorizes nothing. Spec A5 required the E0
current-context resolver to be presented separately for approval BEFORE
it was implemented. It was implemented first. So until a durable ruling
exists, every E0 AUTHORITY path fails closed -- while every E0 EVIDENCE
path keeps working, because refusing to record what happened would
destroy the record, which is the precise failure quarantine exists to
prevent.

The second is that a lane cannot decide whether the quarantine applies to
it. `result.json` is written by the worker inside its own worktree, so the
`schema_version` there is a CLAIM. A lane that could relabel itself `/1`
would relabel itself out of the quarantine, and nothing would have
noticed. The obligation is therefore derived from the COMMITTED manifest,
which lives in the tracked tree the worker does not own.
"""
from __future__ import annotations

import ast
import inspect
import json
import textwrap
from pathlib import Path

import pytest

from factory.fidelity import e0quarantine
from factory.fidelity.identity import FidelityRefused

V1 = {"schema_version": "af-lane-result/1", "outcome": "DELIVERED"}
V2 = {"schema_version": "af-lane-result/2", "outcome": "DELIVERED"}


def _repo(tmp_path: Path, task_id: str, manifest_version: str,
          in_cutoff: bool) -> Path:
    root = tmp_path / "repo"
    (root / "agents" / "tasks").mkdir(parents=True, exist_ok=True)
    (root / "contracts" / "legacy").mkdir(parents=True, exist_ok=True)
    (root / "agents" / "tasks" / f"{task_id}.json").write_text(
        json.dumps({"schema_version": manifest_version, "task_id": task_id}),
        encoding="utf-8", newline="\n")
    cutoff = {"schema": "af-legacy-cutoff/1", "base_commit": "2be8e37",
              "tasks": {task_id: {"manifest_sha256": "a" * 64}} if in_cutoff
              else {}}
    (root / "contracts" / "legacy" / "tranche-1-cutoff.json").write_text(
        json.dumps(cutoff), encoding="utf-8", newline="\n")
    return root


def test_e0_authority_is_unavailable() -> None:
    assert e0quarantine.e0_authority_available() is False


def test_the_gate_has_no_supported_interface_to_change_it() -> None:
    """A flag is a switch, and a switch is a bypass.

    An earlier draft used a module-level `E0_DURABLE_APPROVAL` boolean.
    That is exactly a supported way to lift the quarantine at runtime,
    which makes the refusal advisory. Lifting it must mean editing a
    literal and committing that edit.
    """
    assert inspect.signature(
        e0quarantine.e0_authority_available).parameters == {}
    assert not hasattr(e0quarantine, "E0_DURABLE_APPROVAL")
    assert not any(name.lower().startswith(("set_", "enable_", "override_"))
                   for name in dir(e0quarantine))

    # SCAN THE CODE, NOT THE PROSE. A substring search over the raw source
    # matched the word "environment" in the function's own docstring and
    # failed a function whose body is `return False`. The claim being made
    # is about what the code READS, so the docstring is stripped and the
    # remaining statements are walked as a tree.
    tree = ast.parse(textwrap.dedent(
        inspect.getsource(e0quarantine.e0_authority_available)))
    function = tree.body[0]
    body = function.body[1:] if (
        isinstance(function.body[0], ast.Expr)
        and isinstance(function.body[0].value, ast.Constant)
        and isinstance(function.body[0].value.value, str)) else function.body
    assert [type(node).__name__ for node in body] == ["Return"], (
        "the gate must be a single literal return, not a computation")
    assert body[0].value.value is False
    read_names = {node.id for statement in body for node in ast.walk(statement)
                  if isinstance(node, ast.Name)}
    read_attrs = {node.attr for statement in body
                  for node in ast.walk(statement)
                  if isinstance(node, ast.Attribute)}
    assert not (read_names | read_attrs), (
        "the gate reads %s; it must read nothing at all"
        % sorted(read_names | read_attrs))


@pytest.mark.parametrize("name", ["AF_E0", "AF_E0_APPROVED", "E0",
                                  "AF_TEST_AUTHORITY_PROVIDER"])
def test_no_environment_variable_can_lift_the_quarantine(
        monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "1")
    assert e0quarantine.e0_authority_available() is False


@pytest.mark.parametrize("act", ["SPAWN", "ADOPT", "MAKE_CURRENT", "PROMOTE",
                                 "CLOSE_DEPENDENCY", "INTEGRATION_READY"])
def test_every_quarantined_act_refuses(act: str) -> None:
    assert act in e0quarantine.QUARANTINED_ACTS
    with pytest.raises(FidelityRefused, match="no durable approval"):
        e0quarantine.refuse_e0(act)


def test_collect_and_complete_are_not_quarantined_acts() -> None:
    """EVIDENCE IS NOT AUTHORITY, AND ONLY AUTHORITY IS QUARANTINED.

    A previous revision gated `_collect_evidence` and `finish`. That does
    not protect anybody from quarantined work; it deletes the only record
    that the work happened, because a lane's evidence lives in its
    worktree until something copies it out and `cleanup` removes
    worktrees.
    """
    assert "COLLECT" not in e0quarantine.QUARANTINED_ACTS
    assert "COMPLETE" not in e0quarantine.QUARANTINED_ACTS
    assert "FINISH" not in e0quarantine.QUARANTINED_ACTS


def test_the_refusal_names_the_spec_requirement() -> None:
    with pytest.raises(FidelityRefused) as caught:
        e0quarantine.refuse_e0("ADOPT")
    text = str(caught.value)
    assert "A5" in text
    assert "UNRESOLVED" in text
    assert "preserved and readable" in text


def test_the_obligation_comes_from_the_committed_manifest(
        tmp_path: Path) -> None:
    root = _repo(tmp_path, "alpha", "af-task-0.2.0", in_cutoff=False)
    assert e0quarantine.manifest_version(root, "alpha") == "af-task-0.2.0"


def test_a_relabelled_result_cannot_downgrade_an_e0_lane(
        tmp_path: Path) -> None:
    root = _repo(tmp_path, "alpha", "af-task-0.2.0", in_cutoff=False)
    assert e0quarantine.classify(root, "alpha", V1) == "MIXED_DOWNGRADED"


def test_a_relabelled_result_cannot_upgrade_a_legacy_lane(
        tmp_path: Path) -> None:
    root = _repo(tmp_path, "alpha", "af-task-0.1.0", in_cutoff=True)
    assert e0quarantine.classify(root, "alpha", V2) == "MIXED_DOWNGRADED"


def test_a_cutoff_bound_legacy_lane_is_legacy_cutoff(tmp_path: Path) -> None:
    root = _repo(tmp_path, "alpha", "af-task-0.1.0", in_cutoff=True)
    assert e0quarantine.classify(root, "alpha", V1) == "LEGACY_CUTOFF"


def test_a_new_legacy_lane_gets_no_compatibility(tmp_path: Path) -> None:
    """Legacy compatibility is bound to the tasks that ACTUALLY EXISTED.

    Without the cutoff, writing `af-task-0.1.0` into a brand-new manifest
    would buy the old behaviour forever -- which is a downgrade path with
    extra steps.
    """
    root = _repo(tmp_path, "alpha", "af-task-0.1.0", in_cutoff=False)
    assert e0quarantine.classify(root, "alpha", V1) == "LEGACY_UNBOUND_NEW"


def test_an_e0_lane_is_quarantined(tmp_path: Path) -> None:
    root = _repo(tmp_path, "alpha", "af-task-0.2.0", in_cutoff=False)
    assert e0quarantine.classify(root, "alpha", V2) == "E0_QUARANTINED"


def test_a_result_that_declares_nothing_does_not_escape_classification(
        tmp_path: Path) -> None:
    """A lane with no result at all is still governed by its manifest."""
    root = _repo(tmp_path, "alpha", "af-task-0.2.0", in_cutoff=False)
    assert e0quarantine.classify(root, "alpha", None) == "E0_QUARANTINED"


def test_a_missing_manifest_refuses_rather_than_defaulting(
        tmp_path: Path) -> None:
    root = _repo(tmp_path, "alpha", "af-task-0.1.0", in_cutoff=True)
    (root / "agents" / "tasks" / "alpha.json").unlink()
    with pytest.raises(FidelityRefused, match="no committed manifest"):
        e0quarantine.manifest_version(root, "alpha")


def test_an_unknown_manifest_schema_refuses(tmp_path: Path) -> None:
    """A schema file sits in agents/tasks/ too, and it is not a manifest."""
    root = _repo(tmp_path, "alpha", "af-task-9.9.9", in_cutoff=False)
    with pytest.raises(FidelityRefused, match="not a known task schema"):
        e0quarantine.manifest_version(root, "alpha")


def test_a_missing_cutoff_refuses_rather_than_admitting_everything(
        tmp_path: Path) -> None:
    root = _repo(tmp_path, "alpha", "af-task-0.1.0", in_cutoff=True)
    (root / "contracts" / "legacy" / "tranche-1-cutoff.json").unlink()
    with pytest.raises(FidelityRefused, match="no legacy cutoff"):
        e0quarantine.classify(root, "alpha", V1)
