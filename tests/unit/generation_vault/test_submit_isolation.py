"""A download failure must be STRUCTURALLY incapable of reaching submit.

This is the wave's whole point restated for one lane. Re-downloading is
free and self-loops, so the vault is the module most likely to acquire a
"just retry the whole thing" helper six weeks from now — and the day
that helper can be pointed at a POST is the day a duplicate paid
generation happens.

So the guarantee is checked three ways, weakest to strongest:

  * behavioural — a tripwire driver whose ``submit`` raises, driven
    through every failure path this lane has;
  * structural — the vault vaults a candidate through a driver object
    that has **no submit method at all**;
  * static — the source of the two owned modules is parsed, and it
    contains no reference to a submit attribute and no retry loop.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
from pathlib import Path

import pytest

from factory.generation import provenance as P
from factory.generation import vault as V
from factory.generation.remote_contract import RemoteState

from . import support
from .provenance_support import make_provenance_factory
from .support import (
    RecordingDriver,
    Served,
    TripwireDriver,
    item,
    loopback_server,
    snapshot,
)

OWNED_MODULES = (V, P)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------
# Static: the source itself
# ---------------------------------------------------------------------


def _code_strings(tree: ast.AST) -> list[str]:
    """Every attribute and name in the module, docstrings excluded.

    Docstrings are excluded deliberately: this module's prose has to be
    able to say the word "submit" in order to explain why the code never
    does, and a check that forbade the explanation would be a check that
    forbade documenting the rule.
    """
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            found.append(node.attr)
        elif isinstance(node, ast.Name):
            found.append(node.id)
        elif isinstance(node, ast.keyword) and node.arg:
            found.append(node.arg)
    return found


@pytest.mark.parametrize("module", OWNED_MODULES,
                         ids=lambda m: m.__name__)
def test_no_owned_module_names_a_submit_attribute(module):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    offenders = [name for name in _code_strings(tree)
                 if "submit" in name.lower()]
    assert offenders == [], (
        f"{module.__name__} refers to {offenders}. The vault must not be "
        f"able to reach the paid call even by accident")


@pytest.mark.parametrize("module", OWNED_MODULES,
                         ids=lambda m: m.__name__)
def test_no_owned_module_defines_a_generic_retry_helper(module):
    """No shared retry helper that could ever be pointed at a POST.

    Retrying a download in this design is *the caller calling
    ``vault_candidate`` again*. There is deliberately no loop inside to
    repurpose.
    """
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    defined = [node.name for node in ast.walk(tree)
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    offenders = [name for name in defined
                 if any(word in name.lower()
                        for word in ("retry", "backoff", "reattempt"))]
    assert offenders == [], offenders


@pytest.mark.parametrize("module", OWNED_MODULES,
                         ids=lambda m: m.__name__)
def test_no_owned_module_imports_a_provider_package(module):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any("providers" in name for name in imported), imported


def test_the_vault_never_calls_reveal_on_a_secret():
    """``.reveal()`` is greppable on purpose and an audit counts it.

    The vault reveals exactly one thing and it is a URL, at the instant
    the request is made. It never reveals a Secret: it does not have
    one, and it does not build an Authorization header.
    """
    source = Path(V.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    reveal_sites = [node for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "reveal"]
    assert len(reveal_sites) == 1, \
        f"{len(reveal_sites)} reveal() call sites; expected exactly one"
    assert "url.reveal()" in source

    provenance_source = Path(P.__file__).read_text(encoding="utf-8")
    provenance_tree = ast.parse(provenance_source)
    assert not [node for node in ast.walk(provenance_tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "reveal"]


# ---------------------------------------------------------------------
# Structural: the narrowed driver
# ---------------------------------------------------------------------


def test_the_narrowed_driver_exposes_only_the_two_free_methods():
    driver = TripwireDriver(snapshots=[snapshot()], plans=[[]])
    narrowed = V.RetrieveOnly(driver)
    assert hasattr(narrowed, "retrieve")
    assert hasattr(narrowed, "download_plan")
    assert not hasattr(narrowed, "submit")
    # __slots__, so there is no instance dict holding the driver either.
    assert not hasattr(narrowed, "__dict__")
    assert set(V.RetrieveOnly.__slots__) == {
        "_retrieve", "_download_plan", "provider_name", "calls"}


def test_a_driver_without_a_submit_method_vaults_perfectly(layout, fetcher,
                                                           mesh_glb):
    """If the vault can complete through an object with no way to spend,
    then no vault code path can spend."""
    driver = RecordingDriver(snapshots=[snapshot()], plans=[[]])
    assert not hasattr(driver, "submit")

    with loopback_server({"/model.glb": Served(mesh_glb)}) as base:
        driver.plans = [[item(base, "/model.glb", name="candidate.glb",
                              kind="mesh", expected_sha256=_sha(mesh_glb))]]
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, provenance_factory=make_provenance_factory())

    assert outcome.state is RemoteState.VAULTED, outcome.reasons


def test_a_driver_missing_a_free_method_is_refused_before_anything_happens(
        layout):
    class Useless:
        provider_name = "useless"

    with pytest.raises(V.VaultRefused) as excinfo:
        V.vault_candidate(driver=Useless(), remote_task_id="t",
                          layout=layout)
    assert "callable retrieve()" in str(excinfo.value)


# ---------------------------------------------------------------------
# Behavioural: the tripwire, through every failure path
# ---------------------------------------------------------------------


def test_repeated_download_failures_never_touch_the_paid_call(layout,
                                                              fetcher,
                                                              mesh_glb):
    """The dangerous case is not the happy path. It is the tenth retry
    at 3am after a flapping CDN."""
    served = Served(b"wrong bytes" * 50)
    with loopback_server({"/model.glb": served}) as base:
        plan = [item(base, "/model.glb", name="candidate.glb", kind="mesh",
                     expected_sha256=_sha(mesh_glb))]
        driver = TripwireDriver(snapshots=[snapshot()], plans=[plan])
        state = RemoteState.SUCCEEDED_REMOTE
        for _ in range(10):
            outcome = V.vault_candidate(
                driver=driver, remote_task_id="task-abc", layout=layout,
                fetcher=fetcher, entry_state=state,
                provenance_factory=make_provenance_factory())
            state = outcome.state
            assert state is RemoteState.SUCCEEDED_DOWNLOAD_PENDING

    assert driver.retrieve_calls == ["task-abc"] * 10
    assert served.hits == 10


@pytest.mark.parametrize("break_it", ["expired", "empty_plan", "corrupt_glb",
                                      "server_gone"])
def test_every_failure_path_leaves_submit_untouched(layout, fetcher,
                                                    mesh_glb, break_it):
    now = 1_800_000_000_000
    if break_it == "expired":
        driver = TripwireDriver(snapshots=[snapshot(expires_ms=now - 1)],
                                plans=[[]])
        expected = RemoteState.ASSETS_EXPIRED
        routes = {}
    elif break_it == "empty_plan":
        driver = TripwireDriver(snapshots=[snapshot()], plans=[[]])
        expected = RemoteState.FAILED_LOCAL
        routes = {}
    elif break_it == "corrupt_glb":
        broken = support.build_glb()[:-96]
        routes = {"/model.glb": Served(broken)}
        driver = TripwireDriver(snapshots=[snapshot()], plans=[[]])
        expected = RemoteState.FAILED_LOCAL
    else:
        routes = {}
        driver = TripwireDriver(snapshots=[snapshot()], plans=[[]])
        expected = RemoteState.SUCCEEDED_DOWNLOAD_PENDING

    with loopback_server(routes) as base:
        if break_it == "corrupt_glb":
            driver.plans = [[item(base, "/model.glb", name="candidate.glb",
                                  kind="mesh")]]
        elif break_it == "server_gone":
            driver.plans = [[item(base, "/nowhere.glb", name="candidate.glb",
                                  kind="mesh")]]
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-abc", layout=layout,
            fetcher=fetcher, now_ms=now,
            provenance_factory=make_provenance_factory())

    assert outcome.state is expected, outcome.reasons
    # The tripwire raises AssertionError on submit; reaching here at all
    # means it was never called.
    assert driver.submitted == 0


def test_the_tripwire_actually_trips():
    """Positive control: an instrument that cannot fire proves nothing."""
    driver = TripwireDriver(snapshots=[snapshot()], plans=[[]])
    with pytest.raises(AssertionError) as excinfo:
        driver.submit(object())
    assert "wave C1 exists to make impossible" in str(excinfo.value)


def test_vault_candidate_takes_no_parameter_that_could_carry_a_submitter():
    signature = inspect.signature(V.vault_candidate)
    assert "submit" not in " ".join(signature.parameters)
    assert inspect.Parameter.VAR_KEYWORD not in \
        {p.kind for p in signature.parameters.values()}
