"""Shared test plumbing.

Three guarantees live here, and all three are about tests never lying.

**Blender-marked integration tests are skipped — never faked as
passing — when the pinned Blender executable is not present.**

**No test in this repository may reach the internet.** AF-C1 added a
provider that costs real money per call. From that moment, a test suite
that *can* open an outbound socket is a test suite that can bill Gary,
and "no test does that today" is not a property, it is a coincidence.
So the whole session runs with non-loopback connections blocked at the
socket layer. Loopback is untouched, because every provider lane proves
its HTTP behaviour against a mock server on ``127.0.0.1`` and a guard
that broke those tests would be switched off within the hour.

This is the second of two independent locks. The first is
``factory.generation.netguard``, which a provider calls before opening
a socket. They are deliberately not the same mechanism: the guard stops
calls this conftest never sees (a live run outside pytest), and this
conftest stops calls a future provider might make without asking the
guard.

**No test in this repository may write into finished evidence.** Two
tests did, every run: ``tests/unit/generation_meshy/test_artifacts.py``
rewrote ``builds/_agents/afgen-c1-transport/`` and
``tests/unit/generation_vault/test_evidence.py`` rewrote
``builds/_agents/afgen-c1-vault/``. Both lanes were finished, accepted
and integrated, and both ``result.json`` documents cite those files by
sha256. ``builds/`` is gitignored, so nothing in git could notice.

That is the same shape of argument as the network block, so it gets the
same shape of answer: a barrier over the whole class, installed for the
session, rather than two point fixes that leave the next lane free to
reintroduce it invisibly. ``tools/af/evidencebarrier.py`` blocks the
writes; ``tools/af/evidenceseal.py`` proves afterwards that nothing got
through, by recomputing a TRACKED seal over untracked bytes. The seal
check runs at session end and FAILS THE RUN, because a suite that
quietly rewrote accepted evidence and then reported green is precisely
the false green this repository keeps paying for.
"""

from __future__ import annotations

import json
import os
import re
import socket
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# tools/af/ is not an installed package; its modules are imported by
# basename with that directory on sys.path, the way the probe scripts
# and tests/unit/af/conftest.py already do it.
_TOOLS_AF = str(REPO_ROOT / "tools" / "af")
if _TOOLS_AF not in sys.path:
    sys.path.insert(0, _TOOLS_AF)

import evidencebarrier                                     # noqa: E402
import evidenceseal                                        # noqa: E402

#: Seals checked after every session. A seal that is absent is skipped,
#: never faked: the evidence it covers may simply not exist in this
#: checkout, which is normal in a fresh worktree.
_SEALS = ("docs/f1/af-f1-evidence-seal.json",
          "docs/wave1/zyvrax-wave1-evidence-seal.json")

_BARRIER: evidencebarrier.EvidenceBarrier | None = None

#: Anything not on this machine is refused for the duration of the run.
#: 127/8 is matched as a dotted-quad ADDRESS, never as a prefix: the
#: hostname ``127.example.com`` starts with "127." and resolves wherever
#: its owner points it.
_LOOPBACK_EXACT = frozenset({"::1", "localhost", "", "0.0.0.0"})
_IPV4_LOOPBACK_RE = re.compile(r"^127(?:\.\d{1,3}){3}$")

_REAL_SOCKET_CONNECT = socket.socket.connect
_REAL_SOCKET_CONNECT_EX = socket.socket.connect_ex
_REAL_CREATE_CONNECTION = socket.create_connection


class OutboundNetworkBlocked(RuntimeError):
    """A test tried to reach the network. That is always a bug here."""


def _host_of(address) -> str:
    if isinstance(address, (tuple, list)) and address:
        return str(address[0])
    return str(address)


def _is_loopback(address) -> bool:
    host = _host_of(address).strip().lower()
    if host.startswith("["):
        host = host[1:host.find("]")] if "]" in host else host[1:]
    return host in _LOOPBACK_EXACT or bool(_IPV4_LOOPBACK_RE.match(host))


def _refuse(address):
    raise OutboundNetworkBlocked(
        f"outbound connection to {_host_of(address)!r} was blocked: no test "
        f"in this repository may reach the internet. Paid provider calls are "
        f"proved against recorded fixtures and a loopback mock server. If a "
        f"test needs the real API, the test is wrong."
    )


def _guarded_connect(self, address):
    if not _is_loopback(address):
        _refuse(address)
    return _REAL_SOCKET_CONNECT(self, address)


def _guarded_connect_ex(self, address):
    if not _is_loopback(address):
        _refuse(address)
    return _REAL_SOCKET_CONNECT_EX(self, address)


def _guarded_create_connection(address, *args, **kwargs):
    if not _is_loopback(address):
        _refuse(address)
    return _REAL_CREATE_CONNECTION(address, *args, **kwargs)


_BASETEMP = None

# ---- native dependencies this host cannot load (tests/native_guard.py): excluded BEFORE collection imports them, refused at import for the whole run, reported as BLOCKED ----
_NATIVE = {"blocked": {}, "guard": None, "excluded": [], "cache": {}, "error": None, "preloaded": []}


def pytest_addoption(parser):
    parser.addoption("--fail-on-blocked-native", action="store_true", default=False,
                     help="exit non-zero when any test file was excluded, or any import refused, because a native dependency is declared blocked on this host")


class _BlockedNativeModule(pytest.Module):
    """a test file that would reach a blocked native module: collected as an EMPTY module, so it is never imported (this also covers a file named explicitly on the command
    line, which pytest's ignore hook does not see)"""

    def collect(self):
        return []


def pytest_pycollect_makemodule(module_path, parent):
    """a test file whose import would reach a blocked native module is not imported (a skip after the import is too late); it is listed as BLOCKED, never as passed"""
    if not _NATIVE["blocked"] or not module_path.name.startswith("test_"):
        return None
    import native_guard
    chain = native_guard.chain_to_blocked(module_path, _NATIVE["blocked"], REPO_ROOT, _NATIVE["cache"])
    if not chain:
        return None
    asked = [Path(str(a).split("::")[0]).resolve() for a in (parent.config.args or [])]     # listed only when this run asked for the file or a folder above it
    me = Path(module_path).resolve()
    if any(a == me or a in me.parents for a in asked) and all(e["file"] != chain[0] for e in _NATIVE["excluded"]):
        _NATIVE["excluded"].append({"file": chain[0], "module": chain[-1].split()[-1], "chain": chain})
    return _BlockedNativeModule.from_parent(parent, path=module_path)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    blocked, guard = _NATIVE["blocked"], _NATIVE["guard"]
    if _NATIVE["error"]:
        terminalreporter.write_sep("=", "BLOCKED NATIVE DEPENDENCIES: the host declaration could not be read", red=True)
        terminalreporter.write_line(_NATIVE["error"])
    if not blocked:
        return
    hits = sorted({(m, t or "(outside a test)") for m, t in (guard.hits if guard else [])})
    terminalreporter.write_sep("=", "BLOCKED NATIVE DEPENDENCIES (not run, NOT passed)", yellow=True)
    terminalreporter.write_line("declared blocked on this host: " + "; ".join("%s (%s)" % kv for kv in sorted(blocked.items())))
    if _NATIVE["preloaded"]:
        terminalreporter.write_line("WARNING: already imported before the guard was installed: " + ", ".join(_NATIVE["preloaded"]))
    terminalreporter.write_line("test files excluded before collection: %d" % len(_NATIVE["excluded"]))
    for e in sorted(_NATIVE["excluded"], key=lambda e: e["file"]):
        terminalreporter.write_line("  BLOCKED %s  <-  %s" % (e["file"], " -> ".join(e["chain"][1:])))
    terminalreporter.write_line("imports refused while running: %d" % len(hits))
    for m, t in hits:
        terminalreporter.write_line("  REFUSED import %s during %s" % (m, t))
    terminalreporter.write_line("These tests are unverified on this host. Nothing above counts as a pass.")
    report = os.environ.get("AF_BLOCKED_NATIVE_REPORT")
    if report:
        Path(report).write_text(json.dumps({"schema": "af-blocked-native-report/1", "blocked": blocked, "excluded_files": _NATIVE["excluded"],
                                            "refused_imports": [{"module": m, "during": t} for m, t in hits], "pytest_exitstatus": int(exitstatus)}, indent=1), encoding="utf-8")


def pytest_configure(config):
    global _BARRIER, _BASETEMP
    import native_guard
    try:
        _NATIVE["blocked"] = native_guard.blocked_modules(REPO_ROOT)
    except Exception as exc:  # noqa: BLE001 - what is blocked on this host cannot be established: stop HERE, before collection imports a single test module (review R1)
        raise pytest.UsageError("BLOCKED NATIVE DEPENDENCIES: the host declaration could not be established, so nothing is collected or imported. %s: %s"
                                % (type(exc).__name__, exc)) from exc
    _NATIVE["guard"], _NATIVE["preloaded"] = native_guard.install_guard(_NATIVE["blocked"])
    if not config.option.basetemp:   # retention policy 2026-10-14: test temp lives under Windows Temp and is removed at session end
        import tempfile
        _BASETEMP = tempfile.mkdtemp(prefix="pytest-af-", dir=tempfile.gettempdir())
        config.option.basetemp = _BASETEMP
    socket.socket.connect = _guarded_connect
    socket.socket.connect_ex = _guarded_connect_ex
    socket.create_connection = _guarded_create_connection
    _BARRIER = evidencebarrier.EvidenceBarrier(REPO_ROOT)
    _BARRIER.install()
    config.addinivalue_line(
        "markers",
        "blender: integration test that launches the real pinned Blender "
        "executable")
    config.addinivalue_line(
        "markers",
        "live_evidence: reads real artifacts under builds/, which git does "
        "not track; skipped when they are absent rather than failed")


def pytest_unconfigure(config):
    global _BARRIER, _BASETEMP
    if _NATIVE["guard"] is not None:
        import native_guard
        native_guard.remove_guard(_NATIVE["guard"])
    if _BASETEMP:
        import shutil
        shutil.rmtree(_BASETEMP, ignore_errors=True)
        _BASETEMP = None
    socket.socket.connect = _REAL_SOCKET_CONNECT
    socket.socket.connect_ex = _REAL_SOCKET_CONNECT_EX
    socket.create_connection = _REAL_CREATE_CONNECTION
    if _BARRIER is not None:
        _BARRIER.remove_barrier()
        _BARRIER = None


def pytest_sessionfinish(session, exitstatus):
    """Recompute every tracked seal, and fail the run if evidence moved.

    This runs at session end on purpose. An in-suite test could only
    prove the evidence was intact at the point pytest happened to
    collect it, and pytest orders by path -- so a check in
    ``tests/unit/af/`` would run long before the offenders in
    ``tests/unit/generation_*/`` and would have reported green through
    the entire defect this closes.
    """
    if _NATIVE["error"] or (session.config.getoption("--fail-on-blocked-native") and (_NATIVE["excluded"] or (_NATIVE["guard"] and _NATIVE["guard"].hits))):
        session.exitstatus = 1                    # an unreadable declaration always fails; exclusions fail the run when the caller asked for that
    violated = []
    for rel in _SEALS:
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        try:
            document = evidenceseal.load(path)
        except evidenceseal.EvidenceSealError as exc:
            violated.append({"seal": rel, "error": str(exc)})
            continue
        # ASK THE TREE, NOT THE SEAL. `present` inside the document
        # records what was true when the seal was TAKEN, in the main
        # checkout, where the evidence obviously existed. Reading that
        # flag here made a fresh worktree -- which has no builds/ at all
        # -- report 21 MISSING files and fail a run in which every test
        # passed. What matters is whether the namespaces are on disk
        # NOW.
        namespaces = document.get("namespaces", [])
        if not any((REPO_ROOT / ns["namespace"]).is_dir()
                   for ns in namespaces):
            # The sealed evidence is not in this checkout at all, which
            # is exactly what a fresh worktree looks like. Nothing to
            # compare, and absence is not a violation.
            continue
        problems = evidenceseal.verify(REPO_ROOT, document)
        if problems:
            violated.append({"seal": rel, "violations": problems})

    if not violated:
        return

    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_sep("=", "FINISHED EVIDENCE WAS MODIFIED", red=True)
        reporter.write_line(json.dumps(violated, indent=2))
        reporter.write_line(
            "This run changed bytes that a tracked seal recorded as "
            "accepted. builds/ is gitignored, so nothing else would have "
            "reported it. The run is failed regardless of test results.")
    session.exitstatus = 1


def _pinned_blender_exe() -> Path | None:
    config_path = REPO_ROOT / "config" / "factory.toml"
    try:
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        return Path(config["blender"]["exe"])
    except (OSError, tomllib.TOMLDecodeError, KeyError):
        return None


#: A live-fire install test actually puts software on this machine. It
#: runs only when someone has deliberately asked for it, the same way
#: the Blender integration tests run only when the pinned executable is
#: really there. Default-on would mean `pytest` installs Unity.
LIVE_INSTALL_ENV = "AF_LIVE_INSTALL"


def pytest_collection_modifyitems(config, items):
    from tools.af.slow_families import is_serial_only, is_slow
    for item in items:                       # order/selection only: the full serial run still includes them
        if is_slow(item.nodeid):
            item.add_marker(pytest.mark.slow)
        if is_serial_only(item.nodeid):
            item.add_marker(pytest.mark.serial_only)
    exe = _pinned_blender_exe()
    if exe is None or not exe.is_file():
        skip_blender = pytest.mark.skip(
            reason=f"pinned Blender executable not present ({exe}); integration tests are skipped, never faked"
        )
        for item in items:
            if "blender" in item.keywords:
                item.add_marker(skip_blender)

    if os.environ.get(LIVE_INSTALL_ENV) != "1":
        skip_live = pytest.mark.skip(
            reason=f"live-fire install tests are skipped unless "
                   f"{LIVE_INSTALL_ENV}=1; a normal test run must never "
                   f"install software on this machine"
        )
        for item in items:
            if "live_install" in item.keywords:
                item.add_marker(skip_live)


@pytest.fixture(autouse=True)
def _isolated_recipe_world(request):
    """Throw-away test repos carry no recipes, executables or coverage contract. Unless a test is marked
    `real_coverage` (it then builds a repo with the real recipes + coverage), plan/writer recipe resolution
    is replaced by a deterministic stand-in so iteration tests exercise THEIR subject, not the recipe world.
    The real fail-closed resolution is covered by tests/unit/chronicle/test_recipe_enforcement.py."""
    if request.node.get_closest_marker("real_coverage"):
        yield
        return
    try:
        from factory.chronicle import iteration as _it
    except Exception:
        yield
        return
    import hashlib as _h

    def _stub(repo_root, regions, text, acknowledged):
        body = {"regions": sorted(set(regions or [])), "text": text or "",
                "acknowledged": sorted(set(acknowledged or ()))}
        return {"resolved_from": body, "recipes": [],
                "coverage": {"coverage_sha256": "test-stub", "categories": [], "recipe_gaps": [], "acknowledged": []},
                "digest": _h.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}

    # set directly (not via monkeypatch): tests call monkeypatch.undo() mid-test and must keep this
    from factory.recipes import coverage as _cv
    real, real_stage = _it._resolve, _cv.require_stage_recipes

    def _recipes_only(repo_root, regions, text, acknowledged):
        from factory import recipes as _R
        found = _R.recipe_set(repo_root, regions=regions, text=text)
        found["resolved_from"]["acknowledged"] = []
        found["coverage"] = {"coverage_sha256": "test-stub", "categories": [], "recipe_gaps": [], "acknowledged": []}
        return found

    _it._resolve = _recipes_only if request.node.get_closest_marker("recipes_only_world") else _stub
    _cv.require_stage_recipes = lambda *a, **k: []
    yield
    _it._resolve, _cv.require_stage_recipes = real, real_stage


#: SR-13 (Gary, 2026-10-23): per-module temp cleanup. pytest keeps every tmp dir until the session ends, and about
#: two dozen modules clone or copy the repository (tests/integration/test_af_a0b_acceptance.py alone is ~14 GB: the
#: clone, its 4 GB .git and three candidate worktrees), so a full run exhausted the disk and produced ENOSPC errors
#: that were read as test failures. A directory a module created and left above this size is removed when that
#: module finishes. The size bound keeps small session-scoped fixtures untouched; it is test infrastructure only
#: and is applied identically to the HEAD and base checkouts being compared.
_MODULE_TEMP_RECLAIM_BYTES = 256 * 1024 * 1024


def _tree_bytes_over(path: Path, limit: int) -> bool:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                continue
            if total > limit:
                return True
    return False


def _force_rmtree(path: Path) -> None:
    import shutil
    import stat

    def _onerror(func, target, _exc):
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError:
            pass
    shutil.rmtree(path, onerror=_onerror)


@pytest.fixture(autouse=True, scope="module")
def _reclaim_large_module_temp(tmp_path_factory):
    base = Path(tmp_path_factory.getbasetemp())
    before = {p.name for p in base.iterdir()} if base.is_dir() else set()
    yield
    if not base.is_dir():
        return
    for entry in base.iterdir():
        if entry.name in before or not entry.is_dir():
            continue
        if _tree_bytes_over(entry, _MODULE_TEMP_RECLAIM_BYTES):
            _force_rmtree(entry)
