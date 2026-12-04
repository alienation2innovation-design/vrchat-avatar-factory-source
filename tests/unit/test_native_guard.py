"""tests/native_guard.py: a native dependency declared blocked on this host is kept out of collection and refused at import, and is reported, never passed.
Made-up module names only; nothing native is imported here."""
import importlib
import json
import sys

import pytest

from tests import native_guard as NG

BLOCKED = {"af_fake_native": "fixture"}


def _tree(tmp_path, files):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return tmp_path


def test_a_host_declares_what_is_blocked_and_an_unreadable_declaration_is_an_error(tmp_path, monkeypatch):
    assert NG.blocked_modules(tmp_path, {NG.ENV: "pymeshlab, numba"}) == {"pymeshlab": "declared in " + NG.ENV, "numba": "declared in " + NG.ENV}
    assert NG.blocked_modules(tmp_path, {NG.ENV: ""}) == {}                                          # explicitly nothing
    hf = tmp_path / "builds" / "_host" / "blocked-native.json"
    monkeypatch.setattr(NG, "host_file", lambda repo=None, environ=None: hf)
    assert NG.blocked_modules(tmp_path, {}) == {}                                                    # no declaration: nothing is excluded on this host
    hf.parent.mkdir(parents=True)
    hf.write_text(json.dumps({"modules": {"pymeshlab": "blocked by policy"}}), "utf-8")
    assert NG.blocked_modules(tmp_path, {}) == {"pymeshlab": "blocked by policy"}
    hf.write_text("{broken", "utf-8")
    with pytest.raises(NG.HostDeclarationError):
        NG.blocked_modules(tmp_path, {})
    hf.write_text(json.dumps({"modules": ["pymeshlab"]}), "utf-8")
    with pytest.raises(NG.HostDeclarationError):
        NG.blocked_modules(tmp_path, {})


@pytest.mark.parametrize("source", [
    "import af_fake_native\n",
    "from af_fake_native.sub import thing\n",
    "import pytest\npytest.importorskip('af_fake_native')\n",                                        # the c007 case: a skip that imports first
    "import importlib\nM = importlib.import_module('af_fake_native.core')\n",
    "def test_x():\n    import af_fake_native\n",                                                    # the test file's own functions run, so the whole file is read
])
def test_a_test_file_that_mentions_a_blocked_module_is_excluded(tmp_path, source):
    repo = _tree(tmp_path, {"tests/unit/test_a.py": source})
    chain = NG.chain_to_blocked(repo / "tests/unit/test_a.py", BLOCKED, repo)
    assert chain == ["tests/unit/test_a.py", "import af_fake_native"]


def test_a_module_level_import_chain_through_the_repository_is_followed(tmp_path):
    repo = _tree(tmp_path, {
        "tests/unit/test_b.py": "from factory.avatar import heavy as H\n",
        "factory/__init__.py": "", "factory/avatar/__init__.py": "",
        "factory/avatar/heavy.py": "from factory.avatar import mesher\n",
        "factory/avatar/mesher.py": "try:\n    import af_fake_native\nexcept ImportError:\n    af_fake_native = None\n",   # a guarded import still loads the DLLs when it succeeds
    })
    assert NG.chain_to_blocked(repo / "tests/unit/test_b.py", BLOCKED, repo) == ["tests/unit/test_b.py", "factory/avatar/heavy.py", "factory/avatar/mesher.py", "import af_fake_native"]


def test_controls_lazy_imports_in_library_functions_and_unrelated_files_are_not_excluded(tmp_path):
    repo = _tree(tmp_path, {
        "tests/unit/test_c.py": "from factory.avatar import lazy\nfrom . import helper\n",
        "tests/__init__.py": "", "tests/unit/__init__.py": "", "tests/unit/helper.py": "X = 1\n",
        "factory/__init__.py": "", "factory/avatar/__init__.py": "",
        "factory/avatar/lazy.py": "def remesh():\n    import af_fake_native\n    return af_fake_native\n",     # not reached by importing the module; the import guard covers it at run time
        "tests/unit/test_d.py": "import json\nimport af_fake_native_other\n",
        "tests/unit/test_cycle.py": "import factory.a\n", "factory/a.py": "import factory.b\n", "factory/b.py": "import factory.a\n",
    })
    assert NG.chain_to_blocked(repo / "tests/unit/test_c.py", BLOCKED, repo) is None
    assert NG.chain_to_blocked(repo / "tests/unit/test_d.py", BLOCKED, repo) is None                 # another module that merely starts with the same letters
    assert NG.chain_to_blocked(repo / "tests/unit/test_cycle.py", BLOCKED, repo) is None             # an import cycle terminates
    assert NG.chain_to_blocked(repo / "tests/unit/test_c.py", {}, repo) is None                      # nothing declared: nothing excluded


def test_the_import_guard_refuses_a_blocked_module_before_any_loader_runs_and_records_it(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "af_fake_native.py").write_text("LOADED = True\nraise SystemExit('the native module body ran')\n", "utf-8")
    (tmp_path / "af_fake_ok.py").write_text("VALUE = 7\n", "utf-8")
    guard, already = NG.install_guard(BLOCKED)
    try:
        assert already == []
        with pytest.raises(NG.BlockedNativeDependency, match="BLOCKED NATIVE DEPENDENCY: af_fake_native"):
            importlib.import_module("af_fake_native")
        with pytest.raises(ImportError):                                                              # an ImportError: existing fallbacks behave as on a machine without the package
            importlib.import_module("af_fake_native.sub")
        assert "af_fake_native" not in sys.modules
        assert importlib.import_module("af_fake_ok").VALUE == 7                                       # the control: everything else imports normally
        assert [m for m, _ in guard.hits] == ["af_fake_native", "af_fake_native"] and all("test_the_import_guard" in (t or "") for _, t in guard.hits)
    finally:
        NG.remove_guard(guard)
        sys.modules.pop("af_fake_ok", None)
    assert guard not in sys.meta_path


def test_the_real_c007_file_is_excluded_when_pymeshlab_is_declared_blocked():
    chain = NG.chain_to_blocked(NG.REPO / "tests/unit/avatar/test_c007_remesh.py", {"pymeshlab": "x"}, NG.REPO)
    assert chain and chain[0] == "tests/unit/avatar/test_c007_remesh.py" and chain[-1] == "import pymeshlab"
    assert NG.chain_to_blocked(NG.REPO / "tests/unit/avatar/test_audit_wave0_quality.py", {"pymeshlab": "x", "numba": "y"}, NG.REPO) is None


# ---- review R1 (Codex, 6abc2c2b): a declaration that cannot be established stops the run BEFORE collection or imports ------------------------------------
import os  # noqa: E402
import subprocess  # noqa: E402

FILE_ENV = "AF_BLOCKED_NATIVE_FILE"
SENTINEL_TEST = """import af_review_sentinel


def test_sentinel():
    assert af_review_sentinel.RAN
"""
SENTINEL_MODULE = """from pathlib import Path
Path(__file__).with_name("SENTINEL_WAS_IMPORTED").write_text("the module body ran")
RAN = True
"""


def _run_real_conftest(tmp_path, declaration, extra_env=None):
    """a real pytest process using THIS repository's tests/conftest.py as a plugin, on a throwaway test that imports a harmless sentinel module.  Returns (exit code, output,
    whether the sentinel body ran)."""
    work = tmp_path / "work"
    work.mkdir(parents=True)
    (work / "test_sentinel.py").write_text(SENTINEL_TEST, "utf-8")
    (work / "af_review_sentinel.py").write_text(SENTINEL_MODULE, "utf-8")
    env = {k: v for k, v in os.environ.items() if k not in (NG.ENV, FILE_ENV, "PYTEST_CURRENT_TEST", "AF_BLOCKED_NATIVE_REPORT")}
    env["PYTHONPATH"] = os.pathsep.join([str(NG.REPO / "tests"), str(NG.REPO), str(work)])
    if declaration is not None:
        decl = tmp_path / "blocked-native.json"
        if declaration != "MISSING":
            decl.write_text(declaration, "utf-8")
        env[FILE_ENV] = str(decl)
    env.update(extra_env or {})
    done = subprocess.run([sys.executable, "-m", "pytest", "-p", "conftest", "--rootdir", str(work), "-c", os.devnull, "-p", "no:cacheprovider", "-q", str(work / "test_sentinel.py")],
                          cwd=str(work), env=env, capture_output=True, text=True, timeout=180)
    return done.returncode, done.stdout + done.stderr, (work / "SENTINEL_WAS_IMPORTED").exists()


@pytest.mark.parametrize("declaration", ["{broken", "[1, 2]", json.dumps({"modules": ["af_review_sentinel"]}), json.dumps({"modules": {"af_review_sentinel": 5}}), "MISSING"])
def test_r1_a_malformed_or_missing_declared_file_aborts_before_anything_is_collected_or_imported(tmp_path, declaration):
    code, out, ran = _run_real_conftest(tmp_path, declaration)
    assert ran is False, out[-1500:]                                                                 # the sentinel body must never run
    assert code == 4 and "BLOCKED NATIVE DEPENDENCIES: the host declaration could not be established" in out, (code, out[-1500:])
    assert "1 passed" not in out


def test_r1_controls_a_valid_declaration_excludes_the_file_and_a_host_that_declares_nothing_runs_it(tmp_path):
    code, out, ran = _run_real_conftest(tmp_path / "a", json.dumps({"modules": {"af_review_sentinel": "fixture"}}))
    assert ran is False and code == 5 and "BLOCKED" in out and "test_sentinel.py" in out, (code, out[-1500:])     # excluded, reported, nothing passed
    code, out, ran = _run_real_conftest(tmp_path / "b", json.dumps({"modules": {}}))
    assert ran is True and code == 0 and "1 passed" in out, (code, out[-1500:])                                   # a valid declaration of nothing: the test runs
    code, out, ran = _run_real_conftest(tmp_path / "c", None, {NG.ENV: ""})
    assert ran is True and code == 0, (code, out[-1500:])                                                         # explicitly nothing through the environment


def test_r1_an_unresolvable_builds_root_is_an_error_not_an_empty_block_list(tmp_path, monkeypatch):
    from factory.supervisor import lease

    def unresolved(repo):
        raise lease.CanonicalRootUnresolved("fixture: the shared root cannot be proven")
    monkeypatch.setattr(lease, "builds_root", unresolved)
    with pytest.raises(RuntimeError, match="cannot be located"):
        NG.blocked_modules(tmp_path, {})
    assert NG.blocked_modules(tmp_path, {NG.ENV: "numba"}) == {"numba": "declared in " + NG.ENV}     # an explicit environment declaration needs no builds root
