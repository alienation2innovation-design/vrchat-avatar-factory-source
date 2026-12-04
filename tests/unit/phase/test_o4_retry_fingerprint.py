"""Audit 2026-11-12 O4: the retry fingerprint of a defect includes the identity of the implementation its work would run (the adapters it needs, their declared dependency
files, the writers its plan names).  A relevant implementation change opens exactly ONE new bounded retry window; an unrelated edit, a comment, a resume or a raised limit
opens none; the earlier attempt history stays in the ledger.

Synthetic adapter modules in a temporary folder; nothing is launched and no real mission state is read or written."""
import json
import sys
import uuid

import pytest

from factory.avatar import implementation_identity as II
from tools.af import mission as M
from tools.phase import lord_z_mission_handlers as H

DEFECT, OTHER = "o4-defect", "o4-other-defect"
ADAPTER_SRC = '''"""a synthetic adapter module"""
import json as J
LIMIT = 3


def _helper(x):
    return x + LIMIT


def cap(repo, spec, cfg):
    return [J.dumps(_helper(1))]


def other_cap(repo, spec, cfg):
    return ["other"]


def unrelated():
    return "nothing uses this"


def write_m1(job):
    return "v1"


def write_m2(job):
    return "v1"
'''


class Fix:
    def __init__(self, tmp_path, monkeypatch):
        self.repo = tmp_path / "repo"
        (self.repo / "avatar-projects" / "lord-z").mkdir(parents=True)
        (self.repo / "contracts" / "pipeline").mkdir(parents=True)
        (self.repo / "deps").mkdir()
        self.name = "o4_adapters_%s" % uuid.uuid4().hex[:10]
        self.src = tmp_path / "mods" / (self.name + ".py")
        self.src.parent.mkdir()
        self.text = ADAPTER_SRC
        self.src.write_text(self.text, "utf-8")
        monkeypatch.syspath_prepend(str(self.src.parent))
        mod = __import__(self.name)
        monkeypatch.setitem(sys.modules, self.name, mod)
        self.plans({DEFECT: [{"method": "m1"}], OTHER: [{"method": "m2"}]})
        (self.repo / "avatar-projects" / "lord-z" / "mission-adapters.json").write_text(json.dumps({"adapters": {"capture": {"active": True}, "capture_other": {"active": True}}}), "utf-8")
        (self.repo / "contracts" / "pipeline" / "repair-methods.json").write_text(json.dumps({"implemented": {"m1": self.name + ":write_m1", "m2": self.name + ":write_m2"}}), "utf-8")
        (self.repo / "deps" / "runner.py").write_text("print('runner v1')\n", "utf-8")
        (self.repo / "deps" / "face.cs").write_text("// face v1\n", "utf-8")
        monkeypatch.setattr(H, "ADAPTERS", {"capture": mod.cap, "capture_other": mod.other_cap})
        monkeypatch.setattr(H, "RELEVANT_ADAPTERS", {DEFECT: ("capture",), OTHER: ("capture_other",)})
        monkeypatch.setattr(H, "ADAPTER_DEPENDENCIES", raising=False, value={"capture": ("deps/runner.py",), "capture_other": ("deps/face.cs",)})

    def plans(self, plans):
        (self.repo / "avatar-projects" / "lord-z" / "repair-plans.json").write_text(json.dumps({"plans": plans}), "utf-8")

    def edit(self, old, new):
        assert old in self.text
        self.text = self.text.replace(old, new)
        self.src.write_text(self.text, "utf-8")

    def fp(self, did=DEFECT):
        return H.input_fingerprint(self.repo, "lord-z", did, {})


@pytest.fixture()
def fx(tmp_path, monkeypatch):
    return Fix(tmp_path, monkeypatch)


# ---- the audit's counterexample -----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("what, old, new", [
    ("the adapter itself", "return [J.dumps(_helper(1))]", "return [J.dumps(_helper(2))]"),
    ("a helper the adapter calls", "return x + LIMIT", "return x * LIMIT"),
    ("a constant the helper reads", "LIMIT = 3", "LIMIT = 4"),
    ("the import the adapter uses", "import json as J", "import pickle as J"),
    ("the writer of the plan's method", 'def write_m1(job):\n    return "v1"', 'def write_m1(job):\n    return "v2"'),
])
def test_a_relevant_implementation_change_changes_the_defects_fingerprint_and_no_other_defects(fx, what, old, new):
    a, b = fx.fp(), fx.fp(OTHER)
    fx.edit(old, new)
    assert fx.fp() != a, what
    assert fx.fp(OTHER) == b, what
    assert fx.fp() == fx.fp()                                                                        # and it is stable afterwards: one change, one new value


@pytest.mark.parametrize("what, old, new", [
    ("a function nothing in this defect reaches", 'return "nothing uses this"', 'return "edited"'),
    ("another defect's adapter", 'return ["other"]', 'return ["other, edited"]'),
    ("another defect's writer", 'def write_m2(job):\n    return "v1"', 'def write_m2(job):\n    return "v2"'),
    ("a comment and layout", "def _helper(x):\n    return x + LIMIT", "def _helper(x):\n    # explained\n\n    return x + LIMIT"),
    ("a new unrelated function", '"""a synthetic adapter module"""', '"""a synthetic adapter module"""\ndef brand_new():\n    return 0\n'),
])
def test_an_unrelated_edit_does_not_change_the_defects_fingerprint(fx, what, old, new):
    a = fx.fp()
    fx.edit(old, new)
    assert fx.fp() == a, what


def test_declared_dependency_files_count_only_for_the_adapter_that_declares_them(fx):
    a, b = fx.fp(), fx.fp(OTHER)
    (fx.repo / "deps" / "face.cs").write_text("// face v2\n", "utf-8")                               # the other adapter's script
    (fx.repo / "deps" / "notes.txt").write_text("not declared by anything\n", "utf-8")
    assert fx.fp() == a and fx.fp(OTHER) != b
    (fx.repo / "deps" / "runner.py").write_text("print('runner v2')\n", "utf-8")
    assert fx.fp() != a
    a = fx.fp()
    (fx.repo / "deps" / "runner.py").unlink()                                                        # a dependency disappearing is a change too, never an error
    assert fx.fp() != a and '"deps/runner.py": "missing"' in fx.fp()


def test_plans_and_adapter_switches_still_count_and_an_unlocatable_implementation_is_never_equal_to_a_located_one(fx, monkeypatch):
    a = fx.fp()
    fx.plans({DEFECT: [{"method": "m1"}, {"method": "m1", "hypothesis_rev": "2"}], OTHER: [{"method": "m2"}]})
    assert fx.fp() != a                                                                              # the audit's positive control: a plan entry
    a = fx.fp()
    monkeypatch.setattr(H, "ADAPTERS", {"capture": lambda repo, spec, cfg: [1]})                     # the audit's probe: the callable is replaced by another implementation
    b = fx.fp()
    monkeypatch.setattr(H, "ADAPTERS", {"capture": lambda repo, spec, cfg: [2]})
    c = fx.fp()
    assert len({a, b, c}) == 3
    monkeypatch.setattr(H, "ADAPTERS", {})                                                           # no adapter at all
    assert fx.fp() not in (a, b, c) and '"code": "absent"' in fx.fp()


def test_identity_is_read_from_source_without_importing_and_names_what_it_covers(fx):
    got = II.target_identity(fx.name + ":cap")
    assert got["members"] == ["J", "LIMIT", "_helper", "cap"]
    never = fx.src.parent / "o4_never_imported.py"
    never.write_text("raise RuntimeError('importing this module is an error')\nWRITER_SCRIPTS = {'m': 'deps/runner.py'}\ndef f():\n    return 1\n", "utf-8")
    assert "unresolved" not in II.target_identity("o4_never_imported:f") and "o4_never_imported" not in sys.modules
    assert II.module_literal("o4_never_imported", "WRITER_SCRIPTS") == {"m": "deps/runner.py"}
    for bad in ("o4_no_such_module:f", fx.name + ":no_such_function", "not-a-target", None):
        assert II.target_identity(bad)["sha256"].startswith("unresolved:")
    assert II.target_identity("o4_no_such_module:f")["sha256"] != II.target_identity("o4_no_such_module:g")["sha256"]


def test_the_real_lord_z_fingerprint_resolves_every_needed_adapter_from_source():
    from pathlib import Path
    repo = Path(__file__).resolve().parents[3]
    for did in ("lz-trouser-clipping", "lz-tongue-visibility", "lz-collar-profile"):
        impl = H.implementation_identity(repo, did)
        assert impl["adapters"] and all(len(v["code"]) == 64 for v in impl["adapters"].values()), impl
        assert all("missing" not in v["files"].values() for v in impl["adapters"].values()), impl      # every declared dependency file exists in the checkout
    cloth, mouth = H.implementation_identity(repo, "lz-trouser-clipping"), H.implementation_identity(repo, "lz-tongue-visibility")
    assert "unity/review/AFCapture/AFFace.cs" not in json.dumps(cloth["adapters"]) and "unity/review/AFCapture/AFGarment.cs" not in json.dumps(mouth["adapters"])


# ---- at the mission's window: one bounded window, history kept ---------------------------------------------------------------------------------------------
CFG = {"max_engineering": 2, "input_fingerprint": "tools.phase.lord_z_mission_handlers:input_fingerprint"}
BIND = {"candidate_sha256": "c" * 64}


def _requests(fx, n, did=DEFECT):
    for _ in range(n):
        M.ledger_append(fx.repo, "lord-z", "engineering_requested", defect_id=did)


def _state(fx):
    led = M.ledger(fx.repo, "lord-z")
    win = M._windows(fx.repo, "lord-z", BIND, led, CFG)
    return win, M._exhausted(fx.repo, "lord-z", win, CFG), M.ledger(fx.repo, "lord-z")


def _marks(led, did=DEFECT):
    return [r for r in led if r["event"] == "inputs_changed" and r["defect_id"] == did]


def test_a_relevant_fix_opens_exactly_one_bounded_window_and_unrelated_edits_a_resume_or_a_raised_limit_open_none(fx):
    _requests(fx, 1)
    _requests(fx, 1, OTHER)
    _state(fx)                                                                                       # the first look marks the defect's inputs
    _requests(fx, 3)
    _requests(fx, 3, OTHER)
    win, exhausted, led = _state(fx)
    assert DEFECT in exhausted and OTHER in exhausted and len(_marks(led)) == 1
    history = [json.dumps(r, sort_keys=True) for r in led]

    fx.edit('return "nothing uses this"', 'return "edited"')                                         # unrelated edit
    fx.edit('return ["other"]', 'return ["other, edited"]')                                          # the OTHER defect's adapter: relevant to it, not to this one
    M.ledger_append(fx.repo, "lord-z", "mission_resumed", previous="BLOCKED_ENGINEERING")            # a resume
    win, exhausted, led = _state(fx)
    assert DEFECT in exhausted and len(_marks(led)) == 1                                             # still exhausted: nothing relevant changed
    assert OTHER not in exhausted and len(_marks(led, OTHER)) == 2                                   # the other defect's own fix reopened the other defect only

    fx.edit("return x + LIMIT", "return x * LIMIT")                                                  # the relevant fix
    win, exhausted, led = _state(fx)
    marks = _marks(led)
    assert DEFECT not in exhausted and win[DEFECT] == [] and len(marks) == 2 and marks[1]["previous"] == marks[0]["fp"] and marks[1]["fp"] != marks[0]["fp"]
    for _ in range(3):                                                                               # looking again opens nothing more
        win, exhausted, led = _state(fx)
    assert len(_marks(led)) == 2 and DEFECT not in exhausted
    assert [json.dumps(r, sort_keys=True) for r in led][:len(history)] == history                    # every earlier row is still there, unchanged and in order
    assert sum(1 for r in led if r["event"] == "engineering_requested" and r["defect_id"] == DEFECT) == 4
    assert sum(1 for r in led if r["event"] == "exhausted" and r["defect_id"] == DEFECT) == 1

    _requests(fx, 2)                                                                                 # the new window is bounded by the same limit...
    assert DEFECT not in _state(fx)[1]
    _requests(fx, 1)
    win, exhausted, led = _state(fx)
    assert DEFECT in exhausted and len(_marks(led)) == 2                                             # ...and exhausts again without another change
    assert sum(1 for r in led if r["event"] == "exhausted" and r["defect_id"] == DEFECT) == 2
    raised = dict(CFG, max_engineering=99)
    assert M._windows(fx.repo, "lord-z", BIND, M.ledger(fx.repo, "lord-z"), raised)[DEFECT] and len(_marks(M.ledger(fx.repo, "lord-z"))) == 2   # a config edit is not a changed input


# ---- review O4-R1 / O4-R2 (Codex, 65eaa3cc): the REAL registration structures ----------------------------------------------------------------------------------
# Real records and real source files are copied into a temporary repository; the copies are edited and only PARSED.  No adapter, writer, mission cycle or application runs,
# and no production ledger is read or written.
REAL = __import__("pathlib").Path(__file__).resolve().parents[3]
REAL_FILES = ["avatar-projects/lord-z/repair-plans.json", "avatar-projects/lord-z/mission-adapters.json", "avatar-projects/lord-z/coverage.json", "contracts/pipeline/repair-methods.json",
              "tools/phase/yoke_author.py", "tools/phase/surface_clearance.py", "tools/phase/garment_weight_smooth.py", "tools/phase/lord_z_mission_handlers.py",
              "tools/phase/function_adapters.py", "tools/phase/finish_methods.py"]


class Real:
    """a temporary repository holding copies of the real records; the source-identity reader is pointed at the COPIES of the modules it would read"""

    def __init__(self, tmp_path, monkeypatch):
        self.repo = tmp_path / "real-copy"
        for rel in REAL_FILES:
            dst = self.repo / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((REAL / rel).read_bytes())
        copies = {"tools.phase.lord_z_mission_handlers": "tools/phase/lord_z_mission_handlers.py", "tools.phase.function_adapters": "tools/phase/function_adapters.py",
                  "tools.phase.finish_methods": "tools/phase/finish_methods.py"}
        locate = II._module_file
        monkeypatch.setattr(II, "_module_file", lambda name: (self.repo / copies[name]) if name in copies else locate(name))

    def edit(self, rel, anchor, addition="\n    raise RuntimeError('test: this implementation changed')"):
        f = self.repo / rel
        text = f.read_text("utf-8")
        assert text.count(anchor) == 1, (rel, anchor, text.count(anchor))
        f.write_text(text.replace(anchor, anchor + addition), "utf-8")

    def fp(self, did):
        return H.input_fingerprint(self.repo, "lord-z", did, BIND)

    def requests(self, did, n):
        for _ in range(n):
            M.ledger_append(self.repo, "lord-z", "engineering_requested", defect_id=did)

    def state(self, did):
        win = M._windows(self.repo, "lord-z", BIND, M.ledger(self.repo, "lord-z"), CFG)
        exhausted = M._exhausted(self.repo, "lord-z", win, CFG)
        led = M.ledger(self.repo, "lord-z")
        return did in exhausted, [r for r in led if r["event"] == "inputs_changed" and r["defect_id"] == did], led

    def exhaust(self, did):
        self.requests(did, 1)
        self.state(did)
        self.requests(did, 3)
        ex, marks, led = self.state(did)
        assert ex and len(marks) == 1
        return [json.dumps(r, sort_keys=True) for r in led]

    def one_window_then_bounded(self, did, history):
        """after a relevant change: exactly one new window, no more on repeated looks, earlier rows intact, and the same limit exhausts the new window"""
        ex, marks, led = self.state(did)
        assert not ex and len(marks) == 2 and marks[1]["previous"] == marks[0]["fp"] != marks[1]["fp"]
        for _ in range(3):
            ex, marks, led = self.state(did)
        assert not ex and len(marks) == 2
        assert [json.dumps(r, sort_keys=True) for r in led][:len(history)] == history
        self.requests(did, CFG["max_engineering"])
        assert not self.state(did)[0]
        self.requests(did, 1)
        ex, marks, led = self.state(did)
        assert ex and len(marks) == 2 and sum(1 for r in led if r["event"] == "exhausted" and r["defect_id"] == did) == 2


@pytest.fixture()
def real(tmp_path, monkeypatch):
    return Real(tmp_path, monkeypatch)


# O4-R1 ---------------------------------------------------------------------------------------------------------------------------------------------------------
def test_r1_the_registered_writers_launched_script_is_in_the_fingerprint(real):
    w = H.implementation_identity(real.repo, "lz-collar-profile")["writers"]["yoke_rebuild"]
    assert w["target"] == "tools.phase.finish_methods:yoke_rebuild" and w["scripts"] == ["tools/phase/yoke_author.py"] and w["discovery"] == "read from source"
    assert len(w["files"]["tools/phase/yoke_author.py"]) == 64 and len(w["files"]["tools/phase/surface_clearance.py"]) == 64      # the script and the repository module it imports


def test_r1_a_change_to_the_real_writer_script_opens_exactly_one_bounded_window_and_other_writers_open_none(real):
    did = "lz-collar-profile"
    history = real.exhaust(did)
    real.edit("tools/phase/garment_weight_smooth.py", "import json", "\nUNRELATED_EDIT = 1")           # another method's writer script
    real.edit("tools/phase/finish_methods.py", "def hem_weave(spec, label=\"hem-weave\", *, repo_root=None):")   # another method's wrapper
    M.ledger_append(real.repo, "lord-z", "mission_resumed", previous="BLOCKED_ENGINEERING")
    ex, marks, _ = real.state(did)
    assert ex and len(marks) == 1                                                                      # unrelated writer edits and a resume: still exhausted
    with (real.repo / "tools/phase/yoke_author.py").open("a", encoding="utf-8") as fh:                 # Codex's reproduction: the code that builds the collar changes
        fh.write("\nraise RuntimeError('test: temporary writer implementation changed')\n")
    real.one_window_then_bounded(did, history)


@pytest.mark.parametrize("what", ["a module the script imports", "the wrapper that launches it", "the script disappearing"])
def test_r1_other_relevant_writer_changes_count_too(real, what):
    a = real.fp("lz-collar-profile")
    if what == "a module the script imports":
        with (real.repo / "tools/phase/surface_clearance.py").open("a", encoding="utf-8") as fh:
            fh.write("\nCHANGED = 1\n")
    elif what == "the wrapper that launches it":
        real.edit("tools/phase/finish_methods.py", "def yoke_rebuild(spec, label=\"yoke-rebuild\", *, repo_root=None):")
    else:
        (real.repo / "tools/phase/yoke_author.py").unlink()
    b = real.fp("lz-collar-profile")
    assert a != b and real.fp("lz-collar-profile") == b
    if what == "the script disappearing":
        assert '"tools/phase/yoke_author.py": "missing"' in b


def test_r1_a_writer_whose_script_cannot_be_read_says_so_and_never_equals_a_resolved_one(real, tmp_path, monkeypatch):
    mods = tmp_path / "o4r1mods"
    mods.mkdir()
    (mods / "o4r1_writers.py").write_text("def run_writer(script, spec):\n    return script\n\n\ndef computed(spec):\n    return run_writer(spec['script'], spec)\n\n\n"
                                          "def quiet(spec):\n    return 1\n\n\nWRITER_SCRIPTS = {'tabled': 'tools/phase/yoke_author.py'}\n\n\ndef tabled(spec):\n    return 2\n", "utf-8")
    monkeypatch.syspath_prepend(str(mods))
    got = {k: H.writer_identity(real.repo, t) for k, t in {"computed": "o4r1_writers:computed", "quiet": "o4r1_writers:quiet", "tabled": "o4r1_writers:tabled",
                                                           "gone": "o4r1_no_such_module:f", "unregistered": None}.items()}
    assert got["computed"]["discovery"].startswith("PARTIAL") and got["quiet"]["discovery"].startswith("NONE FOUND") and got["gone"]["discovery"].startswith("UNRESOLVED")
    assert got["unregistered"]["discovery"].startswith("NOT IMPLEMENTED") and got["tabled"]["scripts"] == ["tools/phase/yoke_author.py"] and got["tabled"]["discovery"] == "read from source"
    real_one = H.implementation_identity(real.repo, "lz-collar-profile")["writers"]["yoke_rebuild"]
    assert all(json.dumps(v, sort_keys=True) != json.dumps(real_one, sort_keys=True) for v in got.values())
    assert "o4r1_writers" not in sys.modules                                                           # read, never imported


def test_r1_every_method_the_real_lord_z_plans_name_resolves_to_an_existing_launched_script():
    plans = json.loads((REAL / "avatar-projects/lord-z/repair-plans.json").read_text("utf-8"))["plans"]
    seen = {}
    for did in plans:
        for method, w in H.implementation_identity(REAL, did)["writers"].items():
            seen[method] = w
    assert len(seen) >= 20
    for method, w in seen.items():
        assert w["discovery"] == "read from source" and w["scripts"] and len(w["code"]) == 64, (method, w)
        assert all(len(w["files"][x]) == 64 for x in w["scripts"]), (method, w)


# O4-R2 ---------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("oid, kind, target", [
    ("trousers|deformation", "deformation", "tools.phase.lord_z_mission_handlers:measure_deformation"),
    ("side_strips|deformation", "deformation", "tools.phase.lord_z_mission_handlers:measure_deformation"),
    ("lz-trouser-clipping|measure", "capture_cloth", "tools.phase.lord_z_mission_handlers:capture_cloth"),
    ("lz-trouser-clipping|measure_parent", "capture_cloth", "tools.phase.lord_z_mission_handlers:capture_cloth"),
    ("mouth_close|appearance", "capture_mouth", "tools.phase.lord_z_mission_handlers:capture_mouth"),
    ("mouth_visemes|appearance", "capture_mouth", "tools.phase.lord_z_mission_handlers:capture_mouth"),
    ("nose|appearance", "capture_nose", "tools.phase.lord_z_mission_handlers:capture_nose"),
    ("whole_avatar|appearance", "capture", "tools.phase.lord_z_mission_handlers:capture_hires"),
    ("whole_avatar|build", "build", "tools.phase.lord_z_mission_handlers:build_report"),
    ("arms|rig_movement", "rig_movement", "tools.phase.function_adapters:measure_rig_movement"),        # registry `modules` adapters
    ("trousers|toggle", "toggle", "tools.phase.function_adapters:measure_toggle"),
    ("whole_avatar|export_budget", "export_budget", "tools.phase.function_adapters:measure_export_budget"),
    ("lz-collar-profile|fidelity", "fidelity", "tools.phase.fidelity_compare:compare"),
])
def test_r2_the_fingerprint_follows_the_adapter_the_real_dispatch_selects(real, monkeypatch, oid, kind, target):
    impl = H.implementation_identity(real.repo, oid)
    assert list(impl["adapters"]) == [kind] and impl["adapters"][kind]["target"] == target and len(impl["adapters"][kind]["code"]) == 64, impl
    assert impl["writers"] == {} and json.loads(real.fp(oid))["needed"][kind]["exists"] is True
    asked = []
    monkeypatch.setattr(H, "_adapter", lambda repo, k: (asked.append(k), (None, None))[1])            # the REAL handlers, stopped at the point where they pick the adapter
    monkeypatch.setattr(H, "capability_assignment", lambda ctx, k, did: {"status": "needs_engineering"})
    monkeypatch.setattr(H, "_parent_spec", lambda repo, spec: None)
    ctx = {"repo": str(real.repo), "spec": {"defect_id": oid, "avatar_id": "x"}, "config": {}}
    if not oid.endswith("|measure_parent"):                                                            # measure_parent calls capture_cloth directly (no lookup to observe)
        H.engineer(ctx)
        assert asked == [kind], (oid, asked)
    if oid.split("|")[1] not in ("measure", "measure_parent", "appearance", "fidelity"):               # MEASURE tasks carry the adapter kind as their suffix
        asked.clear()
        H.measure(ctx)
        assert asked == [kind]


def test_r2_suffixes_served_by_a_handler_follow_that_handler_and_no_adapter(real):
    for oid, name in (("lz-collar-profile|integrate", "resume_integration"), ("lz-collar-profile|inspect_parent", "inspect_parent")):
        impl = H.implementation_identity(real.repo, oid)
        assert impl["adapters"] == {} and impl["writers"] == {} and impl["handlers"][oid.split("|")[1]]["target"].endswith(":" + name)
    a = real.fp("lz-collar-profile|integrate")
    real.edit("tools/phase/lord_z_mission_handlers.py", "def capture_hires(repo, spec, cfg):")
    assert real.fp("lz-collar-profile|integrate") == a
    real.edit("tools/phase/lord_z_mission_handlers.py", "def resume_integration(ctx, did):")
    assert real.fp("lz-collar-profile|integrate") != a


def test_r2_the_dispatched_adapters_change_opens_exactly_one_bounded_window_and_a_capture_edit_opens_none(real):
    did = "trousers|deformation"
    history = real.exhaust(did)
    real.edit("tools/phase/lord_z_mission_handlers.py", "def capture_hires(repo, spec, cfg):")          # Codex's unrelated edit: the default capture adapter
    real.edit("tools/phase/function_adapters.py", "def measure_toggle(repo, spec, cfg):")               # another obligation kind's registry adapter
    ex, marks, _ = real.state(did)
    assert ex and len(marks) == 1
    real.edit("tools/phase/lord_z_mission_handlers.py", "def measure_deformation(repo, spec, cfg):")    # Codex's relevant edit: the adapter this obligation dispatches
    real.one_window_then_bounded(did, history)


def test_r2_a_registry_module_adapters_change_opens_one_window_for_its_kind_only(real):
    did, other = "trousers|toggle", "arms|rig_movement"
    history = real.exhaust(did)
    a = real.fp(other)
    real.edit("tools/phase/lord_z_mission_handlers.py", "def measure_deformation(repo, spec, cfg):")
    assert real.state(did)[0] and len(real.state(did)[1]) == 1
    real.edit("tools/phase/function_adapters.py", "def measure_toggle(repo, spec, cfg):")
    assert real.fp(other) == a
    real.one_window_then_bounded(did, history)


def test_r2_activation_is_read_for_the_dispatched_kind(real):
    oid = "trousers|deformation"
    a = real.fp(oid)
    reg_p = real.repo / "avatar-projects/lord-z/mission-adapters.json"
    reg = json.loads(reg_p.read_text("utf-8"))
    reg["adapters"]["capture"]["active"] = not reg["adapters"]["capture"].get("active")              # the default capture adapter's switch is not this obligation's input
    reg_p.write_text(json.dumps(reg), "utf-8")
    assert real.fp(oid) == a
    reg["adapters"]["deformation"]["active"] = not reg["adapters"]["deformation"].get("active")
    reg_p.write_text(json.dumps(reg), "utf-8")
    assert real.fp(oid) != a
