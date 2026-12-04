"""Audit 2026-11-12 Q5: the diagnostic command path (factory/avatar/diagnostic_envelope.py).  A mutating step may not bypass candidate identity, current authority, pause / hold,
reference requirements or the declared output boundary; the checks run before queueing AND again before execution; a "read-only" label proves nothing.

Review Q5-R1 / R2 / R3 (Codex, 05bdbe5c) are regression tests here: no step file obtains inspection privileges (viewing is a data-only `view` request); a capture is written
only to a new .png under shots/; a started request is never run a second time, whatever fails afterwards.

Temporary queues only.  The application is a fake `execute` callable that records what it was asked to run and can write files; no Blender, no real session folder."""
import json
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from factory.avatar import diagnostic_envelope as DE

INSPECT_STEP = '''"""frame the forearm and draw a label (a step file: code, so MUTATING, however harmless it reads)"""
import blf
from mathutils import Vector
for ar in views()[:2]:
    s = ar.spaces.active
    s.shading.type = "SOLID"
    s.region_3d.view_distance = 0.4
    ar.tag_redraw()
'''
MUTATING_STEP = '''import bpy
me = bpy.data.meshes.new("target")
me.from_pydata([(0, 0, 0)], [], [])
obj.data.vertices[0].co = (1, 2, 3)
'''
PRODUCT, REGION, CAND = "avatar-a", "forearm-left", "c" * 64
VIEW = {"op": "view", "actions": [{"area": 0, "shading": "SOLID", "perspective": "ORTHO", "rotation": [0.7071, 0.7071, 0.0, 0.0], "location": [0.0, 0.1, 1.2], "distance": 0.4,
                                   "overlays": False}]}
HOLD = {"id": "pause", "regions": ["*"], "by": "Owner", "date": "2026-11-12", "reason": "paused"}


class World:
    """a made-up repository, a session folder with a subject, an authority file, and a fake application"""

    def __init__(self, tmp_path):
        self.repo = tmp_path / "repo"
        self.d = tmp_path / "session"
        (self.d / "steps").mkdir(parents=True)
        (self.d / "out").mkdir()
        self.copy = self.d / "copy.blend"
        self.copy.write_bytes(b"working copy bytes")
        self.original = tmp_path / "original.blend"
        self.original.write_bytes(b"protected original")
        (self.d / "SUBJECT.json").write_text(json.dumps({"schema": DE.SUBJECT_SCHEMA, "product_id": PRODUCT, "candidate_sha256": CAND,
                                                         "copy": {"path": str(self.copy), "sha256": DE._sha(self.copy)}}), "utf-8")
        self.session = DE.begin_session(self.d, 4242, subject={"path": str(self.copy), "sha256": DE._sha(self.copy)})
        self.ran, self.refs, self.effect = [], [], None
        self.authority(holds=[])
        self.inspect = self.step("view.py", INSPECT_STEP)
        self.mutate = self.step("build_target.py", MUTATING_STEP)

    def step(self, name, text):
        p = self.d / "steps" / name
        p.write_text(text, "utf-8")
        return p

    def authority(self, holds=(), status="ACTIVE", regions=(REGION,), raw=None):
        p = DE.authority_path(self.repo, PRODUCT)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(raw if raw is not None else json.dumps({
            "schema": DE.AUTHORITY_SCHEMA, "product_id": PRODUCT,
            "authorizations": [{"id": "round-3", "status": status, "regions": list(regions), "operations": ["target_development"], "by": "Owner", "date": "2026-11-12",
                                "quote": "one new separate target round"}],
            "holds": list(holds)}), "utf-8")

    def preflight(self, repo, product, region, sha, *, stage=None, recipe=None):
        self.recipes = getattr(self, "recipes", []) + [recipe]
        return list(self.refs)

    def envelope(self, step=None, **over):
        step = step or self.mutate
        env = {"schema": DE.ENVELOPE_SCHEMA, "product_id": PRODUCT, "candidate_sha256": CAND, "region": REGION, "operation": "target_development", "step_sha256": DE._sha(step),
               "output_dir": str(self.d / "out"), "outputs": [str(self.d / "out" / "target.blend")], "protected": [{"path": str(self.original), "sha256": DE._sha(self.original)}]}
        env.update(over)
        return env

    def request(self, step=None, envelope="default", **extra):
        step = step or self.mutate
        c = {"op": "exec", "file": str(step), "args": {}}
        if envelope == "default":
            c["envelope"] = self.envelope(step)
        elif envelope is not None:
            c["envelope"] = envelope
        c.update(extra)
        return c

    def execute(self, c):
        self.ran.append(c)
        if self.effect:
            self.effect(c)
        elif c.get("op") == "shot":                                                                  # the fake application's screenshot: it writes where it is told to
            Path(c["path"]).write_bytes(b"fake capture bytes")

    # the two phases, without threads
    def queue(self, c):
        """the sender's authorization and write, without waiting; returns (refusals, path)"""
        c = dict(c, session=self.session["session"], queued_epoch=time.time())
        env = c.get("envelope") if isinstance(c.get("envelope"), dict) else None
        if env is not None:
            c["authority_sha256"] = DE.authority_state(self.repo, env.get("product_id"), env.get("region"), env.get("operation"))[0]
        why = DE.authorize(self.repo, self.d, c, self.session, phase="queue", preflight=self.preflight)
        if why:
            return why, None
        p = self.d / "cmd" / ("%d.json" % time.time_ns())
        p.write_text(json.dumps(c), "utf-8")
        return [], p

    def drive(self, now=None):
        return DE.process_next(self.d, self.session, self.repo, self.execute, now=now, preflight=self.preflight)


@pytest.fixture()
def w(tmp_path):
    return World(tmp_path)


# ---- valid controls -------------------------------------------------------------------------------------------------------------------------------------
def test_control_an_authorized_mutating_step_is_queued_executed_once_and_verified(w):
    w.effect = lambda c: (w.d / "out" / "target.blend").write_bytes(b"new target")                   # writes only inside its declared output folder
    why, p = w.queue(w.request())
    assert why == [] and p.is_file()
    assert w.drive() == "ok" and len(w.ran) == 1 and p.with_suffix(".done").read_text() == "ok" and p.with_suffix(".started").exists()
    assert w.drive() is None and len(w.ran) == 1                                                     # never replayed
    assert json.loads((w.d / "SESSION.json").read_text())["tainted"] is None


def test_control_a_view_request_and_a_fresh_capture_need_no_envelope_and_stay_available_under_a_hold(w):
    assert DE.request_kind(w.d, VIEW) == ("view", [])
    why, p = w.queue(VIEW)
    assert why == [] and w.drive() == "ok" and len(w.ran) == 1
    w.effect = lambda c: (Path(c["path"]).parent.mkdir(parents=True, exist_ok=True), Path(c["path"]).write_bytes(b"png")) if c["op"] == "shot" else None
    why, p = w.queue({"op": "shot", "path": str(w.d / "shots" / "a.png")})
    assert why == [] and w.drive() == "ok" and len(w.ran) == 2 and (w.d / "shots" / "a.png").read_bytes() == b"png"
    w.authority(holds=[HOLD])
    why, p = w.queue(VIEW)                                                                           # viewing and capturing stay available while work is paused
    assert why == [] and w.drive() == "ok"
    why, p = w.queue({"op": "shot", "path": str(w.d / "shots" / "nested" / "b.png")})
    assert why == [] and w.drive() == "ok" and len(w.ran) == 4
    assert json.loads((w.d / "SESSION.json").read_text())["tainted"] is None and json.loads((w.d / "SESSION.json").read_text())["halted"] is None


def test_control_through_the_real_sender_and_a_driver_thread(w):
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            w.drive()
            time.sleep(0.02)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    try:
        code, msg = DE.send(w.d, w.request(), timeout=5, alive=lambda pid: True, poll=0.05, repo=w.repo, preflight=w.preflight)
        assert (code, msg) == (DE.OK, "exec -> ok") and len(w.ran) == 1
        w.authority(holds=[{"id": "pause", "regions": [REGION], "by": "Owner", "date": "2026-11-12", "reason": "do not resume automatically"}])
        code, msg = DE.send(w.d, w.request(), timeout=5, alive=lambda pid: True, poll=0.05, repo=w.repo, preflight=w.preflight)
        assert code == DE.REFUSED and "HOLD pause" in msg and "nothing was queued" in msg and len(w.ran) == 1 and DE.unfinished(w.d) == []
    finally:
        stop.set()
        t.join(2)


# ---- a label is not a classification ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("label", [{"read_only": True}, {"kind": "inspect"}, {"mutating": False}, {"envelope": {"schema": "none", "kind": "read_only"}}])
def test_arbitrary_code_labelled_read_only_is_still_mutating_and_is_refused_without_an_envelope(w, label):
    c = w.request(**{"envelope": None, **label})
    assert DE.request_kind(w.d, c)[0] == "mutating"
    why, p = w.queue(c)
    assert p is None and any("MUTATING STEP WITHOUT AN ENVELOPE" in x for x in why), why
    forged = w.d / "cmd" / "1.json"                                                                  # the same request written straight into the queue, past the sender
    forged.write_text(json.dumps(dict(c, session=w.session["session"], queued_epoch=time.time())), "utf-8")
    assert w.drive().startswith("REFUSED at execution") and w.ran == []


# ---- Q5-R1: no code obtains inspection privileges -----------------------------------------------------------------------------------------------------------
R1_SOURCES = {
    "view3d_operator": "import bpy\nbpy.ops.view3d.snap_selected_to_cursor(use_offset=False)\n",                      # Codex's first reproduction
    "matrix_assignment": "import bpy\nbpy.context.active_object.matrix_world.translation = (1,2,3)\n",                 # Codex's second reproduction
    "alias_then_assign": "import bpy\nm = bpy.context.active_object.matrix_world\nt = m.translation\nt.x = 5\n",
    "method_call": "import bpy\nbpy.context.active_object.select_set(True)\nbpy.context.active_object.data.transform(M)\n",
    "harmless_looking_view_code": INSPECT_STEP,
    "empty": "pass\n",
}


@pytest.mark.parametrize("label", sorted(R1_SOURCES))
def test_r1_no_step_file_runs_without_an_envelope_under_a_hold_however_it_is_registered_or_labelled(w, label):
    """the reproduction: the script is 'registered' by hash, labelled read-only, queued without an envelope during a hold, and would move fake geometry if it ran"""
    w.authority(holds=[HOLD])
    state = {"moved": False}
    fake = ModuleType("bpy")
    active = SimpleNamespace(matrix_world=SimpleNamespace(translation=SimpleNamespace(x=0)), select_set=lambda v: state.update(moved=True), data=SimpleNamespace(transform=lambda m: state.update(moved=True)))
    fake.context = SimpleNamespace(active_object=active)
    fake.ops = SimpleNamespace(view3d=SimpleNamespace(snap_selected_to_cursor=lambda **kw: state.update(moved=True)))
    step = w.step("candidate_inspection.py", R1_SOURCES[label])
    assert not hasattr(DE, "register_inspect_step") and not hasattr(DE, "inspect_screen")            # the privilege no longer exists to be obtained
    (w.d / "inspect_steps.json").write_text(json.dumps({"schema": "af-diagnostic-inspect-steps/1", "steps": {step.name: DE._sha(step)}}), "utf-8")   # a registry written by hand
    w.effect = lambda c: exec(Path(c["file"]).read_text("utf-8"), {"M": None})
    c = w.request(step, envelope=None, read_only=True, kind="inspect")
    assert DE.request_kind(w.d, c)[0] == "mutating"
    why, p = w.queue(c)
    assert p is None and any("MUTATING STEP WITHOUT AN ENVELOPE" in x for x in why), why
    forged = w.d / "cmd" / "1.json"                                                                  # past the sender, straight into the queue
    forged.write_text(json.dumps(dict(c, session=w.session["session"], queued_epoch=time.time())), "utf-8")
    with patch.dict(sys.modules, {"bpy": fake}):
        assert w.drive().startswith("REFUSED at execution")
    assert w.ran == [] and state["moved"] is False and active.matrix_world.translation.x == 0
    why, p = w.queue(w.request(step))                                                                # with a complete envelope it is an ordinary mutating step: the hold refuses it
    assert p is None and any("HOLD pause" in x for x in why)


@pytest.mark.parametrize("request_, word", [
    ({"op": "view"}, "needs 1-16 actions"),
    ({"op": "view", "actions": []}, "needs 1-16 actions"),
    ({"op": "view", "actions": [{}] * 17}, "needs 1-16 actions"),
    ({"op": "view", "actions": ["bpy.ops.mesh.subdivide()"]}, "must be an object"),
    ({"op": "view", "actions": [{"exec": "bpy.ops.mesh.subdivide()"}]}, "unknown view field 'exec'"),
    ({"op": "view", "actions": [{"file": "steps/build_target.py"}]}, "unknown view field 'file'"),
    ({"op": "view", "actions": [{"object_location": [0, 0, 1]}]}, "unknown view field"),
    ({"op": "view", "actions": [{"shading": "RENDERED"}]}, "shading must be"),
    ({"op": "view", "actions": [{"perspective": "CAMERA"}]}, "perspective must be"),
    ({"op": "view", "actions": [{"rotation": [0, 0, 0, 0]}]}, "rotation must be"),
    ({"op": "view", "actions": [{"location": [0, float("nan"), 0]}]}, "location must be"),
    ({"op": "view", "actions": [{"distance": -1}]}, "distance must be"),
    ({"op": "view", "actions": [{"area": True}]}, "area must be"),
    ({"op": "view", "actions": [{"focus_object": ["Body"]}]}, "focus_object must be"),
    ({"op": "view", "actions": [{"overlays": "yes"}]}, "overlays must be"),
])
def test_r1_a_view_request_is_a_closed_vocabulary_checked_before_queueing_and_before_execution(w, request_, word):
    why, p = w.queue(request_)
    assert p is None and any(word in x for x in why), why
    forged = w.d / "cmd" / "1.json"
    forged.write_text(json.dumps(dict(request_, session=w.session["session"], queued_epoch=time.time())).replace("NaN", "1e999"), "utf-8")
    assert w.drive().startswith("REFUSED at execution") and w.ran == []


def _area():
    return SimpleNamespace(spaces=SimpleNamespace(active=SimpleNamespace(shading=SimpleNamespace(type="MATERIAL"), overlay=SimpleNamespace(show_overlays=True),
                                                                         region_3d=SimpleNamespace(view_perspective="PERSP", view_rotation=None, view_location=None, view_distance=9.0))),
                           redrawn=[], tag_redraw=lambda: None)


def test_r1_the_view_interpreter_writes_viewport_settings_only_and_reads_an_object_without_changing_it():
    class Frozen:                                                                                    # scene data: any attempt to set an attribute on it is an error
        bound_box = [(x, y, z) for x in (-1, 1) for y in (-2, 2) for z in (0, 4)]
        matrix_world = [[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

        def __setattr__(self, k, v):
            raise AssertionError("the view interpreter wrote to scene data: %s" % k)
    areas, objects = [_area(), _area()], {"Body": Frozen()}
    DE.apply_view(VIEW["actions"] + [{"area": 1, "focus_object": "Body", "distance": 2}], areas, objects)
    sp = areas[0].spaces.active
    assert (sp.shading.type, sp.overlay.show_overlays, sp.region_3d.view_perspective, sp.region_3d.view_distance) == ("SOLID", False, "ORTHO", 0.4)
    assert sp.region_3d.view_location == (0.0, 0.1, 1.2) and len(sp.region_3d.view_rotation) == 4
    assert areas[1].spaces.active.region_3d.view_location == (10.0, 0.0, 2.0) and areas[1].spaces.active.shading.type == "MATERIAL"
    for bad in ([{"exec": "x"}], [{"area": 5}], [{"focus_object": "Nobody"}], "not a list"):
        with pytest.raises(ValueError):
            DE.apply_view(bad, areas, objects)                                                       # the interpreter validates again; nothing unchecked reaches it


# ---- Q5-R2: a capture never overwrites anything -------------------------------------------------------------------------------------------------------------
def _shot_targets(w, tmp_path):
    ref = w.d / "protected_reference.png"
    ref.write_bytes(b"original reference pixels")
    old = w.d / "shots" / "earlier.png"
    old.parent.mkdir(exist_ok=True)
    old.write_bytes(b"earlier capture: evidence")
    return {"protected reference in the session folder": ref, "an earlier capture (evidence)": old, "the working copy": w.copy, "the protected original": w.original,
            "the session record": w.d / "SESSION.json", "the subject record": w.d / "SUBJECT.json", "a step": w.mutate, "a new file beside the session records": w.d / "new.png",
            "the queue": w.d / "cmd" / "x.png", "the quarantine": w.d / "cmd_quarantine" / "x.png", "the output folder of a mutating step": w.d / "out" / "x.png",
            "outside the session": tmp_path / "outside.png", "escaping shots with ..": w.d / "shots" / ".." / "SUBJECT.json", "not a png": w.d / "shots" / "x.json",
            "the capture folder itself": w.d / "shots"}


@pytest.mark.parametrize("target", ["protected reference in the session folder", "an earlier capture (evidence)", "the working copy", "the protected original", "the session record",
                                    "the subject record", "a step", "a new file beside the session records", "the queue", "the quarantine",
                                    "the output folder of a mutating step", "outside the session", "escaping shots with ..", "not a png", "the capture folder itself"])
def test_r2_a_capture_destination_is_refused_before_queueing_and_before_execution(w, tmp_path, target):
    dest = _shot_targets(w, tmp_path)[target]
    before = dest.read_bytes() if dest.is_file() else None
    w.effect = lambda c: Path(c["path"]).write_bytes(b"fake screenshot pixels")
    c = {"op": "shot", "path": str(dest), "envelope": w.envelope(protected=[{"path": str(dest), "sha256": "0" * 64}])}   # an envelope on a capture changes nothing
    why, p = w.queue(c)
    assert p is None and any("CAPTURE DESTINATION" in x for x in why), why
    forged = w.d / "cmd" / "1.json"
    forged.write_text(json.dumps(dict(c, session=w.session["session"], queued_epoch=time.time())), "utf-8")
    text = w.drive()
    assert text.startswith("REFUSED at execution") and "CAPTURE DESTINATION" in text and w.ran == []
    assert (dest.read_bytes() if dest.is_file() else None) == before


def test_r2_a_destination_that_appears_after_queueing_is_refused_at_execution(w):
    dest = w.d / "shots" / "a.png"
    why, p = w.queue({"op": "shot", "path": str(dest)})
    assert why == []
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(b"written by something else in the meantime")
    w.effect = lambda c: Path(c["path"]).write_bytes(b"fake screenshot pixels")
    assert "already exists" in w.drive() and w.ran == [] and dest.read_bytes() == b"written by something else in the meantime"


@pytest.mark.parametrize("kind", ["shot", "view"])
def test_r2_a_capture_or_view_that_changes_any_other_file_is_an_error_and_taints_the_session(w, kind):
    ref = w.d / "protected_reference.png"
    ref.write_bytes(b"original reference pixels")
    w.effect = lambda c: ref.write_bytes(b"a different size of bytes")                               # an application side that writes somewhere it must not
    why, p = w.queue({"op": "shot", "path": str(w.d / "shots" / "a.png")} if kind == "shot" else VIEW)
    text = w.drive()
    assert why == [] and text.startswith("ERROR") and "BOUNDARY VIOLATED" in text and "protected_reference.png" in text
    assert json.loads((w.d / "SESSION.json").read_text())["tainted"]


# ---- Q5-R2b: publication never overwrites, also when the file arrives late --------------------------------------------------------------------------------
SENTINEL = b"existing evidence must survive"


def test_r2b_a_file_that_arrives_at_the_destination_after_validation_survives_and_the_capture_fails(w):
    """Codex's reproduction: another writer creates the destination after every existence check, just before the application's screenshot writer runs"""
    dest = w.d / "shots" / "new.png"
    events = []

    def late_collision(c):
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(SENTINEL)                                                                   # arrives after authorization at execution, before the writer
        events.append("evidence created late")
        Path(c["path"]).write_bytes(b"fake capture bytes")                                           # the application's writer, writing where the driver told it to
        events.append("capture writer called")
    w.effect = late_collision
    why, p = w.queue({"op": "shot", "path": str(dest)})
    assert why == []
    text = w.drive()
    assert events == ["evidence created late", "capture writer called"] and len(w.ran) == 1
    assert dest.read_bytes() == SENTINEL                                                             # the late file is unchanged
    assert text.startswith("ERROR") and "CAPTURE NOT PUBLISHED" in text and p.with_suffix(".done").read_text() == text
    assert Path(w.ran[0]["path"]) != dest and Path(w.ran[0]["path"]).parent == w.d / "shots" / ".staging"   # the application was never given the destination
    assert Path(w.ran[0]["path"]).read_bytes() == b"fake capture bytes"                              # the capture itself is kept, unpublished
    assert w.drive() is None and len(w.ran) == 1                                                     # not replayed
    disk = json.loads((w.d / "SESSION.json").read_text())
    assert disk["halted"] is None and disk["tainted"] is None                                        # a collision is a failed capture, not a broken session


def test_r2b_the_sender_reports_the_collision_as_a_failure(w):
    dest = w.d / "shots" / "new.png"
    w.effect = lambda c: (dest.parent.mkdir(exist_ok=True), dest.write_bytes(SENTINEL), Path(c["path"]).write_bytes(b"fake capture bytes"))
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            w.drive()
            time.sleep(0.02)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    try:
        code, msg = DE.send(w.d, {"op": "shot", "path": str(dest)}, timeout=5, alive=lambda pid: True, poll=0.05, repo=w.repo, preflight=w.preflight)
        assert code == DE.FAILED and "CAPTURE NOT PUBLISHED" in msg and dest.read_bytes() == SENTINEL and len(w.ran) == 1
    finally:
        stop.set()
        t.join(2)


def test_r2b_control_a_fresh_capture_is_published_once_and_its_staging_file_is_removed(w):
    dest = w.d / "shots" / "fresh.png"
    why, p = w.queue({"op": "shot", "path": str(dest)})
    assert why == [] and w.drive() == "ok" and dest.read_bytes() == b"fake capture bytes" and len(w.ran) == 1
    assert w.ran[0]["final_path"] == str(dest) and not Path(w.ran[0]["path"]).exists() and list((w.d / "shots" / ".staging").iterdir()) == []
    assert w.drive() is None and len(w.ran) == 1


def test_r2b_publication_is_exclusive_creation_and_an_application_that_wrote_nothing_is_a_failure(w, tmp_path):
    stage, dest = tmp_path / "stage.png", tmp_path / "dest.png"
    stage.write_bytes(b"capture")
    dest.write_bytes(SENTINEL)
    assert "CAPTURE NOT PUBLISHED" in DE.publish_capture(stage, dest) and dest.read_bytes() == SENTINEL and stage.read_bytes() == b"capture"
    dest.unlink()
    assert DE.publish_capture(stage, dest) == "ok" and dest.read_bytes() == b"capture" and not stage.exists()
    assert "CAPTURE NOT WRITTEN" in DE.publish_capture(stage, tmp_path / "other.png") and not (tmp_path / "other.png").exists()
    w.effect = lambda c: None                                                                        # the application reports success and writes nothing
    why, p = w.queue({"op": "shot", "path": str(w.d / "shots" / "a.png")})
    assert "CAPTURE NOT WRITTEN" in w.drive() and not (w.d / "shots" / "a.png").exists()
    assert any("staging folder" in x for x in w.queue({"op": "shot", "path": str(w.d / "shots" / ".staging" / "x.png")})[0])   # the staging folder is never a destination


# ---- Q5-R3: a started request is never run again ------------------------------------------------------------------------------------------------------------
def _request_of(w, kind):
    if kind == "shot":
        return {"op": "shot", "path": str(w.d / "shots" / "new.png")}
    return VIEW if kind == "view" else w.request()


KINDS = ["shot", "view", "mutating"]


@pytest.mark.parametrize("kind", KINDS)
def test_r3_control_each_kind_runs_exactly_once(w, kind):
    why, p = w.queue(_request_of(w, kind))
    assert why == [] and [w.drive(), w.drive(), w.drive()] == ["ok", None, None] and len(w.ran) == 1
    assert json.loads((w.d / "SESSION.json").read_text())["halted"] is None and w.session.get("halted") is None


@pytest.mark.parametrize("kind", KINDS)
def test_r3_a_postflight_that_cannot_be_completed_halts_the_session_and_nothing_is_run_again(w, kind):
    why, p = w.queue(_request_of(w, kind))
    with patch.object(DE, "verify_after", side_effect=OSError("fixture: filesystem read failed after execution")):
        first = w.drive()
        again = [w.drive() for _ in range(3)]                                                        # the live driver polls again after any failure
    assert len(w.ran) == 1 and "OUTCOME UNKNOWN" in first and "SESSION HALTED" in first and again == [None, None, None]
    assert p.with_suffix(".started").exists() and "OUTCOME UNKNOWN" in p.with_suffix(".done").read_text()
    assert w.session["halted"] and json.loads((w.d / "SESSION.json").read_text())["halted"]
    for k in KINDS:                                                                                  # nothing of any kind is queued or run in a halted session
        why, p2 = w.queue(_request_of(w, k) if k != "shot" else {"op": "shot", "path": str(w.d / "shots" / "later.png")})
        assert p2 is None and any("SESSION HALTED" in x for x in why)
    forged = w.d / "cmd" / "1.json"
    forged.write_text(json.dumps(dict(VIEW, session=w.session["session"], queued_epoch=time.time())), "utf-8")
    assert "SESSION HALTED" in DE.process_next(w.d, w.session, w.repo, w.execute, preflight=w.preflight) and len(w.ran) == 1
    assert forged.with_suffix(".done").read_text().startswith("REFUSED")


def _failing_writes(match):
    original = Path.write_text

    def write(path, *a, **k):
        if match(path):
            raise OSError("fixture: write failed")
        return original(path, *a, **k)
    return patch.object(Path, "write_text", write)


@pytest.mark.parametrize("kind", KINDS)
def test_r3_a_result_that_cannot_be_written_halts_the_session_and_nothing_is_run_again(w, kind):
    why, p = w.queue(_request_of(w, kind))
    with _failing_writes(lambda path: path == p.with_suffix(".done")):                               # Codex's receipt reproduction, for every kind
        first = w.drive()
        again = [w.drive() for _ in range(3)]
    assert len(w.ran) == 1 and "RESULT NOT RECORDED" in first and again == [None, None, None]
    assert p.with_suffix(".started").exists() and not p.with_suffix(".done").exists()                # started, no result: it stays that way
    assert w.session["halted"] and json.loads((w.d / "SESSION.json").read_text())["halted"]
    assert w.drive() is None and len(w.ran) == 1                                                     # also once the disk works again


@pytest.mark.parametrize("kind", KINDS)
def test_r3_when_nothing_at_all_can_be_persisted_the_stop_is_held_in_memory(w, kind):
    why, p = w.queue(_request_of(w, kind))
    other = w.d / "cmd" / "2.json"
    other.write_text(json.dumps(dict(VIEW, session=w.session["session"], queued_epoch=time.time() + 1)), "utf-8")
    with _failing_writes(lambda path: path.suffix == ".done" or path.name == "SESSION.json"):        # neither the result nor the halt can be written
        first = w.drive()
        again = [w.drive() for _ in range(3)]
    assert len(w.ran) == 1 and "RESULT NOT RECORDED" in first and w.session["halted"]
    assert all(x is None or x.startswith("REFUSED") for x in again)
    assert json.loads((w.d / "SESSION.json").read_text())["halted"] is None                          # the disk never learned of it: only the driver's memory holds the stop
    assert w.drive().startswith("REFUSED") and len(w.ran) == 1 and other.with_suffix(".done").read_text().startswith("REFUSED")


@pytest.mark.parametrize("kind", KINDS)
def test_r3_a_started_request_without_a_result_is_never_picked_up_even_by_a_driver_with_no_memory_of_it(w, kind):
    why, p = w.queue(_request_of(w, kind))
    DE.mark_started(p)                                                                               # as if the driver had lost everything after starting it
    fresh = dict(w.session)
    text = DE.process_next(w.d, fresh, w.repo, w.execute, preflight=w.preflight)
    assert "SESSION HALTED" in text and "outcome is unknown" in text and w.ran == [] and fresh["halted"] and not p.with_suffix(".done").exists()
    assert DE.process_next(w.d, dict(w.session), w.repo, w.execute, preflight=w.preflight) is None and w.ran == []   # another memoryless driver reads the halt from disk


@pytest.mark.parametrize("kind", KINDS)
def test_r3_a_request_whose_start_cannot_be_recorded_is_not_run(w, kind):
    why, p = w.queue(_request_of(w, kind))
    with _failing_writes(lambda path: path.suffix == ".started"):
        text = w.drive()
    assert "SESSION HALTED" in text and "nothing was executed" in text and w.ran == [] and w.drive().startswith("REFUSED") and w.ran == []


def test_r3_a_step_that_raises_is_still_exactly_once_and_does_not_halt(w):
    def boom(c):
        raise RuntimeError("the step failed")
    w.effect = boom
    for kind in KINDS:
        why, p = w.queue(_request_of(w, kind))
        assert w.drive().startswith("ERROR") and w.drive() is None
    assert len(w.ran) == 3 and w.session.get("halted") is None


def test_r3_the_sender_reports_an_unknown_outcome_and_never_requeues(w):
    stop = threading.Event()

    def loop():
        with patch.object(DE, "verify_after", side_effect=OSError("fixture: postflight failed")):
            while not stop.is_set():
                w.drive()
                time.sleep(0.02)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    try:
        code, msg = DE.send(w.d, VIEW, timeout=5, alive=lambda pid: True, poll=0.05, repo=w.repo, preflight=w.preflight)
        assert code == DE.FAILED and "OUTCOME UNKNOWN" in msg and len(w.ran) == 1
        code, msg = DE.send(w.d, VIEW, timeout=5, alive=lambda pid: True, poll=0.05, repo=w.repo, preflight=w.preflight)
        assert code == DE.REFUSED and "SESSION HALTED" in msg and "nothing was queued" in msg and len(w.ran) == 1
    finally:
        stop.set()
        t.join(2)


# ---- refused mutations: each requirement, at queue time ----------------------------------------------------------------------------------------------------
def test_candidate_identity_is_required(w):
    why, _ = w.queue(w.request(envelope=w.envelope(candidate_sha256="d" * 64)))
    assert any("CANDIDATE IDENTITY: the envelope is for" in x for x in why)
    why, _ = w.queue(w.request(envelope=w.envelope(product_id="avatar-b")))
    assert any("CANDIDATE IDENTITY" in x for x in why)
    w.copy.write_bytes(b"someone saved over the working copy")
    why, _ = w.queue(w.request())
    assert any("no longer has the bytes" in x for x in why)


def test_a_session_without_a_subject_or_that_opened_other_bytes_runs_no_mutation(tmp_path):
    w = World(tmp_path)
    (w.d / "SUBJECT.json").unlink()
    assert any("SUBJECT" in x for x in w.queue(w.request())[0])
    w2 = World(tmp_path / "second")
    w2.session = DE.begin_session(w2.d, 4242, subject={"path": "other.blend", "sha256": "e" * 64})
    assert any("did not record opening the working copy" in x for x in w2.queue(w2.request())[0])


def test_authority_is_required_and_an_unreadable_authority_is_not_an_authorization(w):
    for kw, word in ((dict(status="CLOSED"), "no ACTIVE authorization"), (dict(regions=("shoulder-left",)), "no ACTIVE authorization"), (dict(raw="{broken"), "cannot be read"),
                     (dict(raw=json.dumps({"schema": DE.AUTHORITY_SCHEMA, "product_id": "avatar-b", "authorizations": []})), "cannot be read")):
        w.authority(**kw)
        why, p = w.queue(w.request())
        assert p is None and any("AUTHORITY" in x and word in x for x in why), (kw, why)
    DE.authority_path(w.repo, PRODUCT).unlink()
    assert any("no diagnostic authority is recorded" in x for x in w.queue(w.request())[0])
    w.authority()
    assert any("it must name a region and an operation" in x for x in w.queue(w.request(envelope=w.envelope(operation="applied_authoring")))[0])


def test_a_pause_or_hold_refuses_and_a_lifted_hold_does_not(w):
    hold = {"id": "pause-forearm", "regions": [REGION], "by": "Owner", "date": "2026-11-12", "reason": "do not resume automatically"}
    w.authority(holds=[hold])
    why, p = w.queue(w.request())
    assert p is None and any("HOLD pause-forearm" in x for x in why)
    w.authority(holds=[{**hold, "regions": ["*"]}])
    assert any("HOLD" in x for x in w.queue(w.request())[0])
    w.authority(holds=["not a record"])
    assert any("unreadable hold is in force" in x for x in w.queue(w.request())[0])
    w.authority(holds=[{**hold, "regions": ["shoulder-left"]}])                                      # a hold on another region
    assert w.queue(w.request())[0] == []
    w.authority(holds=[{**hold, "lifted": {"by": "Owner", "date": "2026-11-13", "quote": "resume the forearm round"}}])
    assert w.queue(w.request())[0] == []


def test_reference_requirements_are_enforced_and_an_evaluation_error_refuses(w):
    w.refs = ["no visual reference for view inner"]
    why, p = w.queue(w.request())
    assert p is None and why == ["REFERENCES: no visual reference for view inner"]

    def broken(*a, **k):
        raise OSError("contract unreadable")
    c = dict(w.request(), session=w.session["session"], queued_epoch=time.time())
    assert any("could not be evaluated" in x for x in DE.authorize(w.repo, w.d, c, w.session, phase="queue", preflight=broken))


def test_the_real_reference_gate_is_what_runs_by_default(w):
    """no preflight injected: factory.avatar.reference_package.authoring_preflight itself refuses a product with no package"""
    c = dict(w.request(), session=w.session["session"], queued_epoch=time.time())
    why = DE.authorize(w.repo, w.d, c, w.session, phase="queue")
    assert any(x.startswith("REFERENCES:") for x in why), why


def test_the_declared_output_boundary_is_checked_before_queueing(w, tmp_path):
    for od in (str(tmp_path / "elsewhere"), str(w.d), str(w.d / "cmd"), str(w.d / "cmd_quarantine" / "x"), None):
        assert any("OUTPUT BOUNDARY: output_dir" in x for x in w.queue(w.request(envelope=w.envelope(output_dir=od)))[0]), od
    why, _ = w.queue(w.request(envelope=w.envelope(outputs=[str(w.d / "steps" / "x.blend")])))
    assert any("declared output" in x and "outside output_dir" in x for x in why)
    why, _ = w.queue({"op": "shot", "path": str(tmp_path / "outside.png")})
    assert any("CAPTURE DESTINATION: a capture is written only inside" in x for x in why)
    why, _ = w.queue(w.request(envelope=w.envelope(protected=[{"path": str(w.original), "sha256": "0" * 64}])))
    assert any("PROTECTED FILE" in x for x in why)


def test_a_step_changed_after_its_envelope_was_written_is_refused(w):
    env = w.envelope()
    w.mutate.write_text(MUTATING_STEP + "bpy.ops.wm.save_mainfile()\n", "utf-8")
    assert any("STEP IDENTITY" in x for x in w.queue(w.request(envelope=env))[0])


# ---- between queueing and execution ------------------------------------------------------------------------------------------------------------------------
def test_authority_that_changes_after_queueing_refuses_at_execution(w):
    why, p = w.queue(w.request())
    assert why == []
    w.authority(holds=[{"id": "pause", "regions": [REGION], "by": "Owner", "date": "2026-11-12", "reason": "stop"}])   # the owner pauses the work while the request waits
    text = w.drive()
    assert text.startswith("REFUSED at execution") and "HOLD pause" in text and "AUTHORITY CHANGED AFTER QUEUEING" in text and w.ran == []
    assert not p.with_suffix(".started").exists()
    w.authority(holds=[])                                                                            # even a change back to a permissive state is not the state it was queued against...
    why, p2 = w.queue(w.request())
    w.authority(status="ACTIVE", regions=(REGION, "forearm-right"))                                  # ...and a permissive edit after queueing still refuses: re-queue
    assert "AUTHORITY CHANGED AFTER QUEUEING" in w.drive() and w.ran == []


def test_references_a_working_copy_or_a_step_that_change_after_queueing_refuse_at_execution(w):
    why, p = w.queue(w.request())
    w.refs = ["the package is stale: the package describes candidate dddd, not cccc"]
    assert "REFERENCES: the package is stale" in w.drive() and w.ran == []
    w.refs = []
    why, p = w.queue(w.request())
    w.mutate.write_text(MUTATING_STEP + "# edited\n", "utf-8")
    assert "STEP IDENTITY" in w.drive() and w.ran == []
    w.mutate.write_text(MUTATING_STEP, "utf-8")
    why, p = w.queue(w.request())
    w.copy.write_bytes(b"changed")
    assert "CANDIDATE IDENTITY" in w.drive() and w.ran == []


def test_stale_requests_never_run(w):
    why, p = w.queue(w.request())
    assert "STALE REQUEST: queued" in w.drive(now=time.time() + DE.MAX_AGE_S + 5) and w.ran == []     # too old
    why, p = w.queue(w.request())
    old_session = w.session
    w.session = DE.begin_session(w.d, 4243, subject=old_session["opened"])                             # a new session starts: the leftover is quarantined, not run
    assert w.drive() is None and w.ran == [] and (w.d / "cmd_quarantine" / p.name).is_file()
    foreign = w.d / "cmd" / "9.json"
    foreign.write_text(json.dumps(dict(w.request(), session=old_session["session"], queued_epoch=time.time())), "utf-8")
    assert w.drive() is None and w.ran == [] and (w.d / "cmd_quarantine" / "9.done").read_text().startswith("REFUSED")
    nosess = w.d / "cmd" / "10.json"
    nosess.write_text(json.dumps(dict(w.request(), queued_epoch=time.time())), "utf-8")               # the pre-recovery request format
    assert w.drive() is None and w.ran == []


# ---- after execution ---------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("damage, word", [
    (lambda w: w.copy.write_bytes(b"saved over"), "working copy"),
    (lambda w: w.original.write_bytes(b"overwritten original"), "protected file"),
    (lambda w: (w.d / "steps" / "new_file.py").write_text("x"), "outside what the request may write"),
    (lambda w: (w.d / "stray.blend").write_bytes(b"x"), "outside what the request may write"),
])
def test_a_step_that_breaks_its_boundary_is_an_error_and_taints_the_session(w, damage, word):
    w.effect = lambda c: damage(w)
    why, p = w.queue(w.request())
    text = w.drive()
    assert text.startswith("ERROR") and "BOUNDARY VIOLATED" in text and word in text and len(w.ran) == 1
    assert json.loads((w.d / "SESSION.json").read_text())["tainted"]
    if word == "working copy":
        w.copy.write_bytes(b"working copy bytes")
    if word == "protected file":
        w.original.write_bytes(b"protected original")
    w.session = json.loads((w.d / "SESSION.json").read_text())
    why, p2 = w.queue(w.request())
    assert p2 is None and any("SESSION TAINTED" in x for x in why)                                     # nothing further mutates in this session
    w.effect = None
    assert w.queue(VIEW)[0] == [] and w.drive() == "ok"                                                # viewing stays available in a tainted (not halted) session


def test_a_failing_step_reports_its_error_and_is_not_replayed(w):
    def boom(c):
        raise RuntimeError("the step failed")
    w.effect = boom
    why, p = w.queue(w.request())
    assert w.drive().startswith("ERROR") and "the step failed" in p.with_suffix(".done").read_text() and w.drive() is None and len(w.ran) == 1


# ---- the live project record ---------------------------------------------------------------------------------------------------------------------------------
def test_the_lord_z_authority_record_currently_holds_the_forearm():
    """since Gary's 2026-11-17 whole-arm authorization (ONE separate candidate lineage, both arms) the two whole-arm scopes are authorized; the forearm-only authorizations of
    2026-11-15 and 2026-11-17 are used and superseded, the right forearm on its own is still held, and no other region has an authorization"""
    repo = Path(__file__).resolve().parents[3]
    sha, why = DE.authority_state(repo, "lord-z", "forearm-right", "target_development")
    assert sha and any(x.startswith("HOLD") for x in why), why
    assert DE.authority_state(repo, "lord-z", "arm-left", "target_development")[1] == [] and DE.authority_state(repo, "lord-z", "arm-right", "target_development")[1] == []
    assert DE.authority_state(repo, "lord-z", "forearm-left", "target_development")[1]              # its one-target allowances were used: nothing is inherited from them
    assert DE.authority_state(repo, "lord-z", "torso", "target_development")[1]


def test_a_mutating_step_that_returns_leaves_the_queues_own_receipt_of_what_it_ran_on_and_what_it_wrote(w):
    """review 2026-11-15 finding 1: a file a step exports is tied to the asset and the body part only by what the QUEUE observed (factory.qa.region_form reads this receipt).
    Also: the step authorization passes the recipe the envelope names to the reference stage (finding 3)."""
    out = w.d / "out" / "target.blend"
    w.effect = lambda c: out.write_bytes(b"exported by the step")
    why, _ = w.queue(w.request(envelope=w.envelope(recipe_id="reference-surface-conformation")))
    assert why == [] and w.drive() == "ok"
    rc = sorted((w.d / "cmd").glob("*.receipt"))
    assert len(rc) == 1 and not list((w.d / "cmd").glob("*.receipt.json"))                                 # never a *.json: it is not read as a request
    doc = json.loads(rc[0].read_text("utf-8"))
    assert doc["schema"] == DE.STEP_RECEIPT_SCHEMA and doc["product_id"] == PRODUCT and doc["region"] == REGION and doc["candidate_sha256"] == CAND
    assert doc["recipe_id"] == "reference-surface-conformation" and doc["step"]["sha256"] == DE._sha(w.mutate)
    assert doc["outputs"] == [{"path": str(out), "sha256": DE._sha(out)}] and doc["opened"]["sha256"] == DE._sha(w.copy) and doc["declared_outputs_missing"] == []
    assert set(w.recipes) == {"reference-surface-conformation"}                                             # asked at queueing and again at execution
    assert DE.unfinished(w.d) == []                                                                        # the receipt is not a pending request

