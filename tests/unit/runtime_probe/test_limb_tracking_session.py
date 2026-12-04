"""The cued limb_tracking recorder: its plan is the scope's sequence, its summary never invents a value, and a movement cue is only spoken while the capture is alive.

Codex review of c82955d4, R1: a capture that died after start-up still spoke every cue and reported RECORDED with exit 0.  The lifecycle cases below run the real main() with
a toy clock, socket, capture process and speech; the read-back cases run the real verifier on a toy ffprobe answer.  No ffmpeg, VRChat or headset is started."""
import contextlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import hashlib

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "runtime_probe"))
import limb_tracking_session as S  # noqa: E402


def test_the_plan_is_six_wrist_positions_then_the_crouch_from_front_and_side_and_tells_nobody_to_quit():
    steps = [k for k, _, _ in S.plan()]
    assert [k for k in steps if k.startswith("W")] == ["W1_arms_at_sides", "W2_forward_palms_down", "W3_forward_palms_facing", "W4_forward_palms_up", "W5_elbows_bent_palms_down", "W6_controllers_together"]
    for view in ("front", "side"):
        i = [steps.index("L_%s_%s" % (view, s)) for s in ("stand", "crouch", "hold", "rise", "stand_again")]
        assert i == sorted(i)
    assert steps.index("L_front_stand") < steps.index("L_side_stand") and steps[0] == "ready" and steps[-1] == "L_side_stand_again"
    assert all(h == 7.5 for k, _, h in S.plan(hold=7.5) if k.startswith("W"))
    assert not any("quit" in w.lower() or "finished" in w.lower() for _, w, _ in S.plan())            # closing words come only after the read-back
    assert "quit" in S.SAY_DONE.lower() and "stay" in S.SAY_CHECKING.lower() and "stay" in S.SAY_FAILED_MID.lower() and "stay" in S.SAY_NOT_VERIFIED.lower()


def test_the_summary_reports_only_what_was_sent_within_each_step_and_lists_the_rest_as_absent():
    steps = [{"step": "a", "t_cue_start": 0.0, "t_cue_done": 1.0}, {"step": "b", "t_cue_start": 5.0, "t_cue_done": 6.0}]
    lines = [{"t": 0.5, "address": S.PREFIX + "Upright", "value": 0.2},        # during the cue itself: not counted for the step
             {"t": 2.0, "address": S.PREFIX + "Upright", "value": 1.0}, {"t": 3.0, "address": S.PREFIX + "Upright", "value": 0.9},
             {"t": 7.0, "address": S.PREFIX + "Upright", "value": 0.4}, {"t": 7.5, "address": S.PREFIX + "Grounded", "value": True},
             {"t": 8.0, "address": S.PREFIX + "SomethingElse", "value": 3}]
    out = S.summarize(lines, steps)
    assert out["steps"][0]["values"] == {"Upright": {"n": 2, "min": 0.9, "max": 1.0, "last": 0.9}}
    assert out["steps"][1]["values"] == {"Upright": {"n": 1, "min": 0.4, "max": 0.4, "last": 0.4}}        # a boolean is not a number to average; an unwatched name is not reported
    assert "VelocityY" in out["absent"] and "Upright" not in out["absent"] and "Grounded" not in out["absent"]
    assert S.summarize([], steps)["steps"][0]["values"] == {} and set(S.summarize([], steps)["absent"]) == set(S.WATCHED)


# ---- the lifecycle, through the real main() ---------------------------------------------------------------------------------------------------------

class World:
    """a toy clock, capture process, file and socket.  `dies_at`: the capture process exits then; `stalls_at`: its file stops growing then (process still running);
    `grows`: bytes per second while recording; `osc`: whether the client sends anything; `exit_rc`: what ffmpeg returns when asked to stop."""

    tracking_messages = ()

    def __init__(self, tmp, monkeypatch, *, dies_at=None, stalls_at=None, grows=1000, osc=True, exit_rc=0, probe=None, start_dead=False, stall_after_start=None, live=True, confirmed=True, frozen_recording=False, extra=()):
        self.stall_after_start = stall_after_start
        self.confirmed, self.extra, self.popen_args, self.tmp = confirmed, list(extra), None, tmp
        self.t, self.said, self.started_at, self.stopped_at = 0.0, [], None, None
        self.dies_at, self.stalls_at, self.grows, self.osc, self.exit_rc, self.start_dead = dies_at, stalls_at, grows, osc, exit_rc, start_dead
        self.probe = probe
        self.out = tmp / "session"
        w = self

        class Proc:
            class stdin:  # noqa: N801
                @staticmethod
                def write(b):
                    w.stopped_at = w.t

                @staticmethod
                def flush():
                    pass

            def poll(self):
                if w.start_dead:
                    return 1
                if w.dies_at is not None and w.t >= w.dies_at:
                    return 1
                return w.exit_rc if w.stopped_at is not None else None

            def wait(self, timeout=None):
                return self.poll()

            def kill(self):
                w.stopped_at = w.t

        class Sock:
            def bind(self, addr):
                pass

            def settimeout(self, s):
                self.timeout = s

            def recvfrom(self, n):
                w.t += getattr(self, "timeout", 0.1)
                if not w.osc:
                    raise S.socket.timeout()
                return b"pkt", ("127.0.0.1", 1)

        def popen(args, **kw):
            w.started_at = w.t
            w.popen_args = list(args)
            kw["stderr"].close()
            return Proc()

        def size(path):
            if w.started_at is None or w.start_dead:
                return 0
            stall = None if w.stall_after_start is None else w.started_at + w.stall_after_start
            end = min(x for x in (w.t, w.dies_at, w.stalls_at, stall, w.stopped_at) if x is not None)
            return int(max(0.0, end - w.started_at) * w.grows)

        def say(text, silent):
            w.said.append((round(w.t, 1), text))
            w.t += 1.0

        def verify(path, rc, need, fps):
            if w.probe is not None:
                return w.probe(rc, need)
            recorded = (w.stopped_at or 0.0) - w.started_at
            ok = rc == 0 and recorded + S.COVER_TOLERANCE >= need
            return {"ok": ok, "problems": [] if ok else ["toy: rc %s, %.1f s recorded, %.1f s needed" % (rc, recorded, need)], "duration_s": recorded, "video_packets": int(recorded * fps), "needed_s": need}

        monkeypatch.setattr(S.socket, "socket", lambda *a, **k: Sock())
        monkeypatch.setattr(S.subprocess, "Popen", popen)
        monkeypatch.setattr(S.time, "time", lambda: w.t)
        monkeypatch.setattr(S.time, "sleep", lambda s: setattr(w, "t", w.t + s))
        monkeypatch.setattr(S, "parse", lambda data: [(S.PREFIX + "Upright", 0.5)])
        monkeypatch.setattr(S, "parse_messages", lambda data: [(S.PREFIX + "Upright", "f", [0.5])] + list(self.tracking_messages))
        monkeypatch.setattr(S, "say", say)
        monkeypatch.setattr(S, "capture_progress", size)
        monkeypatch.setattr(S, "verify_recording", verify)
        self.live_now, self.image_bytes, self.receipt, self.reviewed = live, b"toy image A: the avatar in the mirror", None, None
        still = bytes([10, 200] * (S.SIG_W * S.SIG_H // 2))

        def signatures(path, times):
            frozen = frozen_recording if Path(path).name == "vrchat.mp4" else not w.live_now
            return [still for _ in times] if frozen else [bytes([(i * 40 + j) % 256 for j in range(S.SIG_W * S.SIG_H)]) for i, _ in enumerate(times)]

        def toy_ffmpeg(args, **kw):
            """stands in for ffmpeg in preflight(): writes the clip / image it was asked for, and (like `ffmpeg -n`) never replaces an existing file"""
            target = Path(args[-1])
            if target.exists():
                return SimpleNamespace(returncode=1, stdout="", stderr="File exists")
            target.write_bytes(w.image_bytes if target.suffix == ".jpg" else b"toy-mp4 " + w.image_bytes)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(S, "frame_signatures", signatures)
        monkeypatch.setattr(S.subprocess, "run", toy_ffmpeg)

    BASE = ["--candidate", "toy:1", "--wait", "1"]

    def preflight_only(self, extra=()):
        """the first documented command: -> (exit code, what it printed)"""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = S.main([str(self.out)] + self.BASE + ["--preflight-only"] + list(extra))
        doc = json.JSONDecoder().raw_decode(buf.getvalue()[buf.getvalue().index("{"):])[0]
        if doc.get("receipt"):
            self.receipt, self.reviewed = doc["receipt"], doc["image_sha256"]
        return rc, doc

    def session(self, receipt=None, sha=None, by="toy operator", extra=()):
        """the second documented command, with whatever confirmation is handed in"""
        args = [str(self.out)] + self.BASE + self.extra + list(extra)
        if receipt is not None:
            args += ["--content-confirmed", str(receipt)]
        if sha is not None:
            args += ["--content-sha256", sha]
        if by is not None:
            args += ["--content-by", by]
        rc = S.main(args)
        return rc, json.loads((self.out / "session.json").read_text(encoding="utf-8"))

    def run(self):
        """the documented workflow end to end: preflight, a person looks at that image, session confirmed with its receipt and its hash"""
        if not self.confirmed:
            return self.session(by=None)
        was, self.live_now = self.live_now, True                    # the reviewed capture was live; `live` describes the picture when the session itself starts
        rc, doc = self.preflight_only(self.extra)
        assert rc == 0, doc
        self.live_now = was
        return self.session(self.receipt, self.reviewed)

    def positions_cued(self):
        return [t for _, t in self.said if t.startswith("Position")]

    def spoke(self, text):
        return any(t == text for _, t in self.said)


N_STEPS = len(S.plan())


def test_a_complete_session_is_recorded_only_after_the_capture_is_stopped_and_read_back(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    rc, doc = w.run()
    assert rc == 0 and doc["result"] == "RECORDED" and doc["complete"] is True
    assert doc["steps_completed"] == doc["steps_planned"] == N_STEPS and len(w.positions_cued()) == 6
    assert doc["video"]["state"] == "RECORDED_AND_READ_BACK" and doc["video"]["ffmpeg_rc"] == 0 and doc["video"]["read_back"]["ok"] is True
    order = [t for _, t in w.said]
    assert order.index(S.SAY_CHECKING) < order.index(S.SAY_DONE) and order[-1] == S.SAY_DONE
    told_to_quit_at = next(t for t, text in w.said if text == S.SAY_DONE)
    assert w.stopped_at is not None and w.stopped_at <= told_to_quit_at                # the recorder finished the file before anyone was told VRChat may close
    assert doc["osc"]["state"] == "RECEIVING" and doc["osc"]["packets_recorded"] > 0


def test_a_complete_video_without_osc_is_video_only_and_says_osc_was_not_received(tmp_path, monkeypatch):
    rc, doc = World(tmp_path, monkeypatch, osc=False).run()
    assert rc == 0 and doc["result"] == "RECORDED_VIDEO_ONLY" and doc["complete"] is True and doc["osc"]["state"] == "OSC_NOT_RECEIVED"
    assert set(doc["osc_summary"]["absent"]) == set(S.WATCHED)


@pytest.mark.parametrize("dies_at", [8.0, 30.0, 70.0], ids=["before the first position", "between positions", "during the crouch"])
def test_a_capture_that_dies_after_start_stops_the_cues_keeps_the_partial_and_is_incomplete(tmp_path, monkeypatch, dies_at):
    w = World(tmp_path, monkeypatch, dies_at=dies_at)
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "CAPTURE_FAILED_DURING_SEQUENCE" and doc["complete"] is False
    assert doc["video"]["state"] == "CAPTURE_FAILED_DURING_SEQUENCE" and "ffmpeg exited" in doc["video"]["why"] and doc["video"]["ffmpeg_rc"] == 1
    assert doc["steps_completed"] < N_STEPS and len(doc["steps"]) < N_STEPS
    assert not [t for t, text in w.said if t > dies_at + 1.5 and (text.startswith("Position") or "Crouch" in text or "Stand" in text or "Turn" in text)]     # no movement cue after the failure was seen
    assert w.spoke(S.SAY_FAILED_MID) and not w.spoke(S.SAY_DONE) and not w.spoke(S.SAY_CHECKING)
    assert (w.out / "osc.jsonl").is_file() and "kept" in doc["video"]["partial"]                  # partial evidence preserved and labelled


def test_a_capture_whose_file_stops_growing_is_a_failure_even_while_its_process_runs(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, stalls_at=30.0)
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "CAPTURE_FAILED_DURING_SEQUENCE" and "stopped growing" in doc["video"]["why"] and "no new frame" in doc["video"]["why"]
    assert doc["steps_completed"] < N_STEPS and not w.spoke(S.SAY_DONE)
    assert not [t for t, text in w.said if t > 30.0 + S.STALL_SECONDS + 1.5 and text.startswith("Position")]


def test_a_file_that_is_not_growing_at_start_is_not_a_started_recording(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, grows=0)
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "VIDEO_NOT_STARTED" and not w.positions_cued() and "steps" not in doc
    w = World(tmp_path / "b", monkeypatch, stall_after_start=1.0)                                # one non-zero sample and then nothing: the old single check passed this
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "VIDEO_NOT_STARTED" and doc["video"]["frames_first_sample"] > 0 and not w.positions_cued()


def test_without_a_capturable_window_nothing_is_cued_and_the_session_says_so(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, start_dead=True, osc=False)
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "VIDEO_NOT_STARTED" and doc["video"]["state"] == "VIDEO_NOT_STARTED" and doc["candidate_id"] == "toy:1"
    assert not w.positions_cued() and "steps" not in doc and w.spoke(S.SAY_NOT_STARTED)
    assert doc["osc"]["state"] == "OSC_NOT_RECEIVED"


@pytest.mark.parametrize("case", ["ffmpeg exit 1", "unreadable", "too short"])
def test_a_finished_capture_that_does_not_verify_is_not_recorded(tmp_path, monkeypatch, case):
    probes = {"unreadable": lambda rc, need: {"ok": False, "problems": ["the file does not read back: toy"], "duration_s": None, "video_packets": None, "needed_s": need},
              "too short": lambda rc, need: {"ok": False, "problems": ["the video is 12.0 s long but the last movement step ended at %.1f s" % need], "duration_s": 12.0, "video_packets": 240, "needed_s": need}}
    w = World(tmp_path, monkeypatch, exit_rc=1 if case == "ffmpeg exit 1" else 0, probe=probes.get(case))
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "RECORDING_NOT_VERIFIED" and doc["complete"] is False and doc["video"]["state"] == "RECORDING_NOT_VERIFIED"
    assert doc["steps_completed"] == N_STEPS                                             # every movement was cued; the session is still not a success
    assert w.spoke(S.SAY_NOT_VERIFIED) and not w.spoke(S.SAY_DONE)


# ---- the read-back itself -------------------------------------------------------------------------------------------------------------------------

def _ffprobe(monkeypatch, stdout="", rc=0, raises=None):
    class R:
        returncode = rc
        stderr = "toy error"

    R.stdout = stdout

    def run(*a, **k):
        if raises:
            raise raises
        return R()

    monkeypatch.setattr(S.subprocess, "run", run)


def _answer(duration, packets, codec="video"):
    return json.dumps({"streams": [{"codec_type": codec, "nb_read_packets": str(packets)}], "format": {"duration": str(duration)}})


def test_the_read_back_accepts_a_clean_long_enough_video(monkeypatch):
    _ffprobe(monkeypatch, _answer(95.0, 1880))
    v = S.verify_recording("x.mp4", 0, 94.0, 20)
    assert v["ok"] and v["duration_s"] == 95.0 and v["video_packets"] == 1880


def test_the_read_back_refuses_a_bad_exit_a_short_video_too_few_frames_and_unreadable_files(monkeypatch):
    _ffprobe(monkeypatch, _answer(95.0, 1880))
    assert any("ffmpeg exited with 1" in p for p in S.verify_recording("x.mp4", 1, 94.0, 20)["problems"])
    assert any("ffmpeg exited with None" in p for p in S.verify_recording("x.mp4", None, 94.0, 20)["problems"])       # it had to be killed
    _ffprobe(monkeypatch, _answer(40.0, 800))
    assert any("40.0 s long" in p for p in S.verify_recording("x.mp4", 0, 94.0, 20)["problems"])
    _ffprobe(monkeypatch, _answer(95.0, 30))
    assert any("fewer than half" in p for p in S.verify_recording("x.mp4", 0, 94.0, 20)["problems"])
    for kw in ({"rc": 1}, {"stdout": "not json"}, {"stdout": _answer(95.0, 0)}, {"stdout": _answer(95.0, 1880, codec="audio")}, {"stdout": json.dumps({"streams": [], "format": {}})},
               {"raises": FileNotFoundError("ffprobe")}):
        _ffprobe(monkeypatch, **kw)
        v = S.verify_recording("x.mp4", 0, 94.0, 20)
        assert not v["ok"] and any("does not read back" in p for p in v["problems"]), kw


def test_the_dry_run_records_nothing(tmp_path, capsys):
    assert S.main([str(tmp_path / "o"), "--candidate", "c", "--dry-run"]) == 0
    assert not (tmp_path / "o").exists() and json.loads(capsys.readouterr().out)["held_seconds"] > 60


def test_the_frame_counter_is_read_from_ffmpegs_progress_file_and_missing_or_empty_is_zero(tmp_path):
    nl = chr(10)
    f = tmp_path / "p.txt"
    assert S.capture_progress(f) == 0
    f.write_text("", encoding="utf-8")
    assert S.capture_progress(f) == 0
    f.write_text(nl.join(["frame=12", "fps=20.0", "progress=continue", "frame=57", "fps=19.8", "progress=continue", ""]), encoding="utf-8")
    assert S.capture_progress(f) == 57
    f.write_text(nl.join(["frame=12", "progress=continue", "frame="]), encoding="utf-8")                     # caught mid-write
    assert S.capture_progress(f) == 0


# ---- WHAT is being captured (2026-11-20: 201 s of a stale desktop image read back as a good recording of the VRChat window) ---------------------------

LIVE = [bytes([(i * 40 + j) % 256 for j in range(S.SIG_W * S.SIG_H)]) for i in range(3)]
STILL = [bytes([10, 200] * (S.SIG_W * S.SIG_H // 2))] * 3


def test_a_picture_that_never_changes_is_not_live_and_neither_is_a_blank_or_undecodable_one():
    assert S.content_check(LIVE)["ok"] is True
    frozen = S.content_check(STILL)                                                    # the stale desktop: a readable picture, frames advancing, nothing moving
    assert frozen["ok"] is False and "does not change" in frozen["problems"][0] and frozen["max_change"] == 0.0
    nearly = [STILL[0], bytes([10, 200] * (S.SIG_W * S.SIG_H // 2 - 1) + [11, 200])]     # encoder noise is not motion (measured: at most 0.065 on the stale capture)
    assert S.content_check(nearly)["ok"] is False
    blank = S.content_check([bytes([7]) * (S.SIG_W * S.SIG_H), bytes([90]) * (S.SIG_W * S.SIG_H)])
    assert blank["ok"] is False and "blank" in blank["problems"][0]
    assert S.content_check([LIVE[0], None])["ok"] is False and S.content_check([LIVE[0]])["ok"] is False and S.content_check([])["ok"] is False


def test_a_picture_that_is_frozen_when_the_session_starts_cues_nothing_even_with_a_valid_review(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, live=False)
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "VIDEO_CONTENT_NOT_VERIFIED" and doc["complete"] is False and "does not change" in doc["video"]["why"]
    assert doc["content"]["reviewed_preflight"]["ok"] is True and doc["content"]["liveness_at_start"]["ok"] is False
    assert w.started_at is None and not w.positions_cued() and "steps" not in doc and w.spoke(S.SAY_NOT_STARTED)
    assert not any("Recording." in t for _, t in w.said)


def test_frames_advancing_is_not_enough_somebody_must_have_looked_at_the_picture(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, confirmed=False)                                   # a live, growing capture and nobody confirmed what it shows
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "VIDEO_CONTENT_NOT_CONFIRMED" and "nobody has looked" in doc["video"]["why"]
    assert w.started_at is None and not w.positions_cued() and w.spoke(S.SAY_NOT_STARTED)


# ---- Codex review of 518dfe1f, R1: the session replaced the image a person had looked at and recorded the replacement as reviewed; any recent file was accepted ----

def test_the_documented_workflow_keeps_the_reviewed_bytes_and_records_exactly_what_was_confirmed(tmp_path, monkeypatch):
    """the genuinely matching control: one preflight, the image looked at, the session confirmed with that receipt and that hash"""
    w = World(tmp_path, monkeypatch)
    rc, pre = w.preflight_only()
    image = Path(pre["look_at"])
    seen = image.read_bytes()
    assert rc == 0 and pre["result"] == "PREFLIGHT_ONLY" and pre["image_sha256"] == hashlib.sha256(seen).hexdigest() and w.said == [] and w.started_at is None
    assert not (w.out / "session.json").exists()                                         # a preflight is not a session
    w.image_bytes = b"toy image B: whatever the window shows later"                      # the picture has moved on by the time the session starts
    rc, doc = w.session(w.receipt, w.reviewed)
    assert rc == 0 and doc["result"] == "RECORDED" and doc["steps_completed"] == N_STEPS and doc["schema"] == "af-limb-tracking-session/5"
    assert image.read_bytes() == seen                                                    # the reviewed bytes are still the reviewed bytes
    c, live = doc["content"]["reviewed_preflight"], doc["content"]["liveness_at_start"]
    assert c["ok"] is True and c["image_sha256"] == pre["image_sha256"] and c["by"] == "toy operator" and c["receipt"] == pre["receipt"] and len(c["receipt_sha256"]) == 64
    assert c["bound_to"] == {"session_dir": str(w.out.resolve()), "candidate_id": "toy:1", "window": "VRChat", "capture_method": "gfx"}
    assert live["ok"] is True and live["reviewed"] is False and live["image_sha256"] != c["image_sha256"] and Path(live["image"]).parent != image.parent     # a new capture, not the reviewed one
    assert doc["content"]["recorded"]["ok"] is True


def test_an_image_replaced_after_it_was_looked_at_is_refused_before_any_cue(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    rc, pre = w.preflight_only()
    Path(pre["look_at"]).write_bytes(b"toy image B: not what the reviewer saw")           # what the recorder itself used to do at the documented path
    rc, doc = w.session(w.receipt, w.reviewed)
    assert rc == 1 and doc["result"] == "VIDEO_CONTENT_NOT_CONFIRMED" and "CHANGED" in doc["video"]["why"]
    assert w.started_at is None and not w.positions_cued() and "steps" not in doc and w.spoke(S.SAY_NOT_STARTED)
    w2 = World(tmp_path / "b", monkeypatch)                                              # the reviewer's hash is of other bytes than the receipt's image
    w2.preflight_only()
    rc, doc = w2.session(w2.receipt, hashlib.sha256(b"something else the reviewer looked at").hexdigest())
    assert rc == 1 and doc["result"] == "VIDEO_CONTENT_NOT_CONFIRMED" and "review is of other bytes" in doc["video"]["why"] and w2.started_at is None


def test_the_recorder_never_rewrites_a_capture_and_each_preflight_is_its_own(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    _, first = w.preflight_only()
    seen = Path(first["look_at"]).read_bytes()
    w.image_bytes = b"toy image B"
    _, second = w.preflight_only()
    assert first["receipt"] != second["receipt"] and Path(first["look_at"]).read_bytes() == seen and Path(second["look_at"]).read_bytes() == b"toy image B"
    again = S.preflight(Path(first["look_at"]).parent, "gfx", "VRChat", 20)             # asked to capture into a folder that already holds a capture
    assert again["ok"] is False and "never replaced" in again["problems"][0] and Path(first["look_at"]).read_bytes() == seen
    with pytest.raises(FileExistsError):
        S.write_receipt(w.out, Path(first["look_at"]).parent, {"image": first["look_at"], "image_sha256": "0" * 64}, candidate="toy:1", window="VRChat", method="gfx", fps=20)


def test_an_unrelated_recent_image_or_a_foreign_receipt_confirms_nothing(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.preflight_only()
    stray = tmp_path / "other-session.jpg"
    stray.write_bytes(b"a recent picture of something")
    cases = {"a bare image file": (stray, hashlib.sha256(stray.read_bytes()).hexdigest(), "not a preflight receipt"),
             "a missing receipt": (tmp_path / "nowhere" / S.RECEIPT_NAME, w.reviewed, "does not exist")}
    other = World(tmp_path / "elsewhere", monkeypatch)                                   # a real, valid receipt of ANOTHER session folder
    other.preflight_only()
    cases["another session's receipt"] = (other.receipt, other.reviewed, "another session folder")
    for name, (receipt, sha, words) in cases.items():
        w.said.clear()
        rc, doc = w.session(receipt, sha)
        assert rc == 1 and doc["result"] == "VIDEO_CONTENT_NOT_CONFIRMED" and words in doc["video"]["why"], (name, doc["video"])
        assert w.started_at is None and not w.positions_cued()


@pytest.mark.parametrize("field,words", [("candidate_id", "another candidate"), ("window", "another window"), ("capture_method", "another capture method")])
def test_a_review_made_for_another_candidate_window_or_capture_method_is_not_this_sessions(tmp_path, monkeypatch, field, words):
    w = World(tmp_path, monkeypatch)
    w.preflight_only()
    kw = dict(session_dir=w.out, candidate="toy:1", window="VRChat", method="gfx")
    assert S.confirmation(w.receipt, w.reviewed, "Lead", **kw)["ok"] is True             # passing control on the real receipt
    wrong = dict(kw, **{{"candidate_id": "candidate", "window": "window", "capture_method": "method"}[field]: "other"})
    got = S.confirmation(w.receipt, w.reviewed, "Lead", **wrong)
    assert got["ok"] is False and words in got["why"]


def test_a_stale_unnamed_or_never_live_review_is_refused(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.preflight_only()
    kw = dict(session_dir=w.out, candidate="toy:1", window="VRChat", method="gfx")
    captured = json.loads(Path(w.receipt).read_text(encoding="utf-8"))["captured_epoch"]
    assert S.confirmation(w.receipt, w.reviewed, "Lead", now=captured + S.CONFIRM_MAX_AGE - 1, **kw)["ok"] is True
    old = S.confirmation(w.receipt, w.reviewed, "Lead", now=captured + S.CONFIRM_MAX_AGE + 1, **kw)
    assert old["ok"] is False and "fresh" in old["why"]
    assert S.confirmation(w.receipt, w.reviewed, None, **kw)["ok"] is False and S.confirmation(w.receipt, None, "Lead", **kw)["ok"] is False and S.confirmation(None, w.reviewed, "Lead", **kw)["ok"] is False
    frozen = World(tmp_path / "frozen", monkeypatch, live=False)                          # a preflight that is not live gets no receipt at all, so there is nothing to confirm
    rc, doc = frozen.preflight_only()
    assert rc == 1 and doc["result"] == "VIDEO_CONTENT_NOT_VERIFIED" and doc["receipt"] is None and frozen.said == [] and not list(frozen.out.rglob(S.RECEIPT_NAME))


def test_a_recording_whose_picture_froze_is_not_verified_even_though_the_file_reads_back(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, frozen_recording=True)
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "RECORDING_NOT_VERIFIED" and doc["complete"] is False and doc["steps_completed"] == N_STEPS
    assert "recorded image" in doc["video"]["why"] and "does not change" in doc["video"]["why"] and doc["content"]["recorded"]["ok"] is False
    assert w.spoke(S.SAY_NOT_VERIFIED) and not w.spoke(S.SAY_DONE)


def test_the_default_capture_is_windows_graphics_capture_and_gdigrab_is_only_by_request(tmp_path, monkeypatch):
    gfx = S.capture_input("gfx", "VRChat", 20)
    assert "lavfi" in gfx and any("gfxcapture=window_exe=VRChat.exe:window_title=^VRChat$" in x for x in gfx) and any("hwdownload" in x for x in gfx)
    assert not any("window_exe" in x for x in S.capture_input("gfx", "af selftest", 20))          # another window (the recorder's own self-test) is matched by title only
    assert "gdigrab" in S.capture_input("gdi", "VRChat", 20)
    with pytest.raises(ValueError):
        S.capture_input("screenshot", "VRChat", 20)
    w = World(tmp_path, monkeypatch)
    rc, doc = w.run()
    assert rc == 0 and doc["capture_method"] == "gfx" and any("gfxcapture" in str(x) for x in w.popen_args) and "gdigrab" not in w.popen_args
    w = World(tmp_path / "b", monkeypatch, extra=["--capture", "gdi"])
    rc, doc = w.run()
    assert doc["capture_method"] == "gdi" and "gdigrab" in w.popen_args


def _osc(address, tags, *args):
    """a real OSC message, built by hand"""
    import struct
    pad = lambda b: b + b"\0" * (4 - len(b) % 4)  # noqa: E731
    body = pad(address.encode()) + pad(("," + tags).encode())
    for t, a in zip(tags, args):
        body += struct.pack(">f", a) if t == "f" else struct.pack(">i", a) if t == "i" else pad(a.encode()) if t == "s" else b""
    return body


def test_a_whole_osc_message_keeps_its_arguments_together_and_an_unknown_type_is_not_padded():
    import osc_listen as O
    six = _osc("/tracking/vrsystem/leftwrist", "ffffff", 0.25, 1.5, -0.125, 10.0, 20.0, 30.0)
    assert O.parse_messages(six) == [("/tracking/vrsystem/leftwrist", "ffffff", [0.25, 1.5, -0.125, 10.0, 20.0, 30.0])]
    assert O.parse_messages(_osc("/avatar/parameters/Upright", "f", 0.5)) == [("/avatar/parameters/Upright", "f", [0.5])]
    bundle = b"#bundle\0" + b"\0" * 8 + len(six).to_bytes(4, "big") + six + len(six).to_bytes(4, "big") + six
    assert len(O.parse_messages(bundle)) == 2
    addr, tags, args = O.parse_messages(_osc("/x", "fbf", 1.0, None, 2.0))[0]
    assert tags == "fbf" and args == [1.0]                                     # stopped at the type it cannot read; nothing invented for the rest


def test_tracking_output_is_kept_raw_per_step_and_is_unqualified_and_what_was_not_sent_is_absent_never_zero():
    steps = [{"step": "a", "t_cue_start": 0.0, "t_cue_done": 1.0}, {"step": "b", "t_cue_start": 5.0, "t_cue_done": 6.0}]
    rows = [{"t": 1.5, "address": "/tracking/vrsystem/head", "tags": "ffffff", "args": [0, 1.6, 0, 0, 0, 0]},
            {"t": 2.5, "address": "/tracking/vrsystem/head", "tags": "ffffff", "args": [0, 1.5, 0, 5, 0, 0]},
            {"t": 7.0, "address": "/tracking/vrsystem/leftwrist", "tags": "ffffff", "args": [-0.3, 1.1, 0.2, 0, 90, 0]},
            {"t": 7.5, "address": "/tracking/vrsystem/somethingelse", "tags": "f", "args": [1.0]}]
    t = S.tracking_summary(rows, steps)
    assert t["state"] == "RECEIVED" and t["absent"] == ["/tracking/vrsystem/rightwrist"] and t["undocumented_addresses_seen"] == ["/tracking/vrsystem/somethingelse"]
    assert t["addresses"]["/tracking/vrsystem/head"] == {"n": 2, "tags": ["ffffff"], "argument_counts": [6], "t_first": 1.5, "t_last": 2.5, "mean_rate_hz": 1.0}
    assert t["steps"][0]["messages"]["/tracking/vrsystem/head"] == {"n": 2, "first_raw": [0, 1.6, 0, 0, 0, 0], "last_raw": [0, 1.5, 0, 5, 0, 0]}
    assert "/tracking/vrsystem/leftwrist" in t["steps"][1]["messages"] and "/tracking/vrsystem/head" not in t["steps"][1]["messages"]
    assert t["qualification"].startswith("UNQUALIFIED") and "no angle" in t["qualification"]
    assert not any(k in json.dumps(t) for k in ("angle_deg", "offset_deg", "rotation_error"))            # nothing derived
    none = S.tracking_summary([], steps)
    assert none["state"] == "ABSENT" and none["absent"] == list(S.TRACKING_DOCUMENTED) and "UNKNOWN" in none["why_absent_is_not_zero"]
    assert all(st["messages"] == {} for st in none["steps"])                                               # absent: no zero rows are made up


def test_a_session_writes_the_tracking_messages_whole_and_keeps_them_out_of_the_parameter_lines(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.tracking_messages = (("/tracking/vrsystem/head", "ffffff", [0.0, 1.6, 0.0, 0.0, 0.0, 0.0]), ("/tracking/vrsystem/rightwrist", "ffffff", [0.3, 1.1, 0.2, 0.0, -90.0, 0.0]))
    rc, doc = w.run()
    assert rc == 0 and doc["result"] == "RECORDED"
    t = doc["tracking_input"]
    assert t["state"] == "RECEIVED" and t["absent"] == ["/tracking/vrsystem/leftwrist"] and t["qualification"].startswith("UNQUALIFIED")
    rows = [json.loads(x) for x in (w.out / "tracking.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and all(len(r["args"]) == 6 and r["tags"] == "ffffff" for r in rows)
    lines = [json.loads(x) for x in (w.out / "osc.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines and not [ln for ln in lines if ln["address"].startswith("/tracking/")]
    assert any("UNQUALIFIED" in x for x in doc["limits"])


def test_a_session_without_tracking_output_says_absent_and_unknown(tmp_path, monkeypatch):
    rc, doc = World(tmp_path, monkeypatch).run()
    assert rc == 0 and doc["tracking_input"]["state"] == "ABSENT" and "UNKNOWN" in doc["tracking_input"]["why_absent_is_not_zero"]


def test_the_measurement_plan_repeats_one_stand_crouch_stand_as_set_with_the_other_measurement_and_in_a_stock_avatar():
    steps = S.plan_measurement()
    keys = [k for k, _, _ in steps]
    for tag in ("M1_as_set", "M2_other_measurement", "M4_stock"):
        i = [keys.index("%s_%s" % (tag, s)) for s in ("stand", "crouch", "hold", "rise", "stand_again")]
        assert i == sorted(i)
    assert keys.index("M1_as_set_stand_again") < keys.index("M2_switch") < keys.index("M2_other_measurement_stand") < keys.index("M3_switch_back") < keys.index("M4_stock_avatar") < keys.index("M5_test_avatar")
    words = {k: w.lower() for k, w, _ in steps}
    assert "avatar measurement" in words["M2_switch"] and "back" in words["M3_switch_back"] and "stock" in words["M4_stock_avatar"] and "test avatar" in words["M5_test_avatar"]
    assert all(h >= 90 for k, _, h in steps if k in ("M2_switch", "M3_switch_back", "M4_stock_avatar", "M5_test_avatar"))      # time to use the menu
    assert not any("quit" in w for w in words.values())
    assert {"Upright", "TrackingType", "AFC_Hip_L", "AFC_Knee_R", "EyeHeightAsMeters"} <= set(S.WATCHED)


def test_a_measurement_session_is_recorded_with_its_plan_named_and_its_steps_summarized(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, extra=["--plan", "measurement", "--require-osc"])
    rc, doc = w.run()
    assert rc == 0 and doc["result"] == "RECORDED" and doc["plan"] == "measurement" and doc["osc_required"] is True
    assert doc["steps_completed"] == doc["steps_planned"] == len(S.plan_measurement())
    assert [s["step"] for s in doc["osc_summary"]["steps"]][:2] == ["M_ready", "M1_as_set_stand"]
    assert "AFC_Hip_L" in doc["osc_summary"]["absent"]                    # the toy client sends only Upright: what is not sent is listed, not zero


def test_a_measurement_session_without_osc_records_and_cues_nothing(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, osc=False, extra=["--plan", "measurement", "--require-osc"])
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "OSC_REQUIRED_NOT_RECEIVED" and doc["complete"] is False
    assert w.started_at is None                                           # the capture process was never started
    assert not [t for _, t in w.said if "stand" in t.lower() or "crouch" in t.lower()] and w.spoke(S.SAY_OSC_REQUIRED)
    assert not (w.out / "vrchat.mp4").exists()


def test_without_the_flag_a_session_with_no_osc_is_still_video_only_as_before(tmp_path, monkeypatch):
    rc, doc = World(tmp_path, monkeypatch, osc=False).run()
    assert rc == 0 and doc["result"] == "RECORDED_VIDEO_ONLY" and doc["osc_required"] is False and doc["plan"] == "limbs"


def _measurement_world(tmp_path, monkeypatch, **kw):
    return World(tmp_path, monkeypatch, extra=["--plan", "measurement", "--require-osc"], **kw)


def test_r1_malformed_datagrams_do_not_satisfy_a_measurement_session(tmp_path, monkeypatch):
    """Review R1 at 698322e2: a datagram the parser cannot read, or any unrelated address, was taken as the client's output being available."""
    w = _measurement_world(tmp_path, monkeypatch)

    def malformed(_):
        raise ValueError("not an OSC message")
    monkeypatch.setattr(S, "parse", malformed)
    monkeypatch.setattr(S, "parse_messages", malformed)
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "OSC_REQUIRED_NOT_RECEIVED" and doc["complete"] is False and w.started_at is None
    assert doc["osc"]["measurement_output_seen"] is False and doc["osc"]["unreadable_datagrams_in_wait"] > 0 and "not the client's measurement output" in doc["osc"]["why"]
    assert not w.positions_cued() and w.spoke(S.SAY_OSC_REQUIRED)


def test_r1_unrelated_osc_does_not_satisfy_a_measurement_session(tmp_path, monkeypatch):
    w = _measurement_world(tmp_path, monkeypatch)
    monkeypatch.setattr(S, "parse", lambda _: [("/unrelated/ping", 1)])
    monkeypatch.setattr(S, "parse_messages", lambda _: [("/unrelated/ping", "i", [1])])
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "OSC_REQUIRED_NOT_RECEIVED" and doc["complete"] is False and w.started_at is None
    assert doc["osc"]["other_messages_in_wait"] > 0 and doc["osc"]["measurement_output_seen"] is False


def test_r1_an_unwatched_avatar_parameter_alone_is_not_a_measurement(tmp_path, monkeypatch):
    w = _measurement_world(tmp_path, monkeypatch)
    monkeypatch.setattr(S, "parse_messages", lambda _: [(S.PREFIX + "SomeToggle", "T", [True])])
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "OSC_REQUIRED_NOT_RECEIVED" and w.started_at is None


def test_r2_measurements_that_stop_after_the_start_end_the_session_incomplete_and_keep_the_partial(tmp_path, monkeypatch):
    """Review R2 at 698322e2: one valid message before recording, none after; all 21 cues ran and the session was called complete."""
    w = _measurement_world(tmp_path, monkeypatch)
    state = {"n": 0}

    def once(_):
        state["n"] += 1
        return [(S.PREFIX + "Upright", "f", [0.5])] if state["n"] == 1 else []
    monkeypatch.setattr(S, "parse_messages", once)
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "MEASUREMENT_NOT_RECEIVED" and doc["complete"] is False
    assert doc["measurement"]["state"] == "LOST" and doc["measurement"]["lost_in"] == "M1_as_set" and doc["measurement"]["messages_per_movement_block"] == {"M1_as_set": 0}
    assert doc["steps_completed"] == 6 and doc["steps_planned"] == len(S.plan_measurement())          # stopped after the first movement block, not after all 21 cues
    assert doc["video"]["state"] == "STOPPED_MEASUREMENT_LOST" and "kept" in doc["video"]["partial"] and w.stopped_at is not None
    assert w.spoke(S.SAY_MEASUREMENT_LOST) and not w.spoke(S.SAY_DONE) and not w.spoke(S.SAY_PART_DONE)
    assert not [t for _, t in w.said if "avatar measurement" in t.lower()]                            # the wearer was never sent into the menu


def test_r2_a_measured_session_reports_every_movement_block_and_the_limbs_plan_can_require_it_too(tmp_path, monkeypatch):
    rc, doc = _measurement_world(tmp_path, monkeypatch).run()
    assert rc == 0 and doc["result"] == "RECORDED" and doc["complete"] is True
    m = doc["measurement"]
    assert m["state"] == "RECEIVED" and m["blocks_required"] == ["M1_as_set", "M2_other_measurement", "M4_stock"] and all(v > 0 for v in m["messages_per_movement_block"].values())
    assert S.movement_blocks(S.plan()) .keys() == {"L_front", "L_side"}
    w = World(tmp_path / "limbs", monkeypatch, extra=["--require-osc"])
    rc, doc = w.run()
    assert rc == 0 and doc["measurement"]["blocks_required"] == ["L_front", "L_side"] and doc["measurement"]["state"] == "RECEIVED"


def test_r3_the_first_of_two_recordings_tells_the_wearer_to_stay_and_only_the_last_says_quit(tmp_path, monkeypatch):
    """Review R3 at 698322e2: both promised recordings ended with 'you may now quit V R Chat'."""
    w = World(tmp_path, monkeypatch, extra=["--more-follows"])
    rc, doc = w.run()
    assert rc == 0 and doc["result"] == "RECORDED" and doc["more_follows"] is True
    assert w.spoke(S.SAY_PART_DONE) and not w.spoke(S.SAY_DONE)
    assert "quit" not in S.SAY_PART_DONE.lower() and "stay" in S.SAY_PART_DONE.lower() and "next recording" in S.SAY_PART_DONE.lower()
    w2 = _measurement_world(tmp_path / "second", monkeypatch)
    rc, doc = w2.run()
    assert rc == 0 and w2.spoke(S.SAY_DONE) and not w2.spoke(S.SAY_PART_DONE) and doc["more_follows"] is False
    assert "stay" in S.SAY_MEASUREMENT_LOST.lower() and "quit" not in S.SAY_MEASUREMENT_LOST.lower()


@pytest.mark.parametrize("value, tag", [("0.5", "s"), (float("nan"), "f"), (float("inf"), "f"), (float("-inf"), "f")])
def test_r1_a_watched_parameter_with_an_invalid_payload_is_not_a_measurement(tmp_path, monkeypatch, value, tag):
    """Review of 2366b0e0: `measured()` looked at the address only; Upright carrying text, NaN or an infinity satisfied readiness and every movement block."""
    w = _measurement_world(tmp_path, monkeypatch)
    monkeypatch.setattr(S, "parse_messages", lambda _: [(S.PREFIX + "Upright", tag, [value])])
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "OSC_REQUIRED_NOT_RECEIVED" and doc["complete"] is False and w.started_at is None
    assert doc["osc"]["watched_parameters_with_invalid_values_in_wait"] > 0 and "not a boolean or a finite number" in doc["osc"]["why"]


def test_r1_invalid_payloads_during_the_sequence_do_not_count_as_coverage(tmp_path, monkeypatch):
    w = _measurement_world(tmp_path, monkeypatch)
    state = {"n": 0}

    def then_nan(_):
        state["n"] += 1
        return [(S.PREFIX + "Upright", "f", [0.5 if state["n"] == 1 else float("nan")])]
    monkeypatch.setattr(S, "parse_messages", then_nan)
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "MEASUREMENT_NOT_RECEIVED" and doc["measurement"]["lost_in"] == "M1_as_set" and not w.spoke(S.SAY_DONE)


@pytest.mark.parametrize("name, tag, value", [("Upright", "f", 0.0), ("Grounded", "T", True), ("Grounded", "F", False), ("TrackingType", "i", 3), ("VelocityY", "f", -0.25), ("GestureLeft", "i", 0)])
def test_r1_a_legitimate_zero_a_boolean_and_an_integer_are_measurements(tmp_path, monkeypatch, name, tag, value):
    """Controls: zero and False are values, not absences; optional parameters that never arrive stay listed as absent."""
    w = _measurement_world(tmp_path, monkeypatch)
    monkeypatch.setattr(S, "parse_messages", lambda _: [(S.PREFIX + name, tag, [value])])
    rc, doc = w.run()
    assert rc == 0 and doc["result"] == "RECORDED" and doc["measurement"]["state"] == "RECEIVED"
    assert "AFC_Hip_L" in doc["osc_summary"]["absent"] and name not in doc["osc_summary"]["absent"]
    assert S.valid_value(0) and S.valid_value(0.0) and S.valid_value(False) and not S.valid_value(None) and not S.valid_value("1") and not S.valid_value(float("nan"))


def _anchored(w, monkeypatch, first_frame_delay, hold_back=0.2, period=0.5, ahead=0.0):
    """a toy encoder: the first frame is `first_frame_delay` after the process starts; it writes frames `hold_back` after capturing them and reports every `period`.
    `ahead` makes it claim that much MORE video than can exist (a clock fault)."""
    def anchor(_path):
        if w.started_at is None:
            return None
        k = int((w.t - w.started_at) / period)
        wrote = w.started_at + k * period                                         # when the last report was written
        v = wrote - w.started_at - first_frame_delay - hold_back + ahead
        return (v, wrote) if v >= 0 else None
    monkeypatch.setattr(S, "video_anchor", anchor)
    return lambda wall: wall - w.started_at - first_frame_delay                   # the truth: where a wall instant is on the video clock


@pytest.mark.parametrize("delay", [0.0, 0.4, 3.5])
def test_the_video_position_of_a_step_is_a_bracket_that_contains_the_truth_whatever_the_startup_delay(tmp_path, monkeypatch, delay):
    """Review of 706af655: `cue time + time since Popen` is arithmetic.  With the first frame 3.5 s after the process start it is 3.5 s wrong and nothing said so.
    The record is a bracket from two measurements; the truth must lie inside it for a prompt, an ordinary and a badly delayed start."""
    w = World(tmp_path, monkeypatch)
    truth = _anchored(w, monkeypatch, delay)
    rc, doc = w.run()
    assert rc == 0 and "NOT ESTABLISHED" in doc["clock"]["synchronisation"]
    t0_wall = w.started_at + doc["clock"]["capture_process_started_before_t0_s"]
    located = 0
    for st in doc["steps"]:
        for key, cue in (("video_from", st["t_cue_done"]), ("video_to", st["t_hold_end"])):
            b, real = st[key], truth(t0_wall + cue)
            assert b["valid"] and b["not_before_s"] - 0.02 <= real <= b["not_after_s"] + 0.02, (st["step"], key, b, real)
            assert abs(b["width_s"] - (b["not_after_s"] - b["not_before_s"])) < 0.002 and b["width_s"] >= delay - 0.02
        win = st["video_window_inside_hold_s"]
        if win is not None:                                                       # every frame in the window is inside the real hold
            located += 1
            assert truth(t0_wall + st["t_cue_done"]) <= win[0] + 0.02 and win[1] <= truth(t0_wall + st["t_hold_end"]) + 0.02 and st["video_window_refused"] is None
        else:
            assert st["video_window_refused"]
    assert located or delay >= 2                                                  # an ordinary start locates holds


def test_real_main_refuses_every_window_when_the_encoder_claims_more_video_than_can_exist(tmp_path, monkeypatch):
    """Codex's probe of the first bracket: all 19 steps were flagged inconsistent and still advertised an inside-hold window (first [5.0, 108.9] for a hold ending at 9.1)."""
    w = World(tmp_path, monkeypatch)
    _anchored(w, monkeypatch, 0.0, ahead=100.0)
    rc, doc = w.run()
    assert rc == 0 and doc["result"] == "RECORDED"                                # the video and the OSC are still evidence
    for st in doc["steps"]:
        assert st["video_from"]["valid"] is False and "disagree" in st["video_from"]["why_invalid"]
        assert st["video_window_inside_hold_s"] is None and "not located" in st["video_window_refused"]
    assert doc["clock"]["at_t0"]["valid"] is False


def test_real_main_ordinary_control_has_no_invalid_window(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    _anchored(w, monkeypatch, 0.3)
    rc, doc = w.run()
    assert rc == 0
    for st in doc["steps"]:
        win = st["video_window_inside_hold_s"]
        assert st["video_from"]["valid"] and st["video_to"]["valid"] and (win is None or (win[0] < win[1] and win[1] - win[0] <= st["hold_s"] + 0.02))


def test_a_stalled_encoder_gives_a_wider_bracket_not_a_wrong_one(tmp_path, monkeypatch):
    """The lower bound is what was WRITTEN, with nothing extrapolated: an encoder that stops reporting cannot push the lower bound past the truth."""
    w = World(tmp_path, monkeypatch)
    frozen = {}

    def anchor(_p):
        if w.started_at is None:
            return None
        if w.t - w.started_at > 20 and not frozen:
            frozen["v"] = (20.0 - 0.5, w.started_at + 20.0)                       # the last report it ever wrote
        return frozen.get("v") or (max(0.0, w.t - w.started_at - 0.5), w.t)
    monkeypatch.setattr(S, "video_anchor", anchor)
    rc, doc = w.run()
    late = [st for st in doc["steps"] if st["video_to"]["not_after_s"] > 30]
    assert late and all(st["video_to"]["not_before_s"] <= 19.5 + 1e-6 for st in late)
    assert all(st["video_window_inside_hold_s"] is None for st in late if st["video_from"]["not_after_s"] > 21)


def test_a_delay_longer_than_a_hold_leaves_that_hold_unlocated_rather_than_guessed(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    _anchored(w, monkeypatch, 60.0)
    rc, doc = w.run()
    assert rc == 0
    assert all(st["video_window_inside_hold_s"] is None and st["video_window_refused"] for st in doc["steps"] if st["hold_s"] < 60)


def test_without_an_encoder_report_there_is_only_an_upper_bound_and_no_window(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    monkeypatch.setattr(S, "video_anchor", lambda _p: None)
    rc, doc = w.run()
    assert rc == 0
    for st in doc["steps"]:
        assert st["video_from"]["not_before_s"] is None and st["video_from"]["valid"] is False and st["video_from"]["not_after_s"] > 0 and st["video_window_inside_hold_s"] is None
    assert "video_s_from" not in doc["steps"][0] and "video_s_to" not in doc["steps"][0]      # the arithmetic fields that read as instants are gone


def test_the_process_start_is_stamped_before_the_capture_process_exists(tmp_path, monkeypatch):
    """Review: stamped after Popen returned, a frame could already exist and the 'upper bound' would not be one."""
    w = World(tmp_path, monkeypatch)
    real_popen = S.subprocess.Popen

    def slow_popen(args, **kw):
        proc = real_popen(args, **kw)
        w.t += 1.5                                                                # starting the process takes time; frames flow from its first moment
        return proc
    monkeypatch.setattr(S.subprocess, "Popen", slow_popen)
    monkeypatch.setattr(S, "video_anchor", lambda _p: None if w.started_at is None else (w.t - w.started_at, w.t))   # video began the instant Popen was called
    rc, doc = w.run()
    assert rc == 0 and all(st["video_from"]["valid"] and st["video_to"]["valid"] for st in doc["steps"])            # not flagged: the bound really is an upper bound


def test_the_anchor_is_the_last_complete_report_and_a_half_written_or_unknown_one_is_no_anchor(tmp_path):
    f = tmp_path / "p.txt"
    assert S.video_anchor(f) is None
    nl = chr(10)
    f.write_text(nl.join(["frame=10", "out_time_us=550000", "progress=continue", "frame=20", "out_time_us=1050000", "progress=continue", "frame=30", "out_time_us=1550000"]), encoding="utf-8")
    v, wrote = S.video_anchor(f)
    assert v == 1.05 and abs(wrote - f.stat().st_mtime) < 1e-6                    # the third block has no `progress=` line yet
    f.write_text(nl.join(["frame=0", "out_time_us=N/A", "progress=continue", ""]), encoding="utf-8")
    assert S.video_anchor(f) is None
    f.write_text("frame=3" + nl, encoding="utf-8")
    assert S.video_anchor(f) is None


def test_hold_window_needs_two_valid_brackets_that_do_not_overlap():
    ok = lambda lo, hi: {"valid": True, "not_before_s": lo, "not_after_s": hi, "width_s": hi - lo, "why_invalid": None}
    assert S.hold_window(ok(9.4, 10.0), ok(15.4, 16.0)) == ([10.0, 15.4], None)
    assert S.hold_window(ok(9.4, 10.0), ok(9.8, 10.4))[0] is None and "overlap" in S.hold_window(ok(9.4, 10.0), ok(9.8, 10.4))[1]
    bad = dict(ok(9.4, 10.0), valid=False, why_invalid="clocks disagree")
    assert S.hold_window(bad, ok(15.4, 16.0))[0] is None and S.hold_window(ok(9.4, 10.0), bad)[0] is None


def _apply(rot, v):
    return [round(sum(rot[i][k] * v[k] for k in range(3)), 6) + 0.0 for i in range(3)]


def test_a_pose_message_is_decoded_only_in_the_documented_format_and_anything_else_is_refused():
    A = "/tracking/vrsystem/leftwrist/pose"
    ok = S.decode_vrsystem_pose(A, ",ffffff", [0.1, 1.2, -0.3, 0.0, 0.0, 0.0])
    assert ok["ok"] and ok["position_m"] == [0.1, 1.2, -0.3] and _apply(ok["rotation"], [0, 0, 1]) == [0, 0, 1]
    # single axes, Unity's left-handed conventions: y 90 turns forward to +x; x 90 turns forward down; z 90 turns +x up
    assert _apply(S.decode_vrsystem_pose(A, None, [0.0, 0.0, 0.0, 0.0, 90.0, 0.0])["rotation"], [0, 0, 1]) == [1, 0, 0]
    assert _apply(S.decode_vrsystem_pose(A, None, [0.0, 0.0, 0.0, 90.0, 0.0, 0.0])["rotation"], [0, 0, 1]) == [0, -1, 0]
    assert _apply(S.decode_vrsystem_pose(A, None, [0.0, 0.0, 0.0, 0.0, 0.0, 90.0])["rotation"], [1, 0, 0]) == [0, 1, 0]
    # compound, order z then x then y: with x 90 and y 90, up goes forward (x) and then to +x (y)
    both = S.decode_vrsystem_pose(A, None, [0.0, 0.0, 0.0, 90.0, 90.0, 0.0])["rotation"]
    assert _apply(both, [0, 1, 0]) == [1, 0, 0] and _apply(both, [0, 0, 1]) == [0, -1, 0]
    # the other order would give a different answer, so the test can tell them apart
    z_first = S.decode_vrsystem_pose(A, None, [0.0, 0.0, 0.0, 90.0, 0.0, 90.0])["rotation"]
    assert _apply(z_first, [1, 0, 0]) == [0, 0, 1]                                     # +x up by z, then forward by x
    for address, tags, args, word in (("/tracking/vrsystem/leftwrist", None, [0.0] * 6, "address"), (A, None, [0.0] * 7, "6 arguments"), (A, ",fffffi", [0.0] * 5 + [1], "type tags"),
                                      (A, None, [0.0] * 5 + [1], "non-float"), (A, None, [0.0] * 5 + [float("nan")], "NaN"), (A, None, [float("inf")] + [0.0] * 5, "NaN"),
                                      (A, None, [0.0] * 5 + [True], "non-float")):
        bad = S.decode_vrsystem_pose(address, tags, args)
        assert not bad["ok"] and word in bad["why"], (bad, word)


def test_the_summary_counts_pose_messages_against_the_documented_format_and_still_derives_nothing():
    steps = [{"step": "a", "t_cue_start": 0.0, "t_cue_done": 1.0}]
    A = "/tracking/vrsystem/head/pose"
    rows = [{"t": 1.5, "address": A, "tags": ",ffffff", "args": [0.0, 1.6, 0.0, 0.0, 10.0, 0.0]}, {"t": 1.6, "address": A, "tags": ",fff", "args": [0.0, 1.6, 0.0]}]
    t = S.tracking_summary(rows, steps)
    assert t["pose_format_check"][A] == {"matches_documented_format": 1, "refused": 1, "refusals": ["expected 6 arguments, got 3"]}
    assert A not in t["undocumented_addresses_seen"] and "/tracking/vrsystem/leftwrist/pose" in t["pose_addresses_absent"]
    assert t["qualification"].startswith("UNQUALIFIED") and "no angle" in t["qualification"]
    assert "rotation" not in json.dumps(t["steps"]) and t["steps"][0]["messages"][A]["first_raw"] == [0.0, 1.6, 0.0, 0.0, 10.0, 0.0]


def _pose(t, who, args=None, tags=",ffffff"):
    return {"t": t, "address": "/tracking/vrsystem/%s/pose" % who, "tags": tags, "args": args if args is not None else [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]}


def test_wrist_pose_admission_needs_the_head_and_both_wrists_valid_and_fresh():
    three = [_pose(1.0, "head"), _pose(1.1, "leftwrist"), _pose(1.2, "rightwrist")]
    assert S.pose_admission(three, 1.5)["ok"]                                                                 # the valid control: all three within the last 2 s
    avatar_only = [{"t": 1.0, "address": "/avatar/parameters/Upright", "tags": ",f", "args": [1.0]}]
    assert not S.pose_admission(avatar_only, 1.5)["ok"] and len(S.pose_admission(avatar_only, 1.5)["missing"]) == 3
    assert S.pose_admission(three[:2], 1.5)["missing"] == ["/tracking/vrsystem/rightwrist/pose"]
    malformed = S.pose_admission(three[:2] + [_pose(1.2, "rightwrist", [0.0, 1.0, 0.0], ",fff")], 1.5)
    assert not malformed["ok"] and malformed["refused"] == {"/tracking/vrsystem/rightwrist/pose": ["expected 6 arguments, got 3"]}
    nan = S.pose_admission(three[:2] + [_pose(1.2, "rightwrist", [0.0, 1.0, 0.0, 0.0, 0.0, float("nan")])], 1.5)
    assert not nan["ok"] and "NaN" in nan["refused"]["/tracking/vrsystem/rightwrist/pose"][0]
    assert len(S.pose_admission(three, 9.0)["missing"]) == 3                                                  # stale: all three older than the gap
    staggered = [_pose(0.1, "head"), _pose(0.2, "leftwrist"), _pose(179.0, "rightwrist")]                     # Codex's counterexample: two endpoints 179 s old
    adm = S.pose_admission(staggered, 179.5)
    assert not adm["ok"] and adm["missing"] == ["/tracking/vrsystem/head/pose", "/tracking/vrsystem/leftwrist/pose"]
    assert not S.pose_admission([{"t": 1.0, "address": "/tracking/vrsystem/head", "tags": ",ffffff", "args": [0.0] * 6}], 1.5)["ok"]      # only the documented .../pose addresses admit


def test_wrist_pose_coverage_of_a_hold_needs_every_endpoint_throughout_not_one_burst():
    steady = [_pose(10.0 + k, who) for k in range(11) for who in ("head", "leftwrist", "rightwrist")]
    ok = S.pose_coverage(steady, 10.0, 20.0)
    assert ok["ok"] and max(ok["longest_gap_s"].values()) == 1.0
    burst = [_pose(10.1, who) for who in ("head", "leftwrist", "rightwrist")]                                 # Codex's counterexample: all three once, then nothing
    one = S.pose_coverage(burst, 10.0, 20.0)
    assert not one["ok"] and len(one["missing"]) == 3 and one["longest_gap_s"]["/tracking/vrsystem/head/pose"] == 9.9
    dropout = [r for r in steady if not ("leftwrist" in r["address"] and r["t"] > 14.0)]                      # the left wrist stops mid-hold
    assert S.pose_coverage(dropout, 10.0, 20.0)["missing"] == ["/tracking/vrsystem/leftwrist/pose"]
    late = [r for r in steady if r["t"] >= 13.0]                                                              # nothing for the first three seconds of the hold
    assert len(S.pose_coverage(late, 10.0, 20.0)["missing"]) == 3
    assert not S.pose_coverage([], 10.0, 20.0)["ok"] and S.pose_coverage(steady, 10.0, 20.0, max_gap=0.5)["ok"] is False


POSES3 = [("/tracking/vrsystem/%s/pose" % who, ",ffffff", [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]) for who in ("head", "leftwrist", "rightwrist")]


def test_a_wrist_session_is_refused_before_any_cue_when_only_avatar_parameters_arrive(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, extra=["--require-osc", "--require-wrist-poses"])
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "WRIST_POSES_REQUIRED_NOT_RECEIVED" and w.started_at is None and not w.positions_cued()
    assert w.spoke(S.SAY_POSES_REQUIRED) and len(doc["osc"]["wrist_pose_admission"]["missing"]) == 3


def test_a_wrist_session_is_refused_when_one_wrist_is_missing_or_malformed(tmp_path, monkeypatch):
    for k, msgs in enumerate((POSES3[:2], POSES3[:2] + [(POSES3[2][0], ",fff", [0.0, 1.0, 0.0])])):
        w = World(tmp_path / str(k), monkeypatch, extra=["--require-osc", "--require-wrist-poses"])
        w.tracking_messages = msgs
        rc, doc = w.run()
        assert rc == 1 and doc["result"] == "WRIST_POSES_REQUIRED_NOT_RECEIVED" and not w.positions_cued()
        assert doc["osc"]["wrist_pose_admission"]["missing"] == ["/tracking/vrsystem/rightwrist/pose"]


def test_a_wrist_session_with_all_three_poses_throughout_is_recorded_and_one_that_loses_a_wrist_stops_and_keeps_the_partial(tmp_path, monkeypatch):
    w = World(tmp_path / "ok", monkeypatch, extra=["--require-osc", "--require-wrist-poses"])
    w.tracking_messages = list(POSES3)
    rc, doc = w.run()
    assert rc == 0 and doc["result"] == "RECORDED" and doc["wrist_pose_measurement"]["state"] == "RECEIVED" and doc["wrist_poses_required"] is True
    w2 = World(tmp_path / "drop", monkeypatch, extra=["--require-osc", "--require-wrist-poses"])
    w2.tracking_messages = list(POSES3)
    real_time = S.time.time

    class Dropping(list):                                               # the left wrist stops arriving once the capture has run 20 s
        def __iter__(self):
            started = w2.started_at
            keep = [m for m in POSES3 if not ("leftwrist" in m[0] and started is not None and w2.t - started > 20.0)]
            return iter(keep)
    w2.tracking_messages = Dropping()
    rc2, doc2 = w2.run()
    assert rc2 == 1 and doc2["result"] == "WRIST_POSES_NOT_RECEIVED" and doc2["wrist_pose_measurement"]["state"] == "LOST" and doc2["wrist_pose_measurement"]["lost_in_step"]
    assert doc2["video"]["state"] == "STOPPED_WRIST_POSES_LOST" and w2.spoke(S.SAY_POSES_LOST) and not w2.spoke(S.SAY_DONE)
    assert len(w2.positions_cued()) < 6 and real_time is S.time.time


def test_one_burst_of_poses_at_the_start_of_each_hold_is_not_a_recorded_wrist_session(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, extra=["--require-osc", "--require-wrist-poses"])

    class OncePerCue:                                                    # Codex's reproduction: all three poses once after each cue, then nothing for the rest of the hold
        def __init__(self):
            self.seen = set()

        def __iter__(self):
            if w.started_at is None:
                return iter(POSES3)
            key = len(w.said)
            if key in self.seen:
                return iter(())
            self.seen.add(key)
            return iter(POSES3)
    w.tracking_messages = OncePerCue()
    rc, doc = w.run()
    assert rc == 1 and doc["result"] == "WRIST_POSES_NOT_RECEIVED" and doc["complete"] is False
    assert doc["wrist_pose_measurement"]["state"] == "LOST" and doc["video"]["state"] == "STOPPED_WRIST_POSES_LOST" and not w.spoke(S.SAY_DONE)
