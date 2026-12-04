"""A heartbeat must report the install, not the pipe.

Live, a healthy 1.7 GB install printed `still running (181s elapsed, 0
lines so far)` six times while Unity was writing 40 KB and 295 progress
records to its capture file. The number was true and useless: an
elevated step redirects into files, so the pipe is empty by design and
`0 lines` is what success looks like as well as what a hang looks like.
"""
import json

import pytest

from factory.vrchat import bootstrap, unitycli

#: Real records, from builds/_vrchat-env/elevated/ during the install.
REAL = "\n".join(json.dumps(r) for r in [
    {"type": "progress", "pct": 0, "msg": "Resolving...",
     "phase": "resolve"},
    {"type": "progress", "pct": 2,
     "msg": "Downloading 2022.3.22f1-x86_64...", "phase": "download"},
])


def test_the_latest_progress_record_wins():
    said = unitycli.describe_progress(REAL)
    assert "download" in said
    assert "2%" in said
    assert "Downloading 2022.3.22f1-x86_64..." in said
    assert "2 lines" in said


def test_nothing_written_says_nothing():
    """An empty file must not invent progress."""
    assert unitycli.describe_progress("") == ""
    assert unitycli.describe_progress(None) == ""


def test_output_that_is_not_json_still_counts():
    said = unitycli.describe_progress("Adding module android-ndk-r23b\n")
    assert said == "1 lines written"


def test_a_truncated_record_does_not_raise():
    """The file is read WHILE it is being written."""
    half = REAL + '\n{"type":"progress","pct":3,"msg":"Downl'
    assert "2%" in unitycli.describe_progress(half)


def test_the_step_gets_a_reader_for_its_capture_file(tmp_path):
    out = tmp_path / "e" / "r.out"
    out.parent.mkdir(parents=True)
    out.write_text(REAL, encoding="utf-8")

    class Step:
        detail = {"captured_stdout": str(out)}

    describe = bootstrap._capture_progress(Step())
    assert describe is not None
    assert "2%" in describe()


def test_a_step_with_no_capture_has_no_reader():
    class Step:
        detail = {}

    assert bootstrap._capture_progress(Step()) is None


def test_the_runner_prefers_the_readers_answer(monkeypatch):
    """`progress` overrides the pipe count, and never breaks the run."""
    from factory.vrchat import probe

    seen = []

    def on_line(name, text):
        seen.append((name, text))

    # A reader that raises must not kill the install it is reporting on.
    argv = [__import__("sys").executable, "-c",
            "import time; time.sleep(1.2)"]
    ran = probe.run_command(argv, on_line=on_line, heartbeat=0.3,
                            progress=lambda: 1 / 0)
    assert ran.returncode == 0

    ran = probe.run_command(argv, on_line=on_line, heartbeat=0.3,
                            progress=lambda: "download 2% -- Downloading")
    assert ran.returncode == 0
    beats = [t for n, t in seen if n == "heartbeat"]
    assert any("download 2%" in t for t in beats), beats
    assert not any("0 lines so far" in t for t in beats
                   if "download" in t)


@pytest.mark.parametrize("value", ["", None])
def test_an_empty_reader_falls_back_to_the_line_count(value):
    from factory.vrchat import probe

    seen = []
    argv = [__import__("sys").executable, "-c",
            "import time; time.sleep(1.0)"]
    probe.run_command(argv, on_line=lambda n, t: seen.append((n, t)),
                      heartbeat=0.3, progress=lambda: value)

    beats = [t for n, t in seen if n == "heartbeat"]
    assert beats
    assert all("lines so far" in t for t in beats), beats
