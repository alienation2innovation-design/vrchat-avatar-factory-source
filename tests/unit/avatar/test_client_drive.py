"""The rules that make a click believable, pinned so they cannot be lost.

Three attempts to drive VRChat's menu failed and were nearly written up
as "Unity rejects synthetic input". They failed because Windows was
scaling the display to 150% and the driving process was DPI-UNAWARE, so

  * `GetWindowRect` said 1721x1033 for a window that was 2582x1550,
  * the capture came back cropped to the top-left two thirds and looked
    entirely plausible, and
  * clicks were computed in one space and delivered in another.

Every test here exists because one of those three could come back.

THE LOAD-BEARING RULE is the last one: `mouse_event` returns nothing and
`SendInput` returns 1 whether or not anything happened. Both were
"succeeding" while the menu sat unchanged. Only a difference between a
before-capture and an after-capture may be reported as success.
"""
from __future__ import annotations

import pytest

from PIL import Image

from factory.avatar import clientdrive as cd


# ---------------------------------------------------------------------
# A desktop-free Windows.
# ---------------------------------------------------------------------

class FakeBackend:
    """Records the order things happened in, which is what is on trial."""

    def __init__(self, *, width=2582, height=1550, origin=(-9, 0),
                 dpi=144, crop=False, focus_works=True,
                 change_after_click=True, dpi_aware_ok=True,
                 logical=(1707, 1067)):
        self.calls = []
        self._w, self._h = width, height
        self._origin = origin
        self._dpi = dpi
        self._crop = crop
        self._focus_works = focus_works
        self._change = change_after_click
        self._dpi_aware_ok = dpi_aware_ok
        self._logical = logical
        self._aware = False
        self._clicked = False
        self._fg = 0

    def set_dpi_aware(self):
        self.calls.append("set_dpi_aware")
        self._aware = self._dpi_aware_ok
        return self._dpi_aware_ok

    @property
    def dpi_aware(self):
        return self._aware

    def find_window(self):
        self.calls.append("find_window")
        return (4242, 777, "VRChat")

    def window_rect(self, hwnd):
        self.calls.append("window_rect")
        x, y = self._origin
        return (x, y, x + self._w, y + self._h)

    def dpi_for_window(self, hwnd):
        return self._dpi

    def logical_screen(self):
        return self._logical

    def foreground(self, hwnd):
        self.calls.append("foreground")
        if self._focus_works:
            self._fg = hwnd
        return self._focus_works

    def foreground_hwnd(self):
        return self._fg

    def move_click(self, x, y):
        self.calls.append(f"click:{x},{y}")
        self._clicked = True

    def sleep_ms(self, ms):
        pass

    def grab(self, left, top, width, height):
        self.calls.append("grab")
        if self._crop:
            width, height = int(width * 2 / 3), int(height * 2 / 3)
        colour = (10, 10, 10)
        if self._clicked and self._change:
            colour = (200, 30, 30)
        return Image.new("RGB", (width, height), colour)


def driver(**kw):
    d = cd.ClientDriver(backend=FakeBackend(**kw))
    d.attach()
    return d


# ---------------------------------------------------------------------
# 1 - ordering
# ---------------------------------------------------------------------

def test_dpi_awareness_is_set_before_any_geometry_or_capture():
    """Windows fixes a process's DPI awareness at first use, so calling
    it late is the same as never calling it -- and fails SILENTLY."""
    back = FakeBackend()
    cd.ClientDriver(backend=back).attach()
    assert back.calls[0] == "set_dpi_aware"
    assert back.calls.index("set_dpi_aware") < back.calls.index("window_rect")
    assert back.calls.index("set_dpi_aware") < back.calls.index("find_window")


def test_a_driver_that_cannot_become_dpi_aware_refuses():
    with pytest.raises(cd.ClientDriveError, match="DPI-aware"):
        cd.ClientDriver(backend=FakeBackend(dpi_aware_ok=False)).attach()


def test_nothing_works_before_attach():
    d = cd.ClientDriver(backend=FakeBackend())
    with pytest.raises(cd.ClientDriveError, match="attach"):
        d.capture_vrchat_window()
    with pytest.raises(cd.ClientDriveError, match="attach"):
        d.to_screen(1, 1)


# ---------------------------------------------------------------------
# 2 - the scaling mismatch is recorded, not swallowed
# ---------------------------------------------------------------------

def test_the_scaling_is_measured_and_carried_in_the_record():
    """150% is what broke this. The number is kept so a reader can see
    the two coordinate spaces rather than infer them."""
    d = driver(dpi=144, logical=(1707, 1067))
    assert d.window["dpi"] == 144
    assert d.window["scale"] == pytest.approx(1.5)
    assert d.window["screen_as_this_process_sees_it"] == [1707, 1067]
    # The window is WIDER than the logical screen -- the exact tell that
    # two coordinate spaces are in play.
    assert d.window["width"] > d.window["screen_as_this_process_sees_it"][0]


def test_the_window_geometry_is_not_hardcoded():
    """Gary's screen today must not become the driver's idea of truth."""
    other = driver(width=1280, height=720, origin=(100, 50), dpi=96)
    assert other.window["width"] == 1280
    assert other.window["scale"] == pytest.approx(1.0)
    assert other.to_screen(0, 0) == (100, 50)


# ---------------------------------------------------------------------
# 3 - a cropped capture is an error
# ---------------------------------------------------------------------

def test_a_cropped_capture_is_refused_rather_than_used():
    """The DPI-unaware capture came back at two thirds size and looked
    fine. It hid the bottom of the avatar menu for three attempts."""
    d = driver(crop=True)
    with pytest.raises(cd.ClientDriveError, match="partial capture"):
        d.capture_vrchat_window()


def test_a_full_capture_matches_the_window_exactly():
    d = driver()
    assert d.capture_vrchat_window().size == (d.window["width"],
                                              d.window["height"])


# ---------------------------------------------------------------------
# 4 - focus
# ---------------------------------------------------------------------

def test_a_click_without_confirmed_focus_is_failed_not_passed():
    """The first click is eaten activating the window. A driver that
    counted it would report success for a press that never landed."""
    d = driver(focus_works=False)
    out = d.click_window_point(10, 10)
    assert out["verdict"] == cd.FAILED
    assert out["focused"] is False
    assert "foreground" in out["why"]


def test_focus_is_taken_before_every_click():
    d = driver()
    d.click_window_point(10, 10)
    assert d.backend.calls.index("foreground") < \
        next(i for i, c in enumerate(d.backend.calls) if c.startswith("click:"))


# ---------------------------------------------------------------------
# 5 and 6 - success needs an observed change
# ---------------------------------------------------------------------

def test_an_accepted_click_alone_is_UNKNOWN_never_PASS():
    """`mouse_event` returns nothing; `SendInput` returns 1 regardless."""
    d = driver()
    assert d.click_window_point(10, 10)["verdict"] == cd.UNKNOWN


def test_a_click_that_changes_nothing_is_FAILED():
    d = driver(change_after_click=False)
    out = d.click_and_verify(10, 10, label="noop")
    assert out["verdict"] == cd.FAILED
    assert "did not move" in out["why"]


def test_a_click_that_changes_the_picture_is_PASS():
    d = driver(change_after_click=True)
    out = d.click_and_verify(10, 10, label="real")
    assert out["verdict"] == cd.PASS
    assert out["changed_fraction"] > cd.CHANGE_FRACTION


def test_unfocused_click_and_verify_never_reaches_PASS():
    d = driver(focus_works=False, change_after_click=True)
    assert d.click_and_verify(10, 10, label="nofocus")["verdict"] == cd.FAILED


# ---------------------------------------------------------------------
# 7 - the driver stays inside the window it can see
# ---------------------------------------------------------------------

@pytest.mark.parametrize("point", [(-1, 10), (10, -1), (2582, 10),
                                   (10, 1550), (99999, 99999)])
def test_it_will_not_click_outside_the_verified_window(point):
    d = driver()
    with pytest.raises(cd.ClientDriveError, match="outside"):
        d.to_screen(*point)


def test_window_relative_to_screen_is_an_offset_never_a_scale():
    """If this ever needs a multiplier, DPI awareness has been lost."""
    d = driver(origin=(-9, 0))
    assert d.to_screen(0, 0) == (-9, 0)
    assert d.to_screen(580, 993) == (571, 993)


# ---------------------------------------------------------------------
# 8 - evidence
# ---------------------------------------------------------------------

def test_captures_are_written_hashed_and_read_only(tmp_path):
    d = cd.ClientDriver(backend=FakeBackend(), evidence_dir=tmp_path)
    d.attach()
    rec = d.click_and_verify(10, 10, label="owned")
    shots = rec["captures"]
    assert set(shots) == {"before", "after"}
    for shot in shots.values():
        p = tmp_path / shot["path"].split("\\")[-1].split("/")[-1]
        assert p.exists()
        assert len(shot["sha256"]) == 64
    assert shots["before"]["sha256"] != shots["after"]["sha256"]


def test_evidence_is_never_overwritten(tmp_path, monkeypatch):
    d = cd.ClientDriver(backend=FakeBackend(), evidence_dir=tmp_path)
    d.attach()
    monkeypatch.setattr(cd, "_utc", lambda: "2026-09-05T06:00:00Z")
    d.click_and_verify(10, 10, label="dup")
    with pytest.raises(cd.ClientDriveError, match="immutable"):
        d.click_and_verify(10, 10, label="dup")


def test_the_record_carries_what_a_reader_needs_to_check_it(tmp_path):
    d = cd.ClientDriver(backend=FakeBackend(), evidence_dir=tmp_path)
    d.attach()
    rec = d.click_and_verify(10, 10, label="audit")
    for key in ("window", "requested_window_point", "screen_point",
                "focused", "verdict", "why", "changed_fraction",
                "change_threshold", "utc", "captures"):
        assert key in rec, key
    assert rec["window"]["pid"] == 4242
    assert rec["window"]["dpi_aware"] is True
