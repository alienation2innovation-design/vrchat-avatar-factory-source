"""Every non-header line of docs/lessons/LESSONS.md parses against the E1 grammar (learning-loop.md)."""
import re
from pathlib import Path

LESSONS = Path(__file__).resolve().parents[3] / "docs" / "lessons" / "LESSONS.md"
STATUSES = {"proposed", "promoted", "retired", "refuted"}
ID = re.compile(r"^L-(\d+)$")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def check_line(line: str) -> str | None:
    """Return a problem description, or None when the line is well-formed."""
    parts = [p.strip() for p in line.split("|")]
    if len(parts) != 8:
        return f"expected 7 pipes / 8 fields, got {len(parts) - 1} pipes"
    if not ID.match(parts[0]):
        return f"bad id {parts[0]!r}"
    if not DATE.match(parts[1]):
        return f"bad date {parts[1]!r}"
    if any(not p for p in parts):
        return "empty field"
    if parts[7] not in STATUSES:
        return f"bad status {parts[7]!r}"
    return None


def lesson_lines(text: str):
    return [l for l in text.splitlines() if l.strip() and not l.startswith("#")]


def test_every_lessons_line_parses_and_ids_are_monotonic():
    lines = lesson_lines(LESSONS.read_text(encoding="utf-8"))
    assert lines, "LESSONS.md has no lessons"
    nums = []
    for l in lines:
        assert check_line(l) is None, f"{l!r}: {check_line(l)}"
        nums.append(int(l.split("|")[0].strip()[2:]))
    assert nums == list(range(1, len(nums) + 1))


def test_synthetic_malformed_lines_fail():
    good = "L-1 | 2026-10-20 | a | r | w | e | rule | refuted"
    assert check_line(good) is None
    assert check_line(good.replace(" | refuted", "")) is not None          # 6 pipes
    assert check_line(good.replace("refuted", "maybe")) is not None        # bad status
    assert check_line(good.replace("2026-10-20", "yesterday")) is not None  # bad date
    assert check_line(good + " | extra") is not None                       # 8 pipes
