"""AC-2 / FMEA row 35: the S6 detector scripts exit non-zero when their record is not green (Astra: 'ring/trousers scripts end with main(), not status exit')."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def test_detector_mains_exit_with_the_verdict():
    for rel in ("tools/phase/s6t_checks.py", "tools/phase/s6_ring_checks.py"):
        src = (REPO / rel).read_text(encoding="utf-8")
        assert 'sys.exit(0 if main()["green"] else 1)' in src, rel
        assert "import sys" in src, rel
