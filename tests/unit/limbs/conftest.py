"""The analytic fixtures live beside the tests; make them importable by
basename, the way tests/unit/af/conftest.py does for tools/af."""
import sys
from pathlib import Path

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
