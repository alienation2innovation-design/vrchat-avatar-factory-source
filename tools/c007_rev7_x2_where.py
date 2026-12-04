"""c007 rev 7 O5: the rev 6 `x2_where` breakdown, run on the plan built from the ORIENTED sheet (evidence into c007-rev7)."""
from __future__ import annotations

import sys

from tools import c007_rev6_x2_where as W
from tools import c007_rev5_diagnose as D5
from tools.c007_rev7_orientation import OUT


def main() -> int:
    original = D5.jwrite
    W.jwrite = lambda path, doc: original(OUT / "X2-v2-where-oriented.json", doc)
    return W.main()


if __name__ == "__main__":
    sys.exit(main())
