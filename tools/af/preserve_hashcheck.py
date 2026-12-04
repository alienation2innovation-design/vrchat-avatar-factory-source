# tools/af/preserve_hashcheck.py
"""Immutable-artefact hash check for the source-preserving plans. Exit 0 only
when every pinned artefact hashes exactly; ABSENT counts as BAD."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "builds/_work/lord-beeruz/0.2.0-pc-retopo/lord-beeruz-0.2.0-pc-retopo.blend":
        "c45382e64c02ad8f59659f12fc317696727a72e10288af742ab733591757de5c",
    "builds/_work/lord-beeruz/0.2.0-pc-retopo/proxy/proxy.blend":
        "c8f1ef57bb504016a87f97d4139fa278aeb955a9126046f61c0b56681a1e685c",
    "builds/_work/lord-beeruz/0.2.0-pc-retopo/qa_FINAL.json":
        "3cd094bfe45a8888a012f9123d916d35ebe05ca75daed932d304d2402fdda0d2",
    "builds/_avatar/lord-z/runs/20260912T0857294316/torso-back-pelvis/iteration-receipt.json":
        "cbfa073500b6563ef87ebbc492484aa4e4f4fc8720b56395399d858b144f9181",
    "chronicle/lord-z/visual-evidence/vr-torso-back-pelvis-i004-675767fd/request.json":
        "0e23c4ee9ab39911d3178e1ad79ea45b33f98678de58f887f2b6f3af0fc947ba",
}


def main() -> int:
    bad = []
    for rel, want in PINS.items():
        path = REPO_ROOT / rel
        h = hashlib.sha256()
        if path.is_file():
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            got = h.hexdigest()
        else:
            got = "ABSENT"
        print(("OK  " if got == want else "BAD ") + rel)
        if got != want:
            bad.append(rel)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
