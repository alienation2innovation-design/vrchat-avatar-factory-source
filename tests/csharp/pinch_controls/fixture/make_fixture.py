"""Cut the real partner pads out of a Unity pinch pose dump into plain-text fixtures.

Why: the controls must be proven on the pad Unity actually measured, not on a
synthetic sphere alone -- the Right pad's open, seam-split boundary is what
exposed the partial pseudo-normal fan. Only the partner pad (region 3) and
every triangle touching one of its vertex POSITIONS are kept (the fan the
reader needs), in the dump's original order, so the probe's own sampling
(every partner triangle / 40) selects the same triangles it did in the dump.

    python make_fixture.py DUMP.json OUT_DIR
Output: OUT_DIR/<Side>.txt  "nv nt", nv lines "x y z region", nt lines "i j k".
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def main(dump: str, out: str) -> int:
    raw = Path(dump).read_bytes()
    print("source sha256", hashlib.sha256(raw).hexdigest())
    for s in json.loads(raw)["sides"]:
        P, R, T = s["positions"], s["region"], s["triangles"]
        pad_pos = {tuple(P[i]) for t in T if all(R[i] == 3 for i in t) for i in t}
        keep = [t for t in T if any(tuple(P[i]) in pad_pos for i in t)]
        used = sorted({i for t in keep for i in t})
        remap = {v: n for n, v in enumerate(used)}
        lines = ["%d %d" % (len(used), len(keep))]
        lines += ["%r %r %r %d" % (P[i][0], P[i][1], P[i][2], R[i]) for i in used]
        lines += ["%d %d %d" % tuple(remap[i] for i in t) for t in keep]
        Path(out, s["side"] + ".txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(s["side"], "kept", len(keep), "of", len(T), "triangles;",
              sum(1 for t in keep if all(R[i] == 3 for i in t)), "partner-pad triangles")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
