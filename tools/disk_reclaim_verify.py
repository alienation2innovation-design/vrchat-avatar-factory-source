"""Verify the KEPT set of the 2026-10-14 disk reclaim after Gary has run the delete script (READ-ONLY).

    python -m tools.disk_reclaim_verify --manifest docs/r14/evidence/disk-reclaim-2026-10-14/manifest.json --out docs/r14/evidence/disk-reclaim-2026-10-14/integrity.json

Checks: (1) every kept binary still exists and its sha256 equals the manifest's; (2) no file of the delete list remains that should be gone is reported (informational); (3) the immutable set named in the
handoff (nkK1, ifcK1, rb23, topo29, nk3, clean3, fair11, topo25, meshy-mv-1, templates) is present; (4) free space.  Exit 1 on any missing or changed kept file.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

MUST = ["builds/_work/base-v1/cand-c4/c4_nkK1.blend", "builds/_work/base-v1/cand-c4/c4_ifcK1.blend", "builds/_work/base-v1/cand-c4/c4_rb23.blend", "builds/_work/base-v1/cand-c4/c4_topo29.blend",
        "builds/_work/base-v1/cand-c4/c4_nk3.blend", "builds/_work/base-v1/cand-c4/c4_clean3.blend", "builds/_work/base-v1/cand-c4/c4_fair11.blend", "builds/_work/base-v1/cand-c4/c4_topo25.blend",
        "builds/_work/base-v1/template/body_a.npz", "builds/_work/base-v1/template-muscular/body_a.npz", "builds/_work/base-v1/meshy-mv-1/registered_V.npy"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    m = json.load(open(a.manifest))
    kept = m["kept_binaries"]
    missing, changed = [], []

    def chk(k):
        p = k["path"]
        if not os.path.isfile(p):
            return ("missing", p)
        if k.get("sha256") and sha(p) != k["sha256"]:
            return ("changed", p)
        return None
    with ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(chk, kept):
            if r:
                (missing if r[0] == "missing" else changed).append(r[1])
    root = r"C:\Projects\vrchat-avatar-factory"
    must = {x: os.path.isfile(os.path.join(root, x.replace("/", os.sep))) for x in MUST}
    remaining = sum(1 for x in m["delete"] if os.path.isfile(x["path"]))
    res = {"kept_binaries_checked": len(kept), "missing": missing, "changed": changed, "immutable_set_present": must, "delete_list_files_still_present": remaining, "free_gb": round(shutil.disk_usage("C:\\").free / (1 << 30), 2)}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: (v if k != "immutable_set_present" else all(v.values())) for k, v in res.items() if k not in ("missing", "changed")}), "| missing", len(missing), "| changed", len(changed))
    return 1 if missing or changed or not all(must.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
