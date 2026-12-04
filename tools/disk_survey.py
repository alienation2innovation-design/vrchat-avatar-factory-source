"""READ-ONLY disk survey for the 2026-10-14 reclaim: per-folder sizes and extension totals.

    python -m tools.disk_survey --out <survey.json>

Walks the roots named in docs/handoffs/2026-10-14-disk-reclaim.md (builds in the main checkout, worktrees and .worktrees, the operator clone, %LOCALAPPDATA%\\Temp) and records, for each root, its immediate children with
total bytes, file counts and the bytes of the heavy binary extensions.  Deletes and moves nothing.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

HEAVY = {".blend", ".blend1", ".blend2", ".npz", ".glb", ".fbx", ".png", ".exr", ".unitypackage", ".vrca", ".tga", ".jpg", ".bin", ".npy"}
MAIN = r"C:\Projects\vrchat-avatar-factory"


def walk(path):
    """(bytes, files, {ext: bytes}) of a tree; unreadable entries are skipped and counted"""
    total, files, ext, skipped = 0, 0, defaultdict(int), 0
    stack = [path]
    while stack:
        p = stack.pop()
        try:
            with os.scandir(p) as it:
                for e in it:
                    try:
                        if e.is_symlink():
                            continue
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        else:
                            sz = e.stat(follow_symlinks=False).st_size
                            total += sz
                            files += 1
                            ext[os.path.splitext(e.name)[1].lower()] += sz
                    except OSError:
                        skipped += 1
        except OSError:
            skipped += 1
    return total, files, dict(ext), skipped


def children(root):
    out = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return out
    for n in names:
        p = os.path.join(root, n)
        if os.path.isdir(p) and not os.path.islink(p):
            b, f, ext, sk = walk(p)
        else:
            try:
                b, f, ext, sk = os.path.getsize(p), 1, {os.path.splitext(n)[1].lower(): os.path.getsize(p)}, 0
            except OSError:
                continue
        out.append({"name": n, "bytes": b, "files": f, "heavy_bytes": sum(v for k, v in ext.items() if k in HEAVY), "ext_bytes": {k: v for k, v in sorted(ext.items(), key=lambda kv: -kv[1])[:6]}, "skipped": sk})
    return sorted(out, key=lambda r: -r["bytes"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    temp = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Temp")
    roots = {
        "builds/_work/lord-z-sale": MAIN + r"\builds\_work\lord-z-sale",
        "builds/_preview/lord-z": MAIN + r"\builds\_preview\lord-z",
        "builds/_work/base-v1/cand-c4": MAIN + r"\builds\_work\base-v1\cand-c4",
        "builds/_work": MAIN + r"\builds\_work",
        "builds/_preview": MAIN + r"\builds\_preview",
        "builds": MAIN + r"\builds",
        "operator/builds": r"C:\Projects\vrchat-avatar-factory-operator\builds",
        "operator": r"C:\Projects\vrchat-avatar-factory-operator",
        "Temp": temp,
        "Temp/claude": os.path.join(temp, "claude"),
    }
    for sub in ("worktrees", ".worktrees"):
        base = os.path.join(MAIN, sub)
        if os.path.isdir(base):
            for n in sorted(os.listdir(base)):
                roots[f"{sub}/{n}"] = os.path.join(base, n)
                if os.path.isdir(os.path.join(base, n, "builds")):
                    roots[f"{sub}/{n}/builds"] = os.path.join(base, n, "builds")
    res = {}
    for k, p in roots.items():
        if not os.path.isdir(p):
            res[k] = {"path": p, "exists": False}
            continue
        print("surveying", k, flush=True)
        res[k] = {"path": p, "exists": True, "children": children(p)}
        res[k]["total_bytes"] = sum(c["bytes"] for c in res[k]["children"])
    res["_free_bytes_C"] = __import__("shutil").disk_usage("C:\\").free
    json.dump(res, open(a.out, "w"), indent=1)
    print("done", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
