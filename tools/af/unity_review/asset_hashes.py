"""sha256 of the review project's assembled candidate assets and every Variants/* file (for before/after: a recompile must not touch them).
    python asset_hashes.py out.json          write     |     python asset_hashes.py --compare before.json    compare pre-existing files
"""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.af.unity_review.paths import PROJECT  # noqa: E402
P = PROJECT
ROOTS = ["Assets/AvatarFactory/lord-z-arm-v4", "Assets/AFReview/Variants"]


def snapshot():
    out = {}
    for r in ROOTS:
        for f in sorted((P / r).rglob("*")):
            if f.is_file():
                out[f.relative_to(P).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    # the assembled prefab's sibling top-level metas too
    for m in sorted((P / "Assets/AvatarFactory").glob("lord-z-arm-v4.meta")):
        out[m.relative_to(P).as_posix()] = hashlib.sha256(m.read_bytes()).hexdigest()
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        before = json.load(open(sys.argv[2])); now = snapshot()
        changed = [k for k in before if k in now and before[k] != now[k]]
        missing = [k for k in before if k not in now]
        added = [k for k in now if k not in before]
        print(json.dumps({"files_before": len(before), "changed": changed, "missing": missing, "added_by_others": len(added)}, indent=1))
        sys.exit(1 if changed or missing else 0)
    json.dump(snapshot(), open(sys.argv[1], "w"), indent=0)
    print(len(snapshot()), "files hashed")
