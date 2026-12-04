"""Y4: register + hash a design pack and record the Gary approval (design-pack gate, factory/avatar/build_order.py gate 8).

    python -m tools.phase.register_pack <pack dir> <pack_id> --approved-by Gary --utc <utc> --quote "<verbatim>" --evidence <path> --chronicle-key <logical key>

pack_sha256 = sha256 of the sorted lines '<relative path>:<file sha256>' joined by LF (PACK.json excluded), so any changed image changes the pack hash.  The approvals record lists
the pack under every garment family it covers and says plainly what the pack does not contain (`known_gaps`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

NEED = ["front", "back", "side_left", "three_quarter", "isolated", "fitted_to_base_v1", "trim_closeups", "named_colours_and_materials"]


def pack_hash(root: Path):
    files = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "PACK.json":
            rel = p.relative_to(root).as_posix()
            files.append((rel, hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_size))
    files.sort()
    sha = hashlib.sha256("\n".join(f"{a}:{b}" for a, b, _ in files).encode()).hexdigest()
    return files, sha


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pack_dir")
    ap.add_argument("pack_id")
    ap.add_argument("--product", default="lord-z")
    ap.add_argument("--approved-by", required=True)
    ap.add_argument("--utc", required=True)
    ap.add_argument("--quote", required=True)
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--chronicle-key", required=True)
    ap.add_argument("--families", default="trousers,sash,collar,bands,jewelry,cuffs,anklets")
    ap.add_argument("--known-gap", action="append", default=[])
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    root = repo / a.pack_dir
    files, sha = pack_hash(root)
    rec = {"by": a.approved_by, "utc": a.utc, "user_quote": a.quote, "record": "chronicle %s gary event %s" % (a.product, a.chronicle_key)}
    doc = {"schema": "af-design-pack/1", "pack_id": a.pack_id, "product": a.product, "status": "APPROVED", "pack_sha256": sha,
           "pack_sha256_rule": "sha256 of the sorted lines '<relative path>:<file sha256>' joined by LF; PACK.json excluded",
           "images": len(files), "files": [{"path": x, "sha256": y, "bytes": z} for x, y, z in files], "approval": rec, "known_gaps": a.known_gap}
    (root / "PACK.json").write_text(json.dumps(doc, indent=1), encoding="utf-8", newline="\n")
    path = repo / "avatar-projects" / a.product / "designs" / "design-pack-approvals.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(path.read_text("utf-8")) if path.is_file() else {"schema": "af-design-pack-approvals/1", "packs": {}}
    for fam in a.families.split(","):
        cur["packs"][fam] = {"status": "APPROVED", "pack_sha256": sha, "approved_by": a.approved_by, "approved_utc": a.utc, "record": rec["record"],
                             "contains": [n for n in NEED if n not in {g.split("no ")[-1] for g in a.known_gap}], "known_gaps": a.known_gap,
                             "pack": "%s/PACK.json" % a.pack_dir}
    path.write_text(json.dumps(cur, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"images": len(files), "pack_sha256": sha, "approvals": str(path)}))
    return sha


if __name__ == "__main__":
    main()
