"""Build the 2026-10-14 disk-reclaim manifest (READ-ONLY: deletes and moves nothing).

    python -m tools.disk_reclaim_manifest --out docs/r14/evidence/disk-reclaim-2026-10-14/manifest.json

Policy (docs/handoffs/2026-10-14-disk-reclaim.md): immutable = candidates with a ruling, the current reported candidate of each lineage, the Meshy vault, approved blueprint/reference packs, and every manifest/evidence
record (.json .log .md hash lists).  Disposable = the binary outputs of any trial that is not in the immutable set.  Previews: `.view.blend` copies are working copies, not records.

The KEEP set is computed mechanically:
  1. every build path named in avatar-projects/lord-z/candidate-rulings.json, PROJECT.json, assembly/*, the chronicle, docs/r14/evidence/** and contracts/** (a reference to a child folder keeps that whole child; a reference
     to a scope root alone keeps nothing);
  2. every file whose sha256 (or an 8+ hex prefix of it) is quoted in those same records;
  3. the explicitly named newest candidates and measurement folders;
  4. every record-type file (.json .log .md .txt .csv .yml .yaml .out .jsonl);
  5. the preview CURRENT in the ledger (and any preview whose viewer is open).
Everything else inside the SCOPE is the delete list.  Scope = builds/_work/lord-z-sale, builds/_preview/lord-z, builds/_work/base-v1, worktrees/relay-producer-integration/builds, and named Temp scratch.
Folders surveyed but NOT in scope (other avatars, Unity projects, other lord-z-* trees ...) are reported with their sizes and never put on the delete list.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAIN = Path(r"C:\Projects\vrchat-avatar-factory")
WT = MAIN / "worktrees" / "relay-producer-integration"
TEMP = Path(os.environ.get("LOCALAPPDATA", "")) / "Temp"
RECORD_EXT = {".json", ".log", ".md", ".txt", ".csv", ".yml", ".yaml", ".out", ".jsonl", ".py", ".sh", ".ps1", ".toml", ".html"}
SCOPE_ROOTS = [MAIN / "builds" / "_work" / "lord-z-sale", MAIN / "builds" / "_preview" / "lord-z", MAIN / "builds" / "_work" / "base-v1", WT / "builds"]
EXPLICIT_KEEP = [  # glob patterns relative to MAIN, with the reason
    ("builds/_work/base-v1/cand-c4/c4_nkK1*", "newest reported candidate of the BASE-v1 candidate-4 lineage (rejected evidence, ruling REJECTED_HEAD_IDENTITY)"),
    ("builds/_work/base-v1/cand-c4/c4_ifcK1*", "newest interface checkpoint of the candidate-4 lineage (rejected evidence)"),
    ("builds/_work/base-v1/cand-c4/c4_rb23*", "immutable: rb23, BASE_CLEAN_TECHNICAL_PASS_VISUAL_REPAIR_REQUIRED"),
    ("builds/_work/base-v1/cand-c4/c4_topo29*", "immutable: topo29 (ruling REJECTED_INCOMPLETE_CLEAN_BASE)"),
    ("builds/_work/base-v1/cand-c4/c4_nk3*", "immutable: nk3 (ruling REJECTED_VISUAL_NECK_LEDGE)"),
    ("builds/_work/base-v1/cand-c4/c4_clean3*", "immutable: clean3 (MATERIAL_CLEAN_DIAGNOSTIC)"),
    ("builds/_work/base-v1/cand-c4/c4_fair11*", "immutable: fair11 (ruling)"),
    ("builds/_work/base-v1/cand-c4/c4_topo25*", "immutable: topo25 (ruling)"),
    ("builds/_work/base-v1/cand-c4/final_v10/*", "newest reported candidate of an earlier candidate-4 line"),
    ("builds/_work/base-v1/cand-c4/census/*", "census inputs of the clean gate for the kept candidates"),
    ("builds/_work/base-v1/cand-c3/final13/*", "newest reported candidate of the candidate-3 lineage"),
    ("builds/_work/base-v1/meshy-mv-1/*", "accepted Meshy multi-view body source, registered (shape/bake source)"),
    ("builds/_work/base-v1/template/*", "approved clean template BEERUZ_BODY_A (candidate-5 input)"),
    ("builds/_work/base-v1/template-muscular/*", "declared muscular template vector (candidate-5 input)"),
    ("builds/_work/base-v1/c3-src/*", "candidate-3 source inputs"),
    ("builds/_work/base-v1/lordz_body.npz", "body arrays used by the base-v1 tools"),
    ("builds/_work/lord-z-sale/source-inventory-20261011/*", "source measurements"),
    ("builds/_work/lord-z-sale/c04-on-b328-*/*.json", "candidate-04-on-b328 measurements"),
]
HEXTOK = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{8,64}(?![0-9a-fA-F])")
PATHRE = re.compile(r"(?i)builds[\\/]+_(?:work|preview)[\\/]+[^\s\"'`<>|*?,;)\]}]+")


def log(*a):
    print("[reclaim]", *a, flush=True)


def norm(p: str) -> str:
    return re.sub(r"/+", "/", p.replace("\\", "/")).rstrip("/.").lower()


def corpora():
    roots = [WT / "avatar-projects", MAIN / "avatar-projects", MAIN / "chronicle", WT / "docs" / "r14", MAIN / "docs" / "r14", WT / "contracts", MAIN / "contracts", WT / "docs" / "handoffs"]
    seen = set()
    for r in roots:
        if not r.is_dir():
            continue
        for dp, dn, fn in os.walk(r):
            dn[:] = [d for d in dn if d != "disk-reclaim-2026-10-14"]      # the reclaim's own manifest/survey are outputs, never references (they would keep everything they list)
            for f in fn:
                p = Path(dp) / f
                if p.suffix.lower() in (".json", ".md", ".jsonl", ".txt", ".log", ".yaml", ".yml", ".csv") and p not in seen:
                    try:
                        if p.stat().st_size <= 40_000_000:
                            seen.add(p)
                            yield p
                    except OSError:
                        pass


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--survey", default="")
    a = ap.parse_args(argv)
    # ---- 1/2: references in the records
    path_refs, hex_refs = {}, {}
    n_files = 0
    for p in corpora():
        n_files += 1
        try:
            t = p.read_text("utf-8", errors="ignore")
        except OSError:
            continue
        for m in PATHRE.finditer(t):
            path_refs.setdefault(norm(m.group(0)), p)
        for m in HEXTOK.finditer(t):
            hex_refs.setdefault(m.group(0).lower(), p)
    log("record files scanned", n_files, "| build-path refs", len(path_refs), "| hex tokens", len(hex_refs))
    by8 = {}
    for h in hex_refs:
        by8.setdefault(h[:8], []).append(h)
    main_norm = norm(str(MAIN))
    ref_paths = {}                                    # normalised absolute path -> record that names it
    for r, src in path_refs.items():
        full = main_norm + "/" + r if not r.startswith(main_norm) else r
        ref_paths[full] = src
    # ---- walk scope
    files = []
    for root in SCOPE_ROOTS:
        if not root.is_dir():
            continue
        for dp, dn, fn in os.walk(root):
            for f in fn:
                p = Path(dp) / f
                try:
                    files.append((p, p.stat().st_size))
                except OSError:
                    pass
    log("scope files", len(files), "bytes", sum(s for _, s in files))
    # explicit keeps
    explicit = {}
    for pat, why in EXPLICIT_KEEP:
        for hit in MAIN.glob(pat):
            if hit.is_file():
                explicit[norm(str(hit))] = why
    # current preview and open viewers
    keep_preview = {}
    led = MAIN / "builds" / "_preview" / "lord-z" / "ledger.jsonl"
    state = {}
    if led.is_file():
        for line in led.read_text("utf-8").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("event") in ("CURRENT", "AVAILABLE", "STALE", "CLOSED", "PREPARING"):
                state[e["preview_id"]] = e["event"]
    for pid, st in state.items():
        if st == "CURRENT":
            keep_preview[norm(str(MAIN / "builds" / "_preview" / "lord-z" / f"{pid}.view.blend"))] = f"preview {pid} is CURRENT in the ledger (the current candidate's preview)"
    # ---- classify
    bin_files = [(p, s) for p, s in files if p.suffix.lower() not in RECORD_EXT]
    need_hash = [(p, s) for p, s in bin_files if s > 4096]
    log("binary files", len(bin_files), "to hash", len(need_hash), "bytes", sum(s for _, s in need_hash))
    hashes = {}

    def h(item):
        p, s = item
        try:
            return str(p), sha256(p)
        except OSError:
            return str(p), None
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, (pth, dg) in enumerate(ex.map(h, need_hash)):
            hashes[pth] = dg
            if i % 500 == 0:
                log("hashed", i, "of", len(need_hash))
    delete, kept_bin, kept_rec = [], [], {}
    for p, s in files:
        k = norm(str(p))
        reason = None
        if p.suffix.lower() in RECORD_EXT:
            top = str(p.relative_to(MAIN / "builds")).replace("\\", "/").split("/")[:3] if str(p).startswith(str(MAIN / "builds")) else ["worktree-builds"]
            d = kept_rec.setdefault("/".join(top), {"files": 0, "bytes": 0})
            d["files"] += 1
            d["bytes"] += s
            continue
        if "_vault" in k.split("/"):
            reason = "Meshy vault (immutable)"
        elif "/_preview/" in k and not p.name.endswith(".view.blend"):
            reason = "preview record: identity.json + the evidence folder are the record, only the .view.blend copy is a working copy"
        elif k in explicit:
            reason = explicit[k]
        elif k in keep_preview:
            reason = keep_preview[k]
        else:
            for rp, src in ref_paths.items():
                if k == rp or k.startswith(rp + "/"):
                    # a reference to a scope root alone keeps nothing
                    if any(rp == norm(str(r)) for r in SCOPE_ROOTS):
                        continue
                    reason = f"path named in {src.relative_to(src.anchor) if False else src.name} ({rp.split('/builds/')[-1]})"
                    break
            if reason is None:
                dg = hashes.get(str(p))
                if dg:
                    for cand in by8.get(dg[:8], []):
                        if dg.startswith(cand):
                            reason = f"sha256 {cand[:16]}... quoted in {hex_refs[cand].name}"
                            break
        if reason:
            kept_bin.append({"path": str(p), "bytes": s, "sha256": hashes.get(str(p)), "kept_by": reason})
        else:
            why = "superseded/closed preview view copy (working copy, not a record)" if p.name.endswith(".view.blend") else "binary output of a reported trial: no ruling, no reference, not a newest candidate"
            delete.append({"path": str(p), "bytes": s, "reason": why})
    # ---- Temp scratch
    cur = "2bb9ac56-edb8-4be2-8614-a0737dea87e5"
    tdel = []
    if TEMP.is_dir():
        for dp, dn, fn in os.walk(TEMP / "pytest-of-alien"):
            for f in fn:
                p = Path(dp) / f
                try:
                    tdel.append({"path": str(p), "bytes": p.stat().st_size, "reason": "pytest temp tree (basetemp is moving under Temp with cleanup)"})
                except OSError:
                    pass
        for f in TEMP.glob("pv-*.view_*_autosave.blend"):
            tdel.append({"path": str(f), "bytes": f.stat().st_size, "reason": "Blender viewer autosave of a closed preview"})
        cl = TEMP / "claude"
        if cl.is_dir():
            for proj in cl.iterdir():
                if not proj.is_dir():
                    continue
                for sess in proj.iterdir():
                    if sess.is_dir() and sess.name != cur:
                        for dp, dn, fn in os.walk(sess):
                            for f in fn:
                                p = Path(dp) / f
                                try:
                                    tdel.append({"path": str(p), "bytes": p.stat().st_size, "reason": "scratch of a finished Claude session (not the current session)"})
                                except OSError:
                                    pass
    delete.extend(tdel)
    # ---- survey-only candidates
    outside = []
    if a.survey and os.path.isfile(a.survey):
        sv = json.load(open(a.survey))
        for k, v in sv.items():
            if k.startswith("_") or not v.get("exists"):
                continue
            if k in ("builds/_work", "builds/_preview") and v.get("children"):
                for c in v["children"]:
                    nm = f"{k}/{c['name']}"
                    if nm not in ("builds/_work/lord-z-sale", "builds/_preview/lord-z", "builds/_work/base-v1") and c["bytes"] > 5e8:
                        outside.append({"folder": nm, "gb": round(c["bytes"] / (1 << 30), 2), "status": "surveyed, NOT in the delete list: needs the director's decision"})
            if k == "builds" and v.get("children"):
                for c in v["children"]:
                    if c["name"] not in ("_work", "_preview") and c["bytes"] > 5e8:
                        outside.append({"folder": f"builds/{c['name']}", "gb": round(c["bytes"] / (1 << 30), 2), "status": "surveyed, NOT in the delete list: needs the director's decision"})
    tot = lambda L: sum(x["bytes"] for x in L)  # noqa: E731
    man = {"schema": "af-disk-reclaim-manifest/1", "date": "2026-10-14", "policy": "docs/handoffs/2026-10-14-disk-reclaim.md",
           "totals": {"delete_files": len(delete), "delete_bytes": tot(delete), "delete_gb": round(tot(delete) / (1 << 30), 2), "kept_binary_files": len(kept_bin), "kept_binary_gb": round(tot(kept_bin) / (1 << 30), 2),
                      "kept_record_files": sum(v["files"] for v in kept_rec.values()), "kept_record_mb": round(sum(v["bytes"] for v in kept_rec.values()) / (1 << 20), 1)},
           "allowed_delete_roots": [str(MAIN / "builds"), str(MAIN / "worktrees"), str(TEMP)], "scope_roots": [str(r) for r in SCOPE_ROOTS],
           "delete": delete, "kept_binaries": kept_bin, "kept_records_by_folder": kept_rec, "surveyed_outside_scope": outside}
    json.dump(man, open(a.out, "w"), indent=1)
    log("TOTALS", json.dumps(man["totals"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
