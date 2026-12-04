"""Compact, deterministic worker mission packet derived from LIVE state (host only).

A worker receives ONLY: product + lineage, mission and exact source hashes, writable / frozen scope, dependencies and the current frontier pointer, applicable recipes and retained
lessons (digests + headlines), the rejected / superseded candidate hashes of THIS product and lineage, the expected deliverable, the acceptance command, the time / usage budget and
the visual checkpoint requirement.  Never chat history, whole chronicles, broad repository summaries or another avatar's records.

``emit`` derives everything it can from the repository (project file, candidate rulings, lessons, recipes, HEAD) and re-hashes every declared source / dependency from disk.
``verify`` re-derives the BINDING (the hashes of all live inputs) and reports a packet STALE when any of them changed.  The launch record binds ``packet_sha256``.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

SCHEMA = "af-mission-packet/1"
MAX_PACKET_BYTES = 24 * 1024
MAX_LESSONS = 12
FORBIDDEN_KEYS = ("chat", "history", "transcript", "chronicle", "repository_summary")


class PacketRefused(Exception):
    pass


def canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha(o) -> str:
    return hashlib.sha256(canon(o).encode("utf-8")).hexdigest()


def file_sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _head(repo_root: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo_root), capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "UNAVAILABLE"


def _project(repo_root: Path, product: str) -> tuple[Path, dict]:
    if not product or "/" in product or "\\" in product or ".." in product:
        raise PacketRefused(f"unusable product id {product!r}")
    p = repo_root / "avatar-projects" / product / "PROJECT.json"
    if not p.is_file():
        raise PacketRefused(f"no avatar project for product {product!r} (avatar-projects/{product}/PROJECT.json)")
    doc = json.loads(p.read_text("utf-8"))
    if doc.get("product_id") != product:
        raise PacketRefused(f"project file says product_id={doc.get('product_id')!r}, requested {product!r}")
    return p, doc


def _rulings(repo_root: Path, product: str, lineage: str) -> tuple[Path | None, list[dict]]:
    p = repo_root / "avatar-projects" / product / "candidate-rulings.json"
    if not p.is_file():
        return None, []
    doc = json.loads(p.read_text("utf-8"))
    if doc.get("lineage") != lineage:
        raise PacketRefused(f"candidate-rulings lineage {doc.get('lineage')!r} != project lineage {lineage!r}")
    return p, [{"sha256": r["sha256"], "ruling": r["ruling"], "label": r.get("label")} for r in doc.get("rulings", []) if r.get("ruling") in ("REJECTED", "SUPERSEDED")]


def _lessons(repo_root: Path, product: str):
    from factory.chronicle import lessons as L
    r = L.retrieve(repo_root, product)
    rows = [{"headline": L._headline(x)[:160]} for x in r.get("lessons", [])[:MAX_LESSONS]]
    return {"product": r.get("product"), "digest": r.get("lesson_set_digest"), "count": len(r.get("lessons", [])), "headlines": rows}


def _recipes(repo_root: Path, regions, text: str):
    from factory import recipes as R
    rs = R.recipe_set(repo_root, regions=list(regions), text=text)
    return {"digest": rs.get("digest"), "recipes": [{k: x.get(k) for k in ("recipe_id", "version", "sha256")} for x in rs.get("recipes", [])]}


def _verified(repo_root: Path, rows) -> list[dict]:
    out = []
    for r in rows:
        p = Path(r["path"])
        p = p if p.is_absolute() else repo_root / p
        if not p.is_file():
            raise PacketRefused(f"declared input does not exist: {r['path']}")
        actual = file_sha(p)
        if r.get("sha256") and r["sha256"] != actual:
            raise PacketRefused(f"declared sha256 for {r['path']} is stale (declared {r['sha256'][:12]}…, live {actual[:12]}…)")
        out.append({"path": str(r["path"]).replace("\\", "/"), "sha256": actual, **({"role": r["role"]} if r.get("role") else {})})
    return out


def binding(repo_root: Path, packet: dict) -> dict:
    """The hashes of every live input the packet was derived from.  Equal to ``packet['binding']`` iff nothing it depends on changed."""
    product = packet["product"]
    proj_path, proj = _project(repo_root, product)
    rp, _ = _rulings(repo_root, product, proj.get("lineage_id"))
    return {"head": _head(repo_root), "project_sha256": file_sha(proj_path), "rulings_sha256": file_sha(rp) if rp else "NONE",
            "lesson_digest": _lessons(repo_root, product)["digest"], "recipe_digest": _recipes(repo_root, packet["recipes"]["regions"], packet["recipes"]["text"])["digest"],
            "sources": {s["path"]: file_sha(_abs(repo_root, s["path"])) if _abs(repo_root, s["path"]).is_file() else "MISSING" for s in packet["sources"]},
            "dependencies": {d["path"]: file_sha(_abs(repo_root, d["path"])) if _abs(repo_root, d["path"]).is_file() else "MISSING" for d in packet["dependencies"]}}


def _abs(repo_root: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else repo_root / q


def emit(repo_root, *, product: str, mission: str, task: str, expected_deliverable: str, acceptance_command: str, sources, writable_scope, frozen_scope, dependencies=(),
         regions=(), recipe_text: str = "", ttl_s: int = 2700, usage_budget=None, visual_checkpoint: str = "none required for this deliverable") -> dict:
    repo_root = Path(repo_root)
    proj_path, proj = _project(repo_root, product)
    lineage = proj.get("lineage_id")
    rp, rejected = _rulings(repo_root, product, lineage)
    for k, v in (("mission", mission), ("task", task), ("expected_deliverable", expected_deliverable), ("acceptance_command", acceptance_command)):
        if not str(v or "").strip():
            raise PacketRefused(f"{k} is required")
    packet = {
        "schema": SCHEMA, "product": product, "lineage": lineage, "mission": mission, "task": task,
        "sources": _verified(repo_root, sources), "writable_scope": sorted(writable_scope), "frozen_scope": sorted(frozen_scope),
        "dependencies": _verified(repo_root, dependencies), "frontier": str(proj.get("current_next_work"))[:600] if proj.get("current_next_work") is not None else "NONE",
        "recipes": {**_recipes(repo_root, regions, recipe_text), "regions": sorted(regions), "text": recipe_text},
        "lessons": _lessons(repo_root, product), "rejected_or_superseded_candidates": sorted(rejected, key=lambda r: r["sha256"]),
        "expected_deliverable": expected_deliverable, "acceptance_command": acceptance_command,
        "budget": {"ttl_s": min(int(ttl_s), 2700), "usage": usage_budget if usage_budget is not None else "UNAVAILABLE"}, "visual_checkpoint": visual_checkpoint,
    }
    packet["binding"] = binding(repo_root, packet)
    packet["packet_sha256"] = sha({k: v for k, v in packet.items() if k != "packet_sha256"})
    size = len(canon(packet).encode("utf-8"))
    if size > MAX_PACKET_BYTES:
        raise PacketRefused(f"packet is {size} bytes (> {MAX_PACKET_BYTES}): a worker packet is compact, not a context dump")
    return packet


def verify(repo_root, packet: dict) -> list[str]:
    """Problems that make the packet unusable: tampered, foreign keys, or STALE against live state.  Empty list = current."""
    repo_root = Path(repo_root)
    problems = []
    if packet.get("schema") != SCHEMA:
        return [f"not a {SCHEMA} packet"]
    for k in packet:
        if any(f in k.lower() for f in FORBIDDEN_KEYS):
            problems.append(f"forbidden context key {k!r}")
    if sha({k: v for k, v in packet.items() if k != "packet_sha256"}) != packet.get("packet_sha256"):
        problems.append("packet_sha256 does not match its content (tampered)")
    try:
        live = binding(repo_root, packet)
    except (PacketRefused, OSError, ValueError, KeyError) as exc:
        return problems + [f"cannot re-derive live binding: {exc}"]
    for k, v in live.items():
        if v != packet["binding"].get(k):
            problems.append(f"STALE: {k} changed since the packet was emitted")
    return problems


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--repo-root", default=".")
    e.add_argument("--spec", required=True, help="JSON file with the emit() keyword arguments")
    e.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--repo-root", default=".")
    v.add_argument("packet")
    a = ap.parse_args(argv)
    if a.cmd == "emit":
        try:
            pkt = emit(a.repo_root, **json.loads(Path(a.spec).read_text("utf-8")))
        except PacketRefused as exc:
            print(f"REFUSED: {exc}")
            return 2
        Path(a.out).write_text(json.dumps(pkt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(pkt["packet_sha256"])
        return 0
    probs = verify(a.repo_root, json.loads(Path(a.packet).read_text("utf-8")))
    print("\n".join(probs) if probs else "CURRENT")
    return 1 if probs else 0


if __name__ == "__main__":
    raise SystemExit(main())
