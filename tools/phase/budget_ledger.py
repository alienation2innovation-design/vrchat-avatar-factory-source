"""supersedes: nothing (first whole-avatar budget ledger; the S5 D3 line "total garment budget <= 70k" and the per-piece caps in s6_ring_checks / recipe 2.1.0 are superseded by contracts/budget/lord-z-allocation.json).

AC-1 (Astra review pkg 1): ONE candidate-bound table of the whole avatar against the dated VRChat performance-rank contract and the project assembly contract, with a per-piece DELIVERY allocation that every
triangle-spending garment writer must hold before it runs.

  reconcile(repo)                       the table + totals + problems (read-only; hashes every input it cites)
  allocation_for(piece, repo)           the piece's allocation row (None when it has none)
  require_allocation(piece, tris, repo) raises AllocationRefused when the piece has no allocation, or `tris` exceeds it; the writers call it BEFORE spending triangles
  slot_reconciliation(repo)             the paid-slot arithmetic against the ledger, requests and caps (the 180-vs-240 question)

Triangles are DELIVERY triangles (after assembly), counted with disabled toggle objects: VRChat counts them.  A reduction is never assumed: a source of reduction is listed with the evidence it still needs and is
NOT subtracted until that evidence exists (`reductions[*].counted == false`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ALLOCATION = "contracts/budget/lord-z-allocation.json"
RANKS = "contracts/vrchat/performance-ranks-2026-04-21.json"
ASSEMBLY = "contracts/components/lord-z/assembly.json"
SPEND = "contracts/spend.json"
LEDGER = "docs/r14/evidence/s6/ledger.json"
REQUESTS = "docs/r14/evidence/s6/requests.json"
TIER = 1                                                         # PC "Good" in the rank arrays [Excellent, Good, Medium, Poor]
BC_BYTES_PER_PX = 1.0                                            # BC7/DXT5 on the GPU: one byte per texel; mip chain adds a third
MIP = 4.0 / 3.0


class AllocationRefused(ValueError):
    pass


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load(repo, rel):
    return json.loads((Path(repo) / rel).read_text(encoding="utf-8"))


def allocation_for(piece, repo=REPO):
    a = _load(repo, ALLOCATION)
    for r in a["pieces"]:
        if r["id"] == piece:
            return r
    return None


def require_allocation(piece, tris, repo=REPO):
    """The writer's gate: no allocation, no triangles.  `tris` is the piece's DELIVERED triangle count (or the budget the writer is about to decimate to)."""
    r = allocation_for(piece, repo)
    if r is None:
        raise AllocationRefused("piece %r has no row in %s: allocate its delivery triangles before any fitting spends them" % (piece, ALLOCATION))
    if tris > r["delivery_tris"]:
        raise AllocationRefused("piece %r: %d triangles exceed its allocation of %d (%s); a fidelity miss is not bought with triangles" % (piece, tris, r["delivery_tris"], ALLOCATION))
    return r


def texture_mb(images):
    return sum(w * h * BC_BYTES_PER_PX * MIP for w, h in images) / (1024 * 1024)


def reconcile(repo=REPO):
    repo = Path(repo)
    a = _load(repo, ALLOCATION)
    ranks = _load(repo, RANKS)["pc"]
    asm = _load(repo, ASSEMBLY)
    lim = {"triangles": ranks["triangles"][TIER], "texture_memory_mb": ranks["texture_memory_mb"][TIER], "skinned_meshes": ranks["skinned_meshes"][TIER], "material_slots": ranks["material_slots"][TIER]}
    proj = asm["budgets"]
    rows = a["pieces"]
    fixed = a["fixed"]
    tri_fixed = sum(r["tris"] for r in fixed)
    reserve = sum(r["tris"] for r in a.get("reserves", []) if r.get("counted_against_limit"))
    tri_alloc = sum(r["delivery_tris"] for r in rows)
    tris_total = tri_fixed + tri_alloc
    slots = sorted({s for r in fixed + rows for s in r.get("material_slots", [])})
    skinned = sorted({r["skinned_mesh"] for r in fixed + rows if r.get("skinned_mesh")})
    tex_px = [tuple(t) for r in fixed + rows for t in r.get("textures_px", [])]
    tex_mb = texture_mb(tex_px)
    problems = []
    if tris_total + reserve > lim["triangles"]:
        problems.append("allocated %d + reserve %d triangles exceed the PC-Good limit %d" % (tris_total, reserve, lim["triangles"]))
    if len(skinned) > lim["skinned_meshes"]:
        problems.append("%d skinned meshes planned (%s) exceed the PC-Good limit %d: merge, or accept Medium" % (len(skinned), ", ".join(skinned), lim["skinned_meshes"]))
    if len(slots) > lim["material_slots"]:
        problems.append("%d material slots exceed the PC-Good limit %d" % (len(slots), lim["material_slots"]))
    if len(slots) > proj["materials"]:
        problems.append("%d material slots exceed the PROJECT assembly contract's %d (contracts/components/lord-z/assembly.json budgets.materials): atlas, or amend the contract" % (len(slots), proj["materials"]))
    if tex_mb > lim["texture_memory_mb"]:
        problems.append("texture memory %.1f MB exceeds %d MB" % (tex_mb, lim["texture_memory_mb"]))
    if tris_total > proj["triangles"]:
        problems.append("allocated triangles exceed the project assembly budget %d" % proj["triangles"])
    plan_problems = list(problems)
    # the current candidate state against the allocation (what the trial/shipped numbers would do if assembled as they stand)
    state = a["current_state"]
    cur_total = sum(r["tris"] for r in state["rows"])
    over = [(r["id"], r["tris"], allocation_for(r["id"], repo)["delivery_tris"]) for r in state["rows"] if allocation_for(r["id"], repo) and r["tris"] > allocation_for(r["id"], repo)["delivery_tris"]]
    for pid, t, al in over:
        problems.append("trial piece %s has %d triangles against an allocation of %d" % (pid, t, al))
    if cur_total > lim["triangles"]:
        problems.append("the pieces as they stand (%s) assemble to %d triangles, over the %d limit" % (state["label"], cur_total, lim["triangles"]))
    sources = {k: {"path": v, "sha256": sha256_file(repo / v)} for k, v in (("allocation", ALLOCATION), ("ranks", RANKS), ("assembly", ASSEMBLY))}
    return {"schema": "af-avatar-budget-reconciliation/1", "avatar": a["avatar"], "limits": lim, "project_limits": proj, "sources": sources, "fixed": fixed, "pieces": rows, "reductions": a["reductions"],
            "totals": {"fixed_tris": tri_fixed, "allocated_piece_tris": tri_alloc, "allocated_total_tris": tris_total, "reserve_tris": reserve, "headroom_tris": lim["triangles"] - tris_total - reserve, "skinned_meshes": skinned, "material_slots": slots,
                       "texture_mb_estimate": round(tex_mb, 1)},
            "current_state": {"label": state["label"], "rows": state["rows"], "assembled_tris": cur_total, "over_allocation": over, "over_limit_by": max(0, cur_total - lim["triangles"])},
            "open_decisions": a.get("open_decisions", []), "slot_decision": a.get("slot_decision"), "plan_problems": plan_problems, "plan_ok": not plan_problems, "problems": problems, "ok": not problems}


def slot_reconciliation(repo=REPO):
    """The paid-slot arithmetic.  Names which composition each number belongs to; a per-run cap is not a campaign authorisation."""
    repo = Path(repo)
    led = _load(repo, LEDGER)["slots"]
    req = _load(repo, REQUESTS)
    sp = _load(repo, SPEND)["providers"]["meshy"]
    spent = {k: v["consumed_credits"] for k, v in led.items() if v.get("state") == "SUCCEEDED_REMOTE"}
    spent_pieces = sorted({v["piece"] for k, v in led.items() if v.get("state") == "SUCCEEDED_REMOTE"})
    listed = [r["piece"] for r in req["requests"]]
    per = 30
    remaining_listed = [p for p in listed if p not in spent_pieces]
    parked = ["vest"]                                            # GD-005 / decisions batch: vest V2, post-ship
    additions = ["rear-panel", "side-flap"]                      # commissioned in the batch (decisions-batch order)
    rows = {
        "A_stale_requests_json": {"slots": [p for p in listed if p != "trousers"], "credits": per * (len(listed) - 1), "note": "requests.json projected 240 = every listed piece but trousers; sash and panel are now SPENT (the file predates the ledger); not a plan"},
        "B_original_list_remaining": {"slots": remaining_listed, "credits": per * len(remaining_listed), "note": "the nine-slot list minus trousers, sash, panel: the 180"},
        "C_standing_order_remaining": {"slots": [p for p in remaining_listed if p not in parked] + additions, "credits": per * (len([p for p in remaining_listed if p not in parked]) + len(additions)),
                                       "note": "the standing authorisation's scope: the original list minus the parked vest, plus the two commissioned additions"},
        "D_all_in": {"slots": remaining_listed + additions, "credits": per * (len(remaining_listed) + len(additions)), "note": "if the vest is un-parked: this is the 240"},
    }
    campaign = {k: sum(spent.values()) + v["credits"] for k, v in rows.items()}
    return {"spent_credits": sum(spent.values()), "spent_pieces": spent_pieces, "per_slot": per, "per_run_cap": sp["per_run_cap_credits"], "per_call_max": sp["per_call_max_credits"], "compositions": rows, "campaign_total_if": campaign,
            "named": "C_standing_order_remaining", "named_credits": rows["C_standing_order_remaining"]["credits"], "named_slots": rows["C_standing_order_remaining"]["slots"],
            "reconciled": "RECONCILED 2026-10-22 under the Lead's technical authority at the user's direction: the remaining scope is the seven named slots (collar, armband, cuff, hoop, forehead, rear-panel, side-flap) = 210 credits, campaign total 300; the vest is PARKED (GD-005, V2, zero allocation); the batch stays HELD behind tools/phase/batch_gate.py",
            "authority_note": "contracts/spend.json authorisation batch-after-trousers-green (seq 450) names '8-piece garment run plus rear panel and side flap'; with the vest parked by the decisions batch the unspent paid slots are the five of C plus nothing else, "
                              "so C is 7 slots = 210 credits and the all-in 8 = 240 only if the vest is un-parked. The per-run cap (300) holds C and D; it authorises neither.",
            "authorisation_note": "the standing authorisation's '8-piece garment run plus rear panel and side flap' counts the sash and panel already generated; the seven unspent slots are what remains. This reconciles scope; it spends nothing and does not open the batch."}


def main(argv=None):
    r = reconcile()
    r["slots"] = slot_reconciliation()
    out = REPO / "docs/r14/evidence/budget/lord-z-budget-reconciliation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"totals": r["totals"], "limits": r["limits"], "plan_problems": r["plan_problems"], "plan_ok": r["plan_ok"], "state_problems": [p for p in r["problems"] if p not in r["plan_problems"]], "slots": r["slots"]["campaign_total_if"]}, indent=1))
    return r


if __name__ == "__main__":
    main()
