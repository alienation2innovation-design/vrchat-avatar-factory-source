"""S6-M: Meshy image-to-3D per garment piece, from the refined B-pack sheets (the clothing authority; the Beeruz master is NOT a source: lord-z seq 395).

    python -m tools.s6_meshy_garments plan                       # free: builds and validates every request, prints the projected credits, spends nothing
    python -m tools.s6_meshy_garments run --yes [--pieces trousers,collar] [--attempt 1]
    python -m tools.s6_meshy_garments status                     # free: re-retrieves the tasks in the ledger and vaults the finished ones

`run` SPENDS CREDITS and refuses from an assistant session (factory/generation/netguard.py: "a session may not spend Gary's credits"): run it from an ordinary PowerShell.  Credentials come from the
MESHY_API_KEY environment variable and are never written anywhere.  The ledger (docs/r14/evidence/s6/ledger.json) is written BEFORE each paid call and updated after it, so a crash never leaves an
unrecorded charge and a slot is never paid twice (re-running skips every (piece, attempt) already in the ledger; a new attempt is `--attempt 2`).  Each finished generation is vaulted by
factory/generation/vault.py (builds/_vault/generation/meshy/<task>/: model.glb, textures, thumbnails, checksums, provenance) and bound in avatar-projects/lord-z/garment-sources.json under garments/<piece>
with its task id, mesh sha256, thumbnails and the credits the vendor reports.  The inputs are the crops of tools/s6_garment_inputs.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from factory.generation import spendgate as SG                           # noqa: E402
from factory.generation.providers.meshy import policies as P            # noqa: E402
from factory.generation.providers.meshy.provider import MeshyProvider    # noqa: E402
from factory.generation.remote_contract import CandidateSlot, SubmissionPlan  # noqa: E402

POLICY_ID = "MESHY_MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE"        # the generic multi-image policy; the 'full figure' label is the policy's subject tag, the images are one garment's views
EVID = REPO / "docs/r14/evidence/s6"
LEDGER = EVID / "ledger.json"
REQUESTS = EVID / "requests.json"
BINDING = REPO / "avatar-projects/lord-z/garment-sources.json"
VAULT_ROOT = Path("C:/Projects/vrchat-avatar-factory/builds/_vault")
CAMPAIGN = "lord-z-s6-garments"
ORDER = ("trousers", "sash", "panel", "collar", "armband", "cuff", "vest", "hoop", "forehead")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_inputs() -> dict:
    p = EVID / "inputs/inputs.json"
    if not p.is_file():
        from tools import s6_garment_inputs
        s6_garment_inputs.build(EVID / "inputs")
    return json.loads(p.read_text(encoding="utf-8"))["pieces"]


def piece_images(rec) -> list:
    return [(REPO / i["path"]).read_bytes() for i in rec["images"]]


def build_plan(provider, piece, rec, attempt):
    imgs = piece_images(rec)
    req = provider.build_request(POLICY_ID, imgs)
    pol = P.policy(POLICY_ID)
    slot = CandidateSlot(campaign_id=CAMPAIGN, slot_id="%s-a%d" % (piece, attempt), provider="meshy", policy_id=P.slot_policy_id(pol), policy_version=pol.version, policy_digest=req["policy_digest"],
                         reference_pack_digest=sha(json.dumps(rec, sort_keys=True).encode()), ordered_view_digests=tuple(sha(b) for b in imgs), subject=pol.subject.value, mode=pol.mode.value,
                         seed=int(sha(("%s-%d" % (piece, attempt)).encode())[:7], 16))
    plan = SubmissionPlan(slot=slot, endpoint_key=req["endpoint_key"], payload=req["payload"], images=tuple(imgs))
    return plan, req


def load_ledger():
    return json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.is_file() else {"schema": "af-s6-ledger/1", "campaign": CAMPAIGN, "slots": {}}


def save_ledger(led):
    EVID.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(led, indent=1), encoding="utf-8", newline="\n")


def cmd_plan(a):
    prov = MeshyProvider()
    inputs = load_inputs()
    led = load_ledger()
    rows, total = [], 0
    for piece in ORDER:
        plan, req = build_plan(prov, piece, inputs[piece], a.attempt)
        problems = prov.validate_plan(plan)
        done = plan.slot.slot_id in led["slots"]
        rows.append({"piece": piece, "slot": plan.slot.slot_id, "images": len(plan.images), "payload_bytes": req["payload_bytes"], "payload_digest": plan.payload_digest(), "problems": problems,
                     "projected_credits": P.policy(POLICY_ID).projected_credits, "already_in_ledger": done})
        if not done and not problems:
            total += P.policy(POLICY_ID).projected_credits
    out = {"policy": POLICY_ID, "attempt": a.attempt, "projected_credits_total": total, "requests": rows}
    REQUESTS.parent.mkdir(parents=True, exist_ok=True)
    REQUESTS.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    return 1 if any(r["problems"] for r in rows) else 0


def bind(piece, task_id, vault_dir, snapshot_dict, credits, inputs_rec):
    b = json.loads(BINDING.read_text(encoding="utf-8")) if BINDING.is_file() else {"schema": "af-garment-sources/2", "avatar": "lord-z", "garments": {}}
    glb = Path(vault_dir) / "model.glb"
    b["rule"] = "RP-11/RP-12: garments are generated by Meshy from the B-pack sheet (DESIGN_AUTHORITY) and derived under seq 47; the Beeruz master is not a source (lord-z seq 395)"
    b["body_source"] = "meshy 01a133db (ship body generation)"
    b["design_authority"] = {"pack": "void-pharaoh-v1", "final_target": "lord-z-final-target-2026-09-24.png", "status": "DESIGN_AUTHORITY"}
    b.setdefault("garments", {})[piece] = {"design_authority_sheet": inputs_rec["sheet"], "sheet_sha256": inputs_rec["sheet_sha256"], "meshy_task": task_id, "vault": str(vault_dir).replace("\\", "/"),
                                           "mesh_sha256": sha(glb.read_bytes()) if glb.is_file() else None, "thumbnails": sorted(p.name for p in (Path(vault_dir) / "thumbnails").glob("*")) if (Path(vault_dir) / "thumbnails").is_dir() else [],
                                           "credits": credits, "state": "GENERATED_UNJUDGED", "role": "SOURCE (after SR-16 inspection PASS)"}
    BINDING.write_text(json.dumps(b, indent=1), encoding="utf-8", newline="\n")


SCRIPT = "tools/s6_meshy_garments.py"


def build_inputs_for_hold():
    return json.loads((REPO / "docs/r14/evidence/s6/requests.json").read_text(encoding="utf-8"))["requests"]


def cmd_run(a):
    if not a.yes:
        print("refusing: `run` spends credits; pass --yes after reading `plan`")
        return 2
    from tools.phase import batch_gate as BG                                       # AC-5: the batch is held behind trousers+sash green, the AC-1 allocation, the AC-2 instrument fixtures and ONE garment end-to-end
    try:
        BG.require_open([x for x in a.pieces.split(",") if x] or [r["piece"] for r in build_inputs_for_hold()])
    except BG.BatchHeld as exc:
        print(exc)
        return 5
    try:
        with SG.PaidRun(SCRIPT, "meshy", region="garments-lower") as run:          # the gated path: registry class, Chronicle run_started read back, spend policy
            print("paid run", run.run_id, "cap", run.policy["per_run_cap_credits"], "per call max", run.policy["per_call_max_credits"])
            return _run(a, run)
    except SG.SpendRefused as exc:
        print(exc)
        return 4


def _run(a, run):
    prov = MeshyProvider()
    pre = prov.preflight()
    print("preflight:", pre.reachable, pre.authenticated, "credit balance", pre.credit_balance)
    if not (pre.reachable and pre.authenticated):
        print("preflight notes:", *pre.notes, sep="\n  ")
        return 3
    inputs = load_inputs()
    led = load_ledger()
    pieces = [p for p in (a.pieces.split(",") if a.pieces else ORDER)]
    spent = 0
    for piece in pieces:
        plan, req = build_plan(prov, piece, inputs[piece], a.attempt)
        sid = plan.slot.slot_id
        problems = prov.validate_plan(plan)
        if problems:
            print(piece, "REFUSED before any call:", problems)
            continue
        if sid in led["slots"]:
            print(piece, "already in the ledger (%s): skipped, never paid twice" % led["slots"][sid].get("state"))
            continue
        led["slots"][sid] = {"piece": piece, "attempt": a.attempt, "state": "PREPARED", "payload_digest": plan.payload_digest(), "balance_before": pre.credit_balance, "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        save_ledger(led)
        try:
            run.authorise(sid, P.policy(POLICY_ID).projected_credits)            # ledger slot is already written; caps checked; Chronicle event read back; then ONE POST
            rcpt = prov.submit(plan)
        except Exception as exc:                                    # a possibly-charged outcome is recorded, never retried
            led["slots"][sid].update({"state": "SUBMIT_FAILED_OR_UNKNOWN", "error": "%s: %s" % (type(exc).__name__, str(exc)[:400])})
            save_ledger(led)
            print(piece, "submit failed; recorded; NOT retried:", type(exc).__name__)
            continue
        led["slots"][sid].update({"state": "SUBMITTED", "task_id": rcpt.remote_task_id, "submitted_utc": rcpt.submitted_utc})
        save_ledger(led)
        print(piece, "submitted", rcpt.remote_task_id, flush=True)
        snap, _outcome = prov.follow(rcpt.remote_task_id, on_update=lambda s: print("  ", piece, s.state.value, s.progress, flush=True))
        led["slots"][sid].update({"state": snap.state.value, "consumed_credits": snap.consumed_credits, "raw_status": snap.raw_status})
        save_ledger(led)
        run.outcome(sid, task_id=rcpt.remote_task_id, consumed_credits=snap.consumed_credits, state=snap.state.value)
        if snap.state.value.startswith("SUCCEEDED"):
            vault_piece(prov, led, sid, rcpt.remote_task_id, piece, inputs[piece])
            spent += snap.consumed_credits or 0
    print("credits consumed this run (vendor-reported):", spent)
    return 0


def provenance_factory_for(prov, led, sid, piece, rec):
    """The provenance record of a finished generation, built AFTER the download from what landed (vault.artifacts_block); visual_pass stays PENDING (only Gary writes anything else)."""
    import subprocess
    from factory.generation import provenance as PV, vault as V
    from factory.generation.contracts import utc_now
    plan, req = build_plan(prov, piece, rec, led["slots"][sid]["attempt"])
    pol = P.policy(POLICY_ID)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    slot = led["slots"][sid]

    def factory(outcome):
        return PV.build_provenance(
            generated_utc=utc_now(), provider="meshy", provider_version=str(getattr(prov, "version", "") or "UNKNOWN"), model_ids=[pol.fields["ai_model"]], endpoint=req["endpoint_key"],
            remote_task_id=slot["task_id"],
            policy={"policy_id": pol.policy_id, "policy_version": pol.version, "policy_digest": req["policy_digest"], "request_fingerprint": plan.slot.fingerprint(), "payload_digest": plan.payload_digest(),
                    "seed": plan.slot.seed, "subject": plan.slot.subject, "mode": plan.slot.mode, "parameters": dict(pol.fields)},
            reference={"pack_id": "void-pharaoh-v1/" + piece, "pack_digest": plan.slot.reference_pack_digest, "ordered_view_ids": [i["view"] for i in rec["images"]],
                       "ordered_view_digests": list(plan.slot.ordered_view_digests), "source_hashes": {rec["sheet"]: rec["sheet_sha256"]}, "excluded_view_digests": [], "exclusion_proven": False},
            artifacts=V.artifacts_block(outcome),
            rights={"licence_key": getattr(prov, "licence_key", None) or "UNKNOWN", "rights_mode": "UNKNOWN", "exact_reproduction": False, "reconstruction_authorized": False,
                    "commercial_use_cleared": False, "usable_as_training_data": False, "plan_context": "UNKNOWN", "plan_context_source": "user_declaration", "plan_declared_by": "", "plan_declared_utc": ""},
            factory_commit=commit, docs_version="meshy-docs-2026-08-28", campaign_id=CAMPAIGN, slot_id=sid,
            cost={"consumed_credits": slot.get("consumed_credits"), "projected_credits": pol.projected_credits})
    return factory


def vault_piece(prov, led, sid, task_id, piece, rec):
    from factory.generation import vault as V
    layout = V.VaultLayout(root=VAULT_ROOT, provider="meshy", task_id=task_id)
    out = V.vault_candidate(driver=prov, remote_task_id=task_id, layout=layout, repo_root=REPO, provenance_factory=provenance_factory_for(prov, led, sid, piece, rec))
    led["slots"][sid].update({"vault_state": out.state.value, "vault_reasons": list(out.reasons)})
    save_ledger(led)
    print("  vault:", out.state.value, list(out.reasons))
    if out.state.value == "VAULTED":
        bind(piece, task_id, layout.vault_dir, None, led["slots"][sid].get("consumed_credits"), rec)


def cmd_status(a):
    try:
        with SG.PaidRun(SCRIPT, "meshy", region="garments-lower"):
            return _status(a)
    except SG.SpendRefused as exc:
        print(exc)
        return 4


def _status(a):
    prov = MeshyProvider()
    led = load_ledger()
    inputs = load_inputs()
    for sid, s in led["slots"].items():
        tid = s.get("task_id")
        if not tid or s.get("vault_state") == "VAULTED":
            print(sid, s.get("state"), s.get("vault_state"))
            continue
        snap = prov.retrieve(tid)
        s.update({"state": snap.state.value, "consumed_credits": snap.consumed_credits})
        if snap.state.value.startswith("SUCCEEDED"):
            vault_piece(prov, led, sid, tid, s["piece"], inputs[s["piece"]])
        save_ledger(led)
        print(sid, snap.state.value)
    return 0


def cmd_assets(a):
    """Free: the download hosts a finished task's asset URLs point at (no URL is printed, only the host)."""
    try:
        with SG.PaidRun(SCRIPT, "meshy", region="garments-lower"):
            prov = MeshyProvider()
            for sid, s in load_ledger()["slots"].items():
                if s.get("task_id"):
                    snap = prov.retrieve(s["task_id"])
                    print(sid, snap.state.value, sorted({i.url.host for i in prov.download_plan(snap)}))
            return 0
    except SG.SpendRefused as exc:
        print(exc)
        return 4


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("verb", choices=["plan", "run", "status", "assets"])
    ap.add_argument("--pieces", default="")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "run": cmd_run, "status": cmd_status, "assets": cmd_assets}[a.verb](a)


if __name__ == "__main__":
    sys.exit(main())
