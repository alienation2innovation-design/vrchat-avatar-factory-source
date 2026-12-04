"""Fail-closed spend gate for the Lord Z cuff generations (policy MESHY_CUFF_HIGH_QUALITY).

Pure functions: no network, no clock, no mutation.  An EMPTY list is the only thing that lets a cuff
plan reach the paid POST.  Every function answers with every reason at once.

What the gate refuses (Codex ruling 2026-10-12, Gary's cuff reference correction):

* any generation unless the DERIVED state is NEEDS_NEW_MESHY_SOURCE (a source-to-target feasibility check) and Gary has
  opened it; the wrap-bearing references v1-v5 are REJECTED_WRONG_DESIGN and can never authorise anything;
* a packet that carries geometry the source census did not observe, a wrap or spacer, leaf/cannabis imagery, a
  legacy source promoted to appearance authority, or a reopened no-leaf ruling;
* a reference that Gary has not approved, by exact bytes (the sheet, each crop sent, nothing superseded);
* a spend that is not an exact, one-task, one-side, 30-credit grant naming the slot and carrying a token;
* a request for both sides, or for a side the grant does not name;
* a second submission of a slot, and any request that is not the approved views in the approved order.

Defining the policy, building the payload and preparing the packet authorise nothing.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

CUFF_POLICY_ID = "MESHY_CUFF_HIGH_QUALITY"
CUFF_POLICY_SLOT_ID = CUFF_POLICY_ID.lower()
PACKET_REL = "avatar-projects/lord-z/generation-packets/cuff-1/PACKET.json"
APPROVED_STATUS = "APPROVED_BY_GARY"

#: set by tests; production reads the packet that ships with the repository
_REPO_ROOT = Path(__file__).resolve().parents[4]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_packet(repo_root: Path | None = None) -> dict[str, Any]:
    return json.loads((Path(repo_root or _REPO_ROOT) / PACKET_REL).read_text("utf-8"))


def _blank(x: Any) -> bool:
    return not isinstance(x, str) or not x.strip()


#: the derived states of the generation question (Codex 2026-10-12: derived from feasibility evidence, never asserted)
STATE_USABLE = "EXISTING_SOURCE_USABLE"
STATE_NEEDS_NEW = "NEEDS_NEW_MESHY_SOURCE"
STATE_UNDETERMINED = "UNDETERMINED"
GEM_ZONE_MARGIN_MIN_MM = 3.0     # the diamond and its side gems must sit this far inside the ring-free panel of the source


def feasibility_state(feas: Mapping[str, Any] | None) -> tuple[str, list[str]]:
    """Derive whether the existing source cuff can carry the exact candidate04 appearance without inventing visible form.

    EXISTING_SOURCE_USABLE only when, on BOTH sides, every geometry the target needs has an observed source counterpart,
    no visible form is left unresolved, and the diamond and its side gems sit inside the ring-free panel by at least
    GEM_ZONE_MARGIN_MIN_MM.  Any failed check with evidence is NEEDS_NEW_MESHY_SOURCE; no evidence is UNDETERMINED.
    """
    if not isinstance(feas, Mapping) or not isinstance(feas.get("sides"), Mapping) or {"Left", "Right"} - set(feas["sides"]):
        return STATE_UNDETERMINED, ["no source-to-target feasibility evidence for both sides"]
    why: list[str] = []
    for side in ("Left", "Right"):
        s = feas["sides"][side]
        if not isinstance(s, Mapping):
            return STATE_UNDETERMINED, [f"{side}: malformed feasibility record"]
        reqs = s.get("target_geometry_requirements")
        if not isinstance(reqs, list) or not reqs:
            return STATE_UNDETERMINED, [f"{side}: the target's geometry requirements were not inventoried"]
        for req in reqs:
            if not req.get("source_counterpart"):
                why.append(f"{side}: the target needs {req.get('id')!r}, which the source does not contain")
        if s.get("unresolved_visible_form"):
            why.append(f"{side}: visible form is unresolved: {s['unresolved_visible_form']!r}")
        panel, gem = s.get("source_panel_mm_from_rim"), s.get("candidate04_green_gem_zone_mm")
        if not (isinstance(panel, list) and isinstance(gem, list) and len(panel) == 2 and len(gem) == 2):
            return STATE_UNDETERMINED, [f"{side}: ring-free panel or gem zone was not measured"]
        d, p = gem[0] - panel[0], panel[1] - gem[1]
        if d < GEM_ZONE_MARGIN_MIN_MM or p < GEM_ZONE_MARGIN_MIN_MM:
            why.append(f"{side}: the diamond/gem zone {gem} is within {min(d, p):.1f} mm of a raised ring (panel {panel}); it needs {GEM_ZONE_MARGIN_MIN_MM} mm")
    return (STATE_NEEDS_NEW if why else STATE_USABLE), why


def generation_refusals(packet: Mapping[str, Any]) -> list[str]:
    """Paid generation is possible only when the DERIVED state is NEEDS_NEW_MESHY_SOURCE and Gary has opened it."""
    g = packet.get("generation")
    if not isinstance(g, Mapping):
        return ["the packet has no generation record"]
    state, why = feasibility_state(packet.get("feasibility"))
    out: list[str] = []
    if g.get("state") != state:
        out.append(f"generation.state is {g.get('state')!r} but the feasibility evidence derives {state!r}")
    if state == STATE_UNDETERMINED:
        out.append("generation cannot be declared necessary or unnecessary without source-to-target feasibility evidence")
    elif state != STATE_NEEDS_NEW:
        out.append(f"the derived state is {state}: the existing source can carry the approved appearance, so no paid generation is justified"
                   + (f" ({why[0]})" if why else ""))
    if g.get("status") != "OPEN":
        out.append(f"generation is {g.get('status')!r}, not OPEN: paid generation is unauthorized until Gary separately consents")
    return out


def placement_checkpoint_refusals(packet: Mapping[str, Any]) -> list[str]:
    """No ornament, texture or paid generation work before the volumetric placement checkpoint (clay, on the exact approved hand, rest and every pose) is ACCEPTED."""
    cp = packet.get("placement_checkpoint")
    if not isinstance(cp, Mapping) or cp.get("status") != "ACCEPTED_BY_GARY":
        return [f"the placement checkpoint is {(cp or {}).get('status')!r}, not ACCEPTED_BY_GARY: placement must be proven on the exact approved hand (volumetric clearance, rest and every pose) before ornament, texture or paid generation"]
    return []


def source_refusals(packet: Mapping[str, Any], repo_root: Path | None = None) -> list[str]:
    """The packet must split authority, describe only what the source census observed and carry no leaf, wrap or reopened ruling."""
    from factory.avatar import cuff_source_census as C
    root = Path(repo_root or _REPO_ROOT)
    sc = packet.get("source_census") or {}
    try:
        census = json.loads((root / str(sc.get("census_path", ""))).read_text("utf-8"))
        feats = json.loads((root / str(sc.get("source_features_path", ""))).read_text("utf-8"))
        contract = json.loads((root / C.CONTRACT_REL).read_text("utf-8"))
    except (OSError, ValueError) as exc:
        return [f"the source census or the rank-1 contract cannot be read ({exc}); a packet without them is never submittable"]
    out: list[str] = []
    for key, path in (("census_sha256", sc.get("census_path")), ("source_features_sha256", sc.get("source_features_path"))):
        if sha256_file(root / str(path)) != sc.get(key):
            out.append(f"{path} no longer matches the recorded {key}")
    ids = [m.get("id") for m in (((packet.get("feasibility") or {}).get("sides") or {}).get("Left") or {}).get("material_features", [])]
    out.extend(C.feature_problems(packet, C.observed_geometry_ids(census, feats), ids))
    out.extend(C.authority_problems(packet, contract, str(sc.get("source_blend_sha256"))))
    out.extend(C.reference_problems(packet, [r.get("sha256") for r in packet.get("rejected_references", [])]))
    out.extend(C.open_questions_problems(packet))
    out.extend(C.generation_requirement_problems(packet))
    out.extend(C.leaf_problems(packet.get("appearance_record"), "packet", contract))
    return out


def reference_refusals(packet: Mapping[str, Any], repo_root: Path | None = None) -> list[str]:
    """Is the reference Gary's, byte for byte?  Status words and files are joined, never trusted alone."""
    root = Path(repo_root or _REPO_ROOT)
    out: list[str] = []
    ref = packet.get("reference") or {}
    cur = ref.get("current") or {}
    rejected = {r.get("sha256") for r in packet.get("rejected_references", [])}
    if not cur:
        out.append("no approved reference exists: every wrap-bearing reference is REJECTED_WRONG_DESIGN")
    if str(cur.get("status", "")).startswith("REJECTED") or cur.get("sha256") in rejected:
        out.append(f"reference {cur.get('id')!r} is REJECTED_WRONG_DESIGN and cannot authorise generation, placement or production")
    if cur.get("status") != APPROVED_STATUS:
        out.append(f"reference {cur.get('id')!r} is {cur.get('status')!r}; a paid cuff generation needs {APPROVED_STATUS} "
                   f"recorded by Gary, and a pending reference is never silently approved")
    ap = cur.get("approval")
    if not isinstance(ap, Mapping) or _blank(ap.get("by")) or _blank(ap.get("utc")):
        out.append("reference has no approval record (by and utc are both required)")
    elif ap.get("sha256") != cur.get("sha256"):
        out.append("the approval names different bytes than the current reference sheet")
    sheet = root / str(cur.get("path", ""))
    if not sheet.is_file():
        out.append(f"reference sheet {cur.get('path')!r} is missing")
    elif sha256_file(sheet) != cur.get("sha256"):
        out.append("reference sheet bytes no longer match the recorded sha256")
    views = cur.get("views") or []
    if not 1 <= len(views) <= 4:
        out.append(f"{len(views)} reference view(s) are bound; the policy accepts 1-4")
    superseded = {d.get("sha256") for d in ref.get("drafts", [])}
    excluded = set((ref.get("excluded_by_hash") or {}))
    for v in views:
        f = root / str(v.get("path", ""))
        if not f.is_file():
            out.append(f"view {v.get('id')!r} file is missing")
        elif sha256_file(f) != v.get("sha256"):
            out.append(f"view {v.get('id')!r} bytes no longer match the recorded sha256")
        if v.get("sha256") in superseded | excluded:
            out.append(f"view {v.get('id')!r} is a superseded or excluded reference")
    return out


def _slot(packet: Mapping[str, Any], slot_id: str) -> dict[str, Any] | None:
    return next((s for s in (packet.get("spend") or {}).get("slots", []) if s.get("slot_id") == slot_id), None)


def side_refusals(packet: Mapping[str, Any], slot_id: str, requested_sides: Sequence[str]) -> list[str]:
    """One side per task, never mirrored; the side must be the one the slot (and so the grant) names."""
    out: list[str] = []
    slot = _slot(packet, slot_id)
    if slot is None:
        return [f"slot {slot_id!r} is not a cuff slot of this packet"]
    sides = list(requested_sides)
    if len(sides) != 1:
        out.append(f"a cuff task covers exactly one side; this request names {sides!r}")
    elif sides[0] != slot["side"]:
        out.append(f"slot {slot_id!r} is the {slot['side']} cuff; the request names {sides[0]!r}")
    return out


def grant_refusals(packet: Mapping[str, Any], slot_id: str, projected_credits: int | None) -> list[str]:
    """The recorded spend grant must be EXACT: this slot, this side, 30 credits, one task, a token, an author."""
    out: list[str] = []
    spend = packet.get("spend") or {}
    slot = _slot(packet, slot_id)
    if slot is None:
        return [f"slot {slot_id!r} is not a cuff slot of this packet"]
    if spend.get("authorized") is not True:
        out.append("spend.authorized is not true: nobody has authorised any credits")
    if _blank(spend.get("require_confirm_token")):
        out.append("no confirm token has been issued for this packet")
    g = spend.get("grant")
    if not isinstance(g, Mapping):
        return out + ["there is no recorded spend grant for this slot"]
    for k in ("by", "utc"):
        if _blank(g.get(k)):
            out.append(f"spend grant has no {k}")
    if g.get("slot_id") != slot_id:
        out.append(f"the grant names slot {g.get('slot_id')!r}, not {slot_id!r}")
    if g.get("side") != slot["side"]:
        out.append(f"the grant names side {g.get('side')!r}; this slot is {slot['side']}")
    if g.get("tasks") != 1 or isinstance(g.get("tasks"), bool):
        out.append(f"the grant covers {g.get('tasks')!r} task(s); it must cover exactly 1")
    if g.get("credits") != slot["credits"] or isinstance(g.get("credits"), bool):
        out.append(f"the grant is for {g.get('credits')!r} credits; the slot costs exactly {slot['credits']}")
    if projected_credits is not None and projected_credits != slot["credits"]:
        out.append(f"the policy projects {projected_credits} credits; the slot is bound to {slot['credits']}")
    return out


def spend_refusals(packet: Mapping[str, Any], slot_id: str, *, requested_sides: Sequence[str],
                   authorization: Any, supplied_token: str | None, submit_attempts: int = 0) -> list[str]:
    """The driver-side check: the live SpendAuthorization must be the recorded grant, no wider."""
    out = side_refusals(packet, slot_id, requested_sides) + grant_refusals(packet, slot_id, None)
    slot = _slot(packet, slot_id)
    if authorization is None:
        out.append("no spend authorisation was supplied")
    elif slot is not None:
        if getattr(authorization, "max_credits", None) != slot["credits"]:
            out.append(f"the authorisation caps {getattr(authorization, 'max_credits', None)!r} credits; it must be exactly {slot['credits']}")
        if getattr(authorization, "max_tasks", None) != 1:
            out.append(f"the authorisation covers {getattr(authorization, 'max_tasks', None)!r} tasks; one side per task means exactly 1")
    expected = (packet.get("spend") or {}).get("require_confirm_token")
    if _blank(expected) or _blank(supplied_token) or not hmac.compare_digest(str(expected), str(supplied_token)):
        out.append("the confirm token is absent or does not match")
    if submit_attempts >= 1:
        out.append(f"slot {slot_id!r} was already submitted; a retry is a new slot under a new authorisation")
    return out


def plan_refusals(plan: Any, repo_root: Path | None = None, packet: Mapping[str, Any] | None = None) -> list[str]:
    """Everything about a SubmissionPlan under the cuff policy that can be decided before a socket opens.

    Called from provider.validate_plan, which submit() runs first.  A plan whose slot is not the cuff
    policy is not this gate's business and returns [].
    """
    slot = plan.slot
    if getattr(slot, "policy_id", "") != CUFF_POLICY_SLOT_ID:
        return []
    try:
        pk = dict(packet) if packet is not None else load_packet(repo_root)
    except (OSError, ValueError) as exc:
        return [f"the cuff packet cannot be read ({exc}); refusing rather than spending without it"]
    out: list[str] = generation_refusals(pk) + placement_checkpoint_refusals(pk) + source_refusals(pk, repo_root)
    if getattr(slot, "subject", "") != "cuff":
        out.append(f"policy {CUFF_POLICY_ID} is for the cuff subject; the slot says {getattr(slot, 'subject', None)!r}")
    out.extend(reference_refusals(pk, repo_root))
    s = _slot(pk, slot.slot_id)
    if s is None:
        out.append(f"slot {slot.slot_id!r} is not a cuff slot of this packet")
        return out
    out.extend(grant_refusals(pk, slot.slot_id, None))
    approved = [v["sha256"] for v in ((pk.get("reference") or {}).get("current") or {}).get("views", [])]
    if list(slot.ordered_view_digests) != approved:
        out.append("the slot's ordered view digests are not exactly the approved views in the approved order")
    payload = getattr(plan, "payload", None)
    if isinstance(payload, Mapping):
        urls = payload.get("image_urls")
        if isinstance(urls, (list, tuple)) and len(urls) != len(approved):
            out.append(f"the payload carries {len(urls)} image(s); the approved set is {len(approved)}")
    return out
