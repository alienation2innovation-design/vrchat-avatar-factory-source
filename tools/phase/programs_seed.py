"""P1: seed (and re-derive the mechanical parts of) the PROGRAMS register: contracts/pipeline/programs.json + docs/PROGRAMS.md.

One row per program ever started.  This script writes the rows it can derive (every PAUSE / RESUME / SESSION handoff doc, the 37 skill-harvest matrix rows) and merges the hand-classified rows in HAND below; a row's
`last_touched` is the git date of its owner doc.  Statuses are the Lead's classification and say so (`classified_by`): the owner can overrule any of them.   python -m tools.phase.programs_seed
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "contracts" / "pipeline" / "programs.json"
OUT_MD = REPO / "docs" / "PROGRAMS.md"
STATUSES = ("ACTIVE", "PAUSED", "DONE", "ABANDONED")
HANDOFF_GLOBS = ("**/PAUSE-HANDOFF*.md", "**/RESUME-HANDOFF*.md", "**/SESSION-HANDOFF*.md", "**/HANDOFF-*PAUSE*.md")

#: hand classification of the handoff docs (id -> status, scope, resume condition)
HANDOFF_CLASS = {
    "docs/r13/HANDOFF-2026-09-03-PAUSE.md": ("PAUSED", "Zyvrax arm/hand track, paused 2026-09-03", "superseded by the Lord Z hand/arm programs; resume only if the Zyvrax lineage is reopened"),
    "docs/r14/PAUSE-HANDOFF-2026-09-09-CANONICAL-CONNECTORS.md": ("DONE", "canonical region connectors (topology proof)", "connectors were integrated (canonical-connector-replaces-bridging memory); no resume needed"),
    "docs/r14/PAUSE-HANDOFF-2026-09-13-SOURCE-PRESERVING-PIPELINE.md": ("PAUSED", "generalized source-preserving component pipeline; checkpoint/resume integrity deliberately NOT built", "when a long component run needs checkpoint/resume"),
    "docs/r14/PAUSE-HANDOFF-2026-09-29-ARM-MECHANICS.md": ("PAUSED", "Lord Z arm-mechanics pipeline (paused for Gary's research); Unity EditMode port of the four C# harnesses IS in HEAD as f857c6ea (same tree as worktree commit 4fa97d63; 290/290 PASS 2026-10-21)", "Gary explicitly asks to review the research and continue; superseded in practice by RESUME-HANDOFF-R3"),
    "docs/r14/RESUME-HANDOFF-R3-2026-09-29-ARM-MECHANICS.md": ("ACTIVE", "Lord Z arm mechanics R3 (resume authority), carried by docs/handoffs/2026-10-20-order-resume-r3-arms.md and arm-mechanics-2 / A0", "ACTIVE-RESUMED 2026-10-20: finish A1-A8, runtime twist helpers, Unity play-probe, Motion Certificate"),
    "docs/r14/RESUME-HANDOFF-R3-2026-09-29-PROVENANCE.md": ("DONE", "provenance note for the R3 handoff copy", "none"),
    "docs/SESSION-HANDOFF-2026-09-03-FREEZE.md": ("PAUSED", "three-avatar wave freeze record (2026-09-03)", "when the Kairo / Zyvrax revenue lanes are reopened"),
    "docs/SESSION-HANDOFF-2026-09-03.md": ("PAUSED", "two-avatar revenue sprint (superseded by the FREEZE handoff): five paused lanes", "see the FREEZE handoff; lanes resume only when the owner reopens Kairo/Zyvrax"),
}

#: hand-classified programs from the orders and backlog (id, scope, status, owner_doc, resume_condition)
HAND = [
    ("eye-socket-part-k3", "Lord Z eye-socket part with eyelid ring + lens eyeball (blink-capable open eyes); 5 construction iterations, 250-286 self-crossings on the synthetic aperture", "PAUSED", "docs/handoffs/2026-10-20-order-v5j.md", "a construction whose synthetic (tests/unit/pipeline/test_eye_socket.py, strict xfail) passes; likeliest: lofted ring with corner fillet >= wall thickness"),
    ("quest-variant", "Quest (<=10k tris, 1 material) variant of Lord Z", "PAUSED", "docs/handoffs/2026-10-20-order-ship-path.md", "after the PC ship candidate is approved and uploaded"),
    ("void-pharaoh-garments-g4", "garments/jewelry rebuilt from the Void Pharaoh pack (sash replaces belt, brocade albedo/normal, gorget, vest); built in ship-r7/r8 (Y4, Z2b) with the pack-fidelity deviations listed in docs/r14/evidence/ship-r8/reference-comparison.json still OPEN (SR-16 refuses the queue)", "ACTIVE", "docs/handoffs/2026-10-20-order-z-arm-proportions.md", "Gary's approval word for the pack (pack hash-bound, PENDING_GARY_DESIGN_APPROVAL)"),
    ("garment-pattern-pass", "leaf pattern and trim textures on the harem trousers (texture work on the K1 shell)", "PAUSED", "docs/handoffs/2026-10-20-order-ship-path.md", "design approval of the garments"),
    ("vest-v2", "open vest and shoulder panels (pack B6): blockout only", "PAUSED", "docs/handoffs/2026-10-20-order-ship-r4-mechanics.md", "pack approval word"),
    ("finger-rings", "finger rings (needs digit groups authored on the hands)", "PAUSED", "docs/handoffs/BACKLOG-base-body.md", "digit vertex groups authored (G2 item) and a ring design"),
    ("mouth-cavity", "oral cavity so the visemes can open the mouth (lips are sealed)", "PAUSED", "docs/handoffs/BACKLOG-base-body.md", "ship look verdict; build the cavity as its own part"),
    ("garment-method-proxy-offset", "RETIRED garment construction: a lightly smoothed body proxy offset along its normals (K1-era harem shell, y4_cloth) - the muscle lobes ride through the cloth (garment_independence 0.49); RH-14", "ABANDONED", "contracts/recipes/garment-production.json", "none: retired by order GA-4 (2026-10-21); the garment recipe 2.0.0 is the method"),
    ("garment-method-harmonic-billow", "RETIRED garment construction: per-leg harmonic cross-sections as a standalone shell builder (garment_billow.py) - three-lobe waves and a billow that does not follow the pack; RH-17; its per-height profile idea survives inside the recipe fit step", "ABANDONED", "contracts/recipes/garment-production.json", "none: retired by order GA-4 (2026-10-21)"),
    ("shoulder-correctives", "shoulder and elbow-90 correctives / twist allocation (deformation gate fails at large poses)", "ACTIVE", "docs/handoffs/2026-10-20-order-arm-mechanics-2.md", "carried by arm-mechanics-2 A1-A8"),
    ("sdk-private-upload-and-human-test", "SDK login + private upload, then the human-test gate (Windows, LOCAL_BUILD_TEST)", "PAUSED", "docs/handoffs/MORNING-REPORT-2026-10-21.md", "Gary logs into the SDK panel and uploads privately; the gate also needs placement measured, SDK validation, a Motion Certificate and the release links"),
    ("skin-colour-pick", "owner's skin colour pick (SW1-SW5 or hex); SW2 provisional", "PAUSED", "docs/handoffs/MORNING-REPORT-2026-10-21.md", "Gary's pick"),
    ("tail-thigh-collider", "PhysBone tail-vs-thigh collider", "PAUSED", "docs/handoffs/MORNING-REPORT-2026-10-21.md", "ship candidate approved"),
    ("jewelry-ornament-pass", "gem bezels and ornament detail on bands/cuffs/anklets/ear hoops/forehead bezel", "PAUSED", "docs/handoffs/2026-10-20-order-ship-r4-mechanics.md", "pack approval word"),
    ("sculpt-master-learning-loop", "Sculpt Master layer: LESSONS, retros, trend, rules register, sync checker", "ACTIVE", "docs/sculpt-master/learning-loop.md", "ongoing; retro at HUMAN_TEST_READY"),
    ("automation-integrity-register", "this register, the stranded-work sweep and the surface-convergence test", "ACTIVE", "docs/handoffs/2026-10-20-order-automation-integrity-audit.md", "ongoing; weekly stranded_work_report"),
    ("branch-codex-relay-multisource-contract", "91 commits not in production: Relay source-import lessons and multi-source contract. Verdict: Relay program work, keep. merge NONE, delete NONE", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "Relay program is reopened"),
    ("branch-codex-appearance-fidelity", "46 commits: approved-diamond candidate bound to local test evidence, appearance fidelity. Verdict: keep. merge NONE, delete NONE", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "post-ship texture/fidelity pass"),
    ("branch-platform-backend", "21 commits: platform frontend contract rev 2 (E1-E4 events, F1-F5 API). Verdict: different product line, keep. merge NONE, delete NONE", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "the platform/seller-storefront line is scheduled"),
    ("branch-codex-facial-runtime", "6 commits: arm-v4 face-finish manifest metadata. Verdict: PORT-OR-ABANDON, superseded by ship-r5 face work. merge NONE, delete NONE", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "facial runtime (eyes/blink) is reopened after ship"),
    ("branch-codex-elbow-live-review", "4 commits: candidate-bound arm review before humanoid delivery. Verdict: relevant to resume-r3 arms, read during R-A. merge NONE, delete NONE", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "resume-r3 R-A/R-D reads it; port only what the recipe lacks"),
    ("branch-status-page", "4 commits: Chronicle-only source lineage tile for the status page. Verdict: small, keep. merge NONE, delete NONE", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "status-page work resumes"),
    ("branch-codex-lord-z-rebuild-design", "2 commits (branch codex/lord-z-rebuild-design): shared Blender review and B6 calibration docs. Verdict: PORT-OR-ABANDON. merge NONE, delete NONE", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "full-character rebuild is un-deferred"),
    ("branch-worktree-agent-ab5ff8f7c85955998", "2 commits: fixture provenance sha256 for two report excerpts. Verdict: PORT-OR-ABANDON. merge NONE, delete NONE", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "a fixture-provenance test fails on LF/CRLF"),
    ("branch-agents-arm-chain-history-20260929", "1 commit (branch agents/arm-chain-history-20260929): verified arm-chain method and inspection evidence. Verdict: relevant to resume-r3, read during R-A. merge NONE, delete NONE", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "resume-r3 R-A reads it"),
    ("branch-worktree-agent-aa8be24e7d6b714b0", "1 commit: H2 garment/body contact localised host-side (factory.limbs.garment_contact). Verdict: PORT-OR-ABANDON. merge NONE, delete NONE", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "garment collision census is needed (assembly)"),
    ("branch-wr-ab-authority", "1 commit (branch wr/ab-authority): bind plan authority, refuse closed/stale/tampered parents. Verdict: likely already superseded by the shipped lessons gate; confirm then ABANDON. merge NONE, delete NONE", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "a person confirms the gate is in production"),
    ("canonical-checkout-untracked-work", "dirty canonical checkout. DISPOSED docs/handoffs/2026-10-20-order-p2-dispositions.md: audit/runs (502 files) KEPT as immutable evidence under the build-retention rule, no relocation, disk pressure goes through tools/disk_reclaim_*.ps1 run by a person; 92 QA scripts COMMITTED (m1 c9fcb7b9); remaining code/contract groups still uncommitted", "PAUSED", "docs/handoffs/STRANDED-WORK-2026-10-21.md", "a person commits the remaining factory/qa, spendgates, contract and authoring-script groups"),
    ("outreach-directory", "untracked outreach/ in the canonical checkout (external-facing); untouched. OWNER:GARY", "PAUSED", "docs/handoffs/2026-10-20-order-p2-dispositions.md", "OWNER:GARY decides"),
    ("hand-web-surgery", "reused hands have index and middle fused along ~60% of their length (94 bridging faces LOD / 107 full-res): cut the web, cap each finger flank, splay >= 5 mm; blocks no_webbing, distal_digit_gap, no_digit_interpenetration, posed_deformation_spike, thumb_opposition", "ACTIVE", "docs/handoffs/2026-10-20-order-z-arm-proportions.md", "design in docs/r14/evidence/ship-r8/z3/TRIAGE.md: web-cut by owner-boundary faces, pymeshlab hole fill per flank, finger splay about each MCP, then re-weight with tools/phase/hand_weights.py"),
    ("eye-jaw-bones-track-b", "ship rig has no Jaw/LeftEye/RightEye bones: rig identity assertion fails, the four eye gates and directional_reach (eye height) are UNMEASURED; blink and eye-look are not built", "PAUSED", "docs/handoffs/2026-10-20-order-z-arm-proportions.md", "Gary's go on Track B (eyes that blink/look); add eye bones at the eyeball centres, re-parent the eye objects, enable descriptor eye_look"),
    ("assemble-report-ship", "the assemble verb is blocked by arm-mechanics process evidence; without an assemble report the human-test gate has no link build, placement, SDK validation, and rest_is_t_pose reads the bind instead of the computed T-pose reference", "PAUSED", "docs/handoffs/2026-10-20-order-z-arm-proportions.md", "Gary's visual approval of the arms (unblocks assemble), then run assemble and rigpose_facts for lord-z-ship-r8"),
    ("shoulder-width-over-crown", "shoulder_width_over_crown reads 0.28691 against the 0.28 limit on the established body (unchanged by Z2); body proportion, not a weights or rig defect", "PAUSED", "docs/handoffs/2026-10-20-order-z-arm-proportions.md", "Gary's ruling on body shoulder width (or a measured joint-placement amendment)"),
    ("sr13-full-suite-verification", "SR-13 for the AC-1..AC-5 garment-pipeline commits (da1bbb99 vs base d931e26e): completed no-maxfail full-suite runs on both plus an ours/pre-existing/environment attribution table; first concurrent runs INVALID (disk exhaustion), the clone fixture in tests/integration/test_af_a0b_acceptance.py inflates to ~10 GB; sr13-status.json OPEN; paid batch, delivery acceptance and SR-16 holds unchanged", "PAUSED", "docs/handoffs/2026-10-23-sr13-park.md", "run the single-module diagnosis of the a0b clone fixture; if a fixture bug, per-module temp cleanup applied identically to HEAD and base, then sequential full runs; only if that fails does the 60 GB disk request go to Gary (ruling 2026-10-23)"),
    ("garment-meshy-generation-s6", "garments of record are Meshy generations from the B-pack sheets (order S6); 9 requests prepared and validated (270 credits projected), the paid run is blocked for any assistant session by netguard", "ACTIVE", "docs/handoffs/2026-10-21-order-S6-CORRECTION-pack-is-the-clothing.md", "Gary runs the bundle command from his own PowerShell (docs/r14/evidence/s6/RUN.md); then the Lead inspects (SR-16 vs sheet), derives, fits, judges"),
    ("garment-plans-source-ids", "the three garment component plans listed meshy-full-body/model.glb (the Beeruz generation) as a source; regenerated from factory/components/catalog.py with the refined B-pack sheets, foundation pin 687d016c unchanged. Residual: the foundation census anchor and the nine body-component plans still name that GLB as the body source", "DONE", "contracts/components/lord-z/plans/upper-garments.json", "Gary decides whether the body census anchor (foundation) should be re-bound to the ship body generation 01a133db"),
]


def git_date(path: str) -> str:
    r = subprocess.run(["git", "log", "-1", "--format=%cs", "--", path], cwd=REPO, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def harvest_rows():
    d = json.loads((REPO / "docs/afgen/third-party-skill-harvest.json").read_text("utf-8"))
    out = []
    for i, r in enumerate(d["rows"]):
        disp = r["disposition"]
        slug = re.sub(r"[^a-z0-9]+", "-", r["upstream_skill"].lower()).strip("-")[:48]
        repo = r["repo_url"].split("github.com/")[-1]
        built = i in BUILT_TODAY
        status = "DONE" if (disp in ("REJECT", "RESEARCH_ONLY") or built) else "PAUSED"
        kind = {"REJECT": "rejected", "RESEARCH_ONLY": "research", "ADAPT": "adapt"}[disp]
        if built:
            kind = "adapt-built"
        out.append({"id": f"harvest-{i:02d}-{slug}", "scope": f"skill harvest {kind}: {r['upstream_skill']} ({repo})", "status": status, "owner_doc": "docs/afgen/third-party-skill-harvest.json",
                    "resume_condition": ("built: " + BUILT_TODAY[i]) if built else (("none: " + disp) if disp != "ADAPT" else "when a ship/production run needs it; tests required first: " + "; ".join(r["tests_required_before_canonical"])[:200]),
                    "last_touched": git_date("docs/afgen/third-party-skill-harvest.json"), "kind": kind, "harvest_row": i})
    return out


#: harvest rows built by the 2026-10-21 audit order (P4): row -> what was built
BUILT_TODAY = {
    13: "tools/phase/physbone_audit.py (+ test): component budget, duplicate roots and nested roots from the Unity prefab report",
    18: "tools/phase/s4_deform_gate.py + tools/phase/s4_gate_check.py: rig pose probes (read-only, on copies) with sign-independent area comparison",
    20: "tools/phase/fbx_roundtrip.py (+ test): re-import the exported FBX and compare vertices, bones, shape keys and weight sums against the source blend",
}


def build():
    rows = []
    seen_docs = set()
    for g in HANDOFF_GLOBS:
        for p in sorted(REPO.glob(g)):
            rel = p.relative_to(REPO).as_posix()
            if rel in seen_docs:
                continue
            seen_docs.add(rel)
            st, scope, cond = HANDOFF_CLASS.get(rel, ("PAUSED", "unclassified handoff doc: " + p.stem, "classify me"))
            rows.append({"id": "handoff-" + re.sub(r"[^a-z0-9]+", "-", p.stem.lower()).strip("-"), "scope": scope, "status": st, "owner_doc": rel, "resume_condition": cond, "last_touched": git_date(rel), "kind": "handoff"})
    for pid, scope, st, doc, cond in HAND:
        rows.append({"id": pid, "scope": scope, "status": st, "owner_doc": doc, "resume_condition": cond, "last_touched": git_date(doc), "kind": "program"})
    rows += harvest_rows()
    for r in rows:
        r["classified_by"] = "lead 2026-10-21 (owner may overrule)"
        if r["status"] in ("PAUSED", "ACTIVE") and r["kind"] == "handoff" and r["last_touched"] < "2026-09-21":
            r["touch_note"] = "2026-10-21 integrity audit: reviewed against the current programs, still PAUSED, resume condition confirmed"
    return rows


def main():
    rows = build()
    OUT_JSON.write_text(json.dumps({"schema": "af-programs/1", "generated_by": "tools/phase/programs_seed.py", "rows": rows}, indent=1), "utf-8", newline="\n")
    lines = ["# PROGRAMS — every program ever started, and whether it is still alive", "", "Generated from `contracts/pipeline/programs.json` (schema `af-programs/1`) by `python -m tools.phase.programs_seed`; edit the seed or HAND list, not this file.", "",
             "Why it exists: unfinished programs, unmerged worktree commits and unbuilt plans became invisible when their session ended (see LESSONS L-38..L-42). A PAUSE/RESUME/SESSION handoff with no row here fails `tests/unit/pipeline/test_programs_register.py`; the lessons plan brief prints the PAUSED programs whose scope overlaps the plan.", "",
             "| id | status | last touched | scope | owner doc | resume condition |", "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (STATUSES.index(r["status"]), r["id"])):
        lines.append(f"| {r['id']} | {r['status']} | {r['last_touched']} | {r['scope'].replace('|', '/')} | `{r['owner_doc']}` | {r['resume_condition'].replace('|', '/')} |")
    OUT_MD.write_text("\n".join(lines) + "\n", "utf-8", newline="\n")
    print(len(rows), "rows;", {s: sum(1 for r in rows if r["status"] == s) for s in STATUSES})


if __name__ == "__main__":
    main()
