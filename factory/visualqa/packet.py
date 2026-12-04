"""The packet: everything Gary is shown, and everything it refuses to claim.

`build()` assembles the plan, the boards, the region map, the legs, the
camera provenance and the reference gaps into one document, then runs
`validate()` **on its own output** before returning it. A packet that
would mislead the human reading it raises instead of being written.

THE SIX THINGS VALIDATION REFUSES

1. a declared REFERENCE GAP missing from the packet
2. a gap region reporting itself GROUNDED
3. a `MATCHED_COMPARABLE` pair whose panels are in different poses
4. a `MATCHED_COMPARABLE` pair drawn on a DIAGNOSTIC_ONLY view
5. a region of the brief's twelve with no board at all
6. any field that reads as an approval, an acceptance or a headset
   request

Six is not decoration. This package's entire product is a picture shown
to a human, and the single most valuable property it has is that it
cannot accidentally become the decision. Gary is the visual gate.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

from factory.visualqa import boards, cameraplan, gaps, legs, plan, regions
from factory.visualqa.contracts import (
    BRIEF_REGION_ORDER,
    Comparability,
    PacketError,
    VISUALQA_CONTRACT_VERSION,
    canonical_json,
    digest,
)

PACKET_VERSION = "af-visualqa-packet-0.1.0"

#: Key names that must never appear in the packet, matched EXACTLY.
#:
#: Substring matching was the first implementation and it was not
#: precise enough to survive its own data: the approved original's leg
#: id is `approved_master`, so a substring rule reported the packet's
#: own subject as a decision. That is the same lesson the provider
#: discipline audit already learned — `from factory.backoff import ...`
#: contains the text `import backoff`. Exact names, plus the top-level
#: allowlist below, is the stricter check rather than the looser one.
#: `verdict` is deliberately NOT here. Mechanical checks legitimately
#: report one — `SUBJECT_ATTACHED`, `UNMOVED`, `NO_SILENT_UPGRADE` — and
#: banning the word would only rename them. What must never appear is a
#: key asserting the AESTHETIC decision, which is Gary's alone.
FORBIDDEN_KEYS: frozenset = frozenset({
    "approved", "approval", "approve", "accepted", "acceptance",
    "sign_off", "signoff", "signed_off", "visual_approval",
    "promote", "promoted", "promotion", "human_test_ready",
    "headset_test", "ready_for_headset", "gary_approves",
})

#: The packet's top-level shape, fixed. A key that appears here and is
#: not in this set is a key nobody reviewed, and the packet is the
#: document a human makes a decision from.
ALLOWED_TOP_LEVEL: frozenset = frozenset({
    "schema", "version", "contract_version", "built_utc", "what_this_is",
    "what_this_is_not", "how_to_read_a_board", "authority",
    "camera_provenance", "region_map", "legs", "reference_gaps", "plan",
    "render_jobs", "boards", "blender", "packet_digest", "validation",
})

__all__ = ["PACKET_VERSION", "FORBIDDEN_KEYS", "ALLOWED_TOP_LEVEL",
           "build", "validate", "summary"]


def _walk_keys(node, path="") -> list[str]:
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            found.append(f"{path}/{key}")
            found.extend(_walk_keys(value, f"{path}/{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(_walk_keys(value, f"{path}/{index}"))
    return found


def validate(body: dict) -> dict:
    """Every refusal, all at once, in the house style — never first-only."""
    problems: list[str] = []

    try:
        gaps.assert_declared(body)
    except PacketError as exc:
        problems.append(str(exc))
    try:
        gaps.assert_no_silent_upgrade()
    except PacketError as exc:
        problems.append(str(exc))

    rows = body.get("plan", {}).get("rows", [])
    for row in rows:
        by_id = {p.get("leg_id"): p for p in row["panels"]}
        for pair in row["pairs"]:
            if pair["intended_comparability"] != \
                    Comparability.MATCHED_COMPARABLE.value:
                continue
            poses = set()
            for leg_id in pair["between"]:
                panel = by_id.get(leg_id)
                if panel is None:
                    problems.append(
                        f"{row['region']}/{row['pose']}: pair names "
                        f"{leg_id!r}, which is not a panel of its row")
                    continue
                if panel.get("pose_mismatch"):
                    problems.append(
                        f"{row['region']}/{row['pose']}: "
                        f"{leg_id} is MATCHED_COMPARABLE while its panel "
                        f"is in pose {panel['pose']}, not {row['pose']}")
                poses.add(panel.get("pose"))
            if len(poses) > 1:
                problems.append(
                    f"{row['region']}/{row['pose']}: a MATCHED_COMPARABLE "
                    f"pair spans poses {sorted(poses)}. Gary's ruling: "
                    "never certify or reject anatomy from a "
                    "pose-confounded comparison.")
            if row["view"] in cameraplan.DIAGNOSTIC_ONLY_VIEWS:
                problems.append(
                    f"{row['region']}/{row['pose']}: a MATCHED_COMPARABLE "
                    f"pair is drawn on {row['view']}, which is "
                    "DIAGNOSTIC ONLY — nothing may cite it.")

    covered = {row["region"] for row in rows}
    missing = [r.value for r in BRIEF_REGION_ORDER if r.value not in covered]
    if missing:
        problems.append(f"regions with no board at all: {missing}")

    offenders = sorted({
        key.rsplit("/", 1)[-1] for key in _walk_keys(body)
        if key.rsplit("/", 1)[-1].lower() in FORBIDDEN_KEYS})
    if offenders:
        problems.append(
            f"the packet carries keys that read as a decision: "
            f"{offenders}. This package produces evidence and never a "
            "verdict; Gary is the visual gate.")

    stray = sorted(set(body) - ALLOWED_TOP_LEVEL)
    if stray:
        problems.append(
            f"unreviewed top-level keys: {stray}. The packet is the "
            "document a human decides from; its shape is fixed.")

    if problems:
        raise PacketError(
            f"{len(problems)} packet problem(s):\n  - "
            + "\n  - ".join(problems))
    return {"problems": 0, "rows": len(rows),
            "regions": sorted(covered), "verdict": "PACKET_HONEST"}


def build(out_dir=None, *, repo_root=None, compose_boards: bool = True,
          poses=None, limit: int | None = None, now=None) -> dict:
    """Assemble the packet. Writes boards when `out_dir` is given."""
    plan_body = plan.build(poses=poses)
    jobs = plan.render_jobs(plan_body)

    board_index = None
    if compose_boards:
        if out_dir is None:
            raise PacketError(
                "composing boards needs an output directory. Pass "
                "compose_boards=False for a paper packet.")
        out = Path(out_dir)
        if not out.is_absolute():
            raise PacketError(f"pass an ABSOLUTE out_dir; got {out!r}")
        board_index = boards.compose_all(
            plan_body, out / "boards", repo_root=repo_root, limit=limit)

    stamp = (now or _dt.datetime.now(_dt.UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")

    body = {
        "schema": "af-visualqa-packet/1",
        "version": PACKET_VERSION,
        "contract_version": VISUALQA_CONTRACT_VERSION,
        "built_utc": stamp,
        "what_this_is": (
            "the matched visual packet for Lord Zyvrax's limbs: ORIGINAL "
            "vs REJECTED vs NEW, per region, under an identical camera, "
            "scale, pose, lighting and framing wherever that is possible "
            "— and an explicit label wherever it is not."),
        "what_this_is_not": (
            "a decision. Nothing here approves, accepts, promotes or "
            "asks for a headset test. Gary is the visual gate."),
        "how_to_read_a_board": {
            "panel_order": ["ORIGINAL", "REJECTED", "NEW", "AUTHORITY"],
            "header_colour": {
                Comparability.MATCHED_COMPARABLE.value:
                    "blue-grey — the two panels may be judged against "
                    "each other",
                Comparability.POSE_CONFOUNDED.value:
                    "amber — same anatomy, different pose. A difference "
                    "here may NOT be called anatomical drift",
                Comparability.FRAMING_INVALID.value:
                    "dark red — the camera was matched and the subject "
                    "is not where it looks",
                Comparability.NOT_COMPARABLE.value:
                    "slate — different media, or nothing to compare",
            },
            "why_no_green": (
                "this package issues no verdicts, and a green header "
                "would read as approval."),
            "the_original_is_always_amber": (
                "it is unrigged, records armatures: 0, and the limb "
                "authority contract refuses to pose it. It appears in "
                "every board in its own pose — 44.433 deg (L) / 44.192 "
                "deg (R) of abduction, elbow flexed 15.397 / 14.582 deg "
                "— because the alternative is dropping the approved "
                "character out of every board Gary is asked to judge."),
        },
        "authority": {
            "ruling": "docs/r14/ZYVRAX-AUTHORITY-HIERARCHY.md",
            "for_muscular_arm_volume": "CONCEPT SHEET > 3D MASTER",
            # THE SAME PACKET MUST NOT STATE ONE ORDERING WHILE A
            # LINEAGE RUNS UNDER THE OTHER. Gary narrowed this on
            # 2026-09-09 for the arm reconstruction only; a packet
            # that carried the 2026-09-03 sentence alone would tell a
            # reviewer the arms are being judged against the sheet
            # while they are in fact being built to the master.
            "for_muscular_arm_volume_narrowed_2026_09_09":
                "AF-R15 ARM LINEAGE ONLY: 3D MASTER > CONCEPT SHEET. "
                "docs/r14/ZYVRAX-RULING-ARM-RECONSTRUCTION-AUTHORITY.md; "
                "chronicle ruling:arm-reconstruction-master-is-authority "
                "seq 442. Every other region and character keeps the "
                "2026-09-03 ordering, and midpointing stays forbidden.",
            "feature_specific_not_file_specific": (
                "docs/r14/ZYVRAX-RULING-Z2R.md section 5. One approved "
                "source does not automatically govern every feature, and "
                "measurements never replace the artwork."),
            "authority_panel": legs.authority_panel(),
        },
        "camera_provenance": {
            "committed_plan": str(cameraplan.PLAN_PATH.relative_to(
                cameraplan.REPO_ROOT)),
            "plan_digest": cameraplan.plan()["plan_digest"],
            "subject_attachment": cameraplan.assert_subject_attached(),
            "live_manifest_check": cameraplan.verify_against_live(),
        },
        "region_map": regions.region_map(),
        "legs": legs.legs_block(),
        "reference_gaps": gaps.gaps_block(),
        "plan": plan_body,
        "render_jobs": jobs,
        "boards": board_index,
        "blender": (
            "NOT RUN. Z3 holds the capacity-1 lease and is the only "
            "canonical geometry author for this wave. Every REJECTED and "
            "NEW panel is a placeholder until the lease is released; the "
            "board structure, the cameras and the labels are already "
            "fixed, so filling them in changes pixels and not "
            "conclusions."),
    }
    body["packet_digest"] = digest(
        {k: v for k, v in body.items() if k != "packet_digest"})
    body["validation"] = validate(body)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "packet.json").write_text(canonical_json(body) + "\n",
                                         encoding="utf-8", newline="\n")
        (out / "render-jobs.json").write_text(canonical_json(jobs) + "\n",
                                              encoding="utf-8", newline="\n")
    return body


def summary(body: dict) -> dict:
    counts = body["plan"]["counts"]
    return {
        "packet_digest": body["packet_digest"],
        "plan_digest": body["plan"]["plan_digest"],
        "rows": counts["rows"],
        "panels": counts["panels"],
        "pairs": counts["pairs"],
        "certifiable_pairs": counts["certifiable_pairs"],
        "pose_confounded_pairs": counts["pose_confounded_pairs"],
        "regions": len(body["plan"]["regions"]),
        "poses": len(body["plan"]["poses"]),
        "declared_gaps": body["reference_gaps"]["gap_count"],
        "flagged_regions": body["reference_gaps"]["flagged_regions"],
        "render_jobs": body["render_jobs"]["job_count"],
        "boards": (body["boards"] or {}).get("board_count"),
        "validation": body["validation"]["verdict"],
    }
