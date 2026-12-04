"""NO-AVATAR-CHANGE: prove infrastructure work left the avatar alone.

THE RISK THIS EXISTS FOR. The Chronicle, the Supervisor and the writer
lease are CONTROL-PLANE changes: they alter who may run Blender and how
history is recorded. None of them has any business changing what the
avatar looks like. But they touch thirty-nine authoring modules, and the
approved head and body are the most expensive artefacts in this project
-- hand-authored, visually approved by Gary, and living in a 19 GB
gitignored tree with one copy.

So a control-plane change must PROVE it changed nothing, rather than be
assumed harmless because it was only meant to be plumbing.

    CONTROL-PLANE CHANGE   -> must certify NO_AVATAR_CHANGE
    AVATAR-AUTHORING CHANGE -> explicitly authorised; this does not apply

FAIL CLOSED. Anything unmeasured is a failure, and a failure means DO
NOT INTEGRATE. An infrastructure refactor that alters avatar content
unexpectedly is not a surprise to be reconciled later; it is a refactor
that must not land.

WHAT A GOLDEN BASELINE IS, AND WHAT IT IS NOT. It is a set of digests
over the artefacts that define the approved avatar and the contracts
that govern it, captured while the avatar is known-good. It is NOT a
claim that the avatar is beautiful, correct, or finished -- Gary is the
visual gate and this file has no opinion. It answers exactly one
question: is what we already approved still bit-for-bit what we
approved?

WHY DIGESTS AND NOT A RENDER COMPARISON. A render is derived, slow, and
depends on camera, lighting and Blender version; a digest is exact and
free. Where bytes are NOT the right test -- comparing a candidate
produced by an old writer with one produced by a converted writer, which
will never be byte-identical because a `.blend` is not byte-reproducible
-- semantic equivalence is measured instead, in
`blender_scripts/qa/semantic_equivalence.py`. Two different questions,
two different instruments.
"""
from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "af-no-avatar-change/1"
GOLDEN_SCHEMA = "af-golden-avatar/1"

PASS = "PASS"
FAIL = "FAIL"
UNMEASURED = "UNMEASURED"

CERTIFIED = "NO_AVATAR_CHANGE"
REFUSED = "AVATAR_CHANGED"

#: Where the golden record lives. Tracked, beside the Chronicle, for the
#: same reason the Chronicle moved out of `builds/`: a baseline nobody
#: can diff is a baseline nobody can trust.
GOLDEN_NAME = "golden-avatar.json"

MASTER_POINTER = Path("builds") / "_work" / "lord-beeruz" / \
    "CURRENT-PC-MASTER.json"
APPROVED_DIR = Path("agents") / "approved"

#: Contracts whose weakening would let a worse avatar pass. Digested as
#: a group: the question is "did any of these move", not "which".
PRODUCT_CONTRACT_DIRS = (
    Path("contracts") / "motion",
    Path("contracts") / "anatomy",
    Path("contracts") / "hands",
    Path("contracts") / "hand-topology",
    Path("contracts") / "reference",
    Path("contracts") / "thumb",
    Path("contracts") / "landmarks",
)


def _sha256(path) -> str:
    from factory.chronicle.proposal import sha256_file
    return sha256_file(path)


def _digest_tree(repo_root, relative) -> dict:
    """Every file under a directory, path -> sha256. Sorted, so the
    result is a stable description rather than a filesystem accident."""
    root = Path(repo_root) / relative
    if not root.is_dir():
        return {}
    return {p.relative_to(repo_root).as_posix(): _sha256(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


def capture_baseline(repo_root, avatar_id="lord-zyvrax") -> dict:
    """The golden record, taken while the avatar is known-good."""
    repo_root = Path(repo_root)
    pointer_path = repo_root / MASTER_POINTER

    pointer, master = None, None
    if pointer_path.is_file():
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        current = repo_root / (pointer.get("current") or "")
        master = {
            "path": pointer.get("current"),
            "recorded_sha256": pointer.get("current_sha256"),
            "on_disk_sha256": (_sha256(current) if current.is_file()
                               else None),
            "promoted_utc": pointer.get("promoted_utc"),
            "chain_length": len(pointer.get("chain") or []),
        }

    contracts = {}
    for relative in PRODUCT_CONTRACT_DIRS:
        contracts.update(_digest_tree(repo_root, relative))

    return {
        "schema": GOLDEN_SCHEMA,
        "avatar_id": avatar_id,
        "what": ("digests of the artefacts that define the approved "
                 "avatar and the contracts that govern it. A "
                 "control-plane change must leave every one of these "
                 "unchanged."),
        "not_a_claim_that": ("the avatar is good, finished or approved "
                             "for anything. Gary is the visual gate; "
                             "this file has no opinion about quality."),
        "master_pointer_sha256": (_sha256(pointer_path)
                                  if pointer_path.is_file() else None),
        "master": master,
        "approved_artifacts": _digest_tree(repo_root, APPROVED_DIR),
        "product_contracts": contracts,
        "product_contract_count": len(contracts),
    }


def _compare(name, before, after, why_it_matters) -> dict:
    if before is None or after is None:
        return {"condition": name, "status": UNMEASURED,
                "why": f"not captured on one side; {why_it_matters}"}
    if before == after:
        return {"condition": name, "status": PASS,
                "why": f"unchanged. {why_it_matters}"}
    return {"condition": name, "status": FAIL,
            "why": f"CHANGED. {why_it_matters}",
            "before": before, "after": after}


def _compare_tree(name, before, after, why) -> dict:
    if not before and not after:
        return {"condition": name, "status": UNMEASURED,
                "why": f"nothing captured on either side; {why}"}
    changed = sorted(p for p in set(before) | set(after)
                     if before.get(p) != after.get(p))
    if not changed:
        return {"condition": name, "status": PASS,
                "why": f"all {len(before)} unchanged. {why}"}
    return {"condition": name, "status": FAIL,
            "why": f"{len(changed)} changed. {why}",
            "changed": changed[:20]}


def certify(repo_root, baseline, avatar_id="lord-zyvrax") -> dict:
    """Did this control-plane change leave the avatar alone?"""
    now = capture_baseline(repo_root, avatar_id)

    conditions = [
        _compare("MASTER_POINTER_UNCHANGED",
                 baseline.get("master_pointer_sha256"),
                 now.get("master_pointer_sha256"),
                 "the promoted master pointer decides which build IS the "
                 "avatar; infrastructure work may never move it."),
        _compare("PROMOTED_MASTER_DIGEST_UNCHANGED",
                 (baseline.get("master") or {}).get("recorded_sha256"),
                 (now.get("master") or {}).get("recorded_sha256"),
                 "the approved source .blend's recorded digest."),
        _compare("PROMOTED_MASTER_BYTES_UNCHANGED",
                 (baseline.get("master") or {}).get("on_disk_sha256"),
                 (now.get("master") or {}).get("on_disk_sha256"),
                 "the approved source .blend's ACTUAL bytes on disk -- "
                 "a pointer that still says the right thing about a file "
                 "somebody rewrote is worse than useless."),
        _compare("NO_PROMOTION_OCCURRED",
                 (baseline.get("master") or {}).get("chain_length"),
                 (now.get("master") or {}).get("chain_length"),
                 "a new chain entry means something was promoted, which "
                 "is never a control-plane change."),
        _compare_tree("APPROVAL_ARTEFACTS_UNCHANGED",
                      baseline.get("approved_artifacts") or {},
                      now.get("approved_artifacts") or {},
                      "Gary's visual approval records. Editing one is "
                      "forging a human decision."),
        _compare_tree("PRODUCT_CONTRACTS_NOT_WEAKENED",
                      baseline.get("product_contracts") or {},
                      now.get("product_contracts") or {},
                      "the anatomy, motion, hand, thumb, landmark and "
                      "reference contracts. Loosening one lets a worse "
                      "avatar pass without anyone editing an avatar."),
    ]

    failed = [c["condition"] for c in conditions if c["status"] == FAIL]
    unmeasured = [c["condition"] for c in conditions
                  if c["status"] == UNMEASURED]
    verdict = CERTIFIED if not failed and not unmeasured else REFUSED

    return {
        "schema": SCHEMA,
        "avatar_id": avatar_id,
        "verdict": verdict,
        "failed": failed,
        "unmeasured": unmeasured,
        "conditions": conditions,
        "change_class": "CONTROL_PLANE",
        "fail_closed": (
            "UNMEASURED is a refusal. An infrastructure change that "
            "cannot prove it left the avatar alone MUST NOT be "
            "integrated -- that is the whole rule, and 'it was only "
            "plumbing' is not evidence."),
        "does_not_certify": [
            "that the avatar is good, or approved, or finished",
            "that a writer conversion preserves BEHAVIOUR -- that is "
            "semantic equivalence, measured separately in "
            "blender_scripts/qa/semantic_equivalence.py, because a "
            ".blend is not byte-reproducible and byte equality is the "
            "wrong test for it",
            "anything at all about an AVATAR-AUTHORING change, which is "
            "expected to alter avatar content and is out of scope here",
        ],
    }


def golden_path(repo_root, avatar_id="lord-zyvrax") -> Path:
    from factory.chronicle.writer import CHRONICLE_DIR
    return Path(repo_root) / CHRONICLE_DIR / avatar_id / GOLDEN_NAME


def load_baseline(repo_root, avatar_id="lord-zyvrax"):
    path = golden_path(repo_root, avatar_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_baseline(repo_root, avatar_id="lord-zyvrax") -> Path:
    path = golden_path(repo_root, avatar_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(capture_baseline(repo_root, avatar_id), indent=2,
                   sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    return path


def main(argv=None):                               # pragma: no cover
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Prove a control-plane change left the avatar alone")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--avatar", default="lord-zyvrax")
    parser.add_argument("--capture", action="store_true",
                        help="write a new golden baseline instead of "
                             "checking against one")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.capture:
        print(f"golden baseline written to "
              f"{write_baseline(args.repo_root, args.avatar)}")
        return 0

    baseline = load_baseline(args.repo_root, args.avatar)
    if baseline is None:
        print("NO GOLDEN BASELINE -- refusing. Capture one with "
              "--capture while the avatar is known-good.")
        return 1

    report = certify(args.repo_root, baseline, args.avatar)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"{report['verdict']}  ({report['avatar_id']})")
        for row in report["conditions"]:
            print(f"  {row['status']:<10} {row['condition']}")
            print(f"             {row['why']}")
    return 0 if report["verdict"] == CERTIFIED else 1


if __name__ == "__main__":                         # pragma: no cover
    raise SystemExit(main())
