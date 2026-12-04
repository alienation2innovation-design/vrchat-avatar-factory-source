"""Pin one Lord Beeruz version's bytes, and NEVER mint its approval.

    python tools/lb_freeze.py --version 0.4.0-pc-face \\
        --gate GATE-LB-FACE1-VISUAL

THE DEFECT THIS FILE USED TO BE. It declared::

    parser.add_argument("--verdict", default="PASS")
    parser.add_argument("--approved-by",
                        default="Gary Barrios / human visual gate")

so running it with no verdict argument at all wrote
``visual_pass: "PASS"`` and ``approved_by: "Gary Barrios / human visual
gate"`` into ``VERSION.json`` and ``FROZEN.json``. A command default
minted a human approval, and everything downstream read Gary approving
something he was never shown.

Both options are GONE, and typing either is refused by name. Removing a
default would not have been enough: a default is a policy and an
accepted ``--verdict`` flag is a door.

THE VERDICT IS NOW LOOKED UP, NOT SUPPLIED.
``factory/visualapproval.resolve_visual_approval`` reads the one
canonical human-verdict path -- ``factory/chronicle/verdict.py``,
admitted through the one writer -- and answers whether a live,
non-superseded, VERIFIED ``APPROVE_VISUAL`` is bound to this gate and to
this candidate's exact 64-character digest.

TWO OUTCOMES, AND THE DIFFERENCE IS A FIELD:

  ``APPROVED_IMMUTABLE``  the resolver returned ``VERIFIED_APPROVAL``.
  ``CANDIDATE_FROZEN``    bytes pinned, no approval claimed. Honest and
                          useful -- a freeze is how a later stage proves
                          it did not touch the artefact -- and it
                          requires the explicit
                          ``--unapproved-candidate-freeze``, so that
                          nobody produces one by omission.

Without either an approval or that flag the run REFUSES and writes
nothing. The approval question is answered FIRST, before any byte is
pinned, so a refusal is never confused with a missing file.

The freeze is a record, not a file permission. Making the files
read-only would be defeated by the first tool that needs to copy them
and would give a false sense of protection; a hash manifest that every
downstream stage re-checks is what actually catches a change.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from blender_scripts.authoring.lb_retopo import common  # noqa: E402
from factory import visualapproval  # noqa: E402

#: The two freeze outcomes, as a first-class field and not as prose.
APPROVED_IMMUTABLE = "APPROVED_IMMUTABLE"
CANDIDATE_FROZEN = "CANDIDATE_FROZEN"

#: The lineage's canonical chronicle. The Lord Beeruz versions are the
#: same avatar's history under its current id; `chronicle/` holds
#: `lord-zyvrax` and the LB-VR1 master approval was migrated into it.
DEFAULT_AVATAR_ID = "lord-zyvrax"

#: Options a caller may not type. Argparse would already refuse them as
#: unrecognised, but "unrecognized arguments: --verdict" teaches
#: nothing, and the person typing it is about to go looking for another
#: way to say the same thing.
REFUSED_OPTIONS = ("--verdict", "--approved-by", "--visual-pass",
                   "--approved", "--pass")

OUT_DIR = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
           / "0.2.0-pc-retopo")
DELIVERABLE = "lord-beeruz-0.2.0-pc-retopo.blend"

#: Per-version file lists. A freeze pins bytes, so it has to know
#: exactly which bytes belong to the version being frozen. The rig
#: version lists only its own .blend: its textures are the frozen
#: retopology's, referenced rather than copied, and are already pinned
#: by that version's own freeze.
FROZEN_SETS = {
    "0.2.0-pc-retopo": (
        "lord-beeruz-0.2.0-pc-retopo.blend",
        "textures/beeruz_basecolor.png",
        "textures/beeruz_metallic.png",
        "textures/beeruz_roughness.png",
        "textures/beeruz_normal.png",
    ),
    "0.3.0-pc-rig": (
        "lord-beeruz-0.3.0-pc-rig.blend",
    ),
    "0.4.0-pc-face": (
        "lord-beeruz-0.4.0-pc-face.blend",
    ),
}

#: What the reviewer actually looked at, per version. Overridable with
#: ``--reviewed``; there is no generic default, because "the boards"
#: means a different set of files at every gate.
DEFAULT_REVIEWED = {
    "0.2.0-pc-retopo":
        "the FINAL, FINAL_TOPOLOGY and FINAL_DETAIL boards and the "
        "review pack listed in review/REVIEW-INDEX.md",
    "0.3.0-pc-rig":
        "the bone, weight, pose and deformation boards listed in "
        "REVIEW-INDEX.md",
    "0.4.0-pc-face":
        "the nine facial sheets under boards/ -- expressions front and "
        "three-quarter, all fifteen visemes front and profile, eyes, "
        "gaze, combinations, the mouth cutaways and the normal-flip "
        "diagnostic -- listed in REVIEW-INDEX.md",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, document) -> None:
    """Write BYTES with LF. ``Path.write_text`` emits CRLF on Windows.

    `.gitattributes` pins LF for this tree and git's index stat cache
    will report a CRLF-rewritten file clean, so the difference is
    invisible until a hash somewhere disagrees.
    """
    # GENERALISED, NOT DUPLICATED. This function had it right first --
    # write bytes, never `write_text` -- and `factory.textio` is that
    # approach lifted somewhere every generator can reach, after the
    # same trap put CRLF into a committed run log and then, once that
    # was repaired, into a generated audit JSON.
    from factory.textio import write_json_lf

    write_json_lf(path, document)


def candidate_of(version: str, out_dir: Path):
    """The bytes a verdict about this version would be bound to.

    The version's PRIMARY deliverable -- the first entry in its frozen
    set, always the ``.blend`` -- hashed here rather than accepted from
    the caller. A ``--candidate-sha256`` option would be the same door
    ``--verdict`` was: point it at a digest that happens to carry an
    approval and the freeze reads approved.
    """
    primary = FROZEN_SETS[version][0]
    path = out_dir / primary
    if not path.is_file():
        raise SystemExit(f"cannot freeze, missing: {path}")
    from factory.qa import packet_guard as _PG
    try:
        _PG.assert_not_region_only(path, what="freeze candidate")
    except _PG.RegionOnlyRefused as exc:
        raise SystemExit(f"cannot freeze: {exc}")
    return primary, sha256_file(path)


def freeze_records(*, version, gate, files, master_sha, approval,
                   frozen_at, version_doc, approves=None, reviewed=None):
    """The two documents a freeze writes, derived from ONE resolution.

    Pure: no filesystem, no clock, no chronicle. The whole point is that
    `freeze_status`, `visual_pass` and `gate.approved_by` are FUNCTIONS
    of the resolver's answer and can never again be functions of what
    somebody typed.
    """
    approved = approval["resolution"] == visualapproval.VERIFIED_APPROVAL
    status = APPROVED_IMMUTABLE if approved else CANDIDATE_FROZEN

    gate_record = {
        "name": gate,
        # No verdict is invented here. Either the chronicle holds one
        # and it is quoted, or the field says PENDING and means it.
        "verdict": approval["verdict"] if approved else "PENDING",
        "approved_by": approval["decided_by"] if approved else None,
        "approved_utc": approval["decision_utc"] if approved else None,
        "recorded_utc": frozen_at,
        # What Gary actually looked at. Hardcoding LB-PC1's board names
        # here put "the FINAL, FINAL_TOPOLOGY and FINAL_DETAIL boards"
        # into the rig's and the face's gate records too, neither of
        # which has boards by those names. A freeze record that
        # misstates what was reviewed is worse than one that says
        # nothing.
        "reviewed": reviewed or DEFAULT_REVIEWED[version],
    }

    document = dict(version_doc)
    document["freeze_status"] = status
    document["visual_pass"] = "PASS" if approved else "PENDING"
    document["approves"] = approves or (
        "the LOOK and the TOPOLOGY of the PC retopology, and nothing "
        "else. Not a rig, not weights, not a Unity or VRChat setup."
        if approved else
        "NOTHING. These bytes are pinned so a later stage can prove it "
        "did not touch them. No human has approved them.")
    document["gate"] = gate_record
    document["visual_approval"] = approval
    document["frozen"] = {
        "frozen_utc": frozen_at,
        "status": status,
        "what": (f"{version} is approved and immutable. Downstream "
                 f"milestones DERIVE from it into their own version "
                 f"directories and never write here."
                 if approved else
                 f"{version} is byte-pinned and NOT approved. Nothing "
                 f"here is a human visual PASS; the freeze exists so a "
                 f"later stage can prove it did not modify these "
                 f"bytes."),
        "files": files,
        "master_0_1_0_sha256": master_sha,
    }

    frozen = {
        "avatar_version": version,
        "freeze_status": status,
        "gate": gate_record,
        "visual_approval": approval,
        "frozen_utc": frozen_at,
        "files": files,
        "master_0_1_0": {"blend": common.MASTER_BLEND.as_posix(),
                         "sha256": master_sha},
        "how_this_is_enforced": "the next milestone's driver re-hashes "
                                "every entry before and after every stage "
                                "and fails the run on any difference.",
        "what_freeze_status_means": (
            "APPROVED_IMMUTABLE means factory/visualapproval.py resolved "
            "a live, non-superseded, VERIFIED APPROVE_VISUAL bound to "
            "this gate and this exact digest. CANDIDATE_FROZEN means the "
            "bytes are pinned and NOBODY has approved them. Reading the "
            "second as the first is the defect this tool was rewritten "
            "to remove."),
    }
    return document, frozen


def build_parser() -> argparse.ArgumentParser:
    """Every option this tool accepts.

    Separate from ``main`` so a test can assert on the ACTIONS rather
    than on ``--help`` text -- the module docstring quotes the two
    removed options as the historical defect, which is exactly where
    they belong and is not the same thing as accepting them.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--gate", default="GATE-LB-PC1-VISUAL")
    parser.add_argument("--version", default="0.2.0-pc-retopo")
    parser.add_argument("--approves", default=None)
    parser.add_argument("--reviewed", default=None)
    parser.add_argument("--avatar-id", default=DEFAULT_AVATAR_ID)
    parser.add_argument("--chronicle-root", default=str(REPO_ROOT),
                        help="repository root holding chronicle/; "
                             "overridable for tests, never to change the "
                             "answer")
    parser.add_argument("--unapproved-candidate-freeze", action="store_true",
                        help=f"pin the bytes with NO approval and record "
                             f"{CANDIDATE_FROZEN}. Explicit on purpose: "
                             f"an unapproved freeze must never be "
                             f"produced by omission.")
    return parser


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    typed = [option for option in REFUSED_OPTIONS
             if any(token == option or token.startswith(option + "=")
                    for token in argv)]
    if typed:
        print(f"refusing {', '.join(typed)}: a caller may not type Gary's "
              f"approval. The verdict is READ from canonical history by "
              f"factory/visualapproval.py, which reads the one admission "
              f"path in factory/chronicle/verdict.py. If the approval is "
              f"real, record it there; if it is not, there is nothing to "
              f"freeze as approved. To pin bytes with no approval, pass "
              f"--unapproved-candidate-freeze, which records "
              f"{CANDIDATE_FROZEN}.", file=sys.stderr)
        return 2

    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.out_dir == str(OUT_DIR) and args.version != "0.2.0-pc-retopo":
        out_dir = OUT_DIR.parent / args.version
    frozen_files = FROZEN_SETS[args.version]

    # THE APPROVAL QUESTION IS ANSWERED FIRST, before a single byte is
    # pinned. A refusal must never be confusable with a missing file.
    candidate_id, candidate_sha = candidate_of(args.version, out_dir)
    approval = visualapproval.resolve_visual_approval(
        args.chronicle_root, args.avatar_id, args.gate, candidate_id,
        candidate_sha)
    approved = approval["resolution"] == visualapproval.VERIFIED_APPROVAL

    if not approved and not args.unapproved_candidate_freeze:
        print(f"REFUSED: no verified visual approval is bound to gate "
              f"{args.gate} and candidate {candidate_id} "
              f"({candidate_sha[:16]}...). The resolver answered "
              f"{approval['resolution']} at clause "
              f"{approval['failed_clause']}: {approval['why']} "
              f"Nothing was written. To pin these bytes WITHOUT claiming "
              f"an approval, pass --unapproved-candidate-freeze.",
              file=sys.stderr)
        return 1

    if not common.MASTER_BLEND.is_file():
        raise SystemExit(
            f"the approved 0.1.0 master is not present at "
            f"{common.MASTER_BLEND}. A freeze pins bytes and cannot pin "
            f"what it cannot read. (builds/ is gitignored, so this is "
            f"the expected state in a linked worktree.)")
    master_sha = sha256_file(common.MASTER_BLEND)
    if master_sha != common.MASTER_SHA256:
        raise SystemExit(f"the approved 0.1.0 master changed: {master_sha}")

    files = {}
    for relative in frozen_files:
        path = out_dir / relative
        if not path.is_file():
            raise SystemExit(f"cannot freeze, missing: {path}")
        files[relative] = {"sha256": sha256_file(path),
                           "bytes": path.stat().st_size}

    version_path = out_dir / "VERSION.json"
    frozen_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    version, frozen = freeze_records(
        version=args.version, gate=args.gate, files=files,
        master_sha=master_sha, approval=approval, frozen_at=frozen_at,
        version_doc=json.loads(version_path.read_text(encoding="utf-8")),
        approves=args.approves, reviewed=args.reviewed)

    write_json(version_path, version)
    frozen_path = out_dir / "FROZEN.json"
    write_json(frozen_path, frozen)

    print(json.dumps({"frozen": frozen_path.as_posix(),
                      "version": version_path.as_posix(),
                      "gate": args.gate,
                      "freeze_status": frozen["freeze_status"],
                      "visual_approval": approval["resolution"],
                      "candidate_sha256": candidate_sha,
                      "files": {k: v["sha256"][:16] for k, v in files.items()},
                      "master_unchanged": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
