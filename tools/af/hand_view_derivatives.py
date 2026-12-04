"""Write the H1 submission derivatives under docs/, for inspection.

NO SPEND, NO NETWORK. A thin CLI over
`factory.generation.handderivative`, which is the ONE implementation --
the campaign resolves its pinned digests through that module, and a
second copy of the repair here would be two implementations that can
disagree about what is being sent.

It ran as its own implementation once, and the two agreed byte for byte
on all four panels. That agreement was worth having and is now a
recorded cross-check rather than a standing duplicate:

    the docs derivatives are built from the *.submitted.png files,
    the pack builder builds from `handreference.build_pack` output,
    and the digests match -- so the submitted bytes really are the
    pack's bytes, by two independent routes.

THE HISTORICAL FILES ARE NEVER TOUCHED. `*.submitted.png` are the exact
bytes of the rejected attempt and their digests are in the ledger.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.generation import handderivative as HD          # noqa: E402

VIEWS_DIR = REPO_ROOT / "docs" / "r14" / "evidence" / "h1-views"


def main(argv=None) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        pack = HD.build_submission_pack(pathlib.Path(tmp) / "sub")

        rows = []
        for entry in pack["views"]:
            name = str(entry["view"])
            target = VIEWS_DIR / f"{name}.submission.png"
            shutil.copyfile(pathlib.Path(tmp) / "sub" / f"{name}.png", target)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            assert digest == entry["sha256"], (
                f"{name}: the copy is not the pack's bytes")

            historical = VIEWS_DIR / f"{name}.submitted.png"
            rows.append({
                "view": name,
                "path": f"docs/r14/evidence/h1-views/{target.name}",
                "sha256": digest,
                "historical_source": (
                    f"docs/r14/evidence/h1-views/{historical.name}"),
                "historical_sha256": hashlib.sha256(
                    historical.read_bytes()).hexdigest(),
                "repair": entry["repair"],
            })

    doc = {
        "schema": "af-hand-view-derivatives/2",
        "built_by": ("factory.generation.handderivative:"
                     "build_submission_pack -- the same function the "
                     "campaign resolves its pinned digests through"),
        "what": ("submission derivatives of the four approved panels: "
                 "every transparent pixel reset to a flat plate, subject "
                 "colour carried 3px outward, and the hard binary cut "
                 "given a 1px feather."),
        "who_could_see_the_furniture": (
            "PROPER ALPHA COMPOSITING HIDES IT COMPLETELY -- src-over at "
            "a=0 contributes exactly zero, measured as 0 of "
            "240/578/840/636 ink pixels surviving a composite over "
            "white. What CAN expose it is DISCARDING OR IGNORING the "
            "alpha channel. Whether Meshy does that is UNKNOWN and "
            "untested, and the cause of the rejected hand is UNPROVEN."),
        "historical_files_unchanged": (
            "the *.submitted.png files are the exact bytes of the "
            "rejected attempt; their digests are in "
            "builds/_ledger/generation/zyvrax-hand-1/slots/hand1-a.json "
            "and this tool reads them only to record them."),
        "appearance_preserved": (
            "every opaque pixel keeps its exact RGB and stays fully "
            "opaque; the feather GROWS the silhouette and can never "
            "erode it. Verified per view in `repair`, and asserted in "
            "tests/unit/generation_reference/test_hand_view_derivatives.py"),
        "cross_check": (
            "an independent implementation building from the "
            "*.submitted.png files produced byte-identical output on all "
            "four panels, which is why those files can be trusted as the "
            "pack's own bytes. It has been collapsed into the module "
            "above rather than kept as a second implementation."),
        "in_the_prepared_attempt": ["hand_palm_front", "hand_back",
                                    "hand_three_quarter"],
        "dropped": "hand_thumb_palm",
        "views": rows,
    }
    path = VIEWS_DIR / "derivatives.json"
    path.write_text(json.dumps(doc, indent=2) + "\n",
                    encoding="utf-8", newline="\n")

    print(f"{'view':22} {'sha256':>12} {'ink b/a':>9} {'flat':>7} "
          f"{'rim':>6}  {'rgb same':>9} {'opaque':>7}")
    for r in rows:
        rep = r["repair"]
        pct = 100.0 * rep["flat_plate_px"] / max(1, rep["transparent_px"])
        print(f"{r['view']:22} {r['sha256'][:12]} "
              f"{rep['hidden_ink_before']:4d}/{rep['hidden_ink_surviving']:<4d} "
              f"{pct:6.1f}% {rep['feathered_rim_px']:6d}  "
              f"{str(rep['subject_rgb_identical']):>9} "
              f"{str(rep['subject_fully_opaque']):>7}")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
