"""AF-RC1G reference-grounding gate — ONE contact sheet.

Gary should not have to hunt through a directory. The evidence for the
four criteria only he can decide is spread across two packs and
twenty-odd files; this composites the relevant boards onto a single
sheet and labels each block with the three things a decision needs:

    REFERENCE EVIDENCE    what the machine was given
    SYSTEM INTERPRETATION what it did with it
    PASS QUESTION         the question Gary is actually answering

IT RENDERS NOTHING NEW AND BEAUTIFIES NOTHING. Every pixel below is
copied out of an already-committed board, downscaled by integer
decimation only. No contrast, no colour correction, no cropping to
flatter. The head is supposed to look wrong; that is the point of
criterion 5.

Criteria 4, 6 and 7 are mechanically PASS and are stated, not drawn —
there is nothing for an eye to add to a digest comparison.

Lead-owned: it composes other lanes' outputs and owns none of them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from factory.rc1.pngio import read_png, write_png       # noqa: E402
from factory.rc1g.landmarks import _draw_text           # noqa: E402

GATE_SHEET_VERSION = "rc1g-gate-contact-sheet-0.1.0"

GROUNDING = REPO_ROOT / "builds" / "_review" / "rc1g-reference-grounding"
EAR = REPO_ROOT / "builds" / "_review" / "rc1g-ear-evidence"
OUT_DIR = REPO_ROOT / "builds" / "_review" / "rc1g-grounding-gate"

INK = (232, 232, 232)
DIM = (150, 150, 150)
BG = (14, 14, 18)
RULE = (70, 70, 82)
ASK = (255, 196, 60)
REF = (250, 214, 60)
SYS = (90, 200, 255)

WIDTH = 3400
PAD = 26


#: criterion -> (heading, reference evidence, system interpretation,
#:               pass question, [board paths])
CRITERIA = [
    (1, "LANDMARKS ARE ON THE INTENDED ANATOMY",
     "the PRIMARY concept sheet, one crop per view, unretouched",
     "38 landmarks per view placed by the annotation lane, coloured by "
     "confidence. Sides are ANATOMICAL: the character's left is +X and "
     "appears on YOUR RIGHT in a frontal view",
     "does each marker sit on the feature its name claims, and is the "
     "left/right assignment right?",
     ["concept_landmarks_front.png", "concept_landmarks_closeup.png",
      "concept_landmarks_profile.png",
      "concept_landmarks_threequarter.png"]),
    (2, "SILHOUETTES EXCLUDE WHAT IS NOT ANATOMY",
     "the same crops, with every pixel classified",
     "subject / excluded / uncertain tinted over the crop. Gold hoops, "
     "tiara, collar, necklace, the joint and the smoke must be "
     "EXCLUDED; the eyes must be KEPT",
     "is any jewellery, the joint or the smoke being counted as head?",
     ["reference_silhouette_front.png",
      "reference_silhouette_profile.png"]),
    (3, "CAMERAS REPRODUCE THE INTENDED VIEWPOINTS",
     "the reference view beside the candidate rendered through the "
     "camera fitted to it",
     "four poses fitted to anchor landmarks only. sheet_front is the "
     "ONLY view whose yaw the evidence chooses; closeup and "
     "three-quarter sit AT_BOUND, held by the prior, and the "
     "three-quarter is RESTRICTED_DIAGNOSTIC everywhere",
     "is each camera looking from the same place as its reference "
     "view, allowing for the head being wrong?",
     ["camera_match_front.png", "camera_match_profile.png",
      "camera_match_threequarter.png"]),
    (5, "REGIONAL ERRORS BLAME THE VISIBLY WRONG PARTS",
     "reference contour (YELLOW) against the current champion through "
     "the accepted camera (CYAN)",
     "per-region landmark RMS, per view, never pooled. Worst first: "
     "EARS 0.109 / JAW 0.110 closeup / CRANIUM 0.080 / MUZZLE 0.070 / "
     "CHIN 0.015 / NOSE 0.015. Five regions have NO candidate landmark "
     "at all and read UNKNOWN, which is not a pass",
     "does the ranking match what you can see is wrong? if the map "
     "said this head was fine, the GROUNDING is broken, not the head",
     ["regional_error_map.png", "reference_vs_lb2r2_front.png",
      "reference_vs_lb2r2_profile.png",
      "silhouette_overlay_front.png", "landmark_error_front.png"]),
]

EXTRA = ("THE TWO FINDINGS WORTH READING TWICE",
         ["ear_h_over_w_per_view.png", "root_span_vs_blade_width.png"])

MECHANICAL = [
    "CRITERION 4  METRICS STABLE ON REPEATED RUNS ............ PASS",
    "   identical digests across processes; the whole pack rebuilt",
    "   byte-identically into two output roots; 23/23 agreement checks",
    "CRITERION 6  KNOWN OBVIOUS PROBLEMS STILL CAUGHT ........ PASS",
    "   a single-region defect is still attributed to its own region,",
    "   an untouched ear region reads exactly 0.0, the ears are not the",
    "   default culprit, and a mirrored candidate is caught",
    "CRITERION 7  REFERENCE AND PRIOR TARGETS NOT CONFLATED .. PASS",
    "   all 89 gate-eligible targets are REFERENCE_PIXEL and",
    "   dimensionless; no WORLD_M or DERIVED value is gate-eligible;",
    "   no three-quarter target is gate-eligible",
]


def _decimate(img: np.ndarray, target_w: int) -> np.ndarray:
    """Integer decimation only. No resampling, no smoothing — a
    downscale that invented pixels would be a beautified board."""
    if img.shape[1] <= target_w:
        return img
    step = int(np.ceil(img.shape[1] / target_w))
    return img[::step, ::step]


def _rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = np.dstack([img] * 3)
    return img[:, :, :3]


def _load(path: Path, target_w: int):
    if not path.exists():
        return None
    return _decimate(_rgb(np.asarray(read_png(path), dtype=np.uint8)),
                     target_w)


def _row_of(images, gap=PAD):
    images = [i for i in images if i is not None]
    if not images:
        return None
    height = max(i.shape[0] for i in images)
    width = sum(i.shape[1] for i in images) + gap * (len(images) - 1)
    row = np.zeros((height, width, 3), dtype=np.uint8)
    row[:, :] = BG
    x = 0
    for img in images:
        row[:img.shape[0], x:x + img.shape[1]] = img
        x += img.shape[1] + gap
    return row


def _wrap(text: str, cols: int) -> list:
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > cols:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def build_sheet(out_dir: Path = OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks: list = []

    def text_block(lines, scale=2, colour=INK, lead=4):
        height = len(lines) * (7 * scale + lead) + lead
        panel = np.zeros((height, WIDTH, 3), dtype=np.uint8)
        panel[:, :] = BG
        y = lead
        for colour_override, line in lines:
            _draw_text(panel, PAD, y, line, colour_override or colour,
                       scale)
            y += 7 * scale + lead
        return panel

    def rule():
        bar = np.zeros((3, WIDTH, 3), dtype=np.uint8)
        bar[:, :] = RULE
        return bar

    blocks.append(text_block([
        (ASK, "AF-RC1G REFERENCE-GROUNDING GATE - ONE SHEET"),
    ], scale=4))
    blocks.append(text_block([
        (DIM, "NOTHING HERE IS RETOUCHED. THE HEAD IS SUPPOSED TO LOOK "
              "WRONG - THE QUESTION IS WHETHER THE MEASUREMENT SYSTEM "
              "IS IDENTIFYING WHAT IS WRONG."),
        (DIM, "YELLOW = REFERENCE.  CYAN = CANDIDATE THROUGH THE "
              "ACCEPTED POSE CAMERA.  AMBER = HELD AT A BOUND.  "
              "HATCHED GREY = UNKNOWN, WHICH IS NOT A PASS."),
        (DIM, "FOUR DECISIONS ARE YOURS: CRITERIA 1, 2, 3 AND 5. "
              "CRITERIA 4, 6 AND 7 ARE MECHANICALLY PASS AND ARE "
              "LISTED AT THE FOOT."),
    ], scale=2))

    for number, heading, reference, system, question, boards in CRITERIA:
        blocks.append(rule())
        blocks.append(text_block(
            [(ASK, f"CRITERION {number}   {heading}")], scale=3))
        lines = []
        for label, body, colour in (
                ("REFERENCE EVIDENCE", reference, REF),
                ("SYSTEM INTERPRETATION", system, SYS),
                ("PASS QUESTION", question, ASK)):
            wrapped = _wrap(body, 150)
            lines.append((colour, f"{label}:  {wrapped[0]}"))
            for extra in wrapped[1:]:
                lines.append((colour, " " * (len(label) + 3) + extra))
        blocks.append(text_block(lines, scale=2))
        per = max(1, len(boards))
        cell = (WIDTH - PAD * (per + 1)) // per
        row = _row_of([_load(GROUNDING / b, cell) for b in boards])
        if row is not None:
            blocks.append(row)

    blocks.append(rule())
    blocks.append(text_block([(ASK, EXTRA[0])], scale=3))
    blocks.append(text_block([
        (SYS, "EAR_H_OVER_W READS ABOUT 4X ITS REFERENCE - BUT ITS "
              "DENOMINATOR IS THE EAR ROOT'S FORE-AFT CHORD, NOT THE "
              "BLADE WIDTH, AND NO KNOB MOVES IT. UNADDRESSABLE."),
        (SYS, "ITS TWO REFERENCE POINTS ARE BOTH ESTIMATED AND ONE IS "
              "PARTIAL BEHIND THE EAR HOOPS - THE MAGNIFIED CROPS ARE "
              "THERE SO YOU CAN JUDGE ROOT VERSUS EARRING."),
    ], scale=2))
    cell = (WIDTH - PAD * 3) // 2
    row = _row_of([_load(EAR / b, cell) for b in EXTRA[1]])
    if row is not None:
        blocks.append(row)

    blocks.append(rule())
    blocks.append(text_block(
        [(ASK, "ALREADY DECIDED BY MACHINE - NOTHING FOR AN EYE TO ADD")],
        scale=3))
    blocks.append(text_block(
        [(DIM if line.startswith("   ") else INK, line)
         for line in MECHANICAL], scale=2))
    blocks.append(rule())
    blocks.append(text_block([
        (DIM, "REAR_FRONT_RATIO IS VERDICT C - THE REFERENCE CANNOT "
              "RESOLVE IT. OCCIPUT IS OCCLUDED IN ALL FOUR VIEWS AND "
              "THE REARMOST PROFILE COLUMN IS THE EAR AND ITS HOOPS."),
        (DIM, "THE 25% ARCHITECTURE BOUND IS KEPT AND THAT QUESTION IS "
              "SEPARATELY YOURS. NOTHING IN THIS SHEET APPROVES A HEAD; "
              "FELINE-HEAD-2.0.0 IS AN UNAPPROVED WIP AND LB-3 IS "
              "BLOCKED."),
    ], scale=2))

    height = sum(b.shape[0] for b in blocks)
    sheet = np.zeros((height, WIDTH, 3), dtype=np.uint8)
    sheet[:, :] = BG
    y = 0
    for block in blocks:
        sheet[y:y + block.shape[0], :block.shape[1]] = block
        y += block.shape[0]

    path = out_dir / "GATE_CONTACT_SHEET.png"
    write_png(path, sheet)
    return path


if __name__ == "__main__":       # pragma: no cover
    print(build_sheet())
