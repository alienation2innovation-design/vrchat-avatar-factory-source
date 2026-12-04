"""Record the coarse-shape review of cycle-2 attempt 2 (a2) from the ACTUAL clay contact sheets viewed by the Lead on 2026-10-24.

Run from the repo root: python docs/r14/evidence/f4/visual-regression/record_attempt_a2.py A2_DIR COARSE_DIR
A1_DIR holds trousers.prefit.npz (the bytes reviewed), COARSE_DIR the four sheets written by tools.phase.coarse_review render.
"""
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, ".")
from tools.phase import visual_review as VR   # noqa: E402

a2, coarse = Path(sys.argv[1]), Path(sys.argv[2])
sha = hashlib.sha256((a2 / "trousers.prefit.npz").read_bytes()).hexdigest()
OUT = Path("docs/handoffs/renders/cycle2/a2")
OUT.mkdir(parents=True, exist_ok=True)
PACK = "assets/reference/lord-z/outfit-packs/void-pharaoh-v1/"
REFS = {"front": PACK + "refined/B2_trousers.jpg", "back": PACK + "refined/B2_trousers.jpg", "side": PACK + "A_left.jpg", "threeq": PACK + "A_threequarter.jpg"}


def sha_of(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


EV = {}
for v in REFS:
    dst = OUT / ("sheet_%s.png" % v)
    shutil.copyfile(coarse / ("sheet_%s.png" % v), dst)
    EV[v] = {"path": dst.as_posix(), "sha256": sha_of(dst)}
REF = {v: {"path": p, "sha256": sha_of(p)} for v, p in REFS.items()}
BASE = {"product": "lord-z", "component": "trousers", "lineage": "lord-z/trousers/f-series", "reviewer": "lead", "attempt": 5, "candidate_sha256": sha}


def review(view, verdict, notes):
    VR.record_view_review({**BASE, "view": view, "verdict": verdict, "notes": notes, "evidence_image": EV[view], "reference_image": REF[view]})


def obs(view, **kw):
    VR.record_observation({**BASE, "view": view, "evidence_image": EV[view], "reference_image": REF[view], **kw})


for v, n in (("front", "clay contact sheet [B2 | isolated | on body]: legs, cuffs, taper, waist tube accepted; the hip band is mostly repaired, one hole and a few tears remain"),
             ("side", "clay sheet vs the pack's A_left: the rear flange at the tail root and the torn rear thigh are unchanged from a1"),
             ("back", "clay sheet [B2 back | isolated | on body]: two horizontal creases at hip height, torn right flank"), ("threeq", "clay sheet vs A_threequarter: viewed in the same pass")):
    review(v, "DEFECTS", n)
obs("side", region="flange at the back at the tail root z 0.86-0.92 and the tear down the rear thigh", region_class="hip-band", kind_of_defect="PROTRUSION", cause="GEOMETRY", severity="SERIOUS",
    defect="the horizontal sheet still sticks out of the back about 100 mm at the tail root and the rear thigh is torn: unchanged by the depth-target fix, so the depth target was not the whole cause",
    responsible_stage="upstream of the shape stage (the first shaping pass shifts 124.9 mm in a1 AND a2; the tail-port opening removes 13,834 faces in both against 57 on f4): the profile fit / hybrid window at z 0.86-0.90 and the port-zone handling (INFERRED, localised by height and by the identical numbers)",
    next_correction="escalate the method (R6): ring-family blend validity and the tail-port zone, see escalation-cycle2.md", measurement={"shape_pass1_max_shift_mm": [124.9, 124.9], "tail_port_faces_removed": [13834, 13834], "T15_max_abs_slope": 7.86})
obs("front", region="hip band z 0.85-0.92: a hole at the centre front and tears on the left hip", region_class="hip-band", kind_of_defect="CRUMPLE", cause="GEOMETRY", severity="SERIOUS",
    defect="a hole through to the body at the centre front and a few torn creases remain; far less than a1, still a visible defect", responsible_stage="same as above", next_correction="same")
obs("back", region="hip band, two horizontal creases and the torn right flank", region_class="hip-band", kind_of_defect="CRUMPLE", cause="GEOMETRY", severity="SERIOUS",
    defect="two horizontal creases across the back at hip height and a long tear down the right flank", responsible_stage="same as above", next_correction="same")
print("recorded for", sha[:12], "rows", len(VR.read()))
