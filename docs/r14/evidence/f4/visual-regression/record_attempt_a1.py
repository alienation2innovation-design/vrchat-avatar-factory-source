"""Record the coarse-shape review of cycle-2 attempt 1 (a1) from the ACTUAL clay contact sheets viewed by the Lead on 2026-10-24.

Run from the repo root: python docs/r14/evidence/f4/visual-regression/record_attempt_a1.py A1_DIR COARSE_DIR
A1_DIR holds trousers.prefit.npz (the bytes reviewed), COARSE_DIR the four sheets written by tools.phase.coarse_review render.
"""
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, ".")
from tools.phase import visual_review as VR   # noqa: E402

a1, coarse = Path(sys.argv[1]), Path(sys.argv[2])
sha = hashlib.sha256((a1 / "trousers.prefit.npz").read_bytes()).hexdigest()
OUT = Path("docs/handoffs/renders/cycle2/a1")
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
BASE = {"product": "lord-z", "component": "trousers", "lineage": "lord-z/trousers/f-series", "reviewer": "lead", "attempt": 4, "candidate_sha256": sha}


def review(view, verdict, notes):
    VR.record_view_review({**BASE, "view": view, "verdict": verdict, "notes": notes, "evidence_image": EV[view], "reference_image": REF[view]})


def obs(view, **kw):
    VR.record_observation({**BASE, "view": view, "evidence_image": EV[view], "reference_image": REF[view], **kw})


for v, n in (("front", "clay contact sheet [B2 | isolated | on body]: leg balloon, cuffs, taper compared with B2"), ("side", "clay sheet vs the pack's A_left: depth profile, hip transition, tail root"),
             ("back", "clay sheet [B2 back | isolated | on body]: tail opening, hip band"), ("threeq", "clay sheet vs A_threequarter: hip band, volume")):
    review(v, "DEFECTS", n + "; the legs and cuffs are accepted, the hip band is shredded")
obs("front", region="hip band z 0.85-0.92 across the front", region_class="hip-band", kind_of_defect="CRUMPLE", cause="GEOMETRY", severity="SERIOUS",
    defect="a torn, shredded horizontal band with holes through to the body across the front and sides at hip height; the surfaces above and below it are clean",
    responsible_stage="s6t_shape ease: the back/front depth target in the corridor reads the RAW generation, which still contains the cut-away drape and flaps (receipt table: back target 230 mm at z 0.87 against the shell's 125 mm), so pass 1 shifted vertices by 124.9 mm",
    next_correction="depth target from the shell's own pre-shape depth (the generation as kept after the lobe cut), not the raw generation",
    measurement={"gate": "T15_transition_defects", "max_abs_slope": 7.56, "worst_z": 0.865, "shape_pass1_max_shift_mm": 124.9})
obs("side", region="flange at the back at the tail root z 0.86-0.92 and the tear down the rear thigh", region_class="hip-band", kind_of_defect="PROTRUSION", cause="GEOMETRY", severity="SERIOUS",
    defect="a horizontal sheet sticks out of the back about 100 mm at the tail root, with a torn gash down the rear of the thigh below it; the pack's side view shows a continuous easing",
    responsible_stage="same: back depth target 230 mm vs shell 125 mm at z 0.87", next_correction="same")
obs("back", region="tail opening and the fringe over the hips", region_class="tail-opening", kind_of_defect="CRUMPLE", cause="GEOMETRY", severity="SERIOUS",
    defect="ragged fringe across the back above the legs and a long tear on the right; the tail port itself reads as a ragged hole", responsible_stage="same cause plus the inherited folded flaps",
    next_correction="same; then T16 against the source")
obs("threeq", region="hip band all round", region_class="hip-band", kind_of_defect="CRUMPLE", cause="GEOMETRY", severity="SERIOUS",
    defect="the shredded band runs all round the hip; the legs below and the waist tube above are clean", responsible_stage="same", next_correction="same")
print("recorded for", sha[:12], "rows", len(VR.read()))
