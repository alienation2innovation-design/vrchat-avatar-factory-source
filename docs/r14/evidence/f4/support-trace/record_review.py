"""Record the Lead's inspection of a candidate's four review sheets in the visual-review registry (tools/phase/visual_review): one view_review per view and the observations it names, each bound to the exact candidate bytes, the sheet image, its render
sidecar and the approved reference; plus the defect records (tools/phase/repair_cycle) that keep measured facts apart from hypotheses.  The verdicts come from the spec file, which the Lead writes AFTER opening the images; this script never judges.
python -B record_review.py SPEC.json"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import coarse_review as CR, repair_cycle as RC, review_binding as RB, visual_review as VR      # noqa: E402

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
rev = Path(spec["review_dir"])
for v in spec["views"]:
    sheet = RB.file_ref(rev / ("sheet_%s.png" % v["view"]))
    side = RB.file_ref(rev / ("sheet_%s.identity.json" % v["view"]))
    ref = RB.file_ref(REPO / CR.REFERENCES[v["view"]])
    common = {"product": "lord-z", "component": "trousers", "candidate_sha256": spec["candidate_sha256"], "reviewer": "lead", "view": v["view"], "evidence_image": sheet, "reference_image": ref, "render_evidence": side,
              "lineage": spec["lineage"], "attempt": spec["attempt"]}
    for o in v.get("observations", []):
        VR.record_observation({**common, **o}, repo=REPO)
    VR.record_view_review({**common, "verdict": v["verdict"], "notes": v["notes"]}, repo=REPO)
    print(v["view"], v["verdict"], len(v.get("observations", [])), flush=True)
for d in spec.get("defect_records", []):
    img = RB.file_ref(d.pop("image"))
    print(RC.defect_record({**d, "product": "lord-z", "source_sha256": spec["source_sha256"], "candidate_sha256": spec["candidate_sha256"], "evidence_image": img}, repo=REPO)["id"], flush=True)
print(json.dumps(VR.status(spec["candidate_sha256"], repo=REPO, lineage=spec["lineage"]), indent=1)[:900])
