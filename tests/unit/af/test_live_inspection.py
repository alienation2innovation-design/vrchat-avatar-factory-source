"""Live inspection of SAVED defective z3c renders by the real headless worker (opt-in: AF_LIVE_INSPECTION=1; costs model usage).
The images are the review-packet composites (top = previous candidate, bottom = z3c).  The worker must examine the exact files and open defects for visible problems."""
import json
import os
from pathlib import Path

import pytest

from tools.af import inspect_worker as IW

REPO = Path(__file__).resolve().parents[3]
PACKET = REPO / "builds" / "_avatar" / "lord-z-ship-z3c" / "review-packet"
Z3C = "29d9af8bf47c00977468610cd3da14c53a73e6dfd10653a5d0c06b7e872c117b"

pytestmark = pytest.mark.skipif(os.environ.get("AF_LIVE_INSPECTION") != "1" or not PACKET.is_dir(), reason="opt-in live model inspection of saved renders")


@pytest.mark.parametrize("view,fname", [("lids", "lids_z2y_top_z3c_bottom_unity.png"), ("mouth", "mouth_z2y_top_z3c_bottom_unity.png")])
def test_the_real_worker_inspects_saved_z3c_renders(tmp_path, view, fname):
    img = PACKET / fname
    run = IW.write_capture_run(tmp_path, tmp_path / "run.json", Z3C, [img], "saved review-packet composite")
    res = IW.inspect(tmp_path, "lord-z", "lord-z-ship", Z3C, "%s|appearance" % view, run["path"], {view: img},
                     criterion="The image has two rows: TOP is the previous candidate, BOTTOM is the current candidate. Judge the BOTTOM row only for visible artefacts (lid edge, speckle, mouth interior, teeth/tongue).",
                     out_dir=tmp_path / "insp")
    assert res["valid"], res["problems"]
    doc = json.loads(Path(res["document_path"]).read_text(encoding="utf-8"))
    (Path(os.environ.get("TEMP", ".")) / ("live_inspection_%s.json" % view)).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    # Gary's c971 audit and the saved renders show visible artefacts in both views: an inspection that finds none, or that does not open a defect, has not looked.
    assert doc["views"][0]["verdict"] == "DEFECT" and res["defects"] and not res["covered"]
