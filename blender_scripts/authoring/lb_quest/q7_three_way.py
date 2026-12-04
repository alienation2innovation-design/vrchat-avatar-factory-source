"""Q7 -- PC master, Quest Medium, Quest Good, through one camera.

The numbers already say `good` is reachable: 9,700 triangles, one mesh,
one material, all 15 visemes. Numbers cannot say whether he still looks
like Lord Zyvrax, and that is the only question left.

So all three are rendered from identical cameras, lighting and
resolution, and the difference in the image is the difference in the
model. Nothing here decides anything -- it produces the evidence Gary
decides from.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402

from blender_scripts.authoring.lb_quest import common  # noqa: E402
from blender_scripts.authoring.lb_quest.q5_board import (  # noqa: E402
    VIEWS,
    _compose,
    _render_set,
)
from blender_scripts.authoring.lb_quest.q6_good import (  # noqa: E402
    GOOD_OBJECT,
)


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    medium = Path(job.get("medium_blend",
                          out_dir / "q3_textures.blend"))
    good = Path(job.get("good_blend", out_dir / "q6_good.blend"))
    for path in (medium, good):
        if not path.is_file():
            raise SystemExit(f"missing input: {path}")
    common.guard_output(out_dir / "q7_three_way.png")

    columns = {
        "pc": _render_set(common.FACE_BLEND, common.MESH_ORDER,
                          out_dir, "pc3"),
        "medium": _render_set(
            medium, (common.BODY_OBJECT, common.MOUTH_OBJECT),
            out_dir, "medium3"),
        "good": _render_set(good, (GOOD_OBJECT,), out_dir, "good3"),
    }
    board = _compose(columns, out_dir / "q7_three_way.png")

    payload = {
        "stage": "q7_three_way",
        "board": board,
        "columns": {
            "pc": {"blend": str(common.FACE_BLEND),
                   "triangles": 58514, "materials": 6, "meshes": 6},
            "medium": {"blend": str(medium), "triangles": 14550,
                       "materials": 2, "meshes": 2},
            "good": {"blend": str(good), "triangles": 9700,
                     "materials": 1, "meshes": 1},
        },
        "views": VIEWS,
        "note": "identical camera, lighting and resolution for all "
                "three columns; the only difference in the image is "
                "the model",
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "q7_three_way.json", payload)
    common.announce({"stage": "q7_three_way", "ok": True,
                     "board": board["path"], "size": board["size"]})


if __name__ == "__main__":
    main()
