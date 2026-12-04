"""AF-RC1G — the visual proof a geometry lane owes for its challenger.

Every correction lane that BUILDS a challenger must leave behind an
image of it. Wave G's briefs asked for renders in prose and the
manifests did not require them, so a lane could produce a corrected head
and finish green having shown nobody anything. This closes that: the
board paths are in `required_outputs`, so the broker refuses a finish
without them.

WHAT IT PRODUCES, per accepted pose camera:

    REFERENCE  |  CURRENT CHAMPION  |  NEW CHALLENGER

three panels side by side, same camera, same scale, same crop. The point
is that the altered mesh is VISIBLE next to the one it replaces.

NOTHING HERE IS BEAUTIFIED. The renders are the same Workbench recipe
Wave C and Wave F used and are checked the same way: transparent film,
an RGBA read, and the alpha compared against the analytic projection the
metric scored. A render that does not reproduce its own measurement is
reported, not quietly shown. No materials, no lighting design, no
retouching.

WHY THE MESH COMES FROM A SUBPROCESS. `feline_anatomy.REGION_DIR`
resolves at module import, so a challenger region set can only be built
by a process started with `AF_RC1_FELINE_REGION_DIR` already pointing at
it. That is the same constraint every sensitivity sweep in this
milestone has worked under, and it is why the champion and the
challenger are rendered by two separate runs rather than in one.

This module is LEAD-OWNED and shared. A lane calls it; a lane does not
copy it. Three lanes each writing their own renderer would produce three
incomparable pictures, which is the opposite of the point.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts"),
           str(REPO_ROOT / "blender_scripts" / "authoring")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from factory.rc1 import pngio                          # noqa: E402
from factory.rc1.contracts import file_digest          # noqa: E402
from factory.rc1g.contracts import ViewId              # noqa: E402
from factory.rc1g.landmarks import _draw_text          # noqa: E402

CHALLENGER_RENDER_VERSION = "rc1g-challenger-render-0.1.0"

VIEW_ORDER = (ViewId.SHEET_FRONT, ViewId.SHEET_CLOSEUP,
              ViewId.SHEET_PROFILE, ViewId.SHEET_THREE_QUARTER)

#: The one view whose authority is RESTRICTED. Its board carries the
#: strip, exactly as every other pack in this milestone does.
RESTRICTED = ViewId.SHEET_THREE_QUARTER

_BG = (14, 14, 18)
_INK = (232, 232, 232)
_DIM = (150, 150, 150)
_AMBER = (255, 196, 60)
_RULE = (70, 70, 82)
PAD = 18


def _render_head(out_dir: Path, region_set: Path | None,
                 label: str) -> dict:
    """Render one head through every accepted camera, in its own
    process so `AF_RC1_FELINE_REGION_DIR` can take effect at import.

    `region_set=None` renders the CANONICAL champion.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if region_set is not None:
        env["AF_RC1_FELINE_REGION_DIR"] = str(Path(region_set).resolve())
    else:
        env.pop("AF_RC1_FELINE_REGION_DIR", None)

    script = REPO_ROOT / "blender_scripts" / "authoring" / \
        "rc1g_challenger_render.py"
    from factory.rc1g import views as V
    blender = V.REPO_ROOT  # noqa: F841  (kept for path parity)
    import tomllib
    cfg = tomllib.loads(
        (REPO_ROOT / "config" / "factory.toml").read_text(encoding="utf-8"))
    exe = cfg["blender"]["exe"]

    proc = subprocess.run(
        [exe, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
         "--", "--render-only", "--out", str(out_dir), "--label", label],
        env=env, capture_output=True, text=True, timeout=1800)
    meta_path = out_dir / "render_meta.json"
    if proc.returncode or not meta_path.exists():
        raise ChallengerRenderError(
            f"{label} render failed (rc={proc.returncode}). "
            f"stderr tail: {proc.stderr[-800:]}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


class ChallengerRenderError(RuntimeError):
    """A challenger render could not be produced or did not verify."""


def _panel(image: np.ndarray, title: str, subtitle: str,
           colour=_INK) -> np.ndarray:
    """One labelled column. The label is drawn ABOVE the picture so it
    never covers the geometry being judged."""
    if image.ndim == 2:
        image = np.dstack([image] * 3)
    image = image[:, :, :3]
    head = 2 * (7 * 2 + 6) + 8
    panel = np.zeros((image.shape[0] + head, image.shape[1], 3),
                     dtype=np.uint8)
    panel[:, :] = _BG
    _draw_text(panel, 4, 4, title, colour, 2)
    _draw_text(panel, 4, 4 + 7 * 2 + 6, subtitle, _DIM, 2)
    panel[head:, :] = image
    return panel


def _row(panels: list, gap: int = PAD) -> np.ndarray:
    height = max(p.shape[0] for p in panels)
    width = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    row = np.zeros((height, width, 3), dtype=np.uint8)
    row[:, :] = _BG
    x = 0
    for p in panels:
        row[:p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    return row


def build_boards(out: Path, champion_meta: dict, challenger_meta: dict,
                 *, lane: str, target: str, applied_fraction: float,
                 champion_hash: str, challenger_hash: str) -> dict:
    """One board per view: REFERENCE | CHAMPION | CHALLENGER."""
    import rc1g_render_review as wavec

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = {}

    for view in VIEW_ORDER:
        reference = wavec._crop_u8(view)
        champ = pngio.read_png(
            out.parent / champion_meta["renders"][view.value]["path"]
            if not Path(champion_meta["renders"][view.value]["path"]
                        ).is_absolute()
            else champion_meta["renders"][view.value]["path"])
        chal = pngio.read_png(
            out.parent / challenger_meta["renders"][view.value]["path"]
            if not Path(challenger_meta["renders"][view.value]["path"]
                        ).is_absolute()
            else challenger_meta["renders"][view.value]["path"])

        restricted = view is RESTRICTED
        panels = [
            _panel(np.asarray(reference, dtype=np.uint8),
                   "REFERENCE", "the concept sheet, uncropped colour"),
            _panel(np.asarray(champ, dtype=np.uint8)[:, :, :3],
                   "CURRENT CHAMPION", f"{champion_hash[:12]}"),
            _panel(np.asarray(chal, dtype=np.uint8)[:, :, :3],
                   "NEW CHALLENGER",
                   f"{challenger_hash[:12]}  f={applied_fraction:+.4f}",
                   _AMBER if restricted else _INK),
        ]
        body = _row(panels)

        head_lines = [
            (_AMBER if restricted else _INK,
             f"{lane.upper()}  {view.value.upper()}"),
            (_DIM, f"TARGET {target}   APPLIED FRACTION "
                   f"{applied_fraction:+.6f}"),
        ]
        if restricted:
            head_lines.append(
                (_AMBER, "RESTRICTED_DIAGNOSTIC - REPORTED, NEVER "
                         "AUTHORITATIVE. NOT A BASIS FOR JUDGING "
                         "CONVERGENCE."))
        head_lines.append(
            (_DIM, "NOTHING RETOUCHED. SILHOUETTE TRIANGLES ONLY; THE "
                   "FLAT CUT AT THE FOOT IS THE METRIC'S FLOOR, NOT A "
                   "MODELLING DECISION."))
        head_lines.append(
            (_DIM, "NO APPROVAL IS RECORDED HERE. A CHALLENGER IS A "
                   "CANDIDATE."))

        header_h = len(head_lines) * (7 * 2 + 6) + 10
        board = np.zeros((header_h + 3 + body.shape[0], body.shape[1], 3),
                         dtype=np.uint8)
        board[:, :] = _BG
        y = 5
        for colour, line in head_lines:
            _draw_text(board, PAD, y, line, colour, 2)
            y += 7 * 2 + 6
        board[header_h:header_h + 3, :] = _RULE
        board[header_h + 3:, :body.shape[1]] = body

        path = out / f"compare_{view.value}.png"
        pngio.write_png(path, board)
        written[view.value] = {
            "path": str(path.relative_to(out.parent.parent)
                        ).replace("\\", "/"),
            "digest": file_digest(path),
            "authority": ("RESTRICTED_DIAGNOSTIC" if restricted
                          else "PRIMARY_OR_SUPPORTING"),
        }

    manifest = {
        "challenger_render_version": CHALLENGER_RENDER_VERSION,
        "lane": lane,
        "target": target,
        "applied_fraction": applied_fraction,
        "champion_geometry_hash": champion_hash,
        "challenger_geometry_hash": challenger_hash,
        "camera_source": "factory/rc1g/data/pose_cameras.json (ACCEPTED)",
        "rejected_cameras_used": False,
        "boards": written,
        "champion_render_meta": champion_meta,
        "challenger_render_meta": challenger_meta,
        "beautified": False,
        "approves": "NOTHING. A challenger is a candidate; Gary is the "
                    "visual gate and LB-3 stays BLOCKED.",
    }
    (out / "render_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def render_challenger(out: Path, challenger_region_set: Path, *,
                      lane: str, target: str, applied_fraction: float,
                      champion_hash: str, challenger_hash: str) -> dict:
    """The whole job, in one call. This is what a lane invokes.

    Renders the champion and the challenger through the ACCEPTED pose
    cameras and writes one REFERENCE | CHAMPION | CHALLENGER board per
    view into `out`.
    """
    out = Path(out)
    champion = _render_head(out / "renders_champion", None, "champion")
    challenger = _render_head(out / "renders_challenger",
                              Path(challenger_region_set), "challenger")
    return build_boards(out, champion, challenger, lane=lane,
                        target=target,
                        applied_fraction=applied_fraction,
                        champion_hash=champion_hash,
                        challenger_hash=challenger_hash)


def _render_only(out: Path, label: str) -> dict:   # pragma: no cover
    """Inside Blender. Reuses Wave F's proven recipe verbatim."""
    import rc1g_ear_evidence as wavef
    meta = wavef.render_stage(out.parent)
    src = out.parent / "renders"
    out.mkdir(parents=True, exist_ok=True)
    renders = {}
    for view, record in meta["renders"].items():
        old = out.parent / record["path"]
        new = out / f"{label}_{view}.png"
        new.write_bytes(old.read_bytes())
        renders[view] = {**record,
                         "path": str(new.relative_to(out.parent)
                                     ).replace("\\", "/"),
                         "digest": file_digest(new)}
    meta = {**meta, "renders": renders, "label": label}
    (out / "render_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


if __name__ == "__main__":       # pragma: no cover
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--render-only" in argv:
        out = Path(argv[argv.index("--out") + 1])
        label = argv[argv.index("--label") + 1]
        _render_only(out, label)
