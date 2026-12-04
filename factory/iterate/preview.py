"""Live-preview policy for the fast loop.

A failed attempt keeps the last verified preview CURRENT (livepreview already
records only a note, never a state change). A fast diagnostic preview is
published ONLY as kind DIAGNOSTIC, mode fast_loop, label 'FAST LOOP'; livepreview
keeps DIAGNOSTIC in its own slot, so it can never displace the last verified
non-diagnostic preview. This module does not edit livepreview.
"""
from __future__ import annotations

from factory.avatar import livepreview as lp

LABEL = "FAST LOOP"


def fast_identity(*, product, lineage, candidate_path, candidate_sha256, source_path, source_sha256, stage,
                  operation_id, app_project_path, app="BLENDER", region=None, viewer_url=None) -> dict:
    return lp.identity(product=product, lineage=lineage, app=app, kind="DIAGNOSTIC", candidate_path=candidate_path,
                       candidate_sha256=candidate_sha256, source_path=source_path, source_sha256=source_sha256,
                       stage=stage, operation_id=operation_id, app_project_path=app_project_path, region=region,
                       viewer_url=viewer_url, mode="fast_loop", overlay=LABEL)


def publish_fast_preview(repo_root, **kw) -> dict:
    """Publish a DIAGNOSTIC fast-loop preview. `launcher`/`busy` pass through to livepreview.publish."""
    launcher, busy = kw.pop("launcher", None), kw.pop("busy", None)
    ident = fast_identity(**kw)
    assert ident["kind"] == "DIAGNOSTIC" and ident["mode"] == "fast_loop"
    return lp.publish(repo_root, ident, launcher=launcher, busy=busy)


def note_failed_attempt(repo_root, product, lineage, stage, error) -> None:
    """A failed attempt records WRITER_FAILED only; the prior CURRENT preview stays CURRENT."""
    key = lp.note_writer_started(repo_root, product, lineage, stage)
    lp.note_writer_failed(repo_root, product, key, error)


def verified_current(repo_root, product, app=None, lineage=None) -> list[dict]:
    """The non-diagnostic previews that are CURRENT (what a fast preview must never displace)."""
    return lp.current_previews(repo_root, product, app=app, lineage=lineage, include_diagnostic=False)
