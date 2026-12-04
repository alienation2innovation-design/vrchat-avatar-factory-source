"""`run_author`: the one seam later component modules are reached through.

    run_author(component_id, context, defect) -> CorrectionReceipt

The dispatcher will register `("author-component", <component>)` keys
as each component's module lands (Tasks 7-12); every one of them reaches
its author through `run_author`, which asserts the inherited transaction ITSELF --
the dispatcher's assertion is defence in depth -- then looks the
component up in `AUTHORS`, a literal mapping filled in by Tasks 7-12
as each component's module lands. A component with no author is
refused by name; nothing here defaults to a no-op or a copy.
"""
from __future__ import annotations

import time

from blender_scripts.authoring.lord_z import common

#: component_id -> callable(context, defect) -> CorrectionReceipt.
#: A LITERAL, filled one reviewed line at a time.
AUTHORS: dict = {}


def run_author(component_id: str, context: common.AuthoringContext,
               defect: common.DefectPacket | None) -> common.CorrectionReceipt:
    common.transaction_owner(f"lord_z author {component_id}")
    if context.component_id != component_id:
        raise common.JobError(
            f"context is for {context.component_id!r}, not {component_id!r}")
    if defect is not None and defect.target_component_id != component_id:
        raise common.JobError(
            f"defect {defect.defect_id} targets {defect.target_component_id!r}, "
            f"not {component_id!r}")
    author = AUTHORS.get(component_id)
    if author is None:
        raise common.JobError(
            f"no authoring module is registered for {component_id!r}; the "
            f"registered authors are {sorted(AUTHORS)}")
    started = time.time()
    receipt = author(context, defect)
    if not isinstance(receipt, common.CorrectionReceipt):
        raise common.JobError(
            f"the {component_id} author returned {type(receipt).__name__}, "
            f"not a CorrectionReceipt")
    if receipt.component_id != component_id:
        raise common.JobError(
            f"the {component_id} author receipted {receipt.component_id!r}")
    return common.CorrectionReceipt(
        receipt.component_id, receipt.candidate_path, receipt.candidate_sha256,
        receipt.members, receipt.changed, round(time.time() - started, 3))
