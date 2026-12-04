"""Local checks for a repair candidate: the SAME measurement suite and the SAME stage-defined gate inventory the full replay uses (s6t_checks.evaluate over the candidate's exact bytes, trousers_full_replay.required_gate_values), run on a candidate
built locally from saved stages, so a correction is judged on every applicable gate (T12 included) BEFORE a full replay is spent.  A local candidate is never a replay and never a candidate file: its bytes are measured in memory and its status says
LOCAL.

    measure(V2, F, fit, base_receipt, sources, body_npz)  ->  the measurement record (rec["gates"], T5, T9, T12, clearance, T16, ...)
    gates(rec)                                              ->  ({gate: True / False / None}, [not True])   the replay's strict inventory
    local_status(rec, candidate_sha256, ...)                ->  repair_cycle.stage_status for these bytes (visual read from the registry)

The receipt of the nearest saved replay supplies the intent echo, registration and sources (the construction upstream of the changed stage is unchanged by definition of a local candidate); `fit` and the triangle count are the candidate's own.
Everything the base receipt cannot vouch for is reported by the caller; nothing is invented here."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from tools.phase import postfit_replay_acceptance as PRA
from tools.phase import repair_cycle as RC
from tools.phase import s6t_checks as CK
from tools.phase import trousers_full_replay as FR


def candidate_bytes(V2, F):
    """The production serialization of trousers.npz (s6t_run run_t): float32 V, int32 F, a zero UV."""
    buf = io.BytesIO()
    np.savez(buf, V=np.asarray(V2).astype(np.float32), F=np.asarray(F).astype(np.int32), UV=np.zeros((len(V2), 2), np.float32))
    return buf.getvalue()


def measure(V2, F, fit, base_receipt, sources, body_npz, extra_receipt=None):
    """Measure a local candidate with s6t_checks.evaluate exactly as the replay does.  `sources`: {artifact name: bytes} of the construction the candidate shares with the base replay (trousers.source.npz, the albedos, trousers.fitted_source.npz)."""
    data = candidate_bytes(V2, F)
    receipt = copy.deepcopy(base_receipt)
    receipt["fit"] = fit
    receipt["triangles"] = int(len(F))
    receipt["npz_sha256"] = hashlib.sha256(data).hexdigest()
    receipt.update(extra_receipt or {})
    derivation = json.dumps(receipt, indent=1, default=float).encode("utf-8")
    with tempfile.TemporaryDirectory() as td:
        rec = CK.evaluate(Path(td) / "absent", receipt, data, derivation_bytes=derivation, in_memory_sources=dict(sources), body_npz=str(body_npz))
    rec["local_candidate"] = {"status": "LOCAL_NOT_A_REPLAY", "npz_sha256": receipt["npz_sha256"], "triangles": int(len(F))}
    return rec


def candidate_sha(rec):
    """The exact bytes a measurement record belongs to: a local candidate's own, or a replay's measured candidate."""
    return (rec.get("local_candidate") or rec.get("candidate") or {}).get("npz_sha256")


def gates(rec):
    """The replay's strict stage inventory for a measurement record: T12 and every other required gate, True / False / None."""
    return FR.required_gate_values(rec)


def local_status(rec, candidate_sha256=None, repo=None, **kw):
    """repair_cycle.stage_status over the COMPLETE inventory (no gate may be left out), the visual review read from the registry for these exact bytes (UNVERIFIED until the Lead has recorded a review of them)."""
    strict, _bad = gates(rec)
    sha = candidate_sha256 or candidate_sha(rec)
    return RC.stage_status("local", strict, sha, inventory=PRA.REQUIRED, later_stage=PRA.LATER_STAGE, lineage=CK.VISUAL_LINEAGE, component="trousers", repo=repo, **kw)


def numbers(rec):
    """The headline numbers a repair decision compares (all read from the record, none recomputed): fidelity, cumulative displacement by zone, the T12 join, T15, push, clearance."""
    t9 = (rec.get("T9_cumulative_displacement") or {}).get("zones") or {}
    t12 = rec.get("T12_crotch_profile") or {}
    return {"T4_push_mm": (rec.get("T4_push") or {}).get("required_push_max_mm"), "T5_p95_mm": (rec.get("T5_fidelity") or {}).get("p95_mm"), "T5_max_mm": (rec.get("T5_fidelity") or {}).get("max_mm"),
            "T9_max_net_mm": {k: v.get("max_net_mm") for k, v in t9.items()}, "T12": {k: t12.get(k) for k in ("join_z_m", "join_floor_m", "below_join_floor_m", "pass") if k in t12}, "T15": (rec.get("T15_transition_defects") or {}).get("max_abs_slope"),
            "clearance_min_mm": (rec.get("clearance_map") or {}).get("min_clearance_mm"), "triangles": (rec.get("local_candidate") or {}).get("triangles")}
