"""The review packet shape every Lord Z component shares. Pure.

A packet names the candidate, the defect it answered (if any), what
changed, what remains, and the boards that show it -- and it has no
field for a verdict. `packet_spec` refuses one by name, because the
only place Gary's decision is recorded is the local-console ceremony.

IT HAS NO FIELD FOR BEING SEEN, EITHER, and that refusal is newer and
narrower. An agent writing `shown_to_gary: true` is the same agent whose
compliance the field would prove; a record asserting an event is not
evidence that the event happened. What a machine may prove about a board
is that it was GENERATED -- see factory/qa/boardevidence.py. Whether
Gary looked at it is not machine-knowable here, and durable
acknowledgement, if it is ever needed, comes from a Gary-authenticated
ceremony.
"""
from __future__ import annotations

FORBIDDEN_PACKET_KEYS = ("verdict", "decision", "approved", "approval",
                         "decided_by", "decision_by", "pass", "fail",
                         "accepted", "rejected",
                         # A packet may not record that a human SAW it
                         # either. The agent writing the packet is the
                         # same agent whose compliance the field would
                         # prove, which is no evidence at all.
                         "shown_to_gary", "shown", "seen_by",
                         "acknowledged", "displayed", "viewed")


class PacketError(ValueError):
    """A packet field this module refuses."""


def packet_spec(*, schema: str, cameras, treatments, candidate_id: str,
                defect_id, changed, remains, boards, **extra) -> dict:
    bad = sorted(k for k in extra if k.lower() in FORBIDDEN_PACKET_KEYS)
    if bad:
        raise PacketError(
            f"a review packet carries no decision; refused keys {bad}. Gary's "
            f"decision is recorded only by the local-console ceremony")
    if extra:
        raise PacketError(f"unknown packet fields {sorted(extra)}")
    return {
        "schema": schema,
        "candidate_id": str(candidate_id),
        "defect_id": defect_id,
        "changed": [str(v) for v in changed],
        "remains": [str(v) for v in remains],
        "boards": list(boards),
        "cameras": list(cameras),
        "treatments": list(treatments),
        "same_camera_both_treatments": True,
    }
