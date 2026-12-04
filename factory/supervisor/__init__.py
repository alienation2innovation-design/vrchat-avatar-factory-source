"""The Supervisor: continuous fan-out, and the resources it must respect.

Generalised from what already existed -- `agents/dag/af-r14.json`'s
`resource_classes` and `idle_reasons`, `tools/af/frontier.py`'s READY
frontier, and `tools/af/schedule.py`'s probe/reconcile/collect/refill
loop. This package adds only what those could not do: enforcement.

`lease.py` is the first piece, because it is the one blocking unattended
Blender autonomy. The DAG has always declared `blender` capacity 1;
nothing enforced it.
"""
