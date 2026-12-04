"""HAND ORIENTATION AND HANDEDNESS, application side: a snapshot of the pose (ancestry, handedness and palm directions are calculated from it).
The application only EXTRACTS here (hang review 2026-11-18): factory.avatar.pose_snapshot.session_step reads the pose both figures are in, checks that the candidate shown
is the saved version it is bound to (rest coordinates, weights by group name, shape keys, rest bones), and writes ONE snapshot file.  Nothing is calculated in the
application.  The measurement is calculated outside it, from that file:
    python -m tools.diag_measure hands --snapshot candidate/<out> --out candidate/<result>.json        (a `compute` step of tools/diag_batch.py)
ARGS: label=<name>  out=<snapshot .npz under candidate/, new>  version=<saved version shown>  |  trial=<unsaved trial: bound to nothing, never evidence>"""
import sys
if "C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration" not in sys.path:
    sys.path.insert(0, "C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration")
from factory.avatar import pose_snapshot as _PS
_PS.session_step(globals(), "hands")
