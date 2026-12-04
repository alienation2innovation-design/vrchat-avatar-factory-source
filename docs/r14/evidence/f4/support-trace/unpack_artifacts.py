"""Write a replay's in-memory artifacts (replay_and_keep.py pickle) into a SCRATCH piece directory so the diagnostic renderers (tools.phase.coarse_review) can draw the exact replayed bytes.  Never a candidate, never in the repo.
python -B unpack_artifacts.py ARTIFACTS.pkl OUT_DIR"""
import pickle
import sys
from pathlib import Path

d = Path(sys.argv[2])
d.mkdir(parents=True, exist_ok=True)
for name, data in pickle.loads(Path(sys.argv[1]).read_bytes()).items():
    (d / name).write_bytes(data)
    print(d / name, len(data))
