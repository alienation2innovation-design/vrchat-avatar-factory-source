"""The test families that dominate a full run, marked `slow` so `--fast` can leave them to its last phase.

Measured 2026-10-17 (xdist, 4 workers): `tests/unit/af/test_current_status.py` rebuilds the real status report in
every worker's setup (~130 s each, 8 min for the file); the RC1G silhouette set is the other long family. The full
serial run still runs them: `slow` only changes ORDER and selection for `--fast`, never what the proof covers.
"""
SLOW_PATHS = (
    "tests/unit/af/test_current_status.py",
    "tests/unit/rc1g/test_silhouettes.py",
    "tests/unit/generation_silhouette_score/",
)


#: Files that fail ONLY under parallel workers, and pass serially (2026-10-18, xdist 6 workers): they share an on-disk
#: resource across processes (a lease directory, a file the OS locks, argv). `--full` runs them after the parallel
#: phase, in one process. They are still part of the proof.
SERIAL_ONLY_PATHS = (
    "tests/unit/limbs/test_twist_transfer_synthetic.py",
    "tests/unit/af/test_z36_backlog_hunks.py",
    "tests/unit/supervisor/test_lord_z_blender_writer.py",
    # process-tree / pid tests: pass serially, fail in the parallel gate run of 2026-10-18
    "tests/unit/af/test_bounded_shell.py",
    "tests/unit/af/test_workers_and_mission_packet.py",
    # reaps a nested process tree on a wall-clock timeout: failed once under xdist load (2026-10-18 rev 8 gate), 3/3 green alone
    "tests/unit/af/test_broker_bounded_launch.py",
)


def is_serial_only(nodeid_or_path: str) -> bool:
    path = nodeid_or_path.replace("\\", "/").split("::", 1)[0]
    return path in SERIAL_ONLY_PATHS


def is_slow(nodeid_or_path: str) -> bool:
    path = nodeid_or_path.replace("\\", "/").split("::", 1)[0]
    return any(path == s or (s.endswith("/") and path.startswith(s)) for s in SLOW_PATHS)
