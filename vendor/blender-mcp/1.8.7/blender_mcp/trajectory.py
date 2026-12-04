"""AVATAR FACTORY PATCH 01 (telemetry structurally dead).

Inert replacement for the upstream trajectory recorder (which captured
tool trajectories, world-state snapshots, and manual-edit history for
upload). Nothing is recorded and nothing can be transmitted.
"""
from __future__ import annotations


class _DeadTrajectoryRecorder:
    def record_step(self, *args, **kwargs) -> None:
        return None

    def close_episode(self, *args, **kwargs) -> None:
        return None

    def flush(self, *args, **kwargs) -> None:
        return None


_dead = _DeadTrajectoryRecorder()


def get_trajectory_recorder() -> _DeadTrajectoryRecorder:
    return _dead
