"""The checkpoint child must reuse the launcher transaction and fail unowned.

Regression reproduced on the real Blender launcher: the old child raised
LeaseError / exit 17 while its own parent held the capacity-one lock.
"""
import os
import subprocess
import sys

from factory.supervisor.lease import WriterLease, transaction_env, TRANSACTION_ENV


def _child(env):
    return subprocess.run(
        [sys.executable, "-c",
         "from blender_scripts.qa.interactive_checkpoint import CheckpointWriter; "
         "w=CheckpointWriter(); w.__enter__(); w.__exit__(None,None,None); print('CHILD_OK')"],
        env=env, capture_output=True, text=True, timeout=30)


def test_checkpoint_child_does_not_reacquire_its_parent_lock(tmp_path):
    with WriterLease(tmp_path, holder="checkpoint-test") as parent:
        child = _child(transaction_env())
        assert child.returncode == 0, child.stdout + child.stderr
        assert "CHILD_OK" in child.stdout
        assert parent.held


def test_checkpoint_child_refuses_without_a_parent_transaction():
    env = dict(os.environ)
    env.pop(TRANSACTION_ENV, None)
    child = _child(env)
    assert child.returncode != 0
    assert "not launched inside a transaction" in child.stderr
