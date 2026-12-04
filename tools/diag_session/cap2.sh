#!/usr/bin/env bash
# usage (from the session folder): cap2.sh <shot name> <pose step> "<pose args>" <view step> "<view args>"
# Pose, view and ONE new capture as one batch through tools/diag_batch.py: the first request that is refused, fails, times out or is interrupted, a session that is no
# longer the one the batch started on, or an invalid capture ends this script with a non-zero status and nothing after it runs.  No failure is turned into a message.
# When the output is piped (| tail), the caller must run with `set -o pipefail`, or read ${PIPESTATUS[0]}: a pipe otherwise reports the LAST command's status.
set -euo pipefail
REPO="${AF_REPO:-C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration}"
exec python -B "$REPO/tools/diag_batch.py" capture --session "$(pwd)" --name "$1" --pose-step "$2" --pose-args "${3:-}" --view-step "$4" --view-args "${5:-}" --design "${DESIGN:-design_e2me_c8_full.npz}"
