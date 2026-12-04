#!/usr/bin/env bash
# usage (from the session folder): cap.sh <shot name> "<pose args>" "<view args>"     (pose step p01_pose, view step v01_view)
# The same strict batch as cap2.sh: any failure, refusal, timeout, interruption, lost session or invalid capture ends this script with a non-zero status.
set -euo pipefail
REPO="${AF_REPO:-C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration}"
exec python -B "$REPO/tools/diag_batch.py" capture --session "$(pwd)" --name "$1" --pose-step p01_pose --pose-args "${2:-}" --view-step v01_view --view-args "${3:-}" --design "${DESIGN:-design_b2me_c5_full.npz}"
