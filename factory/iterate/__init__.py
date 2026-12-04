"""Fast-iteration pattern: profile, cache, fast/full loop split, failure routing.

A reusable library for slow candidate-building stages (eyes, wrists, hands,
future regions). It keeps every acceptance gate and evidence requirement for the
FULL certification loop and removes the full build from small corrections.
See docs/factory/fast-iteration.md.
"""
FAST_STATUS = "FAST_LOOP_NOT_CERTIFIABLE"
FAST_MARKER = "FAST_LOOP.json"
DEV_ROOT = ("builds", "_dev")
