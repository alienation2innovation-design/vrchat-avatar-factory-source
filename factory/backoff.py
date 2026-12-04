"""Retry delays — one implementation, so two callers cannot disagree.

`backoff_delay` was written for a paid HTTP generation provider and is lifted
here unchanged so the worker scheduler can use it without importing a vendor
package. Imports in this repo flow `tools/af -> factory`, never the other way,
so a shared primitive belongs on this side of that line.

Deliberately vendor-neutral, and not merely as a style point: a guard test
asserts that no module under `factory/` outside that provider's own package
names it, so the first draft of this file FAILED for saying where the function
came from. The provenance belongs in git history, not in `factory/`.

It is lifted rather than copied. This repository already carries fifteen
canonical-JSON implementations that do not all agree, and a second jitter
implementation would be the same mistake in a place where the disagreement is
invisible until an outage.

WHY A FLOOR EXISTS HERE TOO
---------------------------
Full jitter draws from ``uniform(0, ceiling)``, so it can legitimately return
something very close to **zero**. That is correct for a fast paid HTTP call
where an immediate retry is cheap and often succeeds.

It is wrong for a provider that has just answered **529 Overloaded**. Spawning
a fresh worker process microseconds after being told the service is saturated
adds load to the exact thing that is failing. `delay_with_floor` keeps the
jitter — which is what stops N clients waking together — and refuses to return
less than a stated minimum.
"""
from __future__ import annotations

import random

__all__ = ["backoff_delay", "delay_with_floor"]


def backoff_delay(attempt: int, *, base: float, cap: float,
                  rng: random.Random) -> float:
    """Exponential backoff with FULL jitter.

    ``uniform(0, min(cap, base * 2**attempt))``. The jitter is the
    point: identical clients that back off by identical amounts
    re-collide on every wave, which is how a transient rate limit
    becomes a permanent one.
    """
    ceiling = min(float(cap), float(base) * (2 ** max(0, int(attempt))))
    return rng.uniform(0.0, max(0.0, ceiling))


def delay_with_floor(attempt: int, *, base: float, cap: float,
                     floor: float, rng: random.Random,
                     retry_after: float | None = None) -> float:
    """Jittered backoff that is never shorter than ``floor``.

    The jitter is preserved so simultaneous clients still wake at different
    moments; the floor only removes the near-zero tail that would let a worker
    relaunch instantly into a provider that just said it was overloaded.

    ``retry_after`` wins outright when the provider supplied one — a stated
    wait is better evidence than any local guess, and honouring it is how a
    client stops being part of the problem.
    """
    if retry_after is not None and retry_after > 0:
        return float(retry_after)
    floor = max(0.0, float(floor))
    # The jitter is added ABOVE the floor, never clamped BY it.
    #
    # `max(floor, backoff_delay(...))` looks equivalent and is not: on the
    # first attempt the ceiling is `base * 2**0`, so when `floor >= base` every
    # draw from `uniform(0, ceiling)` loses to the floor and the delay is
    # CONSTANT. That silently deletes the jitter and re-creates the exact
    # collision this module exists to prevent — identical clients waking
    # together and turning a transient limit into a sustained one.
    #
    # The remaining headroom is measured from the floor so `cap` still means
    # "never wait longer than this".
    headroom = max(0.0, float(cap) - floor)
    if headroom == 0.0:
        return floor
    return floor + backoff_delay(attempt, base=base, cap=headroom, rng=rng)
