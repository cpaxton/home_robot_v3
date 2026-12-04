# Copyright (c) Chris Paxton 2026
# Licensed under the Apache License, Version 2.0.

"""Post-episode scoring with the task environment's native predicate."""

from collections.abc import Callable
from math import isfinite


def native_success_after_settle(
    predicate: Callable[[], bool],
    simulation_time: Callable[[], float],
    advance: Callable[[], bool],
    *,
    settle_seconds: float = 1.0,
) -> bool:
    """Require success throughout a strictly advancing simulation interval.

    The evaluator owns advancement after control has entered its terminal hold.
    The advance function returns false when the simulator can no longer step.
    """
    if not isfinite(settle_seconds) or settle_seconds <= 0:
        raise ValueError("settle_seconds must be finite and positive")
    start = previous = simulation_time()
    if not isfinite(start) or not predicate():
        return False
    while previous - start < settle_seconds - 1e-9:
        if not advance():
            return False
        now = simulation_time()
        if not isfinite(now) or now <= previous or not predicate():
            return False
        previous = now
    return True
