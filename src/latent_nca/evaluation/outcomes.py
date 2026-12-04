"""Event times read from per-step boolean series."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def first_sustained_step(flags, patience: int) -> int | None:
    """First index that starts ``patience`` consecutive true flags, or None."""
    run = 0
    for index, value in enumerate(flags):
        run = run + 1 if value else 0
        if run >= patience:
            return index - patience + 1
    return None


@dataclass(frozen=True)
class SurvivalOutcome:
    survival_time: int
    event_observed: bool
    first_failure_step: int | None


def survival_outcome(
    in_regime: list[bool] | np.ndarray,
    patience: int,
    terminal_failure_step: int | None = None,
) -> SurvivalOutcome:
    """Time to the first sustained exit from the regime, right-censored at the last step.

    A failure is ``patience`` consecutive out-of-regime steps after step 0, or the terminal
    (numerical) failure step if that comes first.
    """
    flags = np.asarray(in_regime, dtype=bool)
    if flags.ndim != 1 or flags.size == 0:
        raise ValueError("in_regime must be a non-empty 1D sequence")
    if patience <= 0:
        raise ValueError("patience must be positive")
    if terminal_failure_step is not None and not 0 <= terminal_failure_step < flags.size:
        raise ValueError("terminal_failure_step must index in_regime")

    sustained_failure: int | None = None
    run = 0
    for index in range(1, flags.size):
        run = run + 1 if not flags[index] else 0
        if run >= patience:
            sustained_failure = index - patience + 1
            break

    observed_failures = [
        step for step in (sustained_failure, terminal_failure_step) if step is not None
    ]
    if observed_failures:
        first_failure = min(observed_failures)
        return SurvivalOutcome(first_failure, True, first_failure)
    return SurvivalOutcome(flags.size - 1, False, None)
