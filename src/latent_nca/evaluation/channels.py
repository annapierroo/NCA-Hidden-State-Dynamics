"""Per-channel distances of the visible and hidden channels to a reference state."""

from __future__ import annotations

import torch

from ._precision import cpu_float64, needs_float64_reductions

CHANNEL_METRIC_NAMES = (
    "relative_l2",
    "rms_delta",
    "step_rms",
)
HIDDEN_CHANNEL_METRIC_NAMES = CHANNEL_METRIC_NAMES
VISIBLE_CHANNEL_METRIC_NAMES = CHANNEL_METRIC_NAMES


def _per_channel_metrics(
    current: torch.Tensor,
    mature: torch.Tensor,
    previous: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    if needs_float64_reductions(current, mature, previous):
        current, mature, previous = cpu_float64(current), cpu_float64(mature), cpu_float64(previous)
    delta = current - mature
    delta_norm = delta.flatten(start_dim=2).norm(dim=2)
    reference_norm = mature.flatten(start_dim=2).norm(dim=2).clamp_min(1e-8)
    rms_delta = delta.square().mean(dim=(0, 2, 3)).sqrt()
    step_rms = torch.zeros_like(rms_delta)
    if previous is not None:
        step_delta = current - previous
        step_rms = step_delta.square().mean(dim=(0, 2, 3)).sqrt()
    return {
        "relative_l2": (delta_norm / reference_norm).mean(dim=0),
        "rms_delta": rms_delta,
        "step_rms": step_rms,
    }


@torch.no_grad()
def hidden_channel_metrics(
    state: torch.Tensor,
    mature_state: torch.Tensor,
    previous_state: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Measure each hidden channel against H* and against the preceding state."""
    previous = None if previous_state is None else previous_state[:, 4:]
    return _per_channel_metrics(state[:, 4:], mature_state[:, 4:], previous)


@torch.no_grad()
def visible_channel_metrics(
    state: torch.Tensor,
    mature_state: torch.Tensor,
    previous_state: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Measure R, G, B, and alpha against H* and against the preceding state."""
    previous = None if previous_state is None else previous_state[:, :4]
    return _per_channel_metrics(state[:, :4], mature_state[:, :4], previous)
