"""Agreement between an NCA state and its target morphology.

Two implementations of the same definitions are provided:

* ``MorphologyEvaluator`` works on tensors on the simulation device (Experiment 1) and adds
  hidden-state distances to a reference state.
* ``regime_metrics`` and ``control_metrics`` work on float64 NumPy arrays after transfer to the
  CPU (Experiments 2 and 3).

Each experiment keeps the implementation its published results were computed with: the two agree
in definition but not bit for bit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import torch

from ._precision import cpu_float64, needs_float64_reductions

MEASUREMENT_REVISION = "cpu-float64-after-transfer-v1"

# Metrics that define the target regime, in the order used by every metric array.
REGIME_METRIC_NAMES = ("target_mse", "alpha_iou", "area_ratio")
MORPHOLOGY_METRIC_NAMES = (*REGIME_METRIC_NAMES, "target_region_mse")
# Values returned by MorphologyEvaluator.evaluate.
METRIC_NAMES = MORPHOLOGY_METRIC_NAMES + (
    "hidden_relative_l2",
    "hidden_reference_relative_l2",
    "hidden_rms_delta",
    "hidden_step_rms",
)
CONTROL_METRIC_NAMES = ("rgba_control_mse", "alpha_control_iou")


def state_to_float64(state: torch.Tensor) -> np.ndarray:
    """First state of a batch as a float64 array of shape [C, H, W]."""
    return state[0].detach().cpu().numpy().astype(np.float64)


def regime_metrics(state: np.ndarray, target: np.ndarray, alpha_threshold: float) -> np.ndarray:
    """RGBA MSE over the full grid, alpha-mask IoU and alive-area ratio against the target."""
    mask = target[3] > alpha_threshold
    alive = state[3] > alpha_threshold
    error = np.square(state[:4] - target[:4])
    return np.asarray(
        [
            error.mean(),
            (alive & mask).sum() / max(int((alive | mask).sum()), 1),
            alive.sum() / max(int(mask.sum()), 1),
        ],
        dtype=np.float64,
    )


def control_metrics(
    state: np.ndarray, control: np.ndarray | None, alpha_threshold: float
) -> np.ndarray:
    """RGBA MSE and alpha-mask IoU against the paired control at the same step.

    Two empty masks count as identical (IoU 1); a missing control gives NaN.
    """
    if control is None:
        return np.full(len(CONTROL_METRIC_NAMES), np.nan)
    current_mask, control_mask = state[3] > alpha_threshold, control[3] > alpha_threshold
    union = int((current_mask | control_mask).sum())
    return np.asarray(
        [
            np.mean((state[:4].astype(np.float64) - control[:4]) ** 2),
            (current_mask & control_mask).sum() / union if union else 1.0,
        ]
    )


@dataclass(frozen=True)
class TargetRegime:
    """Acceptance region for a mature morphology, calibrated on unperturbed development."""

    target_mse_max: float
    alpha_iou_min: float
    area_ratio_min: float
    area_ratio_max: float
    acceptance_quantile: float

    @classmethod
    def calibrate(
        cls,
        records: Mapping[str, np.ndarray],
        acceptance_quantile: float,
    ) -> TargetRegime:
        """Empirical quantiles of calibration records; these are not accuracy guarantees."""
        if not 0.5 < acceptance_quantile < 1.0:
            raise ValueError("acceptance_quantile must be in (0.5, 1)")
        for name in REGIME_METRIC_NAMES:
            if not np.asarray(records[name]).size or not np.isfinite(records[name]).all():
                raise ValueError(f"calibration contains empty or non-finite {name} measurements")
        lower_quantile = 1.0 - acceptance_quantile
        return cls(
            target_mse_max=float(np.quantile(records["target_mse"], acceptance_quantile)),
            alpha_iou_min=float(np.quantile(records["alpha_iou"], lower_quantile)),
            area_ratio_min=float(np.quantile(records["area_ratio"], lower_quantile)),
            area_ratio_max=float(np.quantile(records["area_ratio"], acceptance_quantile)),
            acceptance_quantile=acceptance_quantile,
        )

    def contains(self, metrics: Mapping[str, float]) -> bool:
        return (
            metrics["target_mse"] <= self.target_mse_max
            and metrics["alpha_iou"] >= self.alpha_iou_min
            and self.area_ratio_min <= metrics["area_ratio"] <= self.area_ratio_max
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def in_target_regime(values: np.ndarray, regime: Mapping[str, float]) -> np.ndarray:
    """Element-wise regime membership for arrays whose last axis starts with the regime metrics.

    ``regime`` holds the four thresholds of ``TargetRegime``; non-finite values are outside.
    """
    mse, iou, area = (values[..., index] for index in range(len(REGIME_METRIC_NAMES)))
    return (
        np.isfinite(mse)
        & np.isfinite(iou)
        & np.isfinite(area)
        & (mse <= regime["target_mse_max"])
        & (iou >= regime["alpha_iou_min"])
        & (area >= regime["area_ratio_min"])
        & (area <= regime["area_ratio_max"])
    )


class MorphologyEvaluator:
    """Target agreement plus hidden-state distances to the mature and the restoration reference.

    Reductions run in the state's dtype on its device and switch to CPU float64 whenever a
    float32 square or sum could overflow.
    """

    def __init__(
        self,
        target: torch.Tensor,
        alpha_threshold: float = 0.1,
        mature_state: torch.Tensor | None = None,
        hidden_reference_state: torch.Tensor | None = None,
    ) -> None:
        self.target = target[:, :4]
        self.alpha_threshold = alpha_threshold
        self.target_mask = self.target[:, 3:4] > alpha_threshold
        self.target_area = self.target_mask.sum().clamp_min(1)
        self.mature_state = mature_state
        self.mature_hidden_norm = None
        if mature_state is not None:
            self.mature_hidden_norm = mature_state[:, 4:].norm().clamp_min(1e-8)
        self.hidden_reference_state = (
            mature_state if hidden_reference_state is None else hidden_reference_state
        )
        self.hidden_reference_norm = None
        if self.hidden_reference_state is not None:
            self.hidden_reference_norm = self.hidden_reference_state[:, 4:].norm().clamp_min(1e-8)
        self._large_reference = needs_float64_reductions(
            self.target, mature_state, self.hidden_reference_state
        )
        self._double_evaluator = None

    @torch.no_grad()
    def evaluate(
        self,
        state: torch.Tensor,
        previous_state: torch.Tensor | None = None,
    ) -> dict[str, float]:
        if not bool(torch.isfinite(state).all()):
            return dict.fromkeys(METRIC_NAMES, float("nan"))
        if self._large_reference or needs_float64_reductions(state, previous_state):
            if self._double_evaluator is None:
                self._double_evaluator = MorphologyEvaluator(
                    cpu_float64(self.target),
                    self.alpha_threshold,
                    cpu_float64(self.mature_state),
                    cpu_float64(self.hidden_reference_state),
                )
            return self._double_evaluator.evaluate(cpu_float64(state), cpu_float64(previous_state))
        visible = state[:, :4]
        state_mask = visible[:, 3:4] > self.alpha_threshold
        intersection = (state_mask & self.target_mask).sum().float()
        union = (state_mask | self.target_mask).sum().float().clamp_min(1.0)
        target_region = self.target_mask.expand_as(visible)
        target_region_mse = (visible - self.target).masked_select(
            target_region
        ).square().sum() / target_region.sum().clamp_min(1)
        values = torch.stack(
            (
                (visible - self.target).square().mean(),
                intersection / union,
                state_mask.sum().float() / self.target_area,
                target_region_mse,
            )
        )
        result = {
            "target_mse": float(values[0].cpu()),
            "alpha_iou": float(values[1].cpu()),
            "area_ratio": float(values[2].cpu()),
            "target_region_mse": float(values[3].cpu()),
            "hidden_relative_l2": 0.0,
            "hidden_reference_relative_l2": 0.0,
            "hidden_rms_delta": 0.0,
            "hidden_step_rms": 0.0,
        }
        if self.mature_state is not None and self.mature_hidden_norm is not None:
            hidden_delta = state[:, 4:] - self.mature_state[:, 4:]
            result["hidden_relative_l2"] = float(
                (hidden_delta.norm() / self.mature_hidden_norm).cpu()
            )
            result["hidden_rms_delta"] = float(hidden_delta.square().mean().sqrt().cpu())
        if self.hidden_reference_state is not None and self.hidden_reference_norm is not None:
            reference_delta = state[:, 4:] - self.hidden_reference_state[:, 4:]
            result["hidden_reference_relative_l2"] = float(
                (reference_delta.norm() / self.hidden_reference_norm).cpu()
            )
        if previous_state is not None:
            step_delta = state[:, 4:] - previous_state[:, 4:]
            result["hidden_step_rms"] = float(step_delta.square().mean().sqrt().cpu())
        return result
