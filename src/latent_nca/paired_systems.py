"""Persistent NCA and Growing NCA with mature hidden-state restoration, run under one protocol.

Both systems share the target, the calibrated target regime and the evaluation seeds, so every
replicate can be compared across systems. The Growing system pulls its hidden channels towards
the replicate's own mature state after each update.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .artifacts import file_sha256, save_json
from .data.device import get_device, seed_everything
from .data.images import load_distill_target
from .evaluation import (
    REGIME_METRIC_NAMES,
    TargetRegime,
    in_target_regime,
    regime_metrics,
    state_to_float64,
)
from .models import GrowingNCA
from .training.growing import TrainingConfig, train_growing, train_persistent

SYSTEMS = ("persistent", "growing_restore")
# Offset of the calibration seeds from the evaluation seed, so the two never overlap.
CALIBRATION_SEED_OFFSET = 100_000


@dataclass(frozen=True)
class PairedRunSettings:
    """Settings of a paired run; steps count from target attainment.

    Experiment 3 uses the model, development and calibration fields; the perturbation, PCA and
    erasure fields apply to Experiment 2.
    """

    perturb_step: int = 500
    horizon: int = 10_000
    reference_start: int = 250
    mature_start: int = 64
    mature_stop: int = 96
    development_limit: int = 256
    attainment_patience: int = 5
    recovery_patience: int = 20
    calibration_replicates: int = 32
    acceptance_quantile: float = 0.95
    channels: int = 16
    hidden_size: int = 128
    target_size: int = 40
    padding: int = 16
    fire_rate: float = 0.5
    beta: float = 0.1
    alpha_threshold: float = 0.1
    pca_components: int = 12
    seed: int = 50_000
    snapshot_replicates: int = 3
    erase_fraction: float | None = None

    def validate(self) -> None:
        if not 0 <= self.reference_start < self.perturb_step < self.horizon:
            raise ValueError("Require 0 <= reference_start < perturb_step < horizon")
        if self.perturb_step - self.reference_start < 20:
            raise ValueError("The pre-pulse reference must contain at least 20 states")
        if not 0 <= self.mature_start <= self.mature_stop <= self.development_limit:
            raise ValueError("Invalid calibration/development interval")
        if min(self.calibration_replicates, self.attainment_patience, self.recovery_patience) < 1:
            raise ValueError("Replicate counts and patience must be positive")
        if not 0.5 < self.acceptance_quantile < 1 or not 0 < self.fire_rate <= 1:
            raise ValueError("Invalid acceptance quantile or update probability")
        if not 0 < self.beta < 1 or self.pca_components < 3:
            raise ValueError("Require 0 < beta < 1 and at least three PCA components")
        if self.channels != 16 or self.snapshot_replicates < 0:
            raise ValueError("This protocol uses 16 channels and nonnegative snapshot counts")
        if self.erase_fraction is not None and not 0 < self.erase_fraction < 1:
            raise ValueError("erase-fraction must lie between 0 and 1")


def checkpoint_path(root: Path, morphology: str, system: str, tag: str) -> Path:
    """``<root>/<growing|persistent>/<morphology>[/<tag>]/model.pt``."""
    variant = "growing" if system == "growing_restore" else "persistent"
    folder = root / variant / morphology
    return (folder / tag if tag != "default" else folder) / "model.pt"


def restored_update(
    model, state: torch.Tensor, reference: torch.Tensor, system: str, settings: PairedRunSettings
) -> torch.Tensor:
    """Advance one step; the Growing system then pulls hidden channels towards ``reference``."""
    result = model(state, update_probability=settings.fire_rate)
    if system == "growing_restore":
        result[:, 4:] = torch.lerp(result[:, 4:], reference[:, 4:], settings.beta)
    return result


@torch.no_grad()
def calibrate_target_regime(
    models: dict, target: torch.Tensor, settings: PairedRunSettings
) -> tuple[dict, np.ndarray]:
    """Target regime shared by both systems of one morphology and checkpoint tag.

    Each system contributes the same number of independent development rollouts, measured at
    every step of the maturity window. Returns the regime and the records, shaped
    [system, replicate, step, metric].
    """
    records = []
    target_array = state_to_float64(target)
    for system_index, system in enumerate(SYSTEMS):
        model_records = []
        model = models[system]
        for replicate in range(settings.calibration_replicates):
            seed_everything(settings.seed + CALIBRATION_SEED_OFFSET + replicate, target.device)
            state = model.seed(1, *target.shape[-2:], target.device)
            rows = []
            for step in range(settings.mature_stop + 1):
                if step >= settings.mature_start:
                    rows.append(
                        regime_metrics(
                            state_to_float64(state), target_array, settings.alpha_threshold
                        )
                    )
                if step < settings.mature_stop:
                    state = model(state, update_probability=settings.fire_rate)
            model_records.append(rows)
        records.append(model_records)
        print(f"Calibration complete: {system_index + 1}/{len(SYSTEMS)} {system}", flush=True)
    observations = np.asarray(records)
    if not np.isfinite(observations).all():
        raise ValueError("Non-finite calibration states; inspect the checkpoint before evaluation")
    regime = TargetRegime.calibrate(
        {name: observations[..., index] for index, name in enumerate(REGIME_METRIC_NAMES)},
        settings.acceptance_quantile,
    ).to_dict()
    regime["definition"] = (
        "Equal numbers of independent development rollouts per system; "
        "within-rollout snapshots are temporally correlated. Shared per morphology/checkpoint tag. "
        "Quantiles are empirical, not accuracy guarantees."
    )
    regime["calibration_steps"] = [settings.mature_start, settings.mature_stop]
    return regime, observations


@torch.no_grad()
def develop_to_target(
    model, target: torch.Tensor, regime: dict, settings: PairedRunSettings, seed: int
) -> tuple[torch.Tensor | None, int | None, str | None]:
    """Grow from the seed until ``attainment_patience`` consecutive states are in the regime.

    Returns the mature state, its step and None, or (None, None, reason) when the rollout
    diverges or does not reach the regime within ``development_limit`` steps.
    """
    seed_everything(seed, target.device)
    state = model.seed(1, *target.shape[-2:], target.device)
    target_array = state_to_float64(target)
    consecutive = 0
    for step in range(settings.development_limit + 1):
        if not torch.isfinite(state).all():
            return None, None, "nonfinite_during_development"
        if step >= settings.mature_start:
            values = regime_metrics(state_to_float64(state), target_array, settings.alpha_threshold)
            consecutive = consecutive + 1 if in_target_regime(values, regime) else 0
            if consecutive >= settings.attainment_patience:
                return state.clone(), step, None
        if step < settings.development_limit:
            state = model(state, update_probability=settings.fire_rate)
    return None, None, "target_not_attained"


def train_missing_checkpoints(
    morphologies,
    systems,
    *,
    checkpoint_root: Path,
    checkpoint_tag: str,
    data_dir: Path,
    device: str,
    training_seed: int,
) -> None:
    """Train each requested model that has no checkpoint yet; existing ones are never replaced."""
    device = get_device(device)
    for morphology in morphologies:
        for system in systems:
            output = checkpoint_path(checkpoint_root, morphology, system, checkpoint_tag)
            if output.exists():
                print(f"Preserving existing checkpoint: {output}", flush=True)
                continue
            seed_everything(training_seed, device)
            target_path = data_dir / f"{morphology}.png"
            target = load_distill_target(target_path, device=device)
            model = GrowingNCA().to(device)
            variant = "persistent" if system == "persistent" else "growing"
            config = TrainingConfig(mode=variant)
            trainer = train_persistent if variant == "persistent" else train_growing
            print(
                f"Training {morphology} / {variant}: {config.training_iterations} iterations",
                flush=True,
            )
            trainer(model, target, config, output, output.with_name("loss.txt"))
            save_json(
                output.with_name("training_metadata.json"),
                {
                    "training": asdict(config),
                    "seed": training_seed,
                    "device": str(device),
                    "target_sha256": file_sha256(target_path),
                    "checkpoint_sha256": file_sha256(output),
                    "torch": str(torch.__version__),
                    "channels": 16,
                    "hidden_size": 128,
                    "target_size": 40,
                    "padding": 16,
                },
            )
            print(f"Saved {output}", flush=True)
