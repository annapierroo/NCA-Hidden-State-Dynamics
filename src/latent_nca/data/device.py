"""Device selection and control of the random streams."""

from __future__ import annotations

import random

import numpy as np
import torch

RngState = tuple[torch.Tensor, torch.Tensor | None]


def get_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int, device: torch.device | None = None) -> None:
    """Seed Python, NumPy and PyTorch; with an MPS ``device``, seed its generator explicitly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device is not None and device.type == "mps":
        torch.mps.manual_seed(seed)


def capture_rng_state(device: torch.device) -> RngState:
    """Save the CPU and accelerator streams, e.g. to replay identical stochastic update masks."""
    accelerator = None
    if device.type == "mps":
        accelerator = torch.mps.get_rng_state()
    elif device.type == "cuda":
        accelerator = torch.cuda.get_rng_state(device)
    return torch.random.get_rng_state(), accelerator


def restore_rng_state(saved: RngState, device: torch.device) -> None:
    cpu, accelerator = saved
    torch.random.set_rng_state(cpu)
    if device.type == "mps":
        torch.mps.set_rng_state(accelerator)
    elif device.type == "cuda":
        torch.cuda.set_rng_state(accelerator, device)
