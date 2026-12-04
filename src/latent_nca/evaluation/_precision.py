"""Precision guards shared by the tensor-based measurements."""

from __future__ import annotations

import numpy as np
import torch


def needs_float64_reductions(*tensors: torch.Tensor | None) -> bool:
    """Whether squaring and summing any tensor in its own dtype could overflow."""
    for tensor in tensors:
        if tensor is None or tensor.dtype == torch.float64:
            continue
        limit = np.sqrt(torch.finfo(tensor.dtype).max / (4 * max(tensor.numel(), 1)))
        if float(tensor.detach().abs().max().cpu()) > limit:
            return True
    return False


def cpu_float64(tensor: torch.Tensor | None) -> torch.Tensor | None:
    # MPS must transfer in its native dtype before converting on the CPU.
    return None if tensor is None else tensor.detach().cpu().double()
