"""Figure helpers shared by the experiment scripts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# One color per experimental condition, in condition order.
CONDITION_COLORS = (
    "#343a40",
    "#2a6fbb",
    "#7761b2",
    "#d48c18",
    "#c44949",
    "#12a89d",
    "#b04c96",
    "#557b38",
    "#866448",
)


def pyplot():
    """Matplotlib's pyplot with the non-interactive Agg backend."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    return plt


def save_figure(figure, path: Path, dpi: int = 150) -> None:
    """Save with a tight bounding box and release the figure."""
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    pyplot().close(figure)


def rgba_on_white(rgba) -> np.ndarray:
    """Composite premultiplied RGBA on white, as an [H, W, 3] image.

    Accepts an array or tensor of shape [C, H, W] whose first four channels are RGBA.
    """
    if hasattr(rgba, "detach"):
        rgba = rgba.detach().cpu().numpy()
    alpha = np.clip(rgba[3:4], 0, 1)
    return np.clip(rgba[:3] + 1 - alpha, 0, 1).transpose(1, 2, 0)


def set_mse_log_scale(axis) -> None:
    """Log y-axis fitted to the positive data, with at most about eight decade ticks.

    Limits are clamped to the float64 range so that extreme or diverging curves still render.
    """
    from matplotlib.ticker import FixedLocator, NullLocator

    minimum = float(axis.dataLim.minposy)
    maximum = float(axis.dataLim.ymax)
    if not np.isfinite(minimum) or minimum <= 0:
        minimum = 1e-6
    if not np.isfinite(maximum) or maximum < minimum:
        maximum = minimum
    log_minimum, log_maximum = math.log10(minimum), math.log10(maximum)
    padding = max(0.2, 0.05 * (log_maximum - log_minimum))
    smallest = float(np.nextafter(0.0, 1.0))
    largest = np.finfo(np.float64).max
    lower = (
        smallest
        if log_minimum - padding <= math.log10(smallest)
        else 10.0 ** (log_minimum - padding)
    )
    upper = (
        largest if log_maximum + padding >= math.log10(largest) else 10.0 ** (log_maximum + padding)
    )
    if lower == upper:
        if upper < largest:
            upper = float(np.nextafter(upper, np.inf))
        else:
            lower = float(np.nextafter(lower, 0.0))
    axis.set_ylim(lower, upper)
    axis.set_yscale("log", nonpositive="mask")
    # LogLocator adds ticks outside the view; on wide ranges those can become inf.
    first, last = math.ceil(math.log10(lower)), math.floor(math.log10(upper))
    stride = max(1, math.ceil((last - first) / 7))
    ticks = np.power(10.0, np.arange(first, last + 1, stride, dtype=np.float64))
    axis.yaxis.set_major_locator(FixedLocator(ticks if ticks.size else [minimum]))
    axis.yaxis.set_minor_locator(NullLocator())
