"""Comparisons of alpha masks that tolerate a small rigid offset.

A state is moved by an integer translation of at most ``max_shift`` cells along each axis. Shifts
pad with zeros: content that leaves the grid is dropped and nothing wraps around. Among the
shifts with the highest IoU, the shortest one wins (then the smallest ``dy``, then ``dx``), so a
state that already matches its reference keeps the shift (0, 0).

Tissue that reaches the border can be pushed off the grid by a shift, which lowers the union and
can favour that shift; ``shift_cells_off_grid`` and ``body_cells_off_grid`` count the alive cells
dropped this way, so affected rows can be recognized.

Every function works on float64 NumPy arrays of shape [C, H, W] and only measures saved states;
it never feeds back into a simulation.
"""

from __future__ import annotations

import numpy as np

MAX_SHIFT = 3
# matches_control: IoU with the paired control after the shift, and alive-area ratio tolerance.
CONTROL_IOU_MIN = 0.95
CONTROL_AREA_TOLERANCE = 0.10
CONTROL_ALIGNMENT_NAMES = (
    "iou_control_raw",
    "iou_control_shifted",
    "shift_dy",
    "shift_dx",
    "area_ratio_control",
    "matches_control",
    "shift_cells_off_grid",
)
BODY_METRIC_NAMES = (
    "body_shift_dy",
    "body_shift_dx",
    "body_iou_shifted",
    "body_coverage",
    "body_rgba_mse",
    "outside_area",
    "body_cells_off_grid",
)


def shift_zero_padded(array: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Translate the last two axes by (dy, dx) cells: ``result[..., y + dy, x + dx] = array[..., y, x]``.

    Cells shifted past the border are lost and the vacated cells are zero (False for masks).
    """
    height, width = array.shape[-2:]
    result = np.zeros_like(array)
    if abs(dy) >= height or abs(dx) >= width:
        return result
    result[..., max(dy, 0) : height + min(dy, 0), max(dx, 0) : width + min(dx, 0)] = array[
        ..., max(-dy, 0) : height + min(-dy, 0), max(-dx, 0) : width + min(-dx, 0)
    ]
    return result


def mask_iou(mask: np.ndarray, reference: np.ndarray) -> float:
    """Intersection over union; two empty masks count as identical (IoU 1)."""
    union = int((mask | reference).sum())
    return float((mask & reference).sum() / union) if union else 1.0


def candidate_shifts(max_shift: int = MAX_SHIFT) -> list[tuple[int, int]]:
    """All shifts within ``max_shift`` on both axes, shortest first."""
    if max_shift < 0:
        raise ValueError("max_shift must be non-negative")
    span = range(-max_shift, max_shift + 1)
    return sorted(
        ((dy, dx) for dy in span for dx in span), key=lambda s: (s[0] ** 2 + s[1] ** 2, s)
    )


def best_shift(
    mask: np.ndarray, reference: np.ndarray, max_shift: int = MAX_SHIFT
) -> tuple[float, int, int]:
    """Highest IoU of the shifted ``mask`` with ``reference`` and the shift (dy, dx) reaching it."""
    best = (-1.0, 0, 0)
    for dy, dx in candidate_shifts(max_shift):
        iou = mask_iou(shift_zero_padded(mask, dy, dx), reference)
        if iou > best[0]:
            best = (iou, dy, dx)
    return best


def matches_control(iou_shifted: float, area_ratio: float) -> bool:
    return bool(
        np.isfinite(iou_shifted)
        and np.isfinite(area_ratio)
        and iou_shifted >= CONTROL_IOU_MIN
        and abs(area_ratio - 1.0) <= CONTROL_AREA_TOLERANCE
    )


def control_alignment(
    state: np.ndarray | None,
    control: np.ndarray | None,
    alpha_threshold: float,
    max_shift: int = MAX_SHIFT,
) -> dict[str, object]:
    """Compare the alpha mask of ``state`` with that of the paired control.

    ``area_ratio_control`` counts alive cells before any shift; it is undefined (NaN) when the
    control has no alive cell. Missing or non-finite states give NaN and no match.
    """
    missing = {
        "iou_control_raw": float("nan"),
        "iou_control_shifted": float("nan"),
        "shift_dy": "",
        "shift_dx": "",
        "area_ratio_control": float("nan"),
        "matches_control": False,
        "shift_cells_off_grid": "",
    }
    if state is None or control is None:
        return missing
    if not (np.isfinite(state[3]).all() and np.isfinite(control[3]).all()):
        return missing
    alive, reference = state[3] > alpha_threshold, control[3] > alpha_threshold
    iou, dy, dx = best_shift(alive, reference, max_shift)
    control_area = int(reference.sum())
    area_ratio = float(alive.sum() / control_area) if control_area else float("nan")
    return {
        "iou_control_raw": mask_iou(alive, reference),
        "iou_control_shifted": iou,
        "shift_dy": dy,
        "shift_dx": dx,
        "area_ratio_control": area_ratio,
        "matches_control": matches_control(iou, area_ratio),
        "shift_cells_off_grid": int(alive.sum() - shift_zero_padded(alive, dy, dx).sum()),
    }


def body_alignment(
    state: np.ndarray | None,
    target: np.ndarray,
    alpha_threshold: float,
    max_shift: int = MAX_SHIFT,
) -> dict[str, object]:
    """Morphology inside and outside the target silhouette after aligning ``state`` to it.

    The shift maximizes the IoU of the alive mask with the target mask. Then, with T the target
    cells: ``body_coverage`` = alive cells in T / |T|; ``outside_area`` = alive cells outside T /
    |T|; ``body_rgba_mse`` = mean squared RGBA error over T and the four channels, as the
    unshifted target-region MSE.
    """
    if state is None or not np.isfinite(state[:4]).all():
        return {
            "body_shift_dy": "",
            "body_shift_dx": "",
            **{name: float("nan") for name in BODY_METRIC_NAMES[2:-1]},
            "body_cells_off_grid": "",
        }
    body = target[3] > alpha_threshold
    area = max(int(body.sum()), 1)
    original = state[3] > alpha_threshold
    iou, dy, dx = best_shift(original, body, max_shift)
    rgba = shift_zero_padded(np.asarray(state[:4], dtype=np.float64), dy, dx)
    alive = rgba[3] > alpha_threshold
    error = np.square(rgba - np.asarray(target[:4], dtype=np.float64))
    return {
        "body_shift_dy": dy,
        "body_shift_dx": dx,
        "body_iou_shifted": iou,
        "body_coverage": float((alive & body).sum() / area),
        "body_rgba_mse": float(error[:, body].mean()) if body.any() else float("nan"),
        "outside_area": float((alive & ~body).sum() / area),
        "body_cells_off_grid": int(original.sum() - alive.sum()),
    }
