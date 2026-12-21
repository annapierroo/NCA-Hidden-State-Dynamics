import numpy as np
import pytest

from latent_nca.evaluation import (
    best_shift,
    body_alignment,
    control_alignment,
    mask_iou,
    shift_zero_padded,
)


def square_state(top=3, left=3, size=3, shape=(10, 10)):
    state = np.zeros((4, *shape))
    state[:, top : top + size, left : left + size] = 1.0
    return state


@pytest.mark.parametrize(("dy", "dx"), [(1, 0), (0, -2), (-3, 3), (2, 2)])
def test_shift_pads_with_zeros_and_never_wraps_around(dy, dx):
    array = np.arange(1, 37, dtype=float).reshape(1, 6, 6)
    shifted = shift_zero_padded(array, dy, dx)
    for y in range(6):
        for x in range(6):
            source_y, source_x = y - dy, x - dx
            inside = 0 <= source_y < 6 and 0 <= source_x < 6
            assert shifted[0, y, x] == (array[0, source_y, source_x] if inside else 0)
    # Content pushed past the border disappears instead of reappearing on the other side.
    assert shifted.sum() < array.sum()
    edge = np.zeros((5, 5), dtype=bool)
    edge[:, -1] = True
    assert not shift_zero_padded(edge, 0, 1).any()
    assert not shift_zero_padded(edge, 0, 9).any()


def test_iou_after_best_shift_recovers_a_mask_moved_by_one_cell_on_both_axes():
    reference = square_state()[3] > 0.1
    moved = shift_zero_padded(reference, 1, 1)
    assert mask_iou(moved, reference) < 1
    iou, dy, dx = best_shift(moved, reference, max_shift=3)
    assert (iou, dy, dx) == (1.0, -1, -1)


def test_identical_masks_keep_the_zero_shift_even_when_shifts_tie():
    empty = np.zeros((6, 6), dtype=bool)
    assert best_shift(empty, empty) == (1.0, 0, 0)
    stripe = np.zeros((6, 6), dtype=bool)
    stripe[:, 2] = True
    assert best_shift(stripe, stripe) == (1.0, 0, 0)


def test_control_alignment_reports_raw_and_shifted_iou_and_unshifted_area():
    control = square_state()
    moved = square_state(top=4, left=4)
    result = control_alignment(moved, control, alpha_threshold=0.1)
    assert result["iou_control_raw"] == pytest.approx(4 / 14)
    assert result["iou_control_shifted"] == 1.0
    assert (result["shift_dy"], result["shift_dx"]) == (-1, -1)
    assert result["area_ratio_control"] == 1.0
    assert result["matches_control"]
    assert result["shift_cells_off_grid"] == 0
    itself = control_alignment(control, control, alpha_threshold=0.1)
    assert (itself["shift_dy"], itself["shift_dx"], itself["iou_control_raw"]) == (0, 0, 1.0)
    assert itself["matches_control"]
    larger = control_alignment(square_state(size=4), control, alpha_threshold=0.1)
    assert larger["area_ratio_control"] == pytest.approx(16 / 9)
    assert not larger["matches_control"]
    diverged = control_alignment(np.full_like(control, np.nan), control, alpha_threshold=0.1)
    assert diverged["shift_dy"] == "" and not diverged["matches_control"]


def test_body_metrics_split_alive_cells_inside_and_outside_the_aligned_target():
    target = square_state(size=4)
    target[:3] = 0.5
    state = np.zeros_like(target)
    # Same 4x4 body moved by (1, 1), with its top row missing, plus two cells of extra tissue.
    state[:, 5:8, 4:8] = target[:, 4:7, 3:7]
    state[:, 9, 0:2] = 1.0
    result = body_alignment(state, target, alpha_threshold=0.1)
    assert (result["body_shift_dy"], result["body_shift_dx"]) == (-1, -1)
    assert result["body_coverage"] == pytest.approx(12 / 16)
    # One extra cell leaves the grid with the shift; the other stays outside the target.
    assert result["outside_area"] == pytest.approx(1 / 16)
    assert result["body_cells_off_grid"] == 1
    assert result["body_iou_shifted"] == pytest.approx(12 / 17)
    # Only the four missing target cells differ from the target over T, in all four channels.
    expected = (4 * (3 * 0.25 + 1.0)) / (16 * 4)
    assert result["body_rgba_mse"] == pytest.approx(expected)


def test_body_metrics_of_the_target_itself_are_exact():
    target = square_state(size=4)
    result = body_alignment(target, target, alpha_threshold=0.1)
    assert (result["body_shift_dy"], result["body_shift_dx"]) == (0, 0)
    assert result["body_coverage"] == 1.0
    assert result["outside_area"] == 0.0
    assert result["body_rgba_mse"] == 0.0
    assert result["body_cells_off_grid"] == 0
