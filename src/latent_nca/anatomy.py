"""Anatomical regions of the target morphologies and the localized erasures of Experiment 2.

Regions are annotated as polygons on the original target images and rasterized on the padded NCA
grid. The module depends only on NumPy, SciPy and Pillow, so the web export can use it without
PyTorch.
"""

from __future__ import annotations

import heapq

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label

# Polygon and interior reference point of each region, in the (x, y) pixel coordinates of the
# original target image.
ANATOMICAL_REGIONS = {
    "gecko": {
        "leg": (((85, 151), (131, 146), (149, 176), (126, 205), (83, 203)), (107, 177)),
        "head": (((30, 0), (96, 0), (104, 69), (74, 88), (32, 79)), (65, 14)),
        "tail": (((151, 165), (189, 159), (239, 184), (239, 239), (142, 239)), (208, 222)),
        "torso": (((78, 84), (102, 71), (160, 127), (159, 152), (128, 159), (86, 128)), (119, 115)),
    },
    "butterfly": {
        "upper_left_wing": (
            ((20, 120), (259, 120), (282, 217), (252, 273), (139, 318), (20, 252)),
            (145, 205),
        ),
        "upper_right_wing": (
            ((359, 120), (598, 120), (598, 252), (479, 318), (366, 273), (336, 217)),
            (473, 205),
        ),
        "lower_left_wing": (
            ((151, 320), (262, 283), (284, 316), (263, 462), (214, 489), (135, 428)),
            (205, 390),
        ),
        "central_body": (
            (
                (284, 179),
                (334, 179),
                (347, 244),
                (335, 337),
                (319, 412),
                (299, 412),
                (281, 337),
                (270, 244),
            ),
            (309, 265),
        ),
    },
}
# Side length of the original image on which the polygons were drawn.
ANNOTATION_IMAGE_SIZE = {"gecko": 240, "butterfly": 618}
# Default erased fraction of the target when no anatomical reference area applies.
DEFAULT_ERASE_FRACTION = 0.10


def anatomical_region(
    foreground: np.ndarray,
    morphology: str,
    part: str,
    target_size: int,
    padding: int,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Rasterize one annotated region on the NCA grid.

    Returns the region mask, restricted to the foreground, and its reference point as (y, x).
    Only the connected component nearest to the reference point is kept, because polygon
    boundaries can catch isolated pixels of an adjacent body part.
    """
    polygon, center = ANATOMICAL_REGIONS[morphology][part]
    scale = target_size / ANNOTATION_IMAGE_SIZE[morphology]
    image = Image.new("1", (foreground.shape[1], foreground.shape[0]))
    ImageDraw.Draw(image).polygon(
        [(x * scale + padding, y * scale + padding) for x, y in polygon], fill=1
    )
    region = np.asarray(image, dtype=bool) & foreground
    center_yx = (center[1] * scale + padding, center[0] * scale + padding)
    points = np.argwhere(region)
    if not len(points):
        raise ValueError(f"{morphology}/{part}: anatomical annotation misses the target")
    closest = points[np.argmin(np.sum((points - center_yx) ** 2, axis=1))]
    components, _ = label(region, structure=np.ones((3, 3)))
    return components == components[tuple(closest)], center_yx


def longitudinal_thirds(foreground: np.ndarray) -> dict[str, np.ndarray]:
    """Split an elongated body into head, body and tail thirds along its principal axis."""
    points = np.argwhere(foreground)
    _, _, directions = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    axis = directions[0]
    # SVD leaves the axis sign arbitrary. Rows grow downwards and data/planaria.png has its head
    # above its tail, so a positive row component orders head, body, tail.
    axis *= 1 if axis[0] > 0 else -1
    position = points @ axis
    cuts = position.min() + np.ptp(position) * np.array([1 / 3, 2 / 3])
    sections = np.searchsorted(cuts, position, side="right")
    regions = {}
    for index, name in enumerate(("head", "body", "tail")):
        region = np.zeros_like(foreground)
        region[tuple(points[sections == index].T)] = True
        regions[name] = region
    return regions


def connected_patch(region: np.ndarray, center: tuple[float, float], count: int) -> np.ndarray:
    """Grow a connected patch inside ``region`` from ``center``, stopping at ``count`` pixels.

    Pixels are added in order of distance from the center among 8-connected neighbours, so the
    patch is compact and never leaves the region.
    """
    points = np.argwhere(region)
    if len(points) < count:
        raise ValueError(f"Primitive contains {len(points)} pixels, but erasure needs {count}")
    center_y, center_x = center
    start = points[np.argmin(np.sum((points - center) ** 2, axis=1))]
    queue = [(0.0, int(start[0]), int(start[1]))]
    queued = {tuple(start)}
    patch = np.zeros_like(region)
    removed = 0
    while queue and removed < count:
        _, y, x = heapq.heappop(queue)
        patch[y, x] = True
        removed += 1
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            yy, xx = y + dy, x + dx
            if (
                0 <= yy < region.shape[0]
                and 0 <= xx < region.shape[1]
                and region[yy, xx]
                and (yy, xx) not in queued
            ):
                queued.add((yy, xx))
                heapq.heappush(queue, ((yy - center_y) ** 2 + (xx - center_x) ** 2, yy, xx))
    if removed != count:
        raise ValueError("Primitive is too small or disconnected for this erasure fraction")
    return patch


def erasure_plan(
    target: np.ndarray,
    morphology: str,
    *,
    alpha_threshold: float,
    target_size: int,
    padding: int,
    erase_fraction: float | None = None,
) -> dict[str, dict]:
    """Equal-area erasure masks, one per annotated region, keyed ``erase_<region>``.

    By default the erased area equals the full gecko hind leg, or 10% of the butterfly target.
    """
    mask = target[3] > alpha_threshold
    target_count = int(mask.sum())
    if target_count == 0:
        raise ValueError("Target alpha mask is empty")
    regions = {
        part: anatomical_region(mask, morphology, part, target_size, padding)
        for part in ANATOMICAL_REGIONS[morphology]
    }
    fraction = erase_fraction
    if fraction is None:
        fraction = (
            int(regions["leg"][0].sum()) / target_count
            if morphology == "gecko"
            else DEFAULT_ERASE_FRACTION
        )
    count = max(1, round(fraction * target_count))
    plan = {}
    for part, (region, center_yx) in regions.items():
        try:
            patch = connected_patch(region, center_yx, count)
        except ValueError as error:
            raise ValueError(f"{morphology}/{part}: {error}; decrease --erase-fraction") from error
        plan[f"erase_{part}"] = {
            "mask": patch,
            "primitive": part,
            "requested_target_fraction": fraction,
            "actual_target_fraction": count / target_count,
            "removed_target_pixels": count,
            "primitive_target_pixels": int(region.sum()),
            "removed_primitive_fraction": count / int(region.sum()),
            "center_yx": list(center_yx),
        }
    return plan
