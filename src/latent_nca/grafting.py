"""Geometry of the hidden-state grafts of Experiment 3.

A graft copies the hidden vectors of a donor region to another place of the same mature state by
integer translation only (no rotation, resizing or cropping). A transplant first erases a wound
and fills it with the donor; an insertion adds a second copy of the donor outside the body.
Like ``anatomy``, this module does not depend on PyTorch.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .anatomy import anatomical_region, longitudinal_thirds

# 4-connected structuring element: pixels sharing an edge are in contact.
EDGE_CONTACT = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
# Shared-edge contact preferred when placing the planaria head, matching the two contact pixels
# of the gecko tail insertion so that the two grafts start comparably attached.
INSERTION_CONTACT_PIXELS = 2
# Wound region <- donor region for each transplant.
TRANSPLANTS = {
    "gecko": {"leg": "tail", "head": "leg", "tail": "head"},
    "planaria": {"head": "tail", "tail": "head"},
}
MANIPULATIONS = ("transplant", "insertion")


def graft_regions(
    target: np.ndarray,
    morphology: str,
    *,
    alpha_threshold: float,
    target_size: int,
    padding: int,
) -> dict[str, np.ndarray]:
    """Donor and wound regions plus the remaining ``body``.

    The planaria is divided into longitudinal thirds; the gecko uses its anatomical annotation.
    """
    foreground = target[3] > alpha_threshold
    if not foreground.any():
        raise ValueError("The target foreground is empty")
    if morphology == "planaria":
        regions = longitudinal_thirds(foreground)
    else:
        regions = {
            name: anatomical_region(foreground, morphology, name, target_size, padding)[0]
            for name in TRANSPLANTS[morphology]
        }
        regions["body"] = foreground & ~np.logical_or.reduce(list(regions.values()))
    if any(not mask.any() for mask in regions.values()):
        raise ValueError("An anatomical region is empty at this target resolution")
    return regions


def attachment_anchor(mask: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Mean position of the region pixels that touch the body (8-connected)."""
    contact = mask & binary_dilation(body, structure=np.ones((3, 3)))
    if not contact.any():
        raise ValueError("A primitive does not contact the body; inspect the anatomical masks")
    return np.argwhere(contact).mean(axis=0)


def translations_in_bounds(source: np.ndarray, shape: tuple[int, int]):
    """Yield every integer shift that keeps all ``source`` points on the grid, with the result."""
    lower = -source.min(axis=0)
    upper = np.asarray(shape) - source.max(axis=0)
    for dy in range(int(lower[0]), int(upper[0])):
        for dx in range(int(lower[1]), int(upper[1])):
            shift = np.array([dy, dx])
            yield shift, source + shift


def make_graft_plan(
    donor: str,
    wound: np.ndarray,
    source: np.ndarray,
    shift: np.ndarray,
    anchor: np.ndarray,
) -> dict:
    destination = source + shift
    footprint = np.zeros_like(wound)
    footprint[tuple(destination.T)] = True
    return {
        "donor": donor,
        "wound": wound,
        "source_yx": source,
        "destination_yx": destination,
        "footprint": footprint,
        "translation_yx": shift.tolist(),
        "donor_attachment_yx": (anchor - shift).tolist(),
        "wound_attachment_yx": anchor.tolist(),
        "donor_pixels": len(source),
    }


def transplant_plans(morphology: str, regions: dict[str, np.ndarray]) -> dict[str, dict]:
    """Place each complete donor inside its wound.

    The donor may not overlap retained foreground and must share an edge with it. Among valid
    shifts, prefer the largest wound overlap, then the closest centroid, then the longest contact.
    """
    foreground = np.logical_or.reduce(list(regions.values()))
    plans = {}
    for wound, donor in TRANSPLANTS[morphology].items():
        source = np.argwhere(regions[donor])
        intact = foreground & ~regions[wound]
        contact = binary_dilation(intact, structure=EDGE_CONTACT)
        wound_center = np.argwhere(regions[wound]).mean(axis=0)
        candidates = []
        for shift, destination in translations_in_bounds(source, foreground.shape):
            indices = tuple(destination.T)
            if intact[indices].any() or not contact[indices].any():
                continue
            overlap = int(regions[wound][indices].sum())
            if overlap:
                distance = float(np.sum((destination.mean(axis=0) - wound_center) ** 2))
                candidates.append(((-overlap, distance, -int(contact[indices].sum())), shift))
        if not candidates:
            raise ValueError(f"No complete translated donor fits {wound} <- {donor}")
        _, shift = min(candidates, key=lambda item: item[0])
        destination = source + shift
        anchor = destination[contact[tuple(destination.T)]].mean(axis=0)
        plans[wound] = make_graft_plan(donor, regions[wound], source, shift, anchor)
    return plans


def tail_tip(tail: np.ndarray, body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tail pixel farthest from the body along the tail, and the unit outward direction."""
    points = np.argwhere(tail)
    delta = points[:, None] - points[None, :]
    distance = np.linalg.norm(delta, axis=-1)
    graph = csr_matrix(np.where(np.abs(delta).max(axis=-1) == 1, distance, 0))
    proximal = binary_dilation(body, structure=np.ones((3, 3)))[tuple(points.T)]
    if not proximal.any():
        raise ValueError("The tail does not contact the body")
    geodesic = dijkstra(graph, indices=np.flatnonzero(proximal), min_only=True)
    if not np.isfinite(geodesic).all():
        raise ValueError("The tail mask is disconnected")
    tip = points[int(np.argmax(geodesic))]
    outward = tip - points[proximal].mean(axis=0)
    return tip, outward / np.linalg.norm(outward)


def insertion_plan(regions: dict[str, np.ndarray], donor: str = "tail") -> dict[str, dict]:
    """Append the intact donor below the gecko tail or after the planaria tail tip."""
    source = np.argwhere(regions[donor])
    foreground = np.logical_or.reduce(list(regions.values()))
    tip, outward = tail_tip(regions["tail"], regions["body"])
    candidates = []
    if donor == "tail":
        # Gecko: attach the copy directly below the lowest tail pixel closest to the tip column,
        # aligning the donor's own body attachment with it as closely as possible.
        lower_edge = source[source[:, 0] == source[:, 0].max()]
        anchor = lower_edge[np.argmin(abs(lower_edge[:, 1] - tip[1]))]
        donor_anchor = attachment_anchor(regions[donor], regions["body"])
        dy = int(anchor[0] + 1 - source[:, 0].min())
        for dx in range(-int(source[:, 1].min()), int(foreground.shape[1] - source[:, 1].max())):
            shift = np.array([dy, dx])
            destination = source + shift
            if (destination < 0).any() or (destination >= np.asarray(foreground.shape)).any():
                continue
            if foreground[tuple(destination.T)].any():
                continue
            if np.any(np.all(destination == anchor + [1, 0], axis=1)):
                candidates.append(((abs(donor_anchor[1] + dx - anchor[1]), dx), shift))
    else:
        # Planaria: touch the background pixels next to the tip, prefer the target contact
        # length, then the placement closest to the outward axis.
        anchor = tip
        tip_mask = np.zeros_like(foreground)
        tip_mask[tuple(tip)] = True
        adjacent_tip = binary_dilation(tip_mask, structure=EDGE_CONTACT) & ~foreground
        adjacent_foreground = binary_dilation(foreground, structure=EDGE_CONTACT)
        for shift, destination in translations_in_bounds(source, foreground.shape):
            indices = tuple(destination.T)
            if foreground[indices].any() or not adjacent_tip[indices].any():
                continue
            delta = destination.mean(axis=0) - tip
            forward = float(delta @ outward)
            lateral = float(np.sum((delta - forward * outward) ** 2))
            contact_pixels = int(adjacent_foreground[indices].sum())
            score = (
                abs(contact_pixels - INSERTION_CONTACT_PIXELS),
                -contact_pixels,
                lateral,
                float(delta @ delta),
            )
            candidates.append((score, shift))
    if not candidates:
        raise ValueError("No complete donor fits after the tail; increase padding")
    _, shift = min(candidates, key=lambda item: item[0])
    return {
        f"insertion_{donor}": make_graft_plan(
            donor, np.zeros_like(foreground), source, shift, anchor
        )
    }


def graft_geometry(
    morphology: str,
    target: np.ndarray,
    manipulation: str = "transplant",
    *,
    alpha_threshold: float,
    target_size: int,
    padding: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Regions and graft plans; each plan also lists the graft cells touching retained tissue."""
    if manipulation not in MANIPULATIONS:
        raise ValueError(f"Unknown manipulation: {manipulation}")
    regions = graft_regions(
        target,
        morphology,
        alpha_threshold=alpha_threshold,
        target_size=target_size,
        padding=padding,
    )
    plans = (
        insertion_plan(regions, "tail" if morphology == "gecko" else "head")
        if manipulation == "insertion"
        else transplant_plans(morphology, regions)
    )
    foreground = np.logical_or.reduce(list(regions.values()))
    for plan in plans.values():
        intact = foreground & ~plan["wound"]
        contact = plan["footprint"] & binary_dilation(intact, structure=EDGE_CONTACT)
        plan["contact_yx"] = np.argwhere(contact)
    return regions, plans
