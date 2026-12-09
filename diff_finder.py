from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DifferenceRegion:
    x: int
    y: int
    width: int
    height: int

    def contains(self, x: int, y: int) -> bool:
        return (
            self.x <= x < self.x + self.width
            and self.y <= y < self.y + self.height
        )


def find_differences(
    image_a: np.ndarray,
    image_b: np.ndarray,
) -> tuple[DifferenceRegion, ...]:
    """Align a lightly shifted image pair and return its distinct changed areas."""
    if (
        not isinstance(image_a, np.ndarray)
        or not isinstance(image_b, np.ndarray)
        or image_a.size == 0
        or image_b.size == 0
    ):
        raise ValueError("Both input images must be non-empty NumPy arrays.")
    if (
        image_a.ndim != 3
        or image_b.ndim != 3
        or image_a.shape[2] != 3
        or image_b.shape[2] != 3
    ):
        raise ValueError("Both input images must have three BGR color channels.")
    if image_a.shape != image_b.shape:
        raise ValueError("The two input images must have identical dimensions.")

    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        3000,
        1e-7,
    )
    cv2.findTransformECC(
        gray_a,
        gray_b,
        warp,
        cv2.MOTION_AFFINE,
        criteria,
    )
    aligned_b = cv2.warpAffine(
        image_b,
        warp,
        (image_a.shape[1], image_a.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )

    difference = cv2.absdiff(image_a, aligned_b).max(axis=2)
    binary = cv2.threshold(difference, 25, 255, cv2.THRESH_BINARY)[1]
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8),
    )
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), dtype=np.uint8),
    )

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    height, width = binary.shape
    padding = 2
    regions = []
    for index in range(1, component_count):
        x, y, component_width, component_height, area = stats[index]
        if area < 250:
            continue
        left = max(0, int(x) - padding)
        top = max(0, int(y) - padding)
        right = min(width, int(x + component_width) + padding)
        bottom = min(height, int(y + component_height) + padding)
        regions.append(
            DifferenceRegion(left, top, right - left, bottom - top)
        )

    return tuple(sorted(regions, key=lambda region: (region.y, region.x)))
