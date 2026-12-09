from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


COIN_DIAMETERS_MM = {
    10: 18.0,
    50: 21.6,
    100: 24.0,
    500: 26.5,
}
COIN_VALUES = tuple(COIN_DIAMETERS_MM)


@dataclass(frozen=True)
class CoinDetection:
    x: int
    y: int
    radius: int
    denomination: int | None


@dataclass(frozen=True)
class CoinCountResult:
    counts: dict[int, int]
    total_won: int
    detections: tuple[CoinDetection, ...]


def _refine_radius(
    gray: np.ndarray,
    center_x: float,
    center_y: float,
    rough_radius: float,
    pixels_per_mm: float,
) -> float:
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False, dtype=np.float32)
    sample_start = max(1, int(round(rough_radius)) - 4)
    sample_end = int(round(rough_radius + pixels_per_mm * 2)) + 4
    radii = np.arange(sample_start, sample_end + 1, dtype=np.float32)[:, None]

    map_x = (center_x + radii * np.cos(angles)[None, :]).astype(np.float32)
    map_y = (center_y + radii * np.sin(angles)[None, :]).astype(np.float32)
    samples = cv2.remap(
        gray,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    profile = samples.mean(axis=1)
    contrast = np.abs(profile[4:] - profile[:-4])
    edge_radii = radii[2:-2, 0]

    in_range = (edge_radii >= rough_radius - 3) & (
        edge_radii <= rough_radius + pixels_per_mm * 2
    )
    local_maxima = np.zeros(contrast.shape, dtype=bool)
    local_maxima[1:-1] = (contrast[1:-1] >= contrast[:-2]) & (
        contrast[1:-1] >= contrast[2:]
    )
    candidates = np.flatnonzero(in_range & local_maxima)

    if candidates.size == 0:
        candidates = np.flatnonzero(in_range)
    if candidates.size == 0:
        return rough_radius

    strongest = float(contrast[candidates].max())
    significant = candidates[contrast[candidates] >= strongest * 0.65]
    return float(edge_radii[significant[-1]] + 2)


def _is_copper(hsv: np.ndarray, x: int, y: int, radius: float) -> bool:
    patch_radius = max(1, int(radius * 0.32))
    x0 = max(0, x - patch_radius)
    x1 = min(hsv.shape[1], x + patch_radius + 1)
    y0 = max(0, y - patch_radius)
    y1 = min(hsv.shape[0], y + patch_radius + 1)

    patch = hsv[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    circle_mask = (xx - x) ** 2 + (yy - y) ** 2 <= patch_radius**2
    saturation = patch[:, :, 1][circle_mask]
    return float(np.median(saturation)) >= 60


def _classify_coin(
    radius: float,
    is_copper: bool,
    pixels_per_mm: float,
) -> int | None:
    if is_copper:
        return 10

    silver_denominations = (50, 100, 500)
    nearest = min(
        silver_denominations,
        key=lambda denomination: abs(
            radius - COIN_DIAMETERS_MM[denomination] * pixels_per_mm / 2
        ),
    )
    radius_tolerance = max(3.0, pixels_per_mm * 0.5)
    expected_radius = COIN_DIAMETERS_MM[nearest] * pixels_per_mm / 2
    if abs(radius - expected_radius) > radius_tolerance:
        return None
    return nearest


def count_coins(
    image_bgr: np.ndarray,
    pixels_per_mm: float = 9.0,
) -> CoinCountResult:
    """Detect supported Korean coins in a BGR image without saving the image."""
    if not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("image_bgr must be a non-empty NumPy image.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must have three BGR color channels.")
    if not math.isfinite(pixels_per_mm) or pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be a positive finite number.")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)
    min_radius = max(1, int(COIN_DIAMETERS_MM[10] * pixels_per_mm * 0.4))
    max_radius = int(COIN_DIAMETERS_MM[500] * pixels_per_mm * 0.58)
    min_distance = COIN_DIAMETERS_MM[10] * pixels_per_mm * 0.74
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=min_distance,
        param1=70,
        param2=22,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    counts = {denomination: 0 for denomination in COIN_VALUES}
    if circles is None:
        return CoinCountResult(counts, 0, ())

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    detections = []
    for center_x, center_y, rough_radius in circles[0]:
        x = int(round(center_x))
        y = int(round(center_y))
        radius = _refine_radius(
            gray,
            float(center_x),
            float(center_y),
            float(rough_radius),
            pixels_per_mm,
        )
        denomination = _classify_coin(
            radius,
            _is_copper(hsv, x, y, rough_radius),
            pixels_per_mm,
        )
        if denomination is not None:
            counts[denomination] += 1
        detections.append(
            CoinDetection(x, y, int(round(radius)), denomination)
        )

    total_won = sum(
        denomination * count for denomination, count in counts.items()
    )
    return CoinCountResult(counts, total_won, tuple(detections))
