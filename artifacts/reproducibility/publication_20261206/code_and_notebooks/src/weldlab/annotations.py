"""Traceable repairs to derived annotations, with raw coordinates retained."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class BoxDecision:
    xyxy: tuple[float, float, float, float] | None
    action: str
    reason: str
    max_overflow_px: float


def curate_box(
    xyxy: Sequence[float], width: int, height: int, tolerance: float = 0.5
) -> BoxDecision:
    """Clip subpixel boundary rounding only. Reject larger errors and empty boxes.

    The half-pixel tolerance is an explicit release policy, not an ISO acceptance limit.
    No source file or class label is changed by this function.
    """
    if len(xyxy) != 4 or width <= 0 or height <= 0:
        return BoxDecision(None, "quarantine", "invalid_shape_or_image_size", 0.0)
    x1, y1, x2, y2 = map(float, xyxy)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return BoxDecision(None, "quarantine", "non_finite_coordinate", 0.0)
    if x2 <= x1 or y2 <= y1:
        return BoxDecision(None, "quarantine", "non_positive_area", 0.0)
    overflow = max(0.0, -x1, -y1, x2 - width, y2 - height)
    if overflow > tolerance:
        return BoxDecision(
            None, "quarantine", "outside_image_beyond_rounding_tolerance", overflow
        )
    clipped = (
        max(0.0, x1),
        max(0.0, y1),
        min(float(width), x2),
        min(float(height), y2),
    )
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        return BoxDecision(None, "quarantine", "empty_after_boundary_clip", overflow)
    return BoxDecision(
        clipped,
        "clip_subpixel" if overflow else "keep",
        "boundary_rounding" if overflow else "valid",
        overflow,
    )


def to_yolo(
    xyxy: Sequence[float], width: int, height: int
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = map(float, xyxy)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Only positive, in-bounds curated boxes can be exported.")
    return (
        (x1 + x2) / (2 * width),
        (y1 + y2) / (2 * height),
        (x2 - x1) / width,
        (y2 - y1) / height,
    )
