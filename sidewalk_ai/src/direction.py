"""Direction estimation module for sidewalk obstacle localization.

Divides the camera frame horizontally into three equal regions:
LEFT, CENTRE, and RIGHT based on the bounding-box center x-coordinate.
"""

from __future__ import annotations

from typing import Dict, Tuple, Union

DirectionType = str

DIRECTION_LEFT: DirectionType = "LEFT"
DIRECTION_CENTRE: DirectionType = "CENTRE"
DIRECTION_RIGHT: DirectionType = "RIGHT"

VALID_DIRECTIONS = (DIRECTION_LEFT, DIRECTION_CENTRE, DIRECTION_RIGHT)


def get_direction(center_x: float, frame_width: int) -> DirectionType:
    """Determine horizontal obstacle direction from bounding-box center x.

    Args:
        center_x: Horizontal center coordinate of the detected object in pixels.
        frame_width: Total width of the image or video frame in pixels.

    Returns:
        One of ``"LEFT"``, ``"CENTRE"``, or ``"RIGHT"``.

    Raises:
        ValueError: If ``frame_width`` is not positive.
    """
    if frame_width <= 0:
        raise ValueError(f"frame_width must be positive, got {frame_width}")

    if center_x < frame_width / 3:
        return DIRECTION_LEFT
    if center_x < 2 * frame_width / 3:
        return DIRECTION_CENTRE
    return DIRECTION_RIGHT


def get_direction_from_bbox(
    bbox: Union[Tuple[float, float, float, float], list],
    frame_width: int,
) -> DirectionType:
    """Determine horizontal obstacle direction from ``[x1, y1, x2, y2]`` bbox.

    Args:
        bbox: Bounding box coordinates ``[x1, y1, x2, y2]``.
        frame_width: Total width of the frame in pixels.

    Returns:
        One of ``"LEFT"``, ``"CENTRE"``, or ``"RIGHT"``.
    """
    if len(bbox) != 4:
        raise ValueError(f"bbox must have 4 coordinates, got {len(bbox)}")
    center_x = (float(bbox[0]) + float(bbox[2])) / 2.0
    return get_direction(center_x=center_x, frame_width=frame_width)


def get_region_boundaries(frame_width: int) -> Tuple[int, int]:
    """Return pixel x-coordinates separating LEFT | CENTRE | RIGHT regions."""
    if frame_width <= 0:
        raise ValueError(f"frame_width must be positive, got {frame_width}")
    return int(frame_width / 3), int(2 * frame_width / 3)


def enrich_detection_with_direction(
    detection: Dict,
    frame_width: int,
) -> Dict:
    """Return a copy of a detection dictionary with ``direction`` populated."""
    enriched = dict(detection)
    if "center_x" in enriched and enriched["center_x"] is not None:
        direction = get_direction(float(enriched["center_x"]), frame_width)
    elif "bbox" in enriched:
        direction = get_direction_from_bbox(enriched["bbox"], frame_width)
    else:
        raise KeyError("Detection must contain 'center_x' or 'bbox'")
    enriched["direction"] = direction
    return enriched

