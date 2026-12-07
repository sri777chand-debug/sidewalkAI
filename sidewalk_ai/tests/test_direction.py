"""Unit tests for horizontal direction identification (LEFT / CENTRE / RIGHT)."""

import pytest

from src.direction import (
    DIRECTION_CENTRE,
    DIRECTION_LEFT,
    DIRECTION_RIGHT,
    enrich_detection_with_direction,
    get_direction,
    get_direction_from_bbox,
    get_region_boundaries,
)


def test_direction_regions_for_standard_frame():
    frame_width = 600  # boundaries at 200 and 400

    assert get_direction(0, frame_width) == DIRECTION_LEFT
    assert get_direction(199.9, frame_width) == DIRECTION_LEFT

    assert get_direction(200.0, frame_width) == DIRECTION_CENTRE
    assert get_direction(300.0, frame_width) == DIRECTION_CENTRE
    assert get_direction(399.9, frame_width) == DIRECTION_CENTRE

    assert get_direction(400.0, frame_width) == DIRECTION_RIGHT
    assert get_direction(599.0, frame_width) == DIRECTION_RIGHT


def test_direction_from_bbox_and_enrich():
    det = {
        "class_name": "motorcycle",
        "confidence": 0.91,
        "bbox": [450, 200, 610, 420],
        "center_x": 530,
        "center_y": 310,
    }
    assert get_direction_from_bbox(det["bbox"], frame_width=640) == DIRECTION_RIGHT
    enriched = enrich_detection_with_direction(det, frame_width=640)
    assert enriched["direction"] == DIRECTION_RIGHT
    # Original dict should not be mutated
    assert "direction" not in det


def test_region_boundaries_and_invalid_width():
    assert get_region_boundaries(640) == (213, 426)
    with pytest.raises(ValueError):
        get_direction(100, 0)
    with pytest.raises(ValueError):
        get_direction(100, -640)

