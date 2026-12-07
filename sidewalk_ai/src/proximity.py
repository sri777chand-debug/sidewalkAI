"""Approximate obstacle proximity estimation module.

IMPORTANT LIMITATION:
    A standard monocular 2D bounding box CANNOT reliably measure true metric
    distance in meters. Object size varies with real-world object dimensions
    (e.g., a person vs. a traffic cone vs. a parked motorcycle) and camera focal
    length / tilt angle.

    Therefore, the default implementation provides a clearly labelled
    **approximate heuristic** based on relative bounding-box area and height in
    the frame, plus an abstract interface (`DepthEstimatorInterface`) to plug in
    a calibrated monocular depth model (e.g., MiDaS / Depth Anything) or
    hardware depth sensor (e.g., Android ARCore Depth API / LiDAR / ToF) later.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

PROXIMITY_NEAR = "NEAR"
PROXIMITY_MEDIUM = "MEDIUM"
PROXIMITY_FAR = "FAR"
PROXIMITY_UNKNOWN = "UNKNOWN"

VALID_PROXIMITY_LEVELS = (
    PROXIMITY_NEAR,
    PROXIMITY_MEDIUM,
    PROXIMITY_FAR,
    PROXIMITY_UNKNOWN,
)


@dataclass(frozen=True)
class ProximityEstimate:
    """Structured proximity result for a detected obstacle."""

    level: str
    area_ratio: float
    height_ratio: float
    method: str
    is_calibrated: bool = False
    estimated_distance_m: Optional[float] = None
    disclaimer: str = (
        "Approximate 2D bounding-box heuristic only; not a calibrated metric distance."
    )

    def to_dict(self) -> Dict:
        return {
            "proximity": self.level,
            "area_ratio": round(self.area_ratio, 4),
            "height_ratio": round(self.height_ratio, 4),
            "method": self.method,
            "is_calibrated": self.is_calibrated,
            "estimated_distance_m": self.estimated_distance_m,
            "disclaimer": self.disclaimer,
        }


class DepthEstimatorInterface(ABC):
    """Extension interface for future calibrated depth models or sensors.

    Implementations may wrap:
    - Monocular depth models (e.g., Depth Anything V2 / MiDaS ONNX) with camera
      intrinsics calibration.
    - Mobile hardware depth sensors (e.g., Android ARCore Depth API / ToF).
    """

    @abstractmethod
    def estimate_distance_meters(
        self,
        frame,
        bbox: Sequence[float],
    ) -> Optional[float]:
        """Return calibrated distance in meters for ``bbox``, or ``None`` if unavailable."""


class ApproximateProximityEstimator:
    """Estimates approximate proximity category (NEAR, MEDIUM, FAR, UNKNOWN)."""

    def __init__(
        self,
        near_area_threshold: float = 0.12,
        medium_area_threshold: float = 0.03,
        near_height_threshold: float = 0.45,
        medium_height_threshold: float = 0.22,
        near_distance_m: float = 1.5,
        medium_distance_m: float = 4.0,
        depth_estimator: Optional[DepthEstimatorInterface] = None,
    ) -> None:
        self.near_area_threshold = near_area_threshold
        self.medium_area_threshold = medium_area_threshold
        self.near_height_threshold = near_height_threshold
        self.medium_height_threshold = medium_height_threshold
        self.near_distance_m = near_distance_m
        self.medium_distance_m = medium_distance_m
        self.depth_estimator = depth_estimator

    def estimate(
        self,
        bbox: Sequence[float],
        frame_width: int,
        frame_height: int,
        frame=None,
    ) -> ProximityEstimate:
        """Estimate approximate proximity for a single bounding box.

        Args:
            bbox: ``[x1, y1, x2, y2]`` in pixel coordinates.
            frame_width: Frame width in pixels.
            frame_height: Frame height in pixels.
            frame: Optional image array passed to ``depth_estimator`` if configured.

        Returns:
            ``ProximityEstimate`` with ``level`` in ``{NEAR, MEDIUM, FAR, UNKNOWN}``.
        """
        if frame_width <= 0 or frame_height <= 0 or len(bbox) != 4:
            return ProximityEstimate(
                level=PROXIMITY_UNKNOWN,
                area_ratio=0.0,
                height_ratio=0.0,
                method="invalid_input",
            )

        x1, y1, x2, y2 = [float(v) for v in bbox]
        box_w = max(0.0, min(x2, float(frame_width)) - max(x1, 0.0))
        box_h = max(0.0, min(y2, float(frame_height)) - max(y1, 0.0))

        if box_w <= 0.0 or box_h <= 0.0:
            return ProximityEstimate(
                level=PROXIMITY_UNKNOWN,
                area_ratio=0.0,
                height_ratio=0.0,
                method="empty_bbox",
            )

        frame_area = float(frame_width * frame_height)
        area_ratio = (box_w * box_h) / frame_area
        height_ratio = box_h / float(frame_height)

        # Optional calibrated depth sensor/model path
        if self.depth_estimator is not None and frame is not None:
            distance_m = self.depth_estimator.estimate_distance_meters(frame, bbox)
            if distance_m is not None and distance_m > 0:
                if distance_m <= self.near_distance_m:
                    level = PROXIMITY_NEAR
                elif distance_m <= self.medium_distance_m:
                    level = PROXIMITY_MEDIUM
                else:
                    level = PROXIMITY_FAR
                return ProximityEstimate(
                    level=level,
                    area_ratio=area_ratio,
                    height_ratio=height_ratio,
                    method="calibrated_depth",
                    is_calibrated=True,
                    estimated_distance_m=round(float(distance_m), 2),
                    disclaimer="Estimated via attached depth estimator interface.",
                )

        # Initial 2D bounding-box heuristic fallback
        if (
            area_ratio >= self.near_area_threshold
            or height_ratio >= self.near_height_threshold
        ):
            level = PROXIMITY_NEAR
        elif (
            area_ratio >= self.medium_area_threshold
            or height_ratio >= self.medium_height_threshold
        ):
            level = PROXIMITY_MEDIUM
        else:
            level = PROXIMITY_FAR

        return ProximityEstimate(
            level=level,
            area_ratio=area_ratio,
            height_ratio=height_ratio,
            method="bbox_size_heuristic",
            is_calibrated=False,
            estimated_distance_m=None,
        )


def estimate_proximity(
    bbox: Sequence[float],
    frame_width: int,
    frame_height: int,
    estimator: Optional[ApproximateProximityEstimator] = None,
) -> Tuple[str, ProximityEstimate]:
    """Convenience function returning ``(proximity_level, ProximityEstimate)``."""
    est = estimator or ApproximateProximityEstimator()
    result = est.estimate(bbox=bbox, frame_width=frame_width, frame_height=frame_height)
    return result.level, result

