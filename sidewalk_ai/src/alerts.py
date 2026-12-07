"""Hazard alert generation, prioritization, persistence, and deduplication.

Maps detected objects, directions (LEFT / CENTRE / RIGHT), approximate
proximity (NEAR / MEDIUM / FAR / UNKNOWN), and confidence scores into
prioritized, spoken-ready warnings for visually impaired pedestrians.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple

from src.direction import DIRECTION_CENTRE, DIRECTION_LEFT, DIRECTION_RIGHT
from src.proximity import (
    PROXIMITY_FAR,
    PROXIMITY_MEDIUM,
    PROXIMITY_NEAR,
    PROXIMITY_UNKNOWN,
)

# Priority levels (lower number = higher urgency)
PRIORITY_CRITICAL = 1
PRIORITY_NEARBY = 2
PRIORITY_MEDIUM = 3
PRIORITY_GENERAL = 4

# Custom hazard classes from the target 6-category sidewalk taxonomy
CRITICAL_HAZARD_CLASSES = {
    "open_manhole",
    "broken_sidewalk",
    "construction_barrier",
}

# Pretrained COCO classes relevant to sidewalk navigation & obstacle avoidance
DEFAULT_COCO_TO_HAZARD_GROUP = {
    "motorcycle": "motorcycle",
    "bicycle": "scooter_or_bicycle",
    "person": "pedestrian",
    "car": "roadside_vehicle",
    "truck": "roadside_vehicle",
    "bus": "roadside_vehicle",
    "bench": "roadside_obstacle",
    "fire hydrant": "roadside_obstacle",
    "stop sign": "roadside_obstacle",
    "parking meter": "roadside_obstacle",
    "potted plant": "roadside_obstacle",
    "chair": "roadside_obstacle",
    "trash can": "roadside_obstacle",
    "suitcase": "path_obstacle",
    "backpack": "path_obstacle",
    "dog": "pedestrian_or_animal",
    "umbrella": "path_obstacle",
    # Custom trained classes (pass-through)
    "parked_motorcycle_scooter": "motorcycle",
    "open_manhole": "open_manhole",
    "broken_sidewalk": "broken_sidewalk",
    "construction_barrier": "construction_barrier",
    "roadside_obstacle": "roadside_obstacle",
    "pedestrian_path_obstacle": "path_obstacle",
}


@dataclass
class HazardAlert:
    """Structured hazard warning ready for display, TTS, or Android bridge."""

    class_name: str
    hazard_group: str
    direction: str
    proximity: str
    confidence: float
    priority: int
    message: str
    dedup_key: str
    bbox: List[float]
    timestamp: float

    def to_dict(self) -> Dict:
        return {
            "class_name": self.class_name,
            "hazard_group": self.hazard_group,
            "direction": self.direction,
            "proximity": self.proximity,
            "confidence": round(float(self.confidence), 4),
            "priority": int(self.priority),
            "message": self.message,
            "dedup_key": self.dedup_key,
            "bbox": [float(v) for v in self.bbox],
            "timestamp": self.timestamp,
        }


def _direction_phrase(direction: str) -> str:
    if direction == DIRECTION_LEFT:
        return "on your left"
    if direction == DIRECTION_RIGHT:
        return "on your right"
    if direction == DIRECTION_CENTRE:
        return "directly ahead"
    return "nearby"


def format_warning_message(
    class_name: str,
    hazard_group: str,
    direction: str,
    proximity: str,
) -> str:
    """Build a concise, natural-sounding voice warning string."""
    dir_phrase = _direction_phrase(direction)
    normalized = class_name.lower().replace("_", " ").strip()

    if hazard_group == "open_manhole" or "manhole" in normalized:
        if direction == DIRECTION_CENTRE:
            return "Warning! Possible open manhole ahead."
        return f"Warning! Possible open manhole {dir_phrase}."

    if hazard_group == "broken_sidewalk" or "broken" in normalized:
        if direction == DIRECTION_CENTRE:
            return "Caution! Broken sidewalk directly ahead."
        return f"Caution! Broken sidewalk {dir_phrase}."

    if hazard_group == "construction_barrier" or "barrier" in normalized:
        if direction == DIRECTION_CENTRE:
            return "Warning! Construction barrier blocking the path ahead."
        return f"Warning! Construction barrier {dir_phrase}."

    if hazard_group == "motorcycle" or "motorcycle" in normalized or "scooter" in normalized:
        if proximity == PROXIMITY_NEAR:
            return f"Warning! Motorcycle blocking the path {dir_phrase}."
        return f"Caution! Motorcycle {dir_phrase}."

    if hazard_group == "scooter_or_bicycle" or "bicycle" in normalized:
        if proximity == PROXIMITY_NEAR:
            return f"Warning! Bicycle blocking the path {dir_phrase}."
        return f"Bicycle detected {dir_phrase}."

    if hazard_group == "pedestrian" or normalized == "person":
        if proximity == PROXIMITY_NEAR and direction == DIRECTION_CENTRE:
            return "Caution! Pedestrian directly ahead."
        if proximity == PROXIMITY_NEAR:
            return f"Pedestrian close {dir_phrase}."
        return f"Pedestrian {dir_phrase}."

    if hazard_group == "roadside_vehicle":
        if proximity == PROXIMITY_NEAR:
            return f"Warning! Vehicle close {dir_phrase}."
        return f"Vehicle {dir_phrase}."

    if proximity == PROXIMITY_NEAR and direction == DIRECTION_CENTRE:
        return "Warning! Obstacle directly ahead."
    if proximity == PROXIMITY_NEAR:
        return f"Warning! {normalized.capitalize()} blocking the path {dir_phrase}."
    return f"Notice! {normalized.capitalize()} {dir_phrase}."


def compute_alert_priority(
    hazard_group: str,
    direction: str,
    proximity: str,
) -> int:
    """Assign warning priority 1 (Critical) through 4 (General)."""
    if hazard_group in CRITICAL_HAZARD_CLASSES:
        if proximity in (PROXIMITY_NEAR, PROXIMITY_MEDIUM, PROXIMITY_UNKNOWN):
            return PRIORITY_CRITICAL
        return PRIORITY_NEARBY

    if proximity == PROXIMITY_NEAR:
        if direction == DIRECTION_CENTRE:
            return PRIORITY_CRITICAL
        return PRIORITY_NEARBY

    if proximity == PROXIMITY_MEDIUM:
        return PRIORITY_MEDIUM

    return PRIORITY_GENERAL


class AlertManager:
    """Filters, persists, deduplicates, prioritizes, and rate-limits hazard alerts."""

    def __init__(
        self,
        confidence_threshold: float = 0.40,
        cooldown_seconds: float = 4.0,
        critical_cooldown_seconds: float = 2.5,
        min_persistence_frames: int = 1,
        relevant_classes: Optional[set[str]] = None,
        class_to_hazard_group: Optional[Dict[str, str]] = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.cooldown_seconds = cooldown_seconds
        self.critical_cooldown_seconds = critical_cooldown_seconds
        self.min_persistence_frames = max(1, int(min_persistence_frames))
        self.class_to_hazard_group = (
            dict(class_to_hazard_group)
            if class_to_hazard_group is not None
            else dict(DEFAULT_COCO_TO_HAZARD_GROUP)
        )
        # If None, all classes in class_to_hazard_group (plus any unknown/custom class)
        # are allowed; if provided, only classes in relevant_classes trigger alerts.
        self.relevant_classes = relevant_classes

        self._last_alert_time: Dict[str, float] = {}
        self._persistence: Dict[Tuple[str, str], int] = {}
        self._last_seen_frame: Dict[Tuple[str, str], int] = {}
        self._frame_counter: int = 0

    def reset_state(self) -> None:
        """Clear cooldown and frame persistence history."""
        self._last_alert_time.clear()
        self._persistence.clear()
        self._last_seen_frame.clear()
        self._frame_counter = 0

    def _resolve_hazard_group(self, class_name: str) -> Optional[str]:
        key = class_name.lower().strip()
        if self.relevant_classes is not None and key not in self.relevant_classes:
            return None
        if key in self.class_to_hazard_group:
            return self.class_to_hazard_group[key]
        # Unknown/custom classes still map to generic obstacle if not filtered out
        if self.relevant_classes is None:
            return "obstacle"
        return None

    def evaluate_detections(
        self,
        detections: List[Dict],
        now: Optional[float] = None,
        ignore_cooldown: bool = False,
        ignore_persistence: bool = False,
    ) -> List[HazardAlert]:
        """Generate prioritized, deduplicated alerts from enriched detections.

        Each detection dict is expected to include:
        ``class_name``, ``confidence``, ``bbox``, ``direction``, and ``proximity``.
        """
        current_time = time.monotonic() if now is None else float(now)
        self._frame_counter += 1
        frame_idx = self._frame_counter

        seen_keys_this_frame: set[Tuple[str, str]] = set()
        candidates: Dict[str, HazardAlert] = {}

        for det in detections:
            conf = float(det.get("confidence", 0.0))
            if conf < self.confidence_threshold:
                continue

            class_name = str(det.get("class_name", "obstacle"))
            hazard_group = self._resolve_hazard_group(class_name)
            if hazard_group is None:
                continue

            direction = str(det.get("direction", DIRECTION_CENTRE))
            proximity = str(det.get("proximity", PROXIMITY_UNKNOWN))
            bbox = det.get("bbox", [0.0, 0.0, 0.0, 0.0])

            persist_key = (hazard_group, direction)
            seen_keys_this_frame.add(persist_key)

            if not ignore_persistence and self.min_persistence_frames > 1:
                last_f = self._last_seen_frame.get(persist_key, -999)
                # Allow 1 missed frame tolerance during video tracking
                if (frame_idx - last_f) <= 2:
                    self._persistence[persist_key] = self._persistence.get(persist_key, 0) + 1
                else:
                    self._persistence[persist_key] = 1
                self._last_seen_frame[persist_key] = frame_idx

                if self._persistence[persist_key] < self.min_persistence_frames:
                    continue
            else:
                self._last_seen_frame[persist_key] = frame_idx

            priority = compute_alert_priority(hazard_group, direction, proximity)
            dedup_key = f"{hazard_group}:{direction}:{proximity}"

            # Within the same frame, keep highest-confidence detection for each dedup_key
            existing = candidates.get(dedup_key)
            if existing is not None and existing.confidence >= conf:
                continue

            message = format_warning_message(
                class_name=class_name,
                hazard_group=hazard_group,
                direction=direction,
                proximity=proximity,
            )

            candidates[dedup_key] = HazardAlert(
                class_name=class_name,
                hazard_group=hazard_group,
                direction=direction,
                proximity=proximity,
                confidence=conf,
                priority=priority,
                message=message,
                dedup_key=dedup_key,
                bbox=[float(v) for v in bbox],
                timestamp=current_time,
            )

        # Decay persistence for objects absent for > 2 frames
        stale_keys = [
            k for k, last_f in self._last_seen_frame.items()
            if k not in seen_keys_this_frame and (frame_idx - last_f) > 2
        ]
        for k in stale_keys:
            self._persistence.pop(k, None)
            self._last_seen_frame.pop(k, None)

        # Apply cooldown filtering across frames
        emitted: List[HazardAlert] = []
        for dedup_key, alert in candidates.items():
            if not ignore_cooldown:
                last_t = self._last_alert_time.get(dedup_key)
                cooldown = (
                    self.critical_cooldown_seconds
                    if alert.priority == PRIORITY_CRITICAL
                    else self.cooldown_seconds
                )
                if last_t is not None and (current_time - last_t) < cooldown:
                    continue
            self._last_alert_time[dedup_key] = current_time
            emitted.append(alert)

        emitted.sort(key=lambda a: (a.priority, -a.confidence))
        return emitted

