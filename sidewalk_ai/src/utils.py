"""Shared utilities, paths, drawing helpers, and hazard capability definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np


def get_project_root() -> Path:
    """Return the root path of the ``sidewalk_ai`` project."""
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = get_project_root()
MODELS_DIR = PROJECT_ROOT / "models"
PRETRAINED_DIR = MODELS_DIR / "pretrained"
TRAINED_DIR = MODELS_DIR / "trained"
EXPORTED_DIR = MODELS_DIR / "exported"
DATASET_DIR = PROJECT_ROOT / "dataset"
TRAINING_DIR = PROJECT_ROOT / "training"

# Target 6-category sidewalk hazard taxonomy
TARGET_HAZARD_CATEGORIES: Dict[str, Dict[str, object]] = {
    "parked_motorcycle_scooter": {
        "display_name": "Parked motorcycles and scooters",
        "pretrained_status": "PARTIAL",
        "pretrained_coco_classes": ["motorcycle", "bicycle"],
        "notes": (
            "COCO detects 'motorcycle' and 'bicycle', but does not distinguish "
            "parked vs. moving vehicles or stand-up e-scooters."
        ),
    },
    "open_manhole": {
        "display_name": "Open manholes",
        "pretrained_status": "UNSUPPORTED_CUSTOM_REQUIRED",
        "pretrained_coco_classes": [],
        "notes": (
            "Not present in standard 80-class COCO pretrained YOLO weights. "
            "Requires custom dataset collection and transfer learning."
        ),
    },
    "broken_sidewalk": {
        "display_name": "Broken sidewalks",
        "pretrained_status": "UNSUPPORTED_CUSTOM_REQUIRED",
        "pretrained_coco_classes": [],
        "notes": (
            "Not present in standard 80-class COCO pretrained YOLO weights. "
            "Requires custom sidewalk surface damage annotations."
        ),
    },
    "construction_barrier": {
        "display_name": "Construction barriers",
        "pretrained_status": "UNSUPPORTED_CUSTOM_REQUIRED",
        "pretrained_coco_classes": [],
        "notes": (
            "Barricades, cones, and caution tape are not standard COCO classes. "
            "Requires custom dataset collection and transfer learning."
        ),
    },
    "roadside_obstacle": {
        "display_name": "Roadside obstacles",
        "pretrained_status": "PARTIAL",
        "pretrained_coco_classes": [
            "bench",
            "fire hydrant",
            "stop sign",
            "parking meter",
            "potted plant",
            "chair",
        ],
        "notes": (
            "Some street furniture exists in COCO (bench, fire hydrant, stop sign, "
            "parking meter), while trash bins, utility poles, and bollards require custom data."
        ),
    },
    "pedestrian_path_obstacle": {
        "display_name": "Pedestrians or objects blocking the walking path",
        "pretrained_status": "PARTIAL",
        "pretrained_coco_classes": [
            "person",
            "car",
            "truck",
            "bus",
            "dog",
            "suitcase",
            "backpack",
            "umbrella",
        ],
        "notes": (
            "COCO reliably detects 'person', vehicles, and bags/luggage; custom "
            "sidewalk-specific objects (e.g., vendor carts) benefit from fine-tuning."
        ),
    },
}

# Pretrained COCO classes directly useful as sidewalk obstacle proxy detections
SIDEWALK_RELEVANT_COCO_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "dog",
    "backpack",
    "umbrella",
    "suitcase",
    "chair",
    "potted plant",
}


def ensure_dir(path: Path) -> Path:
    """Create directory if missing and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_default_model_path() -> Path:
    """Select the best available local model (trained -> pretrained -> default name)."""
    best_trained = TRAINED_DIR / "best.pt"
    if best_trained.exists():
        return best_trained

    for candidate in ("yolov8n.pt", "yolo11n.pt"):
        local_pt = PRETRAINED_DIR / candidate
        if local_pt.exists():
            return local_pt

    return PRETRAINED_DIR / "yolov8n.pt"


def get_box_color(proximity: Optional[str], priority: Optional[int] = None) -> Tuple[int, int, int]:
    """Return BGR color for OpenCV annotation based on proximity/priority."""
    if priority == 1 or proximity == "NEAR":
        return (0, 0, 255)  # Red
    if proximity == "MEDIUM":
        return (0, 165, 255)  # Orange
    if proximity == "FAR":
        return (0, 200, 0)  # Green
    return (255, 200, 0)  # Cyan-blue for unknown


def draw_region_guides(frame: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Draw subtle LEFT | CENTRE | RIGHT vertical dividers on ``frame``."""
    h, w = frame.shape[:2]
    x_left = int(w / 3)
    x_right = int(2 * w / 3)

    overlay = frame.copy()
    cv2.line(overlay, (x_left, 0), (x_left, h), (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(overlay, (x_right, 0), (x_right, h), (200, 200, 200), 1, cv2.LINE_AA)

    cv2.putText(overlay, "LEFT", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(overlay, "CENTRE", (x_left + 12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(overlay, "RIGHT", (x_right + 12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

    return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)


def draw_status_hud(
    frame: np.ndarray,
    fps: float,
    voice_enabled: bool,
    active_warning: str = "",
    detection_count: int = 0,
) -> np.ndarray:
    """Draw FPS, voice status, and top warning banner onto the frame."""
    h, w = frame.shape[:2]
    annotated = frame.copy()

    # Bottom status bar
    bar_h = 64 if active_warning else 36
    cv2.rectangle(annotated, (0, h - bar_h), (w, h), (20, 20, 20), -1)

    voice_txt = "ON" if voice_enabled else "OFF"
    status_line = (
        f"FPS: {fps:.1f}  |  Detections: {detection_count}  |  "
        f"Voice: {voice_txt}  |  [V] Toggle Voice  [Q/ESC] Quit"
    )
    cv2.putText(
        annotated,
        status_line,
        (12, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    if active_warning:
        cv2.putText(
            annotated,
            f"ALERT: {active_warning}",
            (12, h - 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (80, 220, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated

