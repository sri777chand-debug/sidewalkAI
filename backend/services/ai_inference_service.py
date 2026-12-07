"""Bridge service connecting the Flask backend to the sidewalk_ai YOLO module."""

from __future__ import annotations

import base64
from pathlib import Path
import sys
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from flask import current_app

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
SIDEWALK_AI_DIR = WORKSPACE_ROOT / "sidewalk_ai"
if str(SIDEWALK_AI_DIR) not in sys.path:
    sys.path.insert(0, str(SIDEWALK_AI_DIR))

from src.alerts import compute_alert_priority, format_warning_message  # noqa: E402
from src.detection import SidewalkDetector  # noqa: E402
from src.direction import get_direction  # noqa: E402
from src.proximity import ApproximateProximityEstimator  # noqa: E402
from src.utils import SIDEWALK_RELEVANT_COCO_CLASSES, resolve_default_model_path  # noqa: E402


class ModelLoadError(RuntimeError):
    """Raised when the YOLO detection model cannot be loaded or initialized."""


class AIInferenceService:
    """Thread-safe singleton wrapper over sidewalk_ai's SidewalkDetector."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._detector: Optional[SidewalkDetector] = None
        self._proximity = ApproximateProximityEstimator()
        self._last_error: Optional[str] = None
        self._model_path: Optional[Path] = None

    def _resolve_model_path(self) -> Path:
        exported_onnx = SIDEWALK_AI_DIR / "models" / "exported" / "sidewalk_yolo.onnx"
        if exported_onnx.exists():
            return exported_onnx
        return resolve_default_model_path()

    def ensure_loaded(self, explicit_model_path: Optional[Path] = None) -> SidewalkDetector:
        with self._lock:
            if self._detector is not None and explicit_model_path is None:
                return self._detector

            model_path = explicit_model_path or self._resolve_model_path()
            if not model_path.exists():
                self._last_error = f"Model file not found: {model_path}"
                raise ModelLoadError(self._last_error)

            try:
                allowed = None if "trained" in model_path.parts else SIDEWALK_RELEVANT_COCO_CLASSES
                detector = SidewalkDetector(
                    model_path=model_path,
                    conf_threshold=0.35,
                    allowed_classes=allowed,
                )
                self._detector = detector
                self._model_path = model_path
                self._last_error = None
                return detector
            except Exception as exc:
                self._last_error = f"Failed to load YOLO model ({model_path}): {exc}"
                raise ModelLoadError(self._last_error) from exc

    def get_status(self) -> Dict:
        return {
            "loaded": self._detector is not None,
            "model_path": str(self._model_path or self._resolve_model_path()),
            "num_classes": len(self._detector.get_class_labels()) if self._detector else 0,
            "last_error": self._last_error,
        }

    def analyze_image_bytes(
        self,
        image_bytes: bytes,
        conf_threshold: Optional[float] = None,
    ) -> Tuple[List[Dict], int, int]:
        """Decode image bytes and return standardized hazard detections."""
        if not image_bytes:
            raise ValueError("Empty image payload.")

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise ValueError("Unable to decode image bytes as JPEG/PNG.")

        frame_h, frame_w = frame.shape[:2]
        detector = self.ensure_loaded()
        raw_dets = detector.detect_frame(frame, conf_threshold=conf_threshold)

        aliases = current_app.config.get("HAZARD_TYPE_ALIASES", {})
        enriched: List[Dict] = []

        for det in raw_dets:
            raw_class = str(det["class_name"])
            normalized_key = raw_class.strip().lower()
            hazard_type = aliases.get(normalized_key, normalized_key.replace(" ", "_"))
            direction = get_direction(det["center_x"], frame_w)
            prox = self._proximity.estimate(
                bbox=det["bbox"],
                frame_width=frame_w,
                frame_height=frame_h,
                frame=frame,
            )
            priority = compute_alert_priority(hazard_type, direction, prox.level)
            warning_status = (
                "CRITICAL"
                if priority == 1
                else "WARNING"
                if priority == 2
                else "CAUTION"
            )
            warning_message = format_warning_message(
                class_name=raw_class,
                hazard_group=hazard_type,
                direction=direction,
                proximity=prox.level,
            )

            enriched.append(
                {
                    "objectName": raw_class,
                    "hazard_type": hazard_type,
                    "confidence": det["confidence"],
                    "bbox": det["bbox"],
                    "center_x": det["center_x"],
                    "center_y": det["center_y"],
                    "direction": direction,
                    "proximity": prox.level,
                    "warningStatus": warning_status,
                    "warningMessage": warning_message,
                }
            )

        return enriched, frame_w, frame_h


def decode_base64_image(data: str) -> bytes:
    """Decode raw or data-URI base64 image string into bytes."""
    cleaned = data.strip()
    if "," in cleaned and cleaned.startswith("data:"):
        cleaned = cleaned.split(",", 1)[1]
    try:
        return base64.b64decode(cleaned, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image string.") from exc


ai_inference_service = AIInferenceService()
