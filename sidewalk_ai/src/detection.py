"""YOLO object detection module for Sidewalk AI.

Supports loading Ultralytics YOLO models (.pt or exported .onnx), inspecting
actual class labels, running inference on images/video frames/webcam streams,
drawing bounding boxes + labels + confidence scores, and returning structured
detection dictionaries.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Union

import cv2
import numpy as np

from src.utils import PRETRAINED_DIR, ensure_dir, get_box_color


class SidewalkDetector:
    """Wrapper around Ultralytics YOLO for sidewalk obstacle detection."""

    def __init__(
        self,
        model_path: Union[str, Path] = PRETRAINED_DIR / "yolov8n.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: Optional[str] = None,
        allowed_classes: Optional[Iterable[str]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = device
        self.allowed_classes: Optional[Set[str]] = (
            {c.lower().strip() for c in allowed_classes}
            if allowed_classes is not None
            else None
        )

        self.model = self._load_model(self.model_path)
        self.class_names: Dict[int, str] = self._extract_class_names()

    @staticmethod
    def _load_model(model_path: Path):
        """Load a YOLO model from local path or trigger pretrained download."""
        from ultralytics import YOLO

        ensure_dir(model_path.parent)
        # Passing the full path tells Ultralytics where to save if downloading
        # standard weights like yolov8n.pt / yolo11n.pt.
        if model_path.suffix.lower() == ".onnx":
            return YOLO(str(model_path), task="detect")
        return YOLO(str(model_path))

    def _extract_class_names(self) -> Dict[int, str]:
        names = getattr(self.model, "names", {})
        if isinstance(names, list):
            return {idx: str(name) for idx, name in enumerate(names)}
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        return {}

    def get_class_labels(self) -> Dict[int, str]:
        """Return the loaded model's actual ``{class_id: class_name}`` mapping."""
        return dict(self.class_names)

    def detect_frame(
        self,
        frame: np.ndarray,
        conf_threshold: Optional[float] = None,
    ) -> List[Dict]:
        """Run YOLO inference on a single BGR OpenCV frame.

        Returns a list of structured detections:
            {
                "class_name": "motorcycle",
                "confidence": 0.91,
                "bbox": [x1, y1, x2, y2],
                "center_x": 320,
                "center_y": 240
            }
        """
        if frame is None or frame.size == 0:
            return []

        conf = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        predict_kwargs = {
            "source": frame,
            "conf": conf,
            "iou": self.iou_threshold,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device:
            predict_kwargs["device"] = self.device

        results = self.model.predict(**predict_kwargs)
        detections: List[Dict] = []

        if not results:
            return detections

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_list = boxes.xyxy.cpu().numpy()
        conf_list = boxes.conf.cpu().numpy()
        cls_list = boxes.cls.cpu().numpy().astype(int)

        for xyxy, score, cls_id in zip(xyxy_list, conf_list, cls_list):
            class_name = self.class_names.get(int(cls_id), str(cls_id))
            if (
                self.allowed_classes is not None
                and class_name.lower().strip() not in self.allowed_classes
            ):
                continue

            x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy]
            center_x = int(round((x1 + x2) / 2.0))
            center_y = int(round((y1 + y2) / 2.0))

            detections.append(
                {
                    "class_name": class_name,
                    "confidence": round(float(score), 4),
                    "bbox": [x1, y1, x2, y2],
                    "center_x": center_x,
                    "center_y": center_y,
                }
            )

        return detections

    def detect_image(
        self,
        image_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        draw: bool = True,
    ) -> tuple[List[Dict], np.ndarray]:
        """Load an image from disk, detect objects, and optionally annotate/save."""
        img_path = Path(image_path)
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        frame = cv2.imread(str(img_path))
        if frame is None:
            raise ValueError(f"Failed to decode image file: {img_path}")

        detections = self.detect_frame(frame)
        annotated = self.draw_detections(frame, detections) if draw else frame.copy()

        if output_path is not None:
            out_path = Path(output_path)
            ensure_dir(out_path.parent)
            cv2.imwrite(str(out_path), annotated)

        return detections, annotated

    @staticmethod
    def draw_detections(
        frame: np.ndarray,
        detections: List[Dict],
    ) -> np.ndarray:
        """Draw bounding boxes, class names, confidence, direction, and proximity."""
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            class_name = det.get("class_name", "object")
            conf = float(det.get("confidence", 0.0))
            direction = det.get("direction")
            proximity = det.get("proximity")

            color = get_box_color(proximity=proximity)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            parts = [f"{class_name} {conf:.2f}"]
            if direction:
                parts.append(direction)
            if proximity:
                parts.append(proximity)
            label = " | ".join(parts)

            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            label_y1 = max(0, y1 - text_h - baseline - 6)
            label_y2 = max(text_h + baseline + 6, y1)
            cv2.rectangle(
                annotated,
                (x1, label_y1),
                (x1 + text_w + 8, label_y2),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 4, label_y2 - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cx = int(det.get("center_x", (x1 + x2) / 2))
            cy = int(det.get("center_y", (y1 + y2) / 2))
            cv2.circle(annotated, (cx, cy), 4, color, -1)

        return annotated

