"""Unit tests for YOLO model loading, detection output, and bbox processing."""

from pathlib import Path
import numpy as np
import pytest

from export_model import postprocess_yolo_onnx, preprocess_for_onnx
from src.detection import SidewalkDetector
from src.proximity import (
    PROXIMITY_FAR,
    PROXIMITY_MEDIUM,
    PROXIMITY_NEAR,
    PROXIMITY_UNKNOWN,
    ApproximateProximityEstimator,
    DepthEstimatorInterface,
)
from src.utils import PRETRAINED_DIR


class _DummyDepthSensor(DepthEstimatorInterface):
    def __init__(self, distance_m: float) -> None:
        self._distance = distance_m

    def estimate_distance_meters(self, frame, bbox):
        return self._distance


def test_model_loading_and_class_inspection():
    model_path = PRETRAINED_DIR / "yolov8n.pt"
    detector = SidewalkDetector(model_path=model_path, conf_threshold=0.35)
    labels = detector.get_class_labels()

    assert isinstance(labels, dict)
    assert len(labels) == 80
    assert "person" in labels.values()
    assert "motorcycle" in labels.values()
    assert "bicycle" in labels.values()


def test_detection_output_structure_and_drawing(tmp_path: Path):
    model_path = PRETRAINED_DIR / "yolov8n.pt"
    detector = SidewalkDetector(model_path=model_path, conf_threshold=0.25)

    # Create a valid BGR image frame and run real YOLO inference
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect_frame(frame)
    assert isinstance(detections, list)

    # Verify draw_detections and structured bbox coordinate processing
    sample_detections = [
        {
            "class_name": "motorcycle",
            "confidence": 0.91,
            "bbox": [450, 200, 610, 420],
            "center_x": 530,
            "center_y": 310,
            "direction": "RIGHT",
            "proximity": "NEAR",
        }
    ]
    annotated = detector.draw_detections(frame, sample_detections)
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)

    # Verify detect_image saves annotated image cleanly
    img_in = tmp_path / "sample.png"
    img_out = tmp_path / "sample_out.png"
    import cv2

    cv2.imwrite(str(img_in), frame)
    out_dets, out_img = detector.detect_image(img_in, output_path=img_out)
    assert isinstance(out_dets, list)
    assert out_img.shape == frame.shape
    assert img_out.exists()


def test_onnx_preprocess_and_postprocess_bbox_coordinates():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    tensor, scale, pad = preprocess_for_onnx(img, imgsz=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0

    # Construct synthetic [1, 6, 2] YOLO output tensor (4 box coords + 2 classes)
    # Candidate 0: cx=320, cy=320 (letterboxed), w=100, h=100, class 1 score=0.90
    raw = np.zeros((1, 6, 2), dtype=np.float32)
    raw[0, 0, 0] = 320.0
    raw[0, 1, 0] = 320.0
    raw[0, 2, 0] = 100.0
    raw[0, 3, 0] = 100.0
    raw[0, 4, 0] = 0.05
    raw[0, 5, 0] = 0.90

    # Candidate 1: below threshold
    raw[0, 4, 1] = 0.10
    raw[0, 5, 1] = 0.10

    detections = postprocess_yolo_onnx(
        raw_output=raw,
        class_names={0: "person", 1: "motorcycle"},
        scale=scale,
        pad=pad,
        orig_shape=(480, 640),
        conf_threshold=0.5,
        iou_threshold=0.45,
    )
    assert len(detections) == 1
    det = detections[0]
    assert det["class_name"] == "motorcycle"
    assert det["confidence"] == pytest.approx(0.9, abs=1e-3)
    x1, y1, x2, y2 = det["bbox"]
    assert 0 <= x1 < x2 <= 640
    assert 0 <= y1 < y2 <= 480
    assert det["center_x"] == int(round((x1 + x2) / 2.0))
    assert det["center_y"] == int(round((y1 + y2) / 2.0))


def test_proximity_heuristic_and_depth_interface():
    est = ApproximateProximityEstimator()

    near_res = est.estimate([100, 100, 400, 400], frame_width=640, frame_height=480)
    assert near_res.level == PROXIMITY_NEAR
    assert near_res.is_calibrated is False
    assert near_res.estimated_distance_m is None

    med_res = est.estimate([200, 200, 320, 330], frame_width=640, frame_height=480)
    assert med_res.level == PROXIMITY_MEDIUM

    far_res = est.estimate([300, 200, 330, 240], frame_width=640, frame_height=480)
    assert far_res.level == PROXIMITY_FAR

    bad_res = est.estimate([100, 100, 100, 100], frame_width=640, frame_height=480)
    assert bad_res.level == PROXIMITY_UNKNOWN

    calibrated_est = ApproximateProximityEstimator(depth_estimator=_DummyDepthSensor(1.1))
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cal_res = calibrated_est.estimate([300, 200, 330, 240], 640, 480, frame=dummy_frame)
    assert cal_res.level == PROXIMITY_NEAR
    assert cal_res.is_calibrated is True
    assert cal_res.estimated_distance_m == 1.1

