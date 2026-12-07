"""Main entry point for Sidewalk AI - Real-Time Sidewalk Hazard & Accessibility Mapper.

Supports:
    1. Image detection mode:   python app.py --mode image --source path/to/image.jpg
    2. Video detection mode:   python app.py --mode video --source path/to/video.mp4
    3. Webcam detection mode:  python app.py --mode webcam --camera-id 0
    4. Class inspection mode:  python app.py --inspect-classes
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional

import cv2

from src.alerts import AlertManager
from src.detection import SidewalkDetector
from src.proximity import ApproximateProximityEstimator
from src.utils import (
    SIDEWALK_RELEVANT_COCO_CLASSES,
    TARGET_HAZARD_CATEGORIES,
    ensure_dir,
    resolve_default_model_path,
)
from src.video_processor import SidewalkVideoProcessor
from src.voice_alert import VoiceAlertManager


def print_model_class_report(detector: SidewalkDetector) -> None:
    """Print actual loaded YOLO class labels and compare against target hazards."""
    labels = detector.get_class_labels()
    print(f"\nLoaded model: {detector.model_path}")
    print(f"Total model classes: {len(labels)}")
    print("Actual class labels:")
    formatted = ", ".join(f"{idx}:{name}" for idx, name in sorted(labels.items()))
    print(f"  {formatted}\n")

    available_set = {name.lower() for name in labels.values()}
    print("Target 6-Category Sidewalk Hazard Capability Matrix:")
    for key, info in TARGET_HAZARD_CATEGORIES.items():
        coco_matches = [
            c for c in info["pretrained_coco_classes"] if c.lower() in available_set
        ]
        custom_present = key.lower() in available_set
        status = "IMPLEMENTED (CUSTOM)" if custom_present else info["pretrained_status"]
        print(f"  - {info['display_name']} [{key}]: {status}")
        if coco_matches:
            print(f"      Matched pretrained classes: {coco_matches}")
        print(f"      Note: {info['notes']}")
    print()


def run_image_mode(
    processor: SidewalkVideoProcessor,
    image_path: Path,
    output_path: Optional[Path],
    display: bool,
) -> int:
    if not image_path.exists():
        print(f"Error: Image file not found: {image_path}", file=sys.stderr)
        return 1

    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Error: Unable to read image: {image_path}", file=sys.stderr)
        return 1

    annotated, detections, alerts = processor.process_frame(
        frame, fps=0.0, single_image_mode=True
    )

    print(f"Image: {image_path} | Detections: {len(detections)} | Alerts: {len(alerts)}")
    for det in detections:
        print(
            f"  - {det['class_name']} (conf={det['confidence']:.2f}) "
            f"| dir={det['direction']} | prox={det['proximity']} | bbox={det['bbox']}"
        )
    for alert in alerts:
        print(f"  [ALERT P{alert.priority}] {alert.message}")

    if output_path is not None:
        ensure_dir(output_path.parent)
        cv2.imwrite(str(output_path), annotated)
        print(f"Saved annotated output to: {output_path}")

    if display:
        cv2.imshow("Sidewalk AI - Image Detection", annotated)
        print("Press any key or Q/ESC in the image window to exit...")
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key != 255:
                break
            if cv2.getWindowProperty("Sidewalk AI - Image Detection", cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sidewalk AI - Real-Time Sidewalk Hazard & Accessibility Mapper"
    )
    parser.add_argument(
        "--mode",
        choices=["image", "video", "webcam"],
        default="webcam",
        help="Execution mode (default: webcam).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Path to input image or video file for image/video modes.",
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=0,
        help="Webcam device index for webcam mode (default: 0).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(resolve_default_model_path()),
        help="Path to YOLO .pt or .onnx model weights.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Detection confidence threshold (default: 0.35).",
    )
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="Detect all model classes instead of filtering to sidewalk-relevant classes.",
    )
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="Disable pyttsx3 voice warnings.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening an OpenCV window.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output image/video path to save annotated results.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional max frame limit for video/webcam runs.",
    )
    parser.add_argument(
        "--inspect-classes",
        action="store_true",
        help="Inspect loaded model class labels and exit.",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    allowed = None if args.all_classes else SIDEWALK_RELEVANT_COCO_CLASSES
    # If using a custom trained model, do not restrict to COCO class names
    model_path = Path(args.model)
    if "trained" in model_path.parts:
        allowed = None

    detector = SidewalkDetector(
        model_path=model_path,
        conf_threshold=args.conf,
        allowed_classes=allowed,
    )

    if args.inspect_classes:
        print_model_class_report(detector)
        return 0

    voice_manager = VoiceAlertManager(enabled=not args.no_voice)
    alert_manager = AlertManager(
        confidence_threshold=args.conf,
        min_persistence_frames=1 if args.mode == "image" else 2,
    )
    processor = SidewalkVideoProcessor(
        detector=detector,
        proximity_estimator=ApproximateProximityEstimator(),
        alert_manager=alert_manager,
        voice_manager=voice_manager,
    )

    try:
        if args.mode == "image":
            if not args.source:
                parser.error("--source is required when --mode image")
            return run_image_mode(
                processor=processor,
                image_path=Path(args.source),
                output_path=Path(args.output) if args.output else None,
                display=not args.no_display,
            )

        if args.mode == "video":
            if not args.source:
                parser.error("--source is required when --mode video")
            summary = processor.run_stream(
                source=Path(args.source),
                display=not args.no_display,
                output_path=Path(args.output) if args.output else None,
                max_frames=args.max_frames,
            )
            print(f"Video processing complete: {summary}")
            return 0

        # Webcam mode
        print("Starting webcam detection. Controls: [Q / ESC] Quit | [V] Toggle Voice | [P] Pause")
        summary = processor.run_stream(
            source=args.camera_id,
            display=not args.no_display,
            output_path=Path(args.output) if args.output else None,
            max_frames=args.max_frames,
        )
        print(f"Webcam session ended: {summary}")
        return 0
    finally:
        voice_manager.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())

