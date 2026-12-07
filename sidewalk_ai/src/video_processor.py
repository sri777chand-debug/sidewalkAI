"""Real-time video and webcam processing pipeline for Sidewalk AI.

Connects:
    OpenCV capture -> SidewalkDetector -> Direction -> ApproximateProximityEstimator
    -> AlertManager -> non-blocking VoiceAlertManager -> Annotated OpenCV Display.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.alerts import AlertManager, HazardAlert
from src.detection import SidewalkDetector
from src.direction import enrich_detection_with_direction
from src.proximity import ApproximateProximityEstimator
from src.utils import draw_region_guides, draw_status_hud, ensure_dir
from src.voice_alert import VoiceAlertManager


class SidewalkVideoProcessor:
    """Processes image frames, video files, and live webcam feeds."""

    def __init__(
        self,
        detector: SidewalkDetector,
        proximity_estimator: Optional[ApproximateProximityEstimator] = None,
        alert_manager: Optional[AlertManager] = None,
        voice_manager: Optional[VoiceAlertManager] = None,
        show_region_guides: bool = True,
    ) -> None:
        self.detector = detector
        self.proximity_estimator = proximity_estimator or ApproximateProximityEstimator()
        self.alert_manager = alert_manager or AlertManager(min_persistence_frames=2)
        self.voice_manager = voice_manager or VoiceAlertManager(enabled=True)
        self.show_region_guides = show_region_guides

    def process_frame(
        self,
        frame: np.ndarray,
        fps: float = 0.0,
        single_image_mode: bool = False,
    ) -> Tuple[np.ndarray, List[Dict], List[HazardAlert]]:
        """Run detection, direction, proximity, alert, and overlay rendering on one frame."""
        frame_h, frame_w = frame.shape[:2]
        raw_detections = self.detector.detect_frame(frame)

        enriched: List[Dict] = []
        for det in raw_detections:
            item = enrich_detection_with_direction(det, frame_width=frame_w)
            prox = self.proximity_estimator.estimate(
                bbox=item["bbox"],
                frame_width=frame_w,
                frame_height=frame_h,
                frame=frame,
            )
            item["proximity"] = prox.level
            item["proximity_details"] = prox.to_dict()
            enriched.append(item)

        alerts = self.alert_manager.evaluate_detections(
            enriched,
            ignore_cooldown=single_image_mode,
            ignore_persistence=single_image_mode,
        )

        for alert in alerts:
            self.voice_manager.enqueue_alert(alert.to_dict())

        annotated = frame.copy()
        if self.show_region_guides:
            annotated = draw_region_guides(annotated)
        annotated = self.detector.draw_detections(annotated, enriched)

        active_warning = alerts[0].message if alerts else self.voice_manager.last_message
        annotated = draw_status_hud(
            annotated,
            fps=fps,
            voice_enabled=self.voice_manager.enabled,
            active_warning=active_warning,
            detection_count=len(enriched),
        )
        return annotated, enriched, alerts

    def run_stream(
        self,
        source: Union[int, str, Path] = 0,
        display: bool = True,
        output_path: Optional[Union[str, Path]] = None,
        max_frames: Optional[int] = None,
        window_name: str = "Sidewalk AI - Obstacle & Hazard Mapper",
    ) -> Dict[str, float]:
        """Run continuous real-time detection on a webcam index or video file."""
        cap_source = int(source) if isinstance(source, int) else str(source)
        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {source}")

        writer = None
        if output_path is not None:
            out_file = Path(output_path)
            ensure_dir(out_file.parent)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            src_fps = cap.get(cv2.CAP_PROP_FPS)
            fps_out = float(src_fps) if src_fps and src_fps > 1.0 else 20.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_file), fourcc, fps_out, (width, height))

        frame_count = 0
        total_detections = 0
        total_alerts = 0
        paused = False
        last_annotated = None
        fps_ema = 0.0
        start_time = time.perf_counter()

        try:
            while True:
                if not paused:
                    t0 = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break

                    annotated, detections, alerts = self.process_frame(
                        frame, fps=fps_ema, single_image_mode=False
                    )
                    last_annotated = annotated

                    dt = max(time.perf_counter() - t0, 1e-6)
                    inst_fps = 1.0 / dt
                    fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

                    frame_count += 1
                    total_detections += len(detections)
                    total_alerts += len(alerts)

                    for alert in alerts:
                        print(f"[P{alert.priority}] {alert.message} (conf={alert.confidence:.2f})")

                    if writer is not None:
                        writer.write(annotated)

                if display and last_annotated is not None:
                    cv2.imshow(window_name, last_annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):  # q or ESC
                        break
                    if key in (ord("v"), ord("V")):
                        new_state = not self.voice_manager.enabled
                        self.voice_manager.set_enabled(new_state)
                        print(f"[VOICE] {'Enabled' if new_state else 'Disabled'}")
                    if key in (ord("p"), ord("P")):
                        paused = not paused
                        print(f"[STREAM] {'Paused' if paused else 'Resumed'}")

                if max_frames is not None and frame_count >= max_frames:
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()

        elapsed = max(time.perf_counter() - start_time, 1e-6)
        return {
            "frames_processed": frame_count,
            "total_detections": total_detections,
            "total_alerts": total_alerts,
            "avg_fps": round(frame_count / elapsed, 2),
        }

