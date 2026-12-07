"""Unit tests for hazard alert generation, prioritization, deduplication, and voice queue."""

import time

from src.alerts import (
    PRIORITY_CRITICAL,
    PRIORITY_GENERAL,
    PRIORITY_MEDIUM,
    PRIORITY_NEARBY,
    AlertManager,
)
from src.voice_alert import RecordingTTSBackend, VoiceAlertManager


def test_alert_generation_and_priority_ordering():
    manager = AlertManager(confidence_threshold=0.4, cooldown_seconds=5.0)
    detections = [
        {
            "class_name": "person",
            "confidence": 0.85,
            "bbox": [10, 10, 60, 100],
            "center_x": 35,
            "center_y": 55,
            "direction": "LEFT",
            "proximity": "FAR",
        },
        {
            "class_name": "motorcycle",
            "confidence": 0.91,
            "bbox": [450, 200, 620, 460],
            "center_x": 535,
            "center_y": 330,
            "direction": "RIGHT",
            "proximity": "NEAR",
        },
        {
            "class_name": "open_manhole",
            "confidence": 0.78,
            "bbox": [250, 300, 390, 410],
            "center_x": 320,
            "center_y": 355,
            "direction": "CENTRE",
            "proximity": "MEDIUM",
        },
    ]

    alerts = manager.evaluate_detections(detections, now=100.0)
    assert len(alerts) == 3

    # Open manhole in CENTRE should be Priority 1 (Critical)
    assert alerts[0].priority == PRIORITY_CRITICAL
    assert "manhole" in alerts[0].message.lower()

    # Motorcycle RIGHT NEAR should be Priority 2 (Nearby)
    assert alerts[1].priority == PRIORITY_NEARBY
    assert alerts[1].message == "Warning! Motorcycle blocking the path on your right."

    # Person LEFT FAR should be Priority 4 (General)
    assert alerts[2].priority == PRIORITY_GENERAL


def test_confidence_threshold_and_duplicate_cooldown_filtering():
    manager = AlertManager(
        confidence_threshold=0.5,
        cooldown_seconds=4.0,
        critical_cooldown_seconds=2.5,
        min_persistence_frames=1,
    )
    det_low = {
        "class_name": "motorcycle",
        "confidence": 0.30,
        "bbox": [220, 200, 420, 450],
        "direction": "CENTRE",
        "proximity": "NEAR",
    }
    assert manager.evaluate_detections([det_low], now=10.0) == []

    det_high_1 = {
        "class_name": "motorcycle",
        "confidence": 0.82,
        "bbox": [220, 200, 420, 450],
        "direction": "CENTRE",
        "proximity": "NEAR",
    }
    det_high_2 = {
        "class_name": "motorcycle",
        "confidence": 0.91,
        "bbox": [230, 200, 430, 450],
        "direction": "CENTRE",
        "proximity": "NEAR",
    }

    # Same-frame duplicate filtering keeps only 1 (highest confidence)
    first = manager.evaluate_detections([det_high_1, det_high_2], now=10.0)
    assert len(first) == 1
    assert first[0].confidence == 0.91

    # Within critical cooldown (2.5s): suppressed
    suppressed = manager.evaluate_detections([det_high_2], now=11.5)
    assert suppressed == []

    # After cooldown expires: emitted again
    second = manager.evaluate_detections([det_high_2], now=13.0)
    assert len(second) == 1


def test_frame_persistence_filtering():
    manager = AlertManager(confidence_threshold=0.4, min_persistence_frames=2)
    det = {
        "class_name": "bench",
        "confidence": 0.75,
        "bbox": [240, 220, 380, 360],
        "direction": "CENTRE",
        "proximity": "MEDIUM",
    }
    # Frame 1: not yet persistent
    assert manager.evaluate_detections([det], now=1.0) == []
    # Frame 2: persisted across 2 frames -> emits Priority 3 alert
    alerts = manager.evaluate_detections([det], now=1.1)
    assert len(alerts) == 1
    assert alerts[0].priority == PRIORITY_MEDIUM


def test_voice_alert_manager_priority_and_enable_toggle():
    backend = RecordingTTSBackend()
    voice = VoiceAlertManager(enabled=True, backend=backend, min_repeat_interval=2.0)

    try:
        # Enqueue lower priority then critical priority
        assert voice.enqueue("Person ahead", priority=4, dedup_key="p4") is True
        assert voice.enqueue("Warning! Open manhole ahead.", priority=1, dedup_key="p1") is True
        # Duplicate key immediately suppressed
        assert voice.enqueue("Warning! Open manhole ahead.", priority=1, dedup_key="p1") is False

        time.sleep(0.35)
        spoken_msgs = [msg for msg, _ in backend.spoken]
        assert "Warning! Open manhole ahead." in spoken_msgs
        assert "Person ahead" in spoken_msgs

        voice.set_enabled(False)
        assert voice.enqueue("Should not play", priority=1, dedup_key="off") is False
    finally:
        voice.shutdown()

