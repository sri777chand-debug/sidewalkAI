# React Native Android Inference Interface Specification

This document defines the data contracts between the React Native camera frame pipeline, the ONNX Runtime inference wrapper, and the Sidewalk AI hazard warning / TTS layer.

---

## 1. Camera Frame Input Contract

```ts
export interface CameraFrameInput {
  /** Frame width in pixels */
  width: number;
  /** Frame height in pixels */
  height: number;
  /** Pixel encoding from camera frame processor */
  pixelFormat: 'rgb' | 'rgba' | 'yuv_420_888';
  /** Monotonic capture timestamp in milliseconds */
  timestampMs: number;
  /** Device orientation / rotation degrees clockwise (0, 90, 180, 270) */
  rotationDegrees: 0 | 90 | 180 | 270;
  /** Raw byte buffer or native frame handle */
  data: Uint8Array;
}
```

---

## 2. Model Inference Output Contract (Matches Python `src/detection.py`)

```ts
export interface RawDetection {
  /** Class label resolved from models/exported/labels.json */
  class_name: string;
  /** Post-NMS confidence score in [0.0, 1.0] */
  confidence: number;
  /** Pixel coordinates [x1, y1, x2, y2] in original frame space */
  bbox: [number, number, number, number];
  /** Horizontal bbox center: (x1 + x2) / 2 */
  center_x: number;
  /** Vertical bbox center: (y1 + y2) / 2 */
  center_y: number;
}
```

---

## 3. Enriched Hazard & Alert Contract (Matches `direction.py`, `proximity.py`, `alerts.py`)

```ts
export type Direction = 'LEFT' | 'CENTRE' | 'RIGHT';
export type ProximityLevel = 'NEAR' | 'MEDIUM' | 'FAR' | 'UNKNOWN';
export type AlertPriority = 1 | 2 | 3 | 4; // 1 = Critical, 4 = General

export interface SidewalkHazardDetection extends RawDetection {
  /** Horizontal region relative to pedestrian heading */
  direction: Direction;
  /** Approximate proximity category (2D bbox heuristic unless depth sensor attached) */
  proximity: ProximityLevel;
  /** True only when backed by ARCore Depth / ToF / calibrated depth model */
  is_calibrated_distance: boolean;
  /** Metric distance in meters, or null when uncalibrated */
  estimated_distance_m: number | null;
}

export interface HazardAlertPayload {
  class_name: string;
  hazard_group: string;
  direction: Direction;
  proximity: ProximityLevel;
  confidence: number;
  priority: AlertPriority;
  /** Ready-to-speak warning sentence for Android TextToSpeech */
  message: string;
  /** Key used for cooldown and duplicate filtering */
  dedup_key: string;
  bbox: [number, number, number, number];
  timestamp_ms: number;
}
```

---

## 4. Inference & Alert Service Interface

```ts
export interface SidewalkInferenceService {
  /** Load ONNX model and labels.json from Android assets */
  initialize(modelAssetPath: string, labelsAssetPath: string): Promise<void>;

  /** Run preprocessing -> ONNX Runtime -> NMS on a single camera frame */
  detectFrame(frame: CameraFrameInput): Promise<RawDetection[]>;

  /** Attach direction + approximate proximity + priority alerts */
  analyzeFrame(frame: CameraFrameInput): Promise<{
    detections: SidewalkHazardDetection[];
    alerts: HazardAlertPayload[];
    inferenceTimeMs: number;
  }>;

  /** Release ONNX Runtime session resources */
  dispose(): Promise<void>;
}
```

---

## 5. Reference Logic Parity with Python Backend

To keep Android behavior identical to the Python prototype:

1. **Direction (`src/direction.py`)**:
   - `center_x < frameWidth / 3` -> `'LEFT'`
   - `center_x < (2 * frameWidth) / 3` -> `'CENTRE'`
   - otherwise -> `'RIGHT'`
2. **Approximate Proximity (`src/proximity.py`)**:
   - `areaRatio = ((x2 - x1) * (y2 - y1)) / (frameWidth * frameHeight)`
   - `heightRatio = (y2 - y1) / frameHeight`
   - `NEAR` if `areaRatio >= 0.12 || heightRatio >= 0.45`
   - `MEDIUM` if `areaRatio >= 0.03 || heightRatio >= 0.22`
   - `FAR` otherwise (`UNKNOWN` if invalid bbox)
   - Never surface exact meter distances to the user unless ARCore Depth API / calibrated depth is explicitly enabled.
3. **Alert Filtering (`src/alerts.py`)**:
   - Confidence threshold: `>= 0.40`
   - Persistence across frames: `>= 2` frames in live camera mode
   - Cooldown: `2500 ms` for Priority 1 (`CRITICAL`), `4000 ms` for Priority 2–4
   - Deduplicate by `${hazard_group}:${direction}:${proximity}`
4. **Voice Dispatch (`android.speech.tts.TextToSpeech`)**:
   - `priority === 1` -> `QUEUE_FLUSH`
   - `priority > 1` -> `QUEUE_ADD`

---

## 6. Example End-to-End JSON Payload

```json
{
  "detections": [
    {
      "class_name": "motorcycle",
      "confidence": 0.91,
      "bbox": [450, 200, 610, 420],
      "center_x": 530,
      "center_y": 310,
      "direction": "RIGHT",
      "proximity": "NEAR",
      "is_calibrated_distance": false,
      "estimated_distance_m": null
    }
  ],
  "alerts": [
    {
      "class_name": "motorcycle",
      "hazard_group": "motorcycle",
      "direction": "RIGHT",
      "proximity": "NEAR",
      "confidence": 0.91,
      "priority": 2,
      "message": "Warning! Motorcycle blocking the path on your right.",
      "dedup_key": "motorcycle:RIGHT:NEAR",
      "bbox": [450, 200, 610, 420],
      "timestamp_ms": 1733471098123
    }
  ],
  "inferenceTimeMs": 38.4
}
```

