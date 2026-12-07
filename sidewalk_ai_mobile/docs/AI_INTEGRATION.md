# Connecting an External AI Detection Module to Sidewalk AI Mobile

The mobile application keeps **UI screens**, **rear camera capture**, and **AI obstacle inference** strictly decoupled.

---

## 1. Architecture Separation

```text
LiveCameraScreen (UI)
   │
   ▼
useSidewalkCamera (React Hook: permissions, rear camera, Start/Stop)
   │  CameraFrameInput
   ▼
cameraService.ts (processCameraFrame)
   │  Calls active IAIDetectionEngine
   ▼
IAIDetectionEngine (src/ai/aiIntegration.ts)  ◄── Plug in ONNX / TFLite / API here
   │  RawAIDetectionInput[]
   ▼
mapRawDetectionToHazard -> DetectionOverlay + DirectionIndicator + TTS + History
```

---

## 2. Interface Contract (`src/ai/aiIntegration.ts`)

Any AI module must implement `IAIDetectionEngine`:

```ts
export interface CameraFrameInput {
  width: number;
  height: number;
  pixelFormat: 'rgb' | 'rgba' | 'yuv_420_888' | 'jpeg';
  timestampMs: number;
  rotationDegrees: 0 | 90 | 180 | 270;
  rawBytes?: Uint8Array;
  imageUri?: string;
}

export interface RawAIDetectionInput {
  objectName: string;              // e.g. "motorcycle", "open_manhole"
  confidence: number;              // 0.0 to 1.0
  bbox: [number, number, number, number]; // [x1, y1, x2, y2] in source pixels
  direction?: 'LEFT' | 'CENTRE' | 'RIGHT'; // Optional; auto-computed if omitted
}

export interface IAIDetectionEngine {
  readonly engineName: string;
  readonly isConnected: boolean;
  initialize(): Promise<void>;
  detectFrame(frame: CameraFrameInput): Promise<RawAIDetectionInput[]>;
  dispose(): Promise<void>;
}
```

---

## 3. Step-by-Step: Connecting `sidewalk_yolo.onnx` (from `../sidewalk_ai/models/exported/`)

1. Install `onnxruntime-react-native`:
   ```bash
   npx expo install onnxruntime-react-native
   ```
2. Copy `../sidewalk_ai/models/exported/sidewalk_yolo.onnx` and `labels.json` into the mobile app assets/Android assets folder.
3. Implement `OnnxSidewalkEngine implements IAIDetectionEngine`:
   - In `initialize()`: load the `InferenceSession` and `labels.json`.
   - In `detectFrame(frame)`:
     - Letterbox resize `frame` to `640x640`, convert to RGB `float32` normalized to `[0, 1]` in `[1, 3, 640, 640]` NCHW layout.
     - Run ONNX Runtime inference to obtain `[1, 4 + nc, 8400]`.
     - Apply confidence filtering + IoU NMS and map coordinates back to `[frame.width, frame.height]`.
     - Return `RawAIDetectionInput[]`.
4. Register the engine once at startup (e.g., in `App.tsx` or a bootstrap module):
   ```ts
   import { registerAIDetectionEngine } from './src/ai/aiIntegration';
   import { OnnxSidewalkEngine } from './src/ai/onnxSidewalkEngine';

   registerAIDetectionEngine(new OnnxSidewalkEngine());
   ```

No changes to `HomeScreen`, `LiveCameraScreen`, `DetectionOverlay`, `DetectionResultScreen`, `SettingsScreen`, or `HistoryScreen` are needed.

---

## 4. Mock Data Policy

- `UnconnectedAIDetectionEngine` is active by default and returns `[]` (no fabricated detections).
- `src/ai/mockTestFixtures.ts` is invoked **only** when the user/tester taps **"Simulate Mock Hazard (UI Test Only)"** on `LiveCameraScreen`, and every generated item carries `isMockData: true` with visible `[MOCK]` badges.

