/**
 * MOCK DATA FIXTURES — FOR UI TESTING ONLY.
 *
 * These sample records are NEVER produced by the AI detection pipeline.
 * They are only used when a developer or tester explicitly taps
 * "Simulate Mock Hazard (UI Test Only)" to preview bounding-box overlays,
 * TTS alerts, Detection Result screen, and History layout without an
 * attached ONNX/YOLO model.
 */

import { RawAIDetectionInput, mapRawDetectionToHazard } from './aiIntegration';
import { HazardDetection } from '../types/detection';

export const MOCK_UI_TEST_FRAME_SIZE = {
  width: 640,
  height: 480,
} as const;

export const MOCK_UI_TEST_DETECTIONS: RawAIDetectionInput[] = [
  {
    objectName: 'parked_motorcycle',
    confidence: 0.91,
    bbox: [430, 180, 610, 430],
    direction: 'RIGHT',
  },
  {
    objectName: 'open_manhole',
    confidence: 0.87,
    bbox: [230, 290, 410, 420],
    direction: 'CENTRE',
  },
  {
    objectName: 'pedestrian',
    confidence: 0.84,
    bbox: [40, 140, 180, 440],
    direction: 'LEFT',
  },
];

export function createMockHazardDetectionsForUITest(index = 0): HazardDetection[] {
  const sample = MOCK_UI_TEST_DETECTIONS[index % MOCK_UI_TEST_DETECTIONS.length];
  return [
    mapRawDetectionToHazard(
      sample,
      MOCK_UI_TEST_FRAME_SIZE.width,
      MOCK_UI_TEST_FRAME_SIZE.height,
      true
    ),
  ];
}

