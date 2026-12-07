import assert from 'node:assert/strict';
import test from 'node:test';
import {
  UnconnectedAIDetectionEngine,
  buildHazardWarning,
  computeApproximateProximity,
  computeHazardDirection,
  mapRawDetectionToHazard,
  normalizeHazardCategory,
} from '../src/ai/aiIntegration';
import { createMockHazardDetectionsForUITest } from '../src/ai/mockTestFixtures';
import {
  pixelBufferToYoloTensor,
  postprocessYoloOnnxOutput,
} from '../src/ai/yoloPostprocess';

test('computeHazardDirection classifies LEFT, CENTRE, and RIGHT accurately', () => {
  assert.equal(computeHazardDirection([10, 10, 100, 100], 600), 'LEFT');
  assert.equal(computeHazardDirection([210, 10, 350, 100], 600), 'CENTRE');
  assert.equal(computeHazardDirection([450, 10, 580, 100], 600), 'RIGHT');
});

test('normalizeHazardCategory aligns COCO & custom labels with backend taxonomy', () => {
  assert.equal(normalizeHazardCategory('motorcycle'), 'parked_two_wheeler');
  assert.equal(normalizeHazardCategory('person'), 'pedestrian_path_obstacle');
  assert.equal(normalizeHazardCategory('backpack'), 'pedestrian_path_obstacle');
  assert.equal(normalizeHazardCategory('fire hydrant'), 'roadside_obstacle');
  assert.equal(normalizeHazardCategory('open_manhole'), 'open_manhole');
  assert.equal(normalizeHazardCategory('broken_sidewalk'), 'broken_sidewalk');
  assert.equal(normalizeHazardCategory('unknown_item'), 'other_obstacle');
});

test('computeApproximateProximity & buildHazardWarning assign priority and text', () => {
  assert.equal(computeApproximateProximity([100, 100, 400, 400], 640, 480), 'NEAR');
  assert.equal(computeApproximateProximity([200, 200, 320, 330], 640, 480), 'MEDIUM');
  assert.equal(computeApproximateProximity([300, 200, 320, 230], 640, 480), 'FAR');

  const warn = buildHazardWarning('open_manhole', [260, 260, 380, 360], 640, 480, 'CENTRE');
  assert.equal(warn.warningStatus, 'CRITICAL');
  assert.match(warn.warningMessage, /open manhole directly ahead/i);
});

test('pixelBufferToYoloTensor produces normalized NCHW float32 tensor', () => {
  const rgba = new Uint8Array([255, 128, 0, 255, 0, 255, 128, 255]);
  const tensor = pixelBufferToYoloTensor(rgba, 2, 1, 'rgba');
  assert.equal(tensor.length, 6);
  // R plane: [1.0, 0.0], G plane: [~0.5, 1.0], B plane: [0.0, ~0.5]
  assert.ok(Math.abs(tensor[0] - 1.0) < 1e-5);
  assert.ok(Math.abs(tensor[1] - 0.0) < 1e-5);
  assert.ok(Math.abs(tensor[3] - 1.0) < 1e-5);
});

test('postprocessYoloOnnxOutput decodes [1, 4+nc, N] and applies NMS', () => {
  // 2 classes: 0=person, 1=motorcycle -> 6 rows, 3 anchors
  const labels = { '0': 'person', '1': 'motorcycle' };
  const numAnchors = 3;
  const out = new Float32Array(6 * numAnchors);

  // Anchor 0: motorcycle center right, conf=0.92
  out[0 * numAnchors + 0] = 500;
  out[1 * numAnchors + 0] = 320;
  out[2 * numAnchors + 0] = 160;
  out[3 * numAnchors + 0] = 220;
  out[4 * numAnchors + 0] = 0.02;
  out[5 * numAnchors + 0] = 0.92;

  // Anchor 1: overlapping duplicate motorcycle box, lower conf=0.75 (should be NMS-suppressed)
  out[0 * numAnchors + 1] = 505;
  out[1 * numAnchors + 1] = 322;
  out[2 * numAnchors + 1] = 158;
  out[3 * numAnchors + 1] = 218;
  out[4 * numAnchors + 1] = 0.03;
  out[5 * numAnchors + 1] = 0.75;

  // Anchor 2: low-confidence noise
  out[4 * numAnchors + 2] = 0.1;
  out[5 * numAnchors + 2] = 0.1;

  const dets = postprocessYoloOnnxOutput(out, [1, 6, 3], labels, 640, 480, 0.35, 0.45, 640);
  assert.equal(dets.length, 1);
  assert.equal(dets[0].objectName, 'motorcycle');
  assert.equal(dets[0].hazardCategory, 'parked_two_wheeler');
  assert.ok(dets[0].confidence > 0.9);

  const mapped = mapRawDetectionToHazard(dets[0], 640, 480, false);
  assert.equal(mapped.direction, 'RIGHT');
  assert.equal(mapped.isMockData, false);
});

test('UnconnectedAIDetectionEngine never fabricates detections and mock fixtures are tagged', async () => {
  const engine = new UnconnectedAIDetectionEngine();
  assert.equal(engine.isConnected, false);
  const res = await engine.detectFrame({
    width: 640,
    height: 480,
    pixelFormat: 'jpeg',
    timestampMs: Date.now(),
    rotationDegrees: 0,
  });
  assert.deepEqual(res, []);

  const mocks = createMockHazardDetectionsForUITest(0);
  assert.equal(mocks.length, 1);
  assert.equal(mocks[0].isMockData, true);
});
