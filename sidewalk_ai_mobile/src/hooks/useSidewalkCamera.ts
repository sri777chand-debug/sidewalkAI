/**
 * Custom hook encapsulating rear camera permissions, GPS location retrieval,
 * Vision Camera v5 lifecycle, AI engine initialization, and real-time detection.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Linking } from 'react-native';
import {
  CameraRef,
  useCameraDevice,
  useCameraPermission,
} from 'react-native-vision-camera';
import { getActiveAIDetectionEngine } from '../ai/aiIntegration';
import { createMockHazardDetectionsForUITest } from '../ai/mockTestFixtures';
import { YOLO_INPUT_SIZE } from '../ai/yoloPostprocess';
import { GpsCoordinates } from '../services/backendApiService';
import { processCameraFrame } from '../services/cameraService';
import { getCurrentGpsCoordinates } from '../services/locationService';
import { appendDetectionHistory } from '../services/storageService';
import { voiceAlertService } from '../services/ttsService';
import {
  AppSettings,
  CameraFrameInput,
  DetectionEngineStatus,
  HazardDetection,
} from '../types/detection';

const SNAPSHOT_INTERVAL_MS = 950;
const GPS_REFRESH_INTERVAL_MS = 6000;

export function useSidewalkCamera(settings: AppSettings) {
  const cameraRef = useRef<CameraRef | null>(null);
  const { hasPermission, requestPermission } = useCameraPermission();
  const rearDevice = useCameraDevice('back');

  const [isDetecting, setIsDetecting] = useState(false);
  const [status, setStatus] = useState<DetectionEngineStatus>('IDLE');
  const [detections, setDetections] = useState<HazardDetection[]>([]);
  const [latestDetection, setLatestDetection] = useState<HazardDetection | null>(null);
  const [permissionDeniedExplicitly, setPermissionDeniedExplicitly] = useState(false);
  const [engineError, setEngineError] = useState<string | null>(null);
  const [engineName, setEngineName] = useState<string>(
    () => getActiveAIDetectionEngine().engineName
  );
  const [engineConnected, setEngineConnected] = useState<boolean>(
    () => getActiveAIDetectionEngine().isConnected
  );
  const [gpsCoords, setGpsCoords] = useState<GpsCoordinates | null>(null);
  const [gpsStatusMessage, setGpsStatusMessage] = useState<string>(
    'GPS: Waiting for permission'
  );
  const [mockCycleIndex, setMockCycleIndex] = useState(0);

  const gpsRef = useRef<GpsCoordinates | null>(null);
  const lastGpsReadRef = useRef<number>(0);

  const refreshGps = useCallback(async (requestIfNeeded: boolean) => {
    const res = await getCurrentGpsCoordinates(requestIfNeeded);
    if (res.coords) {
      gpsRef.current = res.coords;
      setGpsCoords(res.coords);
      setGpsStatusMessage(
        `GPS: ${res.coords.latitude.toFixed(5)}, ${res.coords.longitude.toFixed(5)}`
      );
      lastGpsReadRef.current = Date.now();
    } else {
      setGpsStatusMessage(res.errorMessage ?? 'GPS unavailable');
    }
    return res.coords;
  }, []);

  const handleRequestPermission = useCallback(async () => {
    const granted = await requestPermission();
    setPermissionDeniedExplicitly(!granted);
    if (!granted) {
      setStatus('PERMISSION_DENIED');
    } else if (!rearDevice) {
      setStatus('CAMERA_UNAVAILABLE');
    } else {
      setStatus('IDLE');
    }
    await refreshGps(true);
    return granted;
  }, [rearDevice, refreshGps, requestPermission]);

  const openSystemSettings = useCallback(() => {
    Linking.openSettings().catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!hasPermission) {
      setStatus(permissionDeniedExplicitly ? 'PERMISSION_DENIED' : 'IDLE');
    } else if (!rearDevice) {
      setStatus('CAMERA_UNAVAILABLE');
    }
  }, [hasPermission, permissionDeniedExplicitly, rearDevice]);

  // Real-time frame capture loop delegating to active IAIDetectionEngine
  useEffect(() => {
    if (!isDetecting || !hasPermission || !rearDevice) {
      return;
    }

    let cancelled = false;
    let busy = false;
    let timer: ReturnType<typeof setInterval> | null = null;
    const active = getActiveAIDetectionEngine();

    const startLoop = async () => {
      try {
        await active.initialize();
        if (cancelled) {
          return;
        }
        setEngineError(null);
        setEngineName(active.engineName);
        setEngineConnected(active.isConnected);
        setStatus('SCANNING');
      } catch (err) {
        if (cancelled) {
          return;
        }
        const msg =
          err instanceof Error ? err.message : 'AI model failed to initialize.';
        setEngineError(msg);
        setEngineName(active.engineName);
        setEngineConnected(false);
        setStatus('MODEL_LOAD_ERROR');
        return;
      }

      timer = setInterval(async () => {
        if (cancelled || busy || !cameraRef.current) {
          return;
        }
        busy = true;
        try {
          if (Date.now() - lastGpsReadRef.current > GPS_REFRESH_INTERVAL_MS) {
            await refreshGps(false);
          }

          const snapshot = await cameraRef.current.takeSnapshot();
          let frameInput: CameraFrameInput;

          if (active.preferredInput === 'rawBytes') {
            const resized = await snapshot.resizeAsync(
              YOLO_INPUT_SIZE,
              YOLO_INPUT_SIZE
            );
            const rawData = await resized.toRawPixelDataAsync();
            frameInput = {
              width: snapshot.width,
              height: snapshot.height,
              pixelFormat: rawData.pixelFormat === 'RGB' ? 'rgb' : 'rgba',
              timestampMs: Date.now(),
              rotationDegrees: 0,
              rawBytes: new Uint8Array(rawData.buffer),
            };
          } else {
            const tempPath = await snapshot.saveToTemporaryFileAsync('jpg', 75);
            frameInput = {
              width: snapshot.width,
              height: snapshot.height,
              pixelFormat: 'jpeg',
              timestampMs: Date.now(),
              rotationDegrees: 0,
              imageUri: `file://${tempPath}`,
            };
          }

          const outcome = await processCameraFrame(
            frameInput,
            settings,
            gpsRef.current
          );
          if (cancelled) {
            return;
          }
          setEngineName(outcome.engineName);
          setEngineConnected(outcome.engineConnected);
          setDetections(outcome.detections);
          if (outcome.primaryAlert) {
            setLatestDetection(outcome.primaryAlert);
            setStatus('OBSTACLE_DETECTED');
          } else {
            setStatus('SCANNING');
          }
        } catch {
          // Ignore transient frame capture errors while camera settles
        } finally {
          busy = false;
        }
      }, SNAPSHOT_INTERVAL_MS);
    };

    startLoop();

    return () => {
      cancelled = true;
      if (timer) {
        clearInterval(timer);
      }
    };
  }, [hasPermission, isDetecting, rearDevice, refreshGps, settings]);

  const startDetection = useCallback(async () => {
    if (!hasPermission) {
      const granted = await handleRequestPermission();
      if (!granted) {
        return;
      }
    } else {
      await refreshGps(true);
    }

    setEngineError(null);
    setIsDetecting(true);
    await voiceAlertService.speakAnnouncement('Detection started.', settings);
  }, [handleRequestPermission, hasPermission, refreshGps, settings]);

  const stopDetection = useCallback(async () => {
    setIsDetecting(false);
    setDetections([]);
    setStatus('IDLE');
    await voiceAlertService.stop();
  }, []);

  /**
   * Explicitly triggered UI-testing helper that injects clearly tagged
   * MOCK DATA so layout, bounding-box overlays, TTS, and History can be tested
   * without an active camera/AI stream.
   */
  const triggerMockUITest = useCallback(async () => {
    const mocks = createMockHazardDetectionsForUITest(mockCycleIndex);
    setMockCycleIndex((prev) => prev + 1);
    setDetections(mocks);
    if (mocks[0]) {
      const item: HazardDetection = {
        ...mocks[0],
        latitude: gpsRef.current?.latitude,
        longitude: gpsRef.current?.longitude,
        backendSyncStatus: 'mock_skipped',
      };
      setLatestDetection(item);
      setStatus('OBSTACLE_DETECTED');
      await appendDetectionHistory([item]);
      await voiceAlertService.speakAlert(
        `Mock test alert. ${item.warningMessage}`,
        item.warningStatus,
        settings,
        `mock:${item.id}`
      );
    }
  }, [mockCycleIndex, settings]);

  return {
    cameraRef,
    rearDevice,
    hasPermission,
    permissionDeniedExplicitly,
    isDetecting,
    status,
    detections,
    latestDetection,
    engineName,
    engineConnected,
    engineError,
    gpsCoords,
    gpsStatusMessage,
    handleRequestPermission,
    openSystemSettings,
    startDetection,
    stopDetection,
    triggerMockUITest,
  };
}
