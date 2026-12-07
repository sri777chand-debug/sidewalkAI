/**
 * Hybrid AI Engine Selector supporting:
 *  - 'auto': On-Device ONNX Runtime Mobile first, falling back to Flask /api/detect
 *  - 'onnx': On-Device ONNX Runtime Mobile only
 *  - 'backend': Flask YOLO Server (/api/detect) only
 */

import { AIInferenceMode, CameraFrameInput } from '../types/detection';
import {
  IAIDetectionEngine,
  RawAIDetectionInput,
  registerAIDetectionEngine,
} from './aiIntegration';
import { BackendYoloAIEngine } from './backendInferenceEngine';
import { OnnxMobileAIEngine } from './onnxEngine';

export class HybridSidewalkAIEngine implements IAIDetectionEngine {
  private readonly onnxEngine = new OnnxMobileAIEngine();
  private readonly backendEngine = new BackendYoloAIEngine();
  private activeDelegate: IAIDetectionEngine | null = null;
  private mode: AIInferenceMode;
  public lastError: string | null = null;

  constructor(mode: AIInferenceMode = 'auto') {
    this.mode = mode;
  }

  setMode(mode: AIInferenceMode): void {
    if (this.mode !== mode) {
      this.mode = mode;
      this.activeDelegate = null;
      this.lastError = null;
    }
  }

  get engineName(): string {
    if (this.activeDelegate) {
      return this.activeDelegate.engineName;
    }
    if (this.mode === 'onnx') {
      return this.onnxEngine.engineName;
    }
    if (this.mode === 'backend') {
      return this.backendEngine.engineName;
    }
    return 'Auto (ONNX Mobile / Flask YOLO)';
  }

  get isConnected(): boolean {
    return Boolean(this.activeDelegate?.isConnected);
  }

  get preferredInput(): 'rawBytes' | 'imageUri' {
    return this.activeDelegate?.preferredInput ?? 'imageUri';
  }

  async initialize(): Promise<void> {
    this.lastError = null;

    if (this.mode === 'onnx') {
      await this.onnxEngine.initialize();
      this.activeDelegate = this.onnxEngine;
      return;
    }

    if (this.mode === 'backend') {
      await this.backendEngine.initialize();
      this.activeDelegate = this.backendEngine;
      return;
    }

    // 'auto' mode: prefer on-device ONNX, fall back to Flask YOLO backend
    try {
      await this.onnxEngine.initialize();
      this.activeDelegate = this.onnxEngine;
      return;
    } catch (onnxErr) {
      try {
        await this.backendEngine.initialize();
        this.activeDelegate = this.backendEngine;
        return;
      } catch (backendErr) {
        this.activeDelegate = null;
        const m1 = onnxErr instanceof Error ? onnxErr.message : 'ONNX failed';
        const m2 =
          backendErr instanceof Error ? backendErr.message : 'Backend failed';
        this.lastError = `${m1} | Fallback failed: ${m2}`;
        throw new Error(this.lastError);
      }
    }
  }

  async detectFrame(frame: CameraFrameInput): Promise<RawAIDetectionInput[]> {
    if (!this.activeDelegate) {
      return [];
    }
    return this.activeDelegate.detectFrame(frame);
  }

  async dispose(): Promise<void> {
    await this.onnxEngine.dispose();
    await this.backendEngine.dispose();
    this.activeDelegate = null;
  }
}

export const sharedHybridAIEngine = new HybridSidewalkAIEngine('auto');

export function configureActiveAIEngine(mode: AIInferenceMode): IAIDetectionEngine {
  sharedHybridAIEngine.setMode(mode);
  registerAIDetectionEngine(sharedHybridAIEngine);
  return sharedHybridAIEngine;
}
