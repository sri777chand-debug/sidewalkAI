"""ONNX model export and desktop ONNX Runtime verification for Android deployment.

Exports the best trained YOLO checkpoint (or pretrained fallback when explicitly
requested) to ONNX format, writes class-label metadata, inspects input/output
tensor dimensions, and verifies inference + NMS postprocessing using ONNX Runtime.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.utils import EXPORTED_DIR, PRETRAINED_DIR, TRAINED_DIR, ensure_dir


def resolve_export_source(
    explicit_model: str | None,
    allow_pretrained_fallback: bool,
) -> Tuple[Path, bool]:
    """Resolve weights to export; prefer models/trained/best.pt."""
    if explicit_model:
        p = Path(explicit_model)
        if not p.exists():
            raise FileNotFoundError(f"Requested model checkpoint not found: {p}")
        return p, ("trained" in p.parts)

    best_trained = TRAINED_DIR / "best.pt"
    if best_trained.exists():
        return best_trained, True

    if not allow_pretrained_fallback:
        raise FileNotFoundError(
            f"Best trained model not found at {best_trained}. "
            "Run training/train.py first or pass --allow-pretrained to export "
            "the pretrained baseline model for mobile pipeline integration testing."
        )

    pretrained = PRETRAINED_DIR / "yolov8n.pt"
    return pretrained, False


def export_to_onnx(
    model_path: Path,
    output_path: Path,
    imgsz: int = 640,
    opset: int = 12,
    simplify: bool = True,
) -> Tuple[Path, Dict[int, str]]:
    """Export a YOLO .pt model to ONNX and save class labels JSON."""
    from ultralytics import YOLO

    ensure_dir(model_path.parent)
    ensure_dir(output_path.parent)

    model = YOLO(str(model_path))
    names = (
        {idx: str(n) for idx, n in enumerate(model.names)}
        if isinstance(model.names, list)
        else {int(k): str(v) for k, v in model.names.items()}
    )

    exported_file = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            simplify=simplify,
            dynamic=False,
        )
    )

    if exported_file.resolve() != output_path.resolve():
        shutil.move(str(exported_file), str(output_path))

    labels_path = output_path.with_name("labels.json")
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(names, f, indent=2)

    return output_path, names


def preprocess_for_onnx(image_bgr: np.ndarray, imgsz: int = 640) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Letterbox resize + RGB + [0,1] normalization + NCHW float32 tensor."""
    h, w = image_bgr.shape[:2]
    scale = min(imgsz / w, imgsz / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (imgsz - new_w) // 2
    pad_h = (imgsz - new_h) // 2
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    nchw = np.expand_dims(chw, axis=0)
    return nchw, scale, (pad_w, pad_h)


def postprocess_yolo_onnx(
    raw_output: np.ndarray,
    class_names: Dict[int, str],
    scale: float,
    pad: Tuple[int, int],
    orig_shape: Tuple[int, int],
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
) -> List[Dict]:
    """Decode Ultralytics YOLOv8/YOLO11 ONNX output [1, 4+nc, N] with NMS."""
    preds = np.squeeze(raw_output, axis=0)
    if preds.ndim != 2:
        raise ValueError(f"Unexpected ONNX output shape: {raw_output.shape}")

    # Transpose [4+nc, N] -> [N, 4+nc] when needed
    expected_features = 4 + len(class_names)
    if preds.shape[0] == expected_features and preds.shape[1] != expected_features:
        preds = preds.T
    elif preds.shape[1] != expected_features and preds.shape[0] < preds.shape[1]:
        preds = preds.T

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(class_scores)), class_ids]

    keep = confidences >= conf_threshold
    boxes_xywh = boxes_xywh[keep]
    confidences = confidences[keep]
    class_ids = class_ids[keep]

    if len(boxes_xywh) == 0:
        return []

    pad_w, pad_h = pad
    orig_h, orig_w = orig_shape
    nms_boxes = []
    for cx, cy, bw, bh in boxes_xywh:
        x1 = (cx - bw / 2.0 - pad_w) / scale
        y1 = (cy - bh / 2.0 - pad_h) / scale
        w_orig = bw / scale
        h_orig = bh / scale
        nms_boxes.append([float(x1), float(y1), float(w_orig), float(h_orig)])

    indices = cv2.dnn.NMSBoxes(
        nms_boxes,
        confidences.tolist(),
        conf_threshold,
        iou_threshold,
    )

    detections: List[Dict] = []
    if len(indices) == 0:
        return detections

    for idx in np.array(indices).flatten():
        x, y, bw, bh = nms_boxes[idx]
        x1 = max(0, int(round(x)))
        y1 = max(0, int(round(y)))
        x2 = min(orig_w, int(round(x + bw)))
        y2 = min(orig_h, int(round(y + bh)))
        cls_id = int(class_ids[idx])
        detections.append(
            {
                "class_name": class_names.get(cls_id, str(cls_id)),
                "confidence": round(float(confidences[idx]), 4),
                "bbox": [x1, y1, x2, y2],
                "center_x": int(round((x1 + x2) / 2.0)),
                "center_y": int(round((y1 + y2) / 2.0)),
            }
        )
    return detections


def verify_onnx_model(
    onnx_path: Path,
    class_names: Dict[int, str],
    imgsz: int = 640,
    test_image: str | None = None,
) -> Dict:
    """Validate ONNX graph and run desktop verification using ONNX Runtime."""
    import onnx
    import onnxruntime as ort

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]

    if test_image and Path(test_image).exists():
        img = cv2.imread(test_image)
    else:
        img = np.zeros((480, 640, 3), dtype=np.uint8)

    tensor, scale, pad = preprocess_for_onnx(img, imgsz=imgsz)
    outputs = session.run([output_meta.name], {input_meta.name: tensor})
    raw_out = outputs[0]
    detections = postprocess_yolo_onnx(
        raw_output=raw_out,
        class_names=class_names,
        scale=scale,
        pad=pad,
        orig_shape=img.shape[:2],
    )

    summary = {
        "onnx_path": str(onnx_path),
        "file_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "input_name": input_meta.name,
        "input_shape": input_meta.shape,
        "input_type": input_meta.type,
        "output_name": output_meta.name,
        "output_shape": output_meta.shape,
        "runtime_output_shape": list(raw_out.shape),
        "output_type": output_meta.type,
        "num_classes": len(class_names),
        "sample_detections": detections,
        "verified": True,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Sidewalk AI YOLO model to ONNX.")
    parser.add_argument("--model", type=str, default=None, help="Path to .pt checkpoint.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(EXPORTED_DIR / "sidewalk_yolo.onnx"),
        help="Output .onnx file path.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Android-compatible square input size.")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version.")
    parser.add_argument("--no-simplify", action="store_true", help="Disable onnxsim graph simplification.")
    parser.add_argument(
        "--allow-pretrained",
        action="store_true",
        help="Export pretrained COCO baseline if models/trained/best.pt does not exist yet.",
    )
    parser.add_argument("--test-image", type=str, default=None, help="Optional image for ONNX Runtime verification.")
    args = parser.parse_args()

    try:
        src_model, is_custom = resolve_export_source(args.model, args.allow_pretrained)
    except FileNotFoundError as exc:
        print(f"[EXPORT BLOCKED] {exc}", file=sys.stderr)
        return 1

    if not is_custom:
        print(
            "[EXPORT NOTICE] Exporting pretrained baseline model (custom trained weights "
            "not found yet). Custom classes like open_manhole/broken_sidewalk require training."
        )

    onnx_path, names = export_to_onnx(
        model_path=src_model,
        output_path=Path(args.output),
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=not args.no_simplify,
    )
    summary = verify_onnx_model(
        onnx_path=onnx_path,
        class_names=names,
        imgsz=args.imgsz,
        test_image=args.test_image,
    )

    meta_path = onnx_path.with_name("model_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

