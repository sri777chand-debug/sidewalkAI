"""Model evaluation script for Sidewalk AI.

Computes and saves Precision, Recall, mAP@50, mAP@50-95, and the Confusion
Matrix when a trained model and annotated validation dataset are available.
Explicitly reports a pending status if training/dataset is incomplete rather
than fabricating metrics.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import TRAINED_DIR, TRAINING_DIR, ensure_dir
from training.train import select_device, validate_dataset_ready


def save_report(report: Dict, output_file: Path) -> None:
    ensure_dir(output_file.parent)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def evaluate_model(
    weights_path: Path,
    data_yaml: Path,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "auto",
    split: str = "val",
    results_dir: Path = TRAINING_DIR / "results",
) -> Dict:
    """Evaluate YOLO weights on the configured dataset and save metrics."""
    ensure_dir(results_dir)
    report_path = results_dir / "evaluation_report.json"
    timestamp = datetime.now(timezone.utc).isoformat()

    if not weights_path.exists():
        report = {
            "status": "PENDING_TRAINING",
            "timestamp_utc": timestamp,
            "weights_path": str(weights_path),
            "data_yaml": str(data_yaml),
            "reason": (
                f"Trained weights not found at {weights_path}. "
                "Custom dataset training has not been completed yet."
            ),
            "metrics": None,
        }
        save_report(report, report_path)
        return report

    ready, dataset_msg = validate_dataset_ready(data_yaml)
    if not ready:
        report = {
            "status": "PENDING_DATASET",
            "timestamp_utc": timestamp,
            "weights_path": str(weights_path),
            "data_yaml": str(data_yaml),
            "reason": dataset_msg,
            "metrics": None,
        }
        save_report(report, report_path)
        return report

    from ultralytics import YOLO

    resolved_device = select_device(device)
    model = YOLO(str(weights_path))
    val_results = model.val(
        data=str(data_yaml.resolve()),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=resolved_device,
        project=str(results_dir.resolve()),
        name="val_eval",
        plots=True,
        exist_ok=True,
        verbose=True,
    )

    box_metrics = val_results.box
    confusion_matrix_obj = getattr(val_results, "confusion_matrix", None)
    cm_matrix = (
        confusion_matrix_obj.matrix.tolist()
        if confusion_matrix_obj is not None and getattr(confusion_matrix_obj, "matrix", None) is not None
        else None
    )

    eval_dir = Path(getattr(val_results, "save_dir", results_dir / "val_eval"))
    report = {
        "status": "COMPLETED",
        "timestamp_utc": timestamp,
        "weights_path": str(weights_path),
        "data_yaml": str(data_yaml),
        "split": split,
        "device": resolved_device,
        "metrics": {
            "precision": round(float(box_metrics.mp), 4),
            "recall": round(float(box_metrics.mr), 4),
            "mAP50": round(float(box_metrics.map50), 4),
            "mAP50_95": round(float(box_metrics.map), 4),
        },
        "confusion_matrix": cm_matrix,
        "confusion_matrix_plot": str(eval_dir / "confusion_matrix.png"),
        "artifacts_dir": str(eval_dir),
    }
    save_report(report, report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained Sidewalk AI YOLO model.")
    parser.add_argument("--weights", type=str, default=str(TRAINED_DIR / "best.pt"))
    parser.add_argument("--data", type=str, default=str(TRAINING_DIR / "data.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    report = evaluate_model(
        weights_path=Path(args.weights),
        data_yaml=Path(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())

