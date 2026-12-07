"""Transfer-learning training pipeline for custom sidewalk hazard detection.

Trains a YOLO model on the 6-class sidewalk hazard dataset defined in
``training/data.yaml``, automatically selecting GPU if available and falling
back to CPU otherwise. Saves checkpoints and copies the best weights to
``models/trained/best.pt``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
from typing import Tuple

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import PRETRAINED_DIR, TRAINED_DIR, TRAINING_DIR, ensure_dir


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def select_device(requested: str = "auto") -> str:
    """Choose CUDA GPU when available, otherwise fall back to CPU."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def validate_dataset_ready(data_yaml_path: Path) -> Tuple[bool, str]:
    """Verify that train and val image directories exist and contain images."""
    if not data_yaml_path.exists():
        return False, f"Dataset config not found: {data_yaml_path}"

    with open(data_yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_path = Path(cfg.get("path", "."))
    if not base_path.is_absolute():
        base_path = (data_yaml_path.parent / base_path).resolve()

    train_dir = base_path / cfg.get("train", "images/train")
    val_dir = base_path / cfg.get("val", "images/val")

    train_images = (
        [p for p in train_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        if train_dir.exists()
        else []
    )
    val_images = (
        [p for p in val_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        if val_dir.exists()
        else []
    )

    if not train_images or not val_images:
        return (
            False,
            f"Custom dataset is incomplete (train images: {len(train_images)} in {train_dir}, "
            f"val images: {len(val_images)} in {val_dir}). "
            "Collect and annotate images in YOLO format before running training.",
        )

    return True, f"Dataset ready: {len(train_images)} train images, {len(val_images)} val images."


def train_model(
    data_yaml: Path,
    base_model: Path,
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "auto",
    project_dir: Path = TRAINING_DIR / "runs",
    run_name: str = "sidewalk_hazard_yolo",
    freeze_backbone_layers: int = 10,
) -> Path:
    """Run YOLO transfer learning and copy best checkpoint to models/trained/best.pt."""
    from ultralytics import YOLO

    ready, message = validate_dataset_ready(data_yaml)
    if not ready:
        raise FileNotFoundError(message)

    resolved_device = select_device(device)
    print(f"[TRAIN] {message}")
    print(f"[TRAIN] Base model: {base_model} | Device: {resolved_device} | imgsz={imgsz} | batch={batch}")

    ensure_dir(base_model.parent)
    ensure_dir(TRAINED_DIR)
    ensure_dir(project_dir)

    model = YOLO(str(base_model))
    results = model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=resolved_device,
        project=str(project_dir.resolve()),
        name=run_name,
        freeze=freeze_backbone_layers,
        save=True,
        save_period=10,
        exist_ok=True,
        verbose=True,
    )

    save_dir = Path(getattr(results, "save_dir", project_dir / run_name))
    best_checkpoint = save_dir / "weights" / "best.pt"
    last_checkpoint = save_dir / "weights" / "last.pt"

    target_best = TRAINED_DIR / "best.pt"
    if best_checkpoint.exists():
        shutil.copy2(best_checkpoint, target_best)
        print(f"[TRAIN] Saved best trained model to: {target_best}")
    elif last_checkpoint.exists():
        shutil.copy2(last_checkpoint, target_best)
        print(f"[TRAIN] best.pt missing; copied last.pt to: {target_best}")
    else:
        raise RuntimeError(f"Training completed but no checkpoint found in {save_dir / 'weights'}")

    return target_best


def main() -> int:
    parser = argparse.ArgumentParser(description="Train custom Sidewalk AI YOLO model.")
    parser.add_argument("--data", type=str, default=str(TRAINING_DIR / "data.yaml"))
    parser.add_argument("--model", type=str, default=str(PRETRAINED_DIR / "yolov8n.pt"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or GPU index '0'")
    parser.add_argument("--freeze", type=int, default=10, help="Number of backbone layers to freeze")
    parser.add_argument("--name", type=str, default="sidewalk_hazard_yolo")
    args = parser.parse_args()

    try:
        train_model(
            data_yaml=Path(args.data),
            base_model=Path(args.model),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            run_name=args.name,
            freeze_backbone_layers=args.freeze,
        )
        return 0
    except FileNotFoundError as exc:
        print(f"[TRAIN BLOCKED] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

