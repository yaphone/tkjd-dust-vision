"""Train YOLOv8 for construction site dust detection."""

import argparse
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 dust detection model")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="Pretrained weights or yaml")
    parser.add_argument("--data", type=str, default=str(PROJECT_ROOT / "data" / "data.yaml"), help="Dataset yaml")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device, e.g. '0' or 'cpu'")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers (Windows: 0-4)")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience")
    parser.add_argument("--project", type=str, default=str(PROJECT_ROOT / "runs" / "detect"), help="Output project dir")
    parser.add_argument("--name", type=str, default="dust_v8s", help="Experiment name")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
