"""Evaluate a trained YOLOv8 dust detection model on val or test split."""

import argparse
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 dust detection model")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained best.pt")
    parser.add_argument("--data", type=str, default=str(PROJECT_ROOT / "data" / "data.yaml"), help="Dataset yaml")
    parser.add_argument("--split", type=str, default="test", choices=("val", "test"), help="Dataset split")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )
    print(f"mAP50: {metrics.box.map50:.4f}, mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
