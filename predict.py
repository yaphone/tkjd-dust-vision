"""Run inference with a trained YOLOv8 dust detection model."""

import argparse
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict dust with YOLOv8")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained best.pt")
    parser.add_argument("--source", type=str, required=True, help="Image, folder, video, or RTSP stream")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    parser.add_argument("--project", type=str, default=str(PROJECT_ROOT / "runs" / "predict"), help="Output dir")
    parser.add_argument("--name", type=str, default="exp", help="Run name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
