#!/usr/bin/env python3

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a YOLO pose model to ONNX and/or TensorRT engine."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to the source .pt pose model.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["onnx"],
        choices=["onnx", "engine"],
        help="One or more export formats to generate.",
    )
    parser.add_argument(
        "--imgsz",
        nargs=2,
        type=int,
        default=[480, 640],
        metavar=("HEIGHT", "WIDTH"),
        help="Export input image size as HEIGHT WIDTH.",
    )
    parser.add_argument(
        "--device",
        default="0",
        help=(
            "Export device. Use '0' for the first GPU when exporting a TensorRT "
            "engine, or 'cpu' for ONNX export on a CPU-only machine."
        ),
    )
    parser.add_argument(
        "--quantize",
        type=int,
        default=16,
        choices=[8, 16, 32],
        help="Precision for TensorRT export: 16 for FP16, 8 for INT8, 32 for FP32.",
    )
    parser.add_argument(
        "--workspace",
        type=float,
        default=2.0,
        help="TensorRT workspace size in GiB.",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Enable dynamic input sizes for export formats that support it.",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Disable ONNX graph simplification.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = YOLO(str(model_path))
    imgsz = tuple(args.imgsz)

    if "onnx" in args.formats:
        model.export(
            format="onnx",
            imgsz=imgsz,
            simplify=not args.no_simplify,
            dynamic=bool(args.dynamic),
            device=args.device,
        )

    if "engine" in args.formats:
        model.export(
            format="engine",
            imgsz=imgsz,
            quantize=args.quantize,
            workspace=args.workspace,
            device=args.device,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
