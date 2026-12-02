"""
================================================================================
MODUL: YOLOV8 BALON TESPIT MODELI EGITIM BETIGI (TRAIN)
================================================================================
Birlesik balon veri seti (`datasets/balloon/data.yaml`) uzerinde `yolov8n.pt`
temel agirliklariyla ozel YOLOv8 tespit modelini egitir.
================================================================================
"""

from __future__ import annotations

import argparse

import torch
from ultralytics import YOLO

from turret_core.paths import resolve_runtime_root


def resolve_device(device: str | None = None) -> str | int:
    if device is not None:
        return int(device) if str(device).isdigit() else str(device)
    return 0 if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Balon Tespit Modeli Egitim Betigi")
    parser.add_argument("--device", type=str, default=None, help="Egitim cihazi ('0', 'cpu', vb.; bos ise otomatik)")
    parser.add_argument("--epochs", type=int, default=70, help="Epoch sayisi")
    parser.add_argument("--batch", type=int, default=32, help="Batch boyutu")
    parser.add_argument("--workers", type=int, default=4, help="Veri yukleyici isci sayisi")
    args = parser.parse_args()

    base_dir = resolve_runtime_root()
    yaml_path = base_dir / "datasets" / "balloon" / "data.yaml"
    weights_path = base_dir / "weights" / "yolov8n.pt"

    model = YOLO(str(weights_path))
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        patience=15,
        imgsz=640,
        batch=args.batch,
        device=resolve_device(args.device),
        workers=args.workers,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.6,
        scale=0.6,
        translate=0.15,
        fliplr=0.5,
        mosaic=1.0,
        name="balloon_detector",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
