#!/usr/bin/env python3
"""
Fine-tunes YOLO-World on ego_coco_30.

After fine-tuning the model loses open-vocabulary capability and becomes a
fixed-class detector — exactly what we want for real-time deployment.

Run export_yolo_dataset.py first to generate yolo_dataset/ego_coco_30/.

Usage:
  python train_yoloworld.py
  python train_yoloworld.py --model yolov8m-worldv2.pt --epochs 100 --batch 16
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

# Anchor paths to the script's own directory so they're correct regardless of cwd
_SCRIPT_DIR = Path(__file__).parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolov8s-worldv2.pt",
                   help="Pretrained YOLO-World weights (downloaded automatically if not local)")
    p.add_argument("--data", default=str(_SCRIPT_DIR / "yolo_dataset/ego_coco_30/dataset.yaml"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="GPU index or 'cpu'")
    p.add_argument("--output-dir", default=str(_SCRIPT_DIR / "runs/yoloworld"),
                   help="Absolute output dir — avoids Ultralytics cwd-relative path nesting")
    p.add_argument("--name", default="ego_coco_30",
                   help="Run name inside --output-dir")
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


def main():
    args = parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {data_path}\n"
            f"Run export_yolo_dataset.py first."
        )

    out_dir = Path(args.output_dir)

    model = YOLO(args.model)

    print(f"\nModel   : {args.model}")
    print(f"Data    : {data_path}")
    print(f"Epochs  : {args.epochs}")
    print(f"Imgsz   : {args.imgsz}")
    print(f"Batch   : {args.batch}")
    print(f"Device  : {args.device}")
    print(f"Output  : {out_dir}/{args.name}\n")

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(out_dir),
        name=args.name,
        workers=args.workers,
        # Standard YOLO-World fine-tune settings
        optimizer="AdamW",
        lr0=1e-4,
        lrf=0.01,           # final lr = lr0 * lrf
        warmup_epochs=3,
        close_mosaic=10,    # disable mosaic augmentation last N epochs
        val=True,
        plots=True,
        save=True,
    )

    best = out_dir / args.name / "weights" / "best.pt"
    print(f"\nBest checkpoint: {best}")
    print(f"\nTo run in the ROS node:")
    print(f"  ros2 run transformers_bridge yolo_detector --ros-args \\")
    print(f"    -p model_path:={best} \\")
    print(f"    -p cat_meta_path:={_SCRIPT_DIR}/hf_dataset/ego_coco_30/cat_meta.json \\")
    print(f"    -p debug:=true -p threshold:=0.4")


if __name__ == "__main__":
    main()
