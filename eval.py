#!/usr/bin/env python3
"""
eval.py — Evaluate a detector checkpoint on the EgoObjects val set.

Supports both backends from transformers_bridge (transformers / yolo).
Computes COCO-style mAP and breaks it down by frequency tier and per-category.

Usage:
  python eval.py --model runs/ego_coco_30_phase_2/best --output-json preds_rtdetr.json
  python eval.py --backend yolo --model yolov8s-worldv2.pt \\
                 --class-names-path hf_dataset/id2label.json \\
                 --output-json preds_yolo.json
  python eval.py --model PekingU/rtdetr_v2_r18vd   # COCO baseline
"""
import json
import sys
import argparse
from pathlib import Path
from collections import defaultdict
from io import StringIO
import contextlib

import numpy as np
import torch
from datasets import load_from_disk
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm


# Make transformers_bridge importable when running outside the ROS2 workspace
def _ensure_tb_importable():
    try:
        import transformers_bridge  # noqa: F401
    except ImportError:
        tb = Path(__file__).resolve().parent.parent / "transformers_bridge"
        if tb.exists():
            sys.path.insert(0, str(tb))


# ── Args ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True,
        help="HuggingFace model ID, local checkpoint path, or .pt weights file")
    p.add_argument("--backend", default="transformers", choices=["transformers", "yolo"],
        help="Inference backend (default: transformers)")
    p.add_argument("--class-names-path", default="",
        help="YOLO-World only: path to id2label.json or dataset.yaml for open-vocab classes")
    p.add_argument("--iou-threshold", type=float, default=0.45,
        help="YOLO NMS IoU threshold (default: 0.45)")
    p.add_argument("--hf-dataset", default="hf_dataset/ego_coco_30",
        help="HF dataset dir (default: ego_coco_30 95-class subset). "
             "Use hf_dataset for full 638-class EgoObjects eval.")
    p.add_argument("--split", default="val")
    p.add_argument("--image-size", type=int, default=640)
    p.add_argument("--confidence-threshold", type=float, default=0.01,
        help="Keep low (0.01) for full PR curve / mAP evaluation")
    p.add_argument("--max-detections", type=int, default=100,
        help="Max predictions per image sent to COCO evaluator (COCO standard: 100)")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    p.add_argument("--output-json", default=None,
        help="Save raw predictions to JSON (use with plot_comparison.py)")
    return p.parse_args()


# ── COCO ground-truth builder ─────────────────────────────────────────────────

def build_coco_gt(val_ds, id2label):
    images, annotations = [], []
    categories = [{"id": idx, "name": name} for idx, name in sorted(id2label.items())]
    ann_id = 1
    for ex in tqdm(val_ds, desc="  Building GT", leave=False):
        images.append({"id": ex["image_id"], "width": ex["width"], "height": ex["height"]})
        for bbox, label, area in zip(
            ex["objects"]["bbox"], ex["objects"]["label"], ex["objects"]["area"]
        ):
            annotations.append({
                "id": ann_id,
                "image_id": ex["image_id"],
                "category_id": int(label),
                "bbox": [float(v) for v in bbox],
                "area": float(area),
                "iscrowd": 0,
            })
            ann_id += 1
    gt = COCO()
    gt.dataset = {"images": images, "annotations": annotations, "categories": categories}
    with contextlib.redirect_stdout(StringIO()):
        gt.createIndex()
    return gt


# ── COCO evaluation helpers ───────────────────────────────────────────────────

def run_coco_eval(gt_coco, predictions, cat_ids=None, label="all categories"):
    if not predictions:
        print(f"  [{label}] No predictions — skipping.")
        return None
    with contextlib.redirect_stdout(StringIO()):
        dt_coco = gt_coco.loadRes(predictions)
    ev = COCOeval(gt_coco, dt_coco, "bbox")
    if cat_ids is not None:
        ev.params.catIds = cat_ids
    ev.evaluate()
    ev.accumulate()
    buf = StringIO()
    with contextlib.redirect_stdout(buf):
        ev.summarize()
    return ev, buf.getvalue()


def extract_per_category_ap(coco_eval, id2label):
    precision = coco_eval.eval["precision"]  # [T, R, K, A, M]
    cat_ids = coco_eval.params.catIds
    results = []
    for k, cat_id in enumerate(cat_ids):
        if k >= precision.shape[2]:
            break
        p = precision[:, :, k, 0, -1]
        ap = float(p[p > -1].mean()) if (p > -1).any() else -1.0
        results.append((id2label.get(cat_id, str(cat_id)), ap))
    return sorted(results, key=lambda x: x[1], reverse=True)


def print_tier_summary(label, stats_text):
    print(f"\n── {label} {'─' * max(0, 55 - len(label))}")
    for line in stats_text.strip().splitlines():
        print(" ", line)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else torch.device(args.device)
    )

    hf_dataset_dir = Path(args.hf_dataset)
    with open(hf_dataset_dir / "id2label.json") as f:
        id2label = {int(k): v for k, v in json.load(f).items()}
    label2id = {v: k for k, v in id2label.items()}
    with open(hf_dataset_dir / "cat_meta.json") as f:
        cat_meta = {int(k): v for k, v in json.load(f).items()}

    name_to_freq = {v["name"]: v["frequency"] for v in cat_meta.values()}
    label_to_freq = {idx: name_to_freq.get(name, "unknown") for idx, name in id2label.items()}
    tier_cat_ids = defaultdict(list)
    for idx, freq in label_to_freq.items():
        tier_cat_ids[freq].append(idx)

    print(f"\nModel    : {args.model}")
    print(f"Backend  : {args.backend}")
    print(f"Device   : {device}")
    print(f"Split    : {args.split}  ({hf_dataset_dir}/{args.split})")
    print(f"Img size : {args.image_size}px")
    print(f"Conf thr : {args.confidence_threshold}")

    # Load backend
    _ensure_tb_importable()

    class _Log:
        def info(self, m):    print(f"  {m}")
        def warn(self, m):    print(f"  [WARN] {m}")
        def warning(self, m): self.warn(m)
        def error(self, m):   print(f"  [ERROR] {m}")

    print("\nLoading model...")
    params = {
        "device":           device,
        "model_name":       args.model,
        "model_path":       args.model,
        "iou_threshold":    args.iou_threshold,
        "class_names_path": args.class_names_path,
        "threshold":        args.confidence_threshold,
    }

    if args.backend == "transformers":
        from transformers_bridge.backends.transformers_backend import TransformersDetector
        backend = TransformersDetector()
    else:
        from transformers_bridge.backends.yolo_backend import YoloDetector
        backend = YoloDetector()

    backend.load(params, _Log())

    # Dataset + GT
    val_ds = load_from_disk(str(hf_dataset_dir / args.split))
    print(f"Images to evaluate: {len(val_ds):,}")
    print("\nBuilding COCO ground truth...")
    gt_coco = build_coco_gt(val_ds, id2label)

    # Inference
    print("\nRunning inference...")
    predictions = []
    skipped = 0
    for ex in tqdm(val_ds, desc="  Inference"):
        image_np = np.array(ex["image"].convert("RGB"))
        dets = backend.infer(image_np, args.image_size, args.confidence_threshold)
        dets = sorted(dets, key=lambda d: d["score"], reverse=True)[:args.max_detections]
        for d in dets:
            cat_id = label2id.get(d["label"])
            if cat_id is None:
                skipped += 1
                continue
            x1, y1, x2, y2 = d["box"]
            predictions.append({
                "image_id":    int(ex["image_id"]),
                "category_id": int(cat_id),
                "bbox":        [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score":       float(d["score"]),
            })

    print(f"Predictions collected: {len(predictions):,}")
    if skipped:
        print(f"  ({skipped:,} detections dropped — label not in ego_coco_30 vocabulary)")

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(predictions, f)
        print(f"Predictions saved → {args.output_json}")

    if not predictions:
        print("\nNo predictions matched the ego_coco_30 vocabulary.")
        print("For YOLO, set --class-names-path hf_dataset/id2label.json")
        return

    # ── Overall mAP ───────────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("OVERALL RESULTS")
    print("═" * 60)
    result = run_coco_eval(gt_coco, predictions, label="overall")
    if result is None:
        return
    overall_eval, overall_text = result
    print(overall_text)

    # ── Per-tier breakdown ────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("PER FREQUENCY TIER")
    print("═" * 60)
    for tier in ["frequent", "common", "rare"]:
        cat_ids = tier_cat_ids.get(tier, [])
        if not cat_ids:
            continue
        result = run_coco_eval(gt_coco, predictions, cat_ids=cat_ids, label=tier)
        if result is not None:
            _, tier_text = result
            print_tier_summary(f"{tier.upper()}  ({len(cat_ids)} categories)", tier_text)

    # ── Per-category AP ───────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("PER-CATEGORY AP  (top 10 / bottom 10)")
    print("═" * 60)
    per_cat = extract_per_category_ap(overall_eval, id2label)

    header = f"  {'Category':<35} {'AP':>6}  Tier"
    print("\n  Top 10:")
    print(header)
    for name, ap in per_cat[:10]:
        print(f"  {name:<35} {ap:>6.3f}  {name_to_freq.get(name, '?')}")

    has_gt = [x for x in per_cat if x[1] > -0.5]
    print(f"\n  Bottom 10  (of categories with ground truth):")
    print(header)
    for name, ap in has_gt[-10:]:
        print(f"  {name:<35} {ap:>6.3f}  {name_to_freq.get(name, '?')}")

    overall_map = overall_eval.stats[0]
    print(f"\n{'═' * 60}")
    print(f"Summary: mAP = {overall_map:.3f}")
    if overall_map < 0.05:
        note = "Very low — model has barely adapted to this vocabulary."
    elif overall_map < 0.15:
        note = "Low but non-trivial — domain adaptation working, needs more data/epochs."
    elif overall_map < 0.30:
        note = "Moderate — reasonable for a challenging long-tail egocentric dataset."
    else:
        note = "Good — strong performance for this dataset."
    print(f"Note: {note}")
    print("═" * 60)


if __name__ == "__main__":
    main()
