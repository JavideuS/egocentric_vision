#!/usr/bin/env python3
"""
Fine-tunes RT-DETRv2 on EgoObjects using Accelerate (fp16, grad accumulation).

Single session (balanced mini-dataset):
  python scripts/train.py

Sequential fine-tuning (three rounds with decreasing LR):
  python scripts/train.py --split mini_frequent --lr 1e-4 --output-dir runs/round1
  python scripts/train.py --split mini_common   --lr 5e-5 --base-model runs/round1/best --output-dir runs/round2
  python scripts/train.py --split mini_rare     --lr 1e-5 --base-model runs/round2/best --output-dir runs/round3

Accelerate is used instead of Trainer because:
  - Sequential fine-tuning needs explicit control over which dataset loads each round
  - Experience replay requires custom batch construction inside the loop
  - Easier to inspect training state for debugging novel fine-tuning workflows

Defaults are tuned for RTX 4060 (8 GB VRAM) with RT-DETRv2-S at 640x640.
Effective batch size = --batch-size * --grad-accum = 4 * 4 = 16.
"""
import io
import json
import math
import argparse
import contextlib
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from transformers import (
    RTDetrImageProcessor,
    RTDetrV2ForObjectDetection,
)
from torch.optim.lr_scheduler import LambdaLR
from datasets import load_from_disk
from accelerate import Accelerator
from accelerate.utils import set_seed
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# --------------------------------------------------------------------------- #
# Args
# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--base-model", default="PekingU/rtdetr_v2_r18vd",
        help="HuggingFace model ID or local checkpoint path",
    )
    p.add_argument(
        "--hf-dataset", default="hf_dataset",
        help="Output dir from prepare_dataset.py (contains id2label.json)",
    )
    p.add_argument(
        "--split", default="mini_train",
        help="Training split to load: train | mini_train | mini_frequent | mini_common | mini_rare",
    )
    p.add_argument("--output-dir", default="runs/round1")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument(
        "--batch-size", type=int, default=4,
        help="Per-device batch size. Keep at 4 for 8 GB VRAM at 640px.",
    )
    p.add_argument(
        "--grad-accum", type=int, default=4,
        help="Gradient accumulation steps. Effective batch = batch-size * grad-accum.",
    )
    p.add_argument(
        "--image-size", type=int, default=640,
        help="Image size passed to the processor. Lower (e.g. 480) reduces VRAM.",
    )
    p.add_argument(
        "--warmup-ratio", type=float, default=0.05,
        help="Fraction of total steps used for LR warmup.",
    )
    p.add_argument(
        "--min-lr-ratio", type=float, default=0.05,
        help="Cosine schedule floors at lr * min-lr-ratio instead of zero. "
             "Prevents the model from stalling in later epochs.",
    )
    p.add_argument(
        "--max-grad-norm", type=float, default=0.1,
        help="Gradient clipping norm. 0.1 is the DETR-family standard.",
    )
    p.add_argument("--eval-every-n-epochs", type=int, default=1)
    p.add_argument(
        "--map-every-n-epochs", type=int, default=1,
        help="Compute COCO mAP every N epochs and use it for checkpoint selection. "
             "Set to 0 to disable (falls back to val loss). Each eval adds ~2 min.",
    )
    p.add_argument("--log-every-n-steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--num-workers", type=int, default=4,
        help="DataLoader workers. Reduce to 0 if you hit shared memory issues.",
    )
    p.add_argument(
        "--repeat-factor-sampling", action="store_true",
        help="Use LVIS repeat factor sampling to oversample rare-category images. "
             "Frequency-proportional: no magic numbers, adapts to actual distribution.",
    )
    p.add_argument(
        "--rfs-threshold", type=float, default=0.001,
        help="Repeat factor threshold t. Images with category frequency < t get "
             "upsampled by sqrt(t/f_c). LVIS default is 0.001.",
    )
    p.add_argument(
        "--freeze-backbone", action="store_true",
        help="Freeze all backbone (model.backbone.*) weights. Only the encoder, "
             "decoder, and heads are trained. Useful when the backbone is already "
             "well-adapted and you want fast head learning.",
    )
    p.add_argument(
        "--head-lr-multiplier", type=float, default=1.0,
        help="Multiply the learning rate for the classification heads "
             "(class_embed, enc_score_head, denoising_class_embed) by this factor. "
             "Use >1 (e.g. 10) when heads are freshly reinitialized so they catch "
             "up to the pretrained backbone faster.",
    )
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Collate — applies RTDetrImageProcessor inside the DataLoader worker
#
# Defined as a class (not a closure) so Python can pickle it when using
# num_workers > 0. Python 3.14 changed the default multiprocessing start
# method on Linux to 'forkserver', which requires all worker arguments to be
# picklable. A closure capturing processor/image_size is not picklable;
# a module-level callable class is.
# --------------------------------------------------------------------------- #

class CollateFn:
    def __init__(self, processor, image_size):
        self.processor = processor
        self.size = {"height": image_size, "width": image_size}

    def __call__(self, batch):
        images = [ex["image"].convert("RGB") for ex in batch]
        annotations = [
            {
                "image_id": ex["image_id"],
                "annotations": [
                    {
                        "bbox": bbox,           # COCO [x, y, w, h] — processor normalises
                        "category_id": label,   # contiguous 0-indexed from id2label.json
                        "area": area,
                        "iscrowd": 0,
                    }
                    for bbox, label, area in zip(
                        ex["objects"]["bbox"],
                        ex["objects"]["label"],
                        ex["objects"]["area"],
                    )
                ],
            }
            for ex in batch
        ]
        return self.processor(
            images=images,
            annotations=annotations,
            size=self.size,
            return_tensors="pt",
        )


# --------------------------------------------------------------------------- #
# Device placement helper
#
# Accelerate moves pixel_values to the correct device automatically, but
# labels is a list[dict[str, Tensor]] — a structure Accelerate doesn't recurse
# into. We move it explicitly before every forward pass.
# --------------------------------------------------------------------------- #

def labels_to_device(batch, device):
    if "labels" in batch:
        batch["labels"] = [
            {k: v.to(device) for k, v in label.items()}
            for label in batch["labels"]
        ]
    return batch


# --------------------------------------------------------------------------- #
# Evaluation (tracks val loss as a proxy for mAP; sufficient for HP tuning)
# --------------------------------------------------------------------------- #

@torch.inference_mode()
def evaluate(model, val_loader, accelerator):
    model.eval()
    total_loss, n_batches = 0.0, 0
    for batch in tqdm(val_loader, desc="  eval", leave=False, disable=not accelerator.is_main_process):
        batch = labels_to_device(batch, accelerator.device)
        outputs = model(**batch)
        # gather loss across devices (no-op on single GPU)
        loss = accelerator.gather(outputs.loss).mean()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


# --------------------------------------------------------------------------- #
# mAP evaluation
# --------------------------------------------------------------------------- #

class EvalCollateFn:
    """Collate for mAP eval: returns pixel_values, original sizes, image ids."""
    def __init__(self, processor, image_size):
        self.processor = processor
        self.size = {"height": image_size, "width": image_size}

    def __call__(self, batch):
        images = [ex["image"].convert("RGB") for ex in batch]
        pixel_values = self.processor(
            images=images, size=self.size, return_tensors="pt"
        )["pixel_values"]
        orig_sizes = torch.tensor([[ex["height"], ex["width"]] for ex in batch])
        image_ids  = [ex["image_id"] for ex in batch]
        return pixel_values, orig_sizes, image_ids


def build_map_gt(val_ds, id2label):
    """Build a COCO ground-truth object from the HF val dataset (run once)."""
    gt = {
        "images":      [],
        "annotations": [],
        "categories":  [{"id": i, "name": n} for i, n in sorted(id2label.items())],
    }
    ann_id = 0
    for ex in val_ds:
        gt["images"].append({
            "id": ex["image_id"], "width": ex["width"], "height": ex["height"],
        })
        for bbox, label in zip(ex["objects"]["bbox"], ex["objects"]["label"]):
            gt["annotations"].append({
                "id": ann_id, "image_id": ex["image_id"],
                "category_id": int(label),
                "bbox": [float(v) for v in bbox],
                "area": float(bbox[2] * bbox[3]),
                "iscrowd": 0,
            })
            ann_id += 1
    with contextlib.redirect_stdout(io.StringIO()):
        gt_coco = COCO()
        gt_coco.dataset = gt
        gt_coco.createIndex()
    return gt_coco


@torch.inference_mode()
def evaluate_map(model, accelerator, gt_coco, val_ds, processor, image_size,
                 batch_size, num_workers, conf_threshold=0.01):
    """Compute COCO mAP@0.50:0.95 on the val set. Returns the scalar AP."""
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.eval()
    device = accelerator.device

    loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=EvalCollateFn(processor, image_size),
        num_workers=num_workers,
        pin_memory=True,
    )

    predictions = []
    for pixel_values, orig_sizes, image_ids in tqdm(
            loader, desc="  mAP eval", leave=False,
            disable=not accelerator.is_main_process):
        pixel_values = pixel_values.to(device)
        outputs = unwrapped(pixel_values=pixel_values)
        results = processor.post_process_object_detection(
            outputs,
            target_sizes=orig_sizes.to(device),
            threshold=conf_threshold,
        )
        for result, image_id in zip(results, image_ids):
            for score, label, box in zip(
                    result["scores"], result["labels"], result["boxes"]):
                x1, y1, x2, y2 = box.tolist()
                predictions.append({
                    "image_id":   int(image_id),
                    "category_id": int(label),
                    "bbox":       [x1, y1, x2 - x1, y2 - y1],
                    "score":      float(score),
                })

    if not predictions:
        return 0.0

    with contextlib.redirect_stdout(io.StringIO()):
        dt_coco   = gt_coco.loadRes(predictions)
        coco_eval = COCOeval(gt_coco, dt_coco, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
    coco_eval.summarize()
    return float(coco_eval.stats[0])  # AP @ IoU=0.50:0.95


# --------------------------------------------------------------------------- #
# Repeat Factor Sampling (LVIS, He et al. 2019)
#
# For each category c:  r_c = max(1, sqrt(t / f_c))   where f_c = images_with_c / N
# For each image i:     r_i = max(r_c for c in image_i's categories)
#
# Rare categories (low f_c) get high repeat factors; frequent categories get 1.
# WeightedRandomSampler draws N samples with replacement, so epoch length stays
# the same but rare-category images appear proportionally more often.
# --------------------------------------------------------------------------- #

def make_repeat_factor_sampler(train_ds, t: float) -> WeightedRandomSampler:
    n = len(train_ds)
    cat_counts: Counter = Counter()
    image_cats: list[set] = []

    for ex in tqdm(train_ds, desc="  RFS: scanning categories", leave=False):
        cats = set(ex["objects"]["label"])
        image_cats.append(cats)
        cat_counts.update(cats)

    r_c = {c: max(1.0, math.sqrt(t * n / count)) for c, count in cat_counts.items()}

    weights = [
        max((r_c[c] for c in cats), default=1.0)
        for cats in image_cats
    ]
    return WeightedRandomSampler(weights, num_samples=n, replacement=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    hf_dataset_dir = Path(args.hf_dataset)

    # Accelerator — fp16 and gradient accumulation configured here, not in the loop
    accelerator = Accelerator(
        mixed_precision="fp16",
        gradient_accumulation_steps=args.grad_accum,
        log_with="tensorboard",
        project_dir=str(output_dir),
    )

    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "best").mkdir(exist_ok=True)
        (output_dir / "last").mkdir(exist_ok=True)

    # Label maps (generated by prepare_dataset.py)
    with open(hf_dataset_dir / "id2label.json") as f:
        id2label = {int(k): v for k, v in json.load(f).items()}
    with open(hf_dataset_dir / "label2id.json") as f:
        label2id = {k: int(v) for k, v in json.load(f).items()}

    accelerator.print(f"\nModel       : {args.base_model}")
    accelerator.print(f"Split       : {args.split}  ({hf_dataset_dir}/{args.split})")
    accelerator.print(f"Classes     : {len(id2label)}")
    accelerator.print(f"LR          : {args.lr}")
    accelerator.print(f"Epochs      : {args.epochs}")
    accelerator.print(f"Batch size  : {args.batch_size}  (effective: {args.batch_size * args.grad_accum})")
    accelerator.print(f"Image size  : {args.image_size}px")

    # Processor
    processor = RTDetrImageProcessor.from_pretrained(
        args.base_model,
        do_resize=True,
        size={"height": args.image_size, "width": args.image_size},
    )

    # Model — ignore_mismatched_sizes=True reinitialises the classification head
    # when loading a COCO-pretrained checkpoint (80 classes) for EgoObjects (638 classes).
    # For subsequent rounds loading a local checkpoint with the same num_classes, it's a no-op.
    model = RTDetrV2ForObjectDetection.from_pretrained(
        args.base_model,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # ── Backbone freeze ──────────────────────────────────────────────────────
    if args.freeze_backbone:
        n_frozen = 0
        for name, param in model.named_parameters():
            if "backbone" in name:
                param.requires_grad = False
                n_frozen += 1
        accelerator.print(f"Backbone frozen  ({n_frozen} parameter tensors, "
                          f"model.backbone.model.*)")

    # ── Parameter groups (decoupled head LR) ────────────────────────────────
    # The classification heads (class_embed, enc_score_head, denoising_class_embed)
    # are reinitialized when loading a checkpoint with a different class count.
    # Giving them a higher LR lets them adapt faster while the pretrained backbone
    # and encoder update more conservatively.
    _HEAD_KEYS = {"class_embed", "enc_score_head", "denoising_class_embed"}

    def _is_head(name):
        return any(k in name for k in _HEAD_KEYS)

    head_params = [p for n, p in model.named_parameters()
                   if _is_head(n) and p.requires_grad]
    base_params = [p for n, p in model.named_parameters()
                   if not _is_head(n) and p.requires_grad]

    param_groups = [{"params": base_params, "lr": args.lr}]
    if head_params and args.head_lr_multiplier != 1.0:
        param_groups.append(
            {"params": head_params, "lr": args.lr * args.head_lr_multiplier}
        )
        accelerator.print(
            f"Decoupled LR    head × {args.head_lr_multiplier}  "
            f"({args.lr * args.head_lr_multiplier:.2e} vs {args.lr:.2e} base)"
        )
    else:
        param_groups[0]["params"] = param_groups[0]["params"] + head_params

    # Datasets
    train_ds = load_from_disk(str(hf_dataset_dir / args.split))
    val_ds   = load_from_disk(str(hf_dataset_dir / "val"))

    accelerator.print(f"Train images: {len(train_ds):,}")
    accelerator.print(f"Val images  : {len(val_ds):,}")
    if args.repeat_factor_sampling:
        accelerator.print(f"Sampling    : repeat factor (t={args.rfs_threshold})")

    # Build COCO GT once — reused every mAP evaluation epoch
    if args.map_every_n_epochs > 0:
        accelerator.print("Building COCO ground truth index...")
        gt_coco = build_map_gt(val_ds, id2label)
    else:
        gt_coco = None

    collate_fn = CollateFn(processor, args.image_size)

    if args.repeat_factor_sampling:
        sampler = make_repeat_factor_sampler(train_ds, t=args.rfs_threshold)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    optimizer = AdamW(param_groups, weight_decay=args.weight_decay)

    # Steps are counted after gradient accumulation (Accelerate handles this)
    total_steps  = (len(train_loader) * args.epochs) // args.grad_accum
    warmup_steps = int(args.warmup_ratio * total_steps)
    min_lr_ratio = args.min_lr_ratio

    def cosine_with_floor(current_step):
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)
        progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    # One lambda per param group — same schedule shape, different base LRs
    scheduler = LambdaLR(optimizer, lr_lambda=[cosine_with_floor] * len(param_groups))

    # prepare() wraps everything for fp16 + distributed (no-op additions for single GPU)
    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )

    accelerator.init_trackers("rt_detrv2_egoobjects", config=vars(args))

    best_val_loss = float("inf")
    best_map      = -1.0
    global_step   = 0

    accelerator.print(f"\nStarting training — {total_steps} optimiser steps total\n")

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            disable=not accelerator.is_main_process,
        )

        for step, batch in enumerate(progress):
            batch = labels_to_device(batch, accelerator.device)
            with accelerator.accumulate(model):
                outputs  = model(**batch)
                loss     = outputs.loss
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            epoch_loss  += loss.detach().item()
            global_step += 1

            if global_step % args.log_every_n_steps == 0:
                lr_now = scheduler.get_last_lr()[0]
                accelerator.log({"train/loss": loss.item(), "train/lr": lr_now}, step=global_step)
                progress.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr_now:.2e}")

        avg_train_loss = epoch_loss / len(train_loader)
        accelerator.print(f"\nEpoch {epoch + 1} — avg train loss: {avg_train_loss:.4f}")

        if (epoch + 1) % args.eval_every_n_epochs == 0:
            val_loss = evaluate(model, val_loader, accelerator)
            accelerator.print(f"Epoch {epoch + 1} — val loss: {val_loss:.4f}")
            accelerator.log({"val/loss": val_loss}, step=global_step)
            if val_loss < best_val_loss:
                best_val_loss = val_loss

        # mAP eval — used as the real checkpoint criterion
        if gt_coco is not None and (epoch + 1) % args.map_every_n_epochs == 0:
            map_score = evaluate_map(
                model, accelerator, gt_coco, val_ds, processor,
                args.image_size, args.batch_size, args.num_workers,
            )
            accelerator.print(f"Epoch {epoch + 1} — mAP@0.50:0.95: {map_score:.4f}")
            accelerator.log({"val/mAP": map_score}, step=global_step)

            if map_score > best_map and accelerator.is_main_process:
                best_map = map_score
                unwrapped = accelerator.unwrap_model(model)
                unwrapped.save_pretrained(str(output_dir / "best"))
                processor.save_pretrained(str(output_dir / "best"))
                accelerator.print(f"  New best saved  mAP: {map_score:.4f}")
        elif gt_coco is None and (epoch + 1) % args.eval_every_n_epochs == 0:
            # Fallback: use val loss when mAP is disabled
            if val_loss < best_val_loss and accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)
                unwrapped.save_pretrained(str(output_dir / "best"))
                processor.save_pretrained(str(output_dir / "best"))
                accelerator.print(f"  New best saved  val loss: {val_loss:.4f}")

        model.train()

    # Always save the final state so the next sequential round can load it
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(str(output_dir / "last"))
        processor.save_pretrained(str(output_dir / "last"))
        accelerator.print(f"\nFinal checkpoint saved to {output_dir}/last")
        best_info = f"mAP: {best_map:.4f}" if gt_coco is not None else f"val loss: {best_val_loss:.4f}"
        accelerator.print(f"Best checkpoint saved to   {output_dir}/best  ({best_info})")
        accelerator.print("\nNext sequential round:")
        accelerator.print(
            f"  python scripts/train.py "
            f"--base-model {output_dir}/best "
            f"--split <next_split> "
            f"--lr <lower_lr> "
            f"--output-dir runs/round_next"
        )

    accelerator.end_training()


if __name__ == "__main__":
    main()
