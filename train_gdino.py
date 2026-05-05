#!/usr/bin/env python3
"""
Fine-tunes Grounding DINO on EgoObjects using Accelerate (fp16, grad accumulation).

Key differences from train.py (RT-DETRv2):
  - All category names form a text prompt ("class1 . class2 . ...") passed every batch.
  - Boxes are normalized [cx, cy, w, h] ∈ [0,1] (RT-DETRv2 uses absolute COCO [x,y,w,h]).
  - class_labels are 0-indexed phrase positions in the text prompt (= label ID when text
    is built in id2label order) — not raw token IDs.
  - No classification head reinitialization: classification is text-conditioned.
  - Text encoder (BERT backbone) is frozen by default; vision + cross-modal weights update.
  - Post-processing returns text spans, which are mapped back to int IDs for COCO mAP.

Text token budget:
  GDINO defaults to max_text_len=256.  With 95 classes (ego_coco_30) the prompt
  is ~300-400 tokens — use --max-text-len 512.  This reinitializes one small
  projection layer via ignore_mismatched_sizes; all other weights load cleanly.

VRAM (RTX 4060 8 GB, GDINO-Tiny):
  GroundingDinoForObjectDetection does not support gradient checkpointing.
  --image-size 640  --batch-size 2  --grad-accum 8   # default, ~5-6 GB
  --image-size 480  --batch-size 2  --grad-accum 8   # if still OOM at 640

Usage:
  python train_gdino.py \\
    --hf-dataset hf_dataset/ego_coco_30 \\
    --split train \\
    --lr 1e-5 --epochs 10 --batch-size 2 --grad-accum 8 \\
    --max-text-len 512 \\
    --output-dir runs/gdino/ego_coco_30_phase_1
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
    GroundingDinoProcessor,
    GroundingDinoForObjectDetection,
    GroundingDinoConfig,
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
        "--base-model", default="IDEA-Research/grounding-dino-tiny",
        help="HuggingFace model ID or local checkpoint path",
    )
    p.add_argument(
        "--hf-dataset", default="hf_dataset/ego_coco_30",
        help="Dataset dir produced by create_ego_coco_split.py (contains id2label.json)",
    )
    p.add_argument(
        "--split", default="train",
        help="Training split name inside --hf-dataset",
    )
    p.add_argument("--output-dir", default="runs/gdino/phase_1")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument(
        "--lr", type=float, default=1e-5,
        help="Base LR. GDINO needs lower LR than RT-DETRv2 due to pretrained alignment.",
    )
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument(
        "--batch-size", type=int, default=2,
        help="Per-device batch size. Keep at 2 for 8 GB VRAM with GDINO-Tiny at 800px.",
    )
    p.add_argument(
        "--grad-accum", type=int, default=8,
        help="Gradient accumulation steps. Effective batch = batch-size * grad-accum.",
    )
    p.add_argument(
        "--image-size", type=int, default=640,
        help="Square image size. GDINO-Tiny was pretrained at shorter-side 800, but "
             "800px OOMs on 8 GB with batch_size≥2. 640px is the safe default.",
    )
    p.add_argument(
        "--max-text-len", type=int, default=256,
        help="Maximum text token length. ego_coco_30 (~95 classes) needs ~512. "
             "Increasing past the pretrained value reinitializes one projection layer.",
    )
    p.add_argument(
        "--warmup-ratio", type=float, default=0.05,
        help="Fraction of total steps used for LR warmup.",
    )
    p.add_argument(
        "--min-lr-ratio", type=float, default=0.05,
        help="Cosine schedule floors at lr * min-lr-ratio.",
    )
    p.add_argument(
        "--max-grad-norm", type=float, default=0.1,
        help="Gradient clipping norm. 0.1 is the DETR-family standard.",
    )
    p.add_argument("--eval-every-n-epochs", type=int, default=1)
    p.add_argument(
        "--map-every-n-epochs", type=int, default=2,
        help="mAP eval is slower for GDINO (text encoding per batch). Default: every 2 epochs.",
    )
    p.add_argument("--log-every-n-steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--num-workers", type=int, default=4,
        help="DataLoader workers. Reduce to 0 if you hit shared memory issues.",
    )
    p.add_argument(
        "--freeze-text-encoder", action="store_true", default=True,
        help="Freeze BERT text backbone (default: True). BERT features are already "
             "aligned with GDINO's cross-modal attention; unfreezing rarely helps "
             "and costs significant VRAM + compute.",
    )
    p.add_argument(
        "--no-freeze-text-encoder", dest="freeze_text_encoder", action="store_false",
    )
    p.add_argument(
        "--box-threshold", type=float, default=0.3,
        help="Box confidence threshold used during mAP inference.",
    )
    p.add_argument(
        "--text-threshold", type=float, default=0.25,
        help="Text score threshold used during mAP inference.",
    )
    p.add_argument(
        "--repeat-factor-sampling", action="store_true",
        help="LVIS repeat factor sampling to oversample rare-category images.",
    )
    p.add_argument(
        "--rfs-threshold", type=float, default=0.001,
        help="Repeat factor threshold t. LVIS default is 0.001.",
    )
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Text prompt
# --------------------------------------------------------------------------- #

def build_text(id2label: dict) -> str:
    """
    Join category names with ' . ' as GDINO expects.
    The position of each name in this string is its phrase index,
    which must equal its label ID — guaranteed by iterating in id2label order.
    """
    return " . ".join(id2label[i] for i in range(len(id2label))) + " ."


# --------------------------------------------------------------------------- #
# Collate
# --------------------------------------------------------------------------- #

class GDinoCollateFn:
    """
    Collate for training.  Key differences from RTDetr's CollateFn:
      - processor receives text alongside images (tokenized once per batch call)
      - boxes: absolute COCO [x,y,w,h] → normalized [cx,cy,w,h] ∈ [0,1]
      - class_labels: 0-indexed phrase position in the text prompt
        (equals label ID when text is built in id2label order)
    Defined as a class so Python can pickle it for num_workers > 0.
    """
    def __init__(self, processor, text: str, image_size: int, max_text_len: int):
        self.processor = processor
        self.text = text
        self.size = {"height": image_size, "width": image_size}
        self.max_text_len = max_text_len

    def __call__(self, batch):
        images = [ex["image"].convert("RGB") for ex in batch]

        encoding = self.processor(
            images=images,
            text=[self.text] * len(images),
            size=self.size,
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_text_len,
            truncation=True,
        )

        labels = []
        for ex in batch:
            w, h = float(ex["width"]), float(ex["height"])
            bboxes  = ex["objects"]["bbox"]
            cat_ids = ex["objects"]["label"]

            if bboxes:
                norm = []
                for x, y, bw, bh in bboxes:
                    cx = (x + bw / 2) / w
                    cy = (y + bh / 2) / h
                    norm.append([
                        max(0.0, min(1.0, cx)),
                        max(0.0, min(1.0, cy)),
                        max(0.0, min(1.0, bw / w)),
                        max(0.0, min(1.0, bh / h)),
                    ])
                labels.append({
                    "boxes":        torch.tensor(norm,    dtype=torch.float32),
                    "class_labels": torch.tensor(cat_ids, dtype=torch.long),
                })
            else:
                labels.append({
                    "boxes":        torch.zeros((0, 4), dtype=torch.float32),
                    "class_labels": torch.zeros(0,      dtype=torch.long),
                })

        encoding["labels"] = labels
        return encoding


class GDinoEvalCollateFn:
    """
    Collate for mAP eval — no labels, returns full text encoding + metadata.
    The encoding is needed both for the model forward pass and for
    post_process_grounded_object_detection (which needs input_ids to decode phrases).
    """
    def __init__(self, processor, text: str, image_size: int, max_text_len: int):
        self.processor = processor
        self.text = text
        self.size = {"height": image_size, "width": image_size}
        self.max_text_len = max_text_len

    def __call__(self, batch):
        images = [ex["image"].convert("RGB") for ex in batch]
        encoding = self.processor(
            images=images,
            text=[self.text] * len(images),
            size=self.size,
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_text_len,
            truncation=True,
        )
        orig_sizes = torch.tensor([[ex["height"], ex["width"]] for ex in batch])
        image_ids  = [ex["image_id"] for ex in batch]
        return encoding, orig_sizes, image_ids


# --------------------------------------------------------------------------- #
# Device helpers
# --------------------------------------------------------------------------- #

def labels_to_device(batch, device):
    """Move labels list-of-dicts to device. Accelerate doesn't recurse into these."""
    if "labels" in batch:
        batch["labels"] = [
            {k: v.to(device) for k, v in label.items()}
            for label in batch["labels"]
        ]
    return batch


def encoding_to_device(encoding: dict, device) -> dict:
    """Move all tensor values in an encoding dict to device."""
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in encoding.items()}


# --------------------------------------------------------------------------- #
# Evaluation (val loss)
# --------------------------------------------------------------------------- #

@torch.inference_mode()
def evaluate(model, val_loader, accelerator):
    model.eval()
    total_loss, n_batches = 0.0, 0
    for batch in tqdm(val_loader, desc="  eval", leave=False,
                      disable=not accelerator.is_main_process):
        batch = labels_to_device(batch, accelerator.device)
        outputs = model(**batch)
        loss = accelerator.gather(outputs.loss).mean()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


# --------------------------------------------------------------------------- #
# mAP evaluation
# --------------------------------------------------------------------------- #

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
def evaluate_map(model, accelerator, gt_coco, val_ds, processor, text,
                 id2label, label2id, image_size, max_text_len,
                 batch_size, num_workers, box_threshold, text_threshold):
    """Compute COCO mAP@0.50:0.95. Returns the scalar AP."""
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.eval()
    device = accelerator.device

    loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=GDinoEvalCollateFn(processor, text, image_size, max_text_len),
        num_workers=num_workers,
        pin_memory=True,
    )

    predictions = []
    for encoding, orig_sizes, image_ids in tqdm(
            loader, desc="  mAP eval", leave=False,
            disable=not accelerator.is_main_process):
        enc = encoding_to_device(encoding, device)
        outputs = unwrapped(**enc)

        # post_process returns text spans (strings) instead of integer class IDs —
        # map each span back to its label ID via label2id for COCO eval.
        results = processor.post_process_grounded_object_detection(
            outputs,
            input_ids=enc["input_ids"],
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=orig_sizes.to(device),
        )

        for result, image_id in zip(results, image_ids):
            for score, label_str, box in zip(
                    result["scores"], result["labels"], result["boxes"]):
                cat_id = label2id.get(label_str.strip())
                if cat_id is None:
                    # Predicted a phrase that doesn't match any category name exactly.
                    # This can happen with partial text matches at low text_threshold.
                    continue
                x1, y1, x2, y2 = box.tolist()
                predictions.append({
                    "image_id":    int(image_id),
                    "category_id": int(cat_id),
                    "bbox":        [x1, y1, x2 - x1, y2 - y1],
                    "score":       float(score),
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

    output_dir    = Path(args.output_dir)
    hf_dataset_dir = Path(args.hf_dataset)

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

    with open(hf_dataset_dir / "id2label.json") as f:
        id2label = {int(k): v for k, v in json.load(f).items()}
    with open(hf_dataset_dir / "label2id.json") as f:
        label2id = {k: int(v) for k, v in json.load(f).items()}

    text = build_text(id2label)

    accelerator.print(f"\nModel        : {args.base_model}")
    accelerator.print(f"Split        : {args.split}  ({hf_dataset_dir}/{args.split})")
    accelerator.print(f"Classes      : {len(id2label)}")
    accelerator.print(f"LR           : {args.lr}")
    accelerator.print(f"Epochs       : {args.epochs}")
    accelerator.print(f"Batch size   : {args.batch_size}  "
                      f"(effective: {args.batch_size * args.grad_accum})")
    accelerator.print(f"Image size   : {args.image_size}px")
    accelerator.print(f"Max text len : {args.max_text_len} tokens")
    accelerator.print(f"Freeze text  : {args.freeze_text_encoder}")

    # Processor
    processor = GroundingDinoProcessor.from_pretrained(args.base_model)

    # Warn if the text prompt will be silently truncated during training
    tokenized_len = processor.tokenizer(
        text, return_tensors="pt", add_special_tokens=True
    )["input_ids"].shape[1]
    if tokenized_len > args.max_text_len:
        accelerator.print(
            f"\n  WARNING: text prompt tokenizes to {tokenized_len} tokens but "
            f"--max-text-len is {args.max_text_len}.\n"
            f"  Categories past the token budget will be truncated and invisible to the model.\n"
            f"  → Re-run with --max-text-len {tokenized_len + 16} to avoid truncation.\n"
        )
    else:
        accelerator.print(f"Text tokens  : {tokenized_len}  (budget: {args.max_text_len})")

    # Model
    # If max_text_len differs from the pretrained config, one internal projection
    # layer resizes — all backbone/encoder/decoder weights still load correctly.
    config = GroundingDinoConfig.from_pretrained(args.base_model)
    pretrained_text_len = config.max_text_len
    if args.max_text_len != pretrained_text_len:
        config.max_text_len = args.max_text_len
        model = GroundingDinoForObjectDetection.from_pretrained(
            args.base_model, config=config, ignore_mismatched_sizes=True,
        )
        accelerator.print(
            f"max_text_len : {pretrained_text_len} (pretrained) → {args.max_text_len} "
            f"(projection layer reinitialized)"
        )
    else:
        model = GroundingDinoForObjectDetection.from_pretrained(args.base_model)

    # Freeze BERT text backbone
    if args.freeze_text_encoder:
        n_frozen = 0
        for name, param in model.named_parameters():
            if "text_backbone" in name:
                param.requires_grad = False
                n_frozen += 1
        accelerator.print(f"Text encoder frozen  ({n_frozen} parameter tensors)")

    # Datasets
    train_ds = load_from_disk(str(hf_dataset_dir / args.split))
    val_ds   = load_from_disk(str(hf_dataset_dir / "val"))

    accelerator.print(f"Train images : {len(train_ds):,}")
    accelerator.print(f"Val images   : {len(val_ds):,}")
    if args.repeat_factor_sampling:
        accelerator.print(f"Sampling     : repeat factor (t={args.rfs_threshold})")

    if args.map_every_n_epochs > 0:
        accelerator.print("Building COCO ground truth index...")
        gt_coco = build_map_gt(val_ds, id2label)
    else:
        gt_coco = None

    collate_fn = GDinoCollateFn(processor, text, args.image_size, args.max_text_len)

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

    # Single param group — head LR multiplier not applicable (no reinitialized head)
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_steps  = (len(train_loader) * args.epochs) // args.grad_accum
    warmup_steps = int(args.warmup_ratio * total_steps)
    min_lr_ratio = args.min_lr_ratio

    def cosine_with_floor(current_step):
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)
        progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = LambdaLR(optimizer, lr_lambda=cosine_with_floor)

    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )

    accelerator.init_trackers("gdino_egoobjects", config=vars(args))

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
                outputs = model(**batch)
                loss    = outputs.loss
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
                accelerator.log(
                    {"train/loss": loss.item(), "train/lr": lr_now},
                    step=global_step,
                )
                progress.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr_now:.2e}")

        avg_train_loss = epoch_loss / len(train_loader)
        accelerator.print(f"\nEpoch {epoch + 1} — avg train loss: {avg_train_loss:.4f}")

        if (epoch + 1) % args.eval_every_n_epochs == 0:
            val_loss = evaluate(model, val_loader, accelerator)
            accelerator.print(f"Epoch {epoch + 1} — val loss: {val_loss:.4f}")
            accelerator.log({"val/loss": val_loss}, step=global_step)
            if val_loss < best_val_loss:
                best_val_loss = val_loss

        if gt_coco is not None and (epoch + 1) % args.map_every_n_epochs == 0:
            map_score = evaluate_map(
                model, accelerator, gt_coco, val_ds, processor, text,
                id2label, label2id, args.image_size, args.max_text_len,
                args.batch_size, args.num_workers,
                args.box_threshold, args.text_threshold,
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
            if val_loss < best_val_loss and accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)
                unwrapped.save_pretrained(str(output_dir / "best"))
                processor.save_pretrained(str(output_dir / "best"))
                accelerator.print(f"  New best saved  val loss: {val_loss:.4f}")

        model.train()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(str(output_dir / "last"))
        processor.save_pretrained(str(output_dir / "last"))
        accelerator.print(f"\nFinal checkpoint saved to {output_dir}/last")
        best_info = (f"mAP: {best_map:.4f}" if gt_coco is not None
                     else f"val loss: {best_val_loss:.4f}")
        accelerator.print(f"Best checkpoint saved to   {output_dir}/best  ({best_info})")
        accelerator.print("\nNext sequential phase:")
        accelerator.print(
            f"  python train_gdino.py "
            f"--base-model {output_dir}/best "
            f"--split train "
            f"--lr <lower_lr> "
            f"--output-dir runs/gdino/phase_next"
        )

    accelerator.end_training()


if __name__ == "__main__":
    main()
