#!/usr/bin/env python3
"""
Converts EgoObjects annotations to HuggingFace Dataset Arrow files.
Run once before training — output loads instantly on subsequent runs.

EgoObjects quirks vs standard COCO/LVIS:
  - Categories live in a separate metadata JSON (not in train/eval JSONs)
  - Image filename is in 'url' field (not 'file_name')
  - No 'iscrowd' field in annotations; 'is_main' marks primary objects
  - Eval JSON mixes 'val' and 'test' subsets via a 'subset' field
  - Image IDs are large 64-bit ints (not sequential)

Usage:
  python scripts/prepare_dataset.py
  python scripts/prepare_dataset.py --main-only        # main objects only (fewer categories)
  python scripts/prepare_dataset.py --dataset-root /path/to/egoObjectsDataset
"""
import json
import argparse
from pathlib import Path
from collections import defaultdict

from datasets import Dataset, Features, Sequence, Value, Image as HFImage
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset-root", default="egoObjectsDataset",
        help="Dir containing images/ and the three JSON files (default: egoObjectsDataset)",
    )
    p.add_argument(
        "--output-dir", default="hf_dataset",
        help="Where to write Arrow files and label maps (default: hf_dataset)",
    )
    p.add_argument(
        "--main-only", action="store_true",
        help="Keep only is_main=True annotations — cuts to ~206 categories, "
             "useful for a cleaner fine-tune on main foreground objects",
    )
    return p.parse_args()


# Schema for RT-DETRv2 training. Bboxes stay in COCO format [x, y, w, h];
# RTDetrV2ImageProcessor handles conversion to [cx, cy, w, h] normalized.
FEATURES = Features({
    "image_id": Value("int64"),
    "image": HFImage(),       # stores path, PIL-decodes lazily at access time
    "width": Value("int32"),
    "height": Value("int32"),
    "objects": {
        "bbox": Sequence(Sequence(Value("float32"), length=4)),
        "label": Sequence(Value("int64")),   # contiguous 0-indexed, see id2label.json
        "area": Sequence(Value("float32")),
        "is_main": Sequence(Value("bool")),
    },
})


def build_category_maps(categories):
    """
    LVIS/EgoObjects category IDs are sparse (gaps between IDs).
    Sort by ID and assign contiguous 0-indexed labels so the model
    head has no gaps. The mapping is saved to id2label.json.
    """
    sorted_cats = sorted(categories, key=lambda c: c["id"])
    cat_id_to_label = {cat["id"]: idx for idx, cat in enumerate(sorted_cats)}
    id2label = {idx: cat["name"] for idx, cat in enumerate(sorted_cats)}
    label2id = {cat["name"]: idx for idx, cat in enumerate(sorted_cats)}
    cat_meta = {cat["id"]: cat for cat in sorted_cats}
    return cat_id_to_label, id2label, label2id, cat_meta


def build_ann_index(annotations, main_only=False):
    idx = defaultdict(list)
    for ann in annotations:
        if main_only and not ann.get("is_main", False):
            continue
        idx[ann["image_id"]].append(ann)
    return idx


def generate_examples(images, ann_index, images_dir, cat_id_to_label):
    missing = 0
    for img_info in images:
        img_path = images_dir / img_info["url"]
        if not img_path.exists():
            missing += 1
            continue

        img_id = img_info["id"]
        anns = ann_index.get(img_id, [])

        bboxes, labels, areas, is_mains = [], [], [], []
        for ann in anns:
            # Some eval secondary-object annotations have '_category_id' but not 'category_id'
            cat_id = ann.get("category_id") or ann.get("_category_id")
            if cat_id is None or cat_id not in cat_id_to_label:
                continue
            bboxes.append([float(v) for v in ann["bbox"]])
            labels.append(cat_id_to_label[cat_id])
            areas.append(float(ann.get("area", ann["bbox"][2] * ann["bbox"][3])))
            is_mains.append(bool(ann.get("is_main", False)))

        yield {
            "image_id": img_id,
            "image": str(img_path),
            "width": img_info["width"],
            "height": img_info["height"],
            "objects": {
                "bbox": bboxes,
                "label": labels,
                "area": areas,
                "is_main": is_mains,
            },
        }

    if missing:
        print(f"  Warning: {missing} images skipped (file not found on disk)")


def save_split(images, ann_index, images_dir, cat_id_to_label, output_path, desc):
    examples = list(tqdm(
        generate_examples(images, ann_index, images_dir, cat_id_to_label),
        total=len(images),
        desc=desc,
    ))
    ds = Dataset.from_list(examples, features=FEATURES)
    ds.save_to_disk(str(output_path))
    return ds


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images_dir = dataset_root / "images"
    meta_path  = dataset_root / "EgoObjectsV1_unified_metadata.json"
    train_path = dataset_root / "EgoObjectsV1_unified_train.json"
    eval_path  = dataset_root / "EgoObjectsV1_unified_eval.json"

    for p in [images_dir, meta_path, train_path, eval_path]:
        if not p.exists():
            raise FileNotFoundError(f"Expected path not found: {p}")

    # --- Categories (metadata JSON only) ---
    print("Loading categories from metadata...")
    with open(meta_path) as f:
        meta = json.load(f)
    categories = meta["categories"]
    cat_id_to_label, id2label, label2id, cat_meta = build_category_maps(categories)

    with open(output_dir / "id2label.json", "w") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, indent=2)
    with open(output_dir / "label2id.json", "w") as f:
        json.dump({k: str(v) for k, v in label2id.items()}, f, indent=2)
    # cat_meta includes frequency ('rare'/'common'/'frequent') — used by create_mini_split.py
    with open(output_dir / "cat_meta.json", "w") as f:
        json.dump({str(k): v for k, v in cat_meta.items()}, f, indent=2)

    freq_counts = defaultdict(int)
    for cat in categories:
        freq_counts[cat["frequency"]] += 1
    print(f"  {len(categories)} categories — {dict(freq_counts)}")
    if args.main_only:
        print("  --main-only: keeping is_main=True annotations only")

    # --- Train ---
    print("\nProcessing train split...")
    with open(train_path) as f:
        train_data = json.load(f)
    train_ann_idx = build_ann_index(train_data["annotations"], main_only=args.main_only)
    train_ds = save_split(
        train_data["images"], train_ann_idx, images_dir,
        cat_id_to_label, output_dir / "train", "  train",
    )

    # --- Val + Test (both live in the eval JSON, separated by 'subset' field) ---
    print("\nProcessing val/test splits...")
    with open(eval_path) as f:
        eval_data = json.load(f)

    val_images  = [img for img in eval_data["images"] if img.get("subset") == "val"]
    test_images = [img for img in eval_data["images"] if img.get("subset") == "test"]
    eval_ann_idx = build_ann_index(eval_data["annotations"], main_only=args.main_only)

    val_ds = save_split(
        val_images, eval_ann_idx, images_dir,
        cat_id_to_label, output_dir / "val", "  val",
    )
    test_ds = save_split(
        test_images, eval_ann_idx, images_dir,
        cat_id_to_label, output_dir / "test", "  test",
    )

    print(f"\nDone.")
    print(f"  train : {len(train_ds):>6,} images  →  {output_dir}/train")
    print(f"  val   : {len(val_ds):>6,} images  →  {output_dir}/val")
    print(f"  test  : {len(test_ds):>6,} images  →  {output_dir}/test")
    print(f"  label maps saved to {output_dir}/")


if __name__ == "__main__":
    main()
