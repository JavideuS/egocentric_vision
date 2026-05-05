#!/usr/bin/env python3
"""
create_ego_coco_split.py

Builds a curated dataset that anchors on COCO 80 categories (which RT-DETRv2
already knows from pretraining) and extends with the N most image-rich
EgoObjects frequent/common categories not covered by COCO.

The output is a self-contained split under hf_dataset/ego_coco_<N>/ with its
own id2label.json, so train.py works unchanged:

  python scripts/train.py \\
    --base-model PekingU/rtdetr_v2_r18vd \\
    --hf-dataset hf_dataset/ego_coco_70 \\
    --split train \\
    --lr 5e-5 --epochs 10 --batch-size 8 \\
    --output-dir runs/ego_coco_70

Usage:
  python scripts/create_ego_coco_split.py
  python scripts/create_ego_coco_split.py --extra-classes 50
  python scripts/create_ego_coco_split.py --extra-classes 100 --min-images 100
"""
import json
import argparse
from pathlib import Path
from collections import defaultdict

from datasets import Dataset, Features, Sequence, Value, Image as HFImage
from tqdm import tqdm


# ── COCO 80 category names ───────────────────────────────────────────────────

COCO_NAMES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
}

# COCO name → candidate EgoObjects names (tried in order, first match wins)
COCO_TO_EGO = {
    "tv":           ["television", "tv monitor", "monitor"],
    "couch":        ["sofa", "couch"],
    "hair drier":   ["hair dryer", "hair drier"],
    "cell phone":   ["mobile phone", "smartphone", "telephone", "phone"],
    "potted plant": ["plant", "houseplant", "flower pot"],
    "frisbee":      ["flying disc", "frisbee"],
    "keyboard":     ["computer keyboard", "keyboard"],
    "mouse":        ["computer mouse", "mouse"],
    "remote":       ["remote control", "remote"],
    "dining table": ["dining table", "table", "dinner table"],
    "sports ball":  ["sports ball", "ball"],
    "hot dog":      ["hot dog", "hotdog"],
}


FEATURES = Features({
    "image_id": Value("int64"),
    "image": HFImage(),
    "width": Value("int32"),
    "height": Value("int32"),
    "objects": {
        "bbox": Sequence(Sequence(Value("float32"), length=4)),
        "label": Sequence(Value("int64")),
        "area": Sequence(Value("float32")),
        "is_main": Sequence(Value("bool")),
    },
})


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Build a COCO-anchored EgoObjects subset for tractable fine-tuning."
    )
    p.add_argument("--dataset-root", default="egoObjectsDataset",
                   help="Dir with images/ and EgoObjects JSON files")
    p.add_argument("--output-dir", default="hf_dataset",
                   help="Base hf_dataset dir (split saved as a subdir here)")
    p.add_argument("--extra-classes", type=int, default=70,
                   help="EgoObjects frequent/common categories to add beyond COCO (default: 70)")
    p.add_argument("--min-images", type=int, default=50,
                   help="Minimum training images for a category to be eligible as an extra (default: 50)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ── Category selection ────────────────────────────────────────────────────────

def resolve_coco_in_ego(ego_cats_by_name: dict) -> tuple[dict, list]:
    """
    For each COCO category, find the best-matching EgoObjects category.
    Returns (matched: {coco_name: ego_cat}, unmatched: [coco_name]).
    """
    matched, unmatched = {}, []
    for coco_name in sorted(COCO_NAMES):
        candidates = COCO_TO_EGO.get(coco_name, [coco_name])
        found = None
        for candidate in candidates:
            if candidate in ego_cats_by_name:
                found = ego_cats_by_name[candidate]
                break
        if found:
            matched[coco_name] = found
        else:
            unmatched.append(coco_name)
    return matched, unmatched


def count_images_per_cat(train_json_path: Path) -> dict:
    """Count distinct training images containing each category_id."""
    with open(train_json_path) as f:
        data = json.load(f)
    images_per_cat = defaultdict(set)
    for ann in data["annotations"]:
        images_per_cat[ann["category_id"]].add(ann["image_id"])
    return {cat_id: len(img_ids) for cat_id, img_ids in images_per_cat.items()}


def select_extras(ego_cats: list, matched_ego_ids: set,
                  img_counts: dict, n: int, min_images: int) -> list:
    """
    From EgoObjects frequent+common categories not already matched to COCO,
    pick the top-N by training image count (descending).
    """
    candidates = []
    for cat in ego_cats:
        if cat["id"] in matched_ego_ids:
            continue
        if cat["frequency"] == "rare":
            continue
        count = img_counts.get(cat["id"], 0)
        if count >= min_images:
            candidates.append((count, cat))
    candidates.sort(key=lambda x: -x[0])
    return [cat for _, cat in candidates[:n]]


def build_label_map(selected_cats: list) -> tuple[dict, dict, dict, list]:
    """Assign contiguous 0-indexed labels sorted by EgoObjects category ID."""
    sorted_cats = sorted(selected_cats, key=lambda c: c["id"])
    cat_id_to_label = {cat["id"]: idx for idx, cat in enumerate(sorted_cats)}
    id2label        = {idx: cat["name"] for idx, cat in enumerate(sorted_cats)}
    label2id        = {cat["name"]: idx for idx, cat in enumerate(sorted_cats)}
    return cat_id_to_label, id2label, label2id, sorted_cats


# ── Dataset building ─────────────────────────────────────────────────────────

def filter_split(json_path: Path, subset_key: str | None,
                 cat_id_to_label: dict) -> tuple[list, dict]:
    """
    Load a JSON split and index annotations by image, keeping only
    annotations whose category is in cat_id_to_label.
    Returns (images list, ann_by_image dict).
    """
    with open(json_path) as f:
        data = json.load(f)

    ann_by_image = defaultdict(list)
    for ann in data["annotations"]:
        cat_id = ann.get("category_id") or ann.get("_category_id")
        if cat_id and cat_id in cat_id_to_label:
            ann_by_image[ann["image_id"]].append(ann)

    images = data["images"]
    if subset_key:
        images = [img for img in images if img.get("subset") == subset_key]

    return images, ann_by_image


def generate_examples(images, ann_by_image, images_dir, cat_id_to_label):
    missing = skipped = 0
    for img_info in images:
        img_path = images_dir / img_info["url"]
        if not img_path.exists():
            missing += 1
            continue

        anns = ann_by_image.get(img_info["id"], [])
        bboxes, labels, areas, is_mains = [], [], [], []
        for ann in anns:
            cat_id = ann.get("category_id") or ann.get("_category_id")
            if cat_id not in cat_id_to_label:
                continue
            bboxes.append([float(v) for v in ann["bbox"]])
            labels.append(cat_id_to_label[cat_id])
            areas.append(float(ann.get("area", ann["bbox"][2] * ann["bbox"][3])))
            is_mains.append(bool(ann.get("is_main", False)))

        if not bboxes:
            skipped += 1
            continue

        yield {
            "image_id":  img_info["id"],
            "image":     str(img_path),
            "width":     img_info["width"],
            "height":    img_info["height"],
            "objects": {
                "bbox":    bboxes,
                "label":   labels,
                "area":    areas,
                "is_main": is_mains,
            },
        }

    if missing:
        print(f"    Warning: {missing} images skipped (file not found on disk)")
    if skipped:
        print(f"    Skipped: {skipped} images with no selected-category annotations")


def save_split(images, ann_by_image, images_dir, cat_id_to_label, output_path, desc):
    examples = list(tqdm(
        generate_examples(images, ann_by_image, images_dir, cat_id_to_label),
        total=len(images),
        desc=desc,
    ))
    ds = Dataset.from_list(examples, features=FEATURES)
    ds.save_to_disk(str(output_path))
    return ds


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    output_dir   = Path(args.output_dir)
    images_dir   = dataset_root / "images"
    train_json   = dataset_root / "EgoObjectsV1_unified_train.json"
    eval_json    = dataset_root / "EgoObjectsV1_unified_eval.json"
    cat_meta_src = output_dir / "cat_meta.json"

    for p in [images_dir, train_json, eval_json, cat_meta_src]:
        if not p.exists():
            raise FileNotFoundError(
                f"Expected path not found: {p}\n"
                f"Run prepare_dataset.py before this script."
            )

    # Load EgoObjects category list
    print("Loading EgoObjects category metadata...")
    with open(cat_meta_src) as f:
        raw = json.load(f)
    ego_cats = list(raw.values())  # [{id, name, frequency}, ...]
    ego_cats_by_name = {cat["name"]: cat for cat in ego_cats}

    # Count training images per category
    print("Counting training images per category...")
    img_counts = count_images_per_cat(train_json)

    # Match COCO names to EgoObjects categories
    matched, unmatched = resolve_coco_in_ego(ego_cats_by_name)
    matched_ego_ids = {cat["id"] for cat in matched.values()}

    print(f"\nCOCO categories matched in EgoObjects: {len(matched)} / {len(COCO_NAMES)}")
    if unmatched:
        print(f"  Not found ({len(unmatched)}): {', '.join(sorted(unmatched))}")
        print("  These COCO categories have no EgoObjects annotations and are excluded.")

    # Select extra categories from EgoObjects frequent+common
    extras = select_extras(
        ego_cats, matched_ego_ids, img_counts,
        n=args.extra_classes, min_images=args.min_images,
    )

    print(f"\nExtra EgoObjects categories selected: {len(extras)} / {args.extra_classes} requested")
    print(f"  {'Name':<35} {'Tier':<10} {'Images':>7}")
    print(f"  {'-'*35} {'-'*10} {'-'*7}")
    for cat in extras:
        print(f"  {cat['name']:<35} {cat['frequency']:<10} {img_counts.get(cat['id'], 0):>7,}")

    if len(extras) < args.extra_classes:
        print(f"\n  Note: only {len(extras)} extras met the --min-images {args.min_images} threshold.")
        print(f"  Lower --min-images to include more categories.")

    # Build final label space
    selected_cats = list(matched.values()) + extras
    cat_id_to_label, id2label, label2id, sorted_cats = build_label_map(selected_cats)

    n_total    = len(selected_cats)
    split_name = f"ego_coco_{args.extra_classes}"
    split_dir  = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    tier_counts = defaultdict(int)
    for cat in sorted_cats:
        tier_counts[cat.get("frequency", "unknown")] += 1

    print(f"\nFinal label space: {n_total} categories")
    for tier, count in sorted(tier_counts.items()):
        print(f"  {tier:<10}: {count}")
    print(f"Output : {split_dir}/")

    # Save label maps inside the split dir (self-contained for train.py)
    with open(split_dir / "id2label.json", "w") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, indent=2)
    with open(split_dir / "label2id.json", "w") as f:
        json.dump({k: str(v) for k, v in label2id.items()}, f, indent=2)
    with open(split_dir / "cat_meta.json", "w") as f:
        json.dump({str(cat["id"]): cat for cat in sorted_cats}, f, indent=2)

    # Train split
    print("\nFiltering train split...")
    train_images, train_anns = filter_split(train_json, subset_key=None,
                                            cat_id_to_label=cat_id_to_label)
    train_ds = save_split(train_images, train_anns, images_dir,
                          cat_id_to_label, split_dir / "train", "  train")

    # Val split
    print("\nFiltering val split...")
    val_images, val_anns = filter_split(eval_json, subset_key="val",
                                        cat_id_to_label=cat_id_to_label)
    val_ds = save_split(val_images, val_anns, images_dir,
                        cat_id_to_label, split_dir / "val", "  val")

    print(f"""
Done.
  train : {len(train_ds):>6,} images  →  {split_dir}/train
  val   : {len(val_ds):>6,} images  →  {split_dir}/val
  {n_total} categories  ({len(matched)} COCO-matched  +  {len(extras)} extra)

To train from the original COCO-pretrained weights:

  python scripts/train.py \\
    --base-model PekingU/rtdetr_v2_r18vd \\
    --hf-dataset {split_dir} \\
    --split train \\
    --lr 5e-5 --epochs 10 --batch-size 8 \\
    --output-dir runs/ego_coco_{args.extra_classes}
""")


if __name__ == "__main__":
    main()
