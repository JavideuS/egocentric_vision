#!/usr/bin/env python3
"""
create_mini_split.py

Creates stratified mini-splits from EgoObjects for fine-tuning under time/VRAM constraints.

Strategy: balanced (default)
  Single mini-dataset (~10K images) that samples from all three frequency tiers
  (rare/common/frequent) to keep broad category coverage. Use this for
  hyperparameter search and single-session experiments.

Strategy: sequential
  Three ordered splits intended for incremental fine-tuning:
    1. mini_frequent/ — domain adaptation pass (well-represented categories)
    2. mini_common/   — refinement pass (medium-frequency categories)
    3. mini_rare/     — long-tail pass (rare categories, most forgetting-sensitive)
  Recommended LR schedule: 1e-4 → 5e-5 → 1e-5 across rounds.
  Optionally enable --replay to mix 10% of the previous split into each round.

Sampling method:
  Images are bucketed by the main object's category frequency tier.
  This uses the is_main=True annotation to identify the ego-centric focus object
  of each image, giving a clean partition that reflects the dataset's intent.

Usage:
  python scripts/create_mini_split.py
  python scripts/create_mini_split.py --strategy sequential --target 12000
  python scripts/create_mini_split.py --strategy balanced --target 5000
  python scripts/create_mini_split.py --strategy sequential --replay
"""
import json
import random
import argparse
from pathlib import Path
from collections import defaultdict

from datasets import Dataset, Features, Sequence, Value, Image as HFImage
from tqdm import tqdm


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

# Fraction of --target assigned to each tier in balanced mode.
# Rare gets the largest share because it has 428 categories but proportionally
# fewer images — without the boost, a random sample would barely cover them.
BALANCED_FRACTIONS = {"rare": 0.50, "common": 0.25, "frequent": 0.25}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", default="egoObjectsDataset",
                   help="Dir with images/ and JSON files")
    p.add_argument("--output-dir", default="hf_dataset",
                   help="Base output dir — splits saved as subdirs here")
    p.add_argument("--strategy", choices=["balanced", "sequential"], default="balanced")
    p.add_argument("--target", type=int, default=10_000,
                   help="Total images to sample (balanced) or per-tier (sequential)")
    p.add_argument("--main-only", action="store_true",
                   help="Keep only is_main=True annotations in the output")
    p.add_argument("--replay", action="store_true",
                   help="(sequential only) Mix 10%% of previous tier into each subsequent split")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def load_metadata(dataset_root):
    meta_path = dataset_root / "EgoObjectsV1_unified_metadata.json"
    with open(meta_path) as f:
        meta = json.load(f)
    # cat_id → frequency tier
    cat_freq = {cat["id"]: cat["frequency"] for cat in meta["categories"]}
    return cat_freq


def load_label_maps(output_dir):
    with open(output_dir / "id2label.json") as f:
        id2label = {int(k): v for k, v in json.load(f).items()}
    with open(output_dir / "label2id.json") as f:
        label2id = {k: int(v) for k, v in json.load(f).items()}
    with open(output_dir / "cat_meta.json") as f:
        cat_meta = json.load(f)  # str(orig_cat_id) → {id, name, frequency}
    # contiguous label_idx → frequency
    label_to_freq = {}
    for orig_id_str, info in cat_meta.items():
        name = info["name"]
        if name in label2id:
            label_to_freq[label2id[name]] = info["frequency"]
    return id2label, label2id, label_to_freq


def build_tier_buckets(train_json_path, cat_freq):
    """
    Bucket train images by the frequency tier of their main object.
    Returns {tier: [image_info_dict, ...]} and the full annotations index.
    """
    with open(train_json_path) as f:
        data = json.load(f)

    # image_id → main category frequency
    ann_by_image = defaultdict(list)
    for ann in data["annotations"]:
        ann_by_image[ann["image_id"]].append(ann)

    buckets = defaultdict(list)
    unclassified = 0

    for img_info in data["images"]:
        img_id = img_info["id"]
        anns = ann_by_image.get(img_id, [])

        # Prefer the is_main annotation to determine the image's primary tier.
        main_anns = [a for a in anns if a.get("is_main")]
        anchor_ann = main_anns[0] if main_anns else (anns[0] if anns else None)

        if anchor_ann is None:
            unclassified += 1
            continue

        tier = cat_freq.get(anchor_ann["category_id"])
        if tier is None:
            unclassified += 1
            continue

        # Attach annotations to image info for later use
        img_info["_anns"] = anns
        buckets[tier].append(img_info)

    if unclassified:
        print(f"  Note: {unclassified} images have no classifiable main annotation (skipped)")
    return buckets, ann_by_image, data["images"]


# --------------------------------------------------------------------------- #
# Dataset generation
# --------------------------------------------------------------------------- #

def generate_examples(images, images_dir, cat_freq, label2id, main_only=False):
    """Yield one HF-format example per image. Expects img_info to have '_anns'."""
    # Build label mapping: original cat_id → contiguous label_idx
    # We reconstruct this from label2id (name-based) and cat names from metadata
    # Since we already have label2id and cat names, we need cat_id → label_idx.
    # This is available via cat_meta, but we keep generate_examples self-contained
    # by accepting label2id {name: idx} and using annotation's category_id indirectly.
    # To avoid an extra arg, we'll use the cat_freq keys to get names from metadata.
    # Simpler: accept cat_id_to_label directly.
    raise NotImplementedError("use _generate_examples_with_map instead")


def _generate_examples_with_map(images, images_dir, cat_id_to_label, main_only=False):
    missing = 0
    for img_info in images:
        img_path = images_dir / img_info["url"]
        if not img_path.exists():
            missing += 1
            continue

        anns = img_info.get("_anns", [])
        if main_only:
            anns = [a for a in anns if a.get("is_main")]

        bboxes, labels, areas, is_mains = [], [], [], []
        for ann in anns:
            cat_id = ann["category_id"]
            if cat_id not in cat_id_to_label:
                continue
            bboxes.append([float(v) for v in ann["bbox"]])
            labels.append(cat_id_to_label[cat_id])
            areas.append(float(ann.get("area", ann["bbox"][2] * ann["bbox"][3])))
            is_mains.append(bool(ann.get("is_main", False)))

        yield {
            "image_id": img_info["id"],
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


def build_cat_id_to_label(cat_meta):
    """Reconstruct orig_cat_id → label_idx from cat_meta + id2label ordering."""
    sorted_cats = sorted(cat_meta.values(), key=lambda c: c["id"])
    return {cat["id"]: idx for idx, cat in enumerate(sorted_cats)}


def save_split(images, images_dir, cat_id_to_label, output_path, desc, main_only=False):
    examples = list(tqdm(
        _generate_examples_with_map(images, images_dir, cat_id_to_label, main_only),
        total=len(images),
        desc=desc,
    ))
    ds = Dataset.from_list(examples, features=FEATURES)
    ds.save_to_disk(str(output_path))
    return ds


# --------------------------------------------------------------------------- #
# Sampling strategies
# --------------------------------------------------------------------------- #

def sample_balanced(buckets, target, rng):
    """
    Draw from each tier according to BALANCED_FRACTIONS.
    If a tier has fewer images than its quota, take all and redistribute the surplus.
    """
    selected = {}
    remaining_target = target
    remaining_tiers = list(BALANCED_FRACTIONS.keys())

    # Two-pass: first pass honours fractions, second redistributes shortfall
    quotas = {t: int(target * f) for t, f in BALANCED_FRACTIONS.items()}

    for tier in list(quotas.keys()):
        available = buckets.get(tier, [])
        quota = quotas[tier]
        if len(available) <= quota:
            selected[tier] = list(available)
            shortfall = quota - len(available)
            # Redistribute shortfall to other tiers proportionally
            other_tiers = [t for t in quotas if t != tier]
            if other_tiers:
                bonus = shortfall // len(other_tiers)
                for t in other_tiers:
                    quotas[t] += bonus
        else:
            selected[tier] = rng.sample(available, quota)

    combined = []
    seen_ids = set()
    for imgs in selected.values():
        for img in imgs:
            if img["id"] not in seen_ids:
                combined.append(img)
                seen_ids.add(img["id"])

    return combined


def sample_per_tier(bucket, n, rng):
    if len(bucket) <= n:
        return list(bucket)
    return rng.sample(bucket, n)


def add_replay(current_images, previous_images, replay_fraction, rng):
    """Mix a fraction of previous split into current to reduce forgetting."""
    n_replay = max(1, int(len(current_images) * replay_fraction))
    replay = rng.sample(previous_images, min(n_replay, len(previous_images)))
    # Deduplicate by image_id
    seen = {img["id"] for img in current_images}
    added = [img for img in replay if img["id"] not in seen]
    return current_images + added


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    args = parse_args()
    rng = random.Random(args.seed)

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    images_dir = dataset_root / "images"
    train_json = dataset_root / "EgoObjectsV1_unified_train.json"

    for p in [images_dir, train_json, output_dir / "cat_meta.json"]:
        if not p.exists():
            raise FileNotFoundError(
                f"Expected path not found: {p}\n"
                f"Run prepare_dataset.py before create_mini_split.py."
            )

    # Load mappings
    print("Loading metadata and label maps...")
    cat_freq = load_metadata(dataset_root)
    _, label2id, _ = load_label_maps(output_dir)

    with open(output_dir / "cat_meta.json") as f:
        cat_meta_raw = json.load(f)
    cat_meta = {int(k): v for k, v in cat_meta_raw.items()}
    cat_id_to_label = build_cat_id_to_label(cat_meta)

    # Build tier buckets from train JSON
    print("Bucketing train images by main object frequency tier...")
    buckets, _, _ = build_tier_buckets(train_json, cat_freq)

    for tier, imgs in buckets.items():
        print(f"  {tier:>9}: {len(imgs):>6,} images")

    # ------------------------------------------------------------------ #
    if args.strategy == "balanced":
        print(f"\nStrategy: balanced  (target={args.target:,} images)")
        selected = sample_balanced(buckets, args.target, rng)
        print(f"  Selected: {len(selected):,} images after deduplication")

        save_split(
            selected, images_dir, cat_id_to_label,
            output_dir / "mini_train", "  Saving mini_train",
            main_only=args.main_only,
        )
        print(f"\nSaved: {output_dir}/mini_train")
        print("Use this in train.py by swapping 'train' → 'mini_train' in Dataset.load_from_disk()")

    # ------------------------------------------------------------------ #
    elif args.strategy == "sequential":
        tier_order = ["frequent", "common", "rare"]
        tier_names = ["mini_frequent", "mini_common", "mini_rare"]
        per_tier_target = args.target // len(tier_order)

        print(f"\nStrategy: sequential  ({per_tier_target:,} images per tier)")
        if args.replay:
            print("  Replay enabled: 10% of previous split mixed into each subsequent split")

        saved_splits = {}
        prev_images = []

        for tier, split_name in zip(tier_order, tier_names):
            bucket = buckets.get(tier, [])
            sampled = sample_per_tier(bucket, per_tier_target, rng)

            if args.replay and prev_images:
                sampled = add_replay(sampled, prev_images, replay_fraction=0.10, rng=rng)

            print(f"\n  {split_name}: {len(sampled):,} images  (tier={tier})")
            ds = save_split(
                sampled, images_dir, cat_id_to_label,
                output_dir / split_name, f"  Saving {split_name}",
                main_only=args.main_only,
            )
            saved_splits[split_name] = ds
            prev_images = bucket  # use full tier bucket as replay pool for next round

        print(f"""
Sequential splits saved. Suggested training schedule:

  Round 1 — domain adaptation (frequent categories)
    dataset : {output_dir}/mini_frequent
    lr      : 1e-4
    epochs  : 5-8

  Round 2 — refinement (common categories)
    dataset : {output_dir}/mini_common
    base_model: <checkpoint from round 1>
    lr      : 5e-5
    epochs  : 5-8

  Round 3 — long-tail (rare categories)
    dataset : {output_dir}/mini_rare
    base_model: <checkpoint from round 2>
    lr      : 1e-5
    epochs  : 5-8
""")


if __name__ == "__main__":
    main()
