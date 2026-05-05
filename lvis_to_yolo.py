#!/usr/bin/env python3
"""
Convert EgoObjects (LVIS format) dataset to YOLO format.
Uses symbolic links for images to avoid duplicating data.

Usage:
    python lvis_to_yolo.py \
        --dataset-dir egoObjectsDataset \
        --output-dir egoObjects_yolo \
        [--splits train eval]
"""

import json
import os
import argparse
from pathlib import Path
from collections import defaultdict


def lvis_to_yolo(dataset_dir: Path, output_dir: Path, splits: list[str]):
    dataset_dir = dataset_dir.resolve()
    output_dir = output_dir.resolve()

    # Map split name to JSON filename pattern
    split_file_map = {
        "train": dataset_dir / "EgoObjectsV1_unified_train.json",
        "eval":  dataset_dir / "EgoObjectsV1_unified_eval.json",
    }

    # Collect all category ids across splits to build a unified label map
    all_categories = {}
    split_data = {}

    for split in splits:
        json_path = split_file_map.get(split)
        if json_path is None or not json_path.exists():
            print(f"[WARN] No JSON found for split '{split}' at {json_path}, skipping.")
            continue
        print(f"Loading {json_path} ...")
        with open(json_path) as f:
            data = json.load(f)
        split_data[split] = data
        for cat in data["categories"]:
            all_categories[cat["id"]] = cat["name"]

    if not all_categories:
        raise RuntimeError("No categories found. Check your dataset directory.")

    # Build sorted category id -> yolo class index mapping
    sorted_cat_ids = sorted(all_categories.keys())
    cat_id_to_yolo = {cat_id: idx for idx, cat_id in enumerate(sorted_cat_ids)}

    # Write dataset.yaml
    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = output_dir / "dataset.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"path: {output_dir}\n")
        for split in splits:
            f.write(f"{split}: images/{split}\n")
        f.write(f"\nnc: {len(sorted_cat_ids)}\n")
        names_list = [all_categories[c] for c in sorted_cat_ids]
        f.write(f"names: {names_list}\n")
    print(f"Written {yaml_path}")

    # Write classes.txt
    classes_path = output_dir / "classes.txt"
    with open(classes_path, "w") as f:
        for cat_id in sorted_cat_ids:
            f.write(all_categories[cat_id] + "\n")
    print(f"Written {classes_path}")

    # Process each split
    for split, data in split_data.items():
        images_out_dir = output_dir / "images" / split
        labels_out_dir = output_dir / "labels" / split
        images_out_dir.mkdir(parents=True, exist_ok=True)
        labels_out_dir.mkdir(parents=True, exist_ok=True)

        # Build image id -> image info map
        id_to_image = {img["id"]: img for img in data["images"]}

        # Group annotations by image id
        anns_by_image = defaultdict(list)
        for ann in data.get("annotations", []):
            anns_by_image[ann["image_id"]].append(ann)

        linked = 0
        skipped = 0

        for img_id, img_info in id_to_image.items():
            # LVIS stores relative paths like "images/train2017/000000123456.jpg"
            # or just a filename. Resolve the actual source path.
            img_rel = img_info.get("file_name", "")
            src_path = dataset_dir / img_rel

            # Fallback: try directly under dataset_dir/images/
            if not src_path.exists():
                src_path = dataset_dir / "images" / Path(img_rel).name

            if not src_path.exists():
                skipped += 1
                continue

            img_w = img_info["width"]
            img_h = img_info["height"]
            stem = src_path.stem
            suffix = src_path.suffix

            # --- Symbolic link for image ---
            link_path = images_out_dir / (stem + suffix)
            if not link_path.exists():
                os.symlink(src_path, link_path)
            linked += 1

            # --- YOLO label file ---
            label_path = labels_out_dir / (stem + ".txt")
            lines = []
            for ann in anns_by_image[img_id]:
                cat_id = ann["category_id"]
                if cat_id not in cat_id_to_yolo:
                    continue
                yolo_cls = cat_id_to_yolo[cat_id]

                # LVIS bbox is [x, y, width, height] in pixels (COCO style)
                x, y, w, h = ann["bbox"]
                # Convert to YOLO normalised cx, cy, w, h
                cx = (x + w / 2) / img_w
                cy = (y + h / 2) / img_h
                nw = w / img_w
                nh = h / img_h
                # Clamp to [0, 1]
                cx, cy, nw, nh = (
                    max(0.0, min(1.0, cx)),
                    max(0.0, min(1.0, cy)),
                    max(0.0, min(1.0, nw)),
                    max(0.0, min(1.0, nh)),
                )
                lines.append(f"{yolo_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            with open(label_path, "w") as lf:
                lf.write("\n".join(lines))

        print(
            f"[{split}] {linked} images symlinked, "
            f"{skipped} skipped (source not found), "
            f"{len(anns_by_image)} images with annotations."
        )

    print("\nDone! Output structure:")
    print(f"  {output_dir}/")
    print(f"  ├── dataset.yaml")
    print(f"  ├── classes.txt")
    print(f"  ├── images/")
    for split in splits:
        print(f"  │   └── {split}/   <- symlinks")
    print(f"  └── labels/")
    for split in splits:
        print(f"      └── {split}/   <- .txt files")


def main():
    parser = argparse.ArgumentParser(description="Convert EgoObjects LVIS -> YOLO (with symlinks)")
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("egoObjectsDataset"),
        help="Root of the EgoObjects dataset (contains JSON files and images/)"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("egoObjects_yolo"),
        help="Where to write the YOLO dataset"
    )
    parser.add_argument(
        "--splits", nargs="+", default=["train", "eval"],
        choices=["train", "eval"],
        help="Which splits to convert"
    )
    args = parser.parse_args()
    lvis_to_yolo(args.dataset_dir, args.output_dir, args.splits)


if __name__ == "__main__":
    main()