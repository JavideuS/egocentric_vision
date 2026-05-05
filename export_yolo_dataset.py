#!/usr/bin/env python3
"""
Export EgoObjectsV1 dataset → Ultralytics YOLO format directly from JSONs OR from HF arrow dataset.
Output layout:
  yolo_dataset/ego_objects/
    dataset.yaml
    images/train/   (symlinks to egoObjectsDataset/images/)
    images/val/
    labels/train/   (one .txt per image, YOLO format)
    labels/val/
YOLO label format per line: <class_id> <cx> <cy> <w> <h>  (all normalized 0-1)
"""
import argparse
import json
import os
from pathlib import Path
import yaml
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ego-dataset", default="src/egocentric_vision/egoObjectsDataset", help="Path to egoObjectsDataset directory (used for images, and for JSON labels if --hf-dataset is not provided)")
    p.add_argument("--hf-dataset", default="", help="Optional: Path to HuggingFace dataset (e.g., src/egocentric_vision/hf_dataset/ego_coco_30). If provided, labels are read from here instead of JSONs.")
    p.add_argument("--output-dir", default="yolo_dataset/ego_objects", help="Path to output YOLO dataset directory")
    return p.parse_args()


def export_split_hf(split_dir: Path, dataset_images_dir: Path, images_dir: Path, labels_dir: Path) -> tuple[int, int]:
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    from datasets import load_from_disk, Image as HFImage
    print(f"Loading HF dataset split from {split_dir}...")
    ds = load_from_disk(str(split_dir))
    ds_nodecode = ds.cast_column("image", HFImage(decode=False))

    skipped_symlink = 0
    skipped_no_path = 0

    for ex in tqdm(ds_nodecode, desc=f"  {labels_dir.parent.name}/{labels_dir.name}", leave=False):
        img_info = ex.get("image", {})
        raw_path = img_info.get("path") if isinstance(img_info, dict) else None

        if not raw_path:
            skipped_no_path += 1
            continue

        filename = Path(raw_path).name
        img_path = dataset_images_dir / filename

        if not img_path.exists():
            skipped_no_path += 1
            continue

        # Symlink image so Ultralytics finds it alongside the label
        link = images_dir / filename
        if not link.exists():
            try:
                link.symlink_to(img_path.resolve())
            except Exception as e:
                print(f"  [WARN] symlink failed for {img_path}: {e}")
                skipped_symlink += 1
                continue

        w, h = float(ex["width"]), float(ex["height"])
        bboxes = ex["objects"]["bbox"]
        labels = ex["objects"]["label"]

        lines = []
        for (x, y, bw, bh), cls in zip(bboxes, labels):
            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            
            # Clamp to [0, 1] to guard against annotation noise
            cx  = max(0.0, min(1.0, cx))
            cy  = max(0.0, min(1.0, cy))
            nw  = max(0.0, min(1.0, bw / w))
            nh  = max(0.0, min(1.0, bh / h))
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        label_file = labels_dir / (Path(filename).stem + ".txt")
        label_file.write_text("\n".join(lines))

    return skipped_symlink, skipped_no_path


def export_split_json(json_path: Path, dataset_images_dir: Path, images_dir: Path, labels_dir: Path, id2yoloclass: dict) -> tuple[int, int]:
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {json_path.name}...")
    with open(json_path) as f:
        data = json.load(f)

    img_id2info = {img['id']: img for img in data['images']}
    img_id2annos = {img['id']: [] for img in data['images']}

    if 'annotations' in data:
        for ann in data['annotations']:
            img_id2annos[ann['image_id']].append(ann)

    skipped_symlink = 0
    skipped_no_path = 0

    for img_id, img_info in tqdm(img_id2info.items(), desc=f"  {labels_dir.parent.name}/{labels_dir.name}", leave=False):
        filename = img_info.get('url')
        if not filename:
            skipped_no_path += 1
            continue
            
        img_path = dataset_images_dir / filename
        if not img_path.exists():
            skipped_no_path += 1
            continue

        # Symlink image so Ultralytics finds it alongside the label
        link = images_dir / filename
        if not link.exists():
            try:
                link.symlink_to(img_path.resolve())
            except Exception as e:
                print(f"  [WARN] symlink failed for {img_path}: {e}")
                skipped_symlink += 1
                continue

        w, h = float(img_info['width']), float(img_info['height'])
        lines = []
        for ann in img_id2annos[img_id]:
            cat_id = ann.get('category_id', ann.get('_category_id'))
            if cat_id is None or cat_id not in id2yoloclass:
                continue
            cls = id2yoloclass[cat_id]

            # COCO bbox format: [x_min, y_min, width, height]
            x, y, bw, bh = ann['bbox']
            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            
            # Clamp to [0, 1] to guard against annotation noise
            cx  = max(0.0, min(1.0, cx))
            cy  = max(0.0, min(1.0, cy))
            nw  = max(0.0, min(1.0, bw / w))
            nh  = max(0.0, min(1.0, bh / h))
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        label_file = labels_dir / (Path(filename).stem + ".txt")
        label_file.write_text("\n".join(lines))

    return skipped_symlink, skipped_no_path


def main():
    args = parse_args()
    ego_dir = Path(args.ego_dataset)
    out_dir = Path(args.output_dir)
    dataset_images_dir = ego_dir / "images"

    if args.hf_dataset:
        hf_dir = Path(args.hf_dataset)
        print(f"Using HF dataset at {hf_dir} instead of JSONs.")
        
        if not (hf_dir / "id2label.json").exists():
            raise FileNotFoundError(f"id2label.json not found in {hf_dir}")

        with open(hf_dir / "id2label.json") as f:
            yoloclass2name = {int(k): v for k, v in json.load(f).items()}
            
        print(f"Classes found in HF dataset: {len(yoloclass2name)}")

        print("Exporting labels and symlinking images...")
        skip_sym_t, skip_path_t = export_split_hf(hf_dir / "train", dataset_images_dir, out_dir / "images/train", out_dir / "labels/train")
        skip_sym_v, skip_path_v = export_split_hf(hf_dir / "val", dataset_images_dir, out_dir / "images/val", out_dir / "labels/val")

    else:
        metadata_path = ego_dir / "EgoObjectsV1_unified_metadata.json"
        train_path = ego_dir / "EgoObjectsV1_unified_train.json"
        val_path = ego_dir / "EgoObjectsV1_unified_eval.json"

        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        with open(metadata_path) as f:
            metadata = json.load(f)

        # Sort categories by ID to ensure deterministic YOLO class mapping
        categories = sorted(metadata['categories'], key=lambda x: x['id'])
        id2yoloclass = {cat['id']: i for i, cat in enumerate(categories)}
        yoloclass2name = {i: cat['name'] for i, cat in enumerate(categories)}

        print(f"Classes found in JSON metadata: {len(id2yoloclass)}")

        print("Exporting labels and symlinking images...")
        skip_sym_t, skip_path_t = export_split_json(train_path, dataset_images_dir, out_dir / "images/train", out_dir / "labels/train", id2yoloclass)
        skip_sym_v, skip_path_v = export_split_json(val_path, dataset_images_dir, out_dir / "images/val", out_dir / "labels/val", id2yoloclass)

    total_skipped = skip_sym_t + skip_sym_v + skip_path_t + skip_path_v
    if total_skipped:
        print(f"  Warning: {skip_path_t + skip_path_v} images had no resolvable path, "
              f"{skip_sym_t + skip_sym_v} symlink failures")

    # dataset.yaml — Ultralytics resolves 'path' as the dataset root
    yaml_data = {
        "path":  str(out_dir.resolve()),
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(yoloclass2name),
        "names": yoloclass2name,
    }
    yaml_path = out_dir / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)

    print(f"\nDone.")
    print(f"  labels : {out_dir}/labels/{{train,val}}/")
    print(f"  images : {out_dir}/images/{{train,val}}/  (symlinks)")
    print(f"  config : {yaml_path}")
    print(f"\nTo train:")
    print(f"  yolo train model=yolov8s-worldv2.pt data={yaml_path} epochs=50 imgsz=640 batch=32 device=0")


if __name__ == "__main__":
    main()