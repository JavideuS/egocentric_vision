#!/usr/bin/env python3
"""
plot_comparison.py — Generate comparison plots from eval.py prediction JSONs.

Runs COCO eval on the saved predictions (fast, no GPU needed) and produces:
  summary.png        — mAP, mAP@50, mAP@75 grouped bars per model
  tier_breakdown.png — mAP by frequency tier (frequent / common / rare)
  size_breakdown.png — AP by object size (small / medium / large)
  per_category_ap.png — horizontal bars per category, tier-colored, sorted
  freq_vs_ap.png     — scatter: log(GT count) vs AP, one point per category

Usage:
  python plot_comparison.py \\
    --gt hf_dataset \\
    --predictions preds_yolo.json preds_rtdetr.json \\
    --names "YOLOv8s-World (0-shot)" "RT-DETRv2 (fine-tuned)" \\
    --output plots/
"""
import json
import argparse
from pathlib import Path
from collections import defaultdict
from io import StringIO
import contextlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from datasets import load_from_disk
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm


TIER_COLOR  = {"frequent": "#00dc00", "common": "#ffc800", "rare": "#ff7800"}
TIER_DARK   = {"frequent": "#009900", "common": "#cc9900", "rare": "#cc5500"}
MODEL_COLORS = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]


# ── COCO helpers (mirror of eval.py, no import dependency) ───────────────────

def build_coco_gt(val_ds, id2label):
    images, annotations, ann_id = [], [], 1
    categories = [{"id": i, "name": n} for i, n in sorted(id2label.items())]
    for ex in tqdm(val_ds, desc="Building GT", leave=False):
        images.append({"id": ex["image_id"], "width": ex["width"], "height": ex["height"]})
        for bbox, label, area in zip(
            ex["objects"]["bbox"], ex["objects"]["label"], ex["objects"]["area"]
        ):
            annotations.append({
                "id": ann_id, "image_id": ex["image_id"],
                "category_id": int(label),
                "bbox": [float(v) for v in bbox],
                "area": float(area), "iscrowd": 0,
            })
            ann_id += 1
    gt = COCO()
    gt.dataset = {"images": images, "annotations": annotations, "categories": categories}
    with contextlib.redirect_stdout(StringIO()):
        gt.createIndex()
    return gt


def _coco_eval(gt_coco, predictions, cat_ids=None):
    if not predictions:
        return None
    with contextlib.redirect_stdout(StringIO()):
        dt = gt_coco.loadRes(predictions)
    ev = COCOeval(gt_coco, dt, "bbox")
    if cat_ids is not None:
        ev.params.catIds = cat_ids
    ev.evaluate()
    ev.accumulate()
    with contextlib.redirect_stdout(StringIO()):
        ev.summarize()
    return ev


def _per_cat_ap(ev, id2label):
    """Returns {category_name: AP@0.50:0.95} for all categories."""
    prec = ev.eval["precision"]  # [T, R, K, A, M]
    out = {}
    for k, cid in enumerate(ev.params.catIds):
        if k >= prec.shape[2]:
            break
        p = prec[:, :, k, 0, -1]
        out[id2label[cid]] = float(p[p > -1].mean()) if (p > -1).any() else -1.0
    return out


def _gt_counts(gt_coco, id2label):
    return {name: len(gt_coco.getAnnIds(catIds=[cid])) for cid, name in id2label.items()}


# ── Plot helpers ──────────────────────────────────────────────────────────────

def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def _grouped_bars(ax, groups, series_vals, series_names, colors, width=0.7):
    """Generic grouped bar chart. groups=x labels, series_vals={name: [val…]}."""
    x  = np.arange(len(groups))
    n  = len(series_names)
    bw = width / n
    for i, (name, color) in enumerate(zip(series_names, colors)):
        vals = series_vals[name]
        bars = ax.bar(x + i * bw - (n - 1) * bw / 2, vals, bw * 0.9,
                      label=name, color=color)
        for bar, v in zip(bars, vals):
            if v > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, min(1.0, max(
        max(v for vals in series_vals.values() for v in vals if v > 0), 0.1
    ) * 1.25))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)


# ── Individual plots ──────────────────────────────────────────────────────────

def plot_summary(stats, names, colors, out):
    vals = {n: [stats[n][i] for i in (0, 1, 2)] for n in names}
    fig, ax = plt.subplots(figsize=(7, 4))
    _grouped_bars(ax, ["mAP", "mAP@50", "mAP@75"], vals, names, colors)
    ax.set_ylabel("Score")
    ax.set_title("Detection metrics")
    _save(fig, out / "summary.png")


def plot_tier(tier_stats, names, colors, out):
    tiers = ["frequent", "common", "rare"]
    vals  = {n: [tier_stats[n].get(t, 0.0) for t in tiers] for n in names}
    fig, ax = plt.subplots(figsize=(7, 4))
    _grouped_bars(ax, tiers, vals, names, colors)
    ax.set_ylabel("mAP")
    ax.set_title("mAP by frequency tier")
    # Tier color patches under x labels
    for tick, tier in zip(ax.get_xticklabels(), tiers):
        tick.set_color(TIER_DARK[tier])
        tick.set_fontweight("bold")
    _save(fig, out / "tier_breakdown.png")


def plot_size(stats, names, colors, out):
    # COCOeval.stats indices: 3=AP_s, 4=AP_m, 5=AP_l
    vals = {n: [stats[n][i] for i in (3, 4, 5)] for n in names}
    fig, ax = plt.subplots(figsize=(7, 4))
    _grouped_bars(ax, ["small  (<32²)", "medium  (32²–96²)", "large  (>96²)"],
                  vals, names, colors)
    ax.set_ylabel("AP")
    ax.set_title("AP by object size")
    _save(fig, out / "size_breakdown.png")


def plot_per_category(per_cat, names, colors, name_to_freq, out):
    # Sort by first model's AP; drop categories with no GT in any model
    first = names[0]
    cats  = sorted(
        [c for c, ap in per_cat[first].items() if ap > -0.5],
        key=lambda c: per_cat[first][c],
    )
    if not cats:
        print("  per_category_ap.png skipped — no matching categories")
        return

    n_cats = len(cats)
    n_models = len(names)
    bh = 0.7 / n_models
    fig_h = max(8, n_cats * 0.22 * n_models)
    fig, ax = plt.subplots(figsize=(11, fig_h))

    y = np.arange(n_cats)
    for i, (name, color) in enumerate(zip(names, colors)):
        vals = [per_cat[name].get(c, 0.0) for c in cats]
        ax.barh(y + i * bh - (n_models - 1) * bh / 2, vals,
                bh * 0.9, label=name, color=color, alpha=0.85)

    ax.set_yticks(y)
    tick_labels = ax.set_yticklabels(cats, fontsize=7)
    for lbl, cat in zip(tick_labels, cats):
        freq = name_to_freq.get(cat, "")
        lbl.set_color(TIER_DARK.get(freq, "#333333"))

    model_patches = [mpatches.Patch(color=c, label=n) for n, c in zip(names, colors)]
    tier_patches  = [mpatches.Patch(color=TIER_DARK[t], label=t) for t in TIER_DARK]
    ax.legend(handles=model_patches + tier_patches, loc="lower right", fontsize=8)
    ax.set_xlabel("AP@0.50:0.95")
    ax.set_xlim(0, 1)
    ax.set_title("Per-category AP  (sorted by first model · label color = tier)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save(fig, out / "per_category_ap.png")


def plot_scatter(per_cat, names, colors, name_to_freq, gt_count, out):
    markers = ["o", "s", "^", "D", "v"]
    fig, ax = plt.subplots(figsize=(9, 6))

    for name, color, marker in zip(names, colors, markers):
        xs, ys, cs = [], [], []
        for cat, ap in per_cat[name].items():
            if ap < -0.5:
                continue
            count = gt_count.get(cat, 0)
            if count == 0:
                continue
            xs.append(np.log10(count))
            ys.append(ap)
            cs.append(TIER_COLOR.get(name_to_freq.get(cat, ""), "#aaaaaa"))
        ax.scatter(xs, ys, c=cs, marker=marker, alpha=0.75, s=45,
                   edgecolors=color, linewidths=0.8, label=name)

    model_handles, _ = ax.get_legend_handles_labels()
    tier_patches = [mpatches.Patch(color=TIER_COLOR[t], label=t) for t in TIER_COLOR]
    ax.legend(handles=model_handles + tier_patches, fontsize=9)

    ax.set_xlabel("log₁₀(GT instance count in val set)")
    ax.set_ylabel("AP@0.50:0.95")
    ax.set_title("Category frequency vs AP  (dot fill = tier · outline = model)")
    ax.grid(alpha=0.3)
    _save(fig, out / "freq_vs_ap.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", default="hf_dataset/ego_coco_30",
                   help="HF dataset dir (default: ego_coco_30 95-class subset). "
                        "Use hf_dataset for full 638-class EgoObjects eval.")
    p.add_argument("--predictions", nargs="+", required=True,
                   help="Prediction JSON files from eval.py --output-json")
    p.add_argument("--names", nargs="+", required=True,
                   help="Model display names (same order as --predictions)")
    p.add_argument("--split", default="val")
    p.add_argument("--output", default="plots", help="Output directory for plots")
    return p.parse_args()


def main():
    args = parse_args()
    if len(args.predictions) != len(args.names):
        raise ValueError("--predictions and --names must have the same number of entries")

    out    = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    colors = MODEL_COLORS[:len(args.names)]
    gt_dir = Path(args.gt)

    # Label / tier maps
    with open(gt_dir / "id2label.json") as f:
        id2label = {int(k): v for k, v in json.load(f).items()}
    with open(gt_dir / "cat_meta.json") as f:
        cat_meta = {int(k): v for k, v in json.load(f).items()}

    name_to_freq = {v["name"]: v["frequency"] for v in cat_meta.values()}
    tier_cat_ids = defaultdict(list)
    for cid, name in id2label.items():
        tier_cat_ids[name_to_freq.get(name, "unknown")].append(cid)

    # Ground truth
    val_ds = load_from_disk(str(gt_dir / args.split))
    gt_coco = build_coco_gt(val_ds, id2label)
    gt_count = _gt_counts(gt_coco, id2label)

    # Load prediction JSONs
    preds = {}
    for path, name in zip(args.predictions, args.names):
        with open(path) as f:
            preds[name] = json.load(f)
        print(f"  {name}: {len(preds[name]):,} predictions loaded from {path}")

    # Run COCO eval for each model
    stats      = {}   # name → stats array
    tier_stats = {}   # name → {tier: mAP}
    per_cat    = {}   # name → {cat_name: AP}

    for name in args.names:
        print(f"\nEvaluating: {name}")
        ev = _coco_eval(gt_coco, preds[name])
        if ev is None:
            print("  No valid predictions — skipping")
            continue
        stats[name]   = ev.stats.tolist()
        per_cat[name] = _per_cat_ap(ev, id2label)

        tier_map = {}
        for tier in ["frequent", "common", "rare"]:
            ev_t = _coco_eval(gt_coco, preds[name], cat_ids=tier_cat_ids.get(tier, []))
            if ev_t:
                tier_map[tier] = float(ev_t.stats[0])
        tier_stats[name] = tier_map

    if not stats:
        print("No models produced valid predictions — nothing to plot.")
        return

    # Summary table
    names_ok = [n for n in args.names if n in stats]
    print(f"\n{'Model':<40} {'mAP':>6} {'mAP@50':>7} {'mAP@75':>7} "
          f"{'AP_s':>6} {'AP_m':>6} {'AP_l':>6}")
    print("─" * 80)
    for name in names_ok:
        s = stats[name]
        print(f"{name:<40} {s[0]:>6.3f} {s[1]:>7.3f} {s[2]:>7.3f} "
              f"{s[3]:>6.3f} {s[4]:>6.3f} {s[5]:>6.3f}")

    print(f"\nTier breakdown:")
    print(f"{'Model':<40} {'frequent':>9} {'common':>8} {'rare':>7}")
    print("─" * 68)
    for name in names_ok:
        ts = tier_stats[name]
        print(f"{name:<40} {ts.get('frequent', 0):>9.3f} "
              f"{ts.get('common', 0):>8.3f} {ts.get('rare', 0):>7.3f}")

    # Generate plots
    colors_ok = MODEL_COLORS[:len(names_ok)]
    print(f"\nGenerating plots → {out}/")
    plot_summary(stats, names_ok, colors_ok, out)
    plot_tier(tier_stats, names_ok, colors_ok, out)
    plot_size(stats, names_ok, colors_ok, out)
    plot_per_category(per_cat, names_ok, colors_ok, name_to_freq, out)
    plot_scatter(per_cat, names_ok, colors_ok, name_to_freq, gt_count, out)
    print("Done.")


if __name__ == "__main__":
    main()
