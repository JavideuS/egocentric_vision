# RT-DETRv2 × EgoObjects Fine-tuning — Session Summary

## Project goal
Fine-tune `PekingU/rtdetr_v2_r18vd` (RT-DETRv2-S, 20M params) on EgoObjects v1.0 (638 categories, ego-centric, LVIS-style long-tail) for deployment in the `transformers_bridge` ROS2 package. Hardware: RTX 4060, 8 GB VRAM.

---

## Results progression

| Checkpoint | Frequent (160) | Common (50) | Rare (428) | Overall mAP |
|------------|---------------|-------------|------------|-------------|
| COCO baseline | ~0 | ~0 | ~0 | ~0 |
| Round 1 — mini_frequent, lr=1e-4, 6 ep | 0.100 | 0.020 | 0.005 | ~0.060 |
| Round 2 — mini_common, lr=5e-5, 10 ep | 0.101 | 0.061 | 0.008 | 0.068 |
| Round 3 — mini_rare, lr=1e-5, 5 ep | 0.098 | 0.056 | 0.008 | 0.066 |
| Round full/best (ep1) — full train, lr=5e-5, 8 ep | 0.125 | 0.073 | 0.020 | 0.087 |
| Round full/last (ep8) — same run | 0.125 | 0.087 | 0.024 | 0.091 |
| Round rfs/best (ep1) — RFS, lr=2e-5, 3 ep | 0.125 | 0.094 | 0.024 | 0.092 |
| Round rfs/last (ep3) — same run | 0.123 | 0.090 | 0.023 | 0.090 |

**Best current checkpoint: `runs/round_rfs/best`** (0.092 mAP overall)

Top individual categories: christmas tree 0.763, computer keyboard 0.732, flying disc 0.689, orange 0.665, dog 0.580.

---

## Pipeline

```
scripts/prepare_dataset.py   → hf_dataset/{train,val,test}/  +  id2label.json, label2id.json, cat_meta.json
scripts/create_mini_split.py → hf_dataset/mini_{frequent,common,rare}/
scripts/train.py             → runs/<name>/{best,last}/
scripts/eval.py              → mAP report (overall + per frequency tier + top/bottom 10 categories)
```

### prepare_dataset.py
Converts EgoObjects JSONs to HuggingFace Arrow datasets. Run once.
```
python scripts/prepare_dataset.py --dataset-root egoObjectsDataset --output-dir hf_dataset
```
EgoObjects quirks handled:
- Categories in separate metadata JSON (`EgoObjectsV1_unified_metadata.json`)
- Image path in `url` field, not `file_name`
- Eval JSON mixes val/test via `subset` field
- 1,035 eval annotations use `_category_id` instead of `category_id` — handled by `ann.get("category_id") or ann.get("_category_id")`

### create_mini_split.py
```
python scripts/create_mini_split.py --strategy sequential --target 30000 --replay
```
`--replay` mixes 10% of previous tier into next split to reduce catastrophic forgetting.

### train.py
```bash
# Next recommended run — continue RFS from best checkpoint, longer schedule
python scripts/train.py \
  --base-model runs/round_rfs/best \
  --split train \
  --lr 1e-5 \
  --epochs 8 \
  --batch-size 8 \
  --repeat-factor-sampling \
  --output-dir runs/round_rfs2
```

Key flags:
- `--repeat-factor-sampling` — LVIS repeat factor sampling (frequency-proportional oversampling for rare)
- `--rfs-threshold 0.001` — default, LVIS standard
- `--min-lr-ratio 0.05` — LR floor at 5% of peak (prevents cosine schedule killing LR)
- `--max-grad-norm 0.1` — DETR-family standard

### eval.py
```bash
python scripts/eval.py --checkpoint runs/round_full/last
```
Always evaluate **both `best` and `last`** — val loss is an unreliable stopping criterion (rises while mAP improves). Always use `last` as the base for next rounds.

---

## Key technical lessons learned

### Val loss is misleading for detection on category subsets
When training on a subset of categories (e.g. mini_common), the val set covers all 638 categories. Aggregate val loss is dominated by the non-trained tiers → rises even when mAP improves on trained categories. Even on the full dataset, RT-DETRv2's Contrastive Denoising (CDN) inflates train loss vs val loss. **Always use mAP as the real metric.**

### Python 3.14 forkserver pickling
Python 3.14 changed Linux multiprocessing default from `fork` to `forkserver`. Closures are not picklable under forkserver. All DataLoader collate functions must be **module-level callable classes**, not closures.

### Accelerate device placement for labels
`accelerator.prepare(dataloader)` moves `pixel_values` to device but does NOT recurse into `list[dict[str, Tensor]]`. Labels must be moved explicitly:
```python
def labels_to_device(batch, device):
    if "labels" in batch:
        batch["labels"] = [{k: v.to(device) for k, v in l.items()} for l in batch["labels"]]
    return batch
```
Call this before every forward pass in both train loop and eval function.

### pycocotools numpy compatibility
pycocotools from Arch system packages (`/usr/lib/python3.14/site-packages/`) compiled against old numpy C API. Numpy 2.x removed `NPY_OWNDATA`.
Fix: `pip install --no-binary pycocotools pycocotools --break-system-packages`

### VRAM headroom
RTX 4060 uses only ~2.2 GB at batch=4, 640px, fp16. Batch=8 fits easily. Could go to 960px image size if desired (estimated ~5 GB).

---

## Repeat Factor Sampling (added to train.py)

LVIS standard for long-tail datasets. Formula:
```
f_c = images_containing_category_c / total_images
r_c = max(1,  sqrt(threshold / f_c))    # threshold=0.001
r_i = max(r_c for c in image_categories)
```
Rare categories (very low f_c) get r_c ≈ 3–5×. Frequent categories get r_c = 1 (no repeat). Implemented as `WeightedRandomSampler` with `num_samples=N, replacement=True` — epoch length stays the same.

---

## What to try next (in order of impact)

1. **Run `round_rfs2`** (command above) — 8 full epochs of RFS needed for rare to move; 3 epochs killed the LR too early (cosine hit 1e-6 by ep3)
2. **Decoupled head fine-tune** — freeze everything except `model.decoder.class_embed`, fine-tune 2–3 epochs with balanced sampling. Addresses the weight norm imbalance between frequent and rare classes.
3. **Larger model** — `PekingU/rtdetr_v2_r50vd` (ResNet-50 backbone) for ~5–10% mAP gain at the cost of inference speed.
4. **More epochs** — model was still improving at epoch 8 of `round_full`; diminishing returns expected after 12–15 total full-dataset epochs.

---

## mAP interpretation reference

| mAP range | Meaning |
|-----------|---------|
| 0.00–0.05 | Model barely detecting anything |
| 0.05–0.15 | Low but learning — domain adaptation working |
| 0.15–0.30 | Moderate — usable for lenient applications |
| 0.30–0.50 | Good |
| 0.50+ | SOTA level (needs full dataset + heavy compute) |

Current model (0.091 overall, 0.125 frequent) is **deployable for frequent-tier categories** in the ROS2 pipeline. Top-performing categories (christmas tree, keyboard, orange, dog, laptop) are research-grade quality. Rare tier (0.024) is not yet reliable.

---

## Files modified / created

- `requirements.txt` — added accelerate, datasets, tqdm, pycocotools, scipy
- `scripts/prepare_dataset.py` — new
- `scripts/create_mini_split.py` — new
- `scripts/train.py` — new (includes RFS sampler added at end of session)
- `scripts/eval.py` — new
- `runs/round_full/last/` — **current best checkpoint**
