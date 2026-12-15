## Results (EgoObjects val, mAP)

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

Published checkpoint: **round_rfs/best** (repeat-factor sampling, epoch 1).

## License and attribution

These weights are released under **CC BY-NC 4.0**: non-commercial research and teaching only.
They were trained on the [EgoObjects dataset](https://ai.meta.com/datasets/egoobjects-dataset/) by Meta AI,
whose license (Attribution-NonCommercial 4.0) allows non-commercial use only, so the same limit applies to this model.
This repository holds no EgoObjects images or annotations; get the dataset from Meta.

Base model: [PekingU/rtdetr_v2_r18vd](https://huggingface.co/PekingU/rtdetr_v2_r18vd) (Apache-2.0).

## Citation

If you use this model, please cite the dataset and the base architecture:

```bibtex
@inproceedings{zhu2023egoobjects,
  title     = {EgoObjects: A Large-Scale Egocentric Dataset for Fine-Grained Object Understanding},
  author    = {Zhu, Chenchen and Xiao, Fanyi and Alvarado, Andres and Babaei, Yasmine and Hu, Jiabo and El-Mohri, Hichem and Culatana, Sean Chang and Sumbaly, Roshan and Yan, Zhicheng},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2023},
  note      = {arXiv:2309.08816}
}

@article{lv2024rtdetrv2,
  title   = {RT-DETRv2: Improved Baseline with Bag-of-Freebies for Real-Time Detection Transformer},
  author  = {Lv, Wenyu and Zhao, Yian and Chang, Qinyao and Huang, Kui and Wang, Guanzhong and Liu, Yi},
  journal = {arXiv preprint arXiv:2407.17140},
  year    = {2024}
}
```
