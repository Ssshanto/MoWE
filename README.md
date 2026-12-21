# MoWE: Spatially Adaptive Mixture-of-Wavelet-Experts Pooling for Ultrasound Lesion Segmentation

[Paper](https://arxiv.org/abs/2610.25074) · [Project page](https://ssshanto.github.io/MoWE/)

MoWE replaces each pooling step of a U-Net with a routed discrete wavelet
transform. A router picks one of three fixed wavelets (Haar, db2, db4) at every
position of the feature map. The decoder reuses the same routing map for the
inverse transform, and a learned per-channel gain scales the detail bands
before reconstruction.

- MoWE U-Net: `wavelet_moe/models/baselines/wavelet_unet.py` (`MoWEUNet`)
- Single-wavelet control: `FixedDWTUNet` in the same file
- nnU-Net integration: `wavelet_moe/nnunetv2/`

## Setup

```bash
pip install -r requirements.txt
```

Put the datasets under `datasets/`:

```
datasets/
  Dataset_BUSI_with_GT/
  BUS-UCLM/
  UDIAT_Dataset_B/
  tn3k/
  CAMUS/
```

## U-Net experiments

One run:

```bash
python main.py --model MoWEUNet --dataset BUSI --seed 11 --run-tag demo
```

The defaults in `train.py` hold the training setup: 256 × 256 input,
batch size 28, Adam (learning rate 1e-4, weight decay 1e-4), cosine decay to
1e-5 over 200 epochs, early stopping after 25 epochs without a validation gain,
and mixed precision. The router uses 5 warmup epochs with uniform routing, a
Gumbel-Softmax temperature annealed from 1.0 to 0.5, context scale 0.5 and
load-balancing weight 0.005.

`scripts/run_unet_baselines.sh` lists every U-Net run: U-Net and MoWE on all
five datasets, the BUSI component ablation (`--no-mowe-router-context-enabled`,
`--no-detail-adapter`) and the BUSI single-wavelet controls. BUSI, BUS-UCLM and
CAMUS use seeds 11 to 15, UDIAT uses 5-fold cross-validation, and TN3K uses its
five official folds. BUS-UCLM is split by patient.

```bash
bash scripts/run_unet_baselines.sh --dry-run            # print all runs
CUDA_VISIBLE_DEVICES=0 bash scripts/run_unet_worker.sh  # one worker per GPU
```

Each run appends a row to `experiments/results/test_metrics.csv`, and writes
per-case metrics to `experiments/results/per_case/` and routing shares to
`experiments/results/expert_usage.csv`.

## nnU-Net experiments

The comparison trains stock nnU-Net v2 and the same planned network with MoWE
transitions on BUSI, for 200 epochs on the five nnU-Net folds, with one shared
plan.

```bash
export nnUNet_raw=... nnUNet_preprocessed=... nnUNet_results=...
python scripts/prepare_nnunet_datasets.py --dataset BUSI --image-size 256
nnUNetv2_plan_and_preprocess -d 501 -c 2d --verify_dataset_integrity
python scripts/make_nnunet_shared_plan.py 501 --calibrate
bash scripts/run_nnunet_operator_comparison.sh
bash scripts/evaluate_nnunet_operator_comparison.sh
python scripts/compare_nnunet_summaries.py BASELINE_SUMMARY METHOD_SUMMARY
```

## Analysis

```bash
python scripts/aggregate_results.py summarize
python scripts/aggregate_results.py compare --baseline UNet --method MoWEUNet --dataset BUSI
python scripts/profile_models.py --models UNet MoWEUNet
python -m pytest tests
```

## Citation

```bibtex
@inproceedings{joarder2027mowe,
  title     = {{MoWE}: Spatially Adaptive Mixture-of-Wavelet-Experts Pooling for Ultrasound Lesion Segmentation},
  author    = {Joarder, Reaz Hassan and Tasmi, Sidratul Tanzila and Bakshi, Alif Arshad and Hasan, Md. Bakhtiar and Kabir, Md Hasanul},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

MIT. See `LICENSE`.
