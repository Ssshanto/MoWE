# MoWE: Spatially Adaptive Mixture-of-Wavelet-Experts Pooling for Ultrasound Lesion Segmentation

Reaz Hassan Joarder¹ · Sidratul Tanzila Tasmi² · Alif Arshad Bakshi¹ · Md. Bakhtiar Hasan¹ · Md Hasanul Kabir¹

¹ Islamic University of Technology, Bangladesh · ² United International University, Bangladesh

**Accepted at WACV 2027** · [arXiv](https://arxiv.org/abs/2610.25074) · [PDF](https://arxiv.org/pdf/2610.25074) · [Interactive project page](https://ssshanto.github.io/MoWE/) · [Poster](https://ssshanto.github.io/MoWE/poster.pdf) · [BibTeX](#citation)

MoWE lets a U-Net choose a wavelet at each location as it downsamples an
ultrasound image. The same image can contain a sharp lesion boundary, fine
layers of tissue and regions with little contrast. A short filter responds
to local changes, while a longer filter draws on a wider neighborhood.

MoWE improved overlap and boundary accuracy over U-Net on three of four
lesion datasets. Both measures worsened on UDIAT. On cardiac ultrasound
(CAMUS), overlap changed little.

[How it works](#how-it-works) · [Results](#results) · [Run the experiments](#run-the-experiments) · [Inspect routing maps](#inspect-routing-maps)

## How it works

[![MoWE encoder and decoder blocks showing the shared routing map and detail bands](https://arxiv.org/html/2610.25074v1/methodology_diagram.svg)](https://arxiv.org/html/2610.25074v1#S1.F1)

[Figure 1](https://arxiv.org/html/2610.25074v1#S1.F1) illustrates three resolution changes.
The [U-Net experiments](train.py) use four.

1. **Decompose.** At each level, Haar, db2 and db4 filters span 2, 4 and 8 samples,
   respectively. Each [discrete wavelet transform](wavelet_moe/layers/wavelet.py)
   produces a coarse band (LL) and three detail bands (LH, HL and HH).
2. **Route.** A [router](wavelet_moe/models/experts/fixed_wavelet.py) combines
   local scores from a 3 × 3 convolution with a bias from the whole feature map.
   At inference, the highest score at each location selects which LL coefficient
   goes to the next level. The encoder saves all three sets of detail bands.
3. **Reconstruct.** The [U-Net decoder](wavelet_moe/models/baselines/wavelet_unet.py)
   scales the detail bands with learned per-channel gains. Each inverse transform
   combines its own details with the decoder's coarse features. The encoder's
   routing map selects the reconstruction at each location.

### What the router selects

In the [first BUSI example](https://ssshanto.github.io/MoWE/#regscan), the
first encoder level selects db4 at 76% of locations in the layered tissue
crop and db2 at 92% in the deep tissue crop. These shares describe one image.

The [interactive viewer](https://ssshanto.github.io/MoWE/#picker) shows test
images from BUSI, BUS-UCLM and TN3K. Select **Routing** and hover over a point
to inspect the choice at all four levels. Select **Effect** to see how much
the lesion score changes when the model loses access to one wavelet.

The [test-set plots](https://ssshanto.github.io/MoWE/#dsctl) use one checkpoint
per model and dataset. The [forced-wavelet comparison](https://ssshanto.github.io/MoWE/#forcectl)
keeps the trained weights and uses one wavelet at every level. The fixed-wavelet
controls below train each model from scratch.

## Results

### U-Net

Dice measures mask overlap. HD95 is the 95th-percentile Hausdorff distance
between mask boundaries. The [lesion](https://arxiv.org/html/2610.25074v1#S3.T2)
and [cardiac](https://arxiv.org/html/2610.25074v1#S4.T6) results show the mean
± standard deviation over five seeds or folds. CAMUS averages the three
foreground classes equally.

| Dataset | U-Net Dice (%) ↑ | MoWE Dice (%) ↑ | U-Net HD95 (px) ↓ | MoWE HD95 (px) ↓ |
| --- | ---: | ---: | ---: | ---: |
| BUSI | 72.59 ± 1.51 | **74.55 ± 1.66** | 47.01 ± 3.65 | **43.49 ± 3.01** |
| BUS-UCLM | 73.48 ± 2.46 | **74.48 ± 2.24** | 43.53 ± 6.15 | **39.63 ± 5.80** |
| TN3K | 79.73 ± 0.93 | **81.19 ± 0.53** | 32.92 ± 2.20 | **29.90 ± 1.56** |
| UDIAT | **74.65 ± 5.44** | 73.29 ± 1.78 | **29.72 ± 7.00** | 34.64 ± 4.80 |
| CAMUS | **89.14 ± 0.66** | 89.10 ± 0.24 | 8.38 ± 0.68 | **7.99 ± 0.26** |

The [evaluation code](wavelet_moe/training/metrics.py) measures distances
in pixels at 256 × 256. If exactly one mask is empty, it assigns the image
diagonal as the distance. If both are empty, it assigns zero distance and
perfect overlap.

### Fixed wavelets and routing on BUSI

MoWE scored 0.79 Dice points above db2, the best [single-wavelet control](https://arxiv.org/html/2610.25074v1#S4.T4).
Haar gave the lowest HD95 in this comparison.

| U-Net variant | Dice (%) ↑ | HD95 (px) ↓ |
| --- | ---: | ---: |
| Max pooling | 72.59 ± 1.51 | 47.01 ± 3.65 |
| Haar | 73.47 ± 2.19 | **41.66 ± 2.19** |
| db2 | 73.76 ± 2.39 | 41.95 ± 2.77 |
| db4 | 73.69 ± 2.86 | 44.01 ± 3.57 |
| MoWE | **74.55 ± 1.66** | 43.49 ± 3.01 |

<details>
<summary>BUSI ablations with three wavelets</summary>

The [component study](https://arxiv.org/html/2610.25074v1#S4.T5) varies the
global context bias and the learned gains on the detail bands. Local routing
stays active in every row.

| Context bias | Detail gains | Dice (%) ↑ | HD95 (px) ↓ |
| --- | --- | ---: | ---: |
| Off | Off | 73.19 ± 1.67 | **41.00 ± 2.94** |
| Off | On | 73.61 ± 2.53 | 45.03 ± 6.52 |
| On | Off | 73.45 ± 2.78 | 41.31 ± 2.80 |
| On | On | **74.55 ± 1.66** | 43.49 ± 3.01 |

</details>

### nnU-Net on BUSI

With [nnU-Net](https://arxiv.org/html/2610.25074v1#S4.T3), MoWE improved
Dice, intersection over union (IoU) and average symmetric surface distance
(ASSD). HD95 increased. This comparison uses five-fold cross-validation.
The BUSI results for U-Net use repeated holdout splits.

| Model | Dice (%) ↑ | IoU (%) ↑ | ASSD (px) ↓ | HD95 (px) ↓ |
| --- | ---: | ---: | ---: | ---: |
| nnU-Net | 80.18 | 71.89 | 20.07 | **52.34** |
| nnU-Net + MoWE | **81.97** | **73.58** | **17.25** | 54.02 |

### Computational cost

MoWE uses 6.4% fewer trainable parameters. It still computes all three
transforms and stores their detail bands. A forward pass took 3.21 times
as long as U-Net in the [RTX 3090 measurements](https://arxiv.org/html/2610.25074v1#S4.T7)
at 256 × 256, batch size 1, over 50 timed repetitions.

| Model | Parameters (M) | GFLOPs | Forward (ms) | Training step (ms) | Peak training memory (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net | 31.04 | 96.18 | 5.37 | 19.35 | 728.0 |
| U-Net + MoWE | 29.04 | 96.45 | 17.24 | 45.62 | 1124.2 |

## Run the experiments

Run these commands from the repository root using Python 3.10 on Linux.

```bash
python -m pip install -r requirements.txt
python -m pytest tests
```

### Datasets

Place each dataset under `datasets/`. The [dataset loaders](wavelet_moe/data/datasets.py)
expect the paths below. Sizes come from [Table 1](https://arxiv.org/html/2610.25074v1#S3.T1)
after preprocessing. Holdout ratios follow training, validation and test order.

| Dataset | Directory | Size | U-Net split |
| --- | --- | ---: | --- |
| BUSI | `Dataset_BUSI_with_GT/` | 647 images | 60/20/20 by image, seeds 11 to 15 |
| BUS-UCLM | `BUS-UCLM/` | 683 images | 60/20/20 by patient, seeds 11 to 15 |
| TN3K | `tn3k/` | 3,493 images | Five official folds, fixed test set of 614 images, seed 42 |
| UDIAT | `UDIAT_Dataset_B/` | 163 images | Five folds, 15% of each training partition for validation, seed 11 |
| CAMUS | `CAMUS/` | 500 patients | 60/20/20 by patient, seeds 11 to 15 |

- **BUSI** excludes normal images and cases with missing or empty lesion masks.
- **BUS-UCLM** pairs PNG files in `images/` and `masks/`. Check that the leading
  letters of each filename identify the patient. Override the grouping pattern
  with `--group-regex` in `main.py` or `GROUP_REGEX` in the batch scripts.
- **TN3K** requires `trainval-image/`, `trainval-mask/`, `test-image/`, `test-mask/` and
  `tn3k-trainval-fold0.json` through `tn3k-trainval-fold4.json`.
- **UDIAT** pairs PNG files in `original/` and `GT/` by filename stem.
- **CAMUS** requires both two- and four-chamber views at end diastole and end
  systole, with a matching mask for each frame.

### Train MoWE on BUSI

```bash
python main.py --model MoWEUNet --dataset BUSI --seed 11 --run-tag demo --no-summary
```

Use `--model UNet` for max pooling or `--model FixedDWTUNet --wavelet haar`
for a single wavelet. The models share the split for a given seed.

The [training defaults](train.py) use 256 × 256 inputs, batches of 28,
random flips and 90° rotations. Adam uses weight decay 1e-4 and a cosine
learning rate schedule from 1e-4 to 1e-5 over 200 epochs. Training uses
mixed precision on CUDA and stops after 25 epochs without a higher
validation Dice score.

MoWE uses uniform routing for five epochs, then samples one wavelet per
location with Gumbel-Softmax. The temperature decreases linearly from 1.0
toward 0.5. The context scale is 0.5 and the load-balancing weight is 0.005.

### Inspect routing maps

The example loads the checkpoint with the highest validation Dice and the
first BUSI test image. Each map gives the wavelet index (0 for Haar, 1 for
db2, 2 for db4) at the input resolution of that encoder level.

```python
import json
from pathlib import Path

import numpy as np
import torch

from wavelet_moe.data.datasets import load_image
from wavelet_moe.models import MoWEUNet

run = Path("experiments/manifests/MoWEUNet_BUSI_seed11_ep200_demo.json")
manifest = json.loads(run.read_text())
model = MoWEUNet(n_channels=1, n_classes=1, n_layers=4)
weights = torch.load(manifest["checkpoint_path"], map_location="cpu", weights_only=True)
model.load_state_dict(weights)
model.eval()

with np.load(manifest["split_path"]) as split:
    image = load_image(str(split["X_test"][0]), size=256)
with torch.inference_mode():
    logits, routing = model(torch.from_numpy(image).unsqueeze(0), return_gate_maps=True)

mask = logits.sigmoid() > 0.5
maps = [gate.argmax(dim=1)[0] for gate in routing["gate_maps"]]
print([tuple(m.shape) for m in maps])  # [(256, 256), (128, 128), (64, 64), (32, 32)]
```

### Run all U-Net comparisons

The [launcher](scripts/run_unet_baselines.sh) lists 50 baseline and MoWE
runs, 15 single-wavelet controls and 15 component ablations. The controls
and ablations use BUSI. Preview the list, then start one worker per GPU
from the same working directory.

```bash
bash scripts/run_unet_baselines.sh --dry-run
CUDA_VISIBLE_DEVICES=0 bash scripts/run_unet_worker.sh
```

The [worker](scripts/run_unet_worker.sh) skips claimed runs. After a failure,
remove only the failed run's `experiments/claims/<run_id>/` directory to retry.

### Analyze U-Net runs

`experiments/results/` contains `test_metrics.csv`, one CSV per run in
`per_case/` and the MoWE routing fractions in `expert_usage.csv`. The suffix
filter selects the main BUSI runs and excludes the demo and ablations.

```bash
python scripts/aggregate_results.py compare --dataset BUSI \
    --baseline UNet --method MoWEUNet --run-id-contains '_unet_wacv$'
python scripts/profile_models.py --models UNet MoWEUNet --device cuda:0
```

The [comparison script](scripts/aggregate_results.py) matches cases by
dataset, seed and image stem. It tests paired seed means and resamples
whole seeds for the confidence interval. The case-level test is descriptive.

<details>
<summary>Compute the U-Net tables by run tag</summary>

`python scripts/aggregate_results.py summarize` groups by dataset and model.
After the full batch, group by run tag to separate the three fixed wavelets
and the component ablations. The CSV stores Dice as a fraction.

```python
import pandas as pd

runs = pd.read_csv("experiments/results/test_metrics.csv")
runs = runs[runs["model"].isin(["UNet", "FixedDWTUNet", "MoWEUNet"])]
runs = runs.drop_duplicates("run_id", keep="last").copy()
runs["tag"] = runs["run_id"].str.extract(r"_ep200_(.+_wacv)$", expand=False)
runs["dice_pct"] = 100 * runs["test_dice"]
scores = runs.groupby(["dataset", "tag"])[["dice_pct", "test_hd95"]]
print(scores.agg(["mean", "std", "count"]).round(2))
```

Each configuration in a complete batch has five runs.

</details>

### Train and evaluate nnU-Net on BUSI

Both [trainers](wavelet_moe/nnunetv2/trainer.py) use the same 2D plan,
batch size and five folds for 200 epochs per fold. The [MoWE transitions](wavelet_moe/nnunetv2/transitions.py)
reuse the routing maps and pass the detail bands directly to the inverse
transforms. Run batch size calibration on an idle CUDA GPU.

```bash
export nnUNet_raw="$PWD/nnUNet_raw"
export nnUNet_preprocessed="$PWD/nnUNet_preprocessed"
export nnUNet_results="$PWD/nnUNet_results"

python -m scripts.prepare_nnunet_datasets --dataset BUSI --image-size 256
nnUNetv2_plan_and_preprocess -d 501 -c 2d --verify_dataset_integrity
python -m scripts.make_nnunet_shared_plan 501 --calibrate
bash scripts/run_nnunet_operator_comparison.sh
bash scripts/evaluate_nnunet_operator_comparison.sh
```

Compare the pooled validation predictions before postprocessing.
The [summary comparison](scripts/compare_nnunet_summaries.py) supports
Dice and IoU. The paper also reports ASSD and HD95.

```bash
results="$nnUNet_results/Dataset501_BUSI"
summary="crossval_results_folds_0_1_2_3_4/summary.json"
python scripts/compare_nnunet_summaries.py \
    "$results/nnUNetTrainer200__nnUNetPlansMoWE__2d/$summary" \
    "$results/nnUNetTrainerMoWE200__nnUNetPlansMoWE__2d/$summary"
```

## Citation

Cite the [arXiv preprint](https://arxiv.org/abs/2610.25074).

```bibtex
@misc{joarder2026mowe,
  title         = {{MoWE}: Spatially Adaptive Mixture-of-Wavelet-Experts Pooling for Ultrasound Lesion Segmentation},
  author        = {Reaz Hassan Joarder and Sidratul Tanzila Tasmi and Alif Arshad Bakshi
                   and Md. Bakhtiar Hasan and Md Hasanul Kabir},
  year          = {2026},
  eprint        = {2610.25074},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.25074}
}
```

## License

[MIT](LICENSE)
