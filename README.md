# RSNA Knee MRI Abnormality Detection

My solution to the Kaggle competition
[RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection)
(2026). A multiple-instance model reads every MRI series of a knee study and predicts 12
findings.

**Public leaderboard: 0.954 macro ROC-AUC.** Private leaderboard: *added after the competition
closes on 2026-10-22.*

This repository is a cleaned-up version of my working repository from the competition
(August to October 2026).

## The problem

- 4,407 training studies. Each study is one knee MRI with about five series: sagittal,
  coronal and axial planes, with and without fat suppression.
- 12 binary findings per study: ACL tear, MCL tear, medial and lateral meniscus tear,
  medial, lateral and patellofemoral osteoarthritis, joint effusion, synovitis, Baker's
  cyst, bone contusion and fracture. The metric is the mean ROC-AUC over the 12 findings.
- Only 58 training studies have expert labels. The other 4,349 come with a free-text
  radiology report in one of nine languages. The hidden test set has images only.

So half of the work is building training labels from reports, and the image model can only
be as good as those labels.

## Approach

### 1. Training labels

| Step | What it does | Code |
|---|---|---|
| Public LLM labels | Soft labels for every report from a public Kaggle dataset. Of three public label sets, it ranked the 58 expert studies best (macro AUC 0.893). | — |
| Two corrections | "Not mentioned" cells move from 0.25 to 0.07 (in the expert studies they are positive 7% of the time, close to explicit negatives). The 58 expert studies take their expert labels. | `scripts/build_labels_v1.py` |
| Severity | The host's rubric counts osteoarthritis only with >50% cartilage loss, and effusion and Baker's cysts only when moderate or large. Report severity grades cap the targets of mild findings. | `scripts/build_labels_severity.py` |
| LLM re-read | An LLM (Claude Opus) re-read all 4,349 reports against the host's published rubric, zero-shot, and gave a probability per finding. | `docs/reread_prompt.md` |
| Out-of-fold blend | Final target = 0.25 × severity labels + 0.25 × re-read + 0.5 × out-of-fold predictions of five models trained on the severity labels. On the 58 expert studies those predictions scored 0.918, against 0.893 for the best public label set. | `scripts/build_labels_final.py` |

### 2. Preprocessing

`src/preprocess.py` does all pixel work, for the training cache and in the submission
notebook, so training and inference see identical inputs.

- Slices ordered by position along the slice normal, resampled to 0.45 mm per pixel, and
  cropped to 374 × 374 px (168 mm). Right knees are mirrored onto the left-knee convention.
- Stored as uint16 per series in a 214 GB memory-mapped cache, built by Kaggle kernels in
  13 shards.
- At load time: the central 320 × 320 px window (144 mm), per-study intensity scaling from
  the sampled slices, and a clip.

### 3. Model

```
up to 5 series per study, K slices each
  -> 2-D CNN encoder per slice (RadImageNet ResNet-50 or EfficientNetV2-S)
  -> 5 x 5 grid of tokens per slice, + plane / fat-suppression / slice-position / cell embeddings
  -> 12 label queries, each a softmax over all tokens of the study
  -> 12 logits
```

- One query per finding attends over every token of the study, so each finding can look at
  a different plane, slice and region. A learnable per-finding bias over the 25 grid cells
  helps the medial and lateral findings separate.
- The queries start at zero, so attention starts uniform. The output bias starts at the
  label prior, and `src/train.py` checks at step 0 that the loss equals the loss of a
  constant-prior model.
- The series are picked by a fixed rule over (plane, fat suppression). Training draws
  3-5 series and K ∈ {12, 16, 24, 32} random slices per series; inference uses 5 series and
  32 evenly spaced slices.

### 4. Training

- Five folds, stratified on the label profile (`scripts/build_folds.py`).
- AdamW; learning rate 6e-4 for the head and 5e-5 for the encoder; warm-up, the peak held
  for 90% of the run, then cosine decay; 30 epochs; mixed precision; 480 images per step.
- Augmentation: random shift, ±10% scale, ±10° rotation and an intensity gain. No flips: a
  flip swaps the medial and lateral sides, which four of the labels depend on.
- Binary cross-entropy on the soft targets, with no class weighting.
- `src/train_ddp.py` runs one process per GPU (about 3.2 h per fold on 2 × V100);
  `src/train.py` is the single-process version used on Kaggle's 2 × T4 and an M3 Max.

### 5. Inference

An offline Kaggle notebook decodes the five chosen series of each study with the same
preprocessing code and averages the probabilities of the models. It writes a prior-only
submission first, so a failure on the hidden set still produces a valid file.

## Results

Public leaderboard (about 390 studies):

| Date | Change | Score |
|---|---|---|
| Aug 27 | ImageNet ResNet-18, five folds | 0.799 |
| Sep 13 | RadImageNet ResNet-50, one fold | 0.887 |
| Sep 19 | Held learning-rate peak, 3-5 series, geometry augmentation, 30 epochs (one fold) | 0.941 |
| Sep 20 | Severity-aware labels | 0.945 |
| Sep 21 | Encoder learning rate 5e-5 | 0.947 |
| Sep 23 | Five folds (rank 38 of 4,220 at the time) | 0.951 |
| Sep 27 | Final labels (out-of-fold blend + LLM re-read), five folds | 0.953 |
| Oct 1 | EfficientNetV2-S paired with ResNet-50 (one fold each) | 0.954 |

What helped and what did not. Unless a row says leaderboard, the effect is the change in fold-0
validation macro AUC against the report-derived labels, with a 95% paired bootstrap interval:

| Change | Effect | Kept |
|---|---|---|
| RadImageNet ResNet-50 instead of ImageNet ResNet-18 | +0.059 [+0.049, +0.069] | yes |
| Learning-rate peak held before the decay | +0.015 [+0.012, +0.017] | yes |
| 20 epochs and 3-5 series per study | +0.022 [+0.016, +0.027] | yes |
| Rigid geometry augmentation, peak held to 90% of the run | +0.011 [+0.007, +0.015] | yes |
| Out-of-fold label blend (leaderboard, one fold) | 0.947 → 0.951 | yes |
| Three adjacent slices as input channels (2.5D) | −0.009 [−0.016, −0.003] | no |
| Self-attention between the tokens of a series | −0.017 [−0.021, −0.012] | no |
| A fixed 32 slices per series in training | −0.033 [−0.038, −0.027] | no |
| 384 px input on a 0.375 mm cache (leaderboard, one fold) | 0.946-0.949 against 0.952 | no |

[`docs/experiments.md`](docs/experiments.md) has the full list.

## Repository layout

```
src/        preprocessing, dataset, model, training, inference
scripts/    labels, folds, cache build, Kaggle notebooks, evaluation
analysis/   diagnostics: attention maps, metadata-only baseline
notebooks/  Kaggle notebooks: DICOM header harvest, cache build
tests/      CPU tests (pytest)
docs/       experiment list, LLM re-read prompt
```

## Running it

The competition data, the cache, the label files and the weights are not in this repository.
The code expects:

| Path | Contents |
|---|---|
| `data/` | the competition CSVs, `folds.csv` and the label files |
| `data/labels/<dataset>/` | the public label datasets |
| `data/cache/` | the preprocessed cache shards |
| `kaggle/kaggle_push_harvest/series_metadata.csv` | output of `notebooks/kaggle_harvest_metadata.ipynb` |
| `kaggle/kaggle_push_encoder/RadImageNet_ResNet50.pt` | RadImageNet ResNet-50 weights |

```bash
pip install -r requirements.txt

# cache: one Kaggle kernel per shard, then download and check
mkdir -p kaggle/kaggle_push_cache && cp notebooks/kaggle_build_cache.ipynb kaggle/kaggle_push_cache/
python scripts/build_cache.py 0 12 --no-pull
python scripts/pull_cache.py all
python scripts/verify_cache.py

# folds and labels
python scripts/build_folds.py
python scripts/build_labels_v1.py
python scripts/build_labels_severity.py
python scripts/build_labels_final.py --reread data/labels/reread.csv

# train one fold of the ResNet-50 model on 2 GPUs
torchrun --standalone --nproc_per_node 2 src/train_ddp.py --fold 0 --device cuda --run-id f0_r50 \
    --backbone radimagenet_resnet50 --train-labels labels_v1_sev2_oaA_rrA_oof50.csv \
    --epochs 30 --img-budget 160 --lr 6e-4 --lr-encoder 5e-5 --cell-bias --lr-cell-bias 0.01 \
    --warmup-frac 0.03333333333333333 --hold-frac 0.9 --s-ladder 3,4,5 \
    --aug-shift-px 27 --aug-scale 0.1 --aug-rot-deg 10 --bn-stats frozen --amp --workers 4

# submission: strip the weights, generate the notebook, push it to Kaggle
python scripts/strip_checkpoint.py runs/f0_r50/ckpt_e29.pt
python scripts/make_submit_notebook.py

python -m pytest tests
```

<details>
<summary>EfficientNetV2-S settings</summary>

```bash
TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT=0 \
torchrun --standalone --nproc_per_node 2 src/train_ddp.py --fold 0 --device cuda --run-id f0_v2s \
    --backbone tf_efficientnetv2_s.in21k_ft_in1k --train-labels labels_v1_sev2_oaA_rrA_oof50.csv \
    --epochs 15 --img-budget 640 --accum-images 2560 --cell-bias --lr-cell-bias 0.01 \
    --warmup-frac 0.0667 --amp --grad-ckpt --channels-last --mode grid --eval-K 32 \
    --s-ladder 5 --train-K 32 --aug-shift-px 27 --aug-scale 0.1 --aug-rot-deg 20 \
    --aug-geom-p 0.5 --aug-gain 1,1 --aug-bc 0.2 --bn-stats train --precise-bn \
    --drop-path 0.2 --workers 4
```

</details>

## Acknowledgements

- Report labels: the public Kaggle datasets by stevenleehans (`rsna-knee-llm-report-labels`)
  and pilkwang (severity grades).
- [RadImageNet](https://github.com/BMEII-AI/RadImageNet) ResNet-50 weights; EfficientNetV2-S
  weights from [timm](https://github.com/huggingface/pytorch-image-models).
- The labelling rubric published by the competition host.
- The idea of blending out-of-fold predictions into the labels came from a public
  competition discussion post by Archit Konde.
