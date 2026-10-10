# Experiments

The main changes tried during the competition, with the measured effect.

**How effects are measured**

- **Fold 0**: validation macro AUC on the 884 fold-0 studies, against the report-derived
  labels cut at 0.5. Brackets give a 95% paired bootstrap interval over studies.
- **Rubric key**: the same studies, scored against report severity grades cut at the
  thresholds of the host's labelling rubric (for example, only moderate or large effusions
  count). It is closer to how the expert labels were made.
- **Expert**: macro AUC on the 58 expert-labelled training studies.
- **LB**: public leaderboard.

Models trained on out-of-fold-blended labels have optimistic cross-validation, because the
blend uses predictions from models that saw the validation studies. Those rows use the
leaderboard.

## Labels

| Change | Measured on | Effect | Kept |
|---|---|---|---|
| Choice of public LLM report labels | Expert | stevenleehans v4 0.893, pilkwang 0.870, lixin73 0.835; rank average of all three 0.894 | v4 alone |
| Severity-aware targets for OA and effusion | Rubric key | OA +0.012 [+0.004, +0.021], effusion +0.016 [+0.010, +0.023]; LB 0.941 → 0.943 | yes |
| Add Baker's cyst and MCL severity, cap unconfirmed lateral OA positives | Rubric key | +0.0015 [+0.0002, +0.0030], lateral OA +0.011; LB 0.943 → 0.945 | yes |
| ACL severity ladder | Rubric key, ACL | −0.001 [−0.012, +0.010]; LB unchanged (0.947) | no |
| Blend targets 50/50 with out-of-fold predictions | LB, one fold | 0.947 → 0.951 | yes |
| Replace a target by the prediction only where the model is confident | LB, one fold | 0.951 → 0.951 | no |
| Blend only some columns (tested by swapping column groups) | LB | +0.000 to +0.002 per group: the gain is spread over all columns | blend all |
| Add the LLM rubric re-read to the blend | Expert; LB, one fold | +0.004 [−0.001, +0.009]; LB 0.951 → 0.952 | yes |

## Backbone and head

| Change | Measured on | Effect | Kept |
|---|---|---|---|
| Frozen-feature linear probe of backbones | 5-fold macro | ImageNet ResNet-18 0.738, DINOv2 ViT-S 0.731, RadImageNet ResNet-50 0.766 | RadImageNet |
| RadImageNet ResNet-50 instead of ImageNet ResNet-18 | Fold 0 | +0.059 [+0.049, +0.069]; LB 0.799 → 0.887 | yes |
| Learnable per-label bias over the 5 × 5 grid cells | Fold 0 | +0.003 [+0.000, +0.006]; meniscus compartment ranking +0.081 | yes |
| Other readouts on the same tokens | 5-fold macro | attention head 0.771, linear 0.756, MLP 0.757, gradient-boosted trees 0.744 | attention head |
| Self-attention between the tokens of a series | Fold 0 | −0.017 [−0.021, −0.012] | no |
| Multi-head label queries with per-label values | Fold 0 | alone −0.003; with the self-attention +0.005 [−0.001, +0.010] at 1.54× the step time | no |
| Three adjacent slices as input channels (2.5D), pretrained init | Fold 0 | −0.009 [−0.016, −0.003]; thin structures −0.02 to −0.05, Baker's +0.15 | no |
| 2.5D with the pretrained filters on the centre slice | Fold 0 | −0.001 [−0.003, +0.001], 12% slower | no |
| Train BatchNorm statistics instead of freezing them (ResNet-50) | Fold 0 | 0.06 behind after the first epoch; stopped | no |
| Re-estimate BatchNorm statistics after training (ResNet-50) | Fold 0 | −0.032 [−0.038, −0.026] | no |
| EfficientNetV2-S with a standard pooling head instead of the attention head | Rubric key | −0.037 [−0.047, −0.027] | attention head |
| EfficientNetV2-S on the severity + re-read labels | LB, one fold | 0.926 alone | no |
| EfficientNetV2-S, drop path 0.2, final labels | LB, one fold | 0.944 alone; 0.954 averaged with one ResNet-50 fold | yes (best) |

## Training schedule and sampling

| Change | Measured on | Effect | Kept |
|---|---|---|---|
| Lower learning rate for the encoder than the head (ImageNet ResNet-18) | Fold 0 | −0.026 [−0.035, −0.018] | no |
| Hold the peak learning rate to 60% of the run, then cosine | Fold 0 | +0.015 [+0.012, +0.017] | yes (later 90%) |
| 20 epochs and 3-5 series per study | Fold 0 | +0.022 [+0.016, +0.027] | yes |
| Rigid geometry augmentation, peak held to 90% | Fold 0 | +0.011 [+0.007, +0.015] | yes |
| 30 epochs instead of 20 | Fold 0 | +0.005 [+0.003, +0.007]; LB 0.941 | yes |
| 50 epochs | Rubric key; LB | +0.001; LB 0.943 against 0.947 | no |
| Encoder learning rate 5e-5 instead of 2e-5 | Fold 0 and rubric key | +0.002 on both; LB 0.945 → 0.947 | yes |
| Evenly spaced instead of random slices in training | Fold 0 | −0.011 [−0.014, −0.008] | no |
| A fixed 32 slices per series in training | Fold 0 | −0.033 [−0.038, −0.027] | no |
| Average the weights of the last 2-3 epochs | Fold 0 | −0.0001 to −0.0005 | no |
| Mixed precision (fp16) on a T4 | Fold 0, speed | 1.8× faster, within 0.002 of fp32 | yes |

## Input resolution

| Change | Measured on | Effect | Kept |
|---|---|---|---|
| Blur the input to 0.6 mm | Fold 0 | +0.000 [−0.002, +0.003]: no detail finer than 0.6 mm is used | 0.45 mm cache |
| 224 px input | Rubric key; LB | −0.001; LB 0.939 against 0.947 | no |
| 384 px input on a 0.375 mm cache | LB, one fold | 0.946 (30 epochs), 0.949 (45 epochs) against 0.952 | no |

## Inference and ensembling

| Change | Measured on | Effect | Kept |
|---|---|---|---|
| 32 slices per series at inference instead of 16 | Fold 0 | +0.002 [+0.000, +0.004] | yes |
| Two 16-slice passes averaged instead of one 32-slice pass | Fold 0 | −0.002 | no |
| Average two models of the same recipe | Rubric key | +0.000 [−0.002, +0.001] over the better one | no |
| Five folds instead of one model | LB | 0.947 → 0.951 | yes |
| Average two backbones (EfficientNetV2-S + ResNet-50, one fold each) | LB | 0.954, against 0.952 for the ResNet-50 fold alone | yes |
