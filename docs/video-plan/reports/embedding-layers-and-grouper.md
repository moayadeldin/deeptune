# Embedding layer on every video learner, and the UCF101 `--grouper` study

Requested by the supervisor (email, 2026-11-04): (1) DeepTune's embedding extraction on the video learners, with a
user-sized knowledge representation layer before the classification/regression output layer, following the DenseNet
image learner; (2) a thorough UCF101 evaluation, in particular as a real-world test of the `--grouper` path.

## 1. The knowledge representation layer

Reference: `adjustedDenseNet` (`src/vision/densenet.py`). `--added_layers 2`: `fc1` maps the backbone features to
`--embed_size` units, then ReLU and `fc2`, the output layer; `extract_embed=True` returns `fc1`'s output.
`--added_layers 1`: one output layer, and the embedding is the raw features.

Audit of the video learners before this change:

| Learner | Before | Change |
|---|---|---|
| Native 3D (`r3d_18`, `mc3_18`, `r2plus1d_18`, `mvit_v2_s`, `swin3d_*`), and with LoRA | DenseNet layout | none |
| Frame pooling (mean, attention), `single_frame` on any 2D backbone | DenseNet layout (the frame backbone's own layer) | none |
| `early_fusion`, `tsm`, `cnn_rnn`, `temporal_transformer`, `two_stream` | DenseNet layout (`ClipHead`) | none |
| `late_fusion` | Had the `--embed_size` hidden layer, but `extract_embed` returned the concatenated frame features | returns the `--embed_size` layer |
| V-JEPA 2 / VideoMAE (`HubVideoModel`) | `--added_layers` ignored; `--embed_size` only the LoRA rank fallback; embedding = probe width or encoder width | probe gets the layer with `--added_layers 2` |
| `train_feature_head.py` probes | no layer, no embedding export | `--added_layers`, `--embed_size`, `--save_embeddings` |

Implementation: `src/video/feature_heads.py` (`_AddedLayers`, shared by both probes), `src/video/hub_backbones.py`,
`src/video/temporal.py` (`VideoLateFusion`), `utils.build_video_model` (passes `added_layers` to clip models),
`train_feature_head.py`, GUI controls in `desktop/cli_options.py` (Features & Probes page).

Compatibility:
- Old probe and V-JEPA 2 / VideoMAE checkpoints have no `fc1`. deeptune.py always recorded `added_layers 2`, so a
  rebuild from an old record builds the layer; loading detects the missing `fc1` (and a `head` reading the pooled
  width) and falls back to the one-layer form, with a printed note. Predictions are identical (tested). A checkpoint
  with `fc1` never loads into a model without it.
- `late_fusion` weights are unchanged; only its two-layer embedding changed width (re-extract old embeddings).
- `train_feature_head.py` keeps `--added_layers 1` as its default, so model selection's probe screen is unchanged.

Tests: `tests/models/test_embedding_layers.py` (every family above, cls and reg, `--embed_size` 12 and 20; prediction =
output layer on ReLU(embedding); compatibility both ways; deeptune.py's embedding step writes `embed_size` columns for
`late_fusion` and both V-JEPA 2 probes; `--save_embeddings`). Restoring each original source file makes these tests fail
(temporal.py 4, hub_backbones.py 12, feature_heads.py 25, train_feature_head.py 2, utils.py 12).

One existing assertion changed: `tests/models/test_hub_backbones.py::test_linear_probe_is_b1s_too` asserted that a
V-JEPA 2 linear probe built with `added_layers=2` embeds at the encoder width (24), which is the behaviour the request
removes. It now builds with `added_layers=1`, where 24 is still the contract; the two-layer case is in the new file.

## 2. `--grouper` on UCF101

`benchmarks/grouper_leakage.py`, `scripts/study_grouper_leakage.py`. Per seed, the official split-1 development rows are
split into train/validation by DeepTune's own `split_with_test_file` twice: with `grouper='group'` and with no group column
(stratified random, what a user without `--grouper` gets). The same probe trains on each from the same cached features;
both are scored on their validation part and on the official, group-disjoint test list. Optimism = validation minus test
accuracy; the result is the paired random-minus-grouped optimism over seeds with a t interval. The test list never chooses
anything.

Synthetic check (`tests/benchmarks/test_grouper_leakage.py`): sources with strong signatures and a weak class signal.
Random validation shares a training source for 100 % of its clips and scores 1.00 while the test scores about 0.33; the
grouped arm's validation shares none and tracks the test.

### UCF101 result (split 1, 5 seeds)

Features: one GPU pass of `extract_features.py` (frozen Kinetics-400 `r3d_18`) over all 13,320 videos, 0 failures.
Probe: `train_feature_head.py` defaults, the same in both arms. Validation is about 950 clips per arm. The test set is the
official split-1 test list, 3,783 videos. Output: `<data>\results\ucf101-grouper-leakage01\`
(`result.json`, `runs.csv`).

Brackets are 95 % t intervals over the 5 seeds (seed intervals); the test list is the same 3,783 videos for every seed.

| Arm | Validation clips sharing a train group | Validation accuracy | Test accuracy | Optimism (val − test) |
|---|---|---|---|---|
| Grouped (`--grouper`) | 0 % | 79.5 % (74.2–84.8) | 77.9 % (75.5–80.3) | **+1.5 pts** (−2.0 to +5.1) |
| Random (no grouper) | 100 % | 93.8 % (91.8–95.9) | 79.6 % (76.9–82.3) | **+14.2 pts** (13.2–15.2) |

Paired random-minus-grouped optimism: **+12.7 accuracy points, 95 % t-interval 8.3–17.0**. It is positive on all five
seeds (8.2 to 17.4).

What this shows:
- Without the grouper, every validation clip shares a source group (g01–g25 footage) with training, and validation
  overstates test accuracy by about 14 points.
- With the grouper, the validation estimate's interval covers the test accuracy. The grouped estimate is noisier across
  seeds (SD 4.3 vs 1.7 points). Part of that is that it holds out about 180 groups instead of about 950
  near-independent clips; part is the probe itself: test predictions agree on only 71–81 % of clips between seeds
  (V-066).
- On the test set the random arm's model scores +1.7 points higher, paired over the 5 seeds (per seed −1.2, +4.7, 0,
  +4.0, +0.9; 5-seed t-interval about −1.5 to +4.9, so not significant). Both arms train on about the same number of
  clips, but the grouped split takes about 180 whole groups out of training, so it covers fewer groups. The grouper's
  main effect is on how trustworthy the validation number is, at a possible small cost in group coverage (V-069).

These probe accuracies (about 78–80 %) are not comparable with the 83.6 % full-pipeline R3D-18 run. The setup here is different: cached features, the default probe head, and about 950
development rows held out for validation.
