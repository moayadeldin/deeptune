# *DeepTune*

[![deeptune tests](https://github.com/moayadeldin/deeptune/actions/workflows/test.yml/badge.svg)](https://github.com/moayadeldin/deeptune/actions/workflows/test.yml)
[![Documentation Status](https://readthedocs.org/projects/deeptune/badge/?version=latest)](https://deeptune.readthedocs.io/en/latest/)

**DeepTune** is a comprehensive, automated deep learning toolkit supporting computer vision, natural language processing, video analysis, tabular data, and time series. It provides state-of-the-art algorithms and ready-to-use CLI and GUI interface, enabling users to exploit machine learning workflows across diverse applications, including medical imaging, natural language understanding, and action classification. A detailed documentation of DeepTune is available through [docs](https://deeptune.readthedocs.io/en/latest/).

## Features

- **Unified Pipeline**: An automated framework supporting multiple tasks across different domains.
- **Multimodal Support**: Supports image, text, video, tabular, and time-series datasets.
- **Extensive Model Support**: Supports a wide range of models for +40 state-of-the-art deep learning models for vision, NLP, tabular, time-series, and video tasks.
- **Flexible Training Paradigms**: Supports multiple training and fine-tuning options, including end-to-end training, transfer learning, linear readout, and parameter-efficient fine-tuning (PEFT) with hyperparameter tuning, including projection-layer configuration.
- **User-Friendly Interface**: Provides both command-line interface (CLI) and graphical user interface (GUI) for ease of use.

## **DeepTune** Supported Tasks & Models
<p align="center">
  <img width="1822" height="826" alt="deeptune_models" src="https://github.com/user-attachments/assets/750eec30-0b85-4472-a0fe-002a9eb5d4c0" />
</p>

## How to Install?

Given that your device is running on Python 3.12 or newer (the pinned dependencies need it):

```bash
    $ python -m venv deeptune
    $ source deeptune/bin/activate
```

then:
```bash
    (.deeptune) $ git clone https://github.com/moayadeldin/deeptune
    (.deeptune) $ pip install -r requirements.txt
```

or:
```bash
    (.deeptune) $ git clone https://github.com/moayadeldin/deeptune
    (.deeptune) $ cd deeptune
    (.deeptune) $ pip install -e .
```

## Getting Started
1. To start on the GUI:
```bash
    (.deeptune) $ cd deeptune
    (.deeptune) $ python.exe desktop/app.py

```
<p align="center">
  <img width="1907" height="1010" alt="deeptune_gui" src="https://github.com/user-attachments/assets/d6da9d1b-79f5-42f1-940b-7a6a7536c3da" />
</p>

2. To start on the CLI:
```bash
    (.deeptune) $ python -m deeptune --modality <model_name> --model <model_name> --df <dataset_path>
```

Each task (Image Classification & Regression, Sentiment Analysis, Clip-Level Action Classification, ...) has its own set of supported models and specific parameters that must be set in order to exeucte DeepTune properly. You can find the list of supported models with their corresponding parameters in the respective task section in the documentation.

## Trainable-parameter budget (images and video)

Every image and video training run logs one line such as
`trainable params: 98,304 || all params: 33,231,000 || trainable%: 0.2958` and writes
`parameter_summary.json` (total, trainable, frozen, and a backbone / LoRA / head
breakdown) next to `model_weights.pth`.

`--trainable_params COUNT` sets how many parameters may be trained. COUNT accepts
`250000`, `100k`, `1.5M`, `2m` (underscores and thousands commas are fine).

- **Without `--use-peft`**: the new head (`fc1`/`fc2`, and the attention layer of
  frame-pooling video models) is always trained; then backbone parameter tensors are
  unfrozen in reverse registration order (roughly output side first; for ViT, for
  example, `class_token`/`pos_embedding` are registered first, so the order is
  approximate) while they fit. The rest of the parameters stay frozen. BatchNorm
  running statistics are buffers, not parameters, so they still update in frozen
  layers during training.
- **With `--use-peft`**: DeepTune picks the largest LoRA rank that fits.
  - On native video models (`r3d_18`, `swin3d_t`, ...) the rank is `--lora_rank` (default
    16) and only the rank is searched: `--embed_size` stays the head's hidden width. The
    chosen rank is saved as `lora_rank` in `cli_arguments.json`. A budget too small for
    rank 1 plus the head stops with an error instead of narrowing the head.
  - Other PEFT models ignore `--lora_rank` and say so. Their rank is also the head's
    hidden width, so the chosen rank is saved as `embed_size`.
  - Evaluation, embedding and the Test page rebuild the same model from those records. A
    run recorded without `lora_rank` used `--embed_size` as its rank, and still rebuilds.
  - The log and `parameter_summary.json` (`lora_coverage`) report how many backbone
    conv/linear modules received LoRA. On r3d_18 that is all 20 Conv3d layers. Runs saved
    before this was fixed had LoRA on 4 of them; their weights still load, and the other
    adapters start with no effect, so their predictions do not change.
  - Swin's attention `qkv` and `proj` get no LoRA, because torchvision reads their weights
    directly and an adapter there would do nothing. swin3d_t therefore reports 28 of 52.
    Old Swin weights load with those adapters dropped and unchanged predictions. On 2D
    Swin those two were the only targets, so old `--use-peft` Swin runs trained the head
    alone; LoRA now goes on the patch embedding, MLPs and patch merging.
  - Each LoRA rank on r3d_18 costs about 98k trainable parameters, because the adapter's
    first layer keeps the conv's 3x3x3 kernel, so the default rank of 16 costs about 1.6M.

The head alone has `fc1_in × embed_size + embed_size + embed_size × classes + classes`
parameters with the default `--added_layers 2`. With the default `--embed_size 1000`
a ResNet-18 head is already about 515k, so choose the budget and `--embed_size`
together. The budget overrides `--freeze-backbone`. If even the head (or LoRA rank 1)
does not fit, the run stops with the smallest achievable count and suggests
`--added_layers 1` or a smaller `--embed_size`. SigLIP, text, tabular and timeseries
runs do not support it.

```powershell
# images: a 256-wide head (~132k) plus as many top ResNet-18 layers as fit in 500k parameters
.venv\Scripts\python.exe deeptune.py --modality images --df data\images --raw-data --out results --model_version resnet18 --embed_size 256 --trainable_params 500k
# video: LoRA on r3d_18 with a 256-wide head, rank chosen so that at most 1M parameters train (rank 8)
.venv\Scripts\python.exe deeptune.py --modality video --df clips.csv --raw-data --out results --model_version r3d_18 --use-peft --embed_size 256 --trainable_params 1M
```
`tests/training/test_param_budget.py` checks the arithmetic of every example in this
block, so keep it in sync when you change them.

## Training options (images and video)

Everything here is off by default and does not change a plain run. All flags are saved
in `cli_arguments.json`. SigLIP has its own training loop and refuses them, and text,
tabular and timeseries runs do not support them.

| Flags | What they do |
|---|---|
| `--precision bf16\|fp16` | Mixed precision on CUDA (fp16 with a GradScaler). On CPU it does nothing and logs that. |
| `--checkpoint_every N`, `--resume FILE` | Write `last_checkpoint.pt` every N epochs and after the last one, and continue from it at the next epoch boundary. |
| `--select_best`, `--early_stopping_patience N`, `--early_stopping_min_delta`, `--selection_metric` | Keep the best validation weights and reload them after training. Early stopping also stops the run after N epochs without improvement. |
| `--lr_scheduler cosine\|step`, `--warmup_epochs`, `--lr_step_size`, `--lr_gamma`, `--min_lr` | Learning-rate schedule, updated at every optimizer step. |
| `--grad_accum_steps N` | Update every N batches. The gradient is the mean over the samples of the window, and a shorter last window is still applied. BatchNorm still sees the small batches. |
| `--freeze_bn auto\|on` | Keep backbone BatchNorm in eval mode with frozen parameters, so small batches do not disturb the pretrained statistics. `auto` does this when `--batch_size` is under 16 (a starting guess, not a measured cutoff) and the backbone has BatchNorm and pretrained weights. |
| `--seed N` | Seeds python, numpy, torch, CUDA and DataLoader workers. In `deeptune.py` it also fixes the data split, so it varies training and keeps the test set. |
| `--config FILE` | JSON or YAML defaults, keyed by flag name without the dashes. Flags on the command line win, and an unknown key is an error. |
| `--experiment_logger mlflow\|wandb`, `--experiment_name` | Also log to MLflow or W&B if already installed. DeepTune does not install them. |
| `--label_smoothing` | Training loss only. Validation reports plain cross-entropy, so scores stay comparable. |
| `--mixup_alpha`, `--cutmix_alpha`, `--mix_prob` | Mixup and CutMix. All frames of a clip share one weight and one box, so the motion is kept. |
| `--layer_decay` | Each trainable block one step further from the output gets a learning rate this many times smaller. Depth follows module registration order. |
| `--ema_decay` | Validate, select and save an exponential moving average of the weights. |
| `--test_crops 3\|5` | Spatial views at test time, video only. Multiplies with `--test_clips`. Each view is a 7/8 window of the already-resized frame, so it is not the larger-frame 3-crop protocol of the Kinetics papers. |

```powershell
# video: fp16, cosine schedule with warmup, early stopping on the best weights, resumable
.venv\Scripts\python.exe deeptune.py --modality video --df clips.csv --raw-data --out results --model_version r3d_18 --seed 7 --precision fp16 --lr_scheduler cosine --warmup_epochs 1 --early_stopping_patience 5 --checkpoint_every 1
# the same run after a crash; --num_epochs stays the total
.venv\Scripts\python.exe deeptune.py --modality video --df clips.csv --raw-data --out results --model_version r3d_18 --seed 7 --precision fp16 --lr_scheduler cosine --warmup_epochs 1 --early_stopping_patience 5 --checkpoint_every 1 --resume results\deeptune-...\trainval_output_...\last_checkpoint.pt
```

**Resume.** A resumed run restores the model, optimizer, scheduler, scaler, EMA, best-so-far,
logs and all random generators, and on CPU it ends with exactly the same weights as an
uninterrupted run. It starts again from the last checkpoint, not from the middle of an
epoch. The run stops if the train/val data differ from the checkpoint's, because the model
would then have trained on samples now in validation or test: with `deeptune.py`, use
`--fixed-seed` or `--seed` in both runs. `--resume_allow_data_change` overrides this for a
deliberate warm start. Changed settings give a warning that names them. With checkpointing
on, workers restart every epoch, which costs time on Windows.

**Selection.** With `--select_best` or early stopping the validation split selects the
weights, so its scores are optimistic and it is no longer exchangeable with test data.
`training_run.json`, `error_model_fit.json` and the test `error_calibration.json` record
this. The per-prediction error model is fitted on the reloaded best weights, on that same
split, so use a separate split for any calibration that needs a coverage guarantee. A
`--resume` of a run that selected must select too, otherwise it stops with an error.

**Files next to the weights.** `training_metrics.csv` (per epoch: losses, accuracy, learning
rate, updates, seconds, GPU and process memory) and `training_run.json` (the seed in effect,
the options, what selected the weights, the run's memory maximum, and `environment`: commit,
torch version, cuDNN determinism flags) are always written. `peak_process_rss_mb` is sampled
at the end of each epoch and is not a peak of that epoch: on Windows it is the process's
lifetime high-water mark, elsewhere the current RSS. `peak_memory_meaning` in
`training_run.json` says the same.


## Video data: decoding, sampling, augmentation, test-time clips

**Storage.** With `--raw-data`, a class-folder dataset or a CSV/XLSX list of clips
(`videos` = file paths, `labels`, optional `group`, `start_sec`, `end_sec`, any extra
columns) is stored as **file paths** (`--video_storage paths`, the default): clips are
decoded lazily per sample and never copied, so thousands of clips train without being
held in memory. `--video_storage bytes` embeds the encoded clips in the parquet file
(portable; DeepTune's original format). Parquet files of either kind, and saved runs of
either kind, are detected automatically everywhere (train, evaluate, embed, `infer.py`).

**Decoding** (`--video_backend auto|torchcodec|pyav|opencv`, `datasets/video_io.py`):
PyAV by default (in-memory, frame-exact reads, display rotation applied); TorchCodec is
used first if installed; OpenCV is the sequential-read fallback.

**Temporal sampling** (`--temporal_sampling`):

| value | frames per clip |
|---|---|
| `uniform` (default) | evenly spaced over the clip (same as before) |
| `segment` | TSN: one random frame per segment while training, segment centres at test |
| `dense` | `--num_frames` consecutive frames `--clip_stride` apart |
| `motion` | MGSampler: evenly spaced along the cumulative motion curve (codec motion vectors or frame differences, `--motion_source`) |

`--clip_duration_sec S` samples from an S-second window (random position while training,
centred at test).

**Augmentation** (training only, `--video_augment`): temporal jitter, one random-resized
crop and one colour jitter per clip, applied identically to every frame; optional
`--video_speed_perturb 0.2` (playback speed 0.8–1.2×). **Horizontal flip is off unless
you add `--video_flip`**, because mirroring turns "moves left" into "moves right" and so
corrupts any label that depends on direction.

**Test-time clips** (`--test_clips N`): evaluation, embeddings and inference average the
class probabilities of N clips per video; `infer.py` also writes a `clip_disagreement`
column (0 = all clips agree).

**Workers** (`--num_workers auto|N`): `auto` uses 0 workers on CPU; on Windows with a GPU
0 workers below 500 clips (each spawned worker re-imports torch, which costs 15–40 s) and
up to 4 above; `min(8, cpu/2)` elsewhere. Workers receive file paths, never clip bytes.

**Splits.** A `group` column (for example the source video or the subject) is used
automatically for video: every group stays in one split; `split_summary.json` records the
per-split clip and group counts.

**Codec motion vectors** (CoViAR) are available as
`VideoReader(path).get_motion_vectors(indices)`: a `[T, 2, H/8, W/8]` field of dx, dy in
pixels per frame (positive = right / down), zero with `is_intra=True` on I-frames, and an
automatic Farneback fallback for codecs without motion vectors. They are exact for
single-reference encoders (MPEG-4 Part 2, x264 `refs=1`);
`datasets.video_io.reencode_for_motion_vectors` converts other H.264 files.

**Frame cache** (`--frame_cache DIR`, off by default): sampled frames are shrunk so their
short side is `--frame_cache_size` pixels (default 256; `0` keeps the decoded size) and
stored as memory-mapped arrays, keyed by the file, the sampling settings, the frame indices,
the size and the decoder. A hit does not decode the sampled frames again, but each one still
probes the file's metadata, which demuxes it and decodes one frame. Only deterministic clips are cached:
all of validation, test, embedding and inference, and training with plain `uniform`
sampling. Training with `segment`, `dense`, `motion`, `--clip_duration_sec` or
`--video_augment` draws different frames every epoch, so those clips are decoded each time
(a warning says so) rather than reusing one draw. The first read of a clip shrinks it once,
so with a cache the frames the model's resize sees differ slightly from an uncached run.
The size belongs to the pipeline and the folder to the machine: `infer.py` inherits the size
(`--frame_resize`, which also works without a cache; `0` turns it off) but not the folder, so
pass `--frame_cache` again to use one, and it warns if the size differs from training. Interrupted or
concurrent writes never leave a readable partial entry. The cache has no size limit; delete
the folder to reclaim the space.

All of these options are saved in `cli_arguments.json`, so the desktop Test page and
`infer.py` rebuild the same pipeline. `scripts/bench_video_io.py` measures decode speed,
old vs new dataset, motion-vector vs Farneback cost, and an epoch from pixels vs the frame
cache vs cached features.

```powershell
.venv\Scripts\python.exe deeptune.py --modality video --df clips.csv --raw-data --out results --model_version r3d_18 --num_frames 16 --temporal_sampling segment --video_augment --test_clips 3
```

## Video architectures: how a model fuses time

`--video_arch` picks the architecture and `--model_version` its 2D backbone. The run records it
in `cli_arguments.json` (as `--pooling`), so evaluation, embedding and `infer.py` rebuild it.

| `--video_arch` | What it does | Options |
|---|---|---|
| `frame_pool` (default) | Pools per-frame embeddings, then classifies the pooled embedding. | `--pooling mean\|attention` |
| `single_frame` | Middle frame only. A baseline: it cannot see motion. | |
| `late_fusion` | First and last frames, embeddings merged by FC layers; with `--added_layers 2` the hidden layer is the `--embed_size` embedding. | |
| `early_fusion` | All frames stacked on an inflated first convolution. ResNet family; the frame count is fixed at build time. With `--freeze_backbone` that convolution stays trainable: its inflated weights cannot tell frame order until trained. | |
| `slow_fusion` | A native 3D CNN: `--model_version` if it names one, otherwise `r2plus1d_18`. | |
| `tsm` | Temporal Shift Module in each residual block. ResNet family, no extra parameters. | `--tsm_fold_div` |
| `cnn_rnn` | Per-frame embeddings into an LSTM or GRU. | `--rnn_type --rnn_hidden --rnn_layers --bidirectional` |
| `temporal_transformer` | Per-frame embeddings into a small transformer with a CLS token. Passed about half its benchmark runs, see below. | `--tt_layers --tt_heads --tt_dim` |
| `two_stream` | RGB middle frame + stacked motion fields, fused late. ResNet family. With `--freeze_backbone` the motion stream's inflated first convolution stays trainable: frozen, it cannot separate dx from dy. | `--motion_source farneback\|mv --fusion avg\|fc --motion_length --motion_cache DIR` |

```powershell
.venv\Scripts\python.exe deeptune.py --modality video --df clips.csv --raw-data --out results --model_version resnet18 --video_arch tsm
.venv\Scripts\python.exe deeptune.py --modality video --df clips.csv --raw-data --out results --model_version resnet18 --video_arch two_stream --motion_source mv --motion_cache .artifacts\motion
```

- **Motion source.** `farneback` is OpenCV optical flow and works on any codec. `mv` reads codec
  motion vectors: it is cheaper but needs a codec that stores them, and clips of about 48 px or more.
  Fields are stored in pixels per frame. For the model, 5 % of the frame's size per frame maps to 1,
  clipped to [-1, 1]; no mean is subtracted. `--motion_cache` keeps them on disk, keyed by the video's
  hash and the parameters.
- **SigLIP.** `--model_version siglip` uses SigLIP as the frame backbone (with `frame_pool`,
  `single_frame`, `late_fusion`, `cnn_rnn`, `temporal_transformer`, and `--use-peft`), from the command
  line only. Its weights download on first use.
- **Old checkpoints.** Frame-pooling checkpoints from before embeddings were pooled load and predict
  as before (they keep pooling logits).
- **The embedding layer on every video learner.** Every video model follows the DenseNet image learner
  (`src/vision/densenet.py`): with `--added_layers 2` (the default) a knowledge representation layer of
  `--embed_size` units sits before the classification or regression output layer, and the embedding step
  (`embed_output_*`, `python -m embed.video.embed`) returns that layer, so `--embed_size` is the width of the
  extracted embeddings. With `--added_layers 1` the embedding is the backbone's raw features. This holds for
  native 3D models and their LoRA versions, frame pooling, `single_frame`, `late_fusion`, `early_fusion`,
  `tsm`, `cnn_rnn`, `temporal_transformer`, `two_stream` (`fusion fc`; with `fusion avg` each stream has its own
  layer and the embedding is both, concatenated), the V-JEPA 2 / VideoMAE probes and `train_feature_head.py`
  probes (`--added_layers 2 --embed_size N`). `tests/models/test_embedding_layers.py` checks each one.
  `late_fusion` with `--added_layers 2` used to return the concatenated frame features; it now returns its
  `--embed_size` layer (weights and predictions unchanged, so re-extract its embeddings).
- **DenseNet embeddings.** On video, a DenseNet frame model with `--added_layers 1` now embeds to its
  features, not its class logits, so embeddings saved by earlier runs have a different shape. Weights and
  predictions are unchanged. The images embedder still refuses `added_layers` below 2 on DenseNet.
- **What the benchmark shows** (`tests/models/test_temporal_oracle.py`, untrained tiny backbone, CPU,
  held-out scenes): `single_frame`, `mean`, `attention` and `tsm` with its shift turned off stay at chance in
  all 20 runs over five model seeds. A motion model's run counts as passed at 85 % held-out accuracy or more, with
  its reversal and frame-order checks. From 240 clips and five model seeds, `two_stream` passed 5 of 5 with either
  motion source, as did `slow_fusion` (on an untrained r3d_18, not the default r2plus1d_18); `tsm` passed 4 of 5
  and `early_fusion` 3 of 5. `cnn_rnn` passed 2 of 10 runs from 240 clips and 9 of 10 from 800. `temporal_transformer` passed 5 of 10
  from 1500 clips (`tt_dim=64`, learning rate 3e-4); the other runs stayed at 0.50-0.625, so the benchmark does not
  show that it reliably learns direction. `late_fusion` passed 7 of 10 from 800 clips, on a task at half the default
  speed only. At the default speed it passed 0 of 10 (best 0.585), and it cannot pass: on the benchmark's wrap-around
  world, no rule that sees only two frames can exceed about 0.663. This is evidence that the models are wired
  correctly, not a ranking of them or a statement of how much data they need. Real ResNets are not yet measured
  on these models.

## Video features: decode once, extract once

`extract_features.py` splits each video into snippets, runs a frozen backbone on each one
once and stores the result per video. Heads then train in minutes without decoding a frame.
Finished videos are skipped, so an interrupted run continues where it stopped. A video counts as unchanged by its path, size and modification time, and also by a hash of its first and last 64 KiB, so a file rewritten with the same size and time is extracted again. A feature file without its sidecar (a write that did not finish) or with another shape than the sidecar says is refused when loaded.

```powershell
.venv\Scripts\python.exe extract_features.py --data clips.csv --out features --model_version r3d_18 --streams rgb motion
.venv\Scripts\python.exe train_feature_head.py --features features --train_df train.csv --val_df val.csv --test_df test.csv --out probe --num_classes 5 --head linear_probe
```

| flag | default | meaning |
|---|---|---|
| `--data` | required | CSV/XLSX manifest or parquet (paths or bytes); an optional `video_id` column names the files. Within one manifest an id cannot stand for two videos or trims. Ids may not differ only by case, across runs and streams too. A later run may give an id another video in one stream only; loading both streams then refuses, as does a row whose file or clip bytes are not the ones extracted, or a row of one kind against features from the other. Files are compared by path, size and modified time, so a touched or re-copied file needs a new extraction or a row with only a `video_id`, which is not compared at all; a file rewritten with the same size and modified time goes undetected |
| `--out` | required | feature folder; a folder holds one configuration per stream |
| `--streams` | `rgb` | `rgb` and/or `motion` |
| `--model_version` | `r3d_18` | `rgb` backbone: any DeepTune video or frame backbone |
| `--motion_backbone` | `r3d_18` | `motion` backbone; dx, dy and their magnitude go through its RGB filters, which were not trained on motion |
| `--motion_method` | `auto` | `codec` motion vectors, `farneback` flow, or `auto` (codec, else Farneback; recorded per video) |
| `--motion_gain` | 0.05 | multiplies motion after clipping to +-20 input pixels per frame; recorded in the config and sidecar. The default has not been chosen on real clips |
| `--feature_weights` | `pretrained` | `none` = fixed random weights, for tests and timing only |
| `--snippet_frames` / `--snippet_stride` | 16 / same | frames per snippet / between snippet starts |
| `--cache_tokens` | `none` | `none` = one vector `[N, D]`; `8x4x4` = pooled token grid `[N, 8, 4, 4, D]` |
| `--batch_size` | 8 | snippets per forward pass |
| `--feature_input_size` | backbone's own | square input size; keeps that backbone's normalisation and squashes the whole frame. ViT and `mvit_v2_s` accept only their own size (`mvit_v2_s` also only 16-frame snippets), and other values are refused up front |
| `--video_backend` | `auto` | decoder |

**Snippets.** `N = ceil((frames - snippet_frames) / stride) + 1` (1 for a short video), with the
last snippet padded by repeating the final frame. With a stride larger than the snippet, no
snippet starts after the last frame.

**Layout.** `<out>/rgb/<video_id>.npy` and `<out>/motion/<video_id>.npy` are float16 arrays, each
with a `.json` sidecar (fps, snippet_frames, stride, backbone, weights, the licence of exactly those
weights where torchvision states one, the input size really fed, the part of the frame kept
(`field_of_view`), stream, frame range and trim, and float16 rounding stats; motion also records
`motion_gain` and `motion_weights_trained_on_motion: false`). Motion is cut to the same part of the frame
as `rgb` (native presets centre-crop), so a cell of a token grid covers the same place in both streams;
streams that see different parts refuse to concatenate. `datasets.snippet_features.load_snippet_features(out,
video_id)` returns `[N, D_rgb + D_motion]` plus the split. A value that float16 cannot hold (NaN,
inf, above 65504) fails that video instead of being stored; failures go to `<out>/failed.json`, and
the command exits with status 1. Run it again to retry them.

**Training a head.** `train_feature_head.py` needs only the feature folder and manifests with `videos`
or `video_id` plus labels; the video files may be gone. It refuses splits that share an id, a source
video (two trims of one video count) or a value of the `group` column, and warns if a split has no
`group` column. It also refuses motion features from an older preprocessing version. `--test_df` writes
`metrics.json` (accuracy, balanced accuracy, macro-F1, confusion matrix; MSE, RMSE, MAE, R2 for regression;
a `chance` row for a model that only learned the training majority or mean) and per-video `predictions.csv`,
the input to a paired test. `cli_arguments.json` records the seed, the feature config hash and whether the
motion weights were trained on motion. `--added_layers 2 --embed_size N` puts an N-unit embedding layer before the output
layer, as in the DenseNet learner (the default, `--added_layers 1`, keeps the pooled features as the embedding), and
`--save_embeddings` writes every split's embeddings to `embeddings_<split>.parquet` (one column per unit, then `label`,
`video_id` and `group`).

**Token grids and the attentive probe.** A mean-pooled vector throws away where and when something
happened. `--cache_tokens 8x4x4` keeps a coarse grid, and `train_feature_head.py --head
attentive_probe` (the default) reads it through a learned query (`src/video/feature_heads.py`). An
axis is capped at what the backbone produces, for example `r3d_18` on 16 frames gives at most
`2x7x7`, and the sidecar records the real grid. A grid costs storage:

| stored per 16-frame snippet (`r3d_18`, 512-d) | size |
|---|---|
| vector | 1 kB |
| `2x4x4` | 33 kB |
| `2x7x7` (unpooled) | 100 kB |

Whether the finer grid pays off in accuracy depends on the data, so measure it on yours.

## Modern video backbones and ensembles

Pretrained backbones through `transformers`, as frozen features or with LoRA. Nothing here has run on real weights, real
video or the GPU yet, so **DeepTune has no accuracy or memory figure for them**. Published numbers for these models use up to
64 frames and many views per video, so they do not describe a run at DeepTune's 8 or 16 frames with one view.

| `--model_version` | Weights | Licence | Used as |
|---|---|---|---|
| `vjepa2_vitl` | `facebook/vjepa2-vitl-fpc64-256` | MIT | clip model; the default recipe. 256 px, any frame count |
| `siglip2_b16` | `google/siglip2-base-patch16-224` | Apache-2.0 | frame backbone, the appearance stream. 224 px |
| `siglip` | `google/siglip-so400m-patch14-384` | Apache-2.0 | frame backbone. 384 px |
| `videomae_b16` | `MCG-NJU/videomae-base` | CC-BY-NC-4.0, **opt-in** | clip model. 224 px, exactly 16 frames |
| `videomae_v2_b16` | `OpenGVLab/VideoMAEv2-Base` | CC-BY-NC-4.0, **opt-in** | clip model. 224 px, exactly 16 frames. DeepTune reads the weights file into the `transformers` model and never runs the repository's code |
| `dinov3_vitb16` | `facebook/dinov3-vitb16-pretrain-lvd1689m` | DINOv3 License, **opt-in, gated** | frame backbone. 224 px. Meta must approve your Hugging Face account |

`vjepa2_tiny`, `videomae_tiny`, `siglip2_tiny` and `dinov3_tiny` are small and untrained, for tests and smoke runs.
V-JEPA 2.1 is not available: `transformers` has no loader for it, and its weights state no licence.

**Licences.** Choosing a model prints the licence of its weights. Opt-in weights also need the licence named, for example
`--accept_weights_licence CC-BY-NC-4.0`; without it the run stops before loading them. `cli_arguments.json`, feature sidecars,
probe runs, `inference_run.json` and `ensemble.json` record `weights_licence` and `weights_revision`. The revision is the commit
of the Hugging Face snapshot in the local cache; if that cannot be read, it says `unknown: ...` and the weights can only be traced
to their repository name. The non-commercial VideoMAE weights are not for commercial use whatever flag you pass.

**The default recipe: frozen V-JEPA 2 and an attentive probe.** On cached features, so each video is decoded and encoded once:

```powershell
.venv\Scripts\python.exe extract_features.py --data clips.csv --out features_vjepa --model_version vjepa2_vitl --snippet_frames 16 --cache_tokens 8x4x4 --batch_size 1
.venv\Scripts\python.exe train_feature_head.py --features features_vjepa --train_df train.csv --val_df val.csv --test_df test.csv --out probe_vjepa --num_classes 5
```

From pixels, in one command:

```powershell
.venv\Scripts\python.exe deeptune.py --modality video --df clips.csv --raw-data --out results --model_version vjepa2_vitl --num_frames 16 --batch_size 1 --precision bf16
```

Here the encoder stays frozen unless you pass `--unfreeze_backbone` or `--use-peft` (with `--lora_rank`), and the run says so.
`siglip2_b16` and `dinov3_vitb16` are frozen by default too; `siglip`, which came earlier, is not. `--unfreeze_backbone` is refused
on any other model and alongside `--freeze-backbone` or `--use-peft`. The head is `--video_arch attentive_probe` (`--probe_width
--probe_depth --probe_heads`, the default, which the run prints) or `linear_probe`, the plain mean of the tokens. An explicit
`--pooling mean` or another frame pooling is refused on these clip models, because it would not mean what it says. With
`--added_layers 2` (deeptune.py's default) the probe ends in DeepTune's embedding layer, as on DenseNet: its pooled features go
through `--embed_size` units, then ReLU and the output layer, and the embeddings are that layer's output. With the defaults this is
therefore an MLP probe (about 1.1M head parameters on `vjepa2_vitl` with 101 classes), not the frozen linear or attentive probe of
the V-JEPA 2 / VideoMAE papers. `--added_layers 1` gives that probe, keeps the probe's pooled features as the embedding, and
reproduces runs made before this layer existed (2026-11-13), such as the R1 gate. The run prints the head's layout and size,
e.g. `linear_probe head: pooled 1024 -> fc1 1000 -> ReLU -> output 101 (1,126,101 parameters)`. Runs saved before this layer
existed load in the one-layer form, with a note.
Saved weights include the frozen encoder.
The probe defaults to one cross-attention block, while the V-JEPA 2 paper's evaluation uses four.

**Memory on 8 GB.** Not measured yet: `scripts/smoke_modern_backbones.py` reports the peak at the GPU gate. Expect, in order of
cost: a probe on cached features, a frozen forward, LoRA on a ViT-B, LoRA on the ViT-L, and full fine-tuning, which is not expected to
fit. Start `vjepa2_vitl` at batch size 1 or 2 and 8 or 16 frames. Its token count grows with frames: 16 frames at 256 px is 2048 tokens.
`extract_features.py` runs in float32 with no autocast, and a full `8x16x16` grid is large on disk, so pool it. Frame backbones run
one image forward per frame, so a clip's cost grows with `--num_frames`.

**Ensembles** average class probabilities across trained runs, not logits. Each member runs with what it recorded, so backbones,
frame counts, `--test_clips` and preprocessing can differ, and `infer.py --ensemble` refuses flags that would be ignored.
Members must solve the same task. For classification, index k must be one class in every member: a `deeptune.py` run records the path and
hash of its label mapping, and each member is checked against its own record. Members known to differ are always refused. A member
that cannot be verified, such as a run from before this record or one trained without `deeptune.py`, is refused unless you pass
`--allow_unverified_labels`. Then nothing checks the class order, and `ensemble.json` (`label_check`) says so. Finished tables are
checked through their `target` column. Opt-in weights need each member's own recorded acceptance or the flag.

```powershell
.venv\Scripts\python.exe ensemble.py --runs results_a results_b --data clips\ --out both
.venv\Scripts\python.exe infer.py --modality video --ensemble results_a results_b --data clips\ --out both
.venv\Scripts\python.exe ensemble.py --predictions probe_vjepa\predictions.csv probe_siglip\predictions.csv --out both
```

The last form joins finished tables by `video_id`, which is the way to ensemble feature probes. The output has `predictions.csv`
with a `member_disagreement` column, `ensemble.json`, and `inference_metrics.json` when there are labels that can be scored: names
with no mapping are not scored, since a prediction is then only an index. It has no
`expected_error`, because each member's error model describes that member alone. An ensemble is not guaranteed to beat its best
member, so compare them on your own data.

## Per-prediction error estimate (video & images)

Every video (and image) prediction can carry an **`expected_error`** column:

- **classification:** the probability that *this* prediction is wrong;
- **regression:** the expected absolute error of *this* prediction, in target units.

How it works: after training, DeepTune runs the final model once more over the
**validation split** (never the test set) and fits a small error model
(`error_model.json`, plain JSON, saved next to `model_weights.pth`, with fit
details in `error_model_fit.json`). For classification it maps the max softmax
probability onto the error rate actually observed at that confidence
(smoothed isotonic regression, so a less confident prediction never gets a
lower stated error). With fewer than 30 validation samples, or fewer than 5
wrong or 5 right predictions, it falls back to the validation error rate
`(errors + 1) / (n + 2)` for every sample. A regression network has no built-in
confidence signal, so for regression the estimate is the validation mean
absolute error for every sample until a later phase adds an uncertainty
signal. Pass `--no_error_model` to skip the fit. Runs without
`error_model.json` (old runs, or `--no_error_model`) just have no
`expected_error` column. `error_model_fit.json` also records a fingerprint
(`weights_sha256`) of the weights the error model was fitted on. If eval or
inference loads different weights, DeepTune prints a warning and reports no
`expected_error`, rather than a number that belongs to other weights.

Where it appears: the eval folder's `predictions.csv` (one row per test
sample), `infer.py`'s `predictions.csv`, and a summary under `error_estimate`
in `full_metrics.json` / `inference_metrics.json`.

**Reading `error_calibration.csv`** (written on eval, and on inference when
the new data has labels): test samples are sorted by stated error and split
into 10 equal-count bins (deciles). Each row gives the bin's mean stated error
(`stated_mean`), the error actually observed in that bin (`observed_mean`), the
difference (`gap`), and a 95% interval for the observed value
(`observed_ci_low`/`observed_ci_high`; `within_95ci` says whether the stated value
falls inside it). If the estimate is trustworthy, `stated_mean ≈ observed_mean`
in every row. `calibration_error` in the summary is the count-weighted mean
|gap|. For example, 0.03 means the stated error is off by 3 percentage points
on average. For classification, `auroc_error_detection` measures how well
`expected_error` ranks wrong predictions above right ones (0.5 means no better
than chance). With a small test set the bins are small and the intervals wide,
so read the table as a whole rather than one bin at a time.

## Evaluating video models

Every video run through `deeptune.py` now writes `evaluation_report.json` next to `predictions.csv` in `eval_output_*/`: confusion matrix, accuracy, balanced accuracy, macro and weighted F1, per-class sensitivity, specificity, PPV and NPV, one-vs-rest ROC and PR AUC, or MAE, RMSE and R² for regression, with CSV tables and PNG plots. Undefined values are null, never 0.

- **Shared sources:** when test rows name a video that training or validation rows also name, the run prints a warning and the report lists it in `warnings`. This happens when one video gives several rows and there is no group column: the split is by row, so test scores read too high. Add a `group` column naming each row's source video. Clip bytes have no source to compare.
- **Plots** need matplotlib. Without it the report still has its numbers and CSVs, and says the PNGs were skipped.
- **Intervals** are percentile bootstraps over whole groups when a `group` column exists, else over source videos, else over rows, which the report warns about. `n_units` is printed beside each one. They cover which test units were drawn, for this one fitted model. They do not cover training variability, and a wide interval on few groups is the honest result. `--report_boot N` sets the resamples (default 2000); `0` skips the report.
- **Calibration:** ECE, Brier score, NLL and a reliability diagram, before and after temperature scaling. For this the validation split is scored once more, and only those rows fit the temperature. A temperature is never fitted on test rows. `fit_split_used_for_model_selection` says when validation also chose the weights, which makes it a less clean fit. The temperature is only reported (`applied_at_inference: false`). The report warns when validation holds no errors or the temperature is near its bounds; ignore the "after" scores then.
- **Comparing two models** on one test set: `python -m evaluators.video.report compare --a RUN_A/eval_output_x --b RUN_B/eval_output_y --test_df test_split.parquet` gives an interval on the paired difference, resampled together. It is not a p-value and has no correction for many comparisons.

```powershell
python deeptune.py --modality video --df clips.csv --raw-data --model_version resnet18 --out results --validation kfold --k 5
```

`--validation` estimates performance from several fresh models, using the train and validation rows only:

| Value | What it does |
|---|---|
| `holdout` (default) | No extra models: the test score only. |
| `kfold` | `--k` models (default 5), stratified, and grouped when a `group` column exists. |
| `bootstrap632` | Efron's .632+ on `--n_boot` models (default 50) plus one on all the rows. Whole groups are drawn when a `group` column exists. For small datasets. |

Training time is multiplied by the number of models, so try a few epochs first. Each model sets aside 10% of its rows, whole groups, for validation. The test split is not given to any of them and is scored once, at the end, by the usual final model.

`validation_<scheme>/` holds `cv_summary.json`, `fold_metrics.csv`, `assignments.csv` (each row's role in each fold) and `oof_predictions.csv`. `kfold` also fits an error model on out-of-fold rows and checks it on rows it did not see. In `across_folds`, `std` is the spread between models. Its t interval is known to be too narrow because folds share data. `--keep_fold_models` keeps each fold's weights and data subsets. With no group column, rows repeating a source video use that video as their group, and the run prints that it did.

`cv_summary.json` carries these under `caveats`:

- `kfold`: Each fold model trains on fewer rows than the final model, with 10% of its rows held out for checkpoint selection, so these estimates lean pessimistic for the final model.
- `bootstrap632`: Group resampling is an approximation: the .632 weight is derived for independent units, and groups of unequal size make it rougher.
- `bootstrap632`: Resample models train on about 57% distinct units (0.632 x 0.9), with held-out checkpoint selection.
- `bootstrap632`: The apparent model trains on 100% of the rows and selects on its own training rows, so err and Err1 come from differently trained models.

In `bootstrap632`, `out_of_fold` scores each resample's model on its own out-of-bag rows, matching `oob_error`. Metrics that do not split per row, such as F1 and AUC, have a mean there and no interval. `oob_ensemble`, and the probabilities in `oof_predictions.csv`, average the resamples that did not see each row, which describes an ensemble that usually scores higher than any one model. No error model is fitted on them. Their `probability_kind` column says `ensemble`, and `load_oof_predictions` refuses them unless given `allow_ensemble=True`.

**Localisation:** `python -m evaluators.video.localization_report --ground_truth gt_segments.csv --predictions segments.csv --out DIR` gives ActivityNet-style mAP at tIoU 0.1 to 0.9 with the averages over 0.1-0.5, 0.1-0.7 and all, per-class AP and mean boundary error. The metric follows the ActivityNet code as used by CtxPL (Hussain & Gondra, CRV 2026, MIT), and tests compare it with that code. `--uncertainty_column` also checks per-segment uncertainty against false positives per decile on held-out rows. An uncertainty becomes `expected_error` only if that check, on other rows and for the same unit, finds it calibrated: at least 100 rows, a weighted gap of at most 0.05, and in each decile a gap of at most 0.10 or the stated value inside the decile's interval, corrected so that the deciles hold jointly at about 95%. A failed check is not the same as miscalibration: `verdict` says `calibrated`, `miscalibrated`, or `inconclusive` when the data are consistent with being calibrated. Calibrated data needs about 500 to 800 rows to pass reliably. Scores are not comparable with CtxPL's THUMOS'14 tables: it filters predictions that overlap Ambiguous segments and scores in snippet units, and this report does not.

### Export to df-analyze

[df-analyze](https://github.com/stfxecutables/df-analyze) runs feature selection, classical models and stacking on tables. `--export_dfanalyze` writes the clip embeddings for it in `dfanalyze_export_*/`:

```powershell
python deeptune.py --modality video --df clips.csv --raw-data --model_version resnet18 --out results --export_dfanalyze --dfanalyze_extras tta motion --dfanalyze_dims 32
python df-analyze.py --df "results/deeptune-.../dfanalyze_export_.../dfanalyze.csv" --target target --mode=classify --classifiers lgbm rf lr sgd knn mlp dummy --embed-select none linear lgbm --outdir ./dfanalyze_results --grouper group
```

The exact command for each export is in its `dfanalyze_export.json`. It was written from df-analyze's `docs/arguments.md`; df-analyze is not a DeepTune dependency.

| Flag | Default | Meaning |
|---|---|---|
| `--dfanalyze_extras tta` | off | Mean and standard deviation of the embedding over `--dfanalyze_clips` clips (default 5). |
| `--dfanalyze_extras motion` | off | `motion_mean`, `motion_std`, `motion_max`, `motion_p90`, from a frame-difference curve. |
| `--dfanalyze_extras ids` | off | `split` and `video_id` columns, which the command passes to df-analyze's `--drops`. |
| `--dfanalyze_dims N` | all dimensions | PCA to N components, fitted on the training rows only. df-analyze advises under about 100 features. |
| `--dfanalyze_rows` | `test` for a trained model, `all` for `--use_case pretrained` | Rows of `dfanalyze.csv`: `test`, or `all`. |

What keeps the numbers honest:

- For a trained model, `dfanalyze.csv` holds test rows by default. df-analyze makes its own split of whatever it reads (40% holdout by default), and embeddings of rows the model trained on fit better than new rows, so `all` makes its holdout scores read too high. A pretrained model saw no row, so its default is `all`; with `--dfanalyze_dims` the export then warns that PCA's training rows are in the file.
- These rows already fed DeepTune's report, so this is exploratory, not a second sealed test. `dfanalyze_export.json` says so too, and from the embedding script, which has no such record, it says this is unknown and asks you to check. With one `--df` file, df-analyze makes its own holdout (`--test-val-size` sets its size); to keep DeepTune's split, use the train and test files below.
- Group ids, split names and video ids are not features. When the data has groups, the CSV has a `group` column and the command passes it to `--grouper`, which keeps groups whole and removes the column from the features (upstream `src/df_analyze/preprocessing/prepare.py`). All ids are in `dfanalyze_ids.csv`.
- The export warns below 10 rows per feature, since df-analyze holds out 40% of the rows.
- Every split is sampled the same way, as at test time, with no augmentation. A video or group in two splits is refused.

`dfanalyze_train.csv`, `dfanalyze_val.csv` and `dfanalyze_test.csv` are always written, for fitting on one and scoring on another: pass them to df-analyze's `--df-train` and `--df-tests`. To find the rows of a df-analyze holdout again: `python -m handlers.get_intersection --df_parquet_path dfanalyze.parquet --df_csv_path holdout.csv --out DIR`; the result carries their ids. The two files must share a feature column; sharing only the target or an id, or columns that tell under half of the Parquet rows apart, is refused.

Embedding script: add `--export_dfanalyze` to `python -m embed.video.embed`, with `--dfanalyze_train_df` (needed for `--dfanalyze_dims`) and `--dfanalyze_val_df`. With `--use_case pretrained`, embeddings now come from the bare backbone at its own width, ignoring `--added_layers` and `--embed_size`. Before, they could be the output of a randomly initialised head, so re-extract any you made that way. `weights_licence` in the records states the terms of those weights: some `DEFAULT` weights are non-commercial, such as `vit_h_14`'s.

## Automatic model selection (video)

`select_model.py` cross-validates candidates of a grid with grouped k-fold on development rows, ranks them, then refits the winner and scores it once on a sealed test set. Four strategies (`--search`) decide which candidates train; all of them share the sealed test set, the checks, the ledger and resume, and none reaches the sealed rows: each one only names candidates and the engine builds every command line, always on `data/dev.parquet`. That is a convention of the strategy interface, which a test enforces for every shipped strategy (every Parquet read is logged; the sealed file is read once, by the final run).

```powershell
# Check the grid and print the counts, without training anything
python select_model.py --df clips.parquet --out search --backbones resnet18 r3d_18 vjepa2_vitl --train_modes frozen lora:8 full --learning_rates 1e-4 1e-3 --dry_run
# The smart search (the default): profile, screen, tune, re-check, final CV, then the one sealed-test score
python select_model.py --df clips.parquet --out search --backbones resnet18 r3d_18 vjepa2_vitl --train_modes frozen lora:8 full --learning_rates 1e-4 1e-3 --k 5
# Every candidate (refused over --max_hours unless --yes)
python select_model.py --df clips.parquet --out search --search exhaustive --backbones resnet18 r3d_18 --train_modes frozen lora:8 --k 5
```

**Which strategy.**

| `--search` | What trains | Use it when |
|---|---|---|
| `smart` (default) | Stage 0 profiles the development rows. Stage 1 screens one small model per backbone family, then every backbone of the best families, in two views when the grid has both kinds of train mode: frozen (a cached-feature probe) and trainable (short runs at the grid's first trainable mode). Each view keeps its own `--top_families` (2) and `--top_backbones` (3); the survivors are the union, since frozen features can rank backbones differently from fine-tuning. Stage 2 tunes each survivor one group at a time: temporal head, then what trains together with the learning rate (one group: the rate that suits a train mode depends on it), frames, augmentation. Stage 3, on the `--recheck_models` (2) best, re-checks pairs of groups: every combination when their value counts multiply to at most `--recheck_full_product` (6), else the two runner-ups together; one more pass runs if that wins. Stage 4 ranks the `--final_top` (3) by grouped CV. | Most grids. Its reason for every choice is printed and kept in `stages.json` and `selection.json`. It catches the interactions it tries and no others: see the regret study. |
| `exhaustive` | every runnable candidate | small grids, or when you need every number |
| `random` | seeded draws without replacement, `--n_trials` and/or `--max_hours` | large grids with no structure to exploit; a baseline for the others |
| `bayes` | Optuna's TPE sampler over the axes, one trial at a time, `--n_trials` and/or `--max_hours` | large grids, when trials are expensive. Needs `pip install optuna` (optional; nothing else imports it) |

**Cost.** Exhaustive: `candidates x k + 1` trainings, where `candidates = |backbones| x |video_archs| x |poolings| x |train_modes| x |learning_rates| x |num_frames| x |augmentations|`, less the combinations folded together (augmentation on a frozen backbone, below). Three backbones, two train modes and two learning rates with k = 5 are already 12 x 5 + 1 = 61 trainings; on the 8 GB laptop each can take minutes to hours. Smart, at most, with `V` screening views (1 or 2): `V x F` family screens (if `F > --top_families`) + `V x` the backbones of the kept families (if more than `--top_backbones`) + `S x (1 + sum of the tuned group sizes)` for the `S` survivors (up to `V x --top_backbones`, plus `--include`; the train-mode-and-rate group's size is train modes x rates) + `--recheck_models x (pair combinations + sum of group sizes)`, where a pair of groups counts the product of their sizes when that is at most `--recheck_full_product`, else 1; each times k (screens at `--screen_epochs`, probes about one epoch), + 1 final refit (+ `--final_top` with `--tune_epochs`). The ledger reuses any run already made, so it is usually fewer, but on a small grid smart can approach exhaustive's count. Random and bayes: `--n_trials x k + 1`. The counts and a time estimate are always printed before anything trains.

**Screening protocols.** Smart's frozen view screens with cached frozen features and an attentive probe (`--screen probe`: extract_features.py once per backbone, then train_feature_head.py per fold) when every screened backbone can be probed, else with short deeptune.py runs (`--screen cv`, `--screen_epochs`, default 2); `--screen auto` (the default) chooses, and an explicit `--screen probe` that cannot run is refused before anything trains. The trainable view always uses short runs. `--screen_views frozen|trainable` keeps one view. The protocol chosen for each view, and why, is a recorded decision. Both run on the same development folds as the final ranking (the fold check stops the search otherwise). Their scores are on another protocol than the full cross-validation, so the leaderboard lists them with their `protocol` and no rank, and they never compete with cv scores. `--tune_epochs` makes tuning cheaper too; the `--final_top` are then cross-validated again at `--epochs`.

**Validity.** Every stage of smart (and every step of random or bayes) chooses on the same development folds as the final ranking, so its choices are optimistically biased too, not only the winner's score. The sealed-test score is the honest number; the output and `selection.json` say so.

**Augmentation is an axis.** `--augmentations off aug aug_mix` (the default for smart; `off aug` for regression; `off` for the other strategies): `aug` is `--video_augment` with `--video_speed_perturb 0.1`; `aug_mix` adds mixup (alpha 0.2) or CutMix (alpha 1.0) on half the batches (`--mix_prob 0.5`). By rule it is searched only where backbone weights train: a frozen candidate runs once, without augmentation, and the leaderboard's augmentation column says `not searched (frozen-backbone rule)`. This is a choice of the search, not a limit of deeptune.py, which would augment the clips a frozen backbone's head sees: the rule keeps the grid smaller and matches the cached-feature probe, which never augments. Augmentation reaches training rows only: deeptune.py never augments validation, fold-held-out or test rows. **Flipping** (`aug_flip`, `aug_mix_flip`, i.e. `--video_flip`) turns left motion into right motion, so it needs `--allow_flip`, your statement that the labels do not depend on direction. Augmentation flags given through `--deeptune_args` reach every run, frozen ones included, and cannot be combined with the axis.

**Overrides.** `--exclude backbone=swin3d_b` (also `family=`), `--fix learning_rate=1e-4` (other values skipped, the axis not tuned) for every strategy; `--include family=vjepa2` keeps a family or backbone past smart's screening cuts. Excluded and unfixed candidates are listed as skipped with the reason.

**Budgets.** For exhaustive, `--max_hours` (default 8) is a start gate, as before. For smart, random and bayes it is a running budget: no new training starts once the trainings in the ledger add up to it, and what finished is ranked (`selection.json` records that it stopped early).

**Resume.** Random replays the same seeded order; bayes rebuilds its Optuna study from the ledger at every step, with a sampler seeded by (`--seed`, step), so an interrupted search goes on exactly as an uninterrupted one would; smart re-derives every decision from the ledger. Optuna only ever sees development cross-validation means.

**Regret study.** `python scripts/study_search_regret.py` compares smart (and smart with its frozen screening view only, and without stage 3), random and bayes with exhaustive on a 30-candidate simulated grid, on three surfaces: one with a train-mode x learning-rate interaction, and the ml-critic's A (LoRA prefers the high rate, full fine-tuning the low) and B (frozen features rank the backbones opposite to fine-tuning). CPU, simulated scores, not real data. Results and their limits are in `docs/video-plan/reports/R3b.md`: the surfaces were written knowing where smart looks, so smart's zero regret there shows its mechanisms work, not that it beats bayes in general.

**Flags of another strategy are refused**, not ignored: `--n_trials` with smart or exhaustive, `--bayes_startup` with anything but bayes, smart's knobs with the others.

- **Axes.** `--backbones`, `--video_archs`, `--poolings`, `--train_modes`, `--learning_rates`, `--num_frames`, `--augmentations`, or a JSON file with these keys (`--grid`; a flag replaces the same key). `default` leaves the deeptune.py flag out. Train modes: `frozen` (head only), `full`, `lora:R` (LoRA rank R) and `partial:COUNT` (the head plus the top layers within COUNT parameters, `--trainable_params`).
- **Data profile.** Before the checks, every strategy profiles the development rows (never the sealed ones): clips, groups, classes, cheap label checks (one file with two labels, the same file twice, labels differing only in case or spaces, classes with fewer groups than folds) and, on `--profile_clips` (16) sampled clip files, the frame count and a quick motion probe (Farneback flow). It prints suggestions and changes nothing (`profile.json`).
- **Checks.** Every candidate's deeptune.py command line goes through deeptune.py's own parser, and its model is built once on the CPU by the trainer's own builder (`--preflight full`, the default). Invalid combinations are listed as **refused** with deeptune.py's reason. Candidates over `--max_trainable_params`, or over the GPU's memory by a rough estimate (weights, gradients and Adam state, plus measured activations; `handlers/model_selection/checks.py`), are listed as **skipped**. None is dropped silently: all are in `candidates.csv`, the ledger and the leaderboard. The preflight loads each backbone's weights, downloading them if they are not cached; `--preflight off` skips it.
- **Time estimate.** The cheapest candidate runs for 1 epoch on 2 folds, and that time is scaled to each candidate by its FLOP-based cost, rows, k and epochs (`handlers/model_selection/estimate.py`). It is rough. It leans high, since early stopping (`--early_stopping_patience`, default 3) can only shorten runs. `--dry_run` trains nothing, not even the pilot. `--estimate_only` runs the pilot and stops. Over `--max_hours` (default 8), or over 50 trainings with no estimate, the search refuses to start unless `--yes`.
- **Sealed test set.** Before anything trains, `--test_fraction` (default 0.2) of the groups is set aside, stratified and grouped (the `group` column, or `--grouper`), with `--seed`. The record is in `data/split.json`. Candidates get only `data/dev.parquet`, and run with `--cv_only`: grouped k-fold over every development row, no test split, no final model. Only the winner trains once more, on all development rows, and is scored once on `data/sealed_test.parquet` through `--test_df`.
- **What the numbers mean.** The leaderboard ranks by the mean metric over folds (`--metric`, default `accuracy`, or `mae` for regression), with the fold SD and a group-bootstrap interval of the pooled out-of-fold metric. `selection.json` gives the winner, why it won, and the paired difference to the runner-up on the same out-of-fold rows with an interval. **The winner's cross-validation score is optimistically biased** by the choice itself (the winner's curse); the sealed-test score is not. Neither is a promise of accuracy on other data.
- **Warnings.** The search warns, and `selection.json` records, when clips are treated as independent (no group column; UCF101-style `_gNN_` names are pointed out), when classes are imbalanced and the metric is accuracy (`--metric balanced_accuracy` is offered), and when ledger lines come from another git commit (each line records its commit). Candidates cross-validated on different folds are never ranked against each other.
- **Resume.** Each finished candidate is one line of `ledger.jsonl`: done, failed, did_not_fit (out of memory, the search goes on), refused or skipped, with fold metrics, time and reason. Rerunning the same command resumes, and Ctrl+C loses at most the candidate that was running. A changed dataset or changed settings are refused; a changed grid needs `--allow_grid_change`. The sealed test set scores one winner per search folder; `--rescore_sealed_test` allows a second, and `selection.json` then says the score is no longer untouched.
- **The laptop.** Runs are sequential deeptune.py subprocesses, so each frees its memory, with `--num_workers 0` by default. `--deeptune_args --precision bf16`, last on the line, passes more deeptune.py flags to every run, word by word (no shell splitting, so Windows paths keep their backslashes). Flags that select_model.py sets itself are refused, abbreviations included: the data, split, seed and folds, the grid axes, epochs, batch size and the like.

Outputs in `--out`: `leaderboard.csv`, `selection.json`, `ledger.jsonl`, `candidates.csv`, `profile.json`, `stages.json` (each stage's choice and reason), `data/` (split and record), `runs/<key>/` (each candidate's deeptune.py folder and log), `features/` (smart's cached probe features) and `final/<key>/`.

deeptune.py gained the two flags this uses, for video: `--cv_only` (with `--validation kfold` or `bootstrap632`, cross-validate every row of `--df` and stop) and `--test_df FILE` (use this Parquet file as the test split; `--df` then gives training and 10% validation, whole groups; a shared group, video or unseen class is refused).

## "Not sure": abstention with a target error (video classification)

The model can decline to answer. `--target_error` asks it to say "not sure" rather than exceed an error rate among the clips it does answer. **This does not promise any accuracy, and it cannot remove every wrong answer.** A weak model answers little or nothing, and a stronger one answers more at the same target.

```bash
python deeptune.py --modality video --df clips.csv --raw-data --model_version r3d_18 --out runs/ --target_error 0.05
python infer.py --modality video --checkpoint runs/.../trainval_output_*/model_weights.pth --data new_clips/ --out preds/ --model_version r3d_18 --num_classes 101
```

- **What happens:** `--calib_fraction` (default 0.1) of the dataset moves from the training split into a separate calibration split, whole groups at a time, so training has less data. Validation and test rows do not change. Validation is not used to calibrate, because it chose the weights. Test rows are never used to fit.
- **Inference:** `infer.py` reloads `abstention.json` from beside the weights. `predictions.csv` gains `decision` (the label, or `not sure`) and `answered`, and `abstention_summary.json` says what was promised. `--no_abstain` turns it off.

| `--abstain_guarantee` | What is bounded | How it holds |
|---|---|---|
| `selective_risk` (default) | Error among answered clips: take a new group with an answered clip, then one of its answered clips | With probability at least 1 - `--abstain_delta` (0.95 by default) over the calibration draw, for new groups i.i.d. with the calibration groups |
| `silent_error` | The chance that a new group has any answered wrong clip. This is not the error among answered clips | On average over calibration draws, for new groups exchangeable with the calibration groups |

- **Groups matter.** Clips cut from one video are dependent, so the effective sample is the number of groups, and more clips per group mostly do not help. Give your data a `group` column. Without one, clips naming the same source file are treated as one group. Otherwise, **the output says the guarantee is at clip level and assumes independent clips**. Pre-cut segments of one recording in separate files look independent and nothing here can detect them, so the guarantee would not hold for them.
- **When the target cannot be met** on the calibration data, every clip gets `not sure`, the output says so, and it states the lowest target those data support.
- **Few groups.** Below an effective n that depends on the target (70 groups at 20%, 160 at 10%, 342 at 5%, 903 at 2%, 1810 at 1%), `loose` is true. For `silent_error` the headline says "Guarantee is loose": one calibration draw can miss half as much again as the target, and `realised_coverage` gives the interval from the Beta distribution on the number of groups. For `selective_risk` the bound itself still holds with few answered groups, so the headline says "Few answered group units" instead: the bound is conservative there and how much is answered varies a lot between draws.
- **Budget first.** Before training, a `Certification budget` line says how many wrong calibration groups the target can tolerate, for example at most 2 of 250 groups (0.8%) for a 5% target at delta 0.05. The bound is conservative, so a model needs observed error well under the target. `abstention.json` repeats it under `certification_budget`.
- **Not guaranteed:** accuracy on any one clip, group or class; per-class error; clip-weighted error if big groups err more (it is reported beside the group-weighted one); new clips from a group already seen; any distribution shift; wrong calibration labels.
- **Settings must match.** The threshold belongs to its weights and scoring settings. Other weights: no abstention is applied. Another `--test_clips`, `--test_crops`, sampling or frame count, another `--label_mapping` than the run's, or another `error_model.json` behind `--abstain_score expected_error`: a warning, and `guarantee_holds` becomes false. A run that used `--resume_allow_data_change` claims no guarantee, as its weights may have trained on the calibration rows. Calibration labels must be class indices in range, or class names the run's `label_mapping.json` knows; anything else is refused. Probabilities are the raw softmax, because the temperature in the evaluation report is not applied at inference, and the guarantee does not need them to be calibrated.
- **On the test set:** `eval_output_*/` gets `abstention_report.json`, `selective_risk_curve.csv` and `.png`, and `predictions_abstention.csv`. The plot draws the target against the quantity it bounds: group-weighted error for `selective_risk` (clip-weighted error is drawn beside it, marked not guaranteed), the share of groups with an answered wrong clip for `silent_error`. Intervals are pointwise, over resampled whole groups; the plot is skipped with a warning without matplotlib. One test set is one draw: a point above the target does not by itself refute the guarantee.
- **A finished run:** `python -m evaluators.video.abstention_fit --checkpoint <weights> --calib_df <groups the run never saw> --target_error 0.05`. The run's own `data_splits_*` train, validation and test files are always checked, and `--other_df` adds more. Any group or source overlap removes the guarantee, and so does having nothing to compare with (weights moved away from their run, or clip bytes with no group column). It warns when the run already has test results, since a rule fitted after seeing them is not independent of them.

Choose the target before seeing test results. Trying several targets on one test set and keeping the best is model selection on test. Methods: the default `selective_risk` is Learn then Test risk control (Angelopoulos et al., arXiv 2110.01052) applied to per-group losses, not conformal prediction; `silent_error` is split conformal on one score per group, and no prediction sets are built, with realised coverage from Angelopoulos & Bates (arXiv 2107.07511). Classification only for now.

## Timeline: what happens when in a long video

A clip classifier gives one label per clip. `infer.py --timeline` slides it over each video in
overlapping windows and turns the result into **segments**: start, end, label, confidence.

```bash
python infer.py --modality video --checkpoint runs/.../trainval_output_*/model_weights.pth --data long_videos/ \
    --out timeline/ --label_mapping runs/.../data_splits_*/label_mapping.json \
    --timeline --window_sec 2 --stride_sec 1 --smooth_windows 3 --min_segment_sec 2 --background_label background
```

- **Windows.** `--window_sec` long, `--stride_sec` apart (the last window ends at the video's end). Each
  window goes through the run's own clip pipeline (`predict_video`: the recorded sampling, frame count and
  preprocessing), and each decodes only its own frames, so memory does not grow with video length.
- **Smoothing.** A running median over `--smooth_windows` windows removes one-window flicker. Each window
  owns the stretch of time nearest its centre, so segments never overlap. Equal neighbours merge; segments
  shorter than `--min_segment_sec` join the longer neighbour. Classes named in `--background_label` (for
  example a `background` class you trained) are left out of the segment list, and windows whose top
  probability is below `--min_confidence` become `uncertain`.
- **Skipping still stretches.** `--skip_static THRESHOLD` does not score windows whose mean motion
  (`--timeline_motion`: codec motion vectors or frame differences) is below the threshold, in the spirit
  of SCSampler (Korbar et al., ICCV 2019). They are labelled `static`.
- **Outputs.** Per video, `timeline/<video>/timeline.csv` (one row per window: times, label, smoothed
  and raw probability per class) and `segments.json`; for all videos, `segments.csv`
  (`video-id,t-start,t-end,label,score`) and `timeline_run.json` (settings, windows scored, time).
- **Scoring.** `--ground_truth gt.csv` (`video-id,t-start,t-end,label`, video-id = file name without
  extension) adds `timeline_metrics.json`: detection mAP at tIoU 0.1 to 0.9 and boundary error, computed
  with `evaluators/video/localization_report.py`.
- **Training on parts of long videos.** A manifest row may name a time range with `start_sec` and
  `end_sec`, so one long video can give several labelled clips. Rows cut from the same file must share one
  `group` (for example the video name), so the whole video stays in one split. A split by any other column
  (`--grouper`) refuses a video whose clips have different values of that column.

`scripts/timeline_untrimmed.py` runs the whole thing on the synthetic untrimmed task (Phase 2): it trains on
window clips cut from the training videos, runs the timeline on held-out videos and compares the model with a
random control and a pixel oracle; results are in
[docs/video-plan/reports/C1-timeline-unsupervised.md](docs/video-plan/reports/C1-timeline-unsupervised.md).
In the desktop app the same settings are under **Test → Timeline: what happens when**.

## Which clips look alike, and which are unusual

`analyse_embeddings.py` works on a run's clip embeddings (`embed_output_*/*_embeddings.parquet`) or any table
with numeric feature columns:

```bash
python analyse_embeddings.py --embeddings runs/.../embed_output_x/x_cls_embeddings.parquet --out analysis/
```

- **PCA** (explained variance, components for 90%) and, when there are labels, **LDA**.
- **K-Means** (k-means++, `--n_init` restarts) for every k from `--k_min` to `--k_max`: the elbow and the
  silhouette; the best silhouette is the suggested k. **Hierarchical** clustering (`--linkage` ward, average,
  complete or single) at that k, with the dendrogram. With labels, ARI and NMI say how well the clusters match them.
- **Unusual clips.** A small autoencoder is fitted on 60% of the rows (or a `--role_column` of fit/val/test);
  a clip's anomaly score is its reconstruction error; the threshold flags about `--target_fpr` of the
  validation clips. Rows sharing a `--group_column` value (default `group`, e.g. the source video) always
  share a role, so the reported false-alarm rate (with a 95% interval) is on unseen groups. Labels given in
  `--outlier_label` are never used for fitting and are scored (AUC, detection rate).
- **Read the clusters against chance and against how the features were made.** Embeddings from a fine-tuned
  head were trained with the labels, so high ARI/NMI there is not label-free discovery; random clusters
  already score NMI around 0.26 with 100 classes. A silhouette that is flat across the k range does not
  estimate the number of classes.
- Outputs: `summary.json`, `clusters.csv` (cluster, PCA coordinates, anomaly score per clip), `anomaly.csv`,
  `kmeans_sweep.csv`, `linkage.npy` and PNG plots. In the desktop app: **Features & probes → 3. Cluster clips
  and find unusual ones**.

## Detect and track objects in video

Describe what to find in words. No labels or training needed:

```bash
python track.py --video street.mp4 --prompt person --prompt car --out runs/street --save_video
python track.py --video lobsters.mp4 --prompt lobster --out runs/lobsters --save_video
python track.py --video_dir clips/ --prompt lobster --prompt fish --detector owlv2 --out runs/clips
```

**Detectors** (`--detector`, all Apache-2.0, loaded through 🤗 `transformers`, downloaded on first use):

| `--detector` | Model | Finds | Size |
|---|---|---|---|
| `auto` (default) | `dfine` when every prompt is a COCO class, else `grounding_dino` | | |
| `dfine` | D-FINE-L, Objects365 → COCO (`ustc-community/dfine-large-obj2coco-e25`) | the 80 COCO classes: person, cat, dog, car, bus, bird, horse, chair, bottle... (plurals and words like *people*, *kitten* are understood) | 0.13 GB |
| `grounding_dino` | Grounding DINO tiny (`IDEA-Research/grounding-dino-tiny`) | any words | 0.7 GB |
| `owlv2` | OWLv2 base (`google/owlv2-base-patch16-ensemble`) | any words | 0.6 GB |
| `pet_fasterrcnn` | your locally fine-tuned cat detector (`--detector_model best.pt`) | cat | local |

D-FINE is a trained closed-set detector, so on its 80 classes it is far more
accurate and faster than the open-vocabulary models (see the measured results
below); for anything else (lobster, forklift, a logo) use Grounding DINO or OWLv2.

**Tracker** (`--tracker botsort`, the default). A re-implementation of
**ByteTrack** (Zhang et al., ECCV 2022) links boxes into tracks: a
constant-velocity Kalman filter, a Hungarian match of high-score boxes and a
second match of low-score boxes, which keeps objects that are briefly blurred or
partly hidden. On top of it, from **BoT-SORT** (Aharon et al., 2022):

- **Camera-motion compensation** (`--cmc sparse`): optical flow on the background
  (detection boxes masked out) estimates how the camera moved, and every
  predicted track moves with it, so a panning or shaking camera no longer breaks tracks.
- **Appearance (Re-ID)** (`--reid auto|cnn|color|none`): each box gets an
  appearance vector (ResNet-18 ImageNet features, or a colour histogram when
  those weights are not downloaded); a nearby box that looks like the track wins
  over a slightly better-overlapping box that does not.

Then, because the whole video is processed before anything is written, an
**offline pass** (`spatial/postprocess.py`) repairs what an online tracker cannot:

- tracks seen on fewer than `--min_track_len` frames (default 3) are dropped as noise;
- a track that ends and one that starts up to `--link_max_gap_s` seconds later
  (default 3) are **joined** when the jump fits the motion, the sizes match, they
  look alike, and the link is unambiguous (no other candidate either way). This
  is what stops one cat that walks behind a chair from being counted twice;
- holes inside a track up to `--interpolate_max_gap_s` seconds (default 1) are
  filled with interpolated boxes, and each track's first box (which ByteTrack
  only confirms one frame later) is written too.

`--tracker bytetrack` gives the previous plain tracker; every part above can
also be switched on or off on its own. All of it is in the desktop app under
**Analyse video → More tracking options**.

Each video gets its own folder (`<out>/<video name>/`):

| File | Contents |
|---|---|
| `detections.json` | every sampled frame: `box_xyxy` (pixels), `score`, `label` |
| `tracks.csv` | MOTChallenge format, no header: `frame,id,x,y,w,h,score,class,-1,-1` (frame is 1-based; class is the 1-based prompt index) |
| `track_labels.csv` | `track_id,class_id,label` |
| `summary.json` | per prompt: `count` (number of unique tracks), first/last seen (seconds), and each track's frames, duration and number of observations; `tracking` records the tracker parts used and what the offline pass did (links, dropped tracks, filled boxes) |
| `overlay.mp4` | with `--save_video`: the video with boxes and `label #id` drawn on it |

`<out>/counts.csv` lists video, label and count, and `<out>/track_arguments.json`
records every setting used (including what `auto` resolved to).

Useful options:
- `--box_threshold`: default 0.1 for D-FINE and OWLv2, 0.2 for Grounding DINO.
- `--text_threshold`: Grounding DINO only.
- `--every_n_frames`: detect on every n-th frame only, which is faster.
- `--batch_size`, `--device auto|cpu|cuda`.
- `--track_high_thresh` / `--track_low_thresh` / `--new_track_thresh`, `--track_buffer`,
  `--appearance_thresh`, `--proximity_thresh`, `--link_appearance_thresh`.
- `--class_agnostic`: let one track switch between prompts and take the majority label.
- `--cross_label_nms 0.7`: when boxes of *different* prompts overlap (Grounding DINO
  often finds one object for both "lobster" and "crab"), keep only the best-scoring
  one, so the object is counted once. This is off by default, so such an object is
  counted under each prompt.

Run `python track.py --help` for the full list. Bad arguments stop the run before
any video is read or weights load (exit code 2). The exit code is 1 when any video
fails; failed videos are listed in `<out>/errors.json`. Prompts may contain dots
("St. Bernard"). `scripts/smoke_track.py` runs the detectors with real weights on
a generated clip.

### Measured tracking accuracy (MOT17)

`scripts/benchmark_mot17_botsort.py` scores the trackers with the official
TrackEval on the labelled MOT17 training videos, using the public detections
(so only the tracker differs). Design decisions used videos 02, 04 and 05;
the numbers below are the four **held-out** videos (09, 10, 11, 13), with ResNet-18 appearance
(`--reid cnn`; a fresh install's `auto` uses colour histograms until those weights are downloaded, which was
not measured). Four videos and no confidence interval: 11 of the 12 video/detection pairs improve, and one
early run did score all seven videos before the linking rule was final (details in the report):

| Public detections | Tracker | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|
| FRCNN | bytetrack (old default) | 46.2 | 53.1 | 51.9 | 483 |
| FRCNN | **botsort** (new default) | **48.6** | **55.7** | **53.2** | **310** |
| SDP | bytetrack | 50.1 | 59.7 | 61.5 | 460 |
| SDP | **botsort** | **54.1** | **64.6** | **64.2** | **219** |
| DPM | bytetrack | 30.3 | 38.5 | 31.7 | 186 |
| DPM | **botsort** | **34.7** | **43.8** | **32.9** | **108** |

End to end, with DeepTune's own detectors on the raw frames of the same four videos (prompt `person`,
settings exactly as `track.py` resolves them; `scripts/benchmark_mot17_e2e.py`):

| Detector | Tracker | HOTA | DetA | AssA | IDF1 | MOTA | ID switches | Detector frames/s |
|---|---|---|---|---|---|---|---|---|
| Grounding DINO tiny | bytetrack (old default) | 42.0 | 38.1 | 46.7 | 49.9 | 41.3 | 137 | 3.3 |
| Grounding DINO tiny | botsort | 43.3 | 39.6 | 47.5 | 50.6 | 40.9 | 79 | 3.3 |
| OWLv2 base | bytetrack | 39.0 | 39.0 | 39.4 | 48.1 | 37.2 | 317 | 2.0 |
| OWLv2 base | botsort | 41.1 | 39.5 | 43.1 | 49.6 | 31.8 | 203 | 2.0 |
| D-FINE-L | bytetrack | 44.5 | 44.2 | 45.5 | 54.0 | 46.6 | 221 | 20.8 |
| D-FINE-L | botsort (**new default**) | **46.5** | 45.3 | 48.2 | **56.2** | 46.5 | 179 | 20.8 |

The detector matters most: D-FINE alone lifts DetA by about 6 points and runs 6x faster (RTX 5060 laptop GPU,
batch 4; each detector with its own `track.py` defaults, not matched settings). BoT-SORT raises
HOTA and IDF1 with every detector but not MOTA, because filling gaps also extends false tracks (most with
OWLv2); with a noisy detector raise `--box_threshold`.

Camera-motion compensation and interpolation give most of the gain; the
full per-part ablation, the development-set decisions and the end-to-end
detector comparison are in
[docs/video-plan/reports/S3-botsort.md](docs/video-plan/reports/S3-botsort.md).
On the two cat videos used earlier (no labels, so this is an observation, not a
measurement), the old setup (trained cat detector + ByteTrack) split the one cat
into 3 IDs in each video; `--detector auto` (D-FINE) + `botsort` tracks it as
one ID on every frame of both.

**Limits.** MOT17 is pedestrians filmed by street cameras; other objects and
footage can behave differently. Two lookalike objects that cross while both are
hidden can still swap IDs, and an object gone for longer than
`--link_max_gap_s` comes back with a new ID. In crowds the joining step
deliberately does nothing (it cannot tell who is who), so counts in crowds are
upper bounds. Check `overlay.mp4` before you trust a count.

## Segment objects in a video (SAM 2.1)

```bash
# mark the object on frame 0 with a box (video pixels), or with points: x y 1 on it, x y 0 not on it
python segment.py --video dog.mp4 --box 120 80 260 220 --out runs/segment --save_video
python segment.py --video dog.mp4 --point 190 150 1 --point 40 40 0 --prompt_frame 30 --out runs/segment
# or with words: a detector finds the objects on the prompt frame, each box becomes one object
python segment.py --video park.mp4 --prompt dog --prompt ball --out runs/segment --every_n_frames 2
```

`segment.py` follows the objects you mark on one frame (`--prompt_frame`) forward to the end of the video
(or `--max_frames`) with SAM 2.1 (`facebook/sam2.1-hiera-small`, Apache-2.0, about 0.18 GB) through the
`transformers` streaming video session: frames are read one at a time and the session's per-frame memory
is pruned. The aim is memory that stays flat on long videos: CPU tests with a tiny random SAM 2 show the
pruned session state staying the same size and the masks unchanged, and the GPU check on the real model
(`scripts/smoke_segment.py`, synthetic clip) gave IoU 1.000 with peak GPU memory flat at 386 MB from frame 30 to frame 150. Points and a box together form one object; words go
through the same detectors as `track.py` (`--detector`, thresholds), overlapping boxes are merged
(`--nms_iou`) and at most `--max_objects` become objects.

Output in `<out>/<video stem>/`: `masks.npz` (run-length-encoded masks per object and frame, at the video's
resolution), `mask_stats.csv` (frame, time, object, area, present), `summary.json` (per object: frames
present, first and last seen, mean area; the most objects visible at once) and `segment_args.json` (the
settings, the `transformers` version, the model snapshot the hub cache's refs/main (or the local folder's
download record) named at run time, and the commit on the loaded model's config when transformers records
one), plus `overlay.mp4` with `--save_video`. When words find nothing, SAM 2 is not loaded and the summary
says "not run (no objects found)". Frame times are the decoder's own, so variable-frame-rate video keeps its
real times.

**Limits.** Objects come only from the prompt frame: SAM 2 does not find new objects later, an object can
drift to a look-alike without notice, and masks can overlap. The count over time is the number of marked
objects visible on a frame, not a count of objects in the scene. A frames step above 1 can lose an object
that moves fast. `scripts/smoke_segment.py` checks the real model on the GPU (mask IoU with the prompt box,
flat GPU memory between frames 30 and 150, the records).

## Ask a question about a video (Qwen3.5)

```bash
python ask.py --video kitchen.mp4 --question "What is the person cooking?" --out runs/ask
python ask.py --video match.mp4 --question "Which team scores?" --start_s 60 --end_s 90 --num_frames 24 --out runs/ask
```

`ask.py` shows a local vision-language model (Qwen3.5, Apache-2.0) `--num_frames` frames (default 16) and
answers in words. **The answer is model output, not a measured result**: it can be wrong or invented, so the
frames the model saw are saved with it. Frames are taken as pairs (the model fuses two frames into one
temporal patch) at the midpoints of equal segments of the video or the `--start_s`/`--end_s` window, about
`--pair_gap_s` apart; the processor is given their absolute frame indices and writes each pair's time into
the prompt itself, so nothing is resampled. Decoding is greedy with thinking off; an answer cut off at
`--max_new_tokens` is reported as "no final answer".

The model is `Qwen3.5-2B` on a GPU and `Qwen3.5-0.8B` on the CPU (2B on the CPU needs
`--allow_large_on_cpu`). A complete local folder under `DEEPTUNE_LOCAL_MODELS` (default
`~/.deeptune/models`) is used when present, else the model downloads from Hugging Face (about
4.6 GB / 1.8 GB). Weights load straight onto the device (`device_map`). On the CPU, available system RAM is
checked against the float32 weights first. Before loading on a GPU, free GPU memory is checked and the process
is capped to it; if the 2B
model does not fit or runs out of memory, the 0.8B model answers and the result says so. A peak above
`--max_gpu_gb` (default 5.5) is a warning; the answer is kept.

Output in `<out>/<video stem>/`: `answer.json` (`"kind": "model_output"`, the label, question, answer, model,
licence, the frames with their decoded times and the times the model was told, sampling density, the video
grid and token counts (tokens per frame pair asked for and actually used), peak GPU memory, fallback, warnings), `frames/NN_tSSSS.SSs.jpg` and
`frames/contact_sheet.jpg` (the evidence), and `ask_args.json`. For "how many" questions use `track.py`,
which counts with a detector and a tracker; `ask.py` adds that pointer to such answers. A gap between the
decoded frame times and index / fps (variable-frame-rate phone video) is reported. `scripts/smoke_ask.py`
checks the real model (the prompt's timestamps, an answer that ended on end-of-sequence, a known answer on a
synthetic clip, the records).

## Search your videos by text or by example (SigLIP)

```bash
python search_videos.py --index runs/my-index --add D:/videos --recursive          # build or update the index
python search_videos.py --index runs/my-index --text "a dog catching a frisbee" --out runs/search
python search_videos.py --index runs/my-index --image example.jpg --out runs/search
python search_videos.py --index runs/my-index --video other.mp4 --at_sec 12.5 --out runs/search
python search_videos.py --index runs/my-index --classes "cooking,cycling,swimming" --out runs/labels  # zero-shot
```

No training. The index holds SigLIP image embeddings (`google/siglip-so400m-patch14-384`, Apache-2.0) of one
frame per second (`--sample_fps`) of every video. Rebuilding embeds only new or changed files (size and
modification time) and drops deleted ones; a file that cannot be read is recorded and the rest go on. Frames
are prepared as DeepTune's SigLIP frame backbone prepares them, and the embedding is SigLIP's pooled image
embedding (the one its text tower is trained against). A DeepTune feature cache cannot be imported: it stores the
mean of the patch tokens, a different vector of the same size.

A text query is embedded with SigLIP's text tower (padded to its 64 tokens) and compared with every indexed
frame; an example image or a frame of another video is embedded with the image tower. Samples are smoothed
(`--smooth`, a running median) and grouped into moments (start, end, best frame; hits closer than
`--max_gap_sec` join). The cut is relative to the query over the whole index: a sample counts when it is at least
`median + strictness x (best - median)` (`--strictness`, default 0.5), so the closest frames are listed even
when nothing really matches. Because the median is over the whole index, adding unrelated videos can change
the moments listed for one video. `score` is the cosine similarity. For text, `match_prob` is SigLIP's sigmoid
applied to the smoothed similarity at the best frame: an approximate, absolute sense of how well the frame fits
the description (not a calibrated probability). Zero-shot labels compare each video's mean frame embedding with
prompts made from the class names (`ApplyEyeMakeup` -> "apply eye makeup", averaged over `--templates`);
`share` compares the given classes with each other (it sums to 1, so it is high even when no class fits);
`match_prob` is SigLIP's sigmoid for the best class on the video's mean embedding, also approximate (averaging
frames raises the cosine).

Output in `--out`: `search_results.csv` / `.json` (`"kind": "model_output"`, the query, the model and its
revision, each moment) and `thumbnails/`, or `labels.csv` / `.json`; and `search_args.json`. The weights load
from a local folder or the Hugging Face cache and are not downloaded without `--allow_download` (about 3.5 GB).
The app's **Search Videos** page drives all of it.

## Export events from many videos at once

```bash
# a trained model over a whole folder, then every event as a row and an MP4
python infer.py --modality video --checkpoint runs/model/model_weights.pth --df D:/videos --timeline --out runs/tl
python export_events.py --source runs/tl --out runs/events --skip_labels Background --min_score 0.6 --clips --pad_sec 1
```

`export_events.py` reads a timeline run, a search result (`search_videos.py`) or a label project (the app's
**Label Videos** page, confirmed segments only) and writes:

- `events.csv`: event, label, video, start, end, length, score, and the clip with its actual start, end and frames;
- `summary_by_label.csv`: events, total and mean seconds, videos, mean score;
- `summary_by_video.csv`: seconds and share of each label for **every** video of the source, also those with no
  exported events. Shares add up to at most 1. For a label project a `labelled` column marks videos with no
  confirmed segment yet;
- `export.json`: `"kind": "model_output"` for timeline and search events, plus `videos_analysed`, warnings and the
  label-to-folder map.

`--clips` cuts one MP4 per event (MPEG-4 Part 2, no sound, `--pad_sec`, `--max_side`, at most `--max_clips`).
Seconds become frames by presentation time, as the timeline's windows do, and every frame keeps its timestamp,
so variable-frame-rate videos are cut and played right. A clip that cannot be cut is listed with its reason.
Filters: `--labels`, `--skip_labels`, `--min_score`, `--min_duration_sec`. A label that is not in the source, or
filters that leave nothing, are warned about. A folder that already holds an export is refused unless
`--overwrite` is given, because event numbers change with the filters and old clips would point at the wrong
events. A search keeps only its top moments, so its totals are not how much of the folder shows the query. The app's Evaluate & Benchmarks page has it as **Export events**.

## Chapters: where a video's scene changes

```bash
python chapters.py --video holiday.mp4 --out runs/chapters
python chapters.py --video holiday.mp4 --out runs/chapters --timeline runs/tl   # name chapters by a timeline run
```

Frames are compared at `--sample_fps` (default 2) by colour histogram (HSV, Bhattacharyya distance). A change above
the threshold is a cut, placed on the exact frame. The automatic threshold is fitted to the change within scenes
(the median plus 6 x the robust spread of the quieter half of the changes, so many cuts do not raise it), and never
below 0.3; `--threshold` sets it. Changes just under it are reported as near misses. Cuts closer than
`--min_chapter_sec` (default 2) to a stronger one are dropped. Writes `chapters.csv`, `chapters.json`, a thumbnail per
chapter, `summary_sheet.png` and `distances.csv` (every sampled change, to choose a threshold). The cuts are measured,
not a model's output, and tested on synthetic videos only. They find cuts between shots whose colours differ. Likely
misses: shots of similar colours (slide changes on one background, black-and-white footage, another angle of the
same set) and slow fades. A big change inside one scene (a flash) can count as a cut. With `--timeline`, each chapter gets the
class the model predicted for most of it (model output). In the app: the **Chapters** card on Analyse Video, whose
**Go** buttons play the video from each chapter.

## Explain a prediction: where and when the model looked

```bash
python infer.py --modality video --checkpoint runs/model/model_weights.pth --data clip.mp4 --out runs/why --explain --explain_sanity
```

For the first `--explain_max` videos (default 3), `<out>/explanations/<n>_<name>/` gets:

- `saliency_sheet.png` and `overlay.mp4`: a heatmap over each frame the model was given (the clip as the run's own
  pipeline made it), for the **predicted** class. This is **Grad-CAM** on the output of the model's last spatial block,
  found by a dry run (`layer4` of a ResNet or r3d_18, `features` of EfficientNet/ConvNeXt/DenseNet; never a LoRA
  adapter or an attention-pooling convolution). Every backbone call is mapped to the frames it saw: one map per frame
  for frame pooling, TSM, CNN+RNN and the temporal transformer, only the first and last frames for late fusion, only
  the middle frame for single frame, and one map for the clip for early fusion. A 3D block's map has few time steps,
  so for "when" read the curve below. Transformers (ViT, Swin, MViT, V-JEPA 2, VideoMAE, also frozen) and two-stream
  models get **gradient x input** instead. A Grad-CAM map that is blank for the class falls back to it too.
  `explanation.json` says which method was used, and whether this one clip alone gives the predicted class (a
  prediction can average several clips and crops).
- `temporal_importance.png`: how much the class's log-odds drop when each frame is replaced by a mean-colour frame
  (temporal occlusion, `--explain_window` frames at a time). Log-odds are used because a probability stuck at 1.0
  would hide which frames matter. When no frame moves the answer, it says so instead of naming one.
- With `--explain_sanity`: the randomised-weights check (Adebayo et al., 2018). The same method on three copies of
  the model with every weight re-drawn must give different maps. It fails when any |Spearman rank correlation| is 0.5
  or more (a rule of thumb; the paper sets no cut-off), and is inconclusive when a map is blank. A failed check means
  the heatmap shows the picture, not what the model learned.

`predictions.csv` gets an `explanation` column pointing to the folder. These maps show what the output depends on,
not that it is right. One clip per video is explained, without `--test_crops` / `--test_clips`, so its probability
can differ a little from an averaged prediction. A video
that cannot be explained is skipped with a warning; the predictions are always written. In the app: the Test page's **Explain** section, or the
**Also show where and when the model looked** box on Analyse Video, which shows the heatmaps and the curve and plays
the heatmap video.

### Background reliance: is the model looking at the subject or the scene?

```bash
python segment.py --video clip.mp4 --prompt person --out runs/seg          # SAM 2.1 masks of the subject
python infer.py --modality video --checkpoint runs/model/model_weights.pth --data clip.mp4 --out runs/why \
    --explain --explain_sanity --explain_masks runs/seg
```

`--explain_masks` takes a Segment output folder (`<folder>/<video name>/masks.npz`, from `segment.py` or Analyse
Video > Segment) or a CSV with `video,masks` columns. Every segmented object counts as subject (with the prompt
"person", spectators too), except specks smaller than 16 pixels. The masks go through the clip's own frame sampling,
resize, crop and normalisation, so they line up with the heatmap for every clip pipeline (tested: preset and hub
crops, frame cache, start/end rows, dense sampling, two-stream). Clips stored as bytes in a parquet have no file name
to match, so they get no masks. Only frames that have a mask and that the model looked at count (a single-frame
model sees one frame).

For each explained clip, `explanation.json` gets `background_reliance` with:

- **ratio**: share of the heatmap on the subject / share of the frame the subject covers. 1.0 = a uniform heatmap;
  above 1 = concentrated on the subject. Its ceiling is 1 / subject area, so small subjects give large values.
- **normalised_share**: (share - area) / (1 - area). 0 = uniform, 1 = all on the subject; comparable across sizes.
- `saliency_outside_mask` (1 - share). With a coarse heatmap and a small subject this stays high even when the
  heatmap is centred on the subject, so do not read it as a "background reliance" percentage.
- Baselines on the same clip and mask: `centre_prior_ratio` (a class-agnostic centred Gaussian; subjects are often
  in the middle of the frame), `other_mask_ratio` (this heatmap against another video's mask) and, with
  `--explain_sanity`, `random_weights_ratio` (the sanity check's three randomly re-initialised models, same layer).

Over all explained clips, `explanations/background_reliance.csv` and `.json` give the geometric mean and median of
the ratio, and paired comparisons with each baseline on the same clips (how many times larger, and on what share of
clips). Intervals resample whole videos, and none is given below 10 videos (a bootstrap over 3 videos covers far less
than 95 %). A clip without masks is listed with the reason, not guessed.

Over time: `infer.py --timeline --ground_truth gt.csv` adds `temporal_concentration` to `timeline_metrics.json`: for
each true class, the share of its window probability (weighted by the time each window owns) inside its true
segments, against the share of the video those segments cover (1.0 = flat; higher = concentrated on the action).
Windows skipped as static are left out of both shares.

In the app: **Subject masks (background reliance)** in the Test page's Explain section; the Test page shows the
ratio, its interval (or why there is none) and the centre-prior comparison, Analyse Video shows the explained clip's
score with its baselines, and timeline results show the temporal score. `scripts/background_reliance_study.py` runs
the study on a trained run (synthetic untrimmed task with true blob masks, or real clips with Segment masks) and
records the commit and arguments in `study.json`.

These scores say where the explanation puts its weight, not whether the model is right. A high ratio on its own does
not show the model ignores the scene, and a low one does not prove it uses it (the heatmap can be coarse: an r3d_18
Grad-CAM map is a 7x7 grid with few time steps). SAM masks can miss or add pixels.

## Label your own videos (desktop app)

The app's **Label Videos** page turns your videos into training data: mark time ranges with labels while
watching, or import a model's timeline segments or a search's moments as proposals and accept, correct or
delete each one. The project is a JSON file (`analysis/labelling.py`, usable from Python too). Export writes a
training list with segment-level labels (`python deeptune.py --modality video --df training_list.csv --raw-data
--model_version ...`) and ground truth for `evaluators/video/localization_report.py` and `infer.py --timeline
--ground_truth`. Only segments you confirmed are exported. Each video is its own split group unless you give
videos of one recording session the same group, so clips of one video or session never land in two splits.
Mark some videos **held out**: they go to the ground truth only, never to the training list, so a timeline is
scored on videos the model never saw (without held-out videos the export warns that the score would be
inflated). The ground truth also lists each video's path, so `infer.py --timeline --ground_truth` matches the
videos by path whatever their order or names.

Mark a video **fully labelled** when every action in it is marked: its gaps (0.5 s or longer) are then exported to
the training list under the background label set at Export (default `Background`; blank for none). Background is
never written to the ground truth. **Cut into clips of** a window length (e.g. the timeline's `--window_sec`) splits
long segments into clips of exactly that length, so training matches what the timeline scores. Each export also
writes `training_list.export.json`: rows and seconds per label, how many exported segments were accepted model
proposals, the background gaps, and the settings. Segment ends may pass the container's length by one frame. The
project file records the folder it was saved in, so a copied or moved project folder still finds its videos;
opening a project lists what does not fit (a missing video, overlapping segments) instead of refusing it.

## Action localisation from video-level labels (CtxPL)

`--task localization` trains a network that finds **where** each action happens in a long video while being told
only **which** actions the video contains: weakly-supervised temporal action localisation. It is a DeepTune port of
CtxPL (Hussain & Gondra, CRV 2026, MIT), which builds on DELU (ECCV 2022) and CO2-Net (ACM MM 2021). It works on
cached rgb + motion snippet features, so extract them first:

```bash
python extract_features.py --data videos.csv --out features/ --streams rgb motion --snippet_frames 16 --snippet_stride 8
python deeptune.py --modality video --task localization --df videos.csv --features features/ \
    --loc_ground_truth gt_segments.csv --out runs/
python infer.py --modality video --localize --checkpoint runs/.../trainval_output_*/ctxpl_checkpoint.pt \
    --data new_videos/ --out located/ [--ground_truth gt.csv]
```

- **Data.** `--df` is a manifest with `videos` or `video_id`, `labels` (class names joined by `;`; empty for a
  video with no action) and `split` (`train`, `val`, `test`); `group` keeps related videos in one split. Without a
  `val` split, `--loc_val_fraction` (default 0.1) of the training groups is held out to pick the best iteration.
  `--loc_ground_truth` (`video-id,t-start,t-end,label`, seconds) only scores the val and test videos; training
  never reads it. Times come from each video's feature sidecar (fps, stride), never from constants.
- **Method.** Cross-modal attention between the two streams, a class activation sequence with a background class,
  multiple-instance, evidential, uncertainty-guided, co-activity, mutual, norm and guide losses, and per-class
  **context prototypes** of confident videos (`--ctx_a`/`--ctx_b` weigh the action snippets against the
  background context; `--uncertainty_threshold`, `--prototype_momentum`, `--max_prototypes_per_class`).
  `--hncp` adds hard-negative context prototypes from uncertain videos with an attraction-repulsion loss;
  `--no_context_protos` is the ablation without context. Defaults are the paper's (20000 iterations,
  learning rate 5e-5 and batch 10 unless `--learning_rate`/`--batch_size` are given).
- **Outputs.** `trainval_output_*/ctxpl_checkpoint.pt` (weights that load into the public CtxPL network, plus the
  prototypes and classes), `training_log.csv`, and for the test videos the same files as the timeline above
  (`segments.csv`, `timeline/<video>/timeline.csv` with the class activation, attention and uncertainty per
  snippet, `segments.json`), plus `localization_metrics.json`: detection mAP at tIoU 0.1 to 0.9 and boundary
  error in seconds, the same mAP in the units of the public evaluation, and video classification mAP.
  `infer.py --localize` extracts the new videos' features with the settings the run recorded
  (`--localize_features` reuses a folder) and writes the same files.
- **THUMOS'14.** `--feature_format co2net --df Thumos14reduced-Annotations --features
  Thumos14reduced-I3D-JOINTFeatures.npy` reads the CO2-Net release. With the released checkpoint
  (`--pretrained_ckpt best_CTXPL.pkl --max_iter 0`) the port scores 47.61 average mAP at tIoU 0.1-0.7 on the
  212 test videos on the CPU, the public code's own result to within 0.01 point.

`scripts/ctxpl_synthetic.py` runs it on the Phase 2 synthetic untrimmed and scene-bias tasks, with and without
context prototypes. Every difference from the public code is listed with its reason in
[docs/video-plan/ctxpl-port.md](docs/video-plan/ctxpl-port.md); results are in
[docs/video-plan/reports/C2-ctxpl.md](docs/video-plan/reports/C2-ctxpl.md). In the desktop app: **Train → Action
localisation** (every flag) and **Test → Localisation**.

## Documentation

DeepTune is being under active development and mainteneance with a user-friendly comprehensive documentation for easier usage. The documentation can be accessed [here](https://deeptune.readthedocs.io/en/latest/).

Acknowledgements
----------------
This software package was developed as part of work done by Moayadeldin Hussain at Medical Imaging Bioinformatics lab under the supervision of Jacob Levman at St. Francis Xavier Univeristy, Nova Scotia, Canada.

Video tracking (`spatial/track.py`) re-implements ByteTrack (Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022; reference code MIT) and BoT-SORT's camera-motion compensation and fused appearance cost (Aharon, Orfaig and Bobrovsky, "BoT-SORT: Robust Associations Multi-Pedestrian Tracking", arXiv:2206.14651, 2022; reference code MIT); the offline linking follows the tracklet-association idea of StrongSORT's AFLink (Du et al., IEEE TMM 2023) with hand-written gates. Detection uses D-FINE (Peng et al., ICLR 2025), Grounding DINO (Liu et al., ECCV 2024) and OWLv2 (Minderer et al., NeurIPS 2023) through Hugging Face `transformers` (Apache-2.0 checkpoints); appearance features use torchvision's ImageNet ResNet-18 (BSD-3-Clause). MOT17 (Milan et al., 2016) and TrackEval (Luiten et al., MIT) are used for evaluation only.

Segmentation (`spatial/segment.py`) uses SAM 2.1 (Ravi et al., "SAM 2: Segment Anything in Images and Videos", 2024; `facebook/sam2.1-hiera-small`, Apache-2.0) through Hugging Face `transformers`. Ask (`spatial/ask.py`) uses Qwen3.5 (Qwen Team; `Qwen/Qwen3.5-2B` and `Qwen/Qwen3.5-0.8B`, Apache-2.0) through Hugging Face `transformers`.
Action localisation (`localization/`) re-implements CtxPL (Hussain and Gondra, "Context-based Prototype Learning for Weakly-Supervised Temporal Action Localization", CRV 2026; reference code MIT), with the evidential and uncertainty-guided losses of DELU (Chen et al., "Dual-Evidential Learning for Weakly-supervised Temporal Action Localization", ECCV 2022) and the cross-modal attention and losses of CO2-Net (Hong et al., "Cross-modal Consensus Network for Weakly Supervised Temporal Action Localization", ACM MM 2021). The THUMOS'14 I3D features are the CO2-Net release.

## Citation

If you find *DeepTune* useful, please give us a star ⭐ on GitHub for support.

Also if you find this repository helpful, please cite it as follows:

```bibtex
 @software{DeepTune,
 author  = {Moayadeldin Hussain, Ahmed Saad, John Kendall, Youssoff Mahfouz, Yazan Hamad, Xuchen Guo, and Jacob Levman},
 title   = {DeepTune: Cutting-edge Tool automating state-of-the-art deep learning models for cross-modal applications},
 year = {2026},
 url = {https://github.com/moayadeldin/deeptune},
 }
