# UCF101 accuracy: the scripts behind the numbers

## Final result: V-JEPA 2 + LoRA, all three official splits

| Split | Test accuracy | Group-bootstrap 95 % CI (707 groups) |
|---|---|---|
| 1 | 97.94 % (3,705 / 3,783) | 97.1-98.7 (10,000 draws) |
| 2 | 96.92 % (3,619 / 3,734) | 95.8-97.9 (2,000 draws) |
| 3 | 97.35 % (3,598 / 3,696) | 96.3-98.3 (2,000 draws) |
| **Mean** | **97.4 % (SD 0.5)** | |

V-JEPA 2 ViT-L with LoRA rank 16 (2.66 M trainable parameters, 0.87 %), 16 frames, 5 epochs, bf16, seed 0. The best
epoch is chosen on a validation set of whole actor groups drawn from the official train list, and the official test
list is scored once. One seed per split. Overlap between UCF101 and V-JEPA 2's pretraining data was not checked.
For comparison, the frozen-feature ensemble below reaches 92.8 % on the same splits.

To rerun it (Windows, from the repository root, CUDA GPU):

1. Download UCF101 and its official train/test lists from the UCF CRCV website, then build the manifests:
   `python docs/video-plan/experiments/ucf101-data/make_ucf101_manifests.py --videos UCF-101 --lists ucfTrainTestlist --destination manifests/ucf101`.
   `protocol.json` records the SHA-256 of every list file.
2. Train and test one split (about 5 h each on an 8 GB laptop GPU):
   `.\docs\video-plan\experiments\ucf101-accuracy\run-lora.ps1 -Split 1 -Manifests manifests\ucf101 -Out runs`.
   Accuracy and, for new runs, the interval are in the run's `eval_output_*` folder (`full_metrics.json`, `metric_intervals.csv`).
3. Interval from a run's predictions:
   `python docs/video-plan/experiments/ucf101-accuracy/lora_group_ci.py runs\...\eval_output_... manifests\ucf101\split1\test.parquet`.
   On the recorded runs it gives the numbers in the table, and with `--n_boot 2000` it matches splits 2 and 3's own
   `metric_intervals.csv` exactly.

The recorded split 1 and split 2 runs were each resumed once with `-Resume <last_checkpoint.pt>` and the same settings:
split 1 after the decoder fix for a corrupt UCF101 frame (`bdb708d`), split 2 after a laptop restart in epoch 5.

## Earlier: frozen features and linear heads (2026-11-05)

Run once, from the `video/embed-layers` worktree, with the data folder in `DEEPTUNE_DATA` (written `<data>` below; default `data/` in the repository).
They are kept as the record behind the 92.3 % (split 1) and 92.8 % (3-split mean) results, not as app entry points.

| Script | What it did |
|---|---|
| `run-extract.ps1`, `siglip-after-vjepa.ps1` | `extract_features.py --precision bf16` over all 13,320 videos (V-JEPA 2 ViT-L, then SigLIP) |
| `run-probes.ps1` | four heads (V-JEPA 2 / SigLIP x linear / attentive) on the grouper study's seed-0 grouped split of split 1 |
| `make_splits_23.py`, `run-splits23.ps1` | the same grouped recipe and linear heads on splits 2 and 3 |
| `score_accuracy.py` | selection on validation only, then the winner's test metrics; McNemar and the matched baseline added 2026-11-13 (review V-066) |
| `paired_group_bootstrap.py` | group-level paired bootstrap of the ensemble's gain over each single head (review V-069) |
| `smoke-lora.ps1`, `pipeline-finetune.ps1` | first V-JEPA 2 LoRA smoke test and fine-tune attempt (stopped at 37 % of epoch 1; the final runs above use `run-lora.ps1`) |

Results: `<data>\results\ucf101-accuracy01`, `ucf101-accuracy-split2`, `ucf101-accuracy-split3`
(`final_report.json`; the pre-McNemar versions are kept as `final_report.before-mcnemar.json`, identical otherwise).
