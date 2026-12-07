# CtxPL port: what DeepTune changed and why

DeepTune's `localization/` package re-implements **CtxPL** (Hussain & Gondra, "Context-based Prototype Learning
for Weakly-Supervised Temporal Action Localization", CRV 2026; `github.com/moayadeldin/CtxPL`, MIT licence; read
at commit `9209139a91cf098e369d5edc3d6e4566ea8f41ee`). CtxPL builds on **DELU** (Chen et al., ECCV 2022: the
evidential and uncertainty-guided losses) and **CO2-Net** (Hong et al., ACM MM 2021: the cross-modal attention,
MIL, co-activity, mutual, norm and guide losses, and the THUMOS'14 I3D features). No file of the public code is
copied; module and parameter names follow its `model.py` so the released `state_dict` loads strictly.

This file lists every place where the port does something other than the public code, with the reason. "Public
code" means the commit above.

## Where things are

| Public code | Port |
|---|---|
| `model.py` `BWA_fusion_dropout_feat_v2`, `CTXPL.__init__`, `forward` | `localization/model.py` `CrossModalAttention`, `CtxPLHead` |
| `model.py` `criterion`, `topkloss`, `edl_loss`, `uct_guide_loss`, `course_function`, `Contrastive`; `edl_loss.py` | `localization/losses.py` |
| `model.py` `_contextual_video_repr`, `_compute_similarity_threshold`, `_update_prototypes`, `prototype_alignment_loss`, `prototype_attraction_repulsion_loss` | `localization/prototypes.py` `PrototypeBank` |
| `wsad_dataset.py` `SampleDataset` (`load_data`, `random_perturb`) | `localization/data.py` |
| `proposal_methods.py` `multiple_threshold_hamnet`, `filter_segments`; `utils/wsad_utils.py` `get_proposal_oic_2`, `soft_nms` | `localization/proposals.py` |
| `main.py`, `train.py`, `test.py` | `localization/train.py`, `localization/run.py` |
| `eval/eval_detection.py` `ANETdetection` | `evaluators/video/localization_report.py` (shared with Part A) |
| `options.py` | `localization/config.py` (`deeptune.py --task localization` flags) |

## Flags renamed (they clash with DeepTune flags)

| Public | Port | Why |
|---|---|---|
| `--k` | `--mil_k` | DeepTune's `--k` is the number of folds. |
| `--interval` | `--eval_interval` | Clearer next to DeepTune's other flags. |
| `--activate_HNCPs` | `--hncp` | Shorter; same meaning. |
| `--lr`, `--batch_size` | DeepTune's `--learning_rate`, `--batch_size` | One flag per idea. When not given on the command line, a localisation run uses the paper's 5e-5 and 10. |
| `--path_dataset`, `--dataset_name` | `--df` (annotations folder) + `--features` (the `.npy`), `--feature_format co2net` | DeepTune reads its own feature cache too (`--feature_format cache`). |

Every other option keeps its name and default (`--max_iter 20000`, `--max_seqlen 320`, `--num_similar 3`,
`--weight_decay 5e-4`, `--dropout_ratio 0.7`, `--rat_atn 9`, `--amplitude 0.7`, `--alpha_edl 1`,
`--alpha_uct_guide 0.4`, `--alpha1..4`, `--gamma_oic 0.2`, seed 3552 unless `--seed`/`--fixed-seed`). The attributes
`CTXPL.__init__` reads with `hasattr` fallbacks became flags with those fallbacks as defaults
(`--uncertainty_threshold 0.7`, `--prototype_momentum 0.9`, `--prototype_loss_weight 1`,
`--max_prototypes_per_class 6`, `--max_hncp_per_class 8`, `--ctx_topk_ratio 0.1`, `--ctx_tau 0.05`, `--ctx_a 0.9`,
`--ctx_b 0.1`). New: `--proposal_class_threshold 0.2` and `--nms_sigma 0.3` (constants in the public code),
`--no_context_protos`, `--use_snippet_uncertainty`, `--prototype_update`, `--loc_val_fraction`, `--feature_fps`,
`--feature_stride_frames`, `--d_rgb`, `--d_motion`, `--loc_ground_truth`.

## Deviations

### Network

1. **Stream widths are parameters.** The public code hard-codes 1024 + 1024 = 2048 (`feat[:, :1024]`,
   `embed_dim = 1024` / `2048`). `CtxPLHead(num_classes, d_rgb, d_motion)` takes them, so DeepTune's own features
   (e.g. r3d_18: 512 + 512) work. With 1024 + 1024 and 20 classes the 29 `state_dict` keys and shapes are exactly
   the released checkpoint's (`tests/test_ctxpl_model.py` holds the table, and loads the real file when present).
2. **No `torch.set_default_tensor_type('torch.cuda.FloatTensor')` and no `.cuda()`** (public `train.py` and
   `Contrastive`). The module runs where it is moved, so CPU tests and CPU inference work.
3. **One `forward`.** The public class defines the same `forward` twice; the second wins. Identical behaviour.
4. **`feat_encoder` is kept but unused**, as in the public code, only so checkpoints load strictly.
5. **Prototypes live in `PrototypeBank`, saved in the checkpoint.** The public code keeps them in plain dicts
   that `state_dict()` never sees, so its checkpoints carry no prototypes. DeepTune's `ctxpl_checkpoint.pt`
   holds `model_state_dict` (loads strictly into the public `CTXPL`) and `prototypes`. A bare public
   `state_dict` (like `best_CTXPL.pkl`) still loads (`--pretrained_ckpt`). The unused `prototype_counts` buffer
   is kept, never updated, as in the public code.

### Losses

6. **Uncertainty-guided loss uses the batch's real size.** The public `uct_guide_loss` gathers from
   `curve.repeat(10, 1)`, which only works for batches of exactly 10. The port expands the curve to the batch.
7. **The curve is reordered exactly as the public code does** (`gather(curve, 1, argsort(uncertainty))`). This
   is probably an inverse-permutation slip inherited from DELU: position `t` gets `curve[order[t]]`, not the curve
   value of its own uncertainty rank. Kept faithful (no flag), because the released checkpoint was trained with
   it; `tests/test_ctxpl_losses.py` checks the faithful formula.
8. **Co-activity pairs come from the sampler.** The public `Contrastive` assumes the first six videos of every
   batch are three same-class pairs (`range(0, 3 * 2, 2)`), so `--num_similar` other than 3 breaks it silently.
   `PairBatchSampler` returns the pairs it drew and the loss uses those. It also draws classes only among those
   with two or more training videos (the public sampler would fail on a class with one).
9. **Videos without a label give 0 evidential loss.** The public `EvidenceLoss.edl_loss` divides by
   `sum(y / alpha) = 0` for them (NaN). THUMOS'14 has no such training video, so results there are unchanged.
10. **`co_activity_loss` returns 0 when no pair shares a class** (the public code divides by zero).

### Prototypes

11. **Snippet uncertainty in the context mask (`--use_snippet_uncertainty`, default on).** The public
    `_contextual_video_repr` reads `self.use_snip_unc`, which nothing defines, so training crashes with an
    `AttributeError` at the first context vector. The paper describes `m_ctx = (1 - m_fg)(1 - p_norm)(1 - u_t)`,
    so "on" is the default; "off" drops the `(1 - u_t)` factor.
12. **Update rule (`--prototype_update`, default `reference`).** The public code *adds* context vectors, but
    matches, momentum-updates and replaces with the plain mean feature. `reference` reproduces that; `context`
    uses the context vector for all of them (and for the similarity threshold). Offered because the paper's text
    reads as the latter; the default stays faithful.
13. **Known scale issue, kept.** The context vector is `mean_t(W_t x_t)` with `W` normalised to sum 1, so it is
    about `1/T` of a mean feature, while matching and momentum use plain means. Prototypes therefore start far
    from the vectors they are compared with. Kept faithful (no flag; `test_context_vector_is_mean_of_weighted_features_with_the_one_over_t_scale`
    documents it); `--prototype_update context` avoids the mismatch.
14. **`--no_context_protos`** (ablation, new): prototypes from plain mean features, as before CtxPL's context step.
15. **HNCP replacement, kept.** When a class's HNCP set is full, the public code replaces its *least* uncertain
    entry, and only with a video *less* uncertain than that. Odd for "hard negatives", but faithful.
16. **`--max_hncp_per_class` is honoured.** The public line reads `max_prototypes_per_class` whenever the
    `max_background_prototypes_per_class` attribute exists, i.e. its own option could never take effect; the
    default (8) is the same.

### Data, training and selection

17. **Validation, not test, picks the checkpoint.** The public `main.py` evaluates on the **test** split every
    `--interval` iterations and keeps the best test mAP. The port carves a validation split from the training
    videos by group (`--loc_val_fraction 0.1`, unless the manifest has `val`), selects on its average mAP
    0.1-0.7, and touches the test videos once at the end. Without a validation split with segments the last
    iteration is kept.
18. **An evaluation also runs at the last iteration** (the public loop only evaluates at multiples of
    `--interval`), so a run shorter than one interval still selects.
19. **Feature sources.** Besides the CO2-Net release, the Phase 1 cache is read (`extract_features.py --streams
    rgb motion`). Snippet-to-seconds conversion comes from each video's sidecar (fps, stride, start frame); the
    public `25 / 16` is used only for the CO2-Net release, and even there it comes from `--feature_fps` /
    `--feature_stride_frames`.
20. **`random_perturb` uses a seeded `numpy.random.Generator`** instead of the global `np.random`; same rule.

### Proposals and evaluation

21. **A run consisting of snippet 0 alone is kept.** The public `get_proposal_oic_2` tests `positions.any()`,
    which is False for `[0]`, so such a run is dropped. It is one snippet long, so the later
    `t-end - t-start > 1` filter drops it anyway; no result changes.
22. **`Ambiguous_test.txt` is parsed by fields, not by single spaces.** Same segments: the release has two spaces
    after the name and the public code reads fields 2 and 3 of `split(' ')`; the port takes the last two fields.
    The overlap test is the public one (snippet ranges `round(t * 25 / 16)`, any shared snippet).
23. **Two units of mAP.** The public evaluation compares proposals in snippet indices with ground truth rounded to
    `round(t * 25 / 16)`. The port reports detection mAP **in seconds** (proposals converted with the clock;
    `localization_metrics.json` → `detection_map`), plus the same mAP in the public units
    (`reference_units_detection_map`) for comparison with published numbers. Part A's timeline is scored in seconds
    too, so A and B are comparable.
24. **Undefined `logger` and leftover `pdb` imports** in the public proposal/evaluation code are not reproduced.
25. **`timeline.csv` / `segments.json` per video and `segments.csv`**, the same files as Part A's timeline, are
    written for the test videos and by `infer.py --localize`.

## Reproduction check (released checkpoint, CPU)

`deeptune.py --modality video --task localization --feature_format co2net --df <Thumos14reduced-Annotations>
--features <Thumos14reduced-I3D-JOINTFeatures.npy> --pretrained_ckpt best_CTXPL.pkl --max_iter 0` on the 212 test
videos, CPU, 93 s, against the public code run with the same checkpoint on the GPU
(`<data>\results\thumos14-ctxpl-reference01\result.json`):

| tIoU | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | avg 0.1-0.7 |
|---|---|---|---|---|---|---|---|---|---|---|
| public code (GPU) | 72.746 | 67.520 | 58.073 | 49.254 | 41.399 | 28.893 | 15.402 | 7.830 | 2.119 | 47.612 |
| port, public units (CPU) | 72.744 | 67.519 | 58.073 | 49.260 | 41.406 | 28.897 | 15.402 | 7.830 | 2.119 | 47.614 |
| port, seconds | 72.79 | 66.70 | 57.82 | 47.92 | 37.65 | 26.36 | 14.41 | 6.01 | 0.89 | 46.24 |

The largest difference in the public units is 0.007 points (CPU vs GPU arithmetic). Scoring in seconds instead of
the rounded snippet grid costs 1.4 points on average, most at high tIoU, where a 0.64 s snippet is a large share of
a short action.
