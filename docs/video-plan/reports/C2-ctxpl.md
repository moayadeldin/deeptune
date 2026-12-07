# C2 - Phase 4 Part B: the CtxPL port

Branch `video/C2-ctxpl` (from `video-analysis` @ c5bff65), worktree `wt/C2`. CPU only: every command ran
with `CUDA_VISIBLE_DEVICES=-1`. No downloads, no installs, and nothing outside the worktree was edited. The
released checkpoint was read from `<data>\downloads\best_CTXPL.pkl` and was not copied.

CtxPL: Hussain & Gondra, CRV 2026, MIT; it builds on DELU (ECCV 2022) and CO2-Net (ACM MM 2021). The method is
re-implemented, not vendored. Every deviation from the public code, with its reason, is in
[../ctxpl-port.md](../ctxpl-port.md).

## What was built

| Spec item | Where |
|---|---|
| Snippet-feature dataset over the Phase 1 cache; CO2-Net `.npy` loader; D_rgb / D_motion configurable; same-class pairs from the sampler | `localization/data.py` (`load_cache_videos`, `load_co2net_videos`, `PairBatchSampler`, `SnippetClock`) |
| `CtxPLHead` with the public module names and shapes; prototypes saved and loaded explicitly | `localization/model.py`, `localization/prototypes.py` (`PrototypeBank.state_dict`), `localization/train.py` (`save_checkpoint`) |
| Every loss, each with a hand-worked or independent-numpy test | `localization/losses.py`, `localization/prototypes.py`; `tests/test_ctxpl_losses.py`, `tests/test_ctxpl_prototypes.py` |
| Proposals: multi-threshold, outer-inner contrast + gamma x video score, per-class Gaussian soft-NMS; snippets to seconds from the sidecar; Part A's `segments.json` / `timeline.csv`; scored by `localization_report.py` | `localization/proposals.py`, `localization/run.py` |
| `deeptune.py --modality video --task localization`, `infer.py --localize`; flags in `cli.py` with help text and the paper's defaults, recorded by `save_args` | `localization/config.py`, `cli.py`, `deeptune.py`, `infer.py` |
| Ablation flags `--no_context_protos`, `--hncp`, `--ctx_a/--ctx_b`, `--uncertainty_threshold`, `--use_snippet_uncertainty` (default on), `--prototype_update reference/context` | `localization/config.py` |
| GUI: a control for every new flag, the GUI process imports no torch, coverage test extended | `desktop/cli_options.py` (generated from `localization/config.py`), `desktop/config.py`, `desktop/app.py`, `tests/test_gui_coverage.py`, `tests/test_ctxpl_gui.py` |
| Deviations document; README; desktop README | `docs/video-plan/ctxpl-port.md`, `README.md`, `desktop/README.md` |
| Synthetic experiments | `scripts/ctxpl_synthetic.py` |

## Tests (all CPU, tiny data)

| File | What it checks |
|---|---|
| `test_ctxpl_losses.py` | exp evidence; `_multiply` with the class minimum; MIL top-k with and without background (numpy and by hand); EDL with exp evidence (by hand for one and two labels, 0 for no label), with KL against the closed form (scipy), the exp annealing coefficient (0.01, 0.1, 1); snippet and video uncertainty; the course curve by hand; the uncertainty-guided loss against numpy for batch sizes 1, 3 and 12 (the public code only runs with 10); co-activity with sampler pairs that are not the first six videos; mutual (value and detached gradient), norm, guide; the weighting of the public `criterion`; video scores. |
| `test_ctxpl_model.py` | The released `state_dict` key-to-shape table (29 keys, citing `model.py` lines), built on the meta device; strict round trip; the forward pass against the public forward written out with functional ops; **the real `best_CTXPL.pkl` loaded strictly on CPU** (`map_location='cpu'`, `weights_only=True`), skipped with a reason when the file is absent. |
| `test_ctxpl_prototypes.py` | Soft top-k mask, `W_t = a m_fg + b m_ctx`, the `1/T` scale of the context vector, the snippet-uncertainty switch, first prototype (context vector or mean), momentum update of the nearest, addition when far, replacement of the most uncertain only by a less uncertain video, `--prototype_update context`, HNCP routing and full-HNCP replacement, alignment loss by hand (confident videos only, gradient), attraction-repulsion at temperature 0.3 by hand, bank save/load. |
| `test_ctxpl_data.py` | Clock from the sidecar (not 25/16), recorded start times, refusals; cache loader (labels joined by `;`, empty labels, splits, segments, every refusal); CO2-Net loader (with the release's two-space `Ambiguous_test.txt`); validation carving by group; `random_perturb` bounds and fixed cases; the pair sampler. |
| `test_ctxpl_proposals.py` | Thresholds; runs; outer-inner contrast by hand; soft-NMS by hand; video scores; a full multi-threshold case; the snippet-0 run; seconds and ambiguous filtering (snippet units, Python rounding); Part A's file columns. |
| `test_ctxpl_cli.py` | `deeptune.py --task localization` end to end (recorded flags, checkpoint with prototypes, paper learning rate, splits, log, metrics, Part A files); `--pretrained_ckpt` with `--max_iter 0`; flag refusals; `infer.py --localize` extracting with the recorded settings and reusing a feature folder; refusals; the synthetic script at toy size. |
| `test_ctxpl_gui.py` | Every flag has a control with the CLI default; no torch in the GUI process; Train and Test page checks; results reader. |
| `test_ctxpl_oracle.py` | The Phase 2 oracle (below), and a `seed_study` five-seed version. |

Pytest summary lines (targeted files, one process at a time; the coordinator runs the full suite):

- `test_ctxpl_losses.py test_ctxpl_model.py test_ctxpl_prototypes.py test_ctxpl_data.py test_ctxpl_proposals.py
  test_ctxpl_cli.py test_ctxpl_gui.py test_ctxpl_oracle.py test_gui_coverage.py -m "not seed_study"`:
  **106 passed, 1 deselected in 76.75s** (the real-checkpoint test ran, nothing skipped).
- `test_ctxpl_oracle.py -m "seed_study or not seed_study"`: **2 passed in 143.60s**.
- Earlier in the session, after the GUI wiring: `test_gui_coverage.py test_gui_pages.py test_desktop_timeline.py
  test_desktop_ui.py`: **150 passed in 38.58s**.

No existing test was changed except `tests/test_gui_coverage.py`, which only gained prerequisites for the new flags
(a localisation flag is tried with `--task localization --features ...`, `--localize_features` with `--localize`).

## Results

### THUMOS'14 with the released checkpoint (CPU, 93 s)

    deeptune.py --modality video --task localization --feature_format co2net
        --df <data>\datasets\thumos14\DELU-THUMOS-14\Thumos14reduced-Annotations
        --features <data>\datasets\thumos14\DELU-THUMOS-14\Thumos14reduced-I3D-JOINTFeatures.npy
        --pretrained_ckpt <data>\downloads\best_CTXPL.pkl --max_iter 0 --out <scratch>

212 test videos, compared with the public code run with the same checkpoint on the GPU
(`<data>\results\thumos14-ctxpl-reference01\result.json`):

| tIoU | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | avg 0.1-0.5 | avg 0.1-0.7 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| public code (GPU) | 72.746 | 67.520 | 58.073 | 49.254 | 41.399 | 28.893 | 15.402 | 7.830 | 2.119 | 57.798 | 47.612 |
| port, public units (CPU) | 72.744 | 67.519 | 58.073 | 49.260 | 41.406 | 28.897 | 15.402 | 7.830 | 2.119 | 57.800 | 47.614 |
| port, seconds | 72.79 | 66.70 | 57.82 | 47.92 | 37.65 | 26.36 | 14.41 | 6.01 | 0.89 | 56.58 | 46.24 |

Largest gap in the public units: 0.007 points. Video classification mAP 0.930; boundary error at tIoU 0.5: 0.86 s
(start 0.99 s, end 0.72 s, 2370 matched segments). Scoring in seconds rather than on the rounded snippet grid costs
1.4 points on average, mostly at high tIoU.

The first attempt scored 46.04 (public units): `Ambiguous_test.txt` has two spaces after each video name, so the
loader read no ambiguous segment. Fixed in f4eb419; the table above is after the fix.

This checks the network, the proposals and the evaluation. It does not check training: the public training code
cannot run as released (it reads an attribute it never sets, `use_snip_unc`), and training on THUMOS is a GPU job
(below).

### Phase 2 untrimmed oracle (the Done-when item; `tests/test_ctxpl_oracle.py`)

24 generated untrimmed videos (18 train / 6 test, 3 classes, half with a distractor that moves without being an
action), features built from the generator's per-frame truth (blob visible; blob displacement and speed;
distractor present). Trained from video-level labels only, 600 iterations, CPU about 25 s:

| | mAP@0.5 | boundary error (s) |
|---|---|---|
| CtxPL port, seed 0 | **0.537** | 0.08 |
| random proposals (uniform start, length 6-30 snippets, class and score) | 0.162 | - |
| CtxPL port, seeds 0-4 (`seed_study`) | 0.54, 0.73, 0.71, 0.26, 0.57 (median 0.57) | - |

The test asserts mAP@0.5 >= 0.4 and at least 0.2 above the control for seed 0; the seed study asserts a median
>= 0.45 and every seed above the control. Single runs vary a lot at this size (seed 3: attention barely separates).

### Phase 2 untrimmed task with real features (r3d_18 rgb + motion, CPU): the attention collapsed

`scripts/ctxpl_synthetic.py`, 32 videos (24 train, of which 2 held out for validation; 8 test), frozen Kinetics-400
r3d_18 (torchvision) for both streams at 64-pixel input, 8-frame snippets every 4 frames (extraction about 6 min):

| Run | test mAP@0.1 | mAP@0.5 | avg 0.1-0.7 | boundary error | video cls mAP |
|---|---|---|---|---|---|
| lr 1e-3, 1500 iterations, context prototypes | 0.000 | 0.000 | 0.000 | none matched | 0.437 |
| lr 1e-4, 500 iterations | 0.031 | 0.000 | 0.005 | none matched | - |
| lr 3e-4, 1500 iterations | 0.000 | 0.000 | 0.000 | none matched | - |

In every run the attention went to about 0 on every snippet (no proposal at threshold 0.1) and the snippet
uncertainty sat at C / (C + 1) = 0.75: the trivial solution where the background class explains everything. The
features are not the problem: a supervised logistic regression on the same snippets (train videos, snippet
labels) reaches 0.93 action-vs-background and 0.88 4-way accuracy on the test videos (motion stream; 79% of test
snippets are background). The weak labels on 24 training videos and a short schedule are. The `--no_context_protos`
variant was stopped once the context variant had collapsed; a with/without comparison of two collapsed models says
nothing. These probe runs are in `wt/C2/.artifacts/c2-ctxpl-synthetic01` (not committed).

### Scene-bias with and without context prototypes: not run

Same reason: at a CPU-feasible size the head does not train on real features yet, so the comparison would be
between two degenerate models. Commands below.

## GPU commands (Phase 8)

    # Phase 2 synthetic tasks, with and without context prototypes, the paper's schedule (20000 iterations, lr 5e-5)
    python scripts/ctxpl_synthetic.py --out <data>/results/c2-ctxpl-synthetic-gpu01 --n_videos 200 ^
        --scene_clips 700 200 400 --feature_input_size 112

    # THUMOS'14 training from scratch (paper defaults; selection on a validation split carved from the 200
    # training videos), then the same with HNCPs
    python deeptune.py --modality video --task localization --feature_format co2net ^
        --df <data>\datasets\thumos14\DELU-THUMOS-14\Thumos14reduced-Annotations ^
        --features <data>\datasets\thumos14\DELU-THUMOS-14\Thumos14reduced-I3D-JOINTFeatures.npy ^
        --out <data>\results\c2-ctxpl-thumos-train01
    python deeptune.py ... --hncp --out <data>\results\c2-ctxpl-thumos-train-hncp01

## Needs the user's decision

1. **Real-feature training is unproven.** The port reproduces the released checkpoint's test result exactly and
   learns on the clean-feature oracle, but on the r3d_18 synthetic run (CPU size) and without the GPU, training
   on real features collapsed. The THUMOS training command above is the decisive check (the paper reports its
   numbers after 20000 iterations). Run it in Phase 8, or before merging?
2. **Validation instead of test selection.** The public code picks the best iteration on the test videos; the
   port uses a validation split. Training numbers will therefore be lower than test-selected ones and are not
   directly comparable to the paper's table.
3. **`--use_snippet_uncertainty` defaults to on** (the paper's text); the public code crashes there instead.
   **`--prototype_update` defaults to `reference`** (faithful: context vectors added, plain means matched and
   updated). Keep these defaults?
4. The oracle varies with the seed at CI size (0.26-0.73). The CI test uses seed 0 with a 0.4 bar; the five-seed
   study is marked `seed_study` (deselected by the check scripts, about 2.5 min).

## Commits

See the branch log: `2e095b2` head/losses/prototypes/data/proposals, `6a67e76` CLI and GUI, `f4eb419` ambiguous
segments, `93d07cf` oracle test, `ead4ffa` synthetic script and classification scoring, `bb89fd5` docs, and this
report.
