# DeepTune desktop

Run from the repository root with the project environment:

```powershell
.venv\Scripts\python.exe desktop\app.py
```

The interface uses Dear PyGui; the run itself still goes through deeptune.py's
own one-call CLI, launched as a subprocess (see `desktop/runner.py`) - the GUI
process only imports pandas and dearpygui, never torch/transformers, so it
opens quickly and never blocks on the ML stack just to show you a form.

## Studio interface

The desktop uses an ink, mint, and violet palette with a persistent workflow
sidebar, larger headings, high-contrast actions, striped metrics tables, and
separate training/validation curve colors. The overview links directly to the
existing dataset, model, run, and results workflows.

Resize the window down to 900 x 640: long form and action rows stack below
1200 pixels, while the workspace and sidebar scroll independently. Video
previews fit their panel without stretching or changing decoded input pixels.
Dear PyGui keyboard navigation is enabled (Tab / Shift+Tab and arrow keys,
with a mint focus outline). Decorative artwork and activity status are static,
so reduced-motion users get no animated UI decoration; video playback still
uses the existing Play / Pause and Loop controls. Native toolkit accessibility
and screen-reader support remain limited by Dear PyGui.

## Pages

- **Overview** - what the app does and where to start.
- **Dataset** - pick a modality (images / text / tabular / timeseries /
  video), point at a raw data folder or an existing parquet file, and preview
  it. Raw images/video folders are previewed with a per-class file count using
  the exact same directory convention `handlers/raw_to_parquet_dataset.py`
  expects (one subdirectory per class, optionally grouped under split
  subdirectories). Video also supports selecting individual MP4 files and
  building a labeled clip list directly in the app. Other modalities expect
  a single CSV/XLSX file, or an existing parquet.
- **Model & Training** - model version (the list updates for the chosen
  modality), transfer-learning options (added layers, embedding size, freeze
  backbone, PEFT/LoRA), training hyperparameters (batch size, epochs,
  learning rate, and for images/video an optional **Trainable parameter
  budget** such as `100k` or `1.5M`; blank means no limit), and whatever else that modality/model needs: frame count
  and pooling (mean, attention, single_frame) for video, continuous/categorical columns for GANDALF,
  fine-tuning mode for TabPFN, the time index column for DeepAR. The video model list also holds the
  pretrained Hugging Face backbones (V-JEPA 2, VideoMAE, VideoMAE V2, SigLIP, SigLIP 2, DINOv3), with a
  note on their weights' licence and memory. **Advanced settings** holds every other `deeptune.py` flag in
  collapsible sections: temporal architecture (late/early/slow fusion, TSM, CNN+RNN, temporal transformer,
  two-stream, attentive/linear probe, and their options), pretrained backbone and LoRA (train the whole
  encoder, LoRA rank, and **"I accept the licence of these weights"**, which is never pre-ticked: opt-in
  weights such as VideoMAE (CC-BY-NC-4.0) or DINOv3 cannot start until you tick their licence; the tick is
  not saved in settings files or the session, so it is a deliberate act each session), video data
  and decoding, augmentation (clip augmentation, flip, speed, mixup, CutMix, label smoothing), the training
  recipe (mixed precision, seed, checkpoints and resume, best-epoch selection and early stopping, schedules,
  gradient accumulation, BatchNorm freezing, layer decay, EMA, experiment logger), evaluation
  and validation (test clips and crops, k-fold or bootstrap .632+, report intervals, a test split file,
  cross-validate only, no error model), "not sure" (target error rate and its guarantee), the df-analyze
  export, and **Action localisation (CtxPL, cached features)**: Task = localization trains CtxPL on rgb + motion
  snippet features from Features & probes, from video-level labels only (a manifest whose labels are class names
  joined by `;`, with a split column), with a control for every `--task localization` flag (prototypes, HNCPs,
  context weights, loss weights, proposals). Its settings are refused unless Task = localization. Each starts at the command-line default and only the ones you change are passed on, so the
  reproducible command on the Run page stays short. Sections that do not apply to the modality are hidden.
  **Load recipe file** reads a JSON or YAML file of flag names (as `deeptune.py --config` takes them, e.g.
  `learning_rate: 3e-4`) into these controls, so the run sends exactly what the page shows; the file itself is
  never passed on, and a file with an unknown key is refused whole, naming the key. The GUI ticks "Use a
  reproducible seed (42)" (`--fixed-seed`) by default; the command line does not.
- **Run** - choose an output directory, review the equivalent CLI command,
  launch it, and follow the live (tqdm-aware) log. Stop cancels the run and
  its worker processes. Save or load reusable JSON settings; the last session
  is restored when you reopen the app. Full logs and the configuration for
  each launch are saved automatically under `desktop-sessions/` in the output folder.
- **Results** - completed and partial runs under the chosen output directory, with
  its holdout metrics table, training/validation loss curve, checkpoint path,
  and embeddings file. **Evaluation reports** shows what the run wrote beyond that, when it wrote it:
  the test report with its bootstrap intervals, the k-fold or bootstrap validation summary, the "not sure"
  report (coverage, error among answered clips, whether the guarantee holds) and the df-analyze command. Export all available metrics to CSV and open the selected
  experiment folder. Incomplete files are reported without breaking the page.
- **Test** - load a completed run's checkpoint and run it on new data instead of
  the holdout split it was trained against: point at a single new image or video
  file, a folder of them (one subfolder per class to compare against known
  labels, or a flat folder to just predict), or a new CSV/XLSX/parquet file for
  text/tabular/timeseries. Get each sample's predicted class or value,
  confidence, and - when the new data has its own labels - whether the
  prediction was correct and an overall
  accuracy (or MAE/RMSE for regression). Model version, class count, and every
  other model-build setting come from the picked run's own recorded settings,
  not re-entered by hand. Runs through `infer.py` the same way the Run page
  launches `deeptune.py`: a subprocess with a live log, cancellable, writing
  `predictions.csv` (and `inference_metrics.json`, when there was ground truth
  to compare against) under that run's own folder rather than the training
  output layout. SigLIP images and DeepAR timeseries have narrower support
  today - see `inference/README.md` for exactly what's covered per modality
  and why. **Test options**: batch size, "Answer every clip" (ignore the run's "not sure" rule;
  `--no_abstain`), the licence of opt-in weights, and an **ensemble of exactly the listed runs**: two or
  more, one per line; the run selected above is a member only if you list it, and its label mapping is passed
  only then. "Allow unverified class indices" is for runs whose labels cannot be checked. Two override
  sections replace one recorded setting for this test only (blank keeps the record):
  **test-time settings** (clips, crops, sampling, decoder, workers, caches) and **change the rebuilt model or
  its labels** (pooling and temporal architecture with their options, backbone, LoRA, frame count, frame
  resize, motion source, label mapping, the model build). The second kind can rebuild a model the trained
  weights still load into and give confident, wrong predictions, so Test model stays disabled until you tick
  "I understand these overrides change the trained model", and the log starts with a warning. Yes/no
  settings are three-way: (recorded), on or off, so an override can also turn a recorded flag off. Any override
  is written to `overrides.json` beside the predictions and shown with the results, as are the abstention
  summary and the ensemble record. **Timeline: what happens when** runs `infer.py --timeline` instead: the
  model is slid over each video in windows (length, step, smoothing, shortest segment, background classes,
  minimum confidence, skipping still windows, an optional ground-truth CSV); the results show each segment,
  the timeline settings and, with ground truth, mAP and boundary error. **Localisation: where actions happen**
  (`infer.py --localize`) is for a run trained with Task = localization: it extracts the new videos' snippet
  features with the run's recorded settings (or reuses a feature folder) and writes the same timeline and
  segment files; the ground-truth CSV of the timeline section scores it. A localisation run cannot be tested
  without it, and it cannot be combined with the timeline or an ensemble.
- **Analyse Video** - give one video to a model. See "Analyse a video" below.
  **More tracking options** under Find, track and count reaches every other `track.py` setting: a whole
  folder of videos, the detector model, each threshold (a value there replaces what the score threshold
  chose), NMS, frame limits, batch size, device, ByteTrack's match threshold and buffer, cross-prompt
  merging and class-agnostic matching. **More segmentation options** under Segment reaches every other
  `segment.py` setting (the SAM 2 model, minimum area, most objects from words, the detector model and its
  thresholds, the same-object IoU, device), and **More options for Ask** every other `ask.py` setting (the
  fallback model, seconds within a pair, detail per frame pair, longest answer, GPU memory budget, 2B on the
  CPU, device).
- **Model Selection** - `select_model.py`: the dataset and search folder, the strategy (smart,
  exhaustive, random, bayes), the grid axes (backbones, architectures, poolings, train modes, learning
  rates, frame counts, augmentations), folds, metric, budgets and limits, every strategy's own settings and
  extra `deeptune.py` flags. **Check grid and estimate** runs a dry run first and shows the candidate count and
  the time estimate in the log; **Start search** is enabled only after a dry run of exactly the current
  settings passed. Rerunning into the same folder resumes (the page says so), with "Resume with a changed
  grid", "Retry failed candidates" and "Allow the sealed test to score a new winner" under Limits. Results
  lead with the **sealed-test score**, worded from `selection.json`: the honest number only when that sealed
  set has scored exactly one winner; "reused N times: not an unbiased estimate" after `--rescore_sealed_test`;
  "not scored" with the reason when the sealed set was not used. Then the winner, the reason and the
  cross-validation leaderboard. In the packaged app the search runs `deeptune.py`, `extract_features.py` and
  `train_feature_head.py` through the app's own worker modes.
- **Ensemble** - `ensemble.py`: trained runs (or "Fill runs from the output folder") with data, or
  finished `predictions.csv` tables; label-mapping verification and the licence choice. Shows
  `ensemble.json`, the metrics and the predictions.
- **Features & Probes** - `extract_features.py` (streams, backbone, snippets, token grid, motion, decoder)
  and `train_feature_head.py` (attentive or linear probe on the cached features, with its splits,
  hyperparameters, added layers, embedding size and "Save embeddings"), each with its own launch button and
  reproducible command; shows the feature folder and the probe's test metrics.
  **3. Cluster clips and find unusual ones** runs `analyse_embeddings.py` on a run's
  embeddings: PCA/LDA, K-Means and hierarchical clustering (and how well they match the labels), and an
  autoencoder that lists the most unusual clips first.
- **Evaluate & Benchmarks** (G2) - one block per tool, each with every flag, its own button and its
  reproducible command; one job at a time, with Stop, the live log and a results view that reads the chosen
  tool's output folder.
  - *Export events from many videos*: **Export events** (`export_events.py`): the events of a timeline run (Test
    page, Timeline on a folder), a search or a label project as one table, summaries per label and per video, and
    optionally one MP4 per event. **Events from** has Folder and File buttons (a label project is a .json file); an
    output folder an earlier export used needs **Replace an earlier export there**.
  - *Score finished runs*: **Localisation report** (`evaluators/video/localization_report.py`: detection mAP at
    tIoU 0.1-0.9, per-class AP and boundary error of predicted segments against ground truth); **Evaluation
    report** (`evaluators/video/report.py` on an `eval_output_*` folder: grouped bootstrap intervals,
    calibration, chance row; **Compare two** sends `compare` first and prints the paired comparison in the
    log); **Abstention fit** (`evaluators/video/abstention_fit.py`: the "not sure" rule of a finished run,
    fitted on calibration rows from unseen groups and saved beside its weights). These run as modules from the
    repository root, and through the app's own worker in the packaged build.
  - *Benchmarks and experiments*: the **motion benchmark** (`scripts/run_motion_benchmark.py`), the **timeline
    experiment** (`scripts/timeline_untrimmed.py`; put `--num_workers` / `0` under "More deeptune.py flags" if
    the laptop runs low on memory), the **MOT17 tracking benchmark** with public detections
    (`scripts/benchmark_mot17_botsort.py`: variants, detection sets, dev/held-out videos, Re-ID cnn / osnet /
    color, both appearance gates), the **MOT17 end-to-end benchmark** (`scripts/benchmark_mot17_e2e.py`:
    detectors x trackers), **cat detector training** (`scripts/train_cat_detector.py`) and the **grouper leakage
    study** (`scripts/study_grouper_leakage.py`: grouped vs random validation on cached features). These run from a
    source checkout only (`scripts/` is not packaged; the packaged app says so instead of starting them). They
    use the GPU for minutes to hours.
- **Search Videos** (F1) - find moments by describing them ("a person falls off a bike"), by an example picture,
  or by a frame of another video, and label videos with your own class names, with no training
  (`search_videos.py`, SigLIP). *Your library*: the index folder, the results folder (blank: a new folder under
  the index), the model and device. *1. Add videos to the index*: files or folders, one per line; only new or
  changed videos are processed, deleted ones leave the index. *2. Find moments*: the results show one picture per
  moment with its time, score and (for a description) the model's approximate match probability, and **Show in Analyse Video** opens the moment in that page's
  preview. *3. Label videos without training*: each video gets the given class names ranked. Results are model
  output, not checked.
- **Label Videos** (F2) - make your own training data. *1. Project and videos*: a project file (JSON; every change
  is saved to it at once) and the videos to label. *2. Watch and mark*: play, step a second back or forward, press
  **Mark start** and **Mark end** at the player's time, pick or make a label and **Add segment**; **Go** on a
  segment jumps to it and loads it for **Save changes**. Segments of one video may not overlap, may not start
  before 0 or end after the video; a refusal says why. *3. Let a model propose*: import a timeline run (Test page,
  `--timeline`; minimum score, labels to skip such as Background) or a search's moments (Search Videos, with the
  label they should get). Proposals are model output: each waits for **Accept**, a change or **Delete**, and only
  accepted segments are exported. Per video: **Hold out for evaluation** (ground truth only, never trained on)
  and a **group** (videos of one recording session together; blank: the video alone), and **Fully labelled (gaps are background)**:
  every unmarked stretch of 0.5 s or more is exported with the background label set under Export (default
  `Background`, blank: none; stretches with an unreviewed proposal are left out until you decide). Export's **cut
  into clips of** (seconds; 0 = whole segments) cuts every exported row into clips of that length. The export writes `<list>.export.json` (rows, background, share from
  model proposals) and shows its warnings. *4. Export*:
  `training_list.csv` (`videos, labels, start_sec, end_sec, group`, held-out videos left out; the message shows
  the `deeptune.py ... --raw-data` command) and `ground_truth.csv` (`video-id, t-start, t-end, label, video`: the
  held-out videos when there are any, matched by path in `infer.py --timeline --ground_truth`), with warnings when
  a label is in fewer than three videos, when nothing is held out, or when two videos share a name. A failed save
  is shown on every message until a save works.

The sidebar's **Device** applies to every run started from the app: `auto` (the GPU when there is one),
`cpu` (hides the GPU from the run with `CUDA_VISIBLE_DEVICES=-1`), or `cuda:N`. Every log starts with the device
and the `CUDA_VISIBLE_DEVICES` the run got, and `run.json` (training) or `desktop-run.json` (beside test,
tracking and tool outputs) records both; a tool that writes into another run's folder (an abstention fit beside a checkpoint, a report into an evaluation folder) names its record `desktop-run-<tool>.json`, so that run's own record stays. With `cuda:N` on a machine without that GPU, torch sees no GPU and the
run falls back to the CPU; the log line says so. Changing the device needs a new dry run on the Model Selection
page. `tests/test_gui_coverage.py` sets every flag's control in the real UI, presses the page's own Start button
with only the subprocess replaced, and checks the flag and its value in the argv that would run.

Previews load on a worker thread and read at most 50 table rows. Binary media
payloads are shown as byte counts. Model controls reflect supported combinations;
for example, TabPFN exposes regression, GPT-2 disables PEFT, and MViT uses 16 frames.
Quick-check and standard-training presets set epochs, batch size, and backbone freezing.

The trainable parameter budget is passed as `--trainable_params` (see the main
README). Without PEFT it trains the new head plus the top backbone layers that
fit; with PEFT / LoRA it picks the largest LoRA rank that fits and records it as
the embedding size, so the Test page rebuilds the same model. It overrides
Freeze backbone. Every image/video run writes the trainable and total counts to
`parameter_summary.json` in its `trainval_output_*` folder.

The default split is 70% training, 10% validation, and 20% holdout. Classification
splits are stratified; grouped splits keep each group together, with approximate
ratios. Forecasting splits follow time order. Class folders are classification
inputs; use parquet with numeric targets for image/video regression, or a
video CSV/XLSX list with numeric labels for video regression.

Native video models use the preprocessing supplied with their Kinetics weights.
Frame models use the image backbone preprocessing. Model weights may download on
the first run. TabPFN weights may require Hugging Face access; DeepTune uses your
existing authentication and does not replace it. Desktop runs report missing
authentication in the log instead of opening an interactive login prompt.

## Import MP4 videos

1. On **Dataset**, choose **Video** and keep **Raw data** enabled.
2. Click **Browse file** or **Select MP4 / video files**, select one or more
   clips (Ctrl/Shift for multiple selections), then confirm the file picker.
   The files appear in the list immediately, without requiring a label.
   DeepTune opens the video preview and starts muted, looping playback with
   play/pause, restart, and a seek timeline. It shows dimensions, frame rate, and duration;
   any import or decoding error appears beside the import controls.
3. Type a class label beside each clip, or enter one in the shared field and
   click **Apply label to selected**. A class label describes what the video
   shows, such as walking or running. It is needed for training, not previewing.
4. Click **Use clip dataset**, choose training settings, and launch from **Run**.

Click **Preview** beside any imported clip to play it without changing the
training dataset path. The preview pauses when you leave the Dataset page.
For audio or full-screen playback, use **Open in video player** to launch the
file in your system's video player. Inline playback uses OpenCV's bundled
FFmpeg decoder; a separate FFmpeg installation is not required for the verified
Windows environment. Decoding runs on a worker, and only the latest display
frame is retained, so the preview does not preload an entire video into memory.

The clip list is saved as a CSV in your local DeepTune settings directory.
Keep the original videos available at their selected paths. Loading that CSV
restores the list for editing. For a useful split, start with at least ten
clips per class; training and validation need examples from each class.

You can also supply a CSV/XLSX file containing `videos` (local file paths) and
`labels` columns. Relative paths are resolved against the list's directory.
Duplicate files and missing clips are rejected. MP4, AVI, MOV, MKV, WebM, M4V,
WMV, MPEG, and MPG containers are accepted; decoding depends on the codec
inside the file. Corrupt or unsupported clips produce a readable error.
Optional `group` (clips of one group stay in one split), `start_sec` and
`end_sec` (sample only that part of the clip) columns are honoured.

Training from a clip list stores the file paths, not copies of the videos, so
keep the originals in place while the run trains and evaluates. The video
sampling, test-time-clip and worker settings a run used (see the main README,
"Video data") are saved with the run, and the **Test** page passes them back to
`infer.py` automatically. On Windows with a GPU, small video datasets now run
without DataLoader worker processes, which removes the long worker start-up
pauses seen before.

## Analyse a video

The **Analyse Video** page offers four actions on one video: Use my trained model, Find,
track and count, Segment, and Ask. Each result says which model produced it, and a trained
clip classifier is never used for tracking, segmenting or asking.

**Use my trained model** runs a video run from the Run page's output folder through
`infer.py`, with the settings that run recorded. You get:

- the predicted class or value. A classifier answers only with its own classes;
- its confidence, which is the model's own score and not a measured accuracy;
- `expected_error`, only when the run has a usable `error_model.json`. It reports how
  the run's validation clips did, not this video's own chance of being wrong: "on
  validation clips with similar confidence, about 12% were wrong (240 clips)". When the
  run had too few clips to fit on, it is the run-wide validation rate, the same for
  every video, and the page says so. It cannot tell when a video shows something the
  model never trained on. Otherwise the page says it is not available and why, and
  withholds the number if the error model was fitted on a different number of clips.

**Chapters** splits the loaded video where its scene changes. It lists each chapter with a **Go** button that
plays the video from there, and shows a summary sheet with one thumbnail per chapter. No model and no download are
needed. It finds cuts between shots whose colours differ; slide changes and black-and-white footage are likely to be
missed. Give it a timeline run of the same video to name each chapter by what your model saw.

Tick **Also show where and when the model looked** before Predict (classification runs) to also get a heatmap
over each frame the model saw (Grad-CAM, or gradient x input for transformer and two-stream models), a curve of how much the
answer drops when each frame is hidden, and a check against a randomly re-initialised copy of the model. A failed
check is shown as a warning. **Play heatmap video** plays the heatmap frames in the page's player.

The model is rebuilt from the settings recorded next to the checkpoint. Predict refuses
to start when the checkpoint is missing, when the run did not record its model version,
class count or (for a frame model) pooling, or when its training and evaluation records
state different values for a setting that changes the model's weights. It warns when they
differ on clip settings, when class names do not fit the class count, and when `infer.py`
reports that the error model was refused.

**Find, track and count** runs `track.py` on what you type (Grounding DINO or OWLv2,
then the BoT-SORT tracker). You get an overlay video, which the preview plays, and a table of
count, first seen and last seen per prompt. The tracker follows camera motion and each
object's appearance, then joins a track that was lost and found again within 3 seconds,
fills short gaps and drops boxes seen on fewer than 3 frames. **More tracking options →
Tracker = bytetrack** gives the plain tracker used before, and the other new options there
change one part at a time. Counts are still tracker estimates: a longer absence, or two
lookalike objects that swap places, can change a count, so check the overlay. A result with
no tracks is reported as that, with what the detector returned and what would change it.

Keep **Frames step** at 1 for counts you mean to rely on. A step above 1 is faster, but
it can change counts in both directions: a moving object can be missed, or split into
several tracks. A fast small object can be missed even at step 1, because a new track must
overlap its first box on the next frame. **Score threshold** is the score a box needs to
start a track, and setting it to a box's score is enough for that box to be tracked.

The detectors are downloaded from Hugging Face on first use: Grounding DINO is about
0.7 GB and OWLv2 about 0.6 GB. Until the chosen model is in the local cache, the note
above the button gives the size and the folder, and the button reads "Download about
0.7 GB, then track".

**Segment** runs `segment.py`: SAM 2.1 follows the objects you mark on one frame forward
to the end of the video. Mark an object in one of three ways:

- tick **Pick points on the preview** and click the object in the preview (choose
  **+ on the object** or **- not on it** first). A click pauses the video, adds the point in
  video pixels to **Points** and sets **Prompt frame** to the frame shown; points of another
  frame are dropped. **Points** can also be typed as `x,y,+; x,y,-`;
- type a **Box** `x1,y1,x2,y2` in video pixels (points and a box together are one object);
- type **Words** such as `dog, ball`: the detector chosen under **Detector for words** finds
  them on the prompt frame and each box becomes one object.

**Frames step** and **Max frames** shorten a long run, and a run of more than 1500 frames is
announced before it starts. The result plays the segmentation overlay in the preview and lists
each object with the frames where it is present, first and last seen and its mean area, plus
the path of `mask_stats.csv`. Objects come only from the prompt frame; an object can drift to
a look-alike, and masks can overlap. SAM 2.1 downloads about 0.18 GB on first use, and the
button says so until it is cached.

**Ask** runs `ask.py`: a local vision-language model (Qwen3.5, Apache-2.0) looks at a few
frames and answers your question in words. Choose **Frames** (even numbers: the model reads
frames in pairs), an optional window **From (s)** / **To (s)**, and the **Model** (automatic:
Qwen3.5-2B on a GPU with Qwen3.5-0.8B if it does not fit, Qwen3.5-0.8B on the CPU). Before
you ask, the card says how many frames the model will see and how far apart ("1 frame pair per
0.6 s"), where each model comes from (the local folder under `DEEPTUNE_LOCAL_MODELS`, the cache,
or a download), and points "how many" questions to Find, track and count. The answer is labelled
**model output, not a measured result**, names the model and licence (and the fallback, if it
answered), and shows the frames the model saw as one image with each frame's time. An answer cut
off at the token limit is shown as "no final answer".

Only one action runs at a time on this page, and Stop ends it and shows no result. The
video and run cannot be changed while an action runs, and each result names its video. The
page does not know about a training run on the Run page, so both can compete for the
GPU; an out-of-memory failure says so. Output goes to
`<run>/desktop-inference/<time>/` for a prediction and
`<output folder>/analyse-video/<time>/` for tracking, segmenting and asking.

## Development checks

```powershell
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe desktop\app.py --self-test --data <raw_data_folder> --modality video --outdir desktop-smoke-results
```

This builds the UI, exercises every nav page and modality switch through a
real (briefly shown) viewport, then launches one real, tiny training run
(1 epoch, a frozen backbone) through the exact same runner the GUI's Run
button uses, and confirms it produced a normal results folder. It needs a
small real image/video dataset on disk (at least 10 examples per class is a useful
starting point for the default split). It checks for metrics, a checkpoint, and
embeddings and stops after ten minutes if the run has not finished.

For a repeatable video plumbing check using generated moving-shape clips:

```powershell
.venv\Scripts\python.exe scripts\smoke_video.py --model resnet18
.venv\Scripts\python.exe scripts\smoke_video.py --model resnet18 --manifest
.venv\Scripts\python.exe scripts\smoke_video.py --model r3d_18
.venv\Scripts\python.exe scripts\smoke_video.py --model resnet18 --parquet_bytes
.venv\Scripts\python.exe scripts\smoke_video.py --model resnet18 --peft --pooling attention
```

These smoke tests validate execution and artifact shapes, not predictive quality.

## Packaging

Python 3.12 is the verified environment. Install with `python -m pip install .`;
the package provides `deeptune` and `deeptune-desktop` commands. Build a wheel with
`python -m pip wheel . --no-deps --wheel-dir dist`.

### Standalone Windows installer

For end users who shouldn't need to install Python themselves, `packaging/`
builds a standalone `DeepTune-Setup-<version>.exe`: a normal Windows
installer that unpacks a self-contained copy of the app (PyInstaller-frozen,
with its own bundled Python and every dependency, including torch/
transformers/tabpfn) and adds Start Menu / Desktop shortcuts. See
[packaging/README.md](../packaging/README.md) for how to build it and what
it needs on the machine that runs it.

## Local trained cat detector

Page **07 Analyse Video** offers **Trained cat detector** under Find, track and
count. To use the installed model:

1. Double-click `Launch-Cat-Tracking.cmd` in the repository root to open page 07.
2. Click **Browse file**, choose a video, then click **Load / preview**.
   A prepared example is `.artifacts/cat-tracking/videos/black-cat-walking.mov`.
3. In **Find, track and count**, choose **Trained cat detector** under
   **Detector**. The page always starts on the general prompt-based detector;
   when the installed checkpoint exists, a hint above the detector note says so.
4. Choosing it sets the prompt to `cat` and fills **Cat checkpoint** with
   `saved_models/cat-detector/best.pt`; for another trained cat checkpoint,
   paste its absolute path instead.
5. Keep **Frames step** at `1` and click **Find, track and count**.
6. When processing finishes, click **Show tracker overlay** to view boxes and IDs.

Repeat with one video at a time. Each video gets its own results and overlay.
Counts are track IDs and can count the same cat again after tracking loses it.
This detector supports cats only and never downloads weights.
The existing trained-run picker remains for whole-clip classification.
See `docs/video-plan/reports/cat-tracking.md` for training and evaluation details.
