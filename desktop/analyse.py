"""Logic behind the Analyse Video page: no Dear PyGui and no torch.

Builds the track.py command line, checks what the user entered, and turns the
files infer.py and track.py leave behind into text the page can show. Every
function here works on plain values and paths, so it is tested without a window
or a model. The page itself is desktop/analyse_page.py.

The modules imported below only load numpy, scipy and pandas at import time.
torch and transformers stay in the subprocess; tests/test_desktop_analyse.py
checks that.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4

from evaluators.error_model import find_error_model
from handlers.video_manifest import VIDEO_EXTENSIONS
from spatial.detect import (DEFAULT_MODELS, DETECTOR_DEFAULTS, LICENCES, auto_detector, check_coco_prompts,
                            check_grounding_dino_prompts, clean_prompts)
from track import TRACK_DEFAULTS

from . import cli_options as co
from . import config as gc

# ---------------------------------------------------------------------------
# What the page offers. A new action adds an entry here when it is reserved,
# and its own card in analyse_page.py when it works.
# ---------------------------------------------------------------------------

LIMIT_NOTE = ('A trained clip classifier answers only with its own classes. Tracking and counting use the '
              'selected detector, not your model for clip classification. Choose Trained cat detector '
              'to use your fine-tuned cat checkpoint.')
TRACKER_NOTE = ('Counts are tracker estimates (unique track IDs), not measured accuracy. The default tracker '
                'joins an object that is lost and found again within 3 seconds when its motion, size and look '
                'agree, but a longer absence, or two objects that swap places, can still change a count, so '
                'check the overlay before you trust it.')
CONFIDENCE_NOTE = "Confidence is the model's own score, not a measured accuracy on this video."
EXPECTED_ERROR_NOTE = ('The expected error comes from validation clips only, so it cannot tell when this video shows '
                       'something the model never trained on.')
FRAMES_STEP_NOTE = ('A frames step above 1 can change counts in both directions: a moving object can be missed, or '
                    'split into several tracks. Use 1 for counts you mean to rely on.')


@dataclass(frozen=True)
class ReservedAction:
    key: str
    title: str
    description: str

    @property
    def label(self) -> str:
        return f'{self.title} (coming later)'


RESERVED_ACTIONS: tuple[ReservedAction, ...] = ()  # Segment (V1c) and Ask (V1d) are real actions now


@dataclass(frozen=True)
class DetectorChoice:
    key: str
    label: str
    download_gb: float

    @property
    def model_id(self) -> str:
        return DEFAULT_MODELS[self.key]


DETECTORS = (
    DetectorChoice('grounding_dino', 'Grounding DINO', 0.7),
    DetectorChoice('owlv2', 'OWLv2', 0.6),
    DetectorChoice('dfine', 'D-FINE (everyday objects, most accurate)', 0.13),
    DetectorChoice('pet_fasterrcnn', 'Trained cat detector', 0.0),
)


OPEN_VOCABULARY = ('grounding_dino', 'owlv2')


def better_detector_hint(detector: str, prompts: list[str]) -> str:
    """When every prompt is a COCO class, say that D-FINE would find them more accurately."""
    if detector in OPEN_VOCABULARY and prompts and auto_detector(prompts) == 'dfine':
        return (f'Tip: {", ".join(prompts)} are everyday objects that D-FINE knows; choose '
                f'{detector_by_key("dfine").label} for more accurate, steadier tracking.')
    return ''


def installed_cat_checkpoint() -> Optional[Path]:
    """A locally installed detector is ready without a download or torch import."""
    path = Path(DEFAULT_MODELS['pet_fasterrcnn'])
    return path if path.is_file() else None


def installed_cat_hint(checkpoint: Optional[Path]) -> str:
    """Page 07 always starts on the general detector; an installed cat detector is offered, not preselected."""
    if checkpoint is None:
        return ''
    return (f'Your trained cat detector is installed ({checkpoint}). To use it, choose Trained cat detector '
            'under Detector; the prompt becomes cat and the checkpoint path is filled in.')


def detector_by_label(label: str) -> DetectorChoice:
    for choice in DETECTORS:
        if choice.label == label:
            return choice
    raise ValueError(f'Unknown detector: {label}')


def detector_by_key(key: str) -> DetectorChoice:
    for choice in DETECTORS:
        if choice.key == key:
            return choice
    raise ValueError(f'Unknown detector: {key}')


def hf_hub_cache() -> Path:
    """Where huggingface_hub keeps downloads, by its documented variables."""
    if os.environ.get('HF_HUB_CACHE'):
        return Path(os.environ['HF_HUB_CACHE'])
    if os.environ.get('HF_HOME'):
        return Path(os.environ['HF_HOME']) / 'hub'
    return Path.home() / '.cache' / 'huggingface' / 'hub'


def detector_is_cached(model_id: str) -> bool:
    """Are the weights there? A snapshot folder alone can be left by a stopped download."""
    snapshots = hf_hub_cache() / f"models--{model_id.replace('/', '--')}" / 'snapshots'
    return any(any(snapshots.glob(f'*/*{suffix}')) for suffix in ('.safetensors', '.bin'))


def detector_note(key: str) -> str:
    """The notice shown before a detector is used."""
    if key == 'pet_fasterrcnn':
        return 'Local cat detector: paste the best.pt checkpoint path below. Supports cat only; no download.'
    choice = detector_by_key(key)
    if key == 'dfine':
        note = (f'{choice.label} ({choice.model_id}, {LICENCES.get(choice.model_id, "see the model card")}). '
                'Finds only the 80 COCO object classes (person, cat, dog, car, bus, bird, horse, chair, bottle, '
                '...; plurals and words such as people or kitten are understood), more accurately and faster than '
                f'Grounding DINO or OWLv2. The model is about {choice.download_gb} GB.')
    else:
        total = sum(d.download_gb for d in DETECTORS if d.key in OPEN_VOCABULARY)
        note = (f'{choice.label} ({choice.model_id}, {LICENCES.get(choice.model_id, "see the model card")}). '
                f'The model is about {choice.download_gb} GB; both open-vocabulary detectors together are about '
                f'{total:.1f} GB.')
    if detector_is_cached(choice.model_id):
        return note + ' It is already in the local Hugging Face cache, so no download is expected.'
    return note + f' It is not in the local cache yet, so the first run downloads it to {hf_hub_cache()}.'


def track_button_label(key: str) -> str:
    """The button says so when pressing it starts a download."""
    if key == 'pet_fasterrcnn':
        return 'Find, track and count'
    choice = detector_by_key(key)
    if detector_is_cached(choice.model_id):
        return 'Find, track and count'
    return f'Download about {choice.download_gb} GB, then track'


def loading_message(key: str) -> str:
    """First line of the live log. track.py prints nothing until a video is done."""
    if key == 'pet_fasterrcnn':
        return 'Loading the local trained cat detector and tracking this video.\n'
    choice = detector_by_key(key)
    download = '' if detector_is_cached(choice.model_id) else f'This first run downloads about {choice.download_gb} GB. '
    return (f'Loading {choice.label} and tracking. {download}'
            'track.py reports no progress per frame, so this line can stay here until it finishes.\n')


# ---------------------------------------------------------------------------
# Checking the video
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VideoCheck:
    path: Optional[Path] = None
    error: str = ''
    description: str = ''

    @property
    def ok(self) -> bool:
        return not self.error


def check_video(text: object) -> VideoCheck:
    """Is this a video OpenCV can decode? Uses the decoder the preview and track.py use."""
    cleaned = str(text or '').strip().strip('"')
    if not cleaned:
        return VideoCheck(error='Choose a video first.')
    path = Path(cleaned).expanduser()
    if not path.exists():
        return VideoCheck(error=f'Video not found: {path}')
    if path.is_dir():
        return VideoCheck(error=f'This is a folder, not a video file: {path}')
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return VideoCheck(error=f'{path.name} is not a supported video type. Use one of: '
                                + ', '.join(sorted(VIDEO_EXTENSIONS)))
    import cv2
    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read() if capture.isOpened() else (False, None)
        if not ok or frame is None:
            return VideoCheck(error=f'Could not read {path.name}. Its codec may be unsupported or the file may be '
                                    'corrupt.')
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()
    height, width = frame.shape[:2]
    parts = [f'{width}x{height}']
    if math.isfinite(fps) and fps > 0:
        if count > 0:
            parts.append(f'{count / fps:.1f} s')
        parts.append(f'{fps:.3g} fps')
    return VideoCheck(path=path, description=f'{path.name}  |  ' + ', '.join(parts))


# ---------------------------------------------------------------------------
# Trained runs
# ---------------------------------------------------------------------------

def run_modality(run_dir: Path) -> Optional[str]:
    """The modality a run recorded, read the way gc.read_run_results finds the file."""
    path = gc._first_glob(run_dir, 'eval*/cli_arguments.json') or gc._first_glob(run_dir, 'train*/cli_arguments.json')
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return None
    return data.get('modality') if isinstance(data, dict) else None


@dataclass
class RunChoices:
    runs: dict[str, Path] = field(default_factory=dict)  # label -> run folder, newest first
    hidden: int = 0  # runs that are not video models

    @property
    def message(self) -> str:
        if self.runs:
            return f'{self.hidden} run(s) that are not video models are hidden.' if self.hidden else ''
        if self.hidden:
            return (f'None of the {self.hidden} run(s) in this output folder is a video model. '
                    'Train one first, or choose another output folder on the Run page.')
        return 'No trained runs in this output folder yet.'


def list_video_runs(out_dir: Path) -> RunChoices:
    """Runs under `out_dir` that the page can use. Only a video model can take a clip."""
    choices = RunChoices()
    for run_dir in gc.list_runs(out_dir):
        if run_modality(run_dir) != 'video':
            choices.hidden += 1
            continue
        stamp = datetime.fromtimestamp(run_dir.stat().st_mtime).strftime('%Y-%m-%d %H:%M')
        choices.runs[f'{stamp}  |  {run_dir.name}'] = run_dir
    return choices


def describe_run(run: gc.RunResults) -> str:
    """Which model this is, in the form every prediction is labelled with."""
    args = gc.checkpoint_arguments(run)
    parts = [str(args.get('model_version') or 'unknown model')]
    # Native 3D models ignore --pooling, whatever the run recorded.
    if args.get('pooling') and args.get('model_version') not in gc.VIDEO_NATIVE_MODEL_VERSIONS:
        parts.append(f"{args['pooling']} pooling")
    parts.append('regression' if args.get('mode') == 'reg' else 'classification')
    text = f"{Path(run.run_dir).name} ({', '.join(parts)})"
    if run.checkpoint_path is not None:
        text += f', checkpoint {Path(run.checkpoint_path).name}'
    return text


def class_names_note(run: gc.RunResults, limit: int = 12) -> str:
    """The classes this model can answer with, when the run recorded them."""
    if (run.cli_arguments or {}).get('mode') == 'reg' or not run.label_mapping:
        return ''
    names = sorted(str(name) for name in run.label_mapping)
    shown = ', '.join(names[:limit])
    return f"It can only answer with: {shown}{', ...' if len(names) > limit else ''}."


def build_settings(args: dict) -> tuple[str, ...]:
    """Settings that decide the network's shape for this run, and so whether the checkpoint fits."""
    names = ['model_version', 'num_classes', 'mode', 'added_layers', 'embed_size', 'use_peft']
    if args.get('model_version') not in gc.VIDEO_NATIVE_MODEL_VERSIONS:  # native 3D models ignore pooling
        names.append('pooling')
    if args.get('use_peft'):  # without PEFT, freezing changes training and not the saved weights
        names.append('freeze_backbone')
    return tuple(names)


# Settings that only change how test clips are built.
CLIP_SETTINGS = ('num_frames', 'video_backend', 'temporal_sampling', 'clip_stride', 'clip_duration_sec',
                 'motion_source', 'test_clips')


def _recorded_arguments(path: Optional[Path]) -> dict:
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def recorded_differences(run: gc.RunResults, names: tuple[str, ...]) -> list[str]:
    """Settings that the record next to the checkpoint and the evaluation record both state, differently.
    A setting only one of them states is no conflict: gc.checkpoint_arguments takes it from there."""
    trained = _recorded_arguments(Path(run.checkpoint_path).parent / 'cli_arguments.json' if run.checkpoint_path else None)
    evaluated = _recorded_arguments(gc._first_glob(Path(run.run_dir), 'eval*/cli_arguments.json'))
    return [f'{name}: {trained[name]!r} in training, {evaluated[name]!r} in evaluation' for name in names
            if trained.get(name) is not None and evaluated.get(name) is not None and trained[name] != evaluated[name]]


def run_problems(run: gc.RunResults) -> list[str]:
    """Why this run's model cannot be rebuilt. Each one stops Predict before it launches."""
    if run.checkpoint_path is None:
        return ['This run has no saved checkpoint yet (it may still be training).']
    problems = []
    if not Path(run.checkpoint_path).is_file():
        problems.append(f'The checkpoint is missing: {run.checkpoint_path}')
    args = gc.checkpoint_arguments(run)
    # infer_config_from_run would otherwise fall back to resnet18, 2 classes and mean pooling.
    required = ['model_version'] + ([] if args.get('mode') == 'reg' else ['num_classes'])
    if args.get('model_version') not in gc.VIDEO_NATIVE_MODEL_VERSIONS:
        required.append('pooling')
    missing = [name for name in required if not args.get(name)]
    if missing:
        problems.append(f"This run did not record {', '.join(missing)}, so its model cannot be rebuilt.")
    differences = recorded_differences(run, build_settings(args))
    if differences:
        problems.append("This run's recorded settings disagree, so the model that fits its checkpoint is unknown. "
                        + '; '.join(differences) + '.')
    return problems


def run_warnings(run: gc.RunResults) -> list[str]:
    """What the user should know about a usable run's result."""
    warnings = []
    differences = recorded_differences(run, CLIP_SETTINGS)
    if differences:
        warnings.append("Clip settings were recorded differently, so this prediction may not match the run's "
                        'evaluation. ' + '; '.join(differences) + '. The value from training is used.')
    args = gc.checkpoint_arguments(run)
    if not args.get('num_frames'):
        warnings.append(f'This run did not record how many frames it used, so {gc.InferenceConfig.num_frames} are used.')
    if args.get('mode') != 'reg':
        if not run.label_mapping:
            warnings.append('This run recorded no class names, so a prediction shows only a class number.')
        elif args.get('num_classes') and len(run.label_mapping) != int(args['num_classes']):
            warnings.append(f"This run recorded {len(run.label_mapping)} class names for {args['num_classes']} "
                            'classes, so a predicted name may be wrong.')
    return warnings


# ---------------------------------------------------------------------------
# Reading a prediction
# ---------------------------------------------------------------------------

@dataclass
class PredictionView:
    model: str
    video: str
    answer: str = ''
    confidence: str = ''
    expected_error: str = ''
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str = ''


def _finite(value: object) -> Optional[float]:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _present(value: object) -> bool:
    if value is None or value == '':
        return False
    return not (isinstance(value, float) and math.isnan(value))


def _error_model_fit(checkpoint_path: Optional[Path]) -> dict:
    """fit_info of the run's error model, or {} if it cannot be read."""
    found = find_error_model(checkpoint_path)
    data = _recorded_arguments(found)
    fit = data.get('fit_info')
    if not isinstance(fit, dict):
        return {}
    return {'method': data.get('method'), **fit}


def _clip_count(value: object) -> int:
    try:
        return max(1, int(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 1  # a run from before clip counts were recorded used one clip


def describe_expected_error(estimate: float, is_classifier: bool, fit: dict, test_clips: object) -> str:
    """Say only what the error model knows: how validation clips did, not this video's own chance of being wrong."""
    fitted, used = _clip_count(fit.get('test_clips')), _clip_count(test_clips)
    if fitted != used:
        return (f"Expected error: withheld. The run's error model was fitted on {fitted} clip(s) per video and this "
                f'prediction averages {used}, so its number does not apply.')
    amount = f'{estimate:.1%}' if is_classifier else f'{estimate:.4g}'
    clips = f"{fit['n_samples']} clips" if isinstance(fit.get('n_samples'), int) else ''
    if fit.get('method') == 'constant':
        counted = is_classifier and isinstance(fit.get('n_errors'), int) and isinstance(fit.get('n_samples'), int)
        reason = '; '.join(str(part) for part in ('' if counted else clips, fit.get('fallback_reason')) if part)
        if counted:  # the classifier's constant is smoothed, so it is not itself the share that was wrong
            stated = f"{fit['n_errors']} of {fit['n_samples']} validation clips were wrong, an estimate of {amount} after smoothing"
        elif is_classifier:
            stated = f'estimated at {amount}'
        else:
            stated = f'about {amount} absolute error, in target units'
        return (f'Expected error: {stated}. This is the run-wide validation rate, the same for every video'
                + (f' ({reason}).' if reason else '.'))
    count = f' ({clips})' if clips else ''
    if is_classifier:
        return f'Expected error: on validation clips with similar confidence, about {amount} were wrong{count}.'
    return f'Expected error: on similar validation clips, the absolute error was about {amount}, in target units{count}.'


# Explanations (F3): infer.py --explain writes explanations/<n>_<name>/explanation.json and its pictures.
EXPLAIN_OPTIONS = {'explain': True, 'explain_max': 1, 'explain_sanity': True}


@dataclass
class ExplanationView:
    folder: Path
    lines: list = field(default_factory=list)  # what to say, in order
    warnings: list = field(default_factory=list)
    sheet: Optional[Path] = None  # heatmap over each sampled frame
    curve: Optional[Path] = None  # drop in probability when each frame is hidden
    overlay: Optional[Path] = None  # the heatmap frames as a short video


METHOD_NAMES = {'gradcam_3d': 'Grad-CAM on the last 3D convolution', 'gradcam_2d_per_frame': 'Grad-CAM on each frame',
                'gradcam_2d_clip': 'Grad-CAM, one map for the clip', 'gradient_x_input': 'gradient x input'}


def read_explanation(out_dir: Path) -> Optional[ExplanationView]:
    """The first explanation infer.py --explain wrote under ``out_dir``, or None (with a reason in warnings when
    the file is there but unreadable)."""
    folders = sorted(p.parent for p in (Path(out_dir) / 'explanations').glob('*/explanation.json'))
    if not folders:
        return None
    folder = folders[0]
    view = ExplanationView(folder)
    try:
        record = json.loads((folder / 'explanation.json').read_text(encoding='utf-8'))
        occlusion = record['temporal_occlusion']
        first = (f"Explained class: {record['explained_class']} (the predicted class; {float(record['probability']):.0%} "
                 f"on the clip explained), by {METHOD_NAMES.get(record['method'], record['method'])}.")
        frame = occlusion['most_important_frame']
        second = (f"Most important of the {record['frames']} frames the model saw: frame {frame} (hiding it lowers the "
                  "answer most)." if frame else
                  f"No single frame of the {record['frames']} stands out: hiding any one barely changes the answer.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        view.warnings.append(f'The explanation could not be read: {exc}')
        return view
    view.lines.extend([first, second, *(str(n) for n in record.get('notes') or [])])
    if record.get('agrees_with_single_clip') is False:
        view.warnings.append(f"On the one clip explained, the model's top class is {record.get('single_clip_class')}; "
                             f"the prediction averages several clips or crops and says {record['explained_class']}. "
                             'The heatmap explains the prediction.')
    sanity = record.get('sanity_check')
    if isinstance(sanity, dict):
        status = sanity.get('status') or ('passed' if sanity.get('passed') else 'failed')
        r = sanity.get('rank_correlation')
        if status == 'passed':
            view.lines.append(f"Sanity check passed: randomly re-initialised models give different heatmaps (largest "
                              f"|rank correlation| {r}; the 0.5 cut-off is a rule of thumb).")
        elif status == 'inconclusive':
            view.warnings.append(f"Sanity check inconclusive: {sanity.get('reason') or 'a heatmap was blank'}.")
        else:
            view.warnings.append(f"Sanity check FAILED: a randomly re-initialised model gives a similar heatmap (|rank "
                                 f"correlation| {r}), so this heatmap mostly shows the picture, not what the model "
                                 'learned.')
    reliance = record.get('background_reliance')
    if isinstance(reliance, dict):
        ratio = reliance.get('ratio')
        if isinstance(ratio, (int, float)) and ratio == ratio:
            line = (f"Heatmap on the segmented subject: {float(reliance['subject_share']):.0%} of it, on "
                    f"{float(reliance['subject_area']):.0%} of the frame ({float(ratio):.2f}x a uniform map).")
            for key, what in (('centre_prior_ratio', 'A centred Gaussian heatmap gives'),
                              ('random_weights_ratio', 'A randomly re-initialised model gives')):
                base = reliance.get(key)
                if isinstance(base, (int, float)) and base == base:
                    line += f' {what} {float(base):.2f}x.'
            view.lines.append(line)
        else:
            view.warnings.append(f"No background-reliance score: {reliance.get('reason') or 'no usable mask'}.")
    view.lines.append('Red = where the output depends most. This shows what the model used, not that it is right.')
    files = record.get('files') or {}
    for attr, key in (('sheet', 'saliency_sheet'), ('curve', 'temporal_importance'), ('overlay', 'overlay')):
        path = folder / str(files.get(key, ''))
        if files.get(key) and path.is_file() and path.stat().st_size > 0:
            setattr(view, attr, path)
    return view


def summarise_prediction(results: gc.InferenceResults, run: gc.RunResults, video: Path) -> PredictionView:
    """What one video's predictions.csv says, with the model that said it."""
    view = PredictionView(model=describe_run(run), video=Path(video).name)
    view.notes.extend(results.warnings)
    frame = results.predictions
    if frame is None or frame.empty:
        view.error = 'The run finished but wrote no prediction.'
        for warning in results.warnings:
            view.error += f' {warning}'
        return view
    row = frame.iloc[0]
    is_classifier = 'predicted_label' in frame.columns or 'predicted_class' in frame.columns
    if is_classifier:
        label = row.get('predicted_label')
        view.answer = f"Predicted class: {label if _present(label) else row.get('predicted_class')}"
        confidence = _finite(row.get('confidence'))
        view.confidence = f'Confidence: {confidence:.1%}' if confidence is not None else 'Confidence: not available'
        view.notes.append(CONFIDENCE_NOTE)
    elif 'predicted_value' in frame.columns:
        value = _finite(row.get('predicted_value'))
        if value is None:
            view.error = f"The run wrote an unusable predicted value: {row.get('predicted_value')!r}"
            return view
        view.answer = f'Predicted value: {value:.4g}'
        view.confidence = 'Confidence: not available for a regression model'
    else:
        view.error = 'predictions.csv has no predicted class or value. Columns: ' + ', '.join(map(str, frame.columns))
        return view

    estimate = _finite(row.get('expected_error')) if 'expected_error' in frame.columns else None
    if estimate is not None:
        fit = _error_model_fit(run.checkpoint_path)
        view.expected_error = describe_expected_error(estimate, is_classifier, fit,
                                                      gc.checkpoint_arguments(run).get('test_clips'))
        if 'withheld' not in view.expected_error and fit.get('method') != 'constant':
            view.notes.append(EXPECTED_ERROR_NOTE)
    elif find_error_model(run.checkpoint_path) is not None:
        view.expected_error = ("Expected error: not available. This run's error model could not be used for this "
                               'prediction; the log gives the reason.')
    else:
        view.expected_error = 'Expected error: not available. This run has no error model (error_model.json).'
    return view


# What infer.py prints when it cannot honour a run's recorded options or error model.
_INFER_WARNING_STARTS = ('Ignoring error model', 'Ignoring unreadable error model', 'Warning: the error model',
                         'Ignoring the recorded')


def prediction_log_warnings(log: str) -> list[str]:
    """infer.py's warnings that change what a result means, so they reach the page and not only the log."""
    return [line.strip() for line in (log or '').splitlines() if line.strip().startswith(_INFER_WARNING_STARTS)]


_FAILURE_HINTS = (
    (r'out of memory', 'The GPU ran out of memory. Close other GPU jobs, including any training run, and try again.'),
    (r'no space left|not enough space|errno 28', 'The disk is full. Free some space and try again.'),
    (r"couldn't connect|connectionerror|connection error|max retries|localentrynotfound|offline mode|name resolution",
     'The model weights could not be downloaded or found. The first use needs a network connection.'),
    (r'size mismatch|missing key\(s\)|unexpected key\(s\)',
     "The checkpoint does not fit the model rebuilt from this run's recorded settings."),
)


def failure_hint(log: str) -> str:
    """A plain reason for the failures a user can do something about, or ''."""
    text = (log or '').lower()
    return next((hint for pattern, hint in _FAILURE_HINTS if re.search(pattern, text)), '')


# ---------------------------------------------------------------------------
# The track.py command line
# ---------------------------------------------------------------------------

def parse_prompts(text: object) -> list[str]:
    """Prompts typed with commas, semicolons or new lines between them."""
    parts = str(text or '').replace(';', ',').replace('\n', ',').split(',')
    try:
        return clean_prompts(parts)
    except ValueError:
        return []


def default_track_score(detector: str) -> float:
    """The score a box needs to start a track when track.py gets no threshold flags."""
    return round(TRACK_DEFAULTS[detector]['track_high_thresh'] + 0.1, 4)


@dataclass
class TrackConfig:
    video: Optional[Path] = None
    prompts: list[str] = field(default_factory=list)
    out: Optional[Path] = None
    detector: str = 'grounding_dino'
    every_n_frames: int = 1
    # Score a box needs to start a track. None = track.py's own defaults.
    track_score: Optional[float] = None
    detector_model: Optional[Path] = None
    # "More tracking options" (G1): {key: value} for desktop/cli_options.TRACK_OPTIONS. A value set there replaces what
    # the page's own controls chose for the same flag.
    options: dict = field(default_factory=dict)


def threshold_flags(detector: str, score: Optional[float]) -> list[str]:
    """One sensitivity setting -> the track.py flags that make it take effect.

    A box only starts a track if it survives every gate below it, so lowering
    --new_track_thresh alone would change nothing: track.py keeps the first gates
    at their defaults. Those gates move down with the setting and are never raised.
    """
    if score is None or round(float(score), 4) == default_track_score(detector):
        return []
    score = round(float(score), 4)
    defaults = DETECTOR_DEFAULTS[detector]
    flags = ['--new_track_thresh', str(score)]
    if score < TRACK_DEFAULTS[detector]['track_high_thresh']:
        flags += ['--track_high_thresh', str(score)]
    if score < defaults['box_threshold']:
        flags += ['--box_threshold', str(score)]
    if defaults['text_threshold'] is not None and score < defaults['text_threshold']:
        flags += ['--text_threshold', str(score)]
    return flags


def build_track_argv(cfg: TrackConfig) -> list[str]:
    """Translate a TrackConfig into track.py's arguments. --save_video is always on."""
    if cfg.video is None or cfg.out is None or not cfg.prompts:
        raise ValueError('A video, at least one prompt and an output folder are all required.')
    argv = ['--video', str(cfg.video), '--out', str(cfg.out), '--detector', cfg.detector,
            '--every_n_frames', str(int(cfg.every_n_frames)), '--save_video']
    # --prompt=value, so a prompt that starts with '-' is not taken for a flag.
    argv += [f'--prompt={prompt}' for prompt in cfg.prompts]
    if cfg.detector == 'pet_fasterrcnn':
        if cfg.detector_model is None:
            raise ValueError('Choose a trained cat checkpoint first.')
        argv += ['--detector_model', str(cfg.detector_model), '--batch_size', '1']
    argv += threshold_flags(cfg.detector, cfg.track_score)
    extra = co.options_argv(co.TRACK_OPTIONS, cfg.options or {})
    if (cfg.options or {}).get('video_dir'):  # --video and --video_dir exclude each other
        argv = argv[2:]
    return co.merge_flags(argv, extra) if extra else argv


def validate_track_config(cfg: TrackConfig) -> list[str]:
    """The checks that keep a bad setting from loading a detector first."""
    issues: list[str] = []
    values, problems = co.coerce_values(co.TRACK_OPTIONS, cfg.options or {})
    issues += problems
    folder = values.get('video_dir')
    if folder:
        if not Path(folder).expanduser().is_dir():
            issues.append(f'Folder not found: {folder}')
    else:
        check = check_video(cfg.video)
        if not check.ok:
            issues.append(check.error)
    if not cfg.prompts:
        issues.append('Type at least one thing to find, such as: person, car')
    elif cfg.detector == 'grounding_dino':
        try:
            check_grounding_dino_prompts(cfg.prompts)
        except ValueError as exc:
            issues.append(str(exc))
    elif cfg.detector == 'dfine':
        try:
            check_coco_prompts(cfg.prompts)
        except ValueError as exc:
            issues.append(str(exc).replace('Use --detector grounding_dino or owlv2', 'Choose Grounding DINO or OWLv2'))
    if cfg.detector not in DEFAULT_MODELS:
        issues.append(f'Unknown detector: {cfg.detector}')
    for key in ('batch_size', 'track_buffer'):
        if values.get(key, 1) < 1:
            issues.append(f'{co.by_key(co.TRACK_OPTIONS)[key].label} must be at least 1.')
    if cfg.detector == 'pet_fasterrcnn':
        if cfg.detector_model is None or not Path(cfg.detector_model).is_file():
            issues.append('Paste the path to your trained cat checkpoint (best.pt).')
        if any(p.lower() != 'cat' for p in cfg.prompts):
            issues.append('The trained cat detector supports only the prompt cat.')
    if int(cfg.every_n_frames) < 1:
        issues.append('The frames step must be 1 or more.')
    if cfg.track_score is not None and not 0 < float(cfg.track_score) <= 1:
        issues.append('The score threshold must be above 0 and at most 1.')
    if cfg.out is None or not str(cfg.out).strip():
        issues.append('Choose an output folder.')
    return issues


def timestamped_folder(base: Path) -> Path:
    return Path(base) / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"


def new_output_folder(base: Path) -> Path:
    """Under the Run page's output folder. gc.list_runs never mistakes it for a run."""
    return timestamped_folder(Path(base) / 'analyse-video')


# ---------------------------------------------------------------------------
# Reading a tracking result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrackedLabel:
    name: str
    count: int
    first_seen_s: Optional[float]
    last_seen_s: Optional[float]

    @property
    def row(self) -> tuple[str, str, str, str]:
        return self.name, str(self.count), format_seconds(self.first_seen_s), format_seconds(self.last_seen_s)


@dataclass
class TrackResults:
    video_dir: Path
    video: str = ''
    model: str = ''
    labels: list[TrackedLabel] = field(default_factory=list)
    num_frames: Optional[int] = None
    every_n_frames: Optional[int] = None
    overlay: Optional[Path] = None
    no_tracks_message: str = ''
    error: str = ''
    trained_detector: bool = False
    detector: str = ""  # the detector track.py actually used (track_arguments.json)

    @property
    def total_tracks(self) -> int:
        return sum(label.count for label in self.labels)


def format_seconds(seconds: Optional[float]) -> str:
    return '-' if seconds is None else f'{seconds:.1f} s'


def _read_json_object(path: Path) -> tuple[Optional[dict], str]:
    try:
        value = json.loads(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        return None, f'{path.name} is missing.'
    except (OSError, ValueError) as exc:
        return None, f'{path.name} could not be read: {exc}'
    if not isinstance(value, dict):
        return None, f'{path.name} is not a JSON object.'
    return value, ''


def _parse_label(name: str, entry: object) -> TrackedLabel:
    if not isinstance(entry, dict):
        raise ValueError(f'the entry for {name!r} is not an object')
    count = entry.get('count')
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f'the count for {name!r} is not a number of tracks: {count!r}')
    times = []
    for key in ('first_seen_s', 'last_seen_s'):
        value = entry.get(key)
        if value is not None and _finite(value) is None:
            raise ValueError(f'{key} for {name!r} is not a time: {value!r}')
        times.append(None if value is None else float(value))
    return TrackedLabel(str(name), count, times[0], times[1])


def _detector_used(out: Path, requested: Optional[str]) -> tuple[str, Optional[float], Optional[float]]:
    """(model that ran, score that starts a track, lowest score it keeps), from track_arguments.json."""
    record, _ = _read_json_object(out / 'track_arguments.json')
    record = record or {}
    resolved = record.get('detector_resolved') if isinstance(record.get('detector_resolved'), dict) else {}
    model_id = record.get('detector_model') or resolved.get('model_id')
    if not model_id:
        model_id = detector_by_key(requested).model_id if requested in DEFAULT_MODELS else 'the chosen detector'
    text = f'{model_id} + ByteTrack'
    extras = [str(v) for v in (record.get('detector_licence'), resolved.get('device')) if v]
    if extras:
        text += f" ({', '.join(extras)})"
    return text, _finite(record.get('new_track_thresh')), _finite(record.get('box_threshold'))


def _detected_boxes(video_dir: Path, size_limit: int = 64_000_000) -> tuple[Optional[int], Optional[float]]:
    """(boxes, best score) in detections.json, or (None, None) if unavailable or very large."""
    path = video_dir / 'detections.json'
    try:
        if path.stat().st_size > size_limit:
            return None, None
        frames = json.loads(path.read_text(encoding='utf-8-sig'))['frames']
        scores = [float(d['score']) for frame in frames for d in frame['detections']]
    except (OSError, ValueError, KeyError, TypeError):
        return None, None
    return len(scores), max(scores) if scores else None


def no_tracks_message(video_dir: Path, track_score: Optional[float], box_threshold: Optional[float] = None) -> str:
    """Why nothing was tracked, and advice that would change it. An empty result is not a failure."""
    boxes, best = _detected_boxes(video_dir)
    if boxes and track_score is not None:
        found = f'No tracks found. The detector returned {boxes} box(es), best score {best:.2f}'
        if best < track_score:
            reachable = max(0.01, math.floor(best * 100) / 100)  # rounded down, so the box still clears it
            return (f'{found}, and starting a track needs a score of at least {track_score:.2f}. Set the score '
                    f'threshold to {reachable:.2f} or lower, or try a different prompt.')
        return (f'{found}, which is enough to start a track at {track_score:.2f}, but none was found again on the next '
                'frame looked at: it appeared once, or moved too far between frames. A lower threshold will not help. '
                'Use a frames step of 1, or try a different prompt.')
    if boxes == 0:
        below = f' (below {box_threshold:.2f}, the lowest score kept)' if box_threshold is not None else ''
        return (f'No tracks found. The detector returned no boxes in the frames it looked at. Try a lower score '
                f'threshold{below} or a different prompt.')
    return 'No tracks found. Try a lower score threshold or a different prompt.'


def read_track_results(out: Path, video: Path, requested_detector: Optional[str] = None) -> TrackResults:
    """Read what one successful track.py run wrote for one video. Never raises on bad files."""
    out = Path(out)
    video_dir = out / Path(video).stem  # track.py: <out>/<video stem>/ for a single --video
    results = TrackResults(video_dir=video_dir, video=Path(video).name)
    record, _ = _read_json_object(out / 'track_arguments.json')
    results.trained_detector = bool(record and record.get('detector') == 'pet_fasterrcnn')
    results.detector = str(record.get('detector') or '') if record else ''
    results.model, track_score, box_threshold = _detector_used(out, requested_detector)
    summary, problem = _read_json_object(video_dir / 'summary.json')
    if summary is None:
        results.error = f'Tracking finished but its result could not be used: {problem}'
        return results
    labels = summary.get('labels')
    if not isinstance(labels, dict):
        results.error = 'Tracking finished but its result could not be used: summary.json has no labels.'
        return results
    try:
        results.labels = [_parse_label(name, entry) for name, entry in labels.items()]
    except ValueError as exc:
        results.error = f'Tracking finished but its result could not be used: in summary.json, {exc}.'
        return results
    for name in ('num_frames', 'every_n_frames'):
        value = summary.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            setattr(results, name, value)
    overlay = video_dir / 'overlay.mp4'
    results.overlay = overlay if overlay.is_file() and overlay.stat().st_size > 0 else None
    if results.total_tracks == 0:
        results.no_tracks_message = no_tracks_message(video_dir, track_score, box_threshold)
    return results


def frames_note(results: TrackResults) -> str:
    if results.num_frames is None:
        return ''
    step = results.every_n_frames or 1
    looked_at = math.ceil(results.num_frames / step)
    return f'Looked at {looked_at} of {results.num_frames} frames (every {step}).'


def last_log_lines(text: str, count: int = 8) -> str:
    """The end of a log, for a run that failed."""
    lines = [line.rstrip() for line in (text or '').splitlines() if line.strip()]
    return '\n'.join(lines[-count:])



# ---------------------------------------------------------------------------
# Segment (V1c): the segment.py command line and its result
# ---------------------------------------------------------------------------

SEGMENT_DETECTORS = (
    ('auto', 'Automatic (D-FINE for everyday objects, else Grounding DINO)'),
    ('grounding_dino', 'Grounding DINO'),
    ('owlv2', 'OWLv2'),
    ('dfine', 'D-FINE (everyday objects)'),
)
SAM_DOWNLOAD_GB = 0.18
SEGMENT_LONG_FRAMES = 1500  # more frames than this to segment: the page suggests a frames step or a frame limit
SEGMENT_NOTE = ('SAM 2.1 follows the objects you mark on one frame forward to the end of the video. It does not find '
                'new objects later, an object can drift to a look-alike, and masks can overlap.')
POINTS_HELP = ('Points in video pixels: x,y,+ on the object, x,y,- not on it, separated by ";". Pick points fills '
               'this when you click the preview.')


def segment_detector_key(label: str) -> str:
    for key, text in SEGMENT_DETECTORS:
        if text == label:
            return key
    raise ValueError(f'Unknown detector: {label}')


def segment_detector_label(key: str) -> str:
    return dict(SEGMENT_DETECTORS)[key]


def parse_points(text: object) -> tuple[list[tuple[float, float, int]], list[str]]:
    """Points typed as `x,y,+` (on the object) or `x,y,-` (not on it), separated by `;` or new lines. `1`/`0` work
    for the sign too. Returns (points, problems)."""
    points, problems = [], []
    for part in str(text or '').replace('\n', ';').split(';'):
        part = part.strip()
        if not part:
            continue
        fields = [f.strip() for f in part.replace(' ', ',').split(',') if f.strip()]
        sign = {'+': 1, '1': 1, '-': 0, '0': 0}.get(fields[2]) if len(fields) == 3 else None
        try:
            x, y = float(fields[0]), float(fields[1])
        except (ValueError, IndexError):
            x = y = float('nan')
        if sign is None or not (math.isfinite(x) and math.isfinite(y)):
            problems.append(f'Point "{part}": write x,y,+ or x,y,- (for example 320,180,+).')
            continue
        points.append((x, y, sign))
    return points, problems


def format_points(points) -> str:
    return '; '.join(f'{x:g},{y:g},{"+" if int(lab) == 1 else "-"}' for x, y, lab in points)


def parse_box(text: object) -> tuple[Optional[tuple], str]:
    """`x1,y1,x2,y2` or blank. Returns (box or None, problem)."""
    cleaned = str(text or '').strip()
    if not cleaned:
        return None, ''
    fields = [f for f in cleaned.replace(' ', ',').split(',') if f.strip()]
    try:
        box = tuple(float(f) for f in fields)
    except ValueError:
        box = ()
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        return None, 'Box: write x1,y1,x2,y2 in video pixels, or leave it blank.'
    return box, ''


def display_to_video(x: float, y: float, shown_w: float, shown_h: float, video_w: int, video_h: int
                     ) -> Optional[tuple[float, float]]:
    """A click at (x, y) on the preview image shown at shown_w x shown_h -> the same spot in video pixels, or None
    outside the image. The preview fills its image item exactly (no letterbox), so the mapping is a plain scale."""
    if shown_w <= 0 or shown_h <= 0 or not (0 <= x < shown_w and 0 <= y < shown_h):
        return None
    vx = min(video_w - 1, max(0.0, x * video_w / shown_w))
    vy = min(video_h - 1, max(0.0, y * video_h / shown_h))
    return round(vx, 1), round(vy, 1)


def snap_prompt_frame(frame_index: int, step: int) -> int:
    """The sampled frame at or before `frame_index` (segment.py refuses a prompt frame that is not sampled)."""
    step = max(1, int(step))
    return max(0, int(frame_index)) // step * step


def video_size(path: Path) -> Optional[tuple[int, int, int, float]]:
    """(width, height, frame count, fps) from the container, or None."""
    import cv2
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        return (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
                int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0), float(capture.get(cv2.CAP_PROP_FPS) or 0.0))
    finally:
        capture.release()


@dataclass
class SegmentConfig:
    video: Optional[Path] = None
    out: Optional[Path] = None
    points: list = field(default_factory=list)  # (x, y, 1|0) in video pixels
    box: Optional[tuple] = None
    prompts: list[str] = field(default_factory=list)
    prompt_frame: int = 0
    detector: str = 'auto'
    every_n_frames: int = 1
    max_frames: Optional[int] = None  # None or 0: to the end
    save_video: bool = True
    options: dict = field(default_factory=dict)  # desktop/cli_options.SEGMENT_OPTIONS


def build_segment_argv(cfg: SegmentConfig) -> list[str]:
    """Translate a SegmentConfig into segment.py's arguments."""
    if cfg.video is None or cfg.out is None or not (cfg.points or cfg.box is not None or cfg.prompts):
        raise ValueError('A video, an output folder and something to segment (points, a box or words) are required.')
    argv = ['--video', str(cfg.video), '--out', str(cfg.out), '--prompt_frame', str(int(cfg.prompt_frame)),
            '--every_n_frames', str(int(cfg.every_n_frames))]
    for x, y, lab in cfg.points:
        argv += ['--point', f'{x:g}', f'{y:g}', str(int(lab))]
    if cfg.box is not None:
        argv += ['--box', *(f'{v:g}' for v in cfg.box)]
    argv += [f'--prompt={prompt}' for prompt in cfg.prompts]
    if cfg.prompts or cfg.detector != 'auto':
        argv += ['--detector', cfg.detector]
    if cfg.max_frames:
        argv += ['--max_frames', str(int(cfg.max_frames))]
    if cfg.save_video:
        argv.append('--save_video')
    extra = co.options_argv(co.SEGMENT_OPTIONS, cfg.options or {})
    return co.merge_flags(argv, extra) if extra else argv


def validate_segment_config(cfg: SegmentConfig) -> list[str]:
    """The checks that keep a bad setting from loading SAM 2 first."""
    issues: list[str] = []
    values, problems = co.coerce_values(co.SEGMENT_OPTIONS, cfg.options or {})
    issues += problems
    check = check_video(cfg.video)
    if not check.ok:
        issues.append(check.error)
    if not (cfg.points or cfg.box is not None or cfg.prompts):
        issues.append('Mark the object first: click on it in the preview (Pick points), type a box, or type words '
                      'such as: dog')
    if cfg.points and cfg.box is None and not any(int(lab) == 1 for _, _, lab in cfg.points):
        issues.append('Add at least one point ON the object (+), or a box.')
    step = int(cfg.every_n_frames)
    if step < 1:
        issues.append('The frames step must be 1 or more.')
    elif int(cfg.prompt_frame) < 0 or int(cfg.prompt_frame) % step:
        issues.append(f'The prompt frame must be a multiple of the frames step ({step}); '
                      f'{snap_prompt_frame(cfg.prompt_frame, step)} is the sampled frame before it.')
    if cfg.max_frames is not None and int(cfg.max_frames) < 0:
        issues.append('Max frames must be 0 (to the end) or more.')
    if cfg.prompts and cfg.detector == 'dfine':
        try:
            check_coco_prompts(cfg.prompts)
        except ValueError as exc:
            issues.append(str(exc).replace('Use --detector grounding_dino or owlv2', 'Choose Grounding DINO or OWLv2'))
    if cfg.prompts and cfg.detector == 'grounding_dino':
        try:
            check_grounding_dino_prompts(cfg.prompts)
        except ValueError as exc:
            issues.append(str(exc))
    size = video_size(check.path) if check.ok else None
    if size is not None and size[0] and size[1] and (cfg.points or cfg.box is not None):
        from spatial.segment import check_points_and_box
        issues += [p[0].upper() + p[1:] + '.' for p in check_points_and_box(cfg.points, cfg.box, size[0], size[1])]
    if size is not None and size[2] and int(cfg.prompt_frame) >= size[2]:
        issues.append(f'The prompt frame {cfg.prompt_frame} is past the end of the video ({size[2]} frames).')
    if values.get('max_objects', 1) < 1:
        issues.append(f'{co.by_key(co.SEGMENT_OPTIONS)["max_objects"].label} must be at least 1.')
    if values.get('min_area_px', 0) < 0:
        issues.append(f'{co.by_key(co.SEGMENT_OPTIONS)["min_area_px"].label} must be 0 or more.')
    if cfg.out is None or not str(cfg.out).strip():
        issues.append('Choose an output folder.')
    return issues


def frames_to_segment(total_frames: int, prompt_frame: int, step: int, max_frames: Optional[int]) -> int:
    if total_frames <= 0:
        return 0
    n = max(0, math.ceil((total_frames - prompt_frame) / max(1, step)))
    return min(n, max_frames) if max_frames else n


def segment_length_warning(total_frames: int, prompt_frame: int, step: int, max_frames: Optional[int]) -> str:
    """A long run is announced before it starts, with a frames step or a frame limit suggested."""
    n = frames_to_segment(total_frames, prompt_frame, step, max_frames)
    if n <= SEGMENT_LONG_FRAMES:
        return ''
    return (f'This would segment {n} frames, which takes a long time and holds the GPU. Consider a frames step of '
            '2-4, or a frame limit (Max frames).')


def sam_is_cached(model_id: str = '') -> bool:
    from spatial.segment import DEFAULT_SAM_MODEL
    return detector_is_cached(model_id or DEFAULT_SAM_MODEL)


def segment_button_label() -> str:
    return 'Segment' if sam_is_cached() else f'Download about {SAM_DOWNLOAD_GB} GB, then segment'


def segment_loading_message(detector: str, uses_words: bool) -> str:
    from spatial.segment import DEFAULT_SAM_MODEL
    download = '' if sam_is_cached() else f'This first run downloads SAM 2.1 (about {SAM_DOWNLOAD_GB} GB). '
    words = (f'First the detector looks for the words on the prompt frame ({segment_detector_label(detector)}). '
             if uses_words else '')
    return f'{words}Loading {DEFAULT_SAM_MODEL} and segmenting. {download}segment.py reports progress every 25 frames.\n'


@dataclass(frozen=True)
class SegmentedObject:
    obj_id: int
    label: str
    source: str
    frames_present: int
    frames_segmented: int
    first_present_s: Optional[float]
    last_present_s: Optional[float]
    mean_area_frac: float

    @property
    def row(self) -> tuple[str, ...]:
        source = 'your points/box' if self.source == 'manual' else 'detector box'
        return (f'{self.label} #{self.obj_id}', source, f'{self.frames_present} of {self.frames_segmented}',
                format_seconds(self.first_present_s), format_seconds(self.last_present_s),
                f'{self.mean_area_frac:.1%}')


@dataclass
class SegmentResults:
    video_dir: Path
    video: str = ''
    objects: list[SegmentedObject] = field(default_factory=list)
    frames_segmented: int = 0
    every_n_frames: int = 1
    prompt_frame: int = 0
    max_count: int = 0
    count_meaning: str = ''
    caveats: list[str] = field(default_factory=list)
    model: str = ''
    detector: str = ''
    overlay: Optional[Path] = None
    stats_csv: Optional[Path] = None
    no_objects_message: str = ''
    peak_gpu_gb: Optional[float] = None
    sam_ran: bool = True  # False when no object was found to segment, so SAM 2 never loaded
    error: str = ''


def read_segment_results(out: Path, video: Path) -> SegmentResults:
    """Read what one successful segment.py run wrote. Never raises on bad files."""
    vdir = Path(out) / Path(video).stem
    results = SegmentResults(video_dir=vdir, video=Path(video).name)
    summary, problem = _read_json_object(vdir / 'summary.json')
    if summary is None:
        results.error = f'Segmentation finished but its result could not be used: {problem}'
        return results
    objects = summary.get('objects')
    if not isinstance(objects, list):
        results.error = 'Segmentation finished but its result could not be used: summary.json has no objects.'
        return results
    try:
        for o in objects:
            results.objects.append(SegmentedObject(
                int(o['object_id']), str(o.get('label', 'object')), str(o.get('source', '')),
                int(o['frames_present']), int(o['frames_segmented']),
                None if o.get('first_present_s') is None else float(o['first_present_s']),
                None if o.get('last_present_s') is None else float(o['last_present_s']),
                float(o.get('mean_area_frac') or 0.0)))
    except (KeyError, TypeError, ValueError) as exc:
        results.error = f'Segmentation finished but its result could not be used: an object entry is malformed ({exc}).'
        return results
    for name in ('frames_segmented', 'every_n_frames', 'prompt_frame', 'max_count'):
        value = summary.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            setattr(results, name, value)
    results.count_meaning = str(summary.get('count_meaning') or '')
    results.caveats = [str(c) for c in summary.get('caveats') or []]
    results.no_objects_message = str(summary.get('no_objects_message') or '')
    results.peak_gpu_gb = _finite(summary.get('peak_gpu_gb'))
    seg = summary.get('segmenter') if isinstance(summary.get('segmenter'), dict) else {}
    results.sam_ran = seg.get('name') != 'not run'
    model = summary.get('model') or seg.get('model_id') or 'SAM 2.1'
    extras = [str(v) for v in (summary.get('model_licence') or seg.get('licence'), seg.get('device')) if v]
    results.model = f"{model} ({', '.join(extras)})" if extras else str(model)
    det = summary.get('detector') if isinstance(summary.get('detector'), dict) else None
    if det:
        results.detector = str(det.get('model_id') or det.get('name') or '')
    overlay = vdir / 'overlay.mp4'
    results.overlay = overlay if overlay.is_file() and overlay.stat().st_size > 0 else None
    stats = vdir / 'mask_stats.csv'
    results.stats_csv = stats if stats.is_file() else None
    return results


def segment_frames_note(results: SegmentResults) -> str:
    step = results.every_n_frames or 1
    every = f', every {step}' if step > 1 else ''
    return (f'Segmented {results.frames_segmented} frame(s) from frame {results.prompt_frame} on{every}; at most '
            f'{results.max_count} of the marked objects were visible at once '
            f'({results.count_meaning or "prompted objects visible on a frame"}).')


# ---------------------------------------------------------------------------
# Ask (V1d): the ask.py command line and its answer
# ---------------------------------------------------------------------------

ASK_MODELS = (
    ('auto', 'Automatic (Qwen3.5-2B on a GPU, Qwen3.5-0.8B on the CPU)'),
    ('Qwen3.5-2B', 'Qwen3.5-2B (better answers)'),
    ('Qwen3.5-0.8B', 'Qwen3.5-0.8B (smaller and faster)'),
)
ASK_NOTE = ('A local vision-language model (Qwen3.5, Apache-2.0) looks at a few frames of the video and answers in '
            'words. Its answer is model output, not a measured result: it can be wrong or invented, so the frames '
            'the model saw are shown with it.')
ASK_HOW_MANY = ('For "how many" questions use Find, track and count: it counts objects with a detector and a tracker. '
                'This model only estimates from the frames it saw.')
ASK_MAX_FRAMES = 64


def ask_model_key(label: str) -> str:
    for key, text in ASK_MODELS:
        if text == label:
            return key
    raise ValueError(f'Unknown model: {label}')


def ask_model_label(key: str) -> str:
    return dict(ASK_MODELS)[key]


def ask_question_hint(question: object) -> str:
    from spatial.ask import is_how_many
    return ASK_HOW_MANY if is_how_many(str(question or '')) else ''


@dataclass
class ChapterConfig:
    video: Optional[Path] = None
    out: Optional[Path] = None
    options: dict = field(default_factory=dict)  # desktop/cli_options.CHAPTER_OPTIONS


def build_chapter_argv(cfg: ChapterConfig) -> list[str]:
    if cfg.video is None or cfg.out is None:
        raise ValueError('A video and an output folder are required.')
    return ['--video', str(cfg.video), '--out', str(cfg.out), *co.options_argv(co.CHAPTER_OPTIONS, cfg.options or {})]


def validate_chapter_config(cfg: ChapterConfig) -> list[str]:
    """chapters.py's checks (chapters.check_args), before anything starts."""
    values, issues = co.coerce_values(co.CHAPTER_OPTIONS, cfg.options or {})
    check = check_video(cfg.video)
    if not check.ok:
        issues.append(check.error)
    if issues:
        return issues
    by = co.by_key(co.CHAPTER_OPTIONS)
    values = {key: opt.default if values.get(key) is None else values[key]
              for key, opt in by.items()}  # unset controls keep their defaults
    if not 0 < float(values['sample_fps']) <= 30:  # also refuses nan
        issues.append('Frames compared per second: above 0 and at most 30.')
    threshold = values.get('threshold')
    if threshold is not None and not 0 < float(threshold) <= 1:
        issues.append('Change that counts as a cut: above 0 and at most 1 (or blank for automatic).')
    shortest = float(values['min_chapter_sec'])
    if not math.isfinite(shortest) or shortest < 0:
        issues.append('Shortest chapter: a number of seconds, 0 or more.')
    timeline = values.get('timeline')
    if timeline:
        from analysis.event_export import detect_source
        try:
            if detect_source(Path(timeline).expanduser()) != 'timeline':
                raise ValueError
        except ValueError:
            issues.append('Label with a timeline run: choose the folder a timeline run wrote (segments.csv and '
                          'timeline_run.json).')
    return issues


@dataclass
class ChapterResults:
    out: Path
    chapters: list = field(default_factory=list)  # dicts from chapters.json
    lines: list = field(default_factory=list)
    sheet: Optional[Path] = None
    error: str = ''


def _clock(seconds: float) -> str:
    seconds = int(round(float(seconds)))
    return f'{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}' if seconds >= 3600 else \
        f'{seconds // 60}:{seconds % 60:02d}'


def chapter_line(c: dict) -> str:
    text = f"{c['chapter']}.  {_clock(c['start_sec'])} - {_clock(c['end_sec'])}  ({float(c['duration_sec']):.1f} s)"
    if c.get('label'):
        text += f"  {c['label']} ({float(c.get('label_share') or 0):.0%} of it)"
    return text


def read_chapter_results(out: Path) -> ChapterResults:
    """What one chapters.py run wrote. Never raises on bad files."""
    results = ChapterResults(Path(out))
    record, problem = _read_json_object(Path(out) / 'chapters.json')
    if record is None:
        results.error = f'Chapters finished but its result could not be used: {problem}'
        return results
    try:
        results.chapters = [dict(c) for c in record['chapters']]
        for c in results.chapters:
            chapter_line(c)
        auto = 'automatic' if record.get('threshold_auto') else 'yours'
        results.lines.append(f"{len(results.chapters)} chapter(s) in {_clock(record['duration_sec'])}: "
                             f"{record['cuts_kept']} cut(s) kept of {record['cuts_found']} found (change threshold "
                             f"{float(record['threshold']):.2f}, {auto}).")
    except (KeyError, TypeError, ValueError) as exc:
        results.error = f'Chapters finished but chapters.json could not be read: {exc}'
        results.chapters = []
        return results
    results.lines.append('Cuts are measured from colour changes between frames (no model). Cuts between shots of '
                         'similar colours (slide changes, black-and-white footage) and slow fades can be missed.')
    near = record.get('near_misses') or 0
    if near and record.get('threshold_auto'):
        results.lines.append(f'{near} change(s) came close to the automatic threshold but were not counted: set a lower '
                             'threshold to include them (distances.csv lists every change).')
    if record.get('labels_kind') == 'model_output':
        results.lines.append('Labels are your model\'s timeline predictions (model output), not checked results.')
        if record.get('timeline_match') == 'file name':
            results.lines.append('The timeline run recorded this video under another path; it was matched by file '
                                 'name. Check it is the same video.')
    elif record.get('timeline'):
        results.lines.append('The timeline run has no segments of this video, so the chapters are not labelled.')
    sheet = Path(out) / 'summary_sheet.png'
    results.sheet = sheet if sheet.is_file() and sheet.stat().st_size > 0 else None
    return results


@dataclass
class AskConfig:
    video: Optional[Path] = None
    out: Optional[Path] = None
    question: str = ''
    num_frames: int = 16
    start_s: Optional[float] = None  # None: from the start
    end_s: Optional[float] = None  # None: to the end
    model: str = 'auto'  # a key of ASK_MODELS
    options: dict = field(default_factory=dict)  # desktop/cli_options.ASK_OPTIONS


def _ask_question(text: object) -> str:
    return ' '.join(str(text or '').split())


def build_ask_argv(cfg: AskConfig) -> list[str]:
    """Translate an AskConfig into ask.py's arguments. The question is passed as --question=..., so a question that
    starts with a dash is not taken for a flag."""
    question = _ask_question(cfg.question)
    if cfg.video is None or cfg.out is None or not question:
        raise ValueError('A video, an output folder and a question are required.')
    argv = ['--video', str(cfg.video), '--out', str(cfg.out), f'--question={question}',
            '--num_frames', str(int(cfg.num_frames))]
    if cfg.start_s is not None:
        argv += ['--start_s', f'{float(cfg.start_s):g}']
    if cfg.end_s is not None:
        argv += ['--end_s', f'{float(cfg.end_s):g}']
    if cfg.model and cfg.model != 'auto':
        argv += ['--model', cfg.model]
    extra = co.options_argv(co.ASK_OPTIONS, cfg.options or {})
    return co.merge_flags(argv, extra) if extra else argv


def ask_sampling(cfg: AskConfig):
    """The frames ask.py would show the model (spatial.ask.SamplePlan), or (None, why not)."""
    from spatial.ask import sample_pairs
    check = check_video(cfg.video)
    size = video_size(check.path) if check.ok else None
    if size is None or not size[2] or size[3] <= 0:
        return None, ''
    try:
        return sample_pairs(size[2], size[3], int(cfg.num_frames), cfg.start_s, cfg.end_s), ''
    except ValueError as exc:
        return None, str(exc)


def ask_density_note(cfg: AskConfig) -> str:
    """Said before the run: how many frames the model will see and how far apart."""
    plan, problem = ask_sampling(cfg)
    if plan is None:
        return problem
    return (f'The model will see {len(plan.indices)} frames ({plan.positions} pairs, {plan.density_text()}) from '
            f'{plan.start_frame / plan.fps:.1f} s to {plan.end_frame / plan.fps:.1f} s.')


def validate_ask_config(cfg: AskConfig) -> list[str]:
    """The checks that keep a bad setting from loading the model first."""
    issues: list[str] = []
    values, problems = co.coerce_values(co.ASK_OPTIONS, cfg.options or {})
    issues += problems
    check = check_video(cfg.video)
    if not check.ok:
        issues.append(check.error)
    if not _ask_question(cfg.question):
        issues.append('Type a question, such as: What is the person cooking?')
    n = int(cfg.num_frames)
    if n < 2 or n % 2 or n > ASK_MAX_FRAMES:
        issues.append(f'Frames must be an even number from 2 to {ASK_MAX_FRAMES}: the model reads frames in pairs.')
    for name, value in (('From', cfg.start_s), ('To', cfg.end_s)):
        if value is not None and value < 0:
            issues.append(f'{name} (seconds) must be 0 or more.')
    if cfg.start_s is not None and cfg.end_s is not None and cfg.end_s <= cfg.start_s:
        issues.append('The window must end after it starts.')
    elif check.ok and not issues:
        plan, problem = ask_sampling(cfg)
        if plan is None and problem:
            issues.append(problem[0].upper() + problem[1:] + '.')
    if values.get('pair_gap_s', 0.5) <= 0:
        issues.append(f'{co.by_key(co.ASK_OPTIONS)["pair_gap_s"].label} must be more than 0.')
    if values.get('frame_tokens', 256) < 16:
        issues.append(f'{co.by_key(co.ASK_OPTIONS)["frame_tokens"].label} must be at least 16.')
    if values.get('max_new_tokens', 256) < 1:
        issues.append(f'{co.by_key(co.ASK_OPTIONS)["max_new_tokens"].label} must be at least 1.')
    if values.get('max_gpu_gb', 5.5) <= 0:
        issues.append(f'{co.by_key(co.ASK_OPTIONS)["max_gpu_gb"].label} must be more than 0.')
    if (cfg.model == 'Qwen3.5-2B' and values.get('device') == 'cpu' and not values.get('allow_large_on_cpu')):
        issues.append('Qwen3.5-2B is too slow and large for the CPU: choose Qwen3.5-0.8B, a GPU, or tick '
                      f'"{co.by_key(co.ASK_OPTIONS)["allow_large_on_cpu"].label}".')
    if cfg.out is None or not str(cfg.out).strip():
        issues.append('Choose an output folder.')
    return issues


def ask_model_ready(name: str) -> bool:
    """A complete local folder (DEEPTUNE_LOCAL_MODELS) or the Hugging Face cache holds the model."""
    from spatial import ask as sask
    return sask.local_model_ready(sask.LOCAL_MODELS_DIR / name) or detector_is_cached(sask.HUB_MODELS[name])


def _ask_models_for(key: str) -> tuple[str, ...]:
    from spatial.ask import LARGE, SMALL
    return (LARGE, SMALL) if key in ('auto', LARGE) else (SMALL,)


def ask_download_gb(key: str) -> float:
    from spatial.ask import WEIGHT_GB
    return round(sum(WEIGHT_GB[name] for name in _ask_models_for(key) if not ask_model_ready(name)), 1)


def ask_button_label(key: str) -> str:
    gb = ask_download_gb(key)
    return 'Ask' if not gb else f'Download up to {gb:g} GB, then ask'


def ask_model_note(key: str) -> str:
    """Where each model the choice may use comes from."""
    from spatial import ask as sask
    parts = []
    for name in _ask_models_for(key):
        folder = sask.LOCAL_MODELS_DIR / name
        if sask.local_model_ready(folder):
            parts.append(f'{name}: local folder {folder}')
        elif detector_is_cached(sask.HUB_MODELS[name]):
            parts.append(f'{name}: downloaded')
        else:
            parts.append(f'{name}: downloads about {sask.WEIGHT_GB[name]} GB on first use')
    fallback = ' Qwen3.5-0.8B answers if Qwen3.5-2B does not fit in GPU memory.' if len(parts) > 1 else ''
    return f"{'; '.join(parts)}.{fallback}"


def ask_loading_message(key: str) -> str:
    gb = ask_download_gb(key)
    download = f'This first run may download up to {gb:g} GB. ' if gb else ''
    which = 'Qwen3.5' if key == 'auto' else key
    return f'Reading the frames, then loading {which} and asking. {download}ask.py prints the answer at the end.\n'


@dataclass(frozen=True)
class AskFrame:
    path: Path
    frame: int
    time_s: float
    pair: int


@dataclass
class AskResults:
    video_dir: Path
    video: str = ''
    question: str = ''
    answer: str = ''
    final_answer: bool = False
    label: str = ''
    model: str = ''
    licence: str = ''
    fallback_used: bool = False
    fallback_reason: str = ''
    warnings: list[str] = field(default_factory=list)
    frames: list[AskFrame] = field(default_factory=list)
    contact_sheet: Optional[Path] = None
    density: str = ''
    window_s: Optional[tuple[float, float]] = None
    peak_gpu_gb: Optional[float] = None
    error: str = ''


def read_ask_results(out: Path, video: Path) -> AskResults:
    """Read what one ask.py run wrote. Never raises on bad files."""
    vdir = Path(out) / Path(video).stem
    results = AskResults(video_dir=vdir, video=Path(video).name)
    record, problem = _read_json_object(vdir / 'answer.json')
    if record is None:
        results.error = f'Ask finished but its answer could not be used: {problem}'
        return results
    if record.get('kind') != 'model_output' or not isinstance(record.get('answer'), str):
        results.error = 'Ask finished but its answer could not be used: answer.json is not an ask.py answer.'
        return results
    if record.get('error'):
        results.error = f"No answer: {record['error']}"
        return results
    try:
        for entry in record.get('frames') or []:
            results.frames.append(AskFrame(vdir / str(entry['file']), int(entry['frame']), float(entry['time_s']),
                                           int(entry.get('pair', 0))))
    except (KeyError, TypeError, ValueError) as exc:
        results.error = f'Ask finished but its answer could not be used: a frame entry is malformed ({exc}).'
        return results
    results.question = str(record.get('question') or '')
    results.answer = record['answer']
    results.final_answer = record.get('final_answer') is True
    results.label = str(record.get('label') or 'model output, not a measured result')
    results.model = str(record.get('model') or '')
    results.licence = str(record.get('licence') or '')
    results.fallback_used = record.get('fallback_used') is True
    results.fallback_reason = str(record.get('fallback_reason') or '')
    results.warnings = [str(w) for w in record.get('warnings') or []]
    sampling = record.get('sampling') if isinstance(record.get('sampling'), dict) else {}
    results.density = str(sampling.get('density') or '')
    window = sampling.get('window_s')
    if isinstance(window, list) and len(window) == 2 and all(_finite(v) is not None for v in window):
        results.window_s = (float(window[0]), float(window[1]))
    results.peak_gpu_gb = _finite(record.get('peak_gpu_gb'))
    sheet = vdir / str(record.get('contact_sheet') or 'frames/contact_sheet.jpg')
    results.contact_sheet = sheet if sheet.is_file() and sheet.stat().st_size > 0 else None
    return results


def ask_model_line(results: AskResults) -> str:
    name = Path(results.model).name if Path(results.model).is_dir() else results.model
    licence = f', {results.licence}' if results.licence else ''
    line = f'Produced by {name or "a vision-language model"}{licence}, a vision-language model, not your trained model.'
    if results.fallback_used:
        line += f' The first model did not answer: {results.fallback_reason}.'
    return line


def ask_frames_note(results: AskResults) -> str:
    window = f' from {results.window_s[0]:.1f} s to {results.window_s[1]:.1f} s' if results.window_s else ''
    density = f' ({results.density})' if results.density else ''
    return f'The {len(results.frames)} frames the model saw{window}{density}; time under each:'
