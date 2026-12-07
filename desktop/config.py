"""GUI <-> CLI bridge for DeepTune's desktop app.

Everything here is pure Python (dataclasses, pathlib, json/csv/parquet
reading) with no DearPyGui import, so it can be exercised directly by tests
without a display. It mirrors deeptune.py's own one-call ("onecall") CLI
argument set and on-disk output layout exactly - see cli.py's
DeepTuneVisionOptions._add_onecall_args/_add_default_args for the argument
side, and deeptune.py's main()/helpers.date_id for the output-directory side.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Optional

import pandas as pd

# Torch-free (the GUI process must never import torch); see trainers/param_count.py.
from trainers.param_count import param_count_issue
from handlers.video_arch import parse_pooling_spec
from handlers.head_record import recorded_head
from handlers.video_backbones import HUB_BACKBONES, hub_backbone, is_hub_video_backbone, weights_choice_problem
from desktop import cli_options as co

# ---------------------------------------------------------------------------
# What each modality actually accepts as --model_version, and what each
# needs beyond the common fields. Keep in sync with utils.MODEL_CLS_MAP,
# utils.VIDEO3D_ARCHITECTURES, and deeptune.py's per-modality dispatch.
# ---------------------------------------------------------------------------

IMAGE_MODEL_VERSIONS: dict[str, list[str]] = {
    "resnet": ["resnet18", "resnet34", "resnet50", "resnet101", "resnet152"],
    "densenet": ["densenet121", "densenet161", "densenet169", "densenet201"],
    "swin": ["swin_t", "swin_s", "swin_b"],
    "efficientnet": [f"efficientnet_b{i}" for i in range(8)],
    "vgg": ["vgg11", "vgg13", "vgg16", "vgg19"],
    "vit": ["vit_b_16", "vit_b_32", "vit_l_16", "vit_l_32", "vit_h_14"],
    "convnext": ["convnext_tiny", "convnext_small", "convnext_base", "convnext_large"],
    "siglip": ["siglip"],
}

# torchvision video backbones the GUI offers. SigLIP and the other Hugging Face backbones are offered too, through
# VIDEO_HUB_MODEL_VERSIONS below (G1), not in this list.
VIDEO_FRAME_MODEL_VERSIONS: list[str] = [
    v for family, versions in IMAGE_MODEL_VERSIONS.items() if family != "siglip" for v in versions
]
VIDEO_NATIVE_MODEL_VERSIONS: list[str] = [
    "r3d_18", "mc3_18", "r2plus1d_18", "mvit_v2_s", "swin3d_t", "swin3d_s", "swin3d_b",
]

MODEL_VERSIONS_BY_MODALITY: dict[str, list[str]] = {
    "images": [v for versions in IMAGE_MODEL_VERSIONS.values() for v in versions],
    "text": ["BERT", "gpt2"],
    "tabular": ["gandalf", "tabpfn"],
    "timeseries": ["deepAR"],
    "video": [*VIDEO_FRAME_MODEL_VERSIONS, *VIDEO_NATIVE_MODEL_VERSIONS],
}
# Pretrained backbones loaded through transformers (R1, handlers/video_backbones.py). The GUI offers them in the model
# list of the video modality (GUI_MODEL_VERSIONS), after the torchvision models above; opt-in weights also need their
# licence ticked on the Model page.
VIDEO_HUB_MODEL_VERSIONS: list[str] = [v for v, b in HUB_BACKBONES.items() if not b.is_untrained]
GUI_MODEL_VERSIONS: dict[str, list[str]] = {**MODEL_VERSIONS_BY_MODALITY,
                                            "video": [*MODEL_VERSIONS_BY_MODALITY["video"], *VIDEO_HUB_MODEL_VERSIONS]}
# Video model versions validate_config accepts beyond MODEL_VERSIONS_BY_MODALITY. The name predates G1: the hub
# backbones here are offered in the GUI (VIDEO_HUB_MODEL_VERSIONS); only the untrained tiny and dummy models, for tests and
# smoke runs, are command-line only.
VIDEO_CLI_ONLY_MODEL_VERSIONS: list[str] = ["siglip", "siglip_tiny", "resnet_tiny", "dummy_video3d", "siglip2_b16", "siglip2_tiny",
                                            "vjepa2_vitl", "vjepa2_tiny", "videomae_b16", "videomae_v2_b16", "videomae_tiny",
                                            "dinov3_vitb16", "dinov3_tiny"]

MODALITIES = ["images", "text", "tabular", "timeseries", "video"]

# Modalities/models where --num_classes sizes a classification head.
NEEDS_NUM_CLASSES = {"images", "text", "video"}
# Modalities/models where --added_layers/--embed_size/--freeze-backbone/
# --use-peft/--mode (transfer-learning knobs) actually apply.
NEEDS_TRANSFER_LEARNING_OPTIONS = {"images", "text", "video"}
# Modalities where --trainable_params (a trainable-parameter budget) applies.
BUDGET_MODALITIES = {"images", "video"}


@dataclass
class RunConfig:
    """Every setting the GUI can control for one deeptune.py one-call run."""

    modality: str = "images"
    df: Optional[Path] = None  # raw dataset folder, or an existing parquet file
    raw_data: bool = True
    out: Optional[Path] = None
    target: str = "labels"
    grouper: str = ""

    model_version: str = "resnet18"
    num_classes: int = 2
    mode: str = "cls"  # "cls" | "reg"
    added_layers: int = 2
    embed_size: int = 1000
    freeze_backbone: bool = False
    use_peft: bool = False
    fixed_seed: bool = True
    batch_size: int = 16
    num_epochs: int = 10
    learning_rate: float = 1e-4
    # images/video only: e.g. "100k" or "1.5M"; blank = no limit (--trainable_params)
    trainable_params: str = ""

    # video only
    num_frames: int = 8
    pooling: str = "mean"  # "mean" | "attention" | "single_frame"

    # tabular / gandalf only
    gandalf_type: str = "classification"  # "classification" | "regression"
    continuous_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)

    # tabular / tabpfn only
    finetuning_mode: bool = False

    # timeseries / deepAR only
    time_idx_column: str = "labels"

    # Every other deeptune.py flag (G1): {key: value} for desktop/cli_options.DEEPTUNE_OPTIONS. Only values that differ
    # from the CLI default are sent, and only for the modalities where the flag applies.
    options: dict = field(default_factory=dict)


def build_argv(cfg: RunConfig) -> list[str]:
    """Translate a RunConfig into deeptune.py's onecall CLI argument list."""
    if cfg.df is None or cfg.out is None:
        raise ValueError("Both a dataset path and an output directory are required.")

    argv = [
        "--modality", cfg.modality,
        "--df", str(cfg.df),
        "--out", str(cfg.out),
        "--model_version", cfg.model_version,
        "--mode", effective_mode(cfg),
        "--batch_size", str(cfg.batch_size),
        "--added_layers", str(cfg.added_layers),
        *([] if budget_picks_head_width(cfg) else ["--embed_size", str(cfg.embed_size)]),
        "--num_epochs", str(cfg.num_epochs),
        "--learning_rate", str(cfg.learning_rate),
        "--target", cfg.target or "labels",
    ]
    if cfg.num_classes:
        argv += ["--num_classes", str(cfg.num_classes)]
    if cfg.grouper.strip():
        argv += ["--grouper", cfg.grouper.strip()]
    if cfg.raw_data:
        argv.append("--raw-data")
    if cfg.freeze_backbone:
        argv.append("--freeze-backbone")
    if cfg.use_peft:
        argv.append("--use-peft")
    if cfg.fixed_seed:
        argv.append("--fixed-seed")
    if cfg.modality in BUDGET_MODALITIES and cfg.trainable_params.strip():
        argv += ["--trainable_params", cfg.trainable_params.strip()]

    if cfg.modality == "video":
        argv += ["--num_frames", str(cfg.num_frames)]
        # Clip models (V-JEPA 2, VideoMAE) read tokens through a probe, and cli.py refuses an explicit frame pooling on them.
        # The GUI's default 'mean' is not a choice the user made, so leave it out and let the CLI apply the probe recipe.
        if not (cfg.pooling == "mean" and is_hub_video_backbone(cfg.model_version)):
            argv += ["--pooling", cfg.pooling]

    if cfg.modality == "tabular" and cfg.model_version == "gandalf":
        argv += ["--type", cfg.gandalf_type]
        if cfg.continuous_cols:
            argv += ["--continuous_cols", *cfg.continuous_cols]
        if cfg.categorical_cols:
            argv += ["--categorical_cols", *cfg.categorical_cols]

    if cfg.modality == "tabular" and cfg.model_version == "tabpfn" and cfg.finetuning_mode:
        argv.append("--finetuning-mode")

    if cfg.modality == "timeseries":
        argv += ["--time_idx_column", cfg.time_idx_column]

    argv += co.options_argv(co.DEEPTUNE_OPTIONS, cfg.options or {}, co.deeptune_applies(cfg.modality))
    return argv


def option_value(cfg, key: str):
    """A G1 option of `cfg` (RunConfig.options), or its CLI default."""
    return (cfg.options or {}).get(key, co.by_key(co.DEEPTUNE_OPTIONS)[key].empty)


def options_issues(cfg: RunConfig) -> list[str]:
    """GUI-side checks of the G1 options. deeptune.py checks everything again; these catch the common mistakes before a
    process starts, and say how to fix them."""
    specs = co.by_key(co.DEEPTUNE_OPTIONS)
    values, issues = co.coerce_values(co.DEEPTUNE_OPTIONS, cfg.options or {})
    if issues:
        return issues
    get = lambda key: values.get(key, specs[key].empty)  # noqa: E731
    applies = co.deeptune_applies(cfg.modality)
    workers = str(get('num_workers')).strip().lower()
    if cfg.modality == 'video' and workers != 'auto' and not workers.isdigit():
        issues.append('DataLoader workers must be auto or a whole number of 0 or more.')
    for key, closed_low in (('video_speed_perturb', True), ('label_smoothing', True), ('calib_fraction', False),
                            ('abstain_delta', False), ('target_error', False)):
        value = get(key)
        if value is None or not applies(specs[key]):
            continue
        if not ((0 <= value < 1) if closed_low else (0 < value < 1)):
            issues.append(f"{specs[key].label} must be {'in [0, 1)' if closed_low else 'between 0 and 1'}.")
    if applies(specs['mix_prob']) and not 0 < get('mix_prob') <= 1:
        issues.append('Mix probability must be in (0, 1].')
    if cfg.modality != 'video':
        return issues
    # C2: localisation flags, checked as deeptune.py checks them (localization/config.localization_issues).
    if get('task') != 'localization':
        stray = [specs[k].label for k in co.LOCALIZATION_ONLY_KEYS if not co.is_default(specs[k], get(k))]
        if stray:
            issues.append(f'{", ".join(stray)}: these only apply with Task = localization (Action localisation).')
    elif not (get('features') or '').strip():
        issues.append('Task = localization needs the snippet features (a folder from Features & probes, or a CO2-Net .npy).')
    if get('k') < 2:
        issues.append('Folds (k) must be at least 2.')
    arch = get('video_arch')
    hub = hub_backbone(cfg.model_version)
    if arch not in (None, 'frame_pool') and cfg.pooling != 'mean' and cfg.pooling.partition(':')[0] != arch:
        issues.append(f'Pooling {cfg.pooling} does not apply to the temporal architecture {arch}: choose mean pooling, '
                      'or leave the architecture at (default).')
    if hub is not None and hub.kind == 'video':
        if arch is not None and arch not in ('attentive_probe', 'linear_probe'):
            issues.append(f'{cfg.model_version} reads its tokens through a probe: choose attentive_probe or linear_probe '
                          'as the temporal architecture, or leave it at (default).')
        if parse_pooling_spec(cfg.pooling)[0] not in ('mean', 'attentive_probe', 'linear_probe'):
            issues.append(f'{cfg.model_version} reads its tokens through a probe, so frame pooling does not apply: choose mean '
                          '(the probe is then used).')
        if hub.fixed_frames is not None and cfg.num_frames != hub.fixed_frames:
            issues.append(f'{cfg.model_version} only accepts clips of exactly {hub.fixed_frames} frames.')
    problem = weights_choice_problem(cfg.model_version, get('accept_weights_licence'))
    if problem:
        issues.append(problem.split('. To use them')[0] + '. Read the licence, then tick it under "I accept the licence of '
                      'these weights" (Pretrained backbone and LoRA).')
    if get('unfreeze_backbone') and (hub is None or not hub.frozen_by_default):
        issues.append(f'"Train the whole encoder" applies to backbones that are frozen by default (V-JEPA 2, VideoMAE), not '
                      f'{cfg.model_version}.')
    if get('unfreeze_backbone') and (cfg.freeze_backbone or cfg.use_peft):
        issues.append('"Train the whole encoder" cannot go with Freeze backbone or PEFT / LoRA.')
    if get('video_flip') and not get('video_augment'):
        issues.append('Flipping is part of augmentation: tick "Augment training clips" too.')
    if get('resume') and get('validation') != 'holdout':
        issues.append('--resume cannot be combined with --validation: every fold must train a fresh model.')
    if get('cv_only') and get('validation') == 'holdout':
        issues.append('Cross-validate only needs the kfold or bootstrap632 validation scheme.')
    if get('cv_only') and (get('test_df') or get('target_error') is not None or get('export_dfanalyze')):
        issues.append('Cross-validate only trains no final model: leave the test split file, the target error rate and the '
                      'df-analyze export empty.')
    if get('target_error') is not None and effective_mode(cfg) != 'cls':
        issues.append('A target error rate needs classification.')
    if get('abstain_score') == 'expected_error' and get('no_error_model'):
        issues.append('The expected_error ranking score needs the per-prediction error model.')
    if effective_mode(cfg) == 'reg' and (get('mixup_alpha') or get('cutmix_alpha') or get('label_smoothing')):
        issues.append('Mixup, CutMix and label smoothing are for classification.')
    test_df = get('test_df')
    if test_df and (Path(test_df).suffix.lower() != '.parquet' or not Path(test_df).is_file()):
        issues.append(f'The test split file must be an existing .parquet file: {test_df}')
    return issues


def budget_picks_head_width(cfg: RunConfig) -> bool:
    """With PEFT and a trainable-parameter budget on a frame model, the budget picks the LoRA rank, which is also the
    head width: deeptune.py refuses an --embed_size given with it, so the GUI leaves its default out."""
    native = cfg.model_version in VIDEO_NATIVE_MODEL_VERSIONS or cfg.model_version == 'dummy_video3d'  # utils' rule
    return (cfg.modality in BUDGET_MODALITIES and bool(cfg.trainable_params.strip()) and cfg.use_peft
            and not native and not is_hub_video_backbone(cfg.model_version))


def validate_config(cfg: RunConfig) -> list[str]:
    """Cheap, GUI-side sanity checks -- deeptune.py itself is the source of
    truth and will still validate everything again; this just avoids
    launching a process for the most common mistakes."""
    issues: list[str] = []
    # C2: a localisation run reads its --df as a manifest (CSV/XLSX/parquet) or a CO2-Net annotation folder, with its
    # own checks in deeptune.py (localization/config.localization_issues); the clip-dataset rules below do not apply.
    localization = cfg.modality == 'video' and option_value(cfg, 'task') == 'localization'
    if cfg.df is None or not str(cfg.df).strip():
        issues.append("Choose a dataset (a raw data folder or an existing .parquet file).")
    elif not Path(cfg.df).exists():
        issues.append(f"Dataset path does not exist: {cfg.df}")
    elif localization:
        pass
    elif cfg.raw_data and cfg.modality in ('images', 'video') and not Path(cfg.df).is_dir():
        if cfg.modality == 'images':
            issues.append('Raw images require a folder with one subfolder per class.')
        elif Path(cfg.df).suffix.lower() not in ('.csv', '.xlsx'):
            issues.append('Video selected for preview. Add labeled clips below and click Use clip dataset to train.')
    elif not (cfg.raw_data and cfg.modality in ('images', 'video')):
        allowed = {'.csv', '.xlsx'} if cfg.raw_data else {'.parquet'}
        if not Path(cfg.df).is_file() or Path(cfg.df).suffix.lower() not in allowed:
            issues.append(f"Choose a file with one of these extensions: {', '.join(sorted(allowed))}.")
    if cfg.out is None or not str(cfg.out).strip():
        issues.append("Choose an output directory.")
    elif Path(cfg.out).exists() and not Path(cfg.out).is_dir():
        issues.append('The output directory points to a file. Choose a folder.')
    if cfg.modality not in MODALITIES:
        issues.append('Choose a supported modality.')
    elif cfg.model_version not in MODEL_VERSIONS_BY_MODALITY[cfg.modality] and not (
            cfg.modality == 'video' and cfg.model_version in VIDEO_CLI_ONLY_MODEL_VERSIONS):
        issues.append('Choose a model supported by this modality.')
    if cfg.mode not in ('cls', 'reg'):
        issues.append('Task must be classification (cls) or regression (reg).')
    for name, label in (('batch_size', 'Batch size'), ('num_epochs', 'Epochs'), ('embed_size', 'Embedding size')):
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            issues.append(f'{label} must be a positive integer.')
    if not math.isfinite(cfg.learning_rate) or cfg.learning_rate <= 0:
        issues.append('Learning rate must be a finite number greater than zero.')
    if not cfg.target.strip():
        issues.append('Enter the target column name.')
    if cfg.grouper and cfg.grouper == cfg.target:
        issues.append('The grouper and target must be different columns.')
    if cfg.modality in NEEDS_NUM_CLASSES and cfg.mode == "cls" and cfg.num_classes < 2:
        issues.append("Number of classes must be at least 2 for classification.")
    if cfg.added_layers not in (1, 2):
        issues.append("Added layers must be 1 or 2.")
    if cfg.modality == 'text' and cfg.mode != 'cls':
        issues.append('Text models currently support classification only.')
    if cfg.model_version == 'siglip' and cfg.modality != 'video' and cfg.mode != 'cls':
        issues.append('SigLIP currently supports classification only.')
    if cfg.use_peft and (cfg.modality not in NEEDS_TRANSFER_LEARNING_OPTIONS or cfg.model_version == 'gpt2'):
        issues.append('PEFT is not supported for this model.')
    if cfg.modality in BUDGET_MODALITIES and cfg.trainable_params.strip():
        budget_issue = param_count_issue(cfg.trainable_params)
        if budget_issue:
            issues.append(f'Trainable parameter budget: {budget_issue}.')
        elif cfg.model_version == 'siglip':
            issues.append('A trainable parameter budget is not supported for SigLIP.')
    if cfg.raw_data and cfg.modality in ('images', 'video') and cfg.mode == 'reg' and cfg.df is not None and Path(cfg.df).is_dir():
        issues.append('Regression requires a parquet file with numeric targets; class folders are for classification.')
    if cfg.modality == 'video':
        from desktop.dataset_validation import video_file_split_issues
        if not localization:
            issues.extend(video_file_split_issues(cfg))
        if cfg.num_frames < 1:
            issues.append('Frames per clip must be at least 1.')
        try:
            parse_pooling_spec(cfg.pooling)
        except ValueError:
            issues.append('Choose mean, attention or single_frame pooling.')
        if cfg.model_version == 'mvit_v2_s' and cfg.num_frames != 16:
            issues.append('mvit_v2_s requires exactly 16 frames per clip.')
    if cfg.modality == 'timeseries' and (not cfg.time_idx_column.strip() or cfg.time_idx_column == cfg.target):
        issues.append('Forecasting needs a time index column different from the target.')
    if cfg.modality == "tabular" and cfg.model_version == "gandalf":
        if not cfg.continuous_cols and not cfg.categorical_cols:
            issues.append("GANDALF needs at least one continuous or categorical column.")
        features = cfg.continuous_cols + cfg.categorical_cols
        if len(set(features)) != len(features):
            issues.append('Feature columns must be unique across both lists.')
        if cfg.target in features or 'labels' in features:
            issues.append('The target must not be included as an input feature.')
        if cfg.gandalf_type not in ('classification', 'regression'):
            issues.append('Choose classification or regression for GANDALF.')
    if budget_picks_head_width(cfg) and cfg.embed_size != RunConfig.embed_size:
        issues.append(f'With PEFT and a parameter budget the budget picks the embedding size (the LoRA rank), so the '
                      f'{cfg.embed_size} typed here would not be used. Set the embedding size back to '
                      f'{RunConfig.embed_size}, or clear the budget.')
    return issues


def validate_run(cfg: RunConfig) -> list[str]:
    """What the GUI checks before it starts deeptune.py: validate_config (which deeptune.py also runs on its own command
    line) plus the G1 options of the advanced sections, which only a GUI-built config holds."""
    return validate_config(cfg) + options_issues(cfg)


def effective_mode(cfg: RunConfig) -> str:
    if cfg.modality == 'timeseries':
        return 'reg'
    if cfg.modality == 'tabular' and cfg.model_version == 'gandalf':
        return 'reg' if cfg.gandalf_type == 'regression' else 'cls'
    return cfg.mode


# deeptune.py flag destinations that are RunConfig fields of another name.
RECIPE_FIELDS = {'type': 'gandalf_type'}


def recipe_config(cfg: RunConfig, path: Path) -> tuple[RunConfig, list[str]]:
    """`cfg` with the values of a JSON or YAML recipe file, read the way deeptune.py reads --config (keys are flag names
    without dashes). The page then shows every value the run will use, and --config itself is never sent. Refuses the
    whole file, naming each problem, on an unknown key or a value of the wrong type. Returns (config, keys applied)."""
    from handlers.training_args import load_config_file
    data = load_config_file(path)
    specs = co.by_key(co.DEEPTUNE_OPTIONS)
    fields_by_key = {f.name: f for f in fields(RunConfig) if f.name != 'options'}
    changes, options, problems = {}, dict(cfg.options or {}), []
    for raw_key, value in data.items():
        key = str(raw_key).lstrip('-').replace('-', '_')
        if value is None:
            continue
        field_name = RECIPE_FIELDS.get(key, key)
        if field_name in fields_by_key:
            current = getattr(cfg, field_name)
            try:
                changes[field_name] = _recipe_value(current, value, field_name)
            except (TypeError, ValueError) as exc:
                problems.append(f'{raw_key}: {exc}')
        elif key in specs:
            parsed, problem = _recipe_option(specs[key], value)
            if problem:
                problems.append(f'{raw_key}: {problem}')
            else:
                options[key] = parsed
        else:
            problems.append(f'{raw_key}: not a setting of this page (a deeptune.py flag name without dashes)')
    if problems:
        raise ValueError(f'{Path(path).name} was not loaded: ' + '; '.join(problems))
    return replace(cfg, **changes, options=options), sorted(str(k) for k in data if data[k] is not None)


def _recipe_value(current, value, name: str):
    if name in ('df', 'out'):
        return Path(str(value)).expanduser()
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise ValueError('must be true or false')
        return value
    if isinstance(current, int):
        return int(str(value))
    if isinstance(current, float):
        return float(str(value))
    if isinstance(current, list):
        return [str(v) for v in (value if isinstance(value, list) else [value])]
    return str(value)


def _recipe_option(opt: co.Opt, value):
    if opt.kind in co.LIST_KINDS:
        value = [str(v) for v in (value if isinstance(value, list) else [value])]
        if opt.kind == co.MULTI and set(value) - set(opt.choices):
            return None, f'choose from {", ".join(opt.choices)}'
        return value, None
    if opt.kind == co.BOOL:
        return (value, None) if isinstance(value, bool) else (None, 'must be true or false')
    return co.parse_text(opt, str(value))


def resolved_config(cfg: RunConfig) -> RunConfig:
    return replace(cfg, df=Path(cfg.df).expanduser().resolve() if cfg.df is not None else None,
                   out=Path(cfg.out).expanduser().resolve() if cfg.out is not None else None)


def write_json(path: Path, payload: dict) -> None:
    """Replace a JSON file atomically; a failed save preserves the old file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


# Not saved in settings files or the session: accepting a weights licence is a deliberate act, each session.
UNSAVED_OPTIONS = ('accept_weights_licence',)


def save_config(cfg: RunConfig, path: Path) -> None:
    payload = asdict(resolved_config(cfg))
    payload['options'] = {key: value for key, value in (payload.get('options') or {}).items() if key not in UNSAVED_OPTIONS}
    for key in ('df', 'out'):
        payload[key] = str(payload[key]) if payload[key] is not None else None
    write_json(path, {'version': 1, 'config': payload})


def load_config(path: Path) -> RunConfig:
    path = Path(path)
    payload = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(payload, dict) or payload.get('version') != 1 or not isinstance(payload.get('config'), dict):
        raise ValueError('Choose a DeepTune settings file (version 1).')
    values = payload['config'].copy()
    defaults = RunConfig()
    known = {item.name for item in fields(defaults)}
    if set(values) - known:
        raise ValueError('Settings contain unknown fields; this file may need a newer DeepTune version.')
    for key, value in values.items():
        if key == 'options':
            if not isinstance(value, dict):
                raise ValueError('Invalid value for options.')
            values[key], problems = co.coerce_values(co.DEEPTUNE_OPTIONS, value)
            if problems:
                raise ValueError('Invalid settings: ' + ' '.join(problems))
        elif key in ('df', 'out'):
            if value is not None and not isinstance(value, str):
                raise ValueError(f'{key} must be a path string.')
            if value:
                candidate = Path(value).expanduser()
                values[key] = candidate if candidate.is_absolute() else (path.parent / candidate).resolve()
            else:
                values[key] = None
        else:
            expected = type(getattr(defaults, key))
            valid = type(value) is expected or (expected is float and type(value) is int)
            if not valid or (expected is list and not all(isinstance(v, str) for v in value)):
                raise ValueError(f'Invalid value for {key}.')
    cfg = RunConfig(**values)
    if cfg.modality not in MODALITIES or cfg.model_version not in GUI_MODEL_VERSIONS[cfg.modality]:
        raise ValueError('Settings contain an unsupported modality or model.')
    return cfg


# ---------------------------------------------------------------------------
# Reading back what a completed (or in-progress) run produced. deeptune.py's
# main() lays every run out as:
#   <out>/deeptune-<date>-exp<N>/                     (helpers.date_id)
#       <modality>_dataset_<UNIQUE_ID>.parquet          (only if --raw-data)
#       data_splits_<UNIQUE_ID>/label_mapping.json
#       trainval_output_<model_str>_<UNIQUE_ID>/training_log.csv
#       eval_output_<model_str>_<UNIQUE_ID>/full_metrics.json
#       embed_output_<model_str>_<UNIQUE_ID>/*.parquet
# All four of the *_output_* directories share one UNIQUE_ID per run (it's a
# module-level constant computed once when options.py is first imported).
# ---------------------------------------------------------------------------

RUN_DIR_PREFIX = "deeptune-"


def list_runs(out_dir: Path) -> list[Path]:
    """Every experiment folder under `out_dir`, most recent first."""
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        return []
    runs = [p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith(RUN_DIR_PREFIX)]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def find_latest_run(out_dir: Path) -> Optional[Path]:
    runs = list_runs(out_dir)
    return runs[0] if runs else None


def _first_glob(run_dir: Path, pattern: str) -> Optional[Path]:
    matches = sorted(run_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


@dataclass
class RunResults:
    run_dir: Path
    metrics: Optional[dict] = None
    training_log: Optional[pd.DataFrame] = None
    label_mapping: Optional[dict] = None
    checkpoint_path: Optional[Path] = None
    embeddings_path: Optional[Path] = None
    embeddings_shape: Optional[tuple[int, int]] = None
    cli_arguments: Optional[dict] = None
    warnings: list[str] = field(default_factory=list)
    run_status: Optional[dict] = None


def read_run_results(run_dir: Path) -> RunResults:
    """Best-effort read of everything a one-call run leaves behind. Missing
    pieces (e.g. a run that's still training, with no eval/embed output yet)
    are simply left as None rather than raising."""
    run_dir = Path(run_dir)
    results = RunResults(run_dir=run_dir)

    def read_json(path: Optional[Path]) -> Optional[dict]:
        if path is None:
            return None
        try:
            value = json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(value, dict):
                raise ValueError('Expected a JSON object.')
            return value
        except (OSError, ValueError) as exc:
            results.warnings.append(f'{path.name}: {exc}')
            return None

    eval_metrics_path = _first_glob(run_dir, "eval*/full_metrics.json") or _first_glob(run_dir, 'test_output_*/full_metrics.json')
    if eval_metrics_path is not None:
        results.metrics = read_json(eval_metrics_path)

    training_log_path = _first_glob(run_dir, "train*/training_log.csv")
    if training_log_path is not None:
        try:
            results.training_log = pd.read_csv(training_log_path)
        except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            results.warnings.append(f'training_log.csv: {exc}')

    checkpoint_path = next((match for pattern in ('train*/model_weights.pth', 'train*/ctxpl_checkpoint.pt', 'train*/*.ckpt', 'train*/*.tabpfn_fit', 'train*/*.joblib', 'train*/GANDALF_model')
                            if (match := _first_glob(run_dir, pattern)) is not None), None)
    if checkpoint_path is not None:
        results.checkpoint_path = checkpoint_path

    label_mapping_path = _first_glob(run_dir, "data_splits_*/label_mapping.json")
    if label_mapping_path is not None:
        results.label_mapping = read_json(label_mapping_path)

    embed_dir = _first_glob(run_dir, "embed*")
    if embed_dir is not None and embed_dir.is_dir():
        embed_file = _first_glob(embed_dir, "*.parquet")
        if embed_file is not None:
            results.embeddings_path = embed_file
            try:
                import pyarrow.parquet as pq
                metadata = pq.read_metadata(embed_file)
                results.embeddings_shape = (metadata.num_rows, metadata.num_columns)
            except (OSError, ValueError) as exc:
                results.warnings.append(f'{embed_file.name}: {exc}')

    cli_args_path = _first_glob(run_dir, "eval*/cli_arguments.json") or _first_glob(
        run_dir, "train*/cli_arguments.json"
    )
    if cli_args_path is not None:
        results.cli_arguments = read_json(cli_args_path)
    results.run_status = read_json(run_dir / 'desktop-run.json') if (run_dir / 'desktop-run.json').exists() else None

    return results


def metric_rows(metrics: Optional[dict], prefix: str = '') -> list[tuple[str, str]]:
    """Flatten every model's metrics without inventing absent values or units."""
    rows = []
    for key, value in (metrics or {}).items():
        label = f'{prefix} / {key}' if prefix else str(key)
        if isinstance(value, dict):
            rows.extend(metric_rows(value, label))
        elif isinstance(value, float):
            rows.append((label, f'{value:.6g}' if math.isfinite(value) else 'Unavailable'))
        else:
            rows.append((label, 'Unavailable' if value is None else str(value)))
    return rows


def loss_series(frame: Optional[pd.DataFrame], *columns: str) -> list[list[float]]:
    if frame is None or frame.empty:
        return [[], []]
    column = next((name for name in columns if name in frame.columns), None)
    if column is None:
        return [[], []]
    epochs = pd.to_numeric(frame['epoch'], errors='coerce') if 'epoch' in frame else pd.Series(range(1, len(frame) + 1), index=frame.index)
    values = pd.to_numeric(frame[column], errors='coerce')
    valid = epochs.map(lambda v: math.isfinite(v)) & values.map(lambda v: math.isfinite(v))
    return [epochs[valid].astype(float).tolist(), values[valid].astype(float).tolist()]


def export_report(results: RunResults) -> Path:
    import csv
    destination = results.run_dir / 'metrics-summary.csv'
    with destination.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('Metric', 'Value'))
        writer.writerows(metric_rows(results.metrics))
    return destination


# ---------------------------------------------------------------------------
# Test/Inference: running an already-completed run's checkpoint on new data
# via infer.py, the prediction-only sibling of deeptune.py's one-call CLI
# (see inference/ for the actual per-modality prediction code, and
# runner.start_infer_run for how the GUI launches it as a subprocess the
# same way runner.start_run launches deeptune.py).
# ---------------------------------------------------------------------------

@dataclass
class InferenceConfig:
    """Everything the Test page needs to run infer.py against one picked
    run. Most fields are carried over from that run's own recorded
    cli_arguments.json (see infer_config_from_run) rather than re-entered."""

    run_dir: Optional[Path] = None
    modality: str = "images"
    checkpoint_path: Optional[Path] = None
    data: Optional[Path] = None  # new data: a folder (images/video) or a CSV/XLSX/parquet file
    out: Optional[Path] = None
    batch_size: int = 16
    label_mapping_path: Optional[Path] = None

    model_version: str = "resnet18"
    model_str: str = "BERT"  # text modality only: "BERT" | "gpt2"
    num_classes: int = 2
    mode: str = "cls"
    added_layers: int = 2
    embed_size: int = 1000
    lora_rank: Optional[int] = None  # native video PEFT; None = the rank is embed_size (old runs)
    freeze_backbone: bool = False
    use_peft: bool = False
    num_frames: int = 8
    pooling: str = "mean"
    target: str = "labels"
    finetuning_mode: bool = False
    time_idx_column: str = "labels"
    max_encoder_length: int = 30
    group_ids: list[str] = field(default_factory=list)
    history_df_paths: list[Path] = field(default_factory=list)
    # video only: the run's recorded test-time data-layer flags (sampling,
    # decoder, --test_clips, workers), passed back to infer.py unchanged.
    video_options: dict = field(default_factory=dict)
    # Model-defining overrides run only when the user ticked the box that names the risk.
    confirm_model_overrides: bool = False
    # The Test page's own controls (G1): {key: value} for desktop/cli_options.INFER_OPTIONS. An "override" control
    # replaces the recorded value of its flag when filled in; a non-empty `ensemble` runs the ensemble instead.
    options: dict = field(default_factory=dict)


# Video flags that change how test clips are built; their defaults are not
# passed on, so old runs (which lack them) keep the original argv.
INFER_VIDEO_OPTION_DEFAULTS = {
    'video_backend': 'auto', 'temporal_sampling': 'uniform', 'clip_stride': None, 'clip_duration_sec': None,
    'motion_source': 'auto', 'test_clips': 1, 'test_crops': 1, 'num_workers': 'auto', 'frame_cache': None, 'frame_cache_size': 256, 'frame_resize': None,
}


def find_history_paths(run_dir: Path) -> list[Path]:
    """The train/validation parquet splits a completed run produced,
    supplying DeepAR inference with the history window it needs to make a
    prediction at all -- see inference/timeseries.py."""
    run_dir = Path(run_dir)
    paths = []
    for name in ('train_split.parquet', 'val_split.parquet'):
        found = _first_glob(run_dir, f'data_splits_*/{name}')
        if found is not None:
            paths.append(found)
    return paths


def checkpoint_arguments(results: RunResults) -> dict:
    """A run's recorded settings. For a video run, the record next to the checkpoint
    wins over `results.cli_arguments` (which prefers the eval record), since it is the
    one that describes these weights. Other modalities and runs whose records agree
    are unchanged."""
    args = dict(results.cli_arguments or {})
    if results.checkpoint_path is None:
        return args
    checkpoint = Path(results.checkpoint_path)
    path = (checkpoint if checkpoint.is_dir() else checkpoint.parent) / 'cli_arguments.json'
    try:
        record = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return args
    if not isinstance(record, dict) or (args.get('modality') or record.get('modality')) != 'video':
        return args
    return {**args, **{key: value for key, value in record.items() if value is not None}}


def infer_config_from_run(results: RunResults, data: Path, out: Path, batch_size: int = 16) -> InferenceConfig:
    """Builds an InferenceConfig for testing `results`'s trained model
    against `data`, pulling every model-build setting from the run's own
    cli_arguments.json (written by DeepTuneVisionOptions.save_args at
    training time) so the user doesn't have to re-enter them -- deeptune.py
    itself sets args.mode to the already-resolved effective mode (e.g.
    GANDALF regression vs. classification, timeseries always 'reg') before
    that file is saved, so `mode` below needs no further resolution here."""
    cli_args = checkpoint_arguments(results)
    modality = cli_args.get('modality', 'images')
    model_version = cli_args.get('model_version') or 'resnet18'
    cfg = InferenceConfig(
        run_dir=results.run_dir,
        modality=modality,
        checkpoint_path=results.checkpoint_path,
        data=data,
        out=out,
        batch_size=batch_size,
        model_version=model_version,
        model_str='gpt2' if model_version == 'gpt2' else 'BERT',
        num_classes=int(cli_args.get('num_classes') or 2),
        mode=cli_args.get('mode') or 'cls',
        added_layers=recorded_head(cli_args)[0],
        embed_size=recorded_head(cli_args)[1],
        lora_rank=int(cli_args['lora_rank']) if cli_args.get('lora_rank') else None,
        freeze_backbone=bool(cli_args.get('freeze_backbone', False)),
        use_peft=bool(cli_args.get('use_peft', False)),
        num_frames=int(cli_args.get('num_frames') or 8),
        pooling=cli_args.get('pooling') or 'mean',
        target=cli_args.get('target') or 'labels',
        finetuning_mode=bool(cli_args.get('finetuning_mode', False)),
        time_idx_column=cli_args.get('time_idx_column') or 'labels',
        max_encoder_length=int(cli_args.get('max_encoder_length') or 30),
        group_ids=list(cli_args.get('group_ids') or []) if isinstance(cli_args.get('group_ids'), list) else [],
        video_options={key: cli_args[key] for key, default in INFER_VIDEO_OPTION_DEFAULTS.items()
                       if key not in ('frame_cache', 'frame_cache_size', 'frame_resize')
                       and cli_args.get(key) not in (None, default)} if modality == 'video' else {},
    )
    label_mapping_path = _first_glob(results.run_dir, 'data_splits_*/label_mapping.json') if results.run_dir else None
    cfg.label_mapping_path = label_mapping_path
    if modality == 'video':  # the cache folder is machine-specific and stays out; the resize it implied is pipeline
        resize = (cli_args.get('frame_resize') if cli_args.get('frame_resize') is not None
                  else cli_args.get('frame_cache_size', 256) if cli_args.get('frame_cache') else 0)
        if resize:  # 0 is what infer.py assumes without the flag, so old runs keep the original argv
            cfg.video_options['frame_resize'] = resize
    if modality == 'timeseries':
        cfg.history_df_paths = find_history_paths(results.run_dir)
    return cfg


def infer_option(cfg: InferenceConfig, key: str):
    return (cfg.options or {}).get(key, co.by_key(co.INFER_OPTIONS)[key].empty)


def build_infer_argv(cfg: InferenceConfig) -> list[str]:
    """Translate an InferenceConfig into infer.py's CLI argument list."""
    options = cfg.options or {}
    if infer_option(cfg, 'ensemble'):
        if cfg.data is None or cfg.out is None:
            raise ValueError('New data and an output folder are both required.')
        # infer.py refuses every other flag with --ensemble: each member uses the settings it recorded.
        argv = ['--modality', 'video', '--data', str(cfg.data), '--out', str(cfg.out), '--batch_size', str(cfg.batch_size)]
        # Class names come from the selected run, so they are passed only when that run is one of the members.
        if cfg.label_mapping_path is not None and selected_run_is_member(cfg):
            argv += ['--label_mapping', str(cfg.label_mapping_path)]
        return argv + co.options_argv(co.INFER_OPTIONS, options, lambda opt: opt.key in co.INFER_ENSEMBLE_KEYS)
    if cfg.checkpoint_path is None or cfg.data is None or cfg.out is None:
        raise ValueError('A trained run, new data, and an output folder are all required.')
    argv = [
        '--modality', cfg.modality,
        '--checkpoint', str(cfg.checkpoint_path),
        '--data', str(cfg.data),
        '--out', str(cfg.out),
        '--batch_size', str(cfg.batch_size),
        '--mode', cfg.mode,
    ]
    if cfg.label_mapping_path is not None:
        argv += ['--label_mapping', str(cfg.label_mapping_path)]
    if cfg.modality in ('images', 'video'):
        argv += [
            '--model_version', cfg.model_version,
            '--num_classes', str(cfg.num_classes),
            '--added_layers', str(cfg.added_layers),
            '--embed_size', str(cfg.embed_size),
        ]
        if cfg.freeze_backbone:
            argv.append('--freeze-backbone')
        if cfg.use_peft:
            argv.append('--use-peft')
        if cfg.modality == 'video':
            argv += ['--num_frames', str(cfg.num_frames), '--pooling', cfg.pooling]
            if cfg.lora_rank is not None:
                argv += ['--lora_rank', str(cfg.lora_rank)]
            for key, value in (cfg.video_options or {}).items():
                if key in INFER_VIDEO_OPTION_DEFAULTS and value not in (None, INFER_VIDEO_OPTION_DEFAULTS[key]):
                    argv += [f'--{key}', str(value)]
    if cfg.modality == 'text':
        argv += ['--model_str', cfg.model_str]
    if cfg.modality == 'tabular':
        argv += ['--target', cfg.target, '--model_version', cfg.model_version]
        if cfg.model_version == 'tabpfn' and cfg.finetuning_mode:
            argv.append('--finetuning-mode')
    if cfg.modality == 'timeseries':
        argv += ['--target', cfg.target, '--time_idx_column', cfg.time_idx_column,
                 '--max_encoder_length', str(cfg.max_encoder_length)]
        if cfg.group_ids:
            argv += ['--group_ids', *cfg.group_ids]
        if cfg.history_df_paths:
            argv += ['--history_df', *[str(p) for p in cfg.history_df_paths]]
    extra = co.options_argv(co.INFER_OPTIONS, options, lambda opt: opt.key not in co.INFER_ENSEMBLE_KEYS)
    off = co.removed_flags(co.INFER_OPTIONS, options)
    if off:  # a three-way override set to off drops a recorded store_true flag
        argv = [word for word in argv if word not in off]
    return co.merge_flags(argv, extra) if extra else argv


def selected_run_is_member(cfg: InferenceConfig) -> bool:
    """Whether the Test page's selected run is one of the ensemble's listed members (its folder, or a file inside it)."""
    if cfg.run_dir is None:
        return False
    run = Path(cfg.run_dir).expanduser().resolve()
    for member in infer_option(cfg, 'ensemble') or []:
        path = Path(member).expanduser().resolve()
        if path == run or run in path.parents:
            return True
    return False


def model_overrides(cfg: InferenceConfig) -> dict:
    """The overrides that change the rebuilt model or its labels (cli_options.S_MODEL_OVERRIDE), set to a value."""
    specs = co.by_key(co.INFER_OPTIONS)
    return {key: value for key, value in (cfg.options or {}).items()
            if key in co.MODEL_OVERRIDE_KEYS and not co.is_default(specs[key], value)}


def overrides_record(cfg: InferenceConfig, argv: list[str]) -> Optional[dict]:
    """What overrides.json says about a test that replaced recorded settings, or None when nothing was replaced."""
    specs = co.by_key(co.INFER_OPTIONS)
    chosen = {key: value for key, value in (cfg.options or {}).items()
              if specs.get(key) is not None and specs[key].section in co.OVERRIDE_SECTIONS and not co.is_default(specs[key], value)}
    if not chosen:
        return None
    model = model_overrides(cfg)
    return {'recorded_run': str(cfg.run_dir) if cfg.run_dir else None,
            'checkpoint': str(cfg.checkpoint_path) if cfg.checkpoint_path else None,
            'test_time_overrides': {key: value for key, value in chosen.items() if key not in model},
            'model_overrides': model, 'model_overrides_confirmed': bool(cfg.confirm_model_overrides),
            'warning': (MODEL_OVERRIDE_WARNING if model else None), 'argv': list(argv)}


MODEL_OVERRIDE_WARNING = ('These overrides change the model rebuilt from the trained weights, or its labels. The weights may '
                          'still load and give confident predictions that are wrong. They are not what the run was trained '
                          'and evaluated with.')


def write_overrides(cfg: InferenceConfig, argv: list[str]) -> Optional[Path]:
    """overrides.json next to the predictions, when the test replaced recorded settings."""
    record = overrides_record(cfg, argv)
    if record is None:
        return None
    path = Path(cfg.out) / 'overrides.json'
    write_json(path, record)
    return path


def validate_infer_config(cfg: InferenceConfig) -> list[str]:
    """Cheap, GUI-side sanity checks -- infer.py itself is the source of
    truth and will still validate everything again."""
    issues: list[str] = []
    if (cfg.run_dir is None or cfg.checkpoint_path is None) and not infer_option(cfg, 'ensemble'):
        issues.append('Choose a completed run with a saved checkpoint.')
    if cfg.data is None or not str(cfg.data).strip():
        issues.append('Choose new data to test against.')
    elif not Path(cfg.data).exists():
        issues.append(f'Data path does not exist: {cfg.data}')
    if cfg.out is None or not str(cfg.out).strip():
        issues.append('Choose an output folder for predictions.')
    values, problems = co.coerce_values(co.INFER_OPTIONS, cfg.options or {})
    issues.extend(problems)
    if problems:
        return issues
    if cfg.modality == 'timeseries' and not cfg.history_df_paths and not values.get('history_df'):
        issues.append("This run's train/validation splits could not be found under its folder; "
                      "DeepAR inference needs them to supply history.")
    ensemble = values.get('ensemble') or []
    if ensemble:
        if cfg.modality != 'video':
            issues.append('An ensemble is for video runs.')
        if len(ensemble) < 2:
            issues.append('An ensemble needs at least two runs, one per line (include the selected run if you want it).')
        missing = [m for m in ensemble if not Path(m).exists()]
        if missing:
            issues.append(f'Ensemble member not found: {missing[0]}')
        recorded = [opt.label for opt in co.non_default(co.INFER_OPTIONS, values) if opt.key not in co.INFER_ENSEMBLE_KEYS
                    and opt.key != 'no_abstain']
        if recorded or values.get('no_abstain'):
            issues.append('An ensemble runs each member with the settings it recorded: clear '
                          + ', '.join(recorded + (['Answer every clip'] if values.get('no_abstain') else [])) + '.')
    elif values.get('allow_unverified_labels'):
        issues.append('"Allow unverified class indices" only applies to an ensemble.')
    issues.extend(timeline_issues(cfg, values))
    issues.extend(explain_issues(cfg, values))
    issues.extend(localize_issues(cfg, values))
    model = model_overrides(cfg) if not ensemble else {}
    if model and not cfg.confirm_model_overrides:
        names = ', '.join(co.by_key(co.INFER_OPTIONS)[key].label for key in model)
        issues.append(f'{names}: these change the model rebuilt from the trained weights, or its labels. Tick "I understand '
                      'these overrides change the trained model" to run anyway.')
    if cfg.batch_size < 1:
        issues.append('Batch size must be at least 1.')
    return issues


def explain_issues(cfg: InferenceConfig, values: dict) -> list[str]:
    """The explain controls, checked as infer.py checks them (infer.check_explain_args)."""
    by = co.by_key(co.EXPLAIN_OPTIONS)
    if not values.get('explain'):
        set_ = [by[k].label for k in co.EXPLAIN_ONLY_KEYS if not co.is_default(by[k], values.get(k, by[k].empty))]
        return [f'{", ".join(set_)}: these only apply with "Explain the first videos".'] if set_ else []
    issues = []
    if cfg.modality != 'video' or values.get('timeline') or values.get('ensemble'):
        issues.append('"Explain the first videos" is for one trained video model, without a timeline or an ensemble.')
    if (values.get('mode') or cfg.mode) != 'cls':
        issues.append('"Explain the first videos" needs a classification run.')
    for key in ('explain_max', 'explain_window'):
        value = values.get(key, by[key].default)
        if value is not None and int(value) < 1:
            issues.append(f'{by[key].label} must be at least 1.')
    masks = values.get('explain_masks')
    if masks and not Path(masks).exists():
        issues.append(f'Subject masks not found: {masks}')
    return issues


def timeline_issues(cfg: InferenceConfig, values: dict) -> list[str]:
    """The timeline controls, checked as infer.py checks them (infer.check_timeline_args)."""
    by = co.by_key(co.TIMELINE_OPTIONS)
    if not values.get('timeline'):
        shared = ('ground_truth',) if values.get('localize') else ()  # --localize scores against the same file
        set_ = [by[k].label for k in co.TIMELINE_ONLY_KEYS if k not in shared and not co.is_default(by[k], values.get(k, by[k].empty))]
        return [f'{", ".join(set_)}: these only apply with "Analyse each video as a timeline".'] if set_ else []
    issues = []
    if values.get('ensemble'):
        issues.append('A timeline uses one trained run, not an ensemble.')
    if cfg.modality not in (None, 'video'):
        issues.append('A timeline is for video runs.')
    if (values.get('mode') or cfg.mode or 'cls') != 'cls':
        issues.append('A timeline needs a classification run.')
    window, stride = values.get('window_sec', 2.0), values.get('stride_sec', 1.0)
    if window is not None and stride is not None:
        if window <= 0 or stride <= 0:
            issues.append('Window length and step must be above 0.')
        elif stride > window:
            issues.append('The step between windows must not be longer than a window, or parts of the video go unscored.')
    smooth = values.get('smooth_windows', 3)
    if smooth is not None and (smooth < 1 or smooth % 2 == 0):
        issues.append('Smoothing must be an odd number of windows (1 = none).')
    if (values.get('min_segment_sec') or 0) < 0:
        issues.append('Shortest segment must be 0 or more.')
    if not 0 <= (values.get('min_confidence') or 0) <= 1:
        issues.append('Minimum confidence must be between 0 and 1.')
    if values.get('skip_static') is not None and values['skip_static'] < 0:
        issues.append('The still-window motion threshold must be 0 or more.')
    truth = values.get('ground_truth')
    if truth and not Path(truth).is_file():
        issues.append(f'Ground-truth file not found: {truth}')
    return issues


def localize_issues(cfg: InferenceConfig, values: dict) -> list[str]:
    """The localisation controls, checked as infer.py checks them (infer.check_localize_args)."""
    issues = []
    if not values.get('localize'):
        if values.get('localize_features'):
            issues.append('The feature folder only applies with "Localise actions".')
        if cfg.checkpoint_path is not None and Path(cfg.checkpoint_path).name == 'ctxpl_checkpoint.pt' and not values.get('ensemble'):
            issues.append('This run is a localisation run (Task = localization): tick "Localise actions (a CtxPL run)".')
        return issues
    if values.get('ensemble'):
        issues.append('Localisation uses one trained run, not an ensemble.')
    if values.get('timeline'):
        issues.append('Choose either the timeline or localisation, not both.')
    if values.get('explain'):
        issues.append('Choose either localisation or "Explain the first videos", not both (a localisation run has no heatmaps).')
    if cfg.modality not in (None, 'video'):
        issues.append('Localisation is for video runs.')
    truth = values.get('ground_truth')
    if truth and not Path(truth).is_file():
        issues.append(f'Ground-truth file not found: {truth}')
    return issues


@dataclass
class InferenceResults:
    out_dir: Path
    predictions: Optional[pd.DataFrame] = None
    metrics: Optional[dict] = None
    warnings: list[str] = field(default_factory=list)


def read_inference_results(out_dir: Path) -> InferenceResults:
    """Best-effort read of what one infer.py run left behind."""
    out_dir = Path(out_dir)
    results = InferenceResults(out_dir=out_dir)
    predictions_path = out_dir / 'predictions.csv'
    if predictions_path.exists():
        try:
            # As text: a class called 007, 1 or NA is a name, not a number or a missing value.
            # Per column, because keep_default_na=False would turn empty numeric cells into text.
            results.predictions = pd.read_csv(predictions_path, converters={'predicted_label': str, 'true_label': str})
        except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            results.warnings.append(f'predictions.csv: {exc}')
    segments_path = out_dir / 'segments.csv'
    if results.predictions is None and segments_path.exists():  # infer.py --timeline: segments instead of predictions
        try:
            results.predictions = pd.read_csv(segments_path, converters={'label': str, 'video-id': str})
        except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            results.warnings.append(f'segments.csv: {exc}')
        timeline_metrics = out_dir / 'timeline_metrics.json'
        if timeline_metrics.exists():
            try:
                m = json.loads(timeline_metrics.read_text(encoding='utf-8-sig'))
                dm, be = m['detection_map'], m['boundary_error']
                results.metrics = {**{f'mAP@tIoU {t}': v for t, v in dm['map_per_threshold'].items() if t in ('0.3', '0.5', '0.7')},
                                   'average mAP (tIoU 0.1-0.7)': dm['averages']['avg_0.1_0.7'],
                                   'boundary error (s, tIoU 0.5)': be['mean_seconds'],
                                   'ground-truth segments': dm['n_ground_truth'], 'predicted segments': dm['n_predictions']}
                tr = (m.get('temporal_concentration') or {}).get('summary') or {}
                if tr.get('clips_scored'):
                    results.metrics['class score inside true segments (x flat)'] = round(float(tr['geometric_mean']), 3)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                results.warnings.append(f'timeline_metrics.json: {exc}')
    metrics_path = out_dir / 'inference_metrics.json'
    if metrics_path.exists():
        try:
            results.metrics = json.loads(metrics_path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as exc:
            results.warnings.append(f'inference_metrics.json: {exc}')
    reliance_path = out_dir / 'explanations' / 'background_reliance.json'
    if reliance_path.exists():  # infer.py --explain --explain_masks
        try:
            summary = json.loads(reliance_path.read_text(encoding='utf-8-sig'))
            r = summary['ratio']
            if r.get('clips_scored'):
                shown = {'heatmap on the subject (x uniform)': round(float(r['geometric_mean']), 3),
                         'heatmap on the subject, 95 % CI': (f"{r['ci95'][0]:.2f}-{r['ci95'][1]:.2f}" if r.get('ci95')
                                                              else f"none (fewer than {summary.get('min_videos_for_interval', 10)} videos)"),
                         'clips with masks': r['clips_scored'], 'videos with masks': r['videos']}
                centre = summary.get('vs_centre_prior') or {}
                if centre.get('times_larger') is not None:
                    shown['vs a centred Gaussian heatmap (x)'] = round(float(centre['times_larger']), 3)
                results.metrics = {**(results.metrics or {}), **shown}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            results.warnings.append(f'background_reliance.json: {exc}')
    return results
