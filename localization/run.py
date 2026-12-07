"""``deeptune.py --modality video --task localization`` and ``infer.py --localize`` (Phase 4 B4).

Training run layout (under ``<out>/deeptune-<date>-expN/``)::

    trainval_output_<id>/ctxpl_checkpoint.pt   weights + prototypes + classes + settings
    trainval_output_<id>/cli_arguments.json    every flag (save_args)
    trainval_output_<id>/training_log.csv      losses and validation mAP per evaluation
    trainval_output_<id>/training_record.json  selection, timings, prototype counts
    data_splits_<id>/label_mapping.json, splits.csv
    test_output_<id>/                          the test videos: segments.csv, timeline/<video>/{timeline.csv,
                                               segments.json}, timeline_run.json, and with ground truth
                                               timeline_metrics.json, localization_metrics.json, full_metrics.json

``infer.py --localize`` writes the same files as ``test_output`` for new videos, extracting their features first with
the settings the training features were extracted with (recorded in the checkpoint).
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from localization.config import PAPER_BATCH_SIZE, PAPER_LEARNING_RATE, PAPER_SEED, localization_settings
from localization.proposals import write_video_outputs
from localization.train import (CHECKPOINT_NAME, bank_from, load_checkpoint, localize_videos, save_checkpoint,
                                score_localization, train_ctxpl, write_json)

SEGMENT_COLUMNS = ['video-id', 't-start', 't-end', 'label', 'score']


def _device():
    from options import DEVICE
    return DEVICE


def load_data(settings: dict, df, classes=None, require_split: bool = True):
    from localization.data import load_cache_videos, load_co2net_videos
    if settings['feature_format'] == 'co2net':
        return load_co2net_videos(settings['features'], df, settings.get('d_rgb') or 1024, settings.get('d_motion') or 1024,
                                  float(settings['feature_fps']), int(settings['feature_stride_frames']))
    return load_cache_videos(settings['features'], df, settings.get('loc_ground_truth'), classes, settings.get('d_rgb'),
                             settings.get('d_motion'), require_split=require_split)


def write_localization_outputs(out_dir, head, videos, classes, settings, device, ambiguous=None, extra_record=None) -> dict:
    """Localise `videos` and write Part A's files; returns the run record (with metrics when ground truth exists)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = localize_videos(head, videos, classes, settings, device, ambiguous, keep_outputs=True)
    table = result['segments']
    record = {'settings': {k: v for k, v in settings.items() if k != 'extraction'}, 'classes': list(classes), 'videos': [],
              **(extra_record or {})}
    for video in videos:
        pred = result['outputs'][video.video_id]
        rows = table[table['video-id'] == video.video_id].to_dict('records')
        paths = write_video_outputs(out_dir / 'timeline' / video.video_id, video.video_id, video.clock, classes, pred['cas'],
                                    pred['attn'], rows, {'method': 'ctxpl', **record['settings']}, pred['uncertainty'])
        record['videos'].append({'video': video.video_id, 'video_id': video.video_id, 'duration_sec': round(video.clock.end_sec, 3),
                                 'windows': video.num_snippets, 'scored_windows': video.num_snippets, 'segments': len(rows),
                                 'clock': video.clock.to_dict(), 'folder': str(paths['segments'].parent)})
    table[SEGMENT_COLUMNS].to_csv(out_dir / 'segments.csv', index=False)
    table.to_csv(out_dir / 'segments_snippets.csv', index=False)
    record['total_windows'] = record['scored_windows'] = int(sum(v.num_snippets for v in videos))
    metrics = score_localization(result, videos, classes)
    if metrics is not None:
        record['metrics'] = metrics
        write_json(out_dir / 'localization_metrics.json', metrics)
        flat = {key: metrics[key] for key in ('classification_map', 'classification_accuracy') if key in metrics}
        if 'detection_map' in metrics:
            write_json(out_dir / 'timeline_metrics.json', {k: metrics[k] for k in ('detection_map', 'boundary_error', 'n_videos')})
            dm = metrics['detection_map']
            flat.update({**{f'mAP@tIoU {t}': v for t, v in dm['map_per_threshold'].items()}, **dm['averages'],
                         'boundary_error_seconds': metrics['boundary_error']['mean_seconds'],
                         'reference_units_avg_0.1_0.7': metrics['reference_units_detection_map']['averages']['avg_0.1_0.7']})
        write_json(out_dir / 'full_metrics.json', flat)
    write_json(out_dir / 'timeline_run.json', record)
    return record


def _seed(args, training_options) -> int:
    if training_options is not None and training_options.seed is not None:
        return int(training_options.seed)
    return 42 if args.fixed_seed else PAPER_SEED


def train_from_args(args, run_dir: Path, training_options=None, given: Sequence[str] = ()) -> int:
    """deeptune.py --task localization. `run_dir` is the experiment folder; `given` the flags on the command line."""
    import torch
    from localization.data import TEST, TRAIN, VAL, carve_validation, check_disjoint
    from localization.model import CtxPLHead
    from options import UNIQUE_ID
    device = _device()
    settings = localization_settings(args)
    seed = _seed(args, training_options)
    learning_rate = args.learning_rate if 'learning_rate' in given else PAPER_LEARNING_RATE
    batch_size = args.batch_size if 'batch_size' in given else PAPER_BATCH_SIZE
    torch.manual_seed(seed)
    data = load_data(settings, args.df)
    carve_validation(data.videos, float(settings['loc_val_fraction']), seed)
    check_disjoint(data.videos)
    train, val, test = data.split(TRAIN), data.split(VAL), data.split(TEST)
    print(f'CtxPL localisation: {len(data.classes)} classes, {len(train)} train / {len(val)} val / {len(test)} test videos, '
          f'features {data.d_rgb} rgb + {data.d_motion} motion ({data.source["format"]}); lr {learning_rate}, batch {batch_size}, '
          f'seed {seed}.')
    if int(settings['max_iter']) > 0 and not train:
        raise SystemExit('No training videos (split train).')
    run_dir = Path(run_dir)
    train_dir, split_dir, test_dir = (run_dir / f'trainval_output_{UNIQUE_ID}', run_dir / f'data_splits_{UNIQUE_ID}',
                                      run_dir / f'test_output_{UNIQUE_ID}')
    for folder in (train_dir, split_dir):
        folder.mkdir(parents=True, exist_ok=True)
    write_json(split_dir / 'label_mapping.json', {name: i for i, name in enumerate(data.classes)})
    pd.DataFrame([{'video_id': v.video_id, 'split': v.split, 'group': v.group, 'labels': ';'.join(
        c for c, h in zip(data.classes, v.labels) if h), 'snippets': v.num_snippets} for v in data.videos]).to_csv(
        split_dir / 'splits.csv', index=False)

    head = CtxPLHead(len(data.classes), data.d_rgb, data.d_motion, float(settings['dropout_ratio'])).to(device)
    bank = bank_from(settings, len(data.classes))
    start = 0
    if settings.get('pretrained_ckpt'):
        loaded = load_checkpoint(settings['pretrained_ckpt'], device)
        if loaded.get('classes') and list(loaded['classes']) != list(data.classes):
            raise SystemExit(f"{settings['pretrained_ckpt']} was trained on the classes {loaded['classes']}, not {data.classes}.")
        head.load_state_dict(loaded['model_state_dict'], strict=True)
        if loaded.get('prototypes'):
            bank.load_state_dict(loaded['prototypes'], device)
        print(f"Loaded {settings['pretrained_ckpt']} strictly ({loaded.get('format')}).")
    args.save_args(train_dir)
    record = {'seed': seed, 'learning_rate': learning_rate, 'batch_size': batch_size, 'device': str(device),
              'features': data.source, 'classes': data.classes,
              'videos': {'train': len(train), 'val': len(val), 'test': len(test)}}
    if int(settings['max_iter']) > start:
        record['training'] = train_ctxpl(head, bank, train, val, data.classes, settings, device, learning_rate, batch_size, seed,
                                         log_path=train_dir / 'training_log.csv', start_iteration=start)
    settings_saved = dict(settings, extraction=data.source.get('extraction_arguments'), feature_streams=data.source.get('streams'),
                          learning_rate=learning_rate, batch_size=batch_size, seed=seed)
    save_checkpoint(train_dir / CHECKPOINT_NAME, head, bank, data.classes, settings_saved, int(settings['max_iter']),
                    {'feature_source': data.source})
    write_json(train_dir / 'training_record.json', record)
    if test:
        test_record = write_localization_outputs(test_dir, head, test, data.classes, settings, device, data.ambiguous,
                                                 {'split': 'test', 'checkpoint': str(train_dir / CHECKPOINT_NAME)})
        m = test_record.get('metrics')
        if m and 'detection_map' not in m and 'classification_map' in m:
            print(f"Test: classification mAP {m['classification_map']:.4f}"
                  + (f", accuracy {m['classification_accuracy']:.4f}" if 'classification_accuracy' in m else '')
                  + ' (no ground-truth segments, so no detection mAP)')
        elif m:
            dm = m['detection_map']
            print('Test: ' + ', '.join(f'mAP@{t} {v:.4f}' for t, v in dm['map_per_threshold'].items())
                  + f"; avg 0.1-0.5 {dm['averages']['avg_0.1_0.5']:.4f}, avg 0.1-0.7 {dm['averages']['avg_0.1_0.7']:.4f}; "
                  f"boundary error {m['boundary_error']['mean_seconds']} s; reference units avg 0.1-0.7 "
                  f"{m['reference_units_detection_map']['averages']['avg_0.1_0.7']:.4f}")
        print(f'Segments of the {len(test)} test videos: {test_dir / "segments.csv"}')
    print(f'Checkpoint: {train_dir / CHECKPOINT_NAME}')
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# infer.py --localize
# ---------------------------------------------------------------------------------------------------------------------
def _extraction_kwargs(recorded: dict) -> dict:
    from extract_features import extract_features
    accepted = set(inspect.signature(extract_features).parameters) - {'data', 'out', 'device', 'record_arguments'}
    kwargs = {k: v for k, v in (recorded or {}).items() if k in accepted and v is not None}
    kwargs['streams'] = ['rgb', 'motion']
    return kwargs


def localize_from_args(args, videos: Sequence[str], features_dir: Optional[Path] = None) -> int:
    """infer.py --localize: features (extracted if missing) -> head -> segments, for `videos` (file paths)."""
    from analysis.timeline import _unique_ids
    from localization.model import CtxPLHead
    device = _device()
    loaded = load_checkpoint(args.checkpoint, device)
    if 'classes' not in loaded:
        raise SystemExit(f'{args.checkpoint} is a bare CtxPL state_dict without class names or feature settings. Evaluate it '
                         'with deeptune.py --task localization --pretrained_ckpt ... --max_iter 0 on its dataset.')
    settings = loaded['settings']
    if settings.get('feature_format') != 'cache':
        raise SystemExit('This run was trained on CO2-Net features, which DeepTune cannot extract for new videos; evaluate '
                         'it with deeptune.py --task localization --pretrained_ckpt ... --max_iter 0.')
    recorded = settings.get('extraction') or {}
    if not recorded:
        raise SystemExit('The checkpoint does not record how its features were extracted (cli_arguments.json of the feature '
                         'folder), so new features cannot be made to match.')
    features_dir = Path(features_dir or Path(args.out) / 'features')
    features_dir.mkdir(parents=True, exist_ok=True)
    ids = _unique_ids([str(v) for v in videos])
    manifest = pd.DataFrame({'videos': [str(v) for v in videos], 'video_id': ids, 'labels': [''] * len(ids)})
    from extract_features import extract_features
    report = extract_features(manifest, features_dir, **_extraction_kwargs(recorded), device=device,
                              record_arguments={**recorded, 'data': '(infer.py --localize)', 'out': str(features_dir)})
    if report.failed:
        raise SystemExit(f'Feature extraction failed for {len(report.failed)} video(s): {report.failed[:3]}')
    print(f'Features in {features_dir}: extracted {report.extracted}, reused {report.skipped}.')
    classes = list(loaded['classes'])
    infer_settings = dict(settings, features=str(features_dir), loc_ground_truth=str(args.ground_truth) if args.ground_truth else None)
    data = load_data(infer_settings, manifest, classes=classes, require_split=False)
    if (data.d_rgb, data.d_motion) != (loaded['d_rgb'], loaded['d_motion']):
        raise SystemExit(f"The features are {data.d_rgb} + {data.d_motion} wide; the model expects {loaded['d_rgb']} + "
                         f"{loaded['d_motion']}.")
    head = CtxPLHead(len(classes), loaded['d_rgb'], loaded['d_motion'], float(settings.get('dropout_ratio', 0.7))).to(device)
    head.load_state_dict(loaded['model_state_dict'], strict=True)
    record = write_localization_outputs(args.out, head, data.videos, classes, settings, device, None,
                                       {'checkpoint': str(args.checkpoint), 'features': str(features_dir),
                                        'sources': dict(zip(ids, map(str, videos)))})
    print(f'Wrote {sum(v["segments"] for v in record["videos"])} segment(s) for {len(record["videos"])} video(s) to '
          f'{Path(args.out) / "segments.csv"}; per-video timelines in {Path(args.out) / "timeline"}')
    if 'detection_map' in record.get('metrics', {}):
        dm = record['metrics']['detection_map']
        print(f"Localisation mAP@0.5 = {dm['map_per_threshold']['0.5']:.3f}, avg mAP 0.1-0.7 = {dm['averages']['avg_0.1_0.7']:.3f}, "
              f"boundary error = {record['metrics']['boundary_error']['mean_seconds']} s")
    print('Inference complete.')
    return 0
