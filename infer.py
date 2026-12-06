"""DeepTune's Test/Inference CLI: load a previously trained model (a
checkpoint from a completed deeptune.py run) and run it on new data.

Mirrors deeptune.py's one-call shape (one flat argparse CLI, one output
directory per invocation) but for prediction instead of training: given
--checkpoint and enough of the original run's model-build settings (model
version, number of classes, etc. -- exactly what desktop/config.py's
InferenceConfig carries over from the picked run's own cli_arguments.json)
plus --data pointing at new data, it writes predictions.csv (one row per
sample: predicted class/value, confidence, and true label/error when the
new data has one) and, only when the new data had labels to compare
against, inference_metrics.json (aggregate accuracy or MAE/RMSE).

Usage:
    python infer.py --modality images --checkpoint <path> --data <folder>
        --out <dir> --model_version resnet18 --num_classes 3 --mode cls
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from handlers.video_arch import add_video_arch_arguments, pooling_argument, pooling_from_args, resolve_model_version, spec_num_frames
from inference.common import error_calibration_report, summarize_predictions
from inference.data import (
    IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, load_labeled_or_flat_files, load_single_file,
    load_tabular_like, load_video_manifest_for_inference,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Run a trained DeepTune model on new data.', allow_abbrev=False)
    p.add_argument('--modality', required=True, choices=['images', 'text', 'tabular', 'timeseries', 'video'])
    p.add_argument('--checkpoint', type=Path, default=None, help="The run's checkpoint (file or directory, per modality). Required unless --ensemble is given.")
    p.add_argument('--ensemble', nargs='+', type=Path, default=None, metavar='RUN',
                   help="Video only: average class probabilities over these trained runs (checkpoint files or their folders), each with the settings it recorded, instead of --checkpoint.")
    p.add_argument('--allow_unverified_labels', action='store_true',
                   help="With --ensemble: average runs even if what their class indices mean cannot be verified. The result says so.")
    p.add_argument('--data', required=True, type=Path, help='New data: a folder (images/video) or a CSV/XLSX/parquet file.')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--label_mapping', type=Path, default=None, help="The original run's data_splits_*/label_mapping.json, if any.")

    # Images/video model-build settings.
    p.add_argument('--model_version', default=None)
    p.add_argument('--model_str', choices=['BERT', 'gpt2'], default=None, help='Text model family (text modality only).')
    p.add_argument('--num_classes', type=int, default=2)
    p.add_argument('--mode', choices=['cls', 'reg'], default='cls')
    p.add_argument('--added_layers', type=int, default=2)
    p.add_argument('--embed_size', type=int, default=1000)
    p.add_argument('--lora_rank', type=int, default=None,
                   help="LoRA rank of a native video PEFT model. Default: the run's cli_arguments.json; "
                        'a run recorded without it used --embed_size as the rank.')
    p.add_argument('--freeze-backbone', action='store_true')
    p.add_argument('--use-peft', action='store_true')

    # Video only.
    p.add_argument('--num_frames', type=int, default=8)
    p.add_argument('--pooling', type=pooling_argument, default='mean',
                   help="Frame pooling (mean, attention, single_frame) or the architecture spec the run recorded.")
    add_video_arch_arguments(p)
    # Video data layer: the run's recorded sampling/decoding settings (cli_arguments.json).
    from handlers.video_args import add_video_data_arguments
    add_video_data_arguments(p, training=False)

    p.add_argument('--no_abstain', action='store_true',
                   help="Video classification: ignore the run's abstention.json and give every clip's prediction. By default a run fitted with --target_error says \"not sure\" in the decision column.")

    # Video timeline (analysis/timeline.py).
    t = p.add_argument_group('Video timeline', 'Slide the trained clip classifier over each video: what happens when.')
    t.add_argument('--timeline', action='store_true',
                   help='Video classification: score overlapping windows of each video and write timeline.csv and '
                        'segments.json per video (plus segments.csv for all videos) instead of one prediction per video.')
    t.add_argument('--window_sec', type=float, default=2.0, help='Timeline window length in seconds (default 2).')
    t.add_argument('--stride_sec', type=float, default=1.0, help='Seconds between window starts (default 1).')
    t.add_argument('--smooth_windows', type=int, default=3,
                   help='Running-median width in windows (odd; 1 = no smoothing; default 3).')
    t.add_argument('--min_segment_sec', type=float, default=0.0,
                   help='Segments shorter than this are merged into a neighbour (default 0 = keep all).')
    t.add_argument('--background_label', nargs='+', default=[], metavar='LABEL',
                   help='Classes that mean "nothing happening"; left out of the segments (e.g. --background_label background idle).')
    t.add_argument('--min_confidence', type=float, default=0.0,
                   help='Windows whose top probability is below this are "uncertain" and left out (default 0).')
    t.add_argument('--skip_static', type=float, default=None, metavar='THRESHOLD',
                   help='Skip windows whose mean motion (--timeline_motion) is below THRESHOLD instead of scoring '
                        'them (SCSampler-style; off by default). Units: mean |motion vector| (codec) or mean grey-level '
                        'change 0-255 (framediff).')
    t.add_argument('--timeline_motion', choices=['auto', 'codec', 'framediff'], default='auto',
                   help='Motion signal for --skip_static (default auto: codec motion vectors, else frame differences).')
    t.add_argument('--ground_truth', type=Path, default=None,
                   help='CSV of video-id,t-start,t-end,label (video-id = file name without extension): also writes '
                        'timeline_metrics.json with detection mAP at tIoU 0.1-0.9 and boundary error. Also used by --localize.')

    # Action localisation (localization/run.py, a deeptune.py --task localization run).
    g = p.add_argument_group('Action localisation', 'A CtxPL run (deeptune.py --task localization): where each action happens.')
    g.add_argument('--localize', action='store_true',
                   help='Run a localisation checkpoint (ctxpl_checkpoint.pt) on new videos: their snippet features are '
                        'extracted with the settings the run recorded (unless already in --localize_features), then '
                        'timeline.csv / segments.json per video and segments.csv are written, as with --timeline.')
    g.add_argument('--localize_features', type=Path, default=None,
                   help='With --localize: feature folder to reuse or fill (default <out>/features).')

    # Explanations (explain/, feature F3).
    e = p.add_argument_group('Explain (video classification)', 'Where and when the model looked, for the first videos.')
    e.add_argument('--explain', action='store_true',
                   help='Also explain the first --explain_max videos: Grad-CAM heatmaps over the frames the model saw '
                        '(gradient x input for transformer backbones) and the drop in the predicted class when each '
                        'frame is hidden. Written to <out>/explanations/; predictions.csv gets an explanation column.')
    e.add_argument('--explain_max', type=int, default=3, help='Videos to explain (default 3; each takes a few model passes).')
    e.add_argument('--explain_window', type=int, default=1,
                   help='Frames hidden at once for the temporal importance (default 1).')
    e.add_argument('--explain_sanity', action='store_true',
                   help='Also run the randomised-weights check: the map from a randomly re-initialised copy of the model '
                        'must differ from the real one (rank correlation below 0.5), or the map shows the input, not the model.')
    e.add_argument('--explain_masks', type=Path, default=None,
                   help='Background reliance: a Segment output folder (<folder>/<video name>/masks.npz, from segment.py or '
                        'Analyse Video > Segment) or a CSV with video,masks columns. Each explained video gets the share of '
                        'its heatmap on the segmented subject against the share of the frame the subject covers (1 = no '
                        'better than uniform); summary in <out>/explanations/background_reliance.json.')

    # Tabular only.
    p.add_argument('--target', default='labels')
    p.add_argument('--finetuning-mode', action='store_true', help='TabPFN only.')

    # Timeseries only.
    p.add_argument('--time_idx_column', default='labels')
    p.add_argument('--max_encoder_length', type=int, default=30)
    p.add_argument('--group_ids', nargs='+', default=None)
    p.add_argument('--history_df', nargs='*', type=Path, default=[],
                   help="The original run's train/val split parquet files, supplying history for DeepAR.")
    return p


# Each member of an ensemble uses what its run recorded, so any other flag would be ignored: such flags are refused.
ENSEMBLE_FLAGS = {'modality', 'ensemble', 'data', 'out', 'batch_size', 'label_mapping', 'accept_weights_licence', 'allow_unverified_labels'}


def _load_new_data(args: argparse.Namespace):
    """Returns (dataframe, has_labels) for --data, per modality."""
    if args.modality == 'images':
        if args.data.is_dir():
            return load_labeled_or_flat_files(args.data, IMAGE_EXTENSIONS, 'images')
        if args.data.is_file() and args.data.suffix.lower() in IMAGE_EXTENSIONS:
            return load_single_file(args.data, 'images'), False
        raise ValueError('Images inference needs a folder of image files, or a single image file.')
    if args.modality == 'video':
        if args.data.is_dir():
            # File paths, not bytes: clips are decoded lazily and never all held in memory.
            return load_labeled_or_flat_files(args.data, VIDEO_EXTENSIONS, 'videos', read_bytes=False)
        if args.data.suffix.lower() in ('.csv', '.xlsx'):
            return load_video_manifest_for_inference(args.data, read_bytes=False)
        if args.data.is_file() and args.data.suffix.lower() in VIDEO_EXTENSIONS:
            return load_single_file(args.data, 'videos', read_bytes=False), False
        raise ValueError('Video inference needs a folder of clips, a single clip, or a CSV/XLSX list of video paths.')
    df = load_tabular_like(args.data)
    if args.modality == 'text':
        return df, 'labels' in df.columns
    if args.modality == 'tabular':
        return df, args.target in df.columns
    return df, args.target in df.columns  # timeseries


# Video settings that define how test clips are built. When a flag is not given
# on the command line, the checkpoint run's cli_arguments.json supplies it (the
# desktop Test page passes them explicitly). --num_workers is deliberately not
# inherited: it describes the training machine, not the pipeline. Nor is
# --frame_cache: the folder is machine-specific, and only the resize it implied
# belongs to the pipeline. The parser refuses abbreviations, because an abbreviated
# flag would not count as given and the recorded value would silently replace it.
# added_layers and embed_size shape the head (its embedding layer), so they come from the record too, as an
# ensemble member's do (inference/ensemble.py); the defaults 2 and 1000 would rebuild another head.
RECORDED_VIDEO_SETTINGS = ('num_frames', 'pooling', 'video_backend', 'temporal_sampling', 'clip_stride',
                           'clip_duration_sec', 'motion_source', 'test_clips', 'test_crops', 'lora_rank', 'frame_cache_size', 'frame_resize',
                           'added_layers', 'embed_size')


def _recorded_run_arguments(checkpoint: Path) -> dict:
    """cli_arguments.json saved next to (or inside) the checkpoint, or {}."""
    checkpoint = Path(checkpoint)
    path = (checkpoint if checkpoint.is_dir() else checkpoint.parent) / 'cli_arguments.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def apply_recorded_video_settings(args: argparse.Namespace, argv: list[str]) -> dict:
    """Fill video settings the user did not pass with the run's recorded values.
    Returns {name: value} actually used for every recorded setting."""
    given = {token.split('=', 1)[0][2:] for token in argv if token.startswith('--')}
    recorded = _recorded_run_arguments(args.checkpoint)
    parser = build_parser()
    used = {}
    for name in (*RECORDED_VIDEO_SETTINGS, 'motion_cache'):
        value = recorded.get(name)
        if value is None and name in ('added_layers', 'embed_size'):  # flags left out: the head the run built (H1)
            value = recorded.get(f'effective_{name}')
        if name not in given and value is not None:
            try:  # re-validate the recorded value with the flag's own parser
                setattr(args, name, parser.parse_args(_required_stub() + [f'--{name}', str(value)]).__dict__[name])
            except SystemExit:
                print(f'Ignoring the recorded {name}={value!r}: not a valid value for this version.')
        used[name] = getattr(args, name)
    if recorded:
        trained_resize = recorded.get('frame_resize')
        if trained_resize is None:
            trained_resize = recorded.get('frame_cache_size', 256) if recorded.get('frame_cache') else 0
        try:
            trained_resize = parser.parse_args(_required_stub() + ['--frame_resize', str(trained_resize)]).frame_resize
        except SystemExit:
            raise ValueError('The recorded frame resize is invalid; cannot reconstruct the trained pixel pipeline.')
        if 'frame_resize' not in given:
            args.frame_resize = args.frame_cache_size if 'frame_cache_size' in given else trained_resize
        if args.frame_resize != trained_resize:
            print(f'WARNING: frame resize mismatch: trained={trained_resize}, inference={args.frame_resize}. '
                  'This changes the pixel pipeline.')
        used['frame_resize'] = args.frame_resize
    elif args.frame_cache and args.frame_resize is None:
        print(f'WARNING: no cli_arguments.json next to the checkpoint, so the trained frame resize is unknown; '
              f'--frame_cache shrinks frames to {args.frame_cache_size}. Pass --frame_resize to set it.')
    return used if recorded else {}


TIMELINE_ONLY_FLAGS = ('window_sec', 'stride_sec', 'smooth_windows', 'min_segment_sec', 'background_label',
                       'min_confidence', 'skip_static', 'timeline_motion', 'ground_truth')


def check_localize_args(args: argparse.Namespace, argv: list[str], parser: argparse.ArgumentParser) -> None:
    """--localize flags, checked before anything loads. A localisation run refuses to be tested as a clip model."""
    given = {token.split('=', 1)[0][2:] for token in argv if token.startswith('--')}
    if not args.localize:
        if 'localize_features' in given:
            parser.error('--localize_features only applies with --localize.')
        if args.checkpoint is not None and _recorded_run_arguments(args.checkpoint).get('task') == 'localization':
            parser.error('This is a localisation run (deeptune.py --task localization): add --localize.')
        return
    if args.modality != 'video' or args.ensemble:
        parser.error('--localize is for one trained localisation run (--modality video --checkpoint ...).')
    if args.timeline:
        parser.error('--localize and --timeline are two different analyses; choose one.')
    if args.explain:
        parser.error('--explain is for clip classifiers; a localisation run has no heatmaps. Choose --localize or --explain.')
    if args.ground_truth is not None and not args.ground_truth.is_file():
        parser.error(f'--ground_truth {args.ground_truth} does not exist.')


def check_timeline_args(args: argparse.Namespace, argv: list[str], parser: argparse.ArgumentParser) -> None:
    """Timeline flags are validated before any model or video is loaded."""
    given = {token.split('=', 1)[0][2:] for token in argv if token.startswith('--')}
    if not args.timeline:
        if getattr(args, 'localize', False):
            given.discard('ground_truth')
        stray = [f'--{f}' for f in TIMELINE_ONLY_FLAGS if f in given]
        if stray:
            parser.error(f'{", ".join(stray)} only apply with --timeline.')
        return
    if args.modality != 'video' or args.ensemble:
        parser.error('--timeline is for one trained video model (--modality video --checkpoint ...).')
    if args.mode != 'cls':
        parser.error('--timeline needs a classification run (--mode cls).')
    if args.window_sec <= 0 or args.stride_sec <= 0:
        parser.error('--window_sec and --stride_sec must be > 0.')
    if args.stride_sec > args.window_sec:
        parser.error('--stride_sec larger than --window_sec would leave parts of the video unscored.')
    if args.smooth_windows < 1 or args.smooth_windows % 2 == 0:
        parser.error('--smooth_windows must be an odd number >= 1.')
    if args.min_segment_sec < 0:
        parser.error('--min_segment_sec must be >= 0.')
    if not 0 <= args.min_confidence <= 1:
        parser.error('--min_confidence must be between 0 and 1.')
    if args.skip_static is not None and args.skip_static < 0:
        parser.error('--skip_static must be >= 0.')
    if args.ground_truth is not None and not args.ground_truth.is_file():
        parser.error(f'--ground_truth {args.ground_truth} does not exist.')


EXPLAIN_ONLY_FLAGS = ('explain_max', 'explain_window', 'explain_sanity', 'explain_masks')


def check_explain_args(args: argparse.Namespace, argv: list[str], parser: argparse.ArgumentParser) -> None:
    given = {token.split('=', 1)[0][2:] for token in argv if token.startswith('--')}
    if not args.explain:
        stray = sorted(f'--{f}' for f in EXPLAIN_ONLY_FLAGS if f in given)
        if stray:
            parser.error(f'{", ".join(stray)} only apply with --explain.')
        return
    if args.modality != 'video' or args.timeline:
        parser.error('--explain is for one trained video model, without --timeline.')
    if args.mode != 'cls':
        parser.error('--explain needs a classification run (--mode cls).')
    if args.explain_max < 1:
        parser.error('--explain_max must be at least 1.')
    if args.explain_window < 1:
        parser.error('--explain_window must be at least 1.')
    if args.explain_masks is not None and not args.explain_masks.exists():
        parser.error(f'--explain_masks {args.explain_masks} does not exist.')


def _run_timeline(args: argparse.Namespace, df, label_mapping) -> int:
    """infer.py --timeline: every window goes through the run's own clip pipeline (predict_video)."""
    import numpy as np

    from analysis.timeline import run_video_timelines
    from datasets.video_datasets import video_options_from_args
    from inference.video import predict_video
    if 'videos' not in df.columns or not all(isinstance(v, (str, Path)) for v in df['videos']):
        raise SystemExit('--timeline needs video files (a folder, a single clip, or a CSV of paths), not clip bytes.')
    index_to_name = {int(v): str(k) for k, v in (label_mapping or {}).items()}
    class_names = [index_to_name.get(k, str(k)) for k in range(args.num_classes)]
    unknown = sorted(set(args.background_label) - set(class_names))
    if unknown:
        raise SystemExit(f'--background_label {", ".join(unknown)} is not one of the classes {class_names}'
                         + ('' if label_mapping else ' (pass --label_mapping to use class names)') + '.')
    options = video_options_from_args(args)

    def score_rows(frame):
        result = predict_video(
            frame, args.checkpoint, args.model_version, args.num_classes, args.added_layers, args.embed_size,
            args.freeze_backbone, args.mode, args.use_peft, args.batch_size, args.num_frames, args.pooling,
            label_mapping, video_options=options, with_probabilities=True, abstain=False,
            **({} if args.lora_rank is None else {'lora_rank': args.lora_rank}))
        return np.stack([result[f'probability_{k}'].to_numpy(dtype=float) for k in range(args.num_classes)], axis=1)

    settings = {'window_sec': args.window_sec, 'stride_sec': args.stride_sec, 'smooth_windows': args.smooth_windows,
                'min_segment_sec': args.min_segment_sec, 'background': list(args.background_label),
                'min_confidence': args.min_confidence, 'skip_static': args.skip_static,
                'motion_source': args.timeline_motion, 'checkpoint': str(args.checkpoint),
                'model_version': args.model_version, 'num_frames': args.num_frames, 'pooling': args.pooling,
                'temporal_sampling': getattr(args, 'temporal_sampling', None)}
    try:
        record = run_video_timelines([str(v) for v in df['videos']], args.out, class_names, score_rows, settings,
                                     backend=options.video_backend, ground_truth=args.ground_truth)
    except ValueError as exc:
        if str(exc).startswith('--ground_truth:'):
            raise SystemExit(str(exc)) from None
        raise
    print(f'Wrote {sum(v["segments"] for v in record["videos"])} segment(s) for {len(record["videos"])} video(s) '
          f'to {args.out / "segments.csv"}; per-video timelines in {args.out / "timeline"}')
    if 'metrics' in record:
        m = record['metrics']
        print(f'Timeline mAP@0.5 = {m["detection_map"]["map_per_threshold"]["0.5"]:.3f}, '
              f'avg mAP 0.1-0.7 = {m["detection_map"]["averages"]["avg_0.1_0.7"]:.3f}, '
              f'boundary error = {m["boundary_error"]["mean_seconds"]} s')
    print('Inference complete.')
    return 0


def _required_stub() -> list[str]:
    return ['--modality', 'video', '--checkpoint', '.', '--data', '.', '--out', '.']


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.ensemble:
        if args.modality != 'video':
            parser.error('--ensemble is for the video modality.')
        ignored = sorted({token.split('=', 1)[0][2:] for token in argv if token.startswith('--')} - ENSEMBLE_FLAGS)
        if ignored:
            parser.error(f'--ensemble runs each member with the settings it recorded, so these flags would be ignored: --{", --".join(ignored)}.')
        from inference.ensemble import ensemble_runs
        ensemble_runs(args.ensemble, args.data, args.out, args.batch_size, args.label_mapping, args.accept_weights_licence, args.allow_unverified_labels)
        return 0
    if args.checkpoint is None:
        parser.error('--checkpoint is required unless --ensemble is given.')
    if args.allow_unverified_labels:
        parser.error('--allow_unverified_labels only applies with --ensemble.')
    check_timeline_args(args, argv, parser)
    check_explain_args(args, argv, parser)
    check_localize_args(args, argv, parser)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.modality == 'video':
        used = apply_recorded_video_settings(args, argv)
        from handlers.video_backbones import accept_weights_licences, is_hub_video_backbone
        accept_weights_licences(args.accept_weights_licence)  # or the acceptance the run recorded
        accept_weights_licences(_recorded_run_arguments(args.checkpoint).get('accept_weights_licence'))
        if args.model_version and is_hub_video_backbone(args.model_version) and args.pooling == 'mean' and 'pooling' in {t.split('=', 1)[0][2:] for t in argv}:
            parser.error(f'--pooling mean does not apply to {args.model_version}: it reads its tokens through a probe. Use the spec its run recorded.')
        if args.video_arch is not None:  # --video_arch given here; a recorded run's --pooling already holds its architecture
            from utils import is_native_video_architecture
            args.pooling = pooling_from_args(args, num_frames_given='num_frames' in {t.split('=', 1)[0][2:] for t in argv})
            args.num_frames = spec_num_frames(args.pooling, args.num_frames)
            args.model_version = resolve_model_version(args, is_native_video_architecture)
        if used:
            print('Video settings (flags given here, else the run\'s cli_arguments.json): '
                  + ', '.join(f'{k}={v}' for k, v in used.items()))

    label_mapping = None
    if args.label_mapping is not None and args.label_mapping.exists():
        label_mapping = json.loads(args.label_mapping.read_text(encoding='utf-8-sig'))

    df, has_labels = _load_new_data(args)
    print(f'Loaded {len(df)} sample(s) for inference ({"labeled" if has_labels else "unlabeled"}).')

    if args.timeline:
        return _run_timeline(args, df, label_mapping)
    if args.localize:
        if 'videos' not in df.columns or not all(isinstance(v, (str, Path)) for v in df['videos']):
            raise SystemExit('--localize needs video files (a folder, a single clip, or a CSV of paths), not clip bytes.')
        from localization.run import localize_from_args
        return localize_from_args(args, [str(v) for v in df['videos']], args.localize_features)

    if args.modality == 'images':
        from utils import get_model_architecture
        from inference.vision import predict_images
        predictions = predict_images(
            df, args.checkpoint, get_model_architecture(args.model_version), args.model_version,
            args.num_classes, args.added_layers, args.embed_size, args.freeze_backbone,
            args.mode, args.use_peft, args.batch_size, label_mapping,
        )
    elif args.modality == 'video':
        from inference.video import predict_video
        from datasets.video_datasets import video_options_from_args
        predictions = predict_video(
            df, args.checkpoint, args.model_version, args.num_classes, args.added_layers,
            args.embed_size, args.freeze_backbone, args.mode, args.use_peft, args.batch_size,
            args.num_frames, args.pooling, label_mapping, video_options=video_options_from_args(args),
            **({} if args.lora_rank is None else {'lora_rank': args.lora_rank}),
            **({'abstain': False} if args.no_abstain else {}),  # predict_video abstains by default; pass only the opt-out, like lora_rank
        )
        if args.explain:
            from explain.run import explain_predictions
            from options import DEVICE
            attrs = dict(predictions.attrs)
            try:  # explaining is extra: if it cannot run, the predictions are still written
                predictions = explain_predictions(
                    df, predictions, args.out, args.checkpoint, args.model_version, args.num_classes, args.added_layers,
                    args.embed_size, args.freeze_backbone, args.mode, args.use_peft, args.num_frames, args.pooling,
                    label_mapping, video_options_from_args(args), lora_rank=args.lora_rank, max_videos=args.explain_max,
                    window=args.explain_window, sanity=args.explain_sanity, device=DEVICE, masks=args.explain_masks)
            except Exception as exc:  # noqa: BLE001 - reported, the predictions stay
                print(f'WARNING: --explain could not run ({type(exc).__name__}: {exc}); predictions are written without it.')
            predictions.attrs.update(attrs)
    elif args.modality == 'text':
        from inference.text import predict_text
        family = 'bert' if (args.model_str or 'BERT').upper() == 'BERT' else 'gpt2'
        predictions = predict_text(df, args.checkpoint, family, args.batch_size, label_mapping=label_mapping)
    elif args.modality == 'tabular':
        if args.model_version == 'tabpfn':
            from inference.tabular import predict_tabpfn
            predictions = predict_tabpfn(df, args.checkpoint, args.target, args.mode, args.finetuning_mode)
        else:
            from inference.tabular import predict_gandalf
            predictions = predict_gandalf(df, args.checkpoint, args.target)
    elif args.modality == 'timeseries':
        from inference.timeseries import predict_timeseries
        predictions = predict_timeseries(
            df, args.checkpoint, args.history_df, args.time_idx_column, args.target,
            args.batch_size, args.max_encoder_length, args.group_ids,
        )
    else:
        raise ValueError(f'Unsupported modality: {args.modality}')

    predictions_path = args.out / 'predictions.csv'
    predictions.to_csv(predictions_path, index=False)
    if args.modality == 'video':  # which weights these predictions rest on
        from src.video.feature_backbones import run_weight_licence
        from handlers.video_backbones import weights_revision
        (args.out / 'inference_run.json').write_text(json.dumps(
            {'checkpoint': str(args.checkpoint), 'model_version': args.model_version, 'weights_licence': run_weight_licence(args.model_version),
             'weights_revision': weights_revision(args.model_version)}, indent=2), encoding='utf-8')
    print(f'Wrote {len(predictions)} prediction(s) to {predictions_path}')

    # Abstention (R2): what the rule did, and what it does and does not promise.
    abstention = predictions.attrs.get('abstention')
    if abstention is not None:
        from evaluators.abstention import INFERENCE_SUMMARY_FILENAME
        (args.out / INFERENCE_SUMMARY_FILENAME).write_text(json.dumps(abstention, indent=2), encoding='utf-8')

    # summarize_predictions works off column names ('correct' for
    # classification, 'abs_error' for regression) every predict_* function
    # above already writes when the input data had labels, regardless of
    # modality, so one call covers all of them.
    metrics = summarize_predictions(predictions, args.mode)
    # Per-prediction error estimate (A4): with labels and an expected_error
    # column, check stated vs observed error per decile on this new data.
    calibration = error_calibration_report(predictions, args.mode)
    if metrics is not None and calibration is not None:
        from evaluators.error_model import CALIBRATION_STEM, metrics_summary, save_report
        json_path, _ = save_report(calibration, args.out, CALIBRATION_STEM, extra={'split': 'inference'})
        metrics['error_estimate'] = metrics_summary(calibration)
        print(f'Wrote error calibration to {json_path}')
    if metrics is not None and abstention is not None:
        metrics['abstention'] = {k: abstention.get(k) for k in ('answered', 'not_sure', 'answer_rate', 'target_error', 'status', 'guarantee_holds', 'clip_error_among_answered')}
    if metrics is not None:
        metrics_path = args.out / 'inference_metrics.json'
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        print(f'Wrote metrics to {metrics_path}: {metrics}')
    else:
        print('No ground truth available in the new data; predictions only, no accuracy metrics.')

    print('Inference complete.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
