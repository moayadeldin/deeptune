"""Segment objects through a video with SAM 2.1 (Analyse Video step V1c).

Examples::

    python segment.py --video cat.mp4 --point 320 180 1 --out runs/seg --save_video
    python segment.py --video cat.mp4 --box 250 120 420 300 --point 300 200 0 --prompt_frame 30 --out runs/seg
    python segment.py --video street.mp4 --prompt person --prompt car --out runs/seg --every_n_frames 2

The object to segment is given on ``--prompt_frame`` (default 0), in original-video pixels:

* ``--point X Y L`` (repeat for several; L = 1 positive, 0 negative) and/or one ``--box x1 y1 x2 y2``: together they
  form ONE object (the box goes first, as SAM 2 requires);
* ``--prompt TEXT`` (repeat for several): a zero-shot detector (``--detector``, as in track.py) finds boxes for the
  words on the prompt frame; duplicates are removed by NMS and each remaining box (at most ``--max_objects``) becomes
  one object.

SAM 2 (``facebook/sam2.1-hiera-small``, Apache-2.0) then follows the objects forward, frame by frame, in streaming mode
(see ``spatial/segment.py``). Memory stays bounded on long videos: frames are decoded and preprocessed one at a time,
and the session's old state is pruned after every frame. ``--every_n_frames`` and ``--max_frames`` shorten the run.

Writes ``<out>/<video stem>/``: ``masks.npz`` (run-length masks per object per segmented frame), ``mask_stats.csv``
(frame, time_s, object_id, label, area_px, area_frac, score_logit, present), ``summary.json`` (objects, frames present,
areas, visible objects per frame over time, model, peak GPU memory, caveats), ``segment_args.json`` and, with
``--save_video``, ``overlay.mp4``.
"""
from __future__ import annotations

import argparse
import gc
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

from spatial import io as sio
from spatial.detect import (DEFAULT_MODELS, DETECTOR_DEFAULTS, LICENCES, auto_detector, build_detector,
                            check_coco_prompts, check_grounding_dino_prompts, clean_prompts, describe_auto_choice)
from spatial.segment import (DEFAULT_SAM_MODEL, SAM_LICENCES, FrameMap, check_points_and_box, count_note,
                             manual_prompt, read_frame, segment_video, text_prompts)


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='segment.py', description='SAM 2.1 masks that follow prompted objects through a '
                                                                'video (forward from the prompt frame).')
    p.add_argument('--video', type=str, required=True, help='Path to one video file.')
    p.add_argument('--out', type=str, required=True, help='Output folder (results go to <out>/<video stem>/).')
    p.add_argument('--point', type=float, nargs=3, action='append', metavar=('X', 'Y', 'L'), default=None,
                   help='A click on the prompt frame in video pixels: X Y and L = 1 (on the object) or 0 (not on it). '
                        'Repeat for several points; all points and --box form one object.')
    p.add_argument('--box', type=float, nargs=4, metavar=('X1', 'Y1', 'X2', 'Y2'), default=None,
                   help='A box around the object on the prompt frame, in video pixels.')
    p.add_argument('--prompt', action='append', default=None,
                   help='Object to find in words (e.g. "dog"); each detector box on the prompt frame becomes one '
                        'object. Repeat for several words.')
    p.add_argument('--prompt_frame', type=int, default=0,
                   help='Video frame (0-based) the points, box or words refer to; segmentation runs forward from it. '
                        'Must be one of the sampled frames (a multiple of --every_n_frames). Default 0.')
    p.add_argument('--detector', choices=['auto'] + sorted(DEFAULT_MODELS), default='auto',
                   help='Detector for --prompt words, as in track.py. auto: dfine when every word is a COCO class, '
                        'else grounding_dino.')
    p.add_argument('--detector_model', type=str, default=None,
                   help='Detector Hugging Face id or local folder (default: the detector default).')
    p.add_argument('--box_threshold', type=float, default=None,
                   help='Minimum detector box score for --prompt words (default per detector: grounding_dino 0.2, '
                        'owlv2 0.1, dfine 0.1).')
    p.add_argument('--text_threshold', type=float, default=None,
                   help='Grounding DINO only: minimum prompt-token score (default 0.25).')
    p.add_argument('--nms_iou', type=float, default=0.5,
                   help='Detector boxes overlapping above this IoU, whatever their word, are one object (default 0.5; '
                        '1 or more disables).')
    p.add_argument('--max_objects', type=int, default=10,
                   help='At most this many detector boxes become objects, best score first (default 10). Each '
                        'object costs memory and time.')
    p.add_argument('--every_n_frames', type=int, default=1,
                   help='Segment every n-th frame only (default 1). A step above 1 weakens tracking.')
    p.add_argument('--max_frames', type=int, default=None,
                   help='Segment at most this many frames, counted from the prompt frame (default: to the end).')
    p.add_argument('--min_area_px', type=int, default=16,
                   help='An object counts as present on a frame when SAM 2 scores it present and its mask has at '
                        'least this many pixels (default 16).')
    p.add_argument('--model', type=str, default=DEFAULT_SAM_MODEL,
                   help=f'SAM 2 video model: Hugging Face id or local folder (default {DEFAULT_SAM_MODEL}, '
                        'Apache-2.0, about 0.18 GB).')
    p.add_argument('--device', type=str, default='auto', help='auto (CUDA if available), cpu or cuda[:N].')
    p.add_argument('--save_video', action='store_true',
                   help='Also write overlay.mp4: the segmented frames with coloured masks and object ids.')
    return p


def resolve_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Check everything that needs no video and no weights; fill per-detector defaults."""
    args.point = [list(p) for p in (args.point or [])]
    for x, y, lab in args.point:
        if lab not in (0.0, 1.0):
            parser.error(f'--point label must be 1 (positive) or 0 (negative), got {lab:g}')
    if args.prompt is not None:
        if any(not str(p).strip() for p in args.prompt):
            parser.error('--prompt must not be blank')
        args.prompt = clean_prompts(args.prompt)
    if not args.point and args.box is None and not args.prompt:
        parser.error('say what to segment: --point X Y L, --box x1 y1 x2 y2, or --prompt WORDS')
    if args.point and args.box is None and not any(lab == 1 for _, _, lab in args.point):
        parser.error('at least one positive --point (label 1) or a --box is needed to say which object to segment')
    if args.prompt_frame < 0:
        parser.error('--prompt_frame must be >= 0')
    if args.every_n_frames < 1:
        parser.error('--every_n_frames must be >= 1')
    try:
        FrameMap(args.prompt_frame, args.every_n_frames)
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max_frames must be >= 1')
    if args.max_objects < 1:
        parser.error('--max_objects must be >= 1')
    if args.min_area_px < 0:
        parser.error('--min_area_px must be >= 0')
    if args.nms_iou <= 0:
        parser.error('--nms_iou must be > 0 (use 1 to disable)')
    args.detector_requested = args.detector
    if args.prompt:
        if args.detector == 'auto':
            args.detector = auto_detector(args.prompt)
            args.detector_choice = describe_auto_choice(args.prompt)
            print(args.detector_choice, flush=True)
        try:
            if args.detector == 'dfine':
                check_coco_prompts(args.prompt)
            elif args.detector == 'grounding_dino':
                check_grounding_dino_prompts(args.prompt)
        except ValueError as exc:
            parser.error(str(exc))
        if args.detector == 'pet_fasterrcnn':
            args.detector_model = args.detector_model or DEFAULT_MODELS[args.detector]
            if not Path(args.detector_model).is_file():
                parser.error('--detector_model must be a local trained cat checkpoint')
            if any(p.lower() != 'cat' for p in args.prompt):
                parser.error('The trained cat detector supports only --prompt cat')
        d = DETECTOR_DEFAULTS[args.detector]
        args.box_threshold = d['box_threshold'] if args.box_threshold is None else args.box_threshold
        args.text_threshold = d['text_threshold'] if args.text_threshold is None else args.text_threshold
        args.detector_model = args.detector_model or DEFAULT_MODELS[args.detector]
    for name in ('box_threshold', 'text_threshold'):
        v = getattr(args, name)
        if v is not None and not 0 <= v <= 1:
            parser.error(f'--{name} must be in [0, 1], got {v}')
    return args


def save_segment_args(args: argparse.Namespace, vdir: Path, segmenter=None, detector_description=None,
                      started: float = 0.0) -> Path:
    record = {**vars(args),
              'segmenter_resolved': segmenter.describe() if segmenter is not None else None,
              'model_licence': SAM_LICENCES.get(args.model, 'see the model card'),
              'model_snapshot': sio.model_snapshot(args.model),
              'model_snapshot_source': sio.model_snapshot_source(args.model),
              'model_loaded_commit': segmenter.describe().get('loaded_commit') if segmenter is not None else None,
              'detector_resolved': detector_description,
              'detector_licence': LICENCES.get(args.detector_model, 'see the model card') if args.prompt else None,
              'detector_snapshot': sio.model_snapshot(args.detector_model) if args.prompt else None,
              'transformers': sio.library_version('transformers'), 'torch': sio.library_version('torch'),
              'seconds': round(time.monotonic() - started, 2) if started else None,
              'created': datetime.now().isoformat(timespec='seconds'),
              'python': platform.python_version(), 'command': sys.argv}
    return sio.write_json(vdir / 'segment_args.json', record)


def _free_gpu() -> None:
    gc.collect()
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(argv=None, segmenter=None, detector=None) -> dict:
    """Run the CLI and return ``{"summary", "out_dir", "prompts"}``.

    ``segmenter`` and ``detector`` let tests pass fakes instead of loading weights. Argument problems exit through
    ``parser.error`` before any weights load."""
    started = time.monotonic()
    parser = get_parser()
    args = resolve_args(parser.parse_args(argv), parser)
    video = Path(args.video)
    if not video.is_file():
        parser.error(f'video not found: {args.video}')
    try:
        info = sio.video_info(video)
    except ValueError as exc:
        parser.error(str(exc))
    problems = check_points_and_box(args.point, args.box, info.width, info.height)
    if problems:
        parser.error('; '.join(problems))
    if info.num_frames and args.prompt_frame >= info.num_frames:
        parser.error(f'--prompt_frame {args.prompt_frame} is past the end of the video ({info.num_frames} frames)')
    fmap = FrameMap(args.prompt_frame, args.every_n_frames)
    vdir = Path(args.out) / video.stem
    vdir.mkdir(parents=True, exist_ok=True)

    prompts = []
    manual = manual_prompt(args.point, args.box)
    if manual is not None:
        prompts.append(manual)
    if args.prompt:
        frame = read_frame(video, args.prompt_frame)
        if detector is None:
            kw = {'box_threshold': args.box_threshold, 'batch_size': 1, 'nms_iou': args.nms_iou, 'device': args.device}
            if args.detector == 'grounding_dino':
                kw['text_threshold'] = args.text_threshold
            detector = build_detector(args.detector, args.detector_model, **kw)
        dets = detector.detect(frame[None], args.prompt, frame_indices=[args.prompt_frame])[0]
        found = text_prompts(dets, args.nms_iou, args.max_objects, first_id=len(prompts) + 1)
        print(f'[segment] the detector found {len(dets)} box(es) for {args.prompt} on frame {args.prompt_frame}; '
              f'starting from {len(found)} object(s)', flush=True)
        prompts.extend(found)
        description = detector.describe()
        del detector
        _free_gpu()  # the detector is not needed again; SAM 2 gets the GPU to itself
    else:
        description = None

    if segmenter is None and prompts:
        from spatial.segment import Sam2Segmenter
        print(f'[segment] loading {args.model}', flush=True)
        segmenter = Sam2Segmenter.from_pretrained(args.model, device=args.device)
    if segmenter is None:  # text prompts found nothing: nothing to load, an empty result
        from spatial.segment import FakeSegmenter
        segmenter = FakeSegmenter()

    def progress(idx, k):
        if k % 25 == 0:
            print(f'[segment] frame {idx} ({k + 1} segmented)', flush=True)

    run = segment_video(video, segmenter, prompts, vdir, fmap, args.max_frames, args.min_area_px, args.save_video,
                        info.fps, on_frame=progress)
    summary = run.summary
    summary['model'] = args.model
    summary['model_licence'] = SAM_LICENCES.get(args.model, 'see the model card')
    summary['detector'] = description
    if not prompts:  # SAM 2 was never loaded: say so instead of naming it as the producer
        summary['model'] = 'not run (no objects found)'
        summary['model_requested'] = args.model
        summary['model_licence'] = None
    if args.prompt and not prompts:
        summary['no_objects_message'] = (f'The detector found nothing for {", ".join(args.prompt)} on frame '
                                         f'{args.prompt_frame} at box threshold {args.box_threshold}. Try a lower '
                                         'threshold, another word, another prompt frame, or click on the object.')
    sio.write_json(vdir / 'summary.json', summary)
    save_segment_args(args, vdir, segmenter if prompts else None, description, started)
    print(f'[segment] {count_note(summary)}', flush=True)
    print(f'[segment] wrote {vdir}', flush=True)
    return {'summary': summary, 'out_dir': vdir, 'prompts': prompts, 'state_sizes': run.state_sizes}


def cli(argv=None) -> int:
    main(argv)
    return 0


if __name__ == '__main__':
    sys.exit(cli())
