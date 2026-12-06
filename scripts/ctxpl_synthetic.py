"""Phase 4 Part B on the Phase 2 synthetic tasks: the CtxPL port from cached rgb + motion snippet features.

1. Generate the task (benchmarks/synthetic_motion.py), unless ``<out>/<task>/data/manifest.csv`` exists.
2. ``extract_features.py --streams rgb motion`` into ``<out>/<task>/features`` (resumable).
3. ``deeptune.py --modality video --task localization`` twice: with context prototypes (the default) and with
   ``--no_context_protos``. Training sees video-level labels only.
4. ``<out>/report.json`` and ``report.md``:

   - ``untrimmed`` (long videos, 1-3 actions, background stretches, half of them with a distractor that moves
     without being an action): detection mAP at tIoU 0.1-0.9 and boundary error on the test videos.
   - ``scene_bias`` (trimmed clips whose background texture predicts the class in train/val but not in test):
     video classification mAP and accuracy on the unbiased test split. There are no segments, so no detection mAP.

Reported, not asserted: one seed. Nothing is tuned on the test videos. On the CPU at a small size (32 videos,
64-pixel input, 1500 iterations) the attention collapsed to zero and no action was found (see
docs/video-plan/reports/C2-ctxpl.md); the intended run is on the GPU with more videos and the paper's schedule:

    python scripts/ctxpl_synthetic.py --out <data>/results/c2-ctxpl-synthetic-gpu01 --n_videos 200 \\
        --scene_clips 700 200 400 --feature_input_size 112
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TASKS = ('untrimmed', 'scene_bias')
VARIANTS = {'context': [], 'no_context': ['--no_context_protos']}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    p.add_argument('--model', default='r3d_18', help='Backbone of both streams (extract_features.py --model_version / '
                                                     '--motion_backbone; default r3d_18).')
    p.add_argument('--feature_weights', default='pretrained', choices=('pretrained', 'none'))
    p.add_argument('--feature_input_size', type=int, default=64, help='Frame size fed to the backbone (default 64, CPU).')
    p.add_argument('--n_videos', type=int, default=32, help='untrimmed: videos (a quarter are test; default 32).')
    p.add_argument('--scene_clips', type=int, nargs=3, default=(160, 40, 100), metavar=('TRAIN', 'VAL', 'TEST'),
                   help='scene_bias: clips per split (default 160 40 100).')
    p.add_argument('--max_iter', type=int, default=20000, help="Default 20000, the paper's.")
    p.add_argument('--eval_interval', type=int, default=500)
    p.add_argument('--learning_rate', type=float, default=None, help="Default: the paper's 5e-5.")
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--extra', nargs=argparse.REMAINDER, default=[], help='More deeptune.py flags.')
    return p


def generate(task: str, root: Path, args):
    from benchmarks.synthetic_motion import make_scene_bias_dataset, make_untrimmed_dataset
    if task == 'untrimmed':
        make_untrimmed_dataset(root, n_videos=args.n_videos, seed=args.seed)
    else:
        n_train, n_val, n_test = args.scene_clips
        make_scene_bias_dataset(root, n_train=n_train, n_val=n_val, n_test=n_test, seed=args.seed)


def snippet_layout(task: str) -> tuple[int, int]:
    """(snippet frames, stride): untrimmed videos are 15-30 s at 10 fps, scene_bias clips 12 frames."""
    return (8, 4) if task == 'untrimmed' else (4, 2)


def run_task(task: str, args) -> dict:
    import deeptune
    import extract_features
    root = args.out / task
    data = root / 'data'
    began = time.perf_counter()
    if not (data / 'manifest.csv').is_file():
        generate(task, data, args)
    frames, stride = snippet_layout(task)
    features = root / 'features'
    extract_features.main(['--data', str(data / 'manifest.csv'), '--out', str(features), '--streams', 'rgb', 'motion',
                           '--model_version', args.model, '--motion_backbone', args.model, '--feature_weights', args.feature_weights,
                           '--snippet_frames', str(frames), '--snippet_stride', str(stride),
                           '--feature_input_size', str(args.feature_input_size)])
    record = {'task': task, 'snippet_frames': frames, 'snippet_stride': stride, 'extraction_seconds': round(time.perf_counter() - began, 1),
              'variants': {}}
    for name, flags in VARIANTS.items():
        runs = root / 'runs' / name
        if not any(runs.glob('deeptune-*/test_output_*/localization_metrics.json')):
            started = time.perf_counter()
            truth = ['--loc_ground_truth', str(data / 'gt_segments.csv')] if task == 'untrimmed' else []
            deeptune.main(['--modality', 'video', '--task', 'localization', '--df', str(data / 'manifest.csv'), '--features',
                           str(features), '--out', str(runs), '--max_iter', str(args.max_iter), '--eval_interval',
                           str(args.eval_interval), '--seed', str(args.seed),
                           *(['--learning_rate', str(args.learning_rate)] if args.learning_rate is not None else []),
                           '--max_seqlen', '64' if task == 'untrimmed' else '8', *truth, *flags, *args.extra])
            seconds = round(time.perf_counter() - started, 1)
        else:
            seconds = None
        (metrics_path,) = sorted(runs.glob('deeptune-*/test_output_*/localization_metrics.json'))[-1:]
        metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
        training = json.loads(next(metrics_path.parent.parent.glob('trainval_output_*/training_record.json')).read_text(encoding='utf-8'))
        record['variants'][name] = {'metrics': metrics, 'seconds': seconds, 'folder': str(metrics_path.parent.parent),
                                    'selected': training.get('training', {}).get('selected'),
                                    'best_iteration': training.get('training', {}).get('best_iteration'),
                                    'prototypes': training.get('training', {}).get('prototypes')}
    return record


def markdown(report: dict) -> str:
    lines = ['# CtxPL port on the Phase 2 synthetic tasks', '', f"Settings: `{json.dumps(report['settings'])}`", '']
    for task, rec in report['tasks'].items():
        lines += [f'## {task}', '']
        if task == 'untrimmed':
            lines += ['| Prototypes | mAP@0.1 | mAP@0.3 | mAP@0.5 | mAP@0.7 | avg 0.1-0.7 | boundary error (s) | video cls mAP |',
                      '|---|---|---|---|---|---|---|---|']
            for name, v in rec['variants'].items():
                m = v['metrics']
                dm = m['detection_map']['map_per_threshold']
                lines.append(f"| {name} | {dm['0.1']:.3f} | {dm['0.3']:.3f} | {dm['0.5']:.3f} | {dm['0.7']:.3f} | "
                             f"{m['detection_map']['averages']['avg_0.1_0.7']:.3f} | {m['boundary_error']['mean_seconds']} | "
                             f"{m['classification_map']:.3f} |")
        else:
            lines += ['| Prototypes | test (unbiased) cls mAP | test accuracy |', '|---|---|---|']
            for name, v in rec['variants'].items():
                m = v['metrics']
                lines.append(f"| {name} | {m['classification_map']:.3f} | {m.get('classification_accuracy', float('nan')):.3f} |")
        lines.append('')
    return '\n'.join(lines)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {'settings': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, 'tasks': {}}
    for task in args.tasks:
        report['tasks'][task] = run_task(task, args)
        (args.out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (args.out / 'report.md').write_text(markdown(report), encoding='utf-8')
    print(markdown(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
