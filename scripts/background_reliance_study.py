"""Background-reliance study on a trained run (Phase 6, P6).

Explains clips of a trained video classifier and scores how much of each heatmap lies on the subject
(explain/background.py), with the randomised-weights model as a baseline; optionally re-scores a saved
``infer.py --timeline`` run against its ground truth (temporal reliance).

    # synthetic untrimmed task: true blob masks, every true action segment explained
    python scripts/background_reliance_study.py --run <deeptune run folder> --untrimmed <dataset folder> \
        --split test --timeline_dir <infer.py --timeline output> --out <folder>

    # real clips: masks from segment.py (--prompt person), one sub-folder per video
    python scripts/background_reliance_study.py --run <run> --clips clips.csv --masks <segment out> --out <folder>

Writes ``<out>/explanations/`` (per clip, as infer.py --explain), ``background_reliance.csv`` / ``.json`` and
``study.json`` (settings, accuracy of the explained clips, the summary split by right / wrong predictions, and the
temporal reliance when asked).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_settings(run: Path) -> tuple[dict, Path, dict]:
    """(cli arguments, weights, label mapping name -> index) of a deeptune.py run folder."""
    args_file = next(run.glob('trainval_output_*/cli_arguments.json'))
    weights = args_file.parent / 'model_weights.pth'
    mapping = next(run.glob('data_splits_*/label_mapping.json'), None)
    return (json.loads(args_file.read_text(encoding='utf-8')), weights,
            json.loads(mapping.read_text(encoding='utf-8')) if mapping else {})


def convert_benchmark_masks(data: Path, out: Path, videos) -> Path:
    """The synthetic benchmark's blob masks (np.packbits of bool [T, H, W] per video) in the Segment layout
    (``<out>/<video stem>/masks.npz``) so explain/background.py reads them like SAM masks."""
    from benchmarks.synthetic_motion import load_blob_masks
    from spatial.segment import MaskWriter
    for stem in videos:
        m = load_blob_masks(data, stem)
        writer = MaskWriter([1], m.shape[1], m.shape[2])
        for t in range(len(m)):
            writer.add(t, {1: m[t]})
        writer.write(out / stem / 'masks.npz')
    return out


def untrimmed_rows(data: Path, split: str, window_sec=None) -> pd.DataFrame:
    """One row per true action segment of the ``split`` videos: ``videos, start_sec, end_sec, labels``. With
    ``window_sec``, a window of that length centred in the segment (never past its ends)."""
    meta = pd.read_csv(data / 'manifest.csv')
    meta = meta[meta['split'].astype(str) == split]
    gt = pd.read_csv(data / 'gt_segments.csv', dtype={'video-id': str})
    gt = gt[gt['video-id'].isin(set(meta['video_id'].astype(str)))]
    start, end = gt['t-start'].to_numpy(float), gt['t-end'].to_numpy(float)
    if window_sec:
        half = np.minimum(window_sec, end - start) / 2
        mid = (start + end) / 2
        start, end = mid - half, mid + half
    return pd.DataFrame({'videos': [str(data / 'videos' / f'{v}.mp4') for v in gt['video-id']],
                         'start_sec': start, 'end_sec': end, 'labels': gt['label'].astype(str).to_numpy()})


def explain_rows(rows: pd.DataFrame, run: Path, masks: Path, out: Path, sanity: bool, device: str) -> pd.DataFrame:
    import torch  # noqa: F401 - loaded here so --help stays fast

    from datasets.video_datasets import video_options_from_args
    from explain.run import explain_predictions
    args, weights, mapping = run_settings(run)
    predictions = pd.DataFrame(index=range(len(rows)))  # explain the model's own top class per clip
    t0 = time.perf_counter()
    explained = explain_predictions(
        rows.reset_index(drop=True), predictions, out, weights, args['model_version'], args['num_classes'],
        # deeptune.py trains with 2 added layers of width 1000 when these were not given (infer.py's defaults too)
        args.get('added_layers') or 2, args['embed_size'] if args.get('embed_size') is not None else 1000,
        bool(args.get('freeze_backbone')), args.get('mode', 'cls'),
        bool(args.get('use_peft')), args['num_frames'], args.get('pooling', 'mean'), mapping,
        video_options_from_args(args), lora_rank=args.get('lora_rank'), max_videos=len(rows), sanity=sanity,
        device=device, masks=masks)
    print(f'explained {len(rows)} clips in {time.perf_counter() - t0:.0f} s')
    return explained


def summary_by_outcome(out: Path, rows: pd.DataFrame) -> dict:
    """The ratio summary over clips the model got right and wrong (needs a ``labels`` column)."""
    from explain import background
    table = pd.read_csv(out / 'explanations' / 'background_reliance.csv')
    if 'labels' not in rows:
        return {}
    truth = rows['labels'].astype(str).tolist()
    right = [str(p) == t for p, t in zip(table['explained_class'], truth)]
    table['correct'] = right
    table.to_csv(out / 'explanations' / 'background_reliance.csv', index=False)
    recs = table.to_dict('records')
    return {'accuracy_of_explained_clips': float(np.mean(right)),
            'right': background.summarise([r for r in recs if r['correct']]),
            'wrong': background.summarise([r for r in recs if not r['correct']])}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--run', type=Path, required=True, help='deeptune.py run folder (deeptune-*).')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--untrimmed', type=Path, help='Synthetic untrimmed dataset folder (dataset.json, masks.npz).')
    p.add_argument('--split', default='test', help='Which videos of --untrimmed (default test).')
    p.add_argument('--window_sec', type=float, default=None,
                   help='With --untrimmed: explain a window of this length centred in each true segment (use the '
                        "run's training window, e.g. 1.6; the clip's frame rate then matches training). Default: the "
                        'whole segment.')
    p.add_argument('--clips', type=Path, help='CSV: videos[,labels,start_sec,end_sec].')
    p.add_argument('--masks', type=Path, help='Segment output folder or video,masks CSV (with --clips).')
    p.add_argument('--max_clips', type=int, default=None)
    p.add_argument('--timeline_dir', type=Path, help='A saved infer.py --timeline output to re-score (temporal).')
    p.add_argument('--no_sanity', action='store_true', help='Skip the random-weights baseline.')
    p.add_argument('--device', default=None)
    a = p.parse_args(argv)
    from options import DEVICE
    device = a.device or DEVICE
    a.out.mkdir(parents=True, exist_ok=True)
    study = {'run': str(a.run), 'device': str(device), 'sanity_baseline': not a.no_sanity,
             'commit': _commit(), 'random_weight_seeds': 'explain.video_saliency.SANITY_SEEDS',
             'timeline_dir': str(a.timeline_dir) if a.timeline_dir else None,
             'argv': list(argv) if argv is not None else sys.argv[1:]}

    if a.untrimmed:
        data = a.untrimmed
        rows = untrimmed_rows(data, a.split, a.window_sec)
        masks = convert_benchmark_masks(data, a.out / 'masks', sorted({Path(v).stem for v in rows['videos']}))
        study.update({'task': 'synthetic untrimmed, every true action segment as one clip, true blob masks',
                      'data': str(data), 'split': a.split, 'window_sec': a.window_sec})
    else:
        if not (a.clips and a.masks):
            p.error('give --untrimmed, or --clips with --masks')
        rows, masks = pd.read_csv(a.clips), a.masks
        study.update({'task': 'clips with Segment masks', 'clips': str(a.clips), 'masks': str(masks)})
    if a.max_clips:
        rows = rows.head(a.max_clips)
    study['clips'] = len(rows)
    explain_rows(rows, a.run, masks, a.out, not a.no_sanity, device)
    study['summary'] = json.loads((a.out / 'explanations' / 'background_reliance.json').read_text(encoding='utf-8'))
    study['by_outcome'] = summary_by_outcome(a.out, rows)

    if a.timeline_dir and a.untrimmed:
        from explain.background import timeline_temporal_reliance
        run_record = json.loads((a.timeline_dir / 'timeline_run.json').read_text(encoding='utf-8'))
        gt = pd.read_csv(a.untrimmed / 'gt_segments.csv', dtype={'video-id': str})
        study['temporal'] = timeline_temporal_reliance(a.timeline_dir, gt, run_record['classes'], run_record['videos'])
    (a.out / 'study.json').write_text(json.dumps(study, indent=2, default=str), encoding='utf-8')
    summary = study['summary']
    r = summary['ratio']
    print(f"ratio {_fmt(r['geometric_mean'], r['ci95'])} (geometric mean; median {r['median']:.2f}) over "
          f"{r['clips_scored']} clips of {r['videos']} videos")
    for key in ('vs_centre_prior', 'vs_other_mask', 'vs_random_weights'):
        if key in summary:
            c = summary[key]
            print(f"{key}: {_fmt(c['times_larger'], c['ci95'])} times larger on the same clips "
                  f"(larger on {c['share_a_above_b'] or 0:.0%} of {c['clips']} clips)")
    if 'temporal' in study:
        s = study['temporal']['summary']
        print(f"temporal: class score inside true segments {_fmt(s['geometric_mean'], s['ci95'])}x flat over "
              f"{s['clips_scored']} (video, class) pairs of {s['videos']} videos")
    return 0


def _fmt(value, ci) -> str:
    if value is None or not np.isfinite(value):
        return 'n/a'
    return f'{value:.2f} ({ci[0]:.2f}-{ci[1]:.2f})' if ci else f'{value:.2f} (no interval)'


def _commit() -> str:
    import subprocess
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[1], timeout=10).stdout.strip() or 'unknown'
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


if __name__ == '__main__':
    raise SystemExit(main())
