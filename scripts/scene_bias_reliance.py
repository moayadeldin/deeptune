"""Does the background-reliance score drop when a model relies on the scene? (Phase 6, review V-078 / P-125.)

The synthetic ``scene_bias`` task (benchmarks/synthetic_motion.py): the class is the direction a blob moves, and in
the training and validation clips the background texture matches the class in ``bias`` of them; in the test clips
texture and class are independent. Phase 2 (B2, seed 0) found that frame-pooling models learn the texture (about 50 %
on the independent test) while temporal models learn the motion (about 100 %). Here each model is trained with
deeptune.py on the biased clips and tested on the independent ones, and the study script scores its Grad-CAM against
the true blob masks of the test clips. A valid score is lower for the models that learned the scene.

    python scripts/scene_bias_reliance.py --data <scene_bias dataset folder> --out <folder> \
        --models mean:resnet18 tsm:resnet18 --epochs 5

Writes ``<out>/data`` (dev.parquet = train + val rows, test.parquet, test_clips.csv, masks/), one deeptune.py run and
one study folder per model, and ``<out>/summary.json`` / ``summary.md`` (test accuracy, ratio, paired comparisons).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def prepare(data: Path, out: Path, max_test: int | None = None) -> dict:
    """dev.parquet (train + val, biased), test.parquet and test_clips.csv (independent), blob masks for the test
    clips in the Segment layout. Paths are absolute."""
    from scripts.background_reliance_study import convert_benchmark_masks
    manifest = pd.read_csv(data / 'manifest.csv')
    manifest['videos'] = [str((data / v).resolve()) for v in manifest['videos']]
    keep = ['videos', 'labels', 'group']
    dev = manifest[manifest['split'].isin(['train', 'val'])][keep].reset_index(drop=True)
    test = manifest[manifest['split'] == 'test'].reset_index(drop=True)
    if max_test:
        test = test.head(max_test)
    out.mkdir(parents=True, exist_ok=True)
    dev.to_parquet(out / 'dev.parquet', index=False)
    test[keep].to_parquet(out / 'test.parquet', index=False)
    test[['videos', 'labels', 'background_family', 'family_matches_class']].to_csv(out / 'test_clips.csv', index=False)
    convert_benchmark_masks(data, out / 'masks', test['video_id'].astype(str).tolist())
    matched = float(manifest[manifest['split'].isin(['train', 'val'])]['family_matches_class'].mean())
    return {'dev_rows': len(dev), 'test_rows': len(test), 'dev_texture_matches_class': round(matched, 4),
            'test_texture_matches_class': round(float(test['family_matches_class'].mean()), 4)}


def train(prepared: Path, out: Path, pooling: str, backbone: str, epochs: int, batch_size: int, lr: float,
          num_frames: int, seed: int, num_workers: int = 2) -> Path:
    import deeptune
    argv = ['--modality', 'video', '--df', str(prepared / 'dev.parquet'), '--test_df', str(prepared / 'test.parquet'),
            '--out', str(out), '--model_version', backbone, '--pooling', pooling, '--num_frames', str(num_frames),
            '--num_epochs', str(epochs), '--batch_size', str(batch_size), '--learning_rate', repr(lr),
            '--seed', str(seed), '--report_boot', '0', '--num_workers', str(num_workers)]
    deeptune.main(argv)
    return max(out.glob('deeptune-*'), key=lambda p: p.stat().st_mtime)


def test_accuracy(run: Path) -> float | None:
    """The run's test accuracy (eval_output_*/full_metrics.json, scikit-learn's report: "accuracy")."""
    for f in run.glob('eval_output_*/full_metrics.json'):
        try:
            value = json.loads(f.read_text(encoding='utf-8')).get('accuracy')
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(value, (int, float)):
            return float(value)
    return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--data', type=Path, required=True, help='A scene_bias dataset folder (manifest.csv, masks.npz).')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--models', nargs='+', default=['mean:resnet18', 'tsm:resnet18'],
                   help='pooling:backbone pairs (default: mean and tsm on resnet18, the same Grad-CAM form).')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--num_frames', type=int, default=12)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=2, help='Data loader workers per training run (default 2).')
    p.add_argument('--max_test', type=int, default=None, help='Explain only the first N test clips (default all).')
    p.add_argument('--explain_max', type=int, default=200, help='Clips explained per model (default 200).')
    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # the training log prints emoji; a Windows console is cp1252
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    from scripts import background_reliance_study as study
    prepared = a.out / 'data'
    summary = {'data': str(a.data), 'prepared': prepare(a.data, prepared, a.max_test), 'models': {},
               'settings': {k: getattr(a, k) for k in ('epochs', 'batch_size', 'lr', 'num_frames', 'seed', 'explain_max')}}
    for spec in a.models:
        pooling, backbone = spec.split(':', 1)
        name = f'{pooling}_{backbone}'
        run = train(prepared, a.out / 'runs' / name, pooling, backbone, a.epochs, a.batch_size, a.lr, a.num_frames,
                    a.seed, a.num_workers)
        study.main(['--run', str(run), '--clips', str(prepared / 'test_clips.csv'), '--masks', str(prepared / 'masks'),
                    '--max_clips', str(a.explain_max), '--out', str(a.out / 'study' / name)])
        result = json.loads((a.out / 'study' / name / 'study.json').read_text(encoding='utf-8'))
        s = result['summary']
        summary['models'][name] = {
            'run': str(run), 'test_accuracy': test_accuracy(run),
            'explained_accuracy': (result.get('by_outcome') or {}).get('accuracy_of_explained_clips'),
            'ratio': s['ratio'], 'normalised_share': s['normalised_share'],
            'vs_centre_prior': s['vs_centre_prior'], 'vs_other_mask': s['vs_other_mask'],
            'vs_random_weights': s.get('vs_random_weights')}
        (a.out / 'summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    lines = ['| model | test accuracy | ratio (geo. mean, 95 % CI) | normalised share | vs centre prior | vs other mask |',
             '|---|---|---|---|---|---|']
    for name, m in summary['models'].items():
        r, n = m['ratio'], m['normalised_share']
        ci = f"{r['ci95'][0]:.2f}-{r['ci95'][1]:.2f}" if r.get('ci95') else 'n/a'
        acc = m['test_accuracy'] if m['test_accuracy'] is not None else m['explained_accuracy']
        lines.append(f"| {name} | {acc if acc is None else f'{acc:.3f}'} | {r['geometric_mean']:.2f} ({ci}) | "
                     f"{n['centre']:.3f} | {m['vs_centre_prior']['times_larger']:.2f}x | "
                     f"{m['vs_other_mask']['times_larger']:.2f}x |")
    (a.out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
