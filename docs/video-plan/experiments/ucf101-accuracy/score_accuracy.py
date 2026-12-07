"""UCF101 accuracy push: score every trained head on val, select on val only, report the winner's test score + confidence.

Run from the DeepTune worktree root (imports train_feature_head etc.):
    python docs/video-plan/experiments/ucf101-accuracy/score_accuracy.py [RESULTS_DIR] [SPLITS_DIR]
Selection never looks at test. Test numbers for the non-selected candidates are listed afterwards for transparency only.

Candidates: every trained head in RESULTS_DIR (4 on split 1: V-JEPA 2 / SigLIP x linear / attentive) plus ensembles of
the best V-JEPA 2 and the best SigLIP head (each chosen on val): weights 0.10 to 0.90 in steps of 0.05 (17) x arithmetic or
geometric mean, so 38 candidates on split 1. The test interval covers test sampling only, not this selection.
Added 2026-11-13 (review V-066): exact McNemar tests of the winner against every single head on the same test clips,
and the matched baseline (r3d_18 probe on the same seed-0 grouped split, from the grouper study's runs.csv).
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
# folder with the UCF101 manifests, feature caches and results (outside the repository)
DATA = Path(os.environ.get('DEEPTUNE_DATA', 'data'))
RES = Path(sys.argv[1] if len(sys.argv) > 1 else DATA / 'results' / 'ucf101-accuracy01')
SPLITS = Path(sys.argv[2] if len(sys.argv) > 2 else
              DATA / 'results' / 'ucf101-grouper-leakage01' / 'seed0' / 'splits' / 'grouped' / 'data_splits_20261105_0527')
BASELINE = 0.836  # frozen r3d_18 full pipeline, split 1, campaign03 job 1: a DIFFERENT setup, not the matched baseline
GROUPER_RUNS = DATA / 'results' / 'ucf101-grouper-leakage01' / 'runs.csv'
RNG = np.random.default_rng(0)


def score_val(run: Path) -> None:
    """Re-load a trained head and write predictions_val.csv (train_feature_head only writes test predictions)."""
    if (run / 'predictions_val.csv').exists():
        return
    import torch
    import train_feature_head as tfh
    from datasets.feature_dataset import CachedFeatureDataset
    from options import DEVICE
    from src.video.feature_heads import build_feature_head
    saved = json.loads((run / 'cli_arguments.json').read_text(encoding='utf-8'))
    options = (dict(width=saved['probe_width'], depth=saved['probe_depth'], num_heads=saved['probe_heads'])
               if saved['head'] == 'attentive_probe' else {})
    head = build_feature_head(saved['head'], saved['input_dim'], saved['num_classes'], saved['mode'],
                              embed_size=saved['embed_size'] if saved['added_layers'] == 2 else None, **options)
    head.load_state_dict(torch.load(run / 'model_weights.pth', map_location='cpu', weights_only=True))
    head.to(DEVICE)
    common = dict(features_dir=saved['features'], streams=saved['streams'], num_snippets=saved['num_snippets'],
                  target=saved['target'])
    loader = tfh._loader(CachedFeatureDataset(saved['val_df'], train=False, **common), saved['batch_size'], False, 0)
    tfh.evaluate_head(head, loader, saved['mode'], predictions_path=run / 'predictions_val.csv')


def load(path: Path):
    df = pd.read_csv(path)
    cols = sorted((c for c in df.columns if c.startswith('probability_')), key=lambda c: int(c.split('_')[1]))
    df = df.sort_values('video_id').reset_index(drop=True)
    return df, df[cols].to_numpy(np.float64), df['target'].to_numpy(int)


def group_of(video_ids):
    return np.array([re.sub(r'_c\d+$', '', str(v)) for v in video_ids])


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, c = (pred[m] == y[m]).mean(), conf[m].mean()
            total += m.mean() * abs(acc - c)
            table.append({'bin': f'{lo:.2f}-{hi:.2f}', 'n': int(m.sum()), 'mean_confidence': float(c), 'accuracy': float(acc)})
    return float(total), table


def temperature(logp_val, y_val):
    """Temperature fitted on validation (grid search on NLL); logp = log-probabilities."""
    best = (np.inf, 1.0)
    for t in np.exp(np.linspace(np.log(0.25), np.log(4), 200)):
        z = logp_val / t
        z = z - z.max(1, keepdims=True)
        nll = -(z[np.arange(len(y_val)), y_val] - np.log(np.exp(z).sum(1))).mean()
        best = min(best, (nll, t))
    return float(best[1])


def apply_t(p, t):
    z = np.log(np.clip(p, 1e-12, 1)) / t
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def metrics(p, y, groups):
    from sklearn.metrics import balanced_accuracy_score, f1_score
    pred = p.argmax(1)
    correct = pred == y
    top5 = (np.argsort(-p, 1)[:, :5] == y[:, None]).any(1)
    onehot = np.eye(p.shape[1])[y]
    e, table = ece(p, y)
    # cluster (source-video) bootstrap: resample whole groups so related clips move together
    uniq, inv = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(inv, correct), np.bincount(inv)
    boot = []
    for _ in range(5000):
        pick = RNG.integers(0, len(uniq), len(uniq))
        boot.append(sums[pick].sum() / counts[pick].sum())
    n, k = len(y), correct.sum()
    z = 1.959964
    centre = (k + z * z / 2) / (n + z * z)
    half = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    conf = p.max(1)
    return {
        'n': int(n), 'accuracy': float(correct.mean()),
        'accuracy_ci95_group_bootstrap': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        'accuracy_ci95_wilson': [float(centre - half), float(centre + half)],
        'top5_accuracy': float(top5.mean()),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'macro_f1': float(f1_score(y, pred, average='macro')),
        'nll': float(-np.log(np.clip(p[np.arange(n), y], 1e-12, 1)).mean()),
        'brier': float(((p - onehot) ** 2).sum(1).mean()),
        'ece_15bin': e, 'reliability': table,
        'mean_confidence': float(conf.mean()),
        'mean_confidence_when_correct': float(conf[correct].mean()),
        'mean_confidence_when_wrong': float(conf[~correct].mean()) if (~correct).any() else None,
        'errors': int((~correct).sum()),
        'wrong_with_confidence_over_0.9': int(((~correct) & (conf > 0.9)).sum()),
    }


def mcnemar(correct_a, correct_b) -> dict:
    """Exact (binomial) McNemar test on paired per-clip correctness. Clips are not independent within a source group,
    so the p-value is optimistic; it is a screen, not a guarantee."""
    from scipy.stats import binomtest
    a_only, b_only = int((correct_a & ~correct_b).sum()), int((~correct_a & correct_b).sum())
    n = a_only + b_only
    p = binomtest(a_only, n, 0.5).pvalue if n else 1.0
    return {'winner_right_other_wrong': a_only, 'winner_wrong_other_right': b_only, 'p_value_exact': float(p),
            'accuracy_difference': float(correct_a.mean() - correct_b.mean())}


def matched_baseline():
    """r3d_18 probe test accuracy on the seed-0 grouped split of split 1 (the split the split-1 heads train on)."""
    if not GROUPER_RUNS.exists():
        return None
    runs = pd.read_csv(GROUPER_RUNS)
    row = runs[(runs['seed'] == 0) & (runs['arm'] == 'grouped')]
    return None if row.empty else float(row['test_accuracy'].iloc[0])


def main():
    runs = sorted(d for d in RES.iterdir() if (d / 'model_weights.pth').exists() and (d / 'predictions.csv').exists())
    cands = {}
    for run in runs:
        score_val(run)
        dv, pv, yv = load(run / 'predictions_val.csv')
        dt, pt, yt = load(run / 'predictions.csv')
        cands[run.name] = dict(pv=pv, yv=yv, pt=pt, yt=yt, vid_v=dv['video_id'].to_numpy(), vid_t=dt['video_id'].to_numpy())
    ref = next(iter(cands.values()))
    for c in cands.values():
        assert (c['vid_v'] == ref['vid_v']).all() and (c['vid_t'] == ref['vid_t']).all() and (c['yt'] == ref['yt']).all()
    yv, yt, groups_t = ref['yv'], ref['yt'], group_of(ref['vid_t'])

    rows = []
    for name, c in cands.items():
        rows.append(dict(candidate=name, weight=None, val_acc=float((c['pv'].argmax(1) == yv).mean()), pv=c['pv'], pt=c['pt']))
    # ensembles: best V-JEPA run + best SigLIP run (chosen on val), weight chosen on val; geometric mean of probabilities
    best = {fam: max((r for r in rows if r['candidate'].startswith(fam)), key=lambda r: r['val_acc'], default=None)
            for fam in ('vjepa', 'siglip')}
    if all(best.values()):
        a, b = best['vjepa'], best['siglip']
        for w in np.round(np.arange(0.1, 0.91, 0.05), 2):
            for kind in ('mean', 'logmean'):
                def mix(x, y_):
                    if kind == 'mean':
                        return w * x + (1 - w) * y_
                    m = np.exp(w * np.log(np.clip(x, 1e-12, 1)) + (1 - w) * np.log(np.clip(y_, 1e-12, 1)))
                    return m / m.sum(1, keepdims=True)
                pv, pt = mix(a['pv'], b['pv']), mix(a['pt'], b['pt'])
                rows.append(dict(candidate=f"{a['candidate']}+{b['candidate']} ({kind})", weight=float(w),
                                 val_acc=float((pv.argmax(1) == yv).mean()), pv=pv, pt=pt))
    # Selection: highest val accuracy; ties -> lower val NLL.
    for r in rows:
        r['val_nll'] = float(-np.log(np.clip(r['pv'][np.arange(len(yv)), yv], 1e-12, 1)).mean())
    winner = max(rows, key=lambda r: (r['val_acc'], -r['val_nll']))

    t = temperature(np.log(np.clip(winner['pv'], 1e-12, 1)), yv)
    raw = metrics(winner['pt'], yt, groups_t)
    cal = metrics(apply_t(winner['pt'], t), yt, groups_t)

    mapping_file = SPLITS / 'label_mapping.json'
    names = {}
    if mapping_file.exists():
        m = json.loads(mapping_file.read_text(encoding='utf-8'))
        m = m.get('label_to_index', m) if isinstance(m, dict) else m
        names = {int(v): k for k, v in m.items()} if all(str(v).lstrip('-').isdigit() for v in m.values()) else {}
    pred = winner['pt'].argmax(1)
    per_class = pd.DataFrame({'y': yt, 'ok': pred == yt}).groupby('y')['ok'].agg(['mean', 'size']).sort_values('mean')
    weakest = [{'class': names.get(int(i), int(i)), 'accuracy': float(r['mean']), 'n': int(r['size'])}
               for i, r in per_class.head(8).iterrows()]
    pairs = pd.Series([f"{names.get(int(a), a)} -> {names.get(int(b), b)}" for a, b in zip(yt[pred != yt], pred[pred != yt])])
    confusions = pairs.value_counts().head(8).to_dict()

    singles = {r['candidate']: dict(val_acc=r['val_acc'], test_acc=float((r['pt'].argmax(1) == yt).mean()))
               for r in rows if r['weight'] is None}
    best_ens = max((r for r in rows if r['weight'] is not None), key=lambda r: (r['val_acc'], -r['val_nll']), default=None)
    report = {
        'selection_rule': 'highest grouped-validation accuracy (ties: lower val NLL); test never used to choose',
        'winner': winner['candidate'], 'winner_weight_on_vjepa': winner['weight'], 'winner_val_accuracy': winner['val_acc'],
        'baseline_test_accuracy_r3d18': BASELINE,
        'baseline_note': 'different setup (full r3d_18 pipeline); the matched baseline uses the same split (split 1 only)',
        'matched_baseline_test_accuracy_r3d18_probe_seed0_grouped': matched_baseline() if RES.name == 'ucf101-accuracy01' else None,
        'n_candidates': len(rows),
        'mcnemar_winner_vs_single_heads': {r['candidate']: mcnemar(winner['pt'].argmax(1) == yt, r['pt'].argmax(1) == yt)
                                           for r in rows if r['weight'] is None},
        'test': raw, 'temperature_fitted_on_val': t, 'test_after_temperature_scaling': {k: v for k, v in cal.items()
                                                                                         if k not in ('accuracy_ci95_wilson',)},
        'weakest_classes': weakest, 'top_confusions': confusions,
        'all_single_runs_for_transparency': singles,
        'best_ensemble_by_val': None if best_ens is None else dict(candidate=best_ens['candidate'], weight=best_ens['weight'],
                                                                    val_acc=best_ens['val_acc']),
    }
    (RES / 'final_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('test', 'test_after_temperature_scaling')}, indent=2))
    show = {k: v for k, v in raw.items() if k != 'reliability'}
    print('TEST (raw):', json.dumps(show, indent=2))
    print('TEST (temperature-scaled):', json.dumps({k: cal[k] for k in ('nll', 'brier', 'ece_15bin', 'mean_confidence',
                                                                         'mean_confidence_when_correct',
                                                                         'mean_confidence_when_wrong')}, indent=2))
    print('Reliability (raw):')
    for b in raw['reliability']:
        print(f"  {b['bin']}: n={b['n']:5d} conf={b['mean_confidence']:.3f} acc={b['accuracy']:.3f}")


if __name__ == '__main__':
    main()
