"""Does ``--grouper`` stop leakage on real data? A grouped versus random validation split on the same development rows.

UCF101 cuts several clips from each source video and names the sources ``g01``..``g25`` per class; the official test
lists hold out whole groups. A validation split drawn at random from the development rows puts clips of one source on
both sides, so the validation score measures recognising footage already seen. Splitting by ``group`` (DeepTune's
``--grouper`` path) keeps each source on one side. The test this module runs, per seed:

1. split the development rows with DeepTune's own ``handlers.split_dataset.split_with_test_file``: once with
   ``grouper='group'`` and once with no group column (what a user without ``--grouper`` gets: stratified random);
2. train the same head (``train_feature_head.py``) on each training part, from the same cached features;
3. score both on their own validation part and on the official, group-disjoint test list.

The validation-minus-test gap is the optimism of each validation scheme. ``--grouper`` works if the grouped gap is near
zero and the random one is larger; the paired difference of the two gaps over seeds is the result. Both arms use the
same seed, rows, features, head and epochs, so the split is the only difference. The test list is never used to choose
anything.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, stdev

import pandas as pd

GROUP = 'group'
ARMS = ('grouped', 'random')


def _without_group(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(columns=[GROUP])


def make_splits(df_path: Path, test_df_path: Path, out: Path, seed: int) -> dict:
    """(train, val, test) parquet paths per arm, from DeepTune's ``--test_df`` split with and without the grouper."""
    from handlers.split_dataset import split_with_test_file
    dev, test = pd.read_parquet(df_path), pd.read_parquet(test_df_path)
    if GROUP not in dev.columns or GROUP not in test.columns:
        raise ValueError(f"Both manifests need a {GROUP!r} column: it defines the grouped arm and measures the random arm's leakage.")
    plain = out / 'inputs'
    plain.mkdir(parents=True, exist_ok=True)
    _without_group(dev).to_parquet(plain / 'development.parquet', index=False)
    _without_group(test).to_parquet(plain / 'test.parquet', index=False)
    splits = {
        'grouped': split_with_test_file(df_path, test_df_path, out / 'grouped', False, False, 'labels', 'video', grouper=GROUP, seed=seed),
        'random': split_with_test_file(plain / 'development.parquet', plain / 'test.parquet', out / 'random', False, False, 'labels',
                                       'video', grouper=None, seed=seed),
    }
    # The random arm's parts lost the group column; put it back by video id so its leakage can be counted.
    group_of = dict(zip(dev['video_id'].astype(str), dev[GROUP].astype(str)))
    group_of.update(zip(test['video_id'].astype(str), test[GROUP].astype(str)))
    for path in splits['random']:
        part = pd.read_parquet(path)
        part[GROUP] = part['video_id'].astype(str).map(group_of)
        if part[GROUP].isna().any():
            raise ValueError(f'{path}: rows without a known group.')
        part.to_parquet(path.with_name(path.stem + '_with_group.parquet'), index=False)
    return splits


def _with_groups(path: Path) -> pd.DataFrame:
    labelled = path.with_name(path.stem + '_with_group.parquet')
    return pd.read_parquet(labelled if labelled.is_file() else path)


def leakage(train_path: Path, val_path: Path) -> dict:
    """How much of validation shares a source group with training."""
    train, val = _with_groups(train_path), _with_groups(val_path)
    seen = set(train[GROUP].astype(str))
    shared = val[GROUP].astype(str).isin(seen)
    return {'val_clips': int(len(val)), 'val_clips_sharing_a_train_group': int(shared.sum()),
            'val_fraction_sharing_a_train_group': float(shared.mean()), 'val_groups': int(val[GROUP].nunique())}


def train_and_score(features: Path, train: Path, val: Path, test: Path, out: Path, num_classes: int,
                    head_flags: list[str]) -> dict:
    """Train with train_feature_head.py (its split audit included), then score validation and test with its evaluator."""
    import torch
    import train_feature_head as tfh
    from datasets.feature_dataset import CachedFeatureDataset
    from src.video.feature_heads import build_feature_head
    # --fixed-seed: both arms start from the same initial head; the study's seed varies the split.
    args = tfh.build_parser().parse_args(['--features', str(features), '--train_df', str(train), '--val_df', str(val),
                                          '--out', str(out), '--num_classes', str(num_classes), '--fixed-seed', *head_flags])
    weights = tfh.train(args)
    saved = json.loads((out / 'cli_arguments.json').read_text(encoding='utf-8'))
    options = (dict(width=saved['probe_width'], depth=saved['probe_depth'], num_heads=saved['probe_heads'])
               if saved['head'] == 'attentive_probe' else {})
    head = build_feature_head(saved['head'], saved['input_dim'], num_classes, saved['mode'],
                              embed_size=saved['embed_size'] if saved['added_layers'] == 2 else None, **options)
    head.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    from options import DEVICE
    head.to(DEVICE)
    common = dict(features_dir=features, streams=saved['streams'], num_snippets=saved['num_snippets'], target=saved['target'])
    scores = {}
    for name, rows in (('val', val), ('test', test)):
        loader = tfh._loader(CachedFeatureDataset(rows, train=False, **common), saved['batch_size'], False, 0)
        metrics = tfh.evaluate_head(head, loader, saved['mode'], predictions_path=out / f'predictions_{name}.csv')
        scores[name] = {k: metrics[k] for k in ('accuracy', 'balanced_accuracy', 'macro_f1', 'n')}
    return scores


def _summary(values: list[float]) -> dict:
    """Mean, sample sd and a two-sided 95% t interval over seeds (None with one seed)."""
    from scipy.stats import t
    count = len(values)
    spread = stdev(values) if count > 1 else 0.0
    half = float(t.ppf(0.975, count - 1) * spread / math.sqrt(count)) if count > 1 else None
    centre = mean(values)
    return {'mean': centre, 'sd': spread, 'n': count, 'ci95': None if half is None else [centre - half, centre + half],
            'values': values}


def run_study(features: Path, df_path: Path, test_df_path: Path, out: Path, seeds, num_classes: int,
              head_flags: list[str] | None = None) -> dict:
    """Both arms for every seed; writes ``runs.csv`` and ``result.json`` into ``out`` and returns the result."""
    head_flags = list(head_flags or [])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        splits = make_splits(df_path, test_df_path, out / f'seed{seed}' / 'splits', seed)
        for arm in ARMS:
            train, val, test = splits[arm]
            scores = train_and_score(features, train, val, test, out / f'seed{seed}' / arm, num_classes, head_flags)
            row = {'seed': seed, 'arm': arm, **leakage(train, val)}
            for split, metrics in scores.items():
                row.update({f'{split}_{k}': v for k, v in metrics.items()})
            row['optimism_accuracy'] = row['val_accuracy'] - row['test_accuracy']
            rows.append(row)
            pd.DataFrame(rows).to_csv(out / 'runs.csv', index=False)
            print(f"seed {seed} {arm}: val {row['val_accuracy']:.4f} test {row['test_accuracy']:.4f} "
                  f"optimism {row['optimism_accuracy']:+.4f}; {row['val_fraction_sharing_a_train_group']:.1%} of val shares a train group")
    table = pd.DataFrame(rows)
    by_arm = {arm: {metric: _summary(table.loc[table.arm == arm, metric].tolist())
                    for metric in ('val_accuracy', 'test_accuracy', 'optimism_accuracy', 'val_fraction_sharing_a_train_group')}
              for arm in ARMS}
    paired = (table[table.arm == 'random'].set_index('seed')['optimism_accuracy']
              - table[table.arm == 'grouped'].set_index('seed')['optimism_accuracy'])
    result = {'question': 'Does a grouped validation split (--grouper) estimate group-disjoint test accuracy better than a random one?',
              'features': str(features), 'development': str(df_path), 'test': str(test_df_path), 'seeds': list(seeds),
              'head_flags': head_flags, 'arms': by_arm,
              'random_minus_grouped_optimism': _summary(paired.tolist()),
              'note': 'Same rows, features, head, epochs and seed in both arms; only the validation split differs. The official '
                      'test list is used for scoring only.'}
    (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result
