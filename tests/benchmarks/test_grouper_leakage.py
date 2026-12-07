"""The grouped-versus-random validation study (benchmarks/grouper_leakage.py) on synthetic cached features. CPU, seconds.

Each source group has a strong signature and the class signal is weak, as with clips cut from one video: a random
validation split can score by recognising the source, a group-disjoint test cannot. The study must show that and must
use DeepTune's own --test_df split code for both arms."""
import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from benchmarks.grouper_leakage import leakage, make_splits, run_study
from datasets.snippet_features import FeatureStore

CLASSES, DIM = 4, 32


def _dataset(root: Path, dev_groups=12, test_groups=3, clips=4, seed=0):
    rng = np.random.default_rng(seed)
    store = FeatureStore(root / 'features')
    store.register_stream('rgb', {'fixture': 'grouped sources'}, DIM, None)
    frames = {}
    for split, count in (('development', dev_groups), ('test', test_groups)):
        rows = []
        for label in range(CLASSES):
            for g in range(count):
                group = f'c{label}_{split}_g{g:02d}'
                signature = rng.normal(0, 2.0, DIM)
                for c in range(clips):
                    vid = f'{group}_c{c}'
                    values = signature + rng.normal(0, .3, (2, DIM))
                    values[:, label] += 1.5  # weaker class signal, shared by every source of the class
                    store.write('rgb', vid, values.astype(np.float16), {'video_id': vid})
                    rows.append({'video_id': vid, 'labels': f'class{label}', 'group': group})
        frames[split] = root / f'{split}.parquet'
        pd.DataFrame(rows).to_parquet(frames[split], index=False)
    return store.root, frames['development'], frames['test']


HEAD = ['--head', 'linear_probe', '--num_epochs', '40', '--batch_size', '16', '--num_snippets', '2', '--learning_rate', '.05']


def test_the_study_finds_the_leak_a_random_split_hides(tmp_path):
    features, dev, test = _dataset(tmp_path)
    result = run_study(features, dev, test, tmp_path / 'study', [0, 1, 2], CLASSES, HEAD)
    grouped, random = result['arms']['grouped'], result['arms']['random']
    assert grouped['val_fraction_sharing_a_train_group']['values'] == [0.0, 0.0, 0.0]
    assert min(random['val_fraction_sharing_a_train_group']['values']) > .5
    assert random['optimism_accuracy']['mean'] > grouped['optimism_accuracy']['mean'] + .2
    assert result['random_minus_grouped_optimism']['ci95'][0] > 0
    runs = pd.read_csv(tmp_path / 'study' / 'runs.csv')
    assert len(runs) == 6 and set(runs.arm) == {'grouped', 'random'}
    # The test rows are the same official list in both arms.
    assert runs.groupby('seed').test_n.nunique().eq(1).all() and runs.test_n.iloc[0] == CLASSES * 3 * 4
    assert json.loads((tmp_path / 'study' / 'result.json').read_text())['seeds'] == [0, 1, 2]


def test_both_arms_use_deeptunes_own_split_and_differ_only_by_the_grouper(tmp_path):
    import handlers.split_dataset as split_dataset
    features, dev, test = _dataset(tmp_path)
    with mock.patch.object(split_dataset, 'split_with_test_file', wraps=split_dataset.split_with_test_file) as split:
        splits = make_splits(dev, test, tmp_path / 'splits', seed=3)
    assert [call.kwargs['grouper'] for call in split.call_args_list] == ['group', None]
    assert {call.kwargs['seed'] for call in split.call_args_list} == {3}
    for arm in ('grouped', 'random'):
        train, val, held_out = (pd.read_parquet(p) for p in splits[arm])
        assert len(train) + len(val) == len(pd.read_parquet(dev)) and len(held_out) == len(pd.read_parquet(test))
    assert leakage(*splits['grouped'][:2])['val_clips_sharing_a_train_group'] == 0
    assert leakage(*splits['random'][:2])['val_clips_sharing_a_train_group'] > 0


def test_manifests_without_groups_are_refused(tmp_path):
    features, dev, test = _dataset(tmp_path)
    pd.read_parquet(dev).drop(columns=['group']).to_parquet(tmp_path / 'nogroup.parquet', index=False)
    with pytest.raises(ValueError, match='group'):
        make_splits(tmp_path / 'nogroup.parquet', test, tmp_path / 'splits', seed=0)


def test_the_command_line_passes_head_flags_through(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
    import study_grouper_leakage
    features, dev, test = _dataset(tmp_path)
    assert study_grouper_leakage.main(['--features', str(features), '--df', str(dev), '--test_df', str(test), '--num_classes', '4',
                                       '--out', str(tmp_path / 'cli'), '--seeds', '0', '--', *HEAD, '--added_layers', '2',
                                       '--embed_size', '5']) == 0
    result = json.loads((tmp_path / 'cli' / 'result.json').read_text())
    assert result['head_flags'][-4:] == ['--added_layers', '2', '--embed_size', '5']
    saved = json.loads((tmp_path / 'cli' / 'seed0' / 'grouped' / 'cli_arguments.json').read_text())
    assert saved['embedding_dim'] == 5
