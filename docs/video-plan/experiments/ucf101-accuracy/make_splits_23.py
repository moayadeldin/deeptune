"""Grouped train/val (seed 0) inside the official train list of UCF101 splits 2 and 3, same recipe as split 1.
Run from the DeepTune worktree root."""
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from handlers.split_dataset import split_with_test_file

# folder with the UCF101 manifests, feature caches and results (outside the repository)
DATA = Path(os.environ.get('DEEPTUNE_DATA', 'data'))
MAN = DATA / 'manifests' / 'ucf101'
OUT = DATA / 'results' / 'ucf101-accuracy-splits'
REF = json.loads((DATA / 'results' / 'ucf101-grouper-leakage01' / 'seed0' / 'splits' / 'grouped'
                  / 'data_splits_20261105_0527' / 'label_mapping.json').read_text(encoding='utf-8'))
for s in (2, 3):
    paths = split_with_test_file(MAN / f'split{s}' / 'development.parquet', MAN / f'split{s}' / 'test.parquet',
                                 OUT / f'split{s}', False, False, 'labels', 'video', grouper='group', seed=0)
    train, val, test = (pd.read_parquet(p) for p in paths)
    mapping = json.loads((Path(paths[0]).parent / 'label_mapping.json').read_text(encoding='utf-8'))
    assert mapping == REF, f'split {s}: label mapping differs from split 1'
    shared = val['group'].isin(set(train['group'])).mean() if 'group' in val else 'n/a'
    print(f'split{s}: train {len(train)} val {len(val)} test {len(test)} val-sharing-train-group {shared} '
          f'folder {Path(paths[0]).parent}')
