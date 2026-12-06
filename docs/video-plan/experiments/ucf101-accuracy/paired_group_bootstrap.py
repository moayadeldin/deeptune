"""Group-level paired bootstrap of the accuracy gain of the selected UCF101 split-1 ensemble over each single linear head
(review V-069: McNemar treats clips as independent; clips of one class x actor group are not).

The ensemble is rebuilt from the stored test predictions exactly as selected on validation (geometric mean,
0.3 V-JEPA 2 + 0.7 SigLIP, linear heads). Whole groups are resampled with replacement, the same draw for both models.

    python docs/video-plan/experiments/ucf101-accuracy/paired_group_bootstrap.py [RESULTS_DIR]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# folder with the UCF101 manifests, feature caches and results (outside the repository)
DATA = Path(os.environ.get('DEEPTUNE_DATA', 'data'))
RES = Path(sys.argv[1] if len(sys.argv) > 1 else DATA / 'results' / 'ucf101-accuracy01')
WEIGHT, N_BOOT = 0.3, 10000


def load(name):
    df = pd.read_csv(RES / name / 'predictions.csv').sort_values('video_id').reset_index(drop=True)
    cols = sorted((c for c in df.columns if c.startswith('probability_')), key=lambda c: int(c.split('_')[1]))
    return df, df[cols].to_numpy(np.float64)


a_df, a = load('vjepa-linear')
b_df, b = load('siglip-linear')
assert (a_df['video_id'] == b_df['video_id']).all()
y = a_df['target'].to_numpy(int)
mix = WEIGHT * np.log(np.clip(a, 1e-12, 1)) + (1 - WEIGHT) * np.log(np.clip(b, 1e-12, 1))
right = {'ensemble': mix.argmax(1) == y, 'vjepa2_linear': a.argmax(1) == y, 'siglip_linear': b.argmax(1) == y}
groups = a_df['group'].astype(str).to_numpy()
uniq, inv = np.unique(groups, return_inverse=True)
n_clips = np.bincount(inv, minlength=len(uniq))
per_group = {k: np.bincount(inv, v.astype(float), minlength=len(uniq)) for k, v in right.items()}
rng = np.random.default_rng(0)
draws = rng.integers(0, len(uniq), (N_BOOT, len(uniq)))
out = {'clips': int(len(y)), 'groups': int(len(uniq)), 'bootstrap_draws': N_BOOT, 'accuracy': {k: float(v.mean()) for k, v in right.items()}}
for single in ('vjepa2_linear', 'siglip_linear'):
    gain = (per_group['ensemble'][draws].sum(1) - per_group[single][draws].sum(1)) / n_clips[draws].sum(1)
    out[f'gain_vs_{single}'] = {'point': float(right['ensemble'].mean() - right[single].mean()),
                                'ci95_group_bootstrap': [float(np.percentile(gain, 2.5)), float(np.percentile(gain, 97.5))],
                                'share_of_draws_with_gain_le_0': float((gain <= 0).mean())}
print(json.dumps(out, indent=2))
(RES / 'paired_group_bootstrap.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
