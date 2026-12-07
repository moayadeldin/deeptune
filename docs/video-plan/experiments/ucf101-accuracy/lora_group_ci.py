"""Group-bootstrap 95 % interval of test accuracy for one finished UCF101 run (whole class x actor groups resampled).

Newer runs write this interval themselves (`metric_intervals.csv`, 2,000 draws). The split-1 LoRA run predates that
file, so its interval (10,000 draws) is recomputed here with the same DeepTune function, `evaluators.stats.bootstrap_ci`.
Groups come from the run's test manifest; rows of `predictions.csv` follow its order (`sample_index`).

    python docs/video-plan/experiments/ucf101-accuracy/lora_group_ci.py EVAL_OUTPUT_DIR TEST_PARQUET [--n_boot 10000]

Run from the repository root.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from evaluators.stats import bootstrap_ci  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('eval_dir', type=Path, help='the run\'s eval_output_* folder (holds predictions.csv)')
    parser.add_argument('test_parquet', type=Path, help='the test manifest the run was scored on (has a group column)')
    parser.add_argument('--n_boot', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    pred = pd.read_csv(args.eval_dir / 'predictions.csv').sort_values('sample_index').reset_index(drop=True)
    test = pd.read_parquet(args.test_parquet)
    if len(pred) != len(test) or not (pred['sample_index'].to_numpy() == np.arange(len(test))).all():
        sys.exit(f'predictions.csv has {len(pred)} rows, the test manifest {len(test)}: not the same test set')
    correct = pred['correct'].astype(bool).to_numpy()
    groups = test['group'].astype(str).to_numpy()
    ci = bootstrap_ci(lambda idx: float(correct[idx].mean()), len(correct), groups=groups, n_boot=args.n_boot, seed=args.seed)
    print(f"accuracy {ci['point']:.4f} ({int(correct.sum())}/{len(correct)}); 95 % CI {ci['low']:.4f}-{ci['high']:.4f}; "
          f"{ci['n_units']} {ci['unit']} units, {args.n_boot} draws, seed {args.seed}")


if __name__ == '__main__':
    main()
