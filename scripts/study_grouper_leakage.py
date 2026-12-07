"""Grouped versus random validation split on the same rows: does --grouper stop source leakage? (benchmarks/grouper_leakage.py)

UCF101 split 1, from cached features of the frozen Kinetics-400 r3d_18 (the GPU step, once):

    python extract_features.py --data <data>/manifests/ucf101/split1/development.parquet --out F --model_version r3d_18
    python extract_features.py --data <data>/manifests/ucf101/split1/test.parquet --out F --model_version r3d_18
    python scripts/study_grouper_leakage.py --features F --df .../split1/development.parquet --test_df .../split1/test.parquet \
        --num_classes 101 --out <data>/results/ucf101-grouper-leakage01

More train_feature_head.py flags go last, after ``--head_flags`` (or after a bare ``--``), e.g.
``--head_flags --head linear_probe --num_epochs 20``. The desktop app runs this from Evaluate & Benchmarks.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--features', required=True, type=Path, help='Feature folder from extract_features.py covering both manifests.')
    p.add_argument('--df', required=True, type=Path, help="Development rows (parquet) with videos, labels, group and video_id.")
    p.add_argument('--test_df', required=True, type=Path, help='Group-disjoint test rows (parquet), e.g. the official UCF101 test list.')
    p.add_argument('--num_classes', required=True, type=int)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4], help='Validation split seeds (default 0-4).')
    p.add_argument('--head_flags', nargs=argparse.REMAINDER, default=[],
                   help='More train_feature_head.py flags, the same in both arms (must come last).')
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    head_flags = argv[argv.index('--') + 1:] if '--' in argv else []
    argv = argv[:argv.index('--')] if '--' in argv else argv
    args = build_parser().parse_args(argv)
    head_flags = list(args.head_flags) + head_flags
    from benchmarks.grouper_leakage import run_study
    result = run_study(args.features, args.df, args.test_df, args.out, args.seeds, args.num_classes, head_flags)
    gap = result['random_minus_grouped_optimism']
    print(f"Random minus grouped validation optimism (accuracy): {gap['mean']:+.4f} over {gap['n']} seeds, 95% CI {gap['ci95']}")
    print(f"Saved {args.out / 'result.json'} and {args.out / 'runs.csv'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
