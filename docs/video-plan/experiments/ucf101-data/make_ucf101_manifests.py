"""Build the UCF101 manifests used by every UCF101 result: the three official splits, no subsampling.

Input: the UCF101 videos (`UCF-101/<Class>/v_<Class>_gNN_cMM.avi`, 13,320 files) and the official list folder
`ucfTrainTestlist` (classInd.txt, trainlist0N.txt, testlist0N.txt), both from the UCF CRCV website.
Output: `DEST/split{1,2,3}/development.parquet` (official train list) and `test.parquet` (official test list), with the
columns `videos`, `labels`, `group` (class + actor, e.g. `ApplyEyeMakeup_g08`) and `video_id`, plus `DEST/protocol.json`
with the SHA-256 of each list file. Validation is drawn later, inside the official train list only, by
`deeptune.py --grouper group`, so no actor group is in two of train / val / test.

    python docs/video-plan/experiments/ucf101-data/make_ucf101_manifests.py --videos UCF-101 --lists ucfTrainTestlist --destination manifests/ucf101

Standalone copy of `prepare_ucf` from the `video/real-benchmarks` branch (benchmarks/real_data.py, 9da38fa), which
built the manifests behind the recorded results. Checked 2026-11-29: same rows and the same protocol.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def safe_member(name):
    """Only relative paths, including when read on Windows."""
    path = PurePosixPath(name.replace('\\', '/'))
    if path.is_absolute() or '..' in path.parts or any(':' in part for part in path.parts):
        raise ValueError(f'Unsafe path in list file: {name}')
    return path


def ucf_rows(list_file, videos_root, classes):
    rows, seen = [], set()
    for line in Path(list_file).read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        fields = line.split()
        relative = safe_member(fields[0])
        if len(relative.parts) != 2 or relative.parts[0] not in classes:
            raise ValueError(f'Unknown UCF class/path: {line}')
        match = re.fullmatch(r'v_(.+)_g(\d{2})_c(\d{2})\.avi', relative.name)
        # The official lists spell HandstandPushups differently from the v_HandStandPushups file names. The exact
        # path is kept; only this class-name comparison ignores case.
        if not match or match[1].casefold() != relative.parts[0].casefold():
            raise ValueError(f'Invalid UCF filename: {line}')
        if len(fields) == 2 and int(fields[1]) != classes[relative.parts[0]]:
            raise ValueError(f'Class index disagrees with classInd.txt: {line}')
        if str(relative) in seen:
            raise ValueError(f'Duplicate official entry: {relative}')
        seen.add(str(relative))
        video = Path(videos_root).joinpath(*relative.parts).resolve()
        if not video.is_file() or video.stat().st_size == 0:
            raise FileNotFoundError(video)
        rows.append(dict(videos=str(video), labels=relative.parts[0],
                         group=f'{relative.parts[0]}_g{match[2]}', video_id=relative.stem))
    return rows


def prepare_ucf(videos_root, lists_root, destination, expected_classes=101, expected_videos=13320):
    import pandas as pd
    lists_root, destination = Path(lists_root), Path(destination)
    class_file = lists_root / 'classInd.txt'
    classes = {}
    for line in class_file.read_text(encoding='utf-8-sig').splitlines():
        index, name = line.split()
        if name in classes or int(index) in classes.values():
            raise ValueError('Duplicate class index/name')
        classes[name] = int(index)
    if len(classes) != expected_classes or set(classes.values()) != set(range(1, expected_classes + 1)):
        raise ValueError(f'Expected {expected_classes} contiguous UCF class indices')
    report = {'dataset': 'UCF101', 'official_splits': {}, 'class_file_sha256': sha256(class_file),
              'protocol': 'Official train/test; validation group-disjoint within official train only'}
    cohorts, frames = [], []
    for split in (1, 2, 3):
        train_file, test_file = [lists_root / f'{name}list{split:02}.txt' for name in ('train', 'test')]
        train, test = [ucf_rows(path, videos_root, classes) for path in (train_file, test_file)]
        for part in (train, test):
            if {row['labels'] for row in part} != set(classes):
                raise ValueError(f'Split {split} does not contain every class')
        for key in ('videos', 'group'):
            if {r[key] for r in train} & {r[key] for r in test}:
                raise ValueError(f'Official split {split} overlaps by {key}')
        cohort = {r['videos'] for r in train + test}
        if len(cohort) != expected_videos:
            raise ValueError(f'Split {split}: expected {expected_videos} videos, got {len(cohort)}')
        cohorts.append(cohort)
        frames.append((split, pd.DataFrame(train), pd.DataFrame(test)))
        report['official_splits'][str(split)] = dict(train=len(train), test=len(test), classes=len(classes),
            train_list_sha256=sha256(train_file), test_list_sha256=sha256(test_file), shared_groups=0)
    if any(cohort != cohorts[0] for cohort in cohorts):
        raise ValueError('The official splits refer to different video cohorts')
    destination.mkdir(parents=True, exist_ok=True)
    for split, train, test in frames:
        folder = destination / f'split{split}'
        folder.mkdir(exist_ok=True)
        train.to_parquet(folder / 'development.parquet', index=False)
        test.to_parquet(folder / 'test.parquet', index=False)
    (destination / 'protocol.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--videos', type=Path, required=True, help='the UCF-101 folder (one subfolder per class)')
    parser.add_argument('--lists', type=Path, required=True, help='the ucfTrainTestlist folder')
    parser.add_argument('--destination', type=Path, required=True, help='output folder for split1..3 and protocol.json')
    args = parser.parse_args()
    print(json.dumps(prepare_ucf(args.videos, args.lists, args.destination), indent=2))


if __name__ == '__main__':
    main()
