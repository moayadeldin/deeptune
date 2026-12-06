"""Real-weights check of search_videos.py (feature F1): SigLIP finds a known moment, an example frame finds itself,
and zero-shot labels name three single-colour videos. Needs the SigLIP weights on this computer (or
--allow_download); runs on the GPU when there is one.

    python scripts/smoke_search.py [--out DIR] [--device cpu]

Synthetic videos (25 fps, 256x256): A is grey for 4 s, red for 3 s, grey for 4 s; B is all green; C all blue.
Gates: the text "a red image" puts its best moment inside A's red part (3.5-7.5 s, allowing the 1 s sample grid),
an example frame of A's red part does the same, and the labels green/blue are right for B and C (A is mostly
grey, so its label is printed, not gated). Prints
the timings and, on a GPU, the peak memory.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write_clip(path: Path, segments, fps=25, size=256) -> Path:
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (size, size))
    if not writer.isOpened():
        raise SystemExit(f'Could not write the synthetic clip {path}.')
    for rgb, seconds in segments:
        frame = np.zeros((size, size, 3), np.uint8)
        frame[:] = rgb
        for _ in range(int(seconds * fps)):
            writer.write(frame[:, :, ::-1].copy())
    writer.release()
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=None)
    p.add_argument('--device', default='auto')
    p.add_argument('--model', default=None)
    p.add_argument('--allow_download', action='store_true')
    args = p.parse_args(argv)
    import torch
    import search_videos
    out = Path(args.out or tempfile.mkdtemp(prefix='smoke_search_'))
    out.mkdir(parents=True, exist_ok=True)
    videos = out / 'videos'
    videos.mkdir(exist_ok=True)
    grey, red, green, blue = (128, 128, 128), (220, 20, 20), (20, 200, 20), (20, 20, 220)
    a = write_clip(videos / 'A_red_middle.mp4', [(grey, 4), (red, 3), (grey, 4)])
    write_clip(videos / 'B_green.mp4', [(green, 5)])
    write_clip(videos / 'C_blue.mp4', [(blue, 5)])
    common = ['--index', str(out / 'index'), '--device', args.device] + (['--model', args.model] if args.model else []) \
        + (['--allow_download'] if args.allow_download else [])
    if torch.cuda.is_available() and args.device != 'cpu':
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    build = search_videos.run(common + ['--add', str(videos)])
    t_build = time.time() - t0
    failures = []
    if build['build']['added'] != 3:
        failures.append(f"index: {build['build']}")
    t0 = time.time()
    search_videos.run(common + ['--text', 'a red image', '--out', str(out / 'text'), '--top_k', '3'])
    t_query = time.time() - t0
    top = json.loads((out / 'text' / 'search_results.json').read_text(encoding='utf-8'))['moments'][0]
    print(f"text 'a red image': {top['video']} {top['start_sec']}-{top['end_sec']} s, peak {top['peak_sec']} s, "
          f"score {top['score']}, match {top['match_prob']}")
    if not (top['video'] == a.name and 3.5 <= top['peak_sec'] <= 7.5):
        failures.append(f'text search: best moment {top}')
    search_videos.run(common + ['--video', str(a), '--at_sec', '5', '--out', str(out / 'frame'), '--top_k', '3'])
    top = json.loads((out / 'frame' / 'search_results.json').read_text(encoding='utf-8'))['moments'][0]
    print(f"frame of A at 5 s: {top['video']} {top['start_sec']}-{top['end_sec']} s, peak {top['peak_sec']} s")
    if not (top['video'] == a.name and 3.5 <= top['peak_sec'] <= 7.5):
        failures.append(f'example frame: best moment {top}')
    search_videos.run(common + ['--classes', 'red,green,blue', '--out', str(out / 'labels')])
    labels = {r['video']: r['label_1'] for r in
              json.loads((out / 'labels' / 'labels.json').read_text(encoding='utf-8'))['videos']}
    print(f'labels: {labels}')
    if labels.get('B_green.mp4') != 'green' or labels.get('C_blue.mp4') != 'blue':
        failures.append(f'labels: {labels}')
    peak = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() and args.device != 'cpu' else None
    print(f'index of 21 s of video: {t_build:.1f} s (includes loading the model); one text search: {t_query:.1f} s'
          + (f'; peak GPU {peak:.2f} GB' if peak is not None else ''))
    print('SMOKE SEARCH ' + ('PASS' if not failures else 'FAIL: ' + '; '.join(failures)))
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
