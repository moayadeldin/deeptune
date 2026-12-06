"""Split a video into chapters where its scene changes, with a thumbnail per chapter and a summary sheet.

Examples::

    python chapters.py --video holiday.mp4 --out runs/chapters
    # label each chapter with what a trained model saw (a timeline run of the same video)
    python infer.py --modality video --checkpoint runs/model/model_weights.pth --data holiday.mp4 --timeline --out runs/tl
    python chapters.py --video holiday.mp4 --out runs/chapters --timeline runs/tl

Writes ``chapters.csv`` (chapter, start/end, length, first frame, cut strength, thumbnail, label), ``chapters.json``,
``thumbnails/``, ``summary_sheet.png`` and ``distances.csv`` (every sampled change, to choose a threshold). The cuts
are measured (colour change between frames), not a model's output; labels from a timeline run are model output. Cuts
between shots of similar colours (slide changes, black-and-white footage) can be missed. See analysis/chapters.py.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from analysis import chapters as ch


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='chapters.py', description='Split a video into chapters where its scene changes: '
                                'chapters.csv, a thumbnail per chapter and a summary sheet.')
    p.add_argument('--video', type=str, required=True, help='The video file.')
    p.add_argument('--out', type=str, required=True, help='Folder for chapters.csv, chapters.json, thumbnails/ and '
                                                          'summary_sheet.png.')
    p.add_argument('--sample_fps', type=float, default=2.0,
                   help='Frames compared per second (default 2). Cuts are then placed on the exact frame.')
    p.add_argument('--threshold', type=float, default=None,
                   help='Colour change (0-1) that counts as a cut. Default: automatic, from the video\'s own changes '
                        f'(at least {ch.THRESHOLD_FLOOR}). Lower finds more chapters.')
    p.add_argument('--min_chapter_sec', type=float, default=2.0,
                   help='Shortest chapter in seconds (default 2): weaker cuts closer than this to a stronger one are dropped.')
    p.add_argument('--timeline', type=str, default=None,
                   help='Optional: a timeline run of this video (infer.py --timeline). Each chapter gets the class the '
                        'model predicted for most of it (model output).')
    return p


def check_args(p: argparse.ArgumentParser, args) -> None:
    if not Path(args.video).is_file():
        p.error(f'--video: {args.video} not found')
    if not 0 < args.sample_fps <= 30:  # also refuses nan
        p.error('--sample_fps must be above 0 and at most 30')
    if args.threshold is not None and not 0 < args.threshold <= 1:
        p.error('--threshold must be above 0 and at most 1')
    if not math.isfinite(args.min_chapter_sec) or args.min_chapter_sec < 0:
        p.error('--min_chapter_sec must be a number >= 0')
    if args.timeline:
        from analysis.event_export import detect_source
        try:
            if detect_source(args.timeline) != 'timeline':
                raise ValueError(f'{args.timeline} is not a timeline run')
        except ValueError as exc:
            p.error(f'--timeline: {exc}')


def main(argv=None) -> dict:
    p = get_parser()
    args = p.parse_args(argv)
    check_args(p, args)
    return ch.find_chapters(args.video, args.out, sample_fps=args.sample_fps, threshold=args.threshold,
                            min_chapter_sec=args.min_chapter_sec, timeline=args.timeline)


def cli(argv=None) -> int:
    main(argv)
    return 0


if __name__ == '__main__':
    sys.exit(cli())
