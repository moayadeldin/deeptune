"""Export events from many videos at once: one table, summaries, and one MP4 per event (feature F4).

Examples::

    # 1. Run a trained model over a whole folder (infer.py --timeline takes a folder) ...
    python infer.py --modality video --checkpoint runs/model/best.pth --df D:/videos --timeline --out runs/tl
    # 2. ... then export its events, with a clip for each one
    python export_events.py --source runs/tl --out runs/events --skip_labels Background --min_score 0.6 --clips
    # A search result or a label project (Label Videos page) works the same way
    python export_events.py --source runs/search --out runs/found --clips --pad_sec 1
    python export_events.py --source labels/kitchen.json --out runs/my-labels --clips

Writes ``events.csv`` (event, label, video, start/end/duration, score, source, clip and its actual times),
``summary_by_label.csv``, ``summary_by_video.csv`` (seconds and share of each label per video, every video of the
source), ``export.json`` and ``clips/<label>/``. A folder used by an earlier export needs ``--overwrite``.
Events from a timeline or a search are model output, not checked results; a label project's are yours.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analysis import event_export as ee


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='export_events.py', description='Export the events of a timeline run, a search '
                                'or a label project: a table, summaries and one MP4 per event.')
    p.add_argument('--source', type=str, required=True,
                   help='A timeline run folder (infer.py --timeline), a search results folder (search_videos.py) or '
                        'a label project file (.json, the Label Videos page).')
    p.add_argument('--out', type=str, required=True, help='Folder for events.csv, the summaries and the clips.')
    p.add_argument('--overwrite', action='store_true',
                   help='--out already holds an export: remove its tables and clips/ first (without this it is refused, '
                        'since event numbers change with the filters and old clips would point at the wrong events).')
    f = p.add_argument_group('which events')
    f.add_argument('--labels', type=str, nargs='+', default=None, help='Keep only these labels.')
    f.add_argument('--skip_labels', type=str, nargs='+', default=None, help='Leave out these labels (e.g. Background).')
    f.add_argument('--min_score', type=float, default=None,
                   help='Leave out events scored below this (timeline confidence, search similarity). Label '
                        'projects have no scores, so this leaves nothing of them.')
    f.add_argument('--min_duration_sec', type=float, default=0.0, help='Leave out events shorter than this.')
    c = p.add_argument_group('clips')
    c.add_argument('--clips', action='store_true',
                   help='Also cut one MP4 per event (MPEG-4, no sound; frames by presentation time, so variable-frame-'
                        'rate videos are cut right).')
    c.add_argument('--pad_sec', type=float, default=0.0, help='Seconds added before and after each clip.')
    c.add_argument('--max_clips', type=int, default=200, help='Cut at most this many clips (the first events).')
    c.add_argument('--max_side', type=int, default=0, help='Shrink clips so the longer side is at most this (0: keep).')
    return p


def check_args(p: argparse.ArgumentParser, args) -> None:
    try:
        kind = ee.detect_source(args.source)
    except ValueError as exc:
        p.error(f'--source: {exc}')
    if args.min_score is not None and kind == 'labels':
        p.error('--min_score: a label project has no scores')
    for name in ('min_duration_sec', 'pad_sec'):
        if getattr(args, name) < 0:
            p.error(f'--{name} must be >= 0')
    if args.max_clips < 1:
        p.error('--max_clips must be >= 1')
    if args.max_side < 0 or 0 < args.max_side < 16:
        p.error('--max_side must be 0 (keep) or at least 16')
    if args.labels and args.skip_labels and set(args.labels) & set(args.skip_labels):
        p.error('a label cannot be both kept (--labels) and left out (--skip_labels)')
    used = ee.used_outputs(args.out)
    if used and not args.overwrite:
        p.error(f'--out {args.out} already holds an export ({", ".join(used)}): choose another folder or add --overwrite')


def run(argv=None) -> dict:
    p = get_parser()
    args = p.parse_args(argv)
    check_args(p, args)
    record = ee.export_events(args.source, args.out, labels=args.labels or (), skip_labels=args.skip_labels or (),
                              min_score=args.min_score, min_duration_sec=args.min_duration_sec, clips=args.clips,
                              pad_sec=args.pad_sec, max_clips=args.max_clips, max_side=args.max_side,
                              overwrite=args.overwrite)
    print(f"{record['events']} event(s) from {record['videos']} video(s) ({record['what']}) -> {Path(args.out) / 'events.csv'}")
    if args.clips:
        c = record['clips']
        print(f"clips: {c['made']} made, {len(c['failed'])} failed, {c['not_made_over_max_clips']} over --max_clips")
    return record


def main(argv=None) -> int:
    run(argv)
    return 0


if __name__ == '__main__':
    sys.exit(main())
