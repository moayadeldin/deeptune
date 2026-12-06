"""Search your videos by typing what you are looking for, or by an example frame; label videos without training.

Examples::

    # 1. Build (or update) an index of a folder: one frame per second is embedded with SigLIP.
    python search_videos.py --index runs/my-index --add D:/videos --recursive
    # 2. Find moments by text, or by an example image / a frame of another video.
    python search_videos.py --index runs/my-index --text "a dog catching a frisbee" --out runs/search
    python search_videos.py --index runs/my-index --image example.jpg --out runs/search
    python search_videos.py --index runs/my-index --video other.mp4 --at_sec 12.5 --out runs/search
    # 3. Zero-shot labels: rank the class names you give for every indexed video (no training).
    python search_videos.py --index runs/my-index --classes "cooking,cycling,swimming" --out runs/labels

Re-running ``--add`` embeds only new or changed files and drops files that were deleted (unless ``--no_prune``).

Scores: ``score`` is the cosine similarity between the query and the frame (higher is closer). Moments are the
frames that stand out for this query over the whole index (``--strictness``), so a query that matches nothing still
returns its closest frames; for text, ``match_prob`` is SigLIP's approximate match probability and says how good the best
match is in absolute terms. These are model outputs, not checked results.

Writes to ``--out``: ``search_results.csv`` / ``.json`` and ``thumbnails/`` (one frame per moment), or ``labels.csv``
/ ``.json``; and ``search_args.json``.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

from analysis import video_search as vs

ACTIONS = ('--add', '--text', '--image', '--video', '--classes', '--classes_file')


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='search_videos.py',
                                description='Search videos by text or by example, and label them zero-shot '
                                            '(SigLIP). Results are model outputs, not checked results.')
    p.add_argument('--index', type=str, required=True,
                   help='Index folder: created by --add, read by the searches.')
    g = p.add_argument_group('build or update the index')
    g.add_argument('--add', type=str, nargs='+', default=None,
                   help='Video files and/or folders to add. Only new or changed files are embedded.')
    g.add_argument('--recursive', action='store_true', help='With --add: also look in subfolders.')
    g.add_argument('--sample_fps', type=float, default=1.0,
                   help='Frames embedded per second of video when building (default 1). Fixed for an index.')
    g.add_argument('--batch_size', type=int, default=16, help='Frames per model call (default 16).')
    g.add_argument('--no_prune', action='store_true',
                   help='With --add: keep index entries whose video file was deleted (default: drop them).')
    q = p.add_argument_group('search')
    q.add_argument('--text', type=str, default=None, help='Describe what you are looking for, in English.')
    q.add_argument('--image', type=str, default=None, help='Find moments that look like this image.')
    q.add_argument('--video', type=str, default=None, help='Find moments that look like a frame of this video '
                                                           '(with --at_sec).')
    q.add_argument('--at_sec', type=float, default=None, help='With --video: the time of the example frame.')
    q.add_argument('--top_k', type=int, default=20, help='Moments to return (default 20).')
    q.add_argument('--strictness', type=float, default=0.5,
                   help='0-1: how far above the typical frame, towards the best one, a frame must score to count '
                        '(default 0.5). Higher gives fewer, tighter moments.')
    q.add_argument('--smooth', type=int, default=3,
                   help='Running median over this many samples before grouping (odd; 1 = off; default 3).')
    q.add_argument('--max_gap_sec', type=float, default=1.0,
                   help='Join hits closer than this many seconds into one moment (default 1).')
    q.add_argument('--no_thumbnails', action='store_true', help='Do not save a thumbnail per moment.')
    z = p.add_argument_group('zero-shot labels')
    z.add_argument('--classes', type=str, default=None,
                   help='Comma-separated class names, e.g. "cooking,cycling". CamelCase and_underscores are split '
                        'into words for the prompts.')
    z.add_argument('--classes_file', type=str, default=None,
                   help='Text file with one class name per line (a CSV: its first column).')
    z.add_argument('--templates', type=str, nargs='+', default=list(vs.DEFAULT_TEMPLATES),
                   help='Prompt templates; {} is replaced by the class phrase. Their embeddings are averaged.')
    m = p.add_argument_group('model and output')
    m.add_argument('--model', type=str, default=None,
                   help='SigLIP checkpoint: a Hugging Face id or a local folder. Default: the index\'s model, '
                        'else google/siglip-so400m-patch14-384.')
    m.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'],
                   help='Where the model runs (default: the GPU when there is one).')
    m.add_argument('--allow_download', action='store_true',
                   help='Download the SigLIP weights (about 3.5 GB) when they are not on this computer.')
    m.add_argument('--out', type=str, default=None,
                   help='Folder for search or label results (default: <index>/results/<time>).')
    return p


def check_args(p: argparse.ArgumentParser, args) -> None:
    """Every check that needs no model or video, so mistakes fail in a second."""
    queries = [n for n in ('text', 'image', 'video') if getattr(args, n) is not None]
    labels = args.classes is not None or args.classes_file is not None
    if not (args.add or queries or labels):
        p.error(f'nothing to do: give one of {", ".join(ACTIONS)}')
    if len(queries) + int(labels) > 1:
        p.error('give one search per run: --text, --image, --video, or --classes/--classes_file')
    if args.classes is not None and args.classes_file is not None:
        p.error('give either --classes or --classes_file')
    if args.text is not None and not args.text.strip():
        p.error('--text is empty')
    if (args.video is None) != (args.at_sec is None):
        p.error('--video and --at_sec go together')
    if args.at_sec is not None and args.at_sec < 0:
        p.error('--at_sec must be >= 0')
    for name in ('image', 'video', 'classes_file'):
        value = getattr(args, name)
        if value is not None and not Path(value).is_file():
            p.error(f'--{name}: file not found: {value}')
    for item in args.add or []:
        if not Path(item).exists():
            p.error(f'--add: not found: {item}')
    if not args.sample_fps > 0:
        p.error('--sample_fps must be > 0')
    if args.batch_size < 1:
        p.error('--batch_size must be >= 1')
    if args.top_k < 1:
        p.error('--top_k must be >= 1')
    if not 0 <= args.strictness <= 1:
        p.error('--strictness must be between 0 and 1')
    if args.smooth < 1 or args.smooth % 2 == 0:
        p.error('--smooth must be an odd number >= 1')
    if args.max_gap_sec < 0:
        p.error('--max_gap_sec must be >= 0')
    if not all('{}' in t for t in args.templates):
        p.error('--templates: each template needs {} for the class phrase')
    if labels:
        try:
            classes = vs.read_classes(args.classes, args.classes_file)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
        if len(classes) < 2:
            p.error('give at least two classes')
        if len(set(classes)) != len(classes):
            p.error('class names must be unique')
    index_file = Path(args.index) / vs.INDEX_FILE
    if args.add and index_file.is_file():
        try:
            have = float(json.loads(index_file.read_text(encoding='utf-8'))['sample_fps'])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            p.error(f'--index: cannot read {index_file}: {exc}')
        if abs(have - args.sample_fps) > 1e-9:
            p.error(f'--sample_fps: this index samples {have} frames per second, not {args.sample_fps}; '
                    'use a new index folder to change it')
    if not args.add and not (Path(args.index) / vs.INDEX_FILE).is_file():
        p.error(f'--index: no index in {args.index}; build one with --add first')
    if args.device == 'cuda':
        import torch
        if not torch.cuda.is_available():
            p.error('--device cuda: no CUDA GPU is available')


def example_frame(args):
    """The query image as RGB uint8: --image, or the frame of --video at --at_sec."""
    import cv2
    if args.image:
        bgr = cv2.imread(args.image)
        if bgr is None:
            raise SystemExit(f'Could not read the image {args.image}.')
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cap = cv2.VideoCapture(args.video)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.at_sec * 1000.0)
        ok, bgr = cap.read()
    finally:
        cap.release()
    if not ok:
        raise SystemExit(f'Could not read a frame of {args.video} at {args.at_sec} s.')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run(argv=None, embedder_factory=None) -> dict:
    """Do the work and return a short report (tests read it). ``embedder_factory(model_name)`` replaces SigLIP."""
    p = get_parser()
    args = p.parse_args(argv)
    check_args(p, args)
    started = time.time()
    index_dir = Path(args.index)
    existing = vs.SearchIndex.open(index_dir) if (index_dir / vs.INDEX_FILE).is_file() else None
    model = args.model or (existing.meta['model']['name'] if existing else None)
    if embedder_factory is None:
        from analysis.siglip_embedder import DEFAULT_MODEL, SiglipEmbedder

        def embedder_factory(name):
            return SiglipEmbedder(name or DEFAULT_MODEL, device=args.device, allow_download=args.allow_download)
    embedder = embedder_factory(model)
    info = embedder.info()
    if existing is not None:
        existing.check_model(info)
    report: dict = {'index': str(index_dir.resolve())}

    if args.add:
        index = vs.SearchIndex.open_or_create(index_dir, info, args.sample_fps)
        videos = vs.list_videos(args.add, recursive=args.recursive)
        print(f'{len(videos)} video file(s) found')
        report['build'] = vs.build_index(videos, index, embedder, batch_size=args.batch_size,
                                         prune=not args.no_prune)
        print(f"added {report['build']['added']}, unchanged {report['build']['skipped']}, "
              f"failed {report['build']['failed']}, removed {report['build']['pruned']}")
        existing = index
    index = existing
    report['videos_in_index'] = len(index.meta['videos'])

    labels = args.classes is not None or args.classes_file is not None
    has_query = any(getattr(args, n) is not None for n in ('text', 'image', 'video'))
    if not (has_query or labels):
        return report
    if not index.meta['videos']:
        raise SystemExit('The index has no videos yet; add some with --add.')
    out = Path(args.out) if args.out else index_dir / 'results' / datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    cleared = clear_previous_results(out, 'labels' if labels else 'search', index_dir)
    if cleared:
        print(f'Replaced the earlier results in {out} ({cleared} file(s)).')
    common = {'kind': 'model_output', 'model': info.get('name'), 'model_revision': info.get('revision'),
              'model_licence': info.get('licence'), 'index': str(index_dir.resolve()),
              'videos_searched': len(index.meta['videos']), 'sample_fps': index.meta['sample_fps']}

    if labels:
        classes = vs.read_classes(args.classes, args.classes_file)
        rows = vs.zero_shot_labels(index, embedder, classes, templates=args.templates)
        vs.write_csv(out / 'labels.csv', rows)
        result = {**common, 'classes': classes, 'templates': args.templates, 'videos': rows}
        (out / 'labels.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        for r in rows[:20]:
            print(f"{r['video']}: {r['label_1']} ({r['share_1']:.0%} of the given classes)")
        report['labels'] = str(out / 'labels.csv')
    else:
        if args.text is not None:
            query = vs.text_query_embedding(embedder, args.text)
            scale, bias = info.get('logit_scale'), info.get('logit_bias')
            query_desc = {'type': 'text', 'text': args.text}
        else:
            query = embedder.image([example_frame(args)])[0]
            scale = bias = None  # SigLIP's probability is for image-text pairs only
            query_desc = ({'type': 'image', 'image': str(Path(args.image).resolve())} if args.image else
                          {'type': 'video_frame', 'video': str(Path(args.video).resolve()), 'at_sec': args.at_sec})
        moments = vs.search(index, query, top_k=args.top_k, strictness=args.strictness, smooth=args.smooth,
                            max_gap_sec=args.max_gap_sec, logit_scale=scale, logit_bias=bias)
        rows = [m.as_row(i) for i, m in enumerate(moments, 1)]
        if not args.no_thumbnails:
            for row in rows:
                thumb = vs.save_thumbnail(row['path'], row['peak_sec'],
                                          out / 'thumbnails' / f"{row['rank']:03d}_{row['video_id']}.jpg")
                row['thumbnail'] = str(thumb) if thumb else ''
        vs.write_csv(out / 'search_results.csv', rows)
        result = {**common, 'query': query_desc, 'settings': {k: getattr(args, k) for k in
                  ('top_k', 'strictness', 'smooth', 'max_gap_sec')}, 'moments': rows}
        (out / 'search_results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        for r in rows[:10]:
            prob = '' if r['match_prob'] is None else f", match {r['match_prob']:.0%}"
            print(f"{r['rank']:>3}. {r['video']}  {r['start_sec']:.1f}-{r['end_sec']:.1f} s  "
                  f"score {r['score']:.3f}{prob}")
        report['results'] = str(out / 'search_results.csv')
        report['moments'] = len(rows)
    run = {'argv': list(sys.argv if argv is None else argv), 'args': vars(args), 'python': platform.python_version(),
           'seconds': round(time.time() - started, 2), 'model': info}
    (out / 'search_args.json').write_text(json.dumps(run, indent=2, default=str), encoding='utf-8')
    report['out'] = str(out)
    return report


SEARCH_FILES = ('search_results.csv', 'search_results.json')
LABEL_FILES = ('labels.csv', 'labels.json')


def clear_previous_results(out: Path, kind: str, index_dir: Path) -> int:
    """Before a run writes into ``out``: remove an earlier run of the same ``kind`` ('search' or 'labels': its files
    and, for a search, its thumbnails), and the other kind's output when it came from another index (so a reused
    folder never shows labels or moments of other videos). The other kind from the same index stays: a search and a
    labelling of one index may share a folder. Only DeepTune's own file names are touched. Returns how many files
    went."""
    def same_index(json_name: str) -> bool:
        try:
            data = json.loads((out / json_name).read_text(encoding='utf-8'))
            return Path(str(data.get('index'))).resolve() == Path(index_dir).resolve()
        except (OSError, ValueError, TypeError, AttributeError):
            return False
    mine, other = (SEARCH_FILES, LABEL_FILES) if kind == 'search' else (LABEL_FILES, SEARCH_FILES)
    remove = list(mine)
    drop_other = (out / other[1]).is_file() and not same_index(other[1])
    if drop_other:
        remove += list(other)
    gone = 0
    for name in remove:
        f = out / name
        if f.is_file():
            f.unlink()
            gone += 1
    thumbs = out / 'thumbnails'
    if thumbs.is_dir() and (kind == 'search' or drop_other):
        for f in thumbs.glob('[0-9][0-9][0-9]_*.jpg'):
            f.unlink()
            gone += 1
    return gone


def main(argv=None) -> int:
    """Entry point, also for the packaged app's --tool-worker (which exits with what this returns)."""
    run(argv)
    return 0


if __name__ == '__main__':
    sys.exit(main())
