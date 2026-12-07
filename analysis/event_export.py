"""Batch export of events (feature F4): one table of what happens when across many videos, summaries per label and
per video, and one MP4 per event.

Events come from:
- a timeline run (``infer.py --timeline`` on a folder: ``segments.csv`` + ``timeline_run.json``): model output;
- a search result (``search_videos.py``: ``search_results.json``): model output, labelled with the query;
- a label project (the app's Label Videos page, ``analysis/labelling.py``): confirmed segments only, made by a person.

Clips are cut with PyAV: seconds become frames through the stream's presentation timestamps (the same mapping the
timeline's windows use, ``datasets.video_io.VideoReader.time_to_index``), the frames are decoded exactly, and each one
is written again (MPEG-4 Part 2, no sound) with its own timestamp, so variable-frame-rate videos are cut and played
right. Torch-free, so the GUI can read the results.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import pandas as pd

EVENT_COLUMNS = ('event', 'label', 'video', 'video_id', 'start_sec', 'end_sec', 'duration_sec', 'score', 'source',
                 'clip', 'clip_start_sec', 'clip_end_sec', 'clip_frames')
SOURCE_KINDS = ('timeline', 'search', 'labels')
OUTPUT_NAMES = ('events.csv', 'summary_by_label.csv', 'summary_by_video.csv', 'export.json', 'clips')
CLIP_CODEC = 'mpeg4'
CLIP_CHUNK_FRAMES = 32  # frames decoded at once while cutting: a long 1080p event never sits in memory whole
_WINDOWS_RESERVED = {'con', 'prn', 'aux', 'nul', *(f'com{i}' for i in range(1, 10)), *(f'lpt{i}' for i in range(1, 10))}


@dataclass
class Events:
    table: pd.DataFrame
    kind: str  # one of SOURCE_KINDS
    note: str  # what the events are, in words
    durations: dict  # video path -> seconds, when known
    videos: dict = field(default_factory=dict)  # every video the source covers: path -> video id
    labelled: Optional[set] = None  # label projects: the videos with at least one confirmed segment


def detect_source(path) -> str:
    path = Path(path)
    if path.is_dir() and (path / 'timeline_run.json').is_file() and (path / 'segments.csv').is_file():
        return 'timeline'
    if path.is_dir() and (path / 'search_results.json').is_file():
        return 'search'
    if path.is_file() and path.suffix.lower() == '.json':
        try:
            if 'segments' in json.loads(path.read_text(encoding='utf-8')):
                return 'labels'
        except (OSError, ValueError):
            pass
    raise ValueError(f'{path} is not a timeline run (segments.csv + timeline_run.json), a search result '
                     '(search_results.json) or a label project (.json)')


def load_events(source) -> Events:
    kind = detect_source(source)
    source = Path(source)
    rows, durations, videos, labelled = [], {}, {}, None
    if kind == 'timeline':
        record = json.loads((source / 'timeline_run.json').read_text(encoding='utf-8'))
        paths = {str(v['video_id']): v['video'] for v in record.get('videos', [])}
        videos = {v['video']: str(v['video_id']) for v in record.get('videos', [])}
        durations = {v['video']: v.get('duration_sec') for v in record.get('videos', [])}
        table = pd.read_csv(source / 'segments.csv', dtype={'video-id': str})  # 0001.mp4 keeps its id
        for vid, start, end, label, score in table[['video-id', 't-start', 't-end', 'label', 'score']].itertuples(
                index=False, name=None):
            rows.append({'label': str(label), 'video': paths.get(str(vid), ''), 'video_id': str(vid),
                         'start_sec': float(start), 'end_sec': float(end), 'score': float(score)})
        note = 'model output: segments of a timeline run'
    elif kind == 'search':
        data = json.loads((source / 'search_results.json').read_text(encoding='utf-8'))
        query = data.get('query', {})
        label = str(query.get('text') or query.get('type') or 'match')
        for m in data.get('moments', []):
            rows.append({'label': label, 'video': m['path'], 'video_id': str(m.get('video_id') or Path(m['path']).stem),
                         'start_sec': float(m['start_sec']), 'end_sec': float(m['end_sec']), 'score': m.get('score')})
        note = 'model output: the top moments of a search (not every moment that matches)'
    else:
        from analysis.labelling import CONFIRMED, LabelProject, _key
        project = LabelProject.load(source)
        ids = project.video_ids()
        for s in project.sorted_segments():
            if s.status == CONFIRMED:
                rows.append({'label': s.label, 'video': s.video, 'video_id': ids[_key(s.video)], 'start_sec': s.start_sec,
                             'end_sec': s.end_sec, 'score': None})
        durations = {v: project.durations.get(_key(v)) for v in project.videos}
        videos = {v: ids[_key(v)] for v in project.videos}
        labelled = {r['video'] for r in rows}
        note = 'your labels: confirmed segments of a label project'
    table = pd.DataFrame(rows, columns=['label', 'video', 'video_id', 'start_sec', 'end_sec', 'score'])
    table['duration_sec'] = (table['end_sec'] - table['start_sec']).round(3)
    table['source'] = kind
    return Events(table, kind, note, {k: v for k, v in durations.items() if v}, videos, labelled)


def filter_events(events: Events, labels: Sequence[str] = (), skip_labels: Sequence[str] = (),
                  min_score: Optional[float] = None, min_duration_sec: float = 0.0) -> Events:
    t = events.table
    if labels:
        t = t[t['label'].isin(set(labels))]
    if skip_labels:
        t = t[~t['label'].isin(set(skip_labels))]
    if min_score is not None:
        t = t[pd.to_numeric(t['score'], errors='coerce').fillna(-math.inf) >= min_score]
    if min_duration_sec > 0:
        t = t[t['duration_sec'] >= min_duration_sec - 1e-9]
    t = t.sort_values(['video', 'start_sec', 'end_sec', 'label'], kind='stable').reset_index(drop=True)
    t.insert(0, 'event', range(1, len(t) + 1))
    return Events(t, events.kind, events.note, events.durations, events.videos, events.labelled)


def summary_by_label(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame(columns=['label', 'events', 'total_sec', 'mean_sec', 'videos', 'mean_score'])
    g = table.groupby('label', sort=True)
    out = pd.DataFrame({'events': g.size(), 'total_sec': g['duration_sec'].sum().round(2),
                        'mean_sec': g['duration_sec'].mean().round(2), 'videos': g['video'].nunique(),
                        'mean_score': pd.to_numeric(table['score'], errors='coerce').groupby(table['label']).mean().round(4)})
    return out.reset_index().sort_values('total_sec', ascending=False, kind='stable').reset_index(drop=True)


def summary_by_video(table: pd.DataFrame, durations: dict, videos: Optional[dict] = None,
                     labelled: Optional[set] = None) -> pd.DataFrame:
    """Seconds of each label per video, and the share of the video they cover (when its length is known).

    Every video of ``videos`` gets a row, also those with no exported events (zeros), so averages over the rows are
    averages over the videos analysed. Timeline segments and confirmed labels do not overlap, so a video's shares add
    up to at most 1. For a label project, ``labelled`` says which videos have any confirmed segment: zeros of an
    unlabelled video mean "not labelled yet", not "nothing happens"."""
    keys = list(table[['video', 'video_id']].drop_duplicates().itertuples(index=False, name=None))
    seen = {v for v, _ in keys}
    keys += [(v, vid) for v, vid in (videos or {}).items() if v not in seen]
    if not keys:
        return pd.DataFrame(columns=['video', 'video_id', 'duration_sec', 'events'])
    out = pd.DataFrame(keys, columns=['video', 'video_id']).sort_values('video', kind='stable').reset_index(drop=True)
    counts = table.groupby('video').size()
    out['duration_sec'] = [durations.get(v) for v in out['video']]
    out['events'] = [int(counts.get(v, 0)) for v in out['video']]
    if labelled is not None:
        out['labelled'] = [v in labelled for v in out['video']]
    if not table.empty:
        pivot = table.pivot_table(index='video', columns='label', values='duration_sec', aggfunc='sum', fill_value=0.0)
        for label in pivot.columns:
            out[f'sec_{label}'] = [round(float(pivot[label].get(v, 0.0)), 2) for v in out['video']]
        for label in pivot.columns:
            out[f'share_{label}'] = (out[f'sec_{label}'] / pd.to_numeric(out['duration_sec'], errors='coerce')).round(4)
    return out


def safe_name(text: str, limit: int = 40) -> str:
    """A file or folder name: Unicode letters and digits kept, anything else '_', never '.', '..' or a Windows device
    name (CON, NUL, ...)."""
    text = unicodedata.normalize('NFC', str(text))
    name = re.sub(r'[^\w.-]+', '_', text, flags=re.UNICODE).strip('._ ')[:limit].rstrip('._ ')
    if not name:
        return 'event'
    if name.split('.')[0].lower() in _WINDOWS_RESERVED:
        name = f'_{name}'
    return name


def label_folders(labels: Sequence[str]) -> dict:
    """One distinct folder per label (labels that would share a name get _2, _3, ...; case-insensitive, for Windows)."""
    folders, taken = {}, set()
    for label in sorted({str(x) for x in labels}):
        base = safe_name(label)
        name, n = base, 1
        while name.lower() in taken:
            n += 1
            name = f'{base}_{n}'
        taken.add(name.lower())
        folders[label] = name
    return folders


def cut_clip(video, start_sec: float, end_sec: float, out_path, pad_sec: float = 0.0, max_side: int = 0) -> dict:
    """Write the frames shown in [start - pad, end + pad) of ``video`` to ``out_path`` (MP4, MPEG-4 Part 2, no sound).

    Seconds become frames by presentation time (``VideoReader.time_to_index`` / ``time_to_end_index``), frames are
    decoded exactly (``get_frames``, a chunk at a time) and written with their own timestamps, so a variable-frame-
    rate video keeps its timing. Returns the frame count and the clip's actual start and end time."""
    from fractions import Fraction

    import av
    import cv2
    import numpy as np

    from datasets.video_io import VideoReader
    out_path = Path(out_path)
    with VideoReader(str(video), backend='pyav') as reader:
        meta = reader.metadata()
        times = reader.frame_times()
        count = len(times) if times is not None and len(times) else int(meta.frame_count or 0)
        fps = float(meta.fps or 0.0)
        if count <= 0 or not (math.isfinite(fps) and fps > 0):
            raise ValueError(f'{video} does not say its frames or frame rate')
        length = float(meta.duration) if meta.duration else count / fps
        a = max(0.0, start_sec - pad_sec)
        if a >= length:
            raise ValueError(f'the event starts at {start_sec:.2f} s, after the video ends ({length:.2f} s)')
        first, last = reader.time_to_index(a), reader.time_to_end_index(end_sec + pad_sec)
        if last <= first:
            raise ValueError(f'nothing to cut between {start_sec:.2f} and {end_sec:.2f} s')

        def time_of(i: int) -> float:
            if times is not None and i < len(times):
                return float(times[i])
            return length if i >= count else i / fps
        t0 = time_of(first)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        container, stream, written, previous_pts = None, None, 0, -1
        try:
            for chunk_start in range(first, last, CLIP_CHUNK_FRAMES):
                indices = list(range(chunk_start, min(chunk_start + CLIP_CHUNK_FRAMES, last)))
                for i, frame in zip(indices, reader.get_frames(indices)):
                    if max_side and max(frame.shape[:2]) > max_side:
                        scale = max_side / max(frame.shape[:2])
                        frame = cv2.resize(frame, (max(2, round(frame.shape[1] * scale)),
                                                   max(2, round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
                    frame = np.ascontiguousarray(frame[:frame.shape[0] // 2 * 2, :frame.shape[1] // 2 * 2])  # yuv420p
                    if container is None:
                        container = av.open(str(out_path), 'w')
                        stream = container.add_stream(CLIP_CODEC, rate=Fraction(fps).limit_denominator(1001))
                        stream.width, stream.height, stream.pix_fmt = frame.shape[1], frame.shape[0], 'yuv420p'
                        stream.bit_rate = int(max(1_000_000, frame.shape[0] * frame.shape[1] * fps * 0.25))
                        stream.codec_context.time_base = Fraction(1, 1000)
                        stream.time_base = Fraction(1, 1000)
                    picture = av.VideoFrame.from_ndarray(frame, format='rgb24')
                    previous_pts = max(previous_pts + 1, int(round((time_of(i) - t0) * 1000)))
                    picture.pts, picture.time_base = previous_pts, Fraction(1, 1000)
                    for packet in stream.encode(picture):
                        container.mux(packet)
                    written += 1
            if stream is not None:
                for packet in stream.encode():
                    container.mux(packet)
        except BaseException:
            if container is not None:
                container.close()
                container = None
            out_path.unlink(missing_ok=True)
            raise
        finally:
            if container is not None:
                container.close()
    if written == 0:
        raise ValueError(f'no frames could be read from {start_sec:.2f} s')
    return {'frames': written, 'clip_start_sec': round(t0, 3), 'clip_end_sec': round(time_of(last), 3)}


def used_outputs(out_dir) -> list:
    """What an earlier export left in ``out_dir`` (a new export there would mix with it)."""
    out_dir = Path(out_dir)
    return [name for name in OUTPUT_NAMES if (out_dir / name).exists()]


def _write_tables(out_dir: Path, table: pd.DataFrame, events: Events, record: dict) -> None:
    table = table[list(EVENT_COLUMNS)]
    table.to_csv(out_dir / 'events.csv', index=False)
    summary_by_label(table).to_csv(out_dir / 'summary_by_label.csv', index=False)
    summary_by_video(table, events.durations, events.videos, events.labelled).to_csv(
        out_dir / 'summary_by_video.csv', index=False)
    (out_dir / 'export.json').write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')


def export_events(source, out_dir, labels: Sequence[str] = (), skip_labels: Sequence[str] = (),
                  min_score: Optional[float] = None, min_duration_sec: float = 0.0, clips: bool = False,
                  pad_sec: float = 0.0, max_clips: int = 200, max_side: int = 0, overwrite: bool = False,
                  log: Callable[[str], None] = print) -> dict:
    """Write ``events.csv``, ``summary_by_label.csv``, ``summary_by_video.csv``, ``export.json`` and, with
    ``clips``, ``clips/<label>/<event>_<video>_<start>-<end>.mp4`` for the first ``max_clips`` events.

    A folder an earlier export used is refused unless ``overwrite``: event numbers change with the filters, so old
    clips would point at the wrong events. With ``overwrite`` the earlier export's files and ``clips/`` are removed
    first. The tables are written before any clip is cut (and again after), so a stopped export still has them."""
    out_dir = Path(out_dir)
    used = used_outputs(out_dir)
    if used and not overwrite:
        raise FileExistsError(f'{out_dir} already holds an export ({", ".join(used)}); choose another folder or '
                              'overwrite it')
    loaded = load_events(source)
    warnings = []
    known = set(loaded.table['label'])
    for name, chosen in (('--labels', labels), ('--skip_labels', skip_labels)):
        missing = sorted(set(chosen or ()) - known)
        if missing:
            warnings.append(f'{name}: {", ".join(missing)} not in this source (its labels: '
                            f'{", ".join(sorted(known)) or "none"})')
    events = filter_events(loaded, labels, skip_labels, min_score, min_duration_sec)
    if events.table.empty:
        warnings.append(f'no events are left after the filters (the source has {len(loaded.table)})')
    for w in warnings:
        log(f'WARNING: {w}')
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in used:
        target = out_dir / name
        shutil.rmtree(target) if target.is_dir() else target.unlink()
    table = events.table.copy()
    for column in ('clip', 'clip_start_sec', 'clip_end_sec', 'clip_frames'):
        table[column] = '' if column == 'clip' else None
    folders = label_folders(table['label']) if clips else {}
    record = {'kind': 'model_output' if events.kind != 'labels' else 'labels', 'what': events.note,
              'source': str(source), 'source_kind': events.kind,
              'filters': {'labels': list(labels), 'skip_labels': list(skip_labels), 'min_score': min_score,
                          'min_duration_sec': min_duration_sec},
              'events': int(len(table)), 'videos': int(table['video'].nunique()),
              'videos_analysed': len(events.videos) if events.videos else None, 'warnings': warnings, 'clips': {}}
    if events.kind == 'search':
        record['note'] = 'A search keeps its top moments only: totals per label are not how much of the folder shows it.'
    _write_tables(out_dir, table, events, record)
    if clips:
        made, failed, skipped = 0, [], max(0, len(table) - max_clips)
        for i, row in table.head(max_clips).iterrows():
            name = (f"{int(row['event']):04d}_{safe_name(Path(row['video']).stem)}_"
                    f"{row['start_sec']:.2f}-{row['end_sec']:.2f}.mp4")
            path = out_dir / 'clips' / folders[str(row['label'])] / name
            try:
                if not Path(row['video']).is_file():
                    raise FileNotFoundError(f"video not found: {row['video']}")
                info = cut_clip(row['video'], row['start_sec'], row['end_sec'], path, pad_sec, max_side)
                table.at[i, 'clip'] = str(path.relative_to(out_dir)).replace('\\', '/')
                table.at[i, 'clip_start_sec'] = info['clip_start_sec']
                table.at[i, 'clip_end_sec'] = info['clip_end_sec']
                table.at[i, 'clip_frames'] = info['frames']
                made += 1
            except Exception as exc:  # noqa: BLE001 - one bad video must not stop the others; each reason is listed
                failed.append({'event': int(row['event']), 'error': f'{type(exc).__name__}: {exc}'})
            if (made + len(failed)) % 25 == 0:
                log(f'{made + len(failed)}/{min(len(table), max_clips)} clips')
        record['clips'] = {'made': made, 'failed': failed, 'not_made_over_max_clips': skipped, 'pad_sec': pad_sec,
                           'max_side': max_side, 'codec': f'{CLIP_CODEC} (MPEG-4 Part 2, PyAV), no sound',
                           'label_folders': folders}
        _write_tables(out_dir, table, events, record)
    return record
