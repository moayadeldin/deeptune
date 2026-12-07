"""Label your own videos: time ranges with class names, saved as a project file, exported for training (feature F2).

A label project is one JSON file: the videos, the class names, and segments (video, start, end, label). A segment
is *confirmed* (you marked or accepted it) or *proposed* (a model suggested it: a timeline run's segments or a
search's moments). Only confirmed segments are exported:

- a training manifest (``videos, labels, start_sec, end_sec, group``) that ``deeptune.py --df ... --raw-data``
  reads with segment-level labels: every clip cut from one video shares that video's group (by default its name;
  give videos of one recording session the same group), so a video never lands in two splits
  (handlers/video_manifest.py checks this);
- ground truth (``video-id, t-start, t-end, label, video``) for the localisation report and ``infer.py --timeline
  --ground_truth``. Video ids are file stems, as the timeline names them; the ``video`` column holds the path, so
  the timeline matches its videos by path whatever their order. Videos marked *held out* go only to the ground
  truth, never to the training list, so a timeline scored on them is scored on videos the model never saw.

Confirmed segments of one video may not overlap (a moment with two labels cannot be one training clip); proposals
may, until you accept one. A video marked *fully labelled* has every action in it marked, so its gaps are background:
the training list can include them under a background label. The training list can also cut long segments into
clips of the timeline's window length. Each export writes a record (``<list>.export.json``) of what went in.

The project records the folder it was saved in; when it is opened from another folder (the whole folder moved or
copied), paths of videos that were inside the old folder are moved along to the new one. Loading reports what does not fit (a missing video, a segment that breaks the rules) in ``load_problems``
instead of failing. Segment ends are checked against the container's length with one frame of tolerance; variable
frame rate videos are timed by the container as well, so a mark near the end may be up to a frame off.
Torch-free, so the GUI uses it directly.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Sequence

PROJECT_VERSION = 1  # later fields (fully_labelled, frame_secs, saved_in) are optional, so older readers still load it
READABLE_VERSIONS = (1,)
CONFIRMED, PROPOSED = 'confirmed', 'proposed'
MANIFEST_COLUMNS = ('videos', 'labels', 'start_sec', 'end_sec', 'group')
GROUND_TRUTH_COLUMNS = ('video-id', 't-start', 't-end', 'label', 'video')
SEGMENT_TABLE_COLUMNS = ('video-id', 't-start', 't-end', 'label', 'score')  # analysis.timeline's (torch-free copy)
EPS = 1e-6
END_TOLERANCE_SEC = 0.05  # at least; one frame when the frame rate is known
MIN_GAP_SEC = 0.5         # background gaps shorter than this are not exported


def _key(path) -> str:
    return _key_of(str(path))


@lru_cache(maxsize=65536)
def _key_of(path: str) -> str:
    return os.path.normcase(str(Path(path).expanduser().resolve()))


@dataclass
class Segment:
    video: str
    start_sec: float
    end_sec: float
    label: str
    status: str = CONFIRMED
    source: str = 'manual'
    score: Optional[float] = None

    @property
    def duration(self) -> float:
        return self.end_sec - self.start_sec

    def overlaps(self, other: 'Segment') -> bool:
        return (_key(self.video) == _key(other.video) and self.start_sec < other.end_sec - EPS
                and other.start_sec < self.end_sec - EPS)


@dataclass
class LabelProject:
    path: Optional[Path] = None
    videos: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    durations: dict = field(default_factory=dict)  # video key -> seconds, when known (checks segment ends)
    groups: dict = field(default_factory=dict)  # video key -> group set by the user (default: the video's id)
    held_out: list = field(default_factory=list)  # video keys kept for evaluation: ground truth only
    fully_labelled: list = field(default_factory=list)  # video keys whose gaps are background
    frame_secs: dict = field(default_factory=dict)  # video key -> seconds per frame, when known (end tolerance)
    load_problems: list = field(default_factory=list)  # what loading found wrong (not saved)

    # --- files
    @classmethod
    def load(cls, path) -> 'LabelProject':
        """Read a project file. Wrong structure raises ValueError; problems with single entries (a missing video, a
        segment with bad times or that overlaps another) are listed in ``load_problems`` and the entry is kept when
        it can be (so nothing the user marked is lost), dropped only when it cannot be read at all."""
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except json.JSONDecodeError as exc:
            raise ValueError(f'{path} is not a label project (not JSON: {exc})') from exc
        if not isinstance(data, dict):
            raise ValueError(f'{path} is not a label project')
        if data.get('format_version') not in READABLE_VERSIONS:
            raise ValueError(f'{path}: label project format {data.get("format_version")} is not supported')
        here = _mover(data.get('saved_in'), path.parent)
        keyed = lambda d: {_key(here(k)): v for k, v in dict(d or {}).items()}  # noqa: E731
        problems: list = []
        project = cls(path=path, videos=[here(v) for v in _list(data, 'videos')],
                      labels=[str(x) for x in _list(data, 'labels')],
                      durations=_numbers(keyed(data.get('durations')), problems, 'length'),
                      groups={k: str(v) for k, v in keyed(data.get('groups')).items()},
                      held_out=[_key(here(k)) for k in _list(data, 'held_out')],
                      fully_labelled=[_key(here(k)) for k in _list(data, 'fully_labelled')],
                      frame_secs=_numbers(keyed(data.get('frame_secs')), problems, 'frame length'))
        known = {f.name for f in fields(Segment)}
        for i, raw in enumerate(_list(data, 'segments')):
            try:
                seg = Segment(**{k: v for k, v in dict(raw).items() if k in known})
                seg.video, seg.start_sec, seg.end_sec = here(seg.video), float(seg.start_sec), float(seg.end_sec)
                seg.label = str(seg.label)
                if seg.status not in (CONFIRMED, PROPOSED):
                    raise ValueError(f'unknown status {seg.status!r}')
            except (TypeError, ValueError) as exc:
                problems.append(f'segment {i + 1} could not be read and was left out ({exc})')
                continue
            try:
                project._check(seg)
            except ValueError as exc:
                problems.append(f'{Path(seg.video).name} {seg.start_sec:.2f}-{seg.end_sec:.2f} s {seg.label!r}: {exc}')
            project.segments.append(seg)
            if seg.label not in project.labels:
                project.labels.append(seg.label)
        missing = [v for v in project.videos if not Path(v).is_file()]
        if missing:
            problems.append(f'{len(missing)} video(s) not found on disk: ' + ', '.join(Path(v).name for v in missing[:5])
                            + (' ...' if len(missing) > 5 else ''))
        project.load_problems = problems
        return project

    @classmethod
    def open_or_create(cls, path) -> 'LabelProject':
        path = Path(path)
        return cls.load(path) if path.is_file() else cls(path=path)

    def save(self, path=None) -> Path:
        path = Path(path or self.path)
        if path is None:
            raise ValueError('no project file chosen')
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {'format_version': PROJECT_VERSION, 'saved_in': str(path.parent.resolve()), 'videos': self.videos,
                'labels': self.labels, 'durations': self.durations, 'frame_secs': self.frame_secs,
                'groups': self.groups, 'held_out': self.held_out, 'fully_labelled': self.fully_labelled,
                'segments': [asdict(s) for s in self.sorted_segments()]}
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
        tmp.replace(path)
        return path

    # --- videos and labels
    def add_videos(self, paths: Iterable, duration_of=None, frame_sec_of=None) -> int:
        """Add video files (absolute paths, no duplicates). ``duration_of(path)`` records each one's length and
        ``frame_sec_of(path)`` its frame length (the tolerance for segment ends)."""
        known = {_key(v) for v in self.videos}
        added = 0
        for p in paths:
            p = Path(p).expanduser().resolve()
            if not p.is_file():
                raise ValueError(f'not a file: {p}')
            if _key(p) in known:
                continue
            self.videos.append(str(p))
            known.add(_key(p))
            for reader, store in ((duration_of, self.durations), (frame_sec_of, self.frame_secs)):
                if reader is None:
                    continue
                try:
                    d = float(reader(p))
                    if math.isfinite(d) and d > 0:
                        store[_key(p)] = d
                except Exception:  # an unreadable length only means ends are not checked
                    pass
            added += 1
        return added

    def remove_video(self, path) -> int:
        """Remove a video and its segments; returns how many segments went with it."""
        k = _key(path)
        before = len(self.segments)
        self.segments = [s for s in self.segments if _key(s.video) != k]
        self.videos = [v for v in self.videos if _key(v) != k]
        self.durations.pop(k, None)
        self.frame_secs.pop(k, None)
        self.groups.pop(k, None)
        self.held_out = [h for h in self.held_out if h != k]
        self.fully_labelled = [h for h in self.fully_labelled if h != k]
        return before - len(self.segments)

    def set_group(self, video, group: Optional[str]) -> None:
        """Videos with the same group always land in the same split (e.g. one recording session). Blank: own group."""
        group = str(group or '').strip()
        if ',' in group:
            raise ValueError('a group cannot contain a comma')
        if group:
            self.groups[_key(video)] = group
        else:
            self.groups.pop(_key(video), None)

    def set_held_out(self, video, held: bool) -> None:
        k = _key(video)
        self.held_out = [h for h in self.held_out if h != k] + ([k] if held else [])

    def is_held_out(self, video) -> bool:
        return _key(video) in self.held_out

    def set_fully_labelled(self, video, full: bool) -> None:
        """Every action in this video is marked: its gaps are background (exported when a background label is given)."""
        k = _key(video)
        self.fully_labelled = [h for h in self.fully_labelled if h != k] + ([k] if full else [])

    def is_fully_labelled(self, video) -> bool:
        return _key(video) in self.fully_labelled

    def end_tolerance(self, video) -> float:
        return max(END_TOLERANCE_SEC, self.frame_secs.get(_key(video), 0.0))

    def add_label(self, name: str) -> str:
        name = str(name).strip()
        if not name:
            raise ValueError('a label needs a name')
        if ',' in name or '\n' in name:
            raise ValueError('a label cannot contain a comma or a line break')
        if name not in self.labels:
            self.labels.append(name)
        return name

    def rename_label(self, old: str, new: str) -> int:
        new = self.add_label(new)
        changed = 0
        for s in self.segments:
            if s.label == old:
                s.label, changed = new, changed + 1
        if old != new and old in self.labels:
            self.labels.remove(old)
        return changed

    # --- segments
    def sorted_segments(self) -> list:
        order = {_key(v): i for i, v in enumerate(self.videos)}
        return sorted(self.segments, key=lambda s: (order.get(_key(s.video), len(order)), s.start_sec, s.end_sec,
                                                    s.status != CONFIRMED, s.label))

    def segments_of(self, video, status: Optional[str] = None) -> list:
        k = _key(video)
        return [s for s in self.sorted_segments() if _key(s.video) == k and (status is None or s.status == status)]

    def _check(self, seg: Segment, ignore: Optional[Segment] = None) -> None:
        if not (math.isfinite(seg.start_sec) and math.isfinite(seg.end_sec)):
            raise ValueError('start and end must be numbers')
        if seg.start_sec < 0:
            raise ValueError('a segment cannot start before 0 s')
        if seg.end_sec <= seg.start_sec + EPS:
            raise ValueError('a segment must end after it starts')
        d = self.durations.get(_key(seg.video))
        if d is not None and seg.end_sec > d + self.end_tolerance(seg.video):
            raise ValueError(f'the segment ends at {seg.end_sec:.2f} s, after the video ({d:.2f} s)')
        if seg.status == CONFIRMED:
            for other in self.segments:
                if other is not ignore and other.status == CONFIRMED and seg.overlaps(other):
                    raise ValueError(f'it overlaps the {other.label!r} segment {other.start_sec:.2f}-{other.end_sec:.2f} s; '
                                     'confirmed segments of one video cannot overlap')

    def add_segment(self, video, start_sec: float, end_sec: float, label: str, status: str = CONFIRMED,
                    source: str = 'manual', score: Optional[float] = None) -> Segment:
        if status not in (CONFIRMED, PROPOSED):
            raise ValueError(f'unknown status {status!r}')
        if _key(video) not in {_key(v) for v in self.videos}:
            self.add_videos([video], duration_of=video_duration, frame_sec_of=video_frame_sec)
        seg = Segment(str(Path(video).expanduser().resolve()), round(float(start_sec), 3), round(float(end_sec), 3),
                      self.add_label(label), status, source, None if score is None else float(score))
        self._check(seg)
        self.segments.append(seg)
        return seg

    def remove_segment(self, seg: Segment) -> None:
        self.segments = [s for s in self.segments if s is not seg]

    def update_segment(self, seg: Segment, start_sec=None, end_sec=None, label=None) -> Segment:
        new = Segment(seg.video, round(float(seg.start_sec if start_sec is None else start_sec), 3),
                      round(float(seg.end_sec if end_sec is None else end_sec), 3),
                      self.add_label(seg.label if label is None else label), seg.status, seg.source, seg.score)
        self._check(new, ignore=seg)
        seg.start_sec, seg.end_sec, seg.label = new.start_sec, new.end_sec, new.label
        return seg

    def accept(self, seg: Segment) -> Segment:
        """A proposal becomes a confirmed segment (refused if it overlaps a confirmed one)."""
        trial = Segment(seg.video, seg.start_sec, seg.end_sec, seg.label, CONFIRMED, seg.source, seg.score)
        self._check(trial, ignore=seg)
        seg.status = CONFIRMED
        return seg

    def reject_proposals(self, video=None) -> int:
        before = len(self.segments)
        self.segments = [s for s in self.segments if s.status != PROPOSED or (video is not None and _key(s.video) != _key(video))]
        return before - len(self.segments)

    # --- model proposals
    def import_timeline(self, run_dir, min_score: float = 0.0, skip_labels: Sequence[str] = ()) -> tuple[int, int]:
        """A timeline run's segments (``infer.py --timeline``: segments.csv + timeline_run.json) become proposals.
        Returns (added, skipped): rows of missing videos or that fail the checks are skipped, not fatal."""
        import pandas as pd
        run_dir = Path(run_dir)
        record = json.loads((run_dir / 'timeline_run.json').read_text(encoding='utf-8'))
        paths = {str(v['video_id']): v['video'] for v in record.get('videos', [])}
        table = pd.read_csv(run_dir / 'segments.csv', dtype={'video-id': str})
        skip, rows = set(skip_labels), []
        for vid, start, end, label, score in table[list(SEGMENT_TABLE_COLUMNS)].itertuples(index=False, name=None):
            score = float(score)
            if score < min_score or str(label) in skip:
                continue
            rows.append((paths.get(str(vid)), float(start), float(end), str(label), score))
        return self._import(rows, f'timeline:{run_dir.name}')

    def import_search(self, results_dir, label: str, top_k: Optional[int] = None) -> tuple[int, int]:
        """A search's moments (search_videos.py: search_results.json) become proposals with ``label``.
        Returns (added, skipped)."""
        data = json.loads((Path(results_dir) / 'search_results.json').read_text(encoding='utf-8'))
        rows = [(m['path'], float(m['start_sec']), float(m['end_sec']), label, m.get('score'))
                for m in data.get('moments', [])[:top_k]]
        return self._import(rows, 'search')

    def _import(self, rows, source: str) -> tuple[int, int]:
        """All or nothing: the proposals are made and checked on a copy first, so a bad row never leaves half an
        import. Ends past a video's known length are cut to it (the timeline reads lengths another way)."""
        import copy
        trial = copy.deepcopy(self)
        added = skipped = 0
        for video, start, end, label, score in rows:
            if not video or not Path(video).is_file():
                skipped += 1
                continue
            if _key(video) not in {_key(v) for v in trial.videos}:
                trial.add_videos([video], duration_of=video_duration, frame_sec_of=video_frame_sec)
            d = trial.durations.get(_key(video))
            if d is not None:
                end = min(end, d)
            if trial._has_same(video, start, end, label):
                continue
            try:
                trial.add_segment(video, start, end, label, PROPOSED, source, score)
                added += 1
            except ValueError:
                skipped += 1
        self.videos, self.labels, self.segments = trial.videos, trial.labels, trial.segments
        self.durations, self.frame_secs = trial.durations, trial.frame_secs
        return added, skipped

    def _has_same(self, video, start, end, label) -> bool:
        return any(_key(s.video) == _key(video) and abs(s.start_sec - float(start)) < 1e-3
                   and abs(s.end_sec - float(end)) < 1e-3 and s.label == label for s in self.segments)

    # --- summaries and exports
    def summary(self) -> dict:
        confirmed = [s for s in self.segments if s.status == CONFIRMED]
        per_label = {}
        for s in confirmed:
            entry = per_label.setdefault(s.label, {'segments': 0, 'seconds': 0.0, 'videos': set()})
            entry['segments'] += 1
            entry['seconds'] += s.duration
            entry['videos'].add(_key(s.video))
        return {'videos': len(self.videos), 'labelled_videos': len({_key(s.video) for s in confirmed}),
                'confirmed': len(confirmed), 'proposed': len(self.segments) - len(confirmed),
                'per_label': {k: {'segments': v['segments'], 'seconds': round(v['seconds'], 2), 'videos': len(v['videos'])}
                              for k, v in sorted(per_label.items())}}

    def training_warnings(self) -> list[str]:
        """What will make training or evaluation weak, in words (export still works)."""
        s = self.summary()
        warnings = []
        if len(s['per_label']) < 2:
            warnings.append('Training needs at least two labels with confirmed segments.')
        for label, v in s['per_label'].items():
            if v['videos'] < 3:
                warnings.append(f'{label!r} is in {v["videos"]} video(s): the split is by video, so it may be missing '
                                'from validation or test. Label it in more videos.')
        if s['proposed']:
            warnings.append(f'{s["proposed"]} proposed segment(s) are not exported until you accept them.')
        labelled = {_key(x.video) for x in self.segments if x.status == CONFIRMED}
        if not labelled & set(self.held_out):
            warnings.append('No labelled video is held out for evaluation: a timeline scored against this ground '
                            'truth is scored on the training videos, which overstates its mAP.')
        stems = [Path(v).stem.lower() for v in self.videos]
        repeated = sorted({Path(v).stem for v, s in zip(self.videos, stems) if stems.count(s) > 1})
        if repeated:
            warnings.append(f'Several videos are called {", ".join(repeated)}: their ids get a number '
                            '(ground_truth.csv also lists each path, which the timeline matches).')
        return warnings

    def video_ids(self) -> dict:
        """Id of each video as the timeline names it: its file stem, plus a number when the stem is taken."""
        from analysis.timeline import _unique_ids
        return dict(zip((_key(v) for v in self.videos), _unique_ids(self.videos)))

    def video_groups(self) -> dict:
        """Split group of each video: the one the user set, else the video's id."""
        ids = self.video_ids()
        return {k: self.groups.get(k, vid) for k, vid in ids.items()}

    def train_args(self, manifest) -> list:
        """The deeptune.py flags that train on an exported list (model flags come on top)."""
        return ['--modality', 'video', '--df', str(manifest), '--raw-data']

    def background_gaps(self, video, min_gap_sec: float = MIN_GAP_SEC) -> Optional[list]:
        """The unmarked stretches of a fully labelled video as (start, end), or None when its length is unknown.
        Pending proposals count as marked: a stretch the model proposed is not background until the user decides."""
        d = self.durations.get(_key(video))
        if d is None:
            return None
        gaps, t = [], 0.0
        for seg in self.segments_of(video):
            if seg.start_sec - t >= min_gap_sec:
                gaps.append((round(t, 3), round(seg.start_sec, 3)))
            t = max(t, seg.end_sec)
        if d - t >= min_gap_sec:
            gaps.append((round(t, 3), round(d, 3)))
        return gaps

    def export_manifest(self, out_csv, background_label: Optional[str] = None, window_sec: Optional[float] = None,
                        min_gap_sec: float = MIN_GAP_SEC) -> Path:
        """The training list (held-out videos left out). ``background_label``: the gaps of fully labelled videos
        become rows with that label. ``window_sec``: each row longer than that is cut into clips of exactly that
        length (a remainder of at least half a window becomes one more clip, aligned to the row's end; shorter rows
        stay whole). Writes ``<list>.export.json`` beside it."""
        import pandas as pd
        if window_sec is not None and not (math.isfinite(window_sec) and window_sec > 0):
            raise ValueError('the window length must be a positive number of seconds')
        if background_label is not None:
            background_label = str(background_label).strip()
            if not background_label or ',' in background_label or '\n' in background_label:
                raise ValueError('the background label needs a name without a comma or a line break')
        groups = self.video_groups()
        segments = [s for s in self.sorted_segments() if s.status == CONFIRMED and not self.is_held_out(s.video)]
        spans = [(s.video, s.label, s.start_sec, s.end_sec, s.source) for s in segments]
        background = {'label': background_label, 'rows': 0, 'seconds': 0.0, 'videos': 0, 'videos_without_length': [],
                      'pending_proposals': 0,
                      'also_an_action_label': background_label is not None and background_label in {s.label for s in segments}}
        if background_label is not None:
            for v in self.videos:
                if not self.is_fully_labelled(v) or self.is_held_out(v):
                    continue
                background['pending_proposals'] += len(self.segments_of(v, PROPOSED))
                gaps = self.background_gaps(v, min_gap_sec)
                if gaps is None:
                    background['videos_without_length'].append(Path(v).name)
                    continue
                background['videos'] += 1
                for a, b in gaps:
                    spans.append((v, background_label, a, b, 'gap'))
                    background['rows'] += 1
                    background['seconds'] += b - a
        order = {_key(v): i for i, v in enumerate(self.videos)}
        spans.sort(key=lambda r: (order.get(_key(r[0]), len(order)), r[2], r[3]))
        rows = []
        for video, label, a, b, _source in spans:
            for x, y in _cut(a, b, window_sec):
                rows.append({'videos': video, 'labels': label, 'start_sec': x, 'end_sec': y,
                             'group': groups[_key(video)]})
        if not rows:
            raise ValueError('nothing to export: confirm or mark at least one segment in a video that is not held out')
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS)).to_csv(out_csv, index=False)
        per_label: dict = {}
        for r in rows:
            e = per_label.setdefault(r['labels'], {'rows': 0, 'seconds': 0.0, 'videos': set()})
            e['rows'] += 1
            e['seconds'] += r['end_sec'] - r['start_sec']
            e['videos'].add(_key(r['videos']))
        from_model = sum(1 for s in segments if s.source != 'manual')
        record = {'project': str(self.path) if self.path else None, 'exported_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                  'training_list': str(out_csv), 'rows': len(rows), 'confirmed_segments': len(segments),
                  'segments_from_model_proposals': from_model,
                  'share_from_model_proposals': round(from_model / len(segments), 4) if segments else 0.0,
                  'held_out_videos': len(self.held_out), 'window_sec': window_sec, 'min_gap_sec': min_gap_sec,
                  'background': {**background, 'seconds': round(background['seconds'], 3)},
                  'per_label': {k: {'rows': v['rows'], 'seconds': round(v['seconds'], 3), 'videos': len(v['videos'])}
                                for k, v in sorted(per_label.items())},
                  'clips_shorter_than_window': (sum(1 for r in rows if r['end_sec'] - r['start_sec'] < window_sec - 1e-6)
                                                if window_sec else None)}
        out_csv.with_suffix('.export.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        return out_csv

    def export_ground_truth(self, out_csv) -> Path:
        import pandas as pd
        ids = self.video_ids()
        evaluation = [s for s in self.sorted_segments() if s.status == CONFIRMED]
        if any(self.is_held_out(s.video) for s in evaluation):  # held-out videos only, when there are any
            evaluation = [s for s in evaluation if self.is_held_out(s.video)]
        rows = [{'video-id': ids[_key(s.video)], 't-start': s.start_sec, 't-end': s.end_sec, 'label': s.label,
                 'video': s.video} for s in evaluation]
        if not rows:
            raise ValueError('nothing to export: confirm or mark at least one segment')
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=list(GROUND_TRUTH_COLUMNS)).to_csv(out_csv, index=False)
        return out_csv


def _cut(a: float, b: float, window: Optional[float]) -> list:
    """[a, b] as clips of exactly ``window`` seconds (see export_manifest); the whole span without a window."""
    if not window or b - a <= window + 1e-6:
        return [(round(a, 3), round(b, 3))]
    n = int((b - a + 1e-6) // window)
    clips = [(round(a + i * window, 3), round(a + (i + 1) * window, 3)) for i in range(n)]
    if (b - a) - n * window >= window / 2 - 1e-6:
        clips.append((round(b - window, 3), round(b, 3)))
    return clips


def _list(data: dict, name: str) -> list:
    value = data.get(name, [])
    if not isinstance(value, list):
        raise ValueError(f'"{name}" must be a list')
    return value


def _numbers(d: dict, problems: list, what: str) -> dict:
    out = {}
    for k, v in d.items():
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = float('nan')
        if math.isfinite(v) and v > 0:
            out[k] = v
        else:
            problems.append(f'a stored video {what} is not a positive number and was left out')
    return out


def _mover(saved_in, folder: Path):
    """Maps a stored path to where it is now: unchanged, unless the project was saved in another folder, the path
    was inside it and is no longer there, then the same place inside ``folder``."""
    folder = Path(folder).resolve()
    old = os.path.normcase(str(Path(str(saved_in)))) if saved_in else None
    moved = old is not None and old != os.path.normcase(str(folder))

    def here(path) -> str:
        text = str(path)
        if moved and not Path(text).exists():  # a file still where it was (only the project file was copied) stays
            low = os.path.normcase(text)
            if low.startswith(old.rstrip('\\/') + os.sep):
                return str(folder / text[len(old.rstrip('\\/')) + 1:])
        return text
    return here


def video_frame_sec(path) -> Optional[float]:
    """Seconds per frame from the container's frame rate (OpenCV), or None."""
    import cv2
    capture = cv2.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        capture.release()
    return 1.0 / fps if math.isfinite(fps) and fps > 0 else None


def video_duration(path) -> Optional[float]:
    """Length in seconds from the container (OpenCV, as the preview reads it), or None when it does not say."""
    import cv2
    capture = cv2.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    finally:
        capture.release()
    return count / fps if math.isfinite(fps) and fps > 0 and count > 0 else None
