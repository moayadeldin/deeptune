"""Search a video library by text or by example, and label videos zero-shot (feature F1).

An index holds, for every video, image embeddings of frames sampled at a fixed rate (SigLIP by default, see
``analysis/siglip_embedder.py``), L2-normalised so a dot product is a cosine similarity. A query (text or an example
image) is embedded with the same model and compared with every indexed frame. Frames close to the query are grouped
into moments (start, end, peak). Zero-shot labels compare each video's mean embedding with prompts made from class
names.

This module is torch-free: the embedder is injected (anything with ``image(frames)``, ``text(texts)`` and
``info()``), so the GUI can read results and tests can use fakes.

Index layout (folder):
    index.json              model, sampling, one record per video (path, fingerprint, frames, duration, file)
    embeddings/<id>.npz     ``times`` [N] float32 seconds, ``emb`` [N, D] float16, L2-normalised
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Sequence

import numpy as np

INDEX_VERSION = 1
INDEX_FILE = 'index.json'
DEFAULT_TEMPLATES = ('{}', 'a photo of {}.', 'a video frame of {}.')


# --------------------------------------------------------------------------- small helpers

def normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalise rows (a zero row stays zero)."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms > 0, norms, 1.0)


def video_id(path) -> str:
    """Stable id for a file: its stem plus a hash of its absolute path (two files with one name stay apart)."""
    p = Path(path).resolve()
    stem = re.sub(r'[^A-Za-z0-9_.-]+', '_', p.stem)[:60] or 'video'
    return f'{stem}-{hashlib.sha1(str(p).lower().encode("utf-8")).hexdigest()[:10]}'


def fingerprint(path) -> str:
    """Size and modification time: a changed file is embedded again, an unchanged one is skipped."""
    st = Path(path).stat()
    return f'{st.st_size}-{st.st_mtime_ns}'


def list_videos(inputs: Sequence, recursive: bool = False) -> list[Path]:
    """Video files from files and folders (``recursive`` walks subfolders), sorted, without duplicates."""
    from spatial.io import VIDEO_EXTENSIONS
    found: dict[str, Path] = {}
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files = p.rglob('*') if recursive else p.iterdir()
            for f in files:
                if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS:
                    found[str(f.resolve()).lower()] = f.resolve()
        elif p.is_file():
            found[str(p.resolve()).lower()] = p.resolve()
        else:
            raise ValueError(f'not a video file or folder: {item}')
    return [found[k] for k in sorted(found)]


def class_phrase(name: str) -> str:
    """'ApplyEyeMakeup' / 'apply_eye_makeup' / 'YoYo' -> 'apply eye makeup' / 'yo yo'."""
    text = re.sub(r'[_\-]+', ' ', str(name))
    text = re.sub(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])', ' ', text)
    return re.sub(r'\s+', ' ', text).strip().lower()


def median_smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Running median over ``width`` samples (odd; 1 = no smoothing); the ends use the samples that exist."""
    if width < 1 or width % 2 == 0:
        raise ValueError('smoothing width must be an odd number >= 1')
    x = np.asarray(x, dtype=np.float32)
    if width == 1 or len(x) < 2:
        return x.copy()
    h = width // 2
    return np.array([np.median(x[max(0, i - h):i + h + 1]) for i in range(len(x))], dtype=np.float32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


# --------------------------------------------------------------------------- the index

@dataclass
class VideoRecord:
    video_id: str
    path: str
    fingerprint: str
    num_samples: int
    duration_sec: float
    file: str


class SearchIndex:
    """A folder of per-video frame embeddings plus ``index.json``."""

    def __init__(self, root, meta: dict):
        self.root = Path(root)
        self.meta = meta

    # -- create / open
    @classmethod
    def create(cls, root, model_info: dict, sample_fps: float) -> 'SearchIndex':
        if not (sample_fps > 0 and math.isfinite(sample_fps)):
            raise ValueError('sample_fps must be a positive number')
        meta = {'format_version': INDEX_VERSION, 'model': dict(model_info), 'sample_fps': float(sample_fps),
                'videos': {}, 'failed': {}}
        return cls(root, meta)

    @classmethod
    def open(cls, root) -> 'SearchIndex':
        path = Path(root) / INDEX_FILE
        if not path.is_file():
            raise FileNotFoundError(f'no search index in {root} (expected {INDEX_FILE}); build one with "index" first')
        meta = json.loads(path.read_text(encoding='utf-8'))
        if meta.get('format_version') != INDEX_VERSION:
            raise ValueError(f'{path}: index format {meta.get("format_version")} is not supported (expected {INDEX_VERSION})')
        return cls(root, meta)

    @classmethod
    def open_or_create(cls, root, model_info: dict, sample_fps: float) -> 'SearchIndex':
        if (Path(root) / INDEX_FILE).is_file():
            index = cls.open(root)
            index.check_model(model_info)
            if abs(index.meta['sample_fps'] - float(sample_fps)) > 1e-9:
                raise ValueError(f'this index samples {index.meta["sample_fps"]} frames per second, not {sample_fps}; '
                                 'use the same rate or a new index folder')
            return index
        return cls.create(root, model_info, sample_fps)

    def check_model(self, model_info: dict) -> None:
        """Refuse an embedder that differs from the index's (their embeddings cannot be compared)."""
        mine = self.meta['model']
        for key in ('name', 'dim'):
            if key in mine and key in model_info and mine[key] != model_info[key]:
                raise ValueError(f'the index was built with {key}={mine[key]!r} but the model given has '
                                 f'{key}={model_info[key]!r}; embeddings from different models cannot be compared')
        if mine.get('revision') and model_info.get('revision') and mine['revision'] != model_info['revision']:
            raise ValueError(f'the index was built with model revision {mine["revision"]} but the model loaded is '
                             f'{model_info["revision"]}; rebuild the index or load that revision')

    def save(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / INDEX_FILE
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(self.meta, indent=2), encoding='utf-8')
        tmp.replace(path)
        return path

    # -- records
    @property
    def records(self) -> list[VideoRecord]:
        return [VideoRecord(vid, **rec) for vid, rec in sorted(self.meta['videos'].items())]

    def is_current(self, path) -> bool:
        rec = self.meta['videos'].get(video_id(path))
        return bool(rec) and rec['fingerprint'] == fingerprint(path) and (self.root / rec['file']).is_file()

    def add(self, path, fp: str, times: np.ndarray, emb: np.ndarray, duration_sec: float) -> VideoRecord:
        times = np.asarray(times, dtype=np.float32)
        emb = normalize(emb)
        if emb.ndim != 2 or len(emb) != len(times):
            raise ValueError(f'{path}: {len(times)} times but embeddings of shape {emb.shape}')
        dim = self.meta['model'].get('dim')
        if dim is not None and emb.shape[1] != dim:
            raise ValueError(f'{path}: embeddings have {emb.shape[1]} dimensions, the index {dim}')
        vid = video_id(path)
        rel = f'embeddings/{vid}.npz'
        (self.root / 'embeddings').mkdir(parents=True, exist_ok=True)
        np.savez(self.root / rel, times=times, emb=emb.astype(np.float16))
        rec = {'path': str(Path(path).resolve()), 'fingerprint': fp, 'num_samples': int(len(times)),
               'duration_sec': float(duration_sec), 'file': rel}
        self.meta['videos'][vid] = rec
        self.meta['failed'].pop(str(Path(path).resolve()), None)
        return VideoRecord(vid, **rec)

    def remove(self, vid: str) -> None:
        rec = self.meta['videos'].pop(vid, None)
        if rec:
            (self.root / rec['file']).unlink(missing_ok=True)

    def prune_missing(self) -> list[str]:
        """Drop videos whose file no longer exists, and failure notes of files that no longer exist; returns the
        paths of the dropped videos."""
        gone = [vid for vid, rec in self.meta['videos'].items() if not Path(rec['path']).is_file()]
        paths = [self.meta['videos'][vid]['path'] for vid in gone]
        for vid in gone:
            self.remove(vid)
        failed = self.meta.setdefault('failed', {})
        for path in [p for p in failed if not Path(p).is_file()]:
            failed.pop(path)
        return paths

    def load(self, vid: str) -> tuple[np.ndarray, np.ndarray]:
        rec = self.meta['videos'][vid]
        with np.load(self.root / rec['file']) as data:
            return data['times'].astype(np.float32), data['emb'].astype(np.float32)

    def iter_videos(self) -> Iterator[tuple[VideoRecord, np.ndarray, np.ndarray]]:
        for rec in self.records:
            times, emb = self.load(rec.video_id)
            yield rec, times, emb


# --------------------------------------------------------------------------- building

def sampled_frames(path, sample_fps: float, max_side: int = 512,
                   read_timed: Optional[Callable] = None) -> Iterator[tuple[float, np.ndarray]]:
    """``(time_s, rgb_uint8)`` for one frame every ``1 / sample_fps`` seconds (the first decoded frame at or after
    each target time, by the decoder's own clock), shrunk so its longer side is at most ``max_side``."""
    import cv2
    if read_timed is None:
        from spatial.io import iter_frames_timed as read_timed
    period = 1.0 / sample_fps
    next_t = 0.0
    for _, frame, t in read_timed(path):
        if t + 1e-6 < next_t:
            continue
        h, w = frame.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1:
            frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        yield float(t), frame
        while next_t <= t + 1e-6:
            next_t += period


def embed_video(path, embedder, sample_fps: float, batch_size: int = 16, max_side: int = 512,
                read_timed: Optional[Callable] = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Embed one video: ``(times [N], embeddings [N, D], duration_s)``."""
    if batch_size < 1:
        raise ValueError('batch_size must be >= 1')
    if read_timed is None:
        from spatial.io import iter_frames_timed as read_timed
    clock = {'first': None, 'last': None, 'frames': 0}

    def observed(p):  # every decoded frame's time, so the length is the video's, not the sampling's
        for item in read_timed(p):
            t = float(item[2])
            clock['first'] = t if clock['first'] is None else clock['first']
            clock['last'], clock['frames'] = t, clock['frames'] + 1
            yield item
    times, chunks, batch = [], [], []
    for t, frame in sampled_frames(path, sample_fps, max_side, observed):
        times.append(t)
        batch.append(frame)
        if len(batch) == batch_size:
            chunks.append(np.asarray(embedder.image(batch), dtype=np.float32))
            batch = []
    if batch:
        chunks.append(np.asarray(embedder.image(batch), dtype=np.float32))
    if not times:
        raise ValueError(f'no frames could be read from {path}')
    emb = np.concatenate(chunks, axis=0)
    return np.asarray(times, dtype=np.float32), emb, decoded_duration(clock, sample_fps)


def decoded_duration(clock: dict, sample_fps: float) -> float:
    """The last decoded frame's time plus one frame (the mean frame step of the decoded frames; one sampling period
    when only one frame was decoded)."""
    if clock['frames'] > 1 and clock['last'] > clock['first']:
        step = (clock['last'] - clock['first']) / (clock['frames'] - 1)
    else:
        step = 1.0 / sample_fps
    return float(clock['last'] + step)


def build_index(videos: Sequence, index: SearchIndex, embedder, batch_size: int = 16, max_side: int = 512,
                prune: bool = True, log: Callable[[str], None] = print,
                read_timed: Optional[Callable] = None) -> dict:
    """Embed every video that is new or changed, skip unchanged ones, record failures and go on. Saves the index
    after each video, so a stopped run keeps what it finished."""
    index.check_model(embedder.info())
    summary = {'added': 0, 'skipped': 0, 'failed': 0, 'pruned': 0}
    if prune:
        gone = index.prune_missing()
        summary['pruned'] = len(gone)
        for p in gone:
            log(f'removed from the index (file gone): {p}')
    total = len(videos)
    for i, path in enumerate(videos, 1):
        path = Path(path)
        if index.is_current(path):
            summary['skipped'] += 1
            continue
        try:
            fp = fingerprint(path)
            times, emb, duration = embed_video(path, embedder, index.meta['sample_fps'], batch_size, max_side,
                                               read_timed)
            index.add(path, fp, times, emb, duration)
            summary['added'] += 1
            log(f'[{i}/{total}] {path.name}: {len(times)} frames')
        except Exception as exc:  # one bad file must not stop a library
            index.meta['failed'][str(path.resolve())] = f'{type(exc).__name__}: {exc}'
            summary['failed'] += 1
            log(f'[{i}/{total}] {path.name}: FAILED ({type(exc).__name__}: {exc})')
        index.save()
    index.save()
    return summary


# --------------------------------------------------------------------------- searching

@dataclass
class Moment:
    video_id: str
    path: str
    start_sec: float
    end_sec: float
    peak_sec: float
    score: float           # peak cosine similarity to the query (smoothed)
    match_prob: Optional[float]  # SigLIP's sigmoid match probability at the peak (text queries only)

    def as_row(self, rank: int) -> dict:
        return {'rank': rank, 'video': Path(self.path).name, 'start_sec': round(self.start_sec, 2),
                'end_sec': round(self.end_sec, 2), 'peak_sec': round(self.peak_sec, 2), 'score': round(self.score, 4),
                'match_prob': None if self.match_prob is None else round(self.match_prob, 4), 'path': self.path,
                'video_id': self.video_id}


def runs_above(mask: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    """Index ranges ``[a, b]`` (inclusive) where ``mask`` is True, joining runs separated by at most ``max_gap``
    False samples."""
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            runs.append([start, i - 1])
            start = None
    if start is not None:
        runs.append([start, len(mask) - 1])
    merged: list[list[int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= max_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a, b) for a, b in merged]


def search(index: SearchIndex, query: np.ndarray, top_k: int = 20, strictness: float = 0.5, smooth: int = 3,
           max_gap_sec: float = 1.0, logit_scale: Optional[float] = None,
           logit_bias: Optional[float] = None) -> list[Moment]:
    """Moments that match ``query`` (one embedding), best first.

    The cut is relative to this query over the whole index: a sample is a hit when its smoothed similarity is at
    least ``median + strictness * (best - median)`` (median and best over every indexed sample). So ``strictness``
    0 keeps everything above the typical frame and 1 only the single best; it does not say the match is good in
    absolute terms. For text, ``match_prob`` (SigLIP's sigmoid on the smoothed peak similarity) approximately does;
    it is not a calibrated probability. Adding unrelated videos moves the median, so it can change the moments
    listed for one video. Hits closer than ``max_gap_sec`` join.
    """
    if not 0.0 <= strictness <= 1.0:
        raise ValueError('strictness must be between 0 and 1')
    if top_k < 1:
        raise ValueError('top_k must be >= 1')
    q = normalize(np.asarray(query, dtype=np.float32).reshape(1, -1))[0]
    period = 1.0 / index.meta['sample_fps']
    per_video = []
    for rec, times, emb in index.iter_videos():
        if emb.shape[1] != q.shape[0]:
            raise ValueError(f'query has {q.shape[0]} dimensions, the index {emb.shape[1]}')
        per_video.append((rec, times, median_smooth(emb @ q, smooth)))
    if not per_video:
        return []
    every = np.concatenate([s for _, _, s in per_video])
    median, best = float(np.median(every)), float(every.max())
    cut = median + strictness * (best - median)
    moments = []
    for rec, times, s in per_video:
        gap = max(0, int(round(max_gap_sec / period)))
        for a, b in runs_above(s >= cut - 1e-7, gap):
            peak = a + int(np.argmax(s[a:b + 1]))
            prob = None
            if logit_scale is not None:
                prob = float(sigmoid(logit_scale * s[peak] + (logit_bias or 0.0)))
            end = min(float(times[b]) + period, rec.duration_sec) if rec.duration_sec > 0 else float(times[b]) + period
            moments.append(Moment(rec.video_id, rec.path, float(times[a]), max(end, float(times[a])),
                                  float(times[peak]), float(s[peak]), prob))
    moments.sort(key=lambda m: (-m.score, m.path, m.start_sec))
    return moments[:top_k]


def text_query_embedding(embedder, text: str, templates: Sequence[str] = ('{}',)) -> np.ndarray:
    """Mean of the normalised embeddings of ``text`` in each template, normalised again."""
    if not str(text).strip():
        raise ValueError('the text query is empty')
    prompts = [t.format(text.strip()) for t in templates]
    return normalize(normalize(np.asarray(embedder.text(prompts), dtype=np.float32)).mean(0, keepdims=True))[0]


def zero_shot_labels(index: SearchIndex, embedder, classes: Sequence[str],
                     templates: Sequence[str] = DEFAULT_TEMPLATES, top: int = 3) -> list[dict]:
    """Rank ``classes`` for every indexed video: the video's mean frame embedding against the mean prompt embedding
    of each class (prompts from :func:`class_phrase` and ``templates``). ``share`` is a softmax over the classes
    given (it only compares them with each other); ``match_prob`` is SigLIP's sigmoid for the best class on the
    renormalised mean embedding, which raises the cosine, so it is approximate."""
    classes = [c for c in classes if str(c).strip()]
    if len(classes) < 2:
        raise ValueError('give at least two classes')
    if len(set(classes)) != len(classes):
        raise ValueError('class names must be unique')
    info = embedder.info()
    scale, bias = info.get('logit_scale', 1.0), info.get('logit_bias', 0.0)
    class_emb = np.stack([text_query_embedding(embedder, class_phrase(c), templates) for c in classes])
    rows = []
    for rec, _, emb in index.iter_videos():
        v = normalize(emb.mean(0, keepdims=True))[0]
        sims = class_emb @ v
        z = scale * sims
        share = np.exp(z - z.max())
        share /= share.sum()
        order = np.argsort(-sims, kind='stable')[:top]
        row = {'video': Path(rec.path).name, 'path': rec.path, 'video_id': rec.video_id}
        for k, j in enumerate(order, 1):
            row[f'label_{k}'] = classes[j]
            row[f'share_{k}'] = round(float(share[j]), 4)
        row['match_prob'] = round(float(sigmoid(scale * sims[order[0]] + bias)), 4)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- outputs

def write_csv(path, rows: Sequence[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields or ['rank'])
        w.writeheader()
        w.writerows(rows)
    return path


def save_thumbnail(video_path, time_s: float, out_path, max_side: int = 320) -> Optional[Path]:
    """The frame at ``time_s`` as a JPEG (None when the video cannot be read there)."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(time_s)) * 1000.0)
        ok, bgr = cap.read()
        if not ok:
            return None
        h, w = bgr.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        if scale < 1:
            bgr = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return out_path if cv2.imwrite(str(out_path), bgr) else None
    finally:
        cap.release()


def read_classes(classes: Optional[str] = None, classes_file=None) -> list[str]:
    """Class names from a comma-separated string or a file (one per line; a CSV's first column)."""
    if bool(classes) == bool(classes_file):
        raise ValueError('give either --classes or --classes_file')
    if classes:
        names = [c.strip() for c in classes.split(',')]
    else:
        lines = Path(classes_file).read_text(encoding='utf-8').splitlines()
        names = [ln.split(',')[0].strip() for ln in lines]
    return [n for n in names if n]
