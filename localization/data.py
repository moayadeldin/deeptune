"""Snippet-feature videos for weakly-supervised localisation (Phase 4 B1). Torch-free.

Two sources give the same :class:`SnippetVideo` records (features ``[N, D_rgb + D_motion]``, a video-level multi-hot
label, a clock from snippet index to seconds, and ground-truth segments for evaluation only):

- :func:`load_cache_videos`: the Phase 1 feature cache (``extract_features.py --streams rgb motion``) plus a manifest
  with ``videos`` or ``video_id``, ``labels`` (class names joined by ``;``, empty for a video with no action) and
  ``split`` (``train``, ``val``, ``test``). Times come from each video's sidecar (fps, stride, start frame), never from
  constants.
- :func:`load_co2net_videos`: the THUMOS'14 CO2-Net I3D release used by CtxPL (``<name>-I3D-JOINTFeatures.npy`` and
  ``<name>-Annotations/``), 1024 RGB + 1024 flow per snippet. Its clock (25 fps, 16-frame snippets in the public code's
  ``25 / 16``) is passed in, so another release can say otherwise.

Training batches follow CtxPL's ``SampleDataset.load_data`` (re-implemented from ``wsad_dataset.py``, Hussain &
Gondra, CRV 2026, MIT): ``num_similar`` pairs of two videos sharing a randomly drawn class, then random videos up to the
batch size; each video's snippets are resampled to ``max_seqlen`` with random perturbation (:func:`random_perturb`).
:class:`PairBatchSampler` returns the pairs it made, which the co-activity loss uses.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

TRAIN, VAL, TEST = 'train', 'val', 'test'
SPLIT_NAMES = {'train': TRAIN, 'training': TRAIN, 'val': VAL, 'valid': VAL, 'validation': VAL, 'test': TEST}


@dataclass(frozen=True)
class SnippetClock:
    """Snippet index -> seconds of the source video. Snippet ``k`` starts at frame ``start_frame + k * stride``; a
    proposal ``[a, b)`` in snippets spans ``[t(a), t(b)]`` with ``t(k) = (start_frame + k * stride) / fps``, the end
    clipped to the video's end. With ``snippet_start_sec`` (variable frame rate) the recorded times are used."""
    fps: float
    stride: int
    snippet_frames: int
    num_snippets: int
    start_frame: int = 0
    duration_sec: Optional[float] = None
    snippet_start_sec: Optional[tuple] = None

    def __post_init__(self):
        if not (self.fps > 0 and self.stride >= 1 and self.snippet_frames >= 1):
            raise ValueError(f'A snippet clock needs fps > 0, stride >= 1 and snippet_frames >= 1: {self}')

    @property
    def end_sec(self) -> float:
        if self.duration_sec is not None:
            return self.start_frame / self.fps + float(self.duration_sec)
        return (self.start_frame + (self.num_snippets - 1) * self.stride + self.snippet_frames) / self.fps

    def seconds(self, index) -> np.ndarray:
        index = np.asarray(index, dtype=np.float64)
        if self.snippet_start_sec:
            starts = np.asarray(self.snippet_start_sec, dtype=np.float64)
            grid = np.append(starts, self.end_sec)
            times = np.interp(index, np.arange(len(grid)), grid)
        else:
            times = (self.start_frame + index * self.stride) / self.fps
        return np.clip(times, 0.0, self.end_sec)

    def snippet_interval(self, k: int) -> tuple[float, float]:
        """The stretch snippet ``k`` stands for on the timeline: ``[t(k), t(k + 1)]`` (its stride step)."""
        a, b = self.seconds([k, k + 1])
        return float(a), float(b)

    @classmethod
    def from_sidecar(cls, sidecar: dict) -> 'SnippetClock':
        missing = [key for key in ('fps', 'stride', 'snippet_frames', 'num_snippets') if not sidecar.get(key)]
        if missing:
            raise ValueError(f"Feature sidecar of {sidecar.get('video_id')!r} lacks {missing}: extract the features again.")
        starts = sidecar.get('snippet_start_sec')
        return cls(float(sidecar['fps']), int(sidecar['stride']), int(sidecar['snippet_frames']), int(sidecar['num_snippets']),
                   int(sidecar.get('start_frame') or 0), sidecar.get('duration_sec'), tuple(starts) if starts else None)

    def to_dict(self) -> dict:
        return {'fps': self.fps, 'stride': self.stride, 'snippet_frames': self.snippet_frames, 'num_snippets': self.num_snippets,
                'start_frame': self.start_frame, 'duration_sec': self.duration_sec}


@dataclass
class SnippetVideo:
    video_id: str
    features: np.ndarray  # [N, D] (float16 memmap from the cache, or float32)
    labels: np.ndarray  # multi-hot [C]
    clock: SnippetClock
    split: str = TRAIN
    group: Optional[str] = None
    segments: list = field(default_factory=list)  # [(start_sec, end_sec, class index)], evaluation only

    @property
    def num_snippets(self) -> int:
        return int(self.features.shape[0])


@dataclass
class LocalizationData:
    videos: list
    classes: list
    d_rgb: int
    d_motion: int
    source: dict  # what the features are and how they were made (recorded with the run)
    ambiguous: dict = field(default_factory=dict)  # video id -> [(start_sec, end_sec)]: proposals overlapping them are dropped

    def split(self, name: str) -> list:
        return [v for v in self.videos if v.split == name]


def parse_label_names(value) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    return [part.strip() for part in str(value).split(';') if part.strip()]


def _segments_by_video(ground_truth, classes) -> dict:
    if ground_truth is None:
        return {}
    table = ground_truth if isinstance(ground_truth, pd.DataFrame) else pd.read_csv(ground_truth)
    missing = [c for c in ('video-id', 't-start', 't-end', 'label') if c not in table.columns]
    if missing:
        raise ValueError(f'The ground-truth table lacks the columns {missing} (expected video-id, t-start, t-end, label).')
    index = {name: i for i, name in enumerate(classes)}
    unknown = sorted(set(map(str, table['label'])) - set(index))
    if unknown:
        raise ValueError(f'Ground-truth labels {unknown} are not classes of the manifest ({classes}).')
    out: dict = {}
    for row in table.itertuples(index=False):
        out.setdefault(str(row[table.columns.get_loc('video-id')]), []).append(
            (float(row[table.columns.get_loc('t-start')]), float(row[table.columns.get_loc('t-end')]), index[str(row[table.columns.get_loc('label')])]))
    return out


def load_cache_videos(features_dir, manifest, ground_truth=None, classes: Optional[Sequence[str]] = None,
                      d_rgb: Optional[int] = None, d_motion: Optional[int] = None, require_split: bool = True) -> LocalizationData:
    """Videos of `manifest` (CSV/XLSX/parquet or DataFrame) with their cached rgb + motion features."""
    from datasets.feature_dataset import open_feature_source, row_video_id
    from datasets.snippet_features import FeatureStore
    store = FeatureStore(features_dir)
    info = store.info()
    streams = store.streams()
    if streams != ['rgb', 'motion']:
        raise ValueError(f'{features_dir} holds the streams {streams}; CtxPL needs both rgb and motion '
                         '(extract_features.py --streams rgb motion).')
    split_dims = {name: tuple(info['split'][name]) for name in streams}
    found_rgb, found_motion = split_dims['rgb'][1] - split_dims['rgb'][0], split_dims['motion'][1] - split_dims['motion'][0]
    for name, given, found in (('d_rgb', d_rgb, found_rgb), ('d_motion', d_motion, found_motion)):
        if given is not None and given != found:
            raise ValueError(f'--{name} {given} does not match the features ({found}).')
    dataset, columns = open_feature_source(manifest, features_only=True)
    label_column = columns['labels'] if 'labels' in columns.columns else None
    if label_column is None:
        raise ValueError("The manifest needs a 'labels' column: the video's class names joined by ';' (empty: no action).")
    names = [parse_label_names(v) for v in label_column]
    classes = list(classes) if classes is not None else sorted({n for row in names for n in row})
    if not classes:
        raise ValueError('No class names in the labels column.')
    unknown = sorted({n for row in names for n in row} - set(classes))
    if unknown:
        raise ValueError(f'Labels {unknown} are not among the classes {classes}.')
    if 'split' in columns.columns:
        splits = [SPLIT_NAMES.get(str(s).strip().lower()) for s in columns['split']]
        if any(s is None for s in splits):
            raise ValueError(f"Unknown split names in {sorted(set(map(str, columns['split'])))}; use train, val and test.")
    elif require_split:
        raise ValueError("The manifest needs a 'split' column (train, val, test): videos are split before training.")
    else:
        splits = [TEST] * len(columns)
    segments = _segments_by_video(ground_truth, classes)
    groups = columns['group'].astype(str).tolist() if 'group' in columns.columns else [None] * len(columns)
    videos = []
    for i in range(len(columns)):
        vid = row_video_id(dataset, columns, i)
        loaded = store.load(vid, streams=streams)
        side = loaded.meta['rgb']
        features = loaded.features
        if features.ndim != 2:
            raise ValueError(f'{vid}: CtxPL needs one vector per snippet; these features have a token grid {features.shape}.')
        multi_hot = np.zeros(len(classes), dtype=np.float32)
        for name in names[i]:
            multi_hot[classes.index(name)] = 1
        manifest_id = str(columns['video_id'].iloc[i]) if 'video_id' in columns.columns else vid
        videos.append(SnippetVideo(vid, features, multi_hot, SnippetClock.from_sidecar(side), splits[i], groups[i],
                                   segments.get(manifest_id, segments.get(vid, []))))
    store.check_motion_is_current(streams)
    extraction = {}
    try:
        extraction = json.loads((Path(features_dir) / 'cli_arguments.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        pass
    source = {'format': 'cache', 'features': str(Path(features_dir).resolve()), 'streams': {name: info['streams'][name]['config']
                                                                                             for name in streams},
              'extraction_arguments': extraction}
    return LocalizationData(videos, classes, found_rgb, found_motion, source)


def load_co2net_videos(features_npy, annotations_dir, d_rgb: int = 1024, d_motion: int = 1024, fps: float = 25.0,
                       stride: int = 16, snippet_frames: Optional[int] = None) -> LocalizationData:
    """THUMOS'14 as released by CO2-Net / DELU / CtxPL. Subset 'validation' trains and 'test' tests (the THUMOS'14
    convention). Ground truth comes from ``segments.npy`` / ``labels.npy`` in seconds; ``Ambiguous_test.txt`` is read
    when present (the public code drops proposals that overlap those segments)."""
    annotations = Path(annotations_dir)
    load = lambda name: np.load(annotations / name, allow_pickle=True)  # noqa: E731
    text = lambda value: value.decode('utf-8') if isinstance(value, bytes) else str(value)  # noqa: E731
    classes = [text(c) for c in load('classlist.npy')]
    names = [text(v) for v in load('videoname.npy')]
    subsets = [text(s) for s in load('subset.npy')]
    labels_all = load('labels_all.npy')
    seg_times, seg_labels = load('segments.npy'), load('labels.npy')
    features = np.load(features_npy, encoding='bytes', allow_pickle=True)
    if len(features) != len(names):
        raise ValueError(f'{features_npy} has {len(features)} videos, the annotations {len(names)}.')
    index = {c: i for i, c in enumerate(classes)}
    videos = []
    for i, name in enumerate(names):
        array = np.asarray(features[i], dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != d_rgb + d_motion:
            raise ValueError(f'{name}: features {array.shape}, expected [N, {d_rgb + d_motion}] (--d_rgb + --d_motion).')
        multi_hot = np.zeros(len(classes), dtype=np.float32)
        for label in labels_all[i]:
            multi_hot[index[text(label)]] = 1
        segments = [(float(s[0]), float(s[1]), index[text(label)]) for s, label in zip(seg_times[i], seg_labels[i])]
        split = {'validation': TRAIN, 'test': TEST}.get(subsets[i], TRAIN)
        clock = SnippetClock(float(fps), int(stride), int(snippet_frames or stride), int(array.shape[0]))
        videos.append(SnippetVideo(name, array, multi_hot, clock, split, name, segments))
    ambiguous: dict = {}
    path = annotations / 'Ambiguous_test.txt'
    if path.is_file():
        # Lines are 'name start end' with two spaces after the name in the release (the public code splits on one space
        # and reads fields 2 and 3), so the last two fields are the times.
        for line in path.read_text(encoding='utf-8').splitlines():
            parts = line.split()
            if len(parts) >= 3:
                ambiguous.setdefault(parts[0], []).append((float(parts[-2]), float(parts[-1])))
    source = {'format': 'co2net', 'features': str(Path(features_npy).resolve()), 'annotations': str(annotations.resolve()),
              'fps': fps, 'stride': stride}
    return LocalizationData(videos, classes, d_rgb, d_motion, source, ambiguous)


def carve_validation(videos: Sequence[SnippetVideo], fraction: float, seed: int) -> None:
    """Move a share of the training videos (whole groups) to the validation split, unless a val split exists."""
    if fraction <= 0 or any(v.split == VAL for v in videos):
        return
    train = [v for v in videos if v.split == TRAIN]
    groups = sorted({v.group or v.video_id for v in train})
    if len(groups) < 2:
        return
    rng = np.random.default_rng(seed)
    take = max(1, int(round(fraction * len(groups))))
    chosen = set(rng.permutation(groups)[:take].tolist())
    for v in train:
        if (v.group or v.video_id) in chosen:
            v.split = VAL


def check_disjoint(videos: Sequence[SnippetVideo]) -> None:
    """Refuse a video id or a group in two splits."""
    for attr in ('video_id', 'group'):
        seen: dict = {}
        for v in videos:
            key = getattr(v, attr)
            if key is None:
                continue
            if seen.setdefault(key, v.split) != v.split:
                raise ValueError(f'{attr} {key!r} is in both the {seen[key]} and the {v.split} split.')


# ---------------------------------------------------------------------------------------------------------------------
# Training batches
# ---------------------------------------------------------------------------------------------------------------------
def random_perturb(length: int, num_segments: int, rng: np.random.Generator) -> np.ndarray:
    """``num_segments`` indices into ``length`` snippets: segment ``i`` covers ``[i * L / n, (i + 1) * L / n]`` and one
    index is drawn in each (the public ``random_perturb``; short videos repeat snippets, long ones skip)."""
    if num_segments == length:
        return np.arange(num_segments, dtype=int)
    samples = np.arange(num_segments) * length / num_segments
    out = np.empty(num_segments, dtype=int)
    for i in range(num_segments):
        low = int(samples[i])
        if i < num_segments - 1:
            high = int(samples[i + 1])
            out[i] = rng.integers(low, high + 1) if low != high else low
        else:
            out[i] = rng.integers(low, length) if low < length - 1 else low
    return out


def uniform_sampling(length: int, num_segments: int) -> np.ndarray:
    if num_segments == length:
        return np.arange(num_segments, dtype=int)
    return np.floor(np.arange(num_segments) * length / num_segments).astype(int)


class PairBatchSampler:
    """CtxPL's training batch: ``num_similar`` classes drawn at random, two distinct videos of each (a pair), then
    random training videos (with replacement) up to ``batch_size``. Only classes with at least two training videos can
    be drawn (the public code would fail on a class with fewer)."""

    def __init__(self, labels: np.ndarray, batch_size: int, num_similar: int, seed: int = 0, similar_size: int = 2):
        labels = np.asarray(labels)
        if batch_size < similar_size * num_similar:
            raise ValueError(f'batch_size {batch_size} is smaller than {similar_size} x num_similar ({num_similar}).')
        self.labels, self.batch_size, self.num_similar, self.similar_size = labels, batch_size, num_similar, similar_size
        self.by_class = [np.flatnonzero(labels[:, c] > 0) for c in range(labels.shape[1])]
        self.pairable = [c for c, idx in enumerate(self.by_class) if len(idx) >= similar_size]
        if num_similar and not self.pairable:
            raise ValueError('No class has two training videos, so no same-class pair can be drawn; use --num_similar 0.')
        self.rng = np.random.default_rng(seed)

    def sample(self) -> tuple[list[int], list[tuple[int, int]]]:
        index, pairs = [], []
        if self.num_similar:
            for cls in self.rng.choice(self.pairable, size=self.num_similar):
                chosen = self.rng.choice(self.by_class[cls], size=self.similar_size, replace=False)
                start = len(index)
                index.extend(int(v) for v in chosen)
                pairs.extend((start + a, start + a + 1) for a in range(0, self.similar_size - 1, 2))
        rest = self.batch_size - len(index)
        index.extend(int(v) for v in self.rng.integers(0, len(self.labels), size=rest))
        return index, pairs


def training_batch(videos: Sequence[SnippetVideo], index: Sequence[int], max_seqlen: int, rng: np.random.Generator):
    """(features ``[B, max_seqlen, D]`` float32, labels ``[B, C]``), every video resampled with :func:`random_perturb`.
    Trailing snippets that are all zero in every video are cut, as the public ``train``."""
    feats = np.stack([np.asarray(videos[i].features[random_perturb(videos[i].num_snippets, max_seqlen, rng)], dtype=np.float32)
                      for i in index])
    lengths = (np.abs(feats).max(axis=2) > 0).sum(axis=1)
    feats = feats[:, :max(1, int(lengths.max()))]
    return feats, np.stack([videos[i].labels for i in index]).astype(np.float32)
