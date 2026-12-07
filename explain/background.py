"""Where a model's heatmap lies: on the subject or on the scene (Phase 6, the background-reliance score).

Spatial: the share of a clip's saliency (Grad-CAM / gradient x input from :mod:`explain.video_saliency`) inside a
subject mask, on the frames the model saw and that have a mask, against the share of those frames the mask covers.

- ``ratio`` = subject share / area share: 1.0 is a uniform heatmap, above 1 concentrates on the subject. Its ceiling
  is 1 / area, so small subjects give large, skewed values: summaries use the geometric mean and the median.
- ``normalised_share`` = (subject share - area) / (1 - area): 0 for a uniform heatmap, 1 when all of it is on the
  subject, negative when the subject gets less than its area. Comparable across subject sizes.
- ``saliency_outside_mask`` = 1 - subject share. With a coarse heatmap (r3d_18 Grad-CAM is a 7x7 grid) and a small
  subject it stays high even when the heatmap clearly centres on the subject, so it is not a "reliance" percentage.

Baselines on the same clip and mask: a class-agnostic centred Gaussian (subjects are often in the middle of the frame,
so beating a uniform map is not enough), the same method on randomly re-initialised copies of the model (the
``--explain_sanity`` maps: same layer, no fallback, three seeds), and the clip's heatmap against another video's mask.
Summaries resample whole videos (clips of one video are not independent) and give no interval below
``MIN_VIDEOS_FOR_CI`` videos.

Temporal: for an untrimmed video with true segments, the share of each true class's window probability (weighted by
the time each window owns) inside that class's true segments, against the share of the video those segments cover
(the CAS mass inside vs outside the true segments). High = concentrated where the action is. Windows skipped as static
are left out of both shares.

The masks come from the Segment tool (``segment.py`` / Analyse Video, SAM 2.1): one ``masks.npz`` per video file;
every object is subject (with the prompt "person", spectators too). Clips stored as bytes in a parquet have no file
name to match, so they get no masks. These scores say where the explanation puts its weight, not whether the model is
right, and on their own they do not show that a model relies on the scene.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from explain import video_saliency as vs

MIN_VIDEOS_FOR_CI = 10  # a percentile bootstrap over fewer videos covers far less than 95 % (simulated: 72 % at 3)
CENTRE_SIGMA = 0.25     # the centre prior's standard deviation, as a share of the frame's height / width
MIN_OBJECT_PX = 16      # Segment's own --min_area_px default: smaller object masks are left out of the subject


# --------------------------------------------------------------------------- masks for one clip

def load_masks(path, min_object_px: int = MIN_OBJECT_PX) -> dict:
    """``{"frames": sorted source-frame indices, "height", "width", "union": {frame: bool [H, W]}}`` from a
    Segment ``masks.npz``: every object is subject, except object masks smaller than ``min_object_px`` pixels on that
    frame (Segment counts those as not present)."""
    from spatial.segment import read_masks
    data = read_masks(path)
    union: dict[int, np.ndarray] = {}
    for frame in data['frames']:
        union[frame] = np.zeros((data['height'], data['width']), bool)
    for (frame, _oid), mask in data['masks'].items():
        if int(mask.sum()) >= min_object_px:
            union[frame] |= mask
    return {'frames': sorted(union), 'height': data['height'], 'width': data['width'], 'union': union}


def mask_for_frame(masks: dict, index: int) -> Optional[np.ndarray]:
    """The mask of source frame ``index``: exact, else the nearest segmented frame when Segment ran on every n-th
    frame and ``index`` is at most n // 2 away; None when the frame was not segmented (e.g. before the prompt)."""
    frames = masks['frames']
    if not frames:
        return None
    if index in masks['union']:
        return masks['union'][index]
    step = int(np.median(np.diff(frames))) if len(frames) > 1 else 1
    pos = int(np.searchsorted(frames, index))
    best = min((f for f in frames[max(pos - 1, 0):pos + 1]), key=lambda f: abs(f - index))
    return masks['union'][best] if abs(best - index) <= step // 2 else None


def _rgb(frames_hw: np.ndarray) -> np.ndarray:
    return np.repeat(frames_hw[..., None], 3, axis=-1)


def _geometry(dataset, frames: np.ndarray) -> np.ndarray:
    """The resize ``_VideoClipDataset._decode_frames`` applies to decoded frames (with or without a frame cache)."""
    from datasets.frame_cache import resize_short_side
    cache = getattr(dataset, 'frame_cache', None)
    if cache is not None:
        return cache.resize(frames)
    return resize_short_side(frames, dataset.options.effective_frame_resize)


def through_pipeline(dataset, mask_frames: np.ndarray) -> np.ndarray:
    """Bool ``[T, h, w]``: masks ``[T, H, W]`` (source resolution) sent through the clip's own resize and transform
    (crop, resize, normalisation) and read back by comparing with an all-black and an all-white frame sent the same
    way. Any transform that treats every pixel alike (affine colour normalisation) is handled without knowing it."""
    T = len(mask_frames)
    white = (np.asarray(mask_frames, bool).astype(np.uint8) * 255)
    stack = np.concatenate([_rgb(white), np.zeros((1, *white.shape[1:], 3), np.uint8),
                            np.full((1, *white.shape[1:], 3), 255, np.uint8)])
    out = dataset._to_tensor(_geometry(dataset, stack)).float().numpy()  # [T + 2, C, h, w]
    out = out[:, :3]  # two-stream clips carry motion channels after RGB
    lo, hi = out[T], out[T + 1]
    span = hi - lo
    span[np.abs(span) < 1e-8] = np.nan
    level = np.nanmean((out[:T] - lo) / span, axis=1)  # 0 = background, 1 = subject
    return np.nan_to_num(level, nan=0.0) >= 0.5


def clip_masks(dataset, i: int, masks: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(mask [T, h, w], known [T], source frame indices [T])`` for clip ``i`` of an eval-mode video dataset (the
    clip made by ``dataset[i]``, first clip when there are several). Frames without a mask are all-False and
    ``known`` False."""
    from datasets.video_io import VideoReader
    if getattr(dataset, 'augment', None) is not None or getattr(dataset, 'train', False):
        raise ValueError('subject masks need the deterministic evaluation clip (no augmentation)')
    with VideoReader(dataset._source(i), backend=dataset.options.video_backend) as reader:
        meta = reader.metadata()
        indices = np.asarray(dataset.sample_indices(i, reader)).reshape(-1)[:dataset.num_frames]
    last = max(int(meta.frame_count) - 1, 0)
    indices = np.clip(indices, 0, last)  # get_frames(clamp_to_end=True) repeats the last frame the same way
    if (masks['height'], masks['width']) != (int(meta.height), int(meta.width)):
        raise ValueError(f'masks are {masks["width"]}x{masks["height"]} but the video is {meta.width}x{meta.height}')
    known = np.zeros(len(indices), bool)
    frames = np.zeros((len(indices), masks['height'], masks['width']), bool)
    for t, idx in enumerate(indices):
        m = mask_for_frame(masks, int(idx))
        if m is not None:
            frames[t], known[t] = m, True
    return through_pipeline(dataset, frames), known, indices


# --------------------------------------------------------------------------- scores

def reliance(saliency: np.ndarray, mask: np.ndarray, known: Optional[np.ndarray] = None,
             seen: Optional[Sequence[int]] = None) -> dict:
    """The scores above on the frames whose mask is known and that the model saw (``seen``: 0-based frames, None =
    all). NaN with a ``reason`` when nothing can be measured."""
    saliency, mask = np.asarray(saliency, np.float64), np.asarray(mask, bool)
    if saliency.shape != mask.shape:
        raise ValueError(f'saliency {saliency.shape} and mask {mask.shape} differ')
    use = np.ones(len(mask), bool) if known is None else np.asarray(known, bool).copy()
    if seen is not None:
        looked = np.zeros(len(mask), bool)
        looked[[int(f) for f in seen if 0 <= int(f) < len(mask)]] = True
        use &= looked
    n = int(use.sum())
    nan = float('nan')
    if n == 0 or not mask[use].any() or saliency[use].sum() <= 0:
        reason = ('no frame the model saw has a mask' if n == 0 else 'the mask is empty on every frame used'
                  if not mask[use].any() else 'the heatmap is blank')
        return {'subject_share': nan, 'subject_area': nan if n == 0 else float(mask[use].mean()), 'ratio': nan,
                'normalised_share': nan, 'saliency_outside_mask': nan, 'frames_used': n, 'frames': len(mask),
                'reason': reason}
    m = vs.mass_inside(saliency[use], mask[use])
    share, area = m['mass_inside'], m['area_fraction']
    return {'subject_share': share, 'subject_area': area, 'ratio': m['ratio'],
            'normalised_share': (share - area) / (1 - area) if area < 1 else nan,
            'saliency_outside_mask': 1.0 - share, 'frames_used': n, 'frames': len(mask)}


def centre_prior(shape) -> np.ndarray:
    """A class-agnostic heatmap ``[T, H, W]``: a Gaussian on the frame centre, the same on every frame."""
    T, H, W = shape
    y = (np.arange(H) - (H - 1) / 2) / (CENTRE_SIGMA * H)
    x = (np.arange(W) - (W - 1) / 2) / (CENTRE_SIGMA * W)
    g = np.exp(-0.5 * (y[:, None] ** 2 + x[None, :] ** 2))
    return np.broadcast_to(g, (T, H, W)).copy()


def _finite(v) -> bool:
    try:
        return v is not None and np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def cluster_bootstrap(groups: Sequence[np.ndarray], draws: int = 10000, seed: int = 0,
                      level: float = 0.95) -> tuple[float, float]:
    """Percentile CI of the clip mean, resampling whole groups (videos) with replacement."""
    if not groups:
        return float('nan'), float('nan')
    sums = np.array([g.sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(groups), (draws, len(groups)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def bootstrap_ci(values, draws: int = 10000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile CI of the mean of independent values (each value its own group)."""
    v = np.asarray([x for x in values if _finite(x)], np.float64)
    return cluster_bootstrap([np.array([x]) for x in v], draws, seed, level)


def summarise(rows: Sequence[dict], key: str = 'ratio', cluster: str = 'video', geometric: Optional[bool] = None) -> dict:
    """Summary of ``key`` over clips. Ratios (``geometric``; default for keys ending in "ratio") are averaged on the log
    scale (the geometric mean), other scores arithmetically (``centre``); the 95 % CI resamples whole ``cluster``
    groups and is given only with at least ``MIN_VIDEOS_FOR_CI`` groups."""
    geometric = key.endswith('ratio') if geometric is None else geometric
    groups: dict = {}
    raw = []
    for i, r in enumerate(rows):
        v = r.get(key)
        if not _finite(v) or (geometric and float(v) <= 0):
            continue
        v = float(v)
        raw.append(v)
        groups.setdefault(r.get(cluster, f'row{i}'), []).append(np.log(v) if geometric else v)
    arrays = [np.asarray(g) for g in groups.values()]
    raw = np.asarray(raw)
    back = np.exp if geometric else (lambda x: x)
    out = {'clips': len(rows), 'clips_scored': int(raw.size), 'videos': len(arrays),
           'mean': float(raw.mean()) if raw.size else float('nan'),
           'median': float(np.median(raw)) if raw.size else float('nan'),
           ('geometric_mean' if geometric else 'centre'):
               float(back(np.concatenate(arrays).mean())) if arrays else float('nan')}
    if len(arrays) >= MIN_VIDEOS_FOR_CI:
        lo, hi = cluster_bootstrap(arrays)
        out['ci95'] = [float(back(lo)), float(back(hi))]
    else:
        out['ci95'] = None
        out['ci_note'] = f'no interval: {len(arrays)} video(s), fewer than {MIN_VIDEOS_FOR_CI}'
    if geometric and raw.size:
        out['share_above_1'] = float((raw > 1).mean())
    return out


def paired(rows: Sequence[dict], a: str, b: str, cluster: str = 'video') -> dict:
    """How many times larger ``a`` is than ``b`` on the same clips (geometric mean of a / b), with the video-level CI
    and the share of clips where a > b."""
    pairs = [{cluster: r.get(cluster, f'row{i}'), 'r': float(r[a]) / float(r[b])} for i, r in enumerate(rows)
             if _finite(r.get(a)) and _finite(r.get(b)) and float(r[a]) > 0 and float(r[b]) > 0]
    s = summarise(pairs, 'r', cluster, geometric=True)
    out = {'compared': f'{a} / {b}', 'clips': s['clips_scored'], 'videos': s['videos'],
           'times_larger': s['geometric_mean'], 'ci95': s['ci95'], 'share_a_above_b': s.get('share_above_1')}
    if 'ci_note' in s:
        out['ci_note'] = s['ci_note']
    return out


# --------------------------------------------------------------------------- temporal

def _covered(a: float, b: float, segments: Sequence[tuple[float, float]]) -> float:
    return sum(max(0.0, min(b, e) - max(a, s)) for s, e in segments)


def temporal_reliance(windows: pd.DataFrame, ground_truth: pd.DataFrame, class_names: Sequence[str],
                      static_label: str = 'static') -> dict:
    """CAS mass inside the true segments, per true class, from one video's timeline.

    ``windows``: the timeline's rows (``owned_start_sec``, ``owned_end_sec``, ``probability_<class>``, smoothed);
    ``ground_truth``: that video's true segments (``t-start``, ``t-end``, ``label``). For a true class c, the share of
    c's probability-times-owned-time inside c's segments, against the share of the scored time they cover (``ratio``
    1 = no better than flat). Windows skipped as static (label ``static_label`` and every probability 0) are left out
    of both shares: the model said nothing there."""
    probs = [c for c in windows.columns if str(c).startswith('probability_')]
    skipped = np.zeros(len(windows), bool)
    if 'label' in windows and probs:
        skipped = ((windows['label'].astype(str) == static_label).to_numpy()
                   & (windows[probs].to_numpy(float) == 0).all(axis=1))
    w = windows[~skipped]
    a = w['owned_start_sec'].to_numpy(float)
    b = w['owned_end_sec'].to_numpy(float)
    length = np.clip(b - a, 0, None)
    total_time = float(length.sum())
    out = []
    for label, gt in ground_truth.groupby('label'):
        col = f'probability_{label}'
        if str(label) not in map(str, class_names) or col not in w:
            out.append({'label': str(label), 'reason': 'class not in the model'})
            continue
        segs = list(zip(gt['t-start'].astype(float), gt['t-end'].astype(float)))
        inside = np.array([_covered(x, y, segs) for x, y in zip(a, b)])
        p = w[col].to_numpy(float)
        mass = float((p * length).sum())
        time_share = float(inside.sum() / total_time) if total_time > 0 else float('nan')
        share = float((p * inside).sum() / mass) if mass > 0 else float('nan')
        out.append({'label': str(label), 'inside_share': share, 'time_share': time_share,
                    'ratio': share / time_share if time_share and np.isfinite(share) else float('nan')})
    return {'classes': out, 'windows_skipped_as_static': int(skipped.sum())}


def timeline_temporal_reliance(out_dir, ground_truth: pd.DataFrame, class_names: Sequence[str],
                               videos: Sequence[dict]) -> dict:
    """``temporal_reliance`` for every video of an ``infer.py --timeline`` run whose ground truth (already matched to
    this run's video ids) has segments; summaries over (video, class) pairs, resampling whole videos."""
    rows = []
    for v in videos:
        gt = ground_truth[ground_truth['video-id'].astype(str) == str(v['video_id'])]
        path = Path(out_dir) / 'timeline' / v['video_id'] / 'timeline.csv'
        if gt.empty or not path.is_file():
            continue
        for r in temporal_reliance(pd.read_csv(path), gt, class_names)['classes']:
            rows.append({'video': v['video_id'], **r})
    return {'unit': "share of a true class's window probability (owned time weighted) inside its true segments / "
                    'the share of time they cover (1 = flat; higher = more concentrated on the action)',
            'pairs': rows, 'summary': summarise(rows, 'ratio', 'video'),
            'inside_share': summarise(rows, 'inside_share', 'video')}
