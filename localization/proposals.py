"""Proposals from a CAS and attention, and the Part A output files (Phase 4 B3). Torch-free.

Re-implemented from ``multiple_threshold_hamnet`` (``proposal_methods.py``) and ``get_proposal_oic_2`` / ``soft_nms``
(``utils/wsad_utils.py``) of CtxPL (Hussain & Gondra, CRV 2026, MIT), which come from DELU and CO2-Net:

1. video scores: softmax over the ``C + 1`` classes of the top-``T // 10`` mean of ``cas * attn``; classes scoring at
   least ``class_threshold`` (0.2) are kept (the best one if none is);
2. for each of 20 attention thresholds in [0.1, 0.9], runs of consecutive snippets above it are proposals;
3. each is scored by outer-inner contrast on that class's ``cas * attn``: mean inside minus mean over about ``0.25 *
   length`` snippets on each side (:func:`outer_inner_score`), plus ``gamma`` times the video score;
4. per class, Gaussian soft-NMS (``exp(-IoU^2 / sigma)``, sigma 0.3) re-scores the overlapping proposals;
5. optionally, proposals overlapping an "ambiguous" segment are dropped (THUMOS'14's ``Ambiguous_test.txt``), compared
   in snippet units as the public ``filter_segments``: the segment covers snippets ``round(t * fps / stride)``.

Proposals are in snippet units ``[start, end)``; :class:`localization.data.SnippetClock` turns them into seconds from
the feature sidecar. :func:`write_video_outputs` writes the same ``timeline.csv`` / ``segments.json`` as Part A
(``analysis/timeline.py``), with the CAS as the timeline (one row per snippet), so the GUI and the scorer reuse them.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ACTION_THRESHOLDS = tuple(np.linspace(0.1, 0.9, 20).tolist())


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)


def video_class_scores(cas: np.ndarray, attn: np.ndarray, rat: float = 10) -> np.ndarray:
    """``cas`` ``[T, C + 1]``, ``attn`` ``[T, 1]`` -> ``[C]`` (background dropped after the softmax)."""
    values = cas * attn
    k = max(1, int(values.shape[0] // rat))
    top = -np.sort(-values, axis=0)[:k].mean(axis=0)
    return softmax(top)[:-1]


def runs(positions: np.ndarray) -> list[np.ndarray]:
    """Consecutive runs of sorted indices: [1, 2, 3, 7, 8] -> [[1, 2, 3], [7, 8]]."""
    positions = np.asarray(positions)
    if positions.size == 0:
        return []
    return np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1)


def outer_inner_score(signal: np.ndarray, run: np.ndarray, video_score: float, gamma: float = 0.2, lambda_: float = 0.25) -> float:
    """Mean of `signal` over `run` minus the mean over the outer snippets (0 if none), plus ``gamma * video_score``.
    The outer stretch runs from ``int(first - lambda * len)`` to ``int(last + lambda * len)``, clipped to the video, as
    the public ``get_proposal_oic_2``."""
    first, last = int(run[0]), int(run[-1])
    length = len(run)
    outer_start = max(0, int(first - lambda_ * length))
    outer_end = min(len(signal) - 1, int(last + lambda_ * length))
    outer = list(range(outer_start, first)) + list(range(last + 1, outer_end + 1))
    outer_mean = float(np.mean(signal[outer])) if outer else 0.0
    return float(np.mean(signal[run])) - outer_mean + gamma * float(video_score)


def soft_nms(proposals: Sequence[Sequence[float]], sigma: float = 0.3) -> list[list[float]]:
    """Gaussian soft-NMS of ``[class, score, start, end]`` rows (snippet units, the public ``soft_nms``: areas ``end -
    start + 1``). Every proposal is kept, in the order picked; overlapping ones lose score by ``exp(-IoU^2 / sigma)``."""
    dets = np.array(proposals, dtype=np.float64).reshape(-1, 4)
    if not len(dets):
        return []
    dets = np.concatenate((dets, (dets[:, 3] - dets[:, 2] + 1)[:, None]), axis=1)
    kept = []
    while dets.size > 0:
        best = int(np.argmax(dets[:, 1]))
        dets[[0, best]] = dets[[best, 0]]
        kept.append(dets[0, :4].tolist())
        inter = np.maximum(np.minimum(dets[0, 3], dets[1:, 3]) - np.maximum(dets[0, 2], dets[1:, 2]) + 1, 0.0)
        iou = inter / (dets[0, 4] + dets[1:, 4] - inter)
        dets[1:, 1] *= np.exp(-(iou * iou) / sigma)
        dets = dets[1:]
    return kept


def multi_threshold_proposals(cas: np.ndarray, attn: np.ndarray, class_threshold: float = 0.2, gamma: float = 0.2,
                              thresholds: Sequence[float] = ACTION_THRESHOLDS, sigma: float = 0.3, rat: float = 10) -> list[list[float]]:
    """``[class, score, start, end)`` proposals in snippet units after per-class soft-NMS.

    One deviation: a run consisting of snippet 0 alone is kept (the public code tests ``positions.any()``, which is
    False for ``[0]``)."""
    cas, attn = np.asarray(cas, dtype=np.float64), np.asarray(attn, dtype=np.float64).reshape(-1, 1)
    scores = video_class_scores(cas, attn, rat)
    classes = np.flatnonzero(scores >= class_threshold)
    if classes.size == 0:
        classes = np.array([int(np.argmax(scores))])
    weighted = (cas * attn)[:, :-1]
    by_class: dict = {}
    for threshold in thresholds:
        groups = runs(np.flatnonzero(attn[:, 0] > threshold))
        for cls in classes:
            for run in groups:
                score = outer_inner_score(weighted[:, cls], run, scores[cls], gamma)
                by_class.setdefault(int(cls), []).append([int(cls), score, int(run[0]), int(run[-1]) + 1])
    out = []
    for cls in sorted(by_class):
        out.extend(soft_nms(by_class[cls], sigma))
    return out


def overlaps_any(start: int, end: int, spans: Sequence[tuple[float, float]], clock) -> bool:
    """Does the proposal ``[start, end)`` (snippets) share a snippet with a segment given in seconds? The segment
    covers ``[round(a * fps / stride), round(b * fps / stride))``, as in the public ``filter_segments``."""
    rate = clock.fps / clock.stride
    return any(max(start, round(a * rate)) < min(end, round(b * rate)) for a, b in spans)


def proposals_to_rows(proposals, clock, video_id: str, classes: Sequence[str], ambiguous=None,
                      min_snippets: int = 2) -> list[dict]:
    """Seconds via the clock; ``video-id, t-start, t-end, label, score`` rows (the localisation report's format).
    Proposals shorter than ``min_snippets`` are dropped (the public ``test.py`` keeps ``t-end - t-start > 1``)."""
    rows = []
    for cls, score, start, end in proposals:
        if end - start < min_snippets:
            continue
        t0, t1 = clock.seconds([start, end])
        if ambiguous and overlaps_any(int(start), int(end), ambiguous, clock):
            continue
        rows.append({'video-id': video_id, 't-start': round(float(t0), 4), 't-end': round(float(t1), 4),
                     'label': classes[int(cls)], 'score': float(score), 'start_snippet': int(start), 'end_snippet': int(end)})
    return rows


def classification_scores(cas: np.ndarray) -> np.ndarray:
    """Video-level class probabilities for classification mAP (public ``test.py``): softmax of the mean of the top
    ``ceil(T / 8)`` raw CAS values, background dropped."""
    k = int(np.ceil(cas.shape[0] / 8))
    top = -np.sort(-np.asarray(cas, dtype=np.float64), axis=0)[:k].mean(axis=0)
    return softmax(top)[:-1]


def write_video_outputs(out_dir, video_id: str, clock, classes: Sequence[str], cas: np.ndarray, attn: np.ndarray,
                        rows: Sequence[dict], settings: Optional[dict] = None, uncertainty: Optional[np.ndarray] = None) -> dict:
    """``timeline.csv`` (one row per snippet, Part A's columns: probabilities are the softmax of the CAS with a
    ``background`` column; ``attention`` and ``uncertainty`` added) and ``segments.json`` (the proposals, highest
    score first; ``confidence`` is the proposal score, which is not a probability)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(classes) + ['background']
    probs = softmax(np.asarray(cas, dtype=np.float64))
    attn = np.asarray(attn, dtype=np.float64).reshape(-1)
    path = out_dir / 'timeline.csv'
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['video', 'window', 'start_sec', 'end_sec', 'owned_start_sec', 'owned_end_sec', 'label', 'confidence']
                   + [f'probability_{n}' for n in names] + [f'raw_probability_{n}' for n in names] + ['attention', 'uncertainty'])
        for k in range(len(probs)):
            a, b = clock.snippet_interval(k)
            span_end = float(clock.seconds([k + clock.snippet_frames / clock.stride])[0])
            top = int(probs[k].argmax())
            w.writerow([video_id, k, f'{a:.3f}', f'{span_end:.3f}', f'{a:.3f}', f'{b:.3f}', names[top], f'{probs[k, top]:.4f}']
                       + [f'{v:.4f}' for v in probs[k]] * 2 + [f'{attn[k]:.4f}', '' if uncertainty is None else f'{uncertainty[k]:.4f}'])
    ordered = sorted(rows, key=lambda r: -r['score'])
    segments = [{'start_sec': round(r['t-start'], 3), 'end_sec': round(r['t-end'], 3), 'label': r['label'],
                 'confidence': round(float(r['score']), 4), 'windows': int(r['end_snippet'] - r['start_snippet'])} for r in ordered]
    seg_path = out_dir / 'segments.json'
    seg_path.write_text(json.dumps({'video': video_id, 'duration_sec': round(clock.end_sec, 3), 'classes': list(classes),
                                    'settings': settings or {}, 'segments': segments}, indent=2), encoding='utf-8')
    return {'timeline': path, 'segments': seg_path}
