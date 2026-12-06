"""CtxPL port (C2) oracle: on the Phase 2 ``untrimmed`` task, trained from video-level labels only, the head finds the
actions (mAP@tIoU 0.5 above a set bar and above a random-proposal control).

CI size: 24 tiny generated videos (the task's real layouts, labels and splits) with cached-fixture features built from
the generator's per-frame truth, as an ideal extractor would give: the RGB stream says whether the blob is visible,
the motion stream carries the blob's displacement and speed and, in ``distractor`` videos, the distractor's motion (motion that is
not an action). The training never sees a segment; the segments only score the test videos. CPU, about 25 s (the
five-seed study, marked seed_study, about 2.5 min).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

STRIDE, SNIPPET = 2, 4


def _fixture_features(root, meta, seed=0):
    from datasets.snippet_features import PREPROCESSING_VERSION, FeatureStore
    store = FeatureStore(root)
    store.register_stream('rgb', {'fixture': 'untrimmed-oracle', 'preprocessing_version': PREPROCESSING_VERSION['rgb']}, 4, None)
    store.register_stream('motion', {'fixture': 'untrimmed-oracle', 'preprocessing_version': PREPROCESSING_VERSION['motion']}, 4, None)
    rng = np.random.default_rng(seed)
    size = meta['size']
    for vid, info in meta['videos'].items():
        frames = info['num_frames']
        visible = np.array([c is not None for c in info['centers']], dtype=float)
        step = np.zeros((frames, 2))  # the blob's displacement per frame (wrapping at the border undone)
        for f in range(1, frames):
            if info['centers'][f] is not None and info['centers'][f - 1] is not None:
                d = np.subtract(info['centers'][f], info['centers'][f - 1])
                step[f] = d - size * np.round(d / size)
        distractor = 1.0 if info['background_motion'] == 'distractor' else 0.0
        count = (frames - SNIPPET) // STRIDE + 1
        rgb, motion = np.zeros((count, 4)), np.zeros((count, 4))
        for k in range(count):
            span = slice(k * STRIDE, k * STRIDE + SNIPPET)
            rgb[k, 0] = visible[span].mean()
            motion[k, :2] = step[span].mean(axis=0)
            motion[k, 2] = np.abs(step[span]).sum(axis=1).mean()  # speed: oscillation moves without drifting
            motion[k, 3] = distractor
        rgb[:, 1:] = rng.normal(0, 1, (count, 3)) * 0.1
        rgb += rng.normal(0, 0.05, rgb.shape)
        motion += rng.normal(0, 0.05, motion.shape)
        for name, values in (('rgb', rgb), ('motion', motion)):
            store.write(name, vid, values.astype(np.float16), {'video_id': vid, 'fps': meta['fps'], 'stride': STRIDE,
                                                                 'snippet_frames': SNIPPET, 'num_snippets': count, 'start_frame': 0})
    return store.root


@pytest.fixture(scope='module')
def untrimmed(tmp_path_factory):
    from benchmarks.synthetic_motion import make_untrimmed_dataset
    tmp = tmp_path_factory.mktemp('ctxpl_oracle')
    data = make_untrimmed_dataset(tmp / 'untrimmed', n_videos=24, length_range=(64, 96), size=32, segment_len_range=(12, 24),
                                  min_gap=6, n_classes=3, seed=0)
    features = _fixture_features(tmp / 'features', data.load_metadata())
    return data, features


def _random_control(videos, classes, seed=0, per_video=5):
    """Random proposals: uniform start and length (6-30 snippets), class and score."""
    rng = np.random.default_rng(seed)
    rows = []
    for v in videos:
        for _ in range(per_video):
            length = int(rng.integers(6, 31))
            start = int(rng.integers(0, max(1, v.num_snippets - length)))
            t0, t1 = v.clock.seconds([start, min(start + length, v.num_snippets)])
            rows.append({'video-id': v.video_id, 't-start': float(t0), 't-end': float(t1),
                         'label': classes[int(rng.integers(len(classes)))], 'score': float(rng.random())})
    return pd.DataFrame(rows)


def _train_and_score(untrimmed, seed):
    """Train from video-level labels only (the training videos' segments are removed) and score the test videos."""
    from evaluators.video.localization_report import detection_map
    from localization.config import LOCALIZATION_CHOICES, LOCALIZATION_FLAGS, LOCALIZATION_SWITCHES
    from localization.data import TEST, TRAIN, load_cache_videos
    from localization.model import CtxPLHead
    from localization.train import bank_from, ground_truth_table, localize_videos, score_localization, train_ctxpl
    data, features = untrimmed
    loaded = load_cache_videos(features, data.manifest, data.extra['gt_segments'])
    train, test = loaded.split(TRAIN), loaded.split(TEST)
    assert len(train) == 18 and len(test) == 6
    train = [type(v)(v.video_id, v.features, v.labels, v.clock, v.split, v.group, []) for v in train]
    settings = {f[0][2:]: f[2] for f in LOCALIZATION_FLAGS}  # the paper's defaults ...
    settings.update({f[0][2:]: f[2] for f in LOCALIZATION_CHOICES})
    settings.update({f[0][2:]: False for f in LOCALIZATION_SWITCHES})
    # ... except a short, faster schedule and less dropout for 18 tiny training videos
    settings.update(max_iter=600, eval_interval=10 ** 6, max_seqlen=40, dropout_ratio=0.3)
    torch.manual_seed(seed)
    head = CtxPLHead(len(loaded.classes), 4, 4, settings['dropout_ratio'])
    train_ctxpl(head, bank_from(settings, len(loaded.classes)), train, [], loaded.classes, settings, 'cpu', learning_rate=2e-3,
                batch_size=10, seed=seed, log=lambda *_: None)
    metrics = score_localization(localize_videos(head, test, loaded.classes, settings, 'cpu'), test, loaded.classes)
    control = detection_map(ground_truth_table(test, loaded.classes), _random_control(test, loaded.classes))
    return metrics, control['map_per_threshold']['0.5']


def test_ctxpl_localises_untrimmed_actions_from_video_labels(untrimmed):
    metrics, chance = _train_and_score(untrimmed, seed=0)
    got = metrics['detection_map']['map_per_threshold']['0.5']
    print(f'oracle mAP@0.5 {got:.3f} (random control {chance:.3f}); boundary error {metrics["boundary_error"]["mean_seconds"]} s')
    assert got >= 0.4
    assert got > chance + 0.2


@pytest.mark.seed_study
def test_ctxpl_untrimmed_oracle_over_five_seeds(untrimmed):
    """Seeds 0-4 when written: mAP@0.5 0.54, 0.73, 0.71, 0.26, 0.57 (random control 0.16). Tiny data makes single runs
    vary; the median must clear the bar and every seed must beat the control."""
    results = [_train_and_score(untrimmed, seed) for seed in range(5)]
    maps = [m['detection_map']['map_per_threshold']['0.5'] for m, _ in results]
    print('mAP@0.5 by seed', [round(m, 3) for m in maps])
    assert float(np.median(maps)) >= 0.45
    assert all(m > chance for m, (_, chance) in zip(maps, results))
