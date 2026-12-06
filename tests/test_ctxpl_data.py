"""CtxPL port (C2): snippet-feature videos, the CO2-Net loader, the snippet clock and the training batches.

Reference for the batches: CtxPL ``wsad_dataset.py`` (``SampleDataset.load_data`` / ``random_perturb``; Hussain &
Gondra, CRV 2026, MIT). CPU only, tiny fake features written to ``tmp_path``.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from localization.data import (TEST, TRAIN, VAL, PairBatchSampler, SnippetClock, SnippetVideo, carve_validation, check_disjoint,
                               load_cache_videos, load_co2net_videos, random_perturb, training_batch, uniform_sampling)

CLASSES = ('jump', 'wave')
D_RGB, D_MOTION = 4, 3
FPS, STRIDE, SNIPPET = 10.0, 4, 8


def write_cache(root, videos, fps=FPS, stride=STRIDE, snippet_frames=SNIPPET, streams=('rgb', 'motion'), seed=0):
    """A feature folder as ``extract_features.py --streams rgb motion`` lays it out, without decoding anything.

    ``videos``: ``{video_id: (num_snippets, [(first, end, class index)])}``. Action snippets carry a bump in the class's
    channel of both streams, so a head can learn them. Returns the folder."""
    from datasets.snippet_features import PREPROCESSING_VERSION, FeatureStore
    store = FeatureStore(root)
    dims = {'rgb': D_RGB, 'motion': D_MOTION}
    for name in streams:
        store.register_stream(name, {'fixture': 'ctxpl', 'preprocessing_version': PREPROCESSING_VERSION[name]}, dims[name], None)
    rng = np.random.default_rng(seed)
    for vid, (count, spans) in videos.items():
        for name in streams:
            values = rng.normal(0, 0.1, (count, dims[name]))
            for first, end, cls in spans:
                values[first:end, cls] += 2.0
            store.write(name, vid, values.astype(np.float16),
                        {'video_id': vid, 'fps': fps, 'stride': stride, 'snippet_frames': snippet_frames, 'num_snippets': count,
                         'start_frame': 0, 'source_fingerprint': f'fp-{vid}'})
    return store.root


def synthetic_task(tmp_path, n_train=8, n_test=4, seed=0):
    """(features folder, manifest path, ground-truth path): videos of 24 snippets with one action of 6-10 snippets."""
    rng = np.random.default_rng(seed)
    videos, rows, truth = {}, [], []
    for i in range(n_train + n_test):
        vid = f'v{i:02d}'
        cls = i % 2
        first = int(rng.integers(2, 12))
        end = first + int(rng.integers(6, 11))
        videos[vid] = (24, [(first, end, cls)])
        rows.append({'video_id': vid, 'labels': CLASSES[cls], 'split': 'train' if i < n_train else 'test', 'group': vid})
        truth.append({'video-id': vid, 't-start': first * STRIDE / FPS, 't-end': end * STRIDE / FPS, 'label': CLASSES[cls]})
    root = write_cache(tmp_path / 'features', videos)
    manifest, gt = tmp_path / 'manifest.csv', tmp_path / 'gt_segments.csv'
    pd.DataFrame(rows).to_csv(manifest, index=False)
    pd.DataFrame(truth).to_csv(gt, index=False)
    return root, manifest, gt


# ---------------------------------------------------------------------------------------------------------------------
# clock
# ---------------------------------------------------------------------------------------------------------------------
def test_clock_converts_snippets_to_seconds_from_the_sidecar_not_25_over_16():
    clock = SnippetClock.from_sidecar({'video_id': 'a', 'fps': 30, 'stride': 8, 'snippet_frames': 16, 'num_snippets': 10,
                                       'start_frame': 6})
    assert clock.seconds([0, 3]).tolist() == pytest.approx([6 / 30, (6 + 24) / 30])
    assert clock.end_sec == pytest.approx((6 + 9 * 8 + 16) / 30)
    assert clock.seconds([40]).tolist() == pytest.approx([clock.end_sec])  # clipped to the video's end
    assert clock.snippet_interval(2) == pytest.approx(((6 + 16) / 30, (6 + 24) / 30))


def test_clock_uses_recorded_start_times_and_duration():
    clock = SnippetClock(25.0, 16, 16, 3, duration_sec=2.0, snippet_start_sec=(0.0, 0.5, 1.5))
    assert clock.end_sec == 2.0
    assert clock.seconds([0, 1, 2, 2.5, 3]).tolist() == pytest.approx([0.0, 0.5, 1.5, 1.75, 2.0])


def test_clock_refuses_a_sidecar_without_timing():
    with pytest.raises(ValueError, match='lacks'):
        SnippetClock.from_sidecar({'video_id': 'a', 'fps': 25, 'num_snippets': 3})


# ---------------------------------------------------------------------------------------------------------------------
# cache loader
# ---------------------------------------------------------------------------------------------------------------------
def test_load_cache_videos_reads_streams_labels_splits_and_segments(tmp_path):
    root, manifest, gt = synthetic_task(tmp_path, n_train=3, n_test=1)
    data = load_cache_videos(root, manifest, gt)
    assert data.classes == list(CLASSES)
    assert (data.d_rgb, data.d_motion) == (D_RGB, D_MOTION)
    assert [v.split for v in data.videos] == [TRAIN, TRAIN, TRAIN, TEST]
    first = data.videos[0]
    assert first.features.shape == (24, D_RGB + D_MOTION)
    assert first.labels.tolist() == [1.0, 0.0]
    assert first.clock.fps == FPS and first.clock.stride == STRIDE
    truth = pd.read_csv(gt).iloc[0]
    assert first.segments == [(pytest.approx(truth['t-start']), pytest.approx(truth['t-end']), 0)]
    assert data.source['format'] == 'cache' and set(data.source['streams']) == {'rgb', 'motion'}


def test_load_cache_videos_takes_several_labels_and_empty_ones(tmp_path):
    root = write_cache(tmp_path / 'f', {'a': (5, []), 'b': (5, [])})
    manifest = pd.DataFrame({'video_id': ['a', 'b'], 'labels': ['wave; jump', None], 'split': ['train', 'test']})
    data = load_cache_videos(root, manifest)
    assert data.classes == ['jump', 'wave']
    assert data.videos[0].labels.tolist() == [1.0, 1.0] and data.videos[1].labels.tolist() == [0.0, 0.0]


def test_load_cache_videos_refusals(tmp_path):
    root = write_cache(tmp_path / 'f', {'a': (5, [])})
    good = pd.DataFrame({'video_id': ['a'], 'labels': ['jump'], 'split': ['train']})
    with pytest.raises(ValueError, match='d_rgb 9'):
        load_cache_videos(root, good, d_rgb=9)
    with pytest.raises(ValueError, match="'split' column"):
        load_cache_videos(root, good.drop(columns='split'))
    with pytest.raises(ValueError, match="'labels' column"):
        load_cache_videos(root, good.drop(columns='labels'))
    with pytest.raises(ValueError, match='Unknown split'):
        load_cache_videos(root, good.assign(split='holdout'))
    with pytest.raises(ValueError, match='not among the classes'):
        load_cache_videos(root, good, classes=['wave'])
    rgb_only = write_cache(tmp_path / 'g', {'a': (5, [])}, streams=('rgb',))
    with pytest.raises(ValueError, match='both rgb and motion'):
        load_cache_videos(rgb_only, good)
    bad_gt = pd.DataFrame({'video-id': ['a'], 't-start': [0.0], 't-end': [1.0], 'label': ['swim']})
    with pytest.raises(ValueError, match='not classes of the manifest'):
        load_cache_videos(root, good, bad_gt)


def test_split_is_optional_for_inference(tmp_path):
    root = write_cache(tmp_path / 'f', {'a': (5, [])})
    data = load_cache_videos(root, pd.DataFrame({'video_id': ['a'], 'labels': ['jump']}), require_split=False)
    assert data.videos[0].split == TEST


# ---------------------------------------------------------------------------------------------------------------------
# CO2-Net release format
# ---------------------------------------------------------------------------------------------------------------------
def _write_co2net(tmp_path, ambiguous=True):
    ann = tmp_path / 'Thumos14reduced-Annotations'
    ann.mkdir()
    names = ['video_validation_1', 'video_test_1', 'video_test_2']
    np.save(ann / 'classlist.npy', np.array([b'Diving', b'Shotput']))
    np.save(ann / 'videoname.npy', np.array([n.encode() for n in names]))
    np.save(ann / 'subset.npy', np.array([b'validation', b'test', b'test']))
    np.save(ann / 'labels_all.npy', np.array([[b'Diving'], [b'Shotput'], [b'Diving', b'Shotput']], dtype=object), allow_pickle=True)
    np.save(ann / 'segments.npy', np.array([[[1.0, 2.5]], [[0.5, 1.0]], [[0.0, 1.0], [2.0, 3.0]]], dtype=object), allow_pickle=True)
    np.save(ann / 'labels.npy', np.array([[b'Diving'], [b'Shotput'], [b'Diving', b'Shotput']], dtype=object), allow_pickle=True)
    feats = np.empty(3, dtype=object)
    for i, n in enumerate((6, 4, 8)):
        feats[i] = np.full((n, 5), float(i), dtype=np.float32)
    npy = tmp_path / 'Thumos14reduced-I3D-JOINTFeatures.npy'
    np.save(npy, feats, allow_pickle=True)
    if ambiguous:
        # the release's layout: two spaces after the name
        (ann / 'Ambiguous_test.txt').write_text('video_test_2  4.0 5.5\nvideo_test_2  7 8\n', encoding='utf-8')
    return npy, ann


def test_load_co2net_videos(tmp_path):
    npy, ann = _write_co2net(tmp_path)
    data = load_co2net_videos(npy, ann, d_rgb=2, d_motion=3, fps=25, stride=16)
    assert data.classes == ['Diving', 'Shotput']
    assert [v.split for v in data.videos] == [TRAIN, TEST, TEST]
    assert data.videos[2].labels.tolist() == [1.0, 1.0]
    assert data.videos[2].segments == [(0.0, 1.0, 0), (2.0, 3.0, 1)]
    assert data.videos[1].features.shape == (4, 5)
    assert data.videos[1].clock.seconds([2]).tolist() == pytest.approx([32 / 25])
    assert data.ambiguous == {'video_test_2': [(4.0, 5.5), (7.0, 8.0)]}
    with pytest.raises(ValueError, match='expected \\[N, 6\\]'):
        load_co2net_videos(npy, ann, d_rgb=3, d_motion=3)


# ---------------------------------------------------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------------------------------------------------
def _video(vid, split=TRAIN, group=None, labels=(1.0, 0.0), length=5):
    return SnippetVideo(vid, np.zeros((length, 2), np.float32), np.array(labels, np.float32), SnippetClock(10.0, 4, 8, length),
                        split, group)


def test_carve_validation_moves_whole_groups_and_respects_an_existing_val_split():
    videos = [_video(f'v{i}', group=f'g{i // 2}') for i in range(10)]
    carve_validation(videos, 0.2, seed=1)
    moved = [v for v in videos if v.split == VAL]
    assert len(moved) == 2 and moved[0].group == moved[1].group
    check_disjoint(videos)
    again = [_video('a', VAL), _video('b')]
    carve_validation(again, 0.5, seed=1)
    assert [v.split for v in again] == [VAL, TRAIN]


def test_check_disjoint_refuses_a_group_in_two_splits():
    with pytest.raises(ValueError, match="group 'g'"):
        check_disjoint([_video('a', TRAIN, 'g'), _video('b', TEST, 'g')])


# ---------------------------------------------------------------------------------------------------------------------
# batches
# ---------------------------------------------------------------------------------------------------------------------
def test_random_perturb_draws_one_index_per_segment():
    assert random_perturb(6, 6, np.random.default_rng(0)).tolist() == list(range(6))
    for seed in range(20):
        got = random_perturb(10, 5, np.random.default_rng(seed))
        # segments start at 0, 2, 4, 6, 8: index i lies in [2i, 2i + 2], the last in [8, 9]
        for i, value in enumerate(got):
            assert 2 * i <= value <= (2 * i + 2 if i < 4 else 9)
    # 3 snippets into 6: starts 0, .5, 1, 1.5, 2, 2.5. Equal integer parts give that index (segments 0, 2, 4); others
    # draw from [int(s_i), int(s_i+1)] (segments 1, 3); the last starts at T - 1 = 2, so it is 2.
    for seed in range(10):
        got = random_perturb(3, 6, np.random.default_rng(seed)).tolist()
        assert (got[0], got[2], got[4], got[5]) == (0, 1, 2, 2) and got[1] in (0, 1) and got[3] in (1, 2)


def test_uniform_sampling():
    assert uniform_sampling(10, 4).tolist() == [0, 2, 5, 7]
    assert uniform_sampling(4, 4).tolist() == [0, 1, 2, 3]


def test_pair_sampler_returns_the_same_class_pairs_it_drew():
    labels = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [0, 0], [0, 1]], dtype=np.float32)
    sampler = PairBatchSampler(labels, batch_size=7, num_similar=3, seed=4)
    for _ in range(30):
        index, pairs = sampler.sample()
        assert len(index) == 7 and len(pairs) == 3
        for a, b in pairs:
            assert index[a] != index[b]
            assert (labels[index[a]] * labels[index[b]]).sum() > 0
        assert sorted(x for pair in pairs for x in pair) == list(range(6))


def test_pair_sampler_draws_only_classes_with_two_videos_and_checks_sizes():
    labels = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)  # class 1 has one video
    sampler = PairBatchSampler(labels, batch_size=4, num_similar=2, seed=0)
    assert sampler.pairable == [0]
    for _ in range(10):
        index, pairs = sampler.sample()
        assert all(labels[index[a], 0] == labels[index[b], 0] == 1 for a, b in pairs)
    with pytest.raises(ValueError, match='smaller than'):
        PairBatchSampler(labels, batch_size=3, num_similar=2)
    with pytest.raises(ValueError, match='No class has two'):
        PairBatchSampler(np.eye(2, dtype=np.float32), batch_size=4, num_similar=1)
    index, pairs = PairBatchSampler(np.eye(2, dtype=np.float32), batch_size=3, num_similar=0).sample()
    assert len(index) == 3 and pairs == []


def test_training_batch_resamples_and_cuts_trailing_zero_snippets():
    a = _video('a', length=4)
    a.features[:] = 1.0
    b = _video('b', length=8, labels=(0.0, 1.0))
    b.features[:] = 2.0
    feats, labels = training_batch([a, b], [0, 1, 1], max_seqlen=6, rng=np.random.default_rng(0))
    assert feats.shape == (3, 6, 2) and feats.dtype == np.float32
    assert labels.tolist() == [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    a.features[2:] = 0.0  # zeros at the end of the only video: cut
    feats, _ = training_batch([a], [0], max_seqlen=4, rng=np.random.default_rng(0))
    assert feats.shape == (1, 2, 2)


def test_fixture_cache_has_the_sidecar_timing(tmp_path):
    root = write_cache(tmp_path / 'f', {'a': (5, [])})
    side = json.loads((root / 'rgb' / 'a.json').read_text(encoding='utf-8'))
    assert (side['fps'], side['stride'], side['num_snippets']) == (FPS, STRIDE, 5)
