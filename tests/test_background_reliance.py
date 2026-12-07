"""Background reliance (Phase 6): subject masks through the clip's own pipeline, the spatial and temporal scores,
``infer.py --explain --explain_masks``, the timeline metric and the GUI."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torchvision.transforms as T

from explain import background as bg
from explain import video_saliency as vs

pytest.importorskip('av')

H, W, FRAMES, SIDE = 40, 56, 12, 10


def square_video(tmp_path: Path, name: str = 'square.mp4', prompt: int = 2):
    """A dark noisy video with a bright square moving right, its masks.npz from frame ``prompt`` on (as Segment
    writes them) and the true masks of every frame."""
    from datasets.video_synth import write_clip
    from spatial.segment import MaskWriter
    rng = np.random.default_rng(0)
    frames, truth = [], []
    for t in range(FRAMES):
        f = rng.integers(10, 50, (H, W, 3)).astype(np.uint8)
        m = np.zeros((H, W), bool)
        y0, x0 = 12, 4 + 3 * t
        f[y0:y0 + SIDE, x0:x0 + SIDE] = 235
        m[y0:y0 + SIDE, x0:x0 + SIDE] = True
        frames.append(f)
        truth.append(m)
    video = write_clip(tmp_path / name, frames, options={'qp': '0'})
    writer = MaskWriter([1], H, W)
    for t in range(prompt, FRAMES):
        writer.add(t, {1: truth[t]})
    folder = tmp_path / 'segment' / Path(name).stem
    writer.write(folder / 'masks.npz')
    return video, folder / 'masks.npz', np.stack(truth)


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def bright(clip: torch.Tensor) -> np.ndarray:
    """The square's pixels in a transformed clip: the brightest part of each frame, whatever the normalisation."""
    x = clip[:, :3].float().mean(1).numpy()
    lo, hi = x.min(axis=(1, 2), keepdims=True), x.max(axis=(1, 2), keepdims=True)
    return (x - lo) / (hi - lo) > 0.5


@pytest.mark.parametrize('kind', ['per_frame_normalised', 'r3d_preset_crop'])
def test_masks_follow_the_clip_through_its_own_sampling_resize_crop_and_normalisation(tmp_path, kind):
    from datasets.video_datasets import VideoPresetTransform, open_video_dataset
    video, masks_file, _ = square_video(tmp_path)
    df = pd.DataFrame({'videos': [str(video)]})
    if kind == 'per_frame_normalised':
        tf = T.Compose([T.Resize((24, 32)), T.ToTensor(), T.Normalize([0.4, 0.5, 0.6], [0.2, 0.25, 0.3])])
        dataset = open_video_dataset(df, transform=tf, num_frames=6)
    else:
        dataset = open_video_dataset(df, transform=None, num_frames=6, clip_transform=VideoPresetTransform('r3d_18'))
    clip = dataset[0][0]
    mask, known, indices = bg.clip_masks(dataset, 0, bg.load_masks(masks_file))
    assert mask.shape == (clip.shape[0], *clip.shape[-2:])
    assert known.tolist() == [int(i) >= 2 for i in indices]  # frames before the prompt have no mask
    assert not known.all() and known.any()
    seen = bright(clip)
    for t in np.flatnonzero(known):
        assert iou(mask[t], seen[t]) > 0.8, (kind, t, iou(mask[t], seen[t]))
    assert not mask[~known].any()


def test_a_mask_from_another_frame_does_not_line_up(tmp_path):
    """The alignment test above can fail: masks taken from the wrong source frames miss the square."""
    from datasets.video_datasets import open_video_dataset
    video, masks_file, truth = square_video(tmp_path, prompt=0)
    dataset = open_video_dataset(pd.DataFrame({'videos': [str(video)]}), transform=T.Compose([T.Resize((24, 32)), T.ToTensor()]),
                                 num_frames=6)
    masks = bg.load_masks(masks_file)
    shifted = {**masks, 'union': {f: masks['union'][(f + 6) % FRAMES] for f in masks['frames']}}
    mask, known, _ = bg.clip_masks(dataset, 0, shifted)
    seen = bright(dataset[0][0])
    assert np.mean([iou(mask[t], seen[t]) for t in np.flatnonzero(known)]) < 0.3


def test_every_nth_frame_masks_cover_the_frames_between_and_mismatched_sizes_are_refused(tmp_path):
    from datasets.video_datasets import open_video_dataset
    from spatial.segment import MaskWriter
    video, _, truth = square_video(tmp_path, prompt=0)
    writer = MaskWriter([1], H, W)
    for t in range(0, FRAMES, 2):
        writer.add(t, {1: truth[t]})
    writer.write(tmp_path / 'every2.npz')
    masks = bg.load_masks(tmp_path / 'every2.npz')
    assert bg.mask_for_frame(masks, 3) is not None and bg.mask_for_frame(masks, 40) is None
    small = MaskWriter([1], H // 2, W // 2)
    small.add(0, {1: np.ones((H // 2, W // 2), bool)})
    small.write(tmp_path / 'small.npz')
    dataset = open_video_dataset(pd.DataFrame({'videos': [str(video)]}), transform=T.Compose([T.Resize((24, 32)), T.ToTensor()]),
                                 num_frames=4)
    with pytest.raises(ValueError, match='masks are'):
        bg.clip_masks(dataset, 0, bg.load_masks(tmp_path / 'small.npz'))


def test_reliance_has_the_right_extremes_and_says_why_when_it_cannot_score():
    mask = np.zeros((3, 8, 8), bool)
    mask[:, 2:4, 2:6] = True
    inside = bg.reliance(mask.astype(float), mask)
    assert inside['subject_share'] == 1.0 and inside['saliency_outside_mask'] == 0.0 and inside['normalised_share'] == 1.0
    assert inside['ratio'] == pytest.approx(1 / mask.mean())
    assert bg.reliance(np.ones(mask.shape), mask)['ratio'] == pytest.approx(1.0)
    assert bg.reliance(np.ones(mask.shape), mask)['normalised_share'] == pytest.approx(0.0)
    outside = bg.reliance((~mask).astype(float), mask)
    assert outside['saliency_outside_mask'] == 1.0 and outside['normalised_share'] == pytest.approx(-mask.mean() / (1 - mask.mean()))
    known = np.array([True, False, False])
    sal = np.ones(mask.shape)
    sal[1:] = 0  # the unknown frames do not count
    sal[0][~mask[0]] = 0
    assert bg.reliance(sal, mask, known)['subject_share'] == 1.0 and bg.reliance(sal, mask, known)['frames_used'] == 1
    assert 'no frame' in bg.reliance(sal, mask, np.zeros(3, bool))['reason']
    assert 'empty' in bg.reliance(sal, np.zeros_like(mask))['reason']
    assert 'blank' in bg.reliance(np.zeros(mask.shape), mask)['reason']
    with pytest.raises(ValueError):
        bg.reliance(np.ones((3, 4, 4)), mask)


def test_summary_and_bootstrap_interval():
    rows = [{'ratio': r} for r in (1.5, 2.0, 2.5, 3.0, float('nan'))]
    s = bg.summarise(rows)
    assert s['clips'] == 5 and s['clips_scored'] == 4 and s['mean'] == pytest.approx(2.25)
    assert s['geometric_mean'] == pytest.approx(np.exp(np.mean(np.log([1.5, 2.0, 2.5, 3.0]))))
    assert s['ci95'] is None and 'fewer than' in s['ci_note'] and s['share_above_1'] == 1.0  # 4 videos: no interval
    many = bg.summarise([{'ratio': r, 'video': f'v{i}'} for i, r in enumerate(np.linspace(1.5, 3.0, 12))])
    assert many['ci95'][0] <= many['geometric_mean'] <= many['ci95'][1]
    assert bg.bootstrap_ci([2.0]) == (2.0, 2.0)
    assert np.isnan(bg.summarise([])['mean'])


def test_a_trained_model_puts_its_heatmap_on_the_subject_and_a_wrong_mask_scores_no_better_than_uniform():
    from tests.test_explain import Tiny3D, square_clips
    torch.manual_seed(0)
    model = Tiny3D()
    clips, labels, _ = square_clips(96, seed=1)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(60):
        for i in range(0, 96, 16):
            loss = nn.functional.cross_entropy(model(clips[i:i + 16]), labels[i:i + 16])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    test, test_labels, masks = square_clips(24, seed=2)
    right, wrong = [], []
    positives = np.flatnonzero(test_labels.numpy() == 1)
    for k, i in enumerate(positives):
        sal = vs.gradcam(model, test[i], 1).saliency
        right.append(bg.reliance(sal, masks[i])['ratio'])
        other = positives[(k + 1) % len(positives)]  # another clip's square: somewhere else
        wrong.append(bg.reliance(sal, masks[other])['ratio'])
    assert np.mean(right) > 2.0
    assert np.mean(wrong) < 0.6 * np.mean(right)


def test_temporal_reliance_is_one_inside_and_the_time_share_when_flat():
    a = np.arange(10.0)
    windows = pd.DataFrame({'owned_start_sec': a, 'owned_end_sec': a + 1})
    gt = pd.DataFrame({'t-start': [2.0], 't-end': [5.0], 'label': ['jump']})
    windows['probability_jump'] = ((a >= 2) & (a < 5)).astype(float)
    r = bg.temporal_reliance(windows, gt, ['bg', 'jump'])['classes'][0]
    assert r['inside_share'] == pytest.approx(1.0) and r['time_share'] == pytest.approx(0.3)
    assert r['ratio'] == pytest.approx(1 / 0.3)
    windows['probability_jump'] = 0.5
    flat = bg.temporal_reliance(windows, gt, ['bg', 'jump'])['classes'][0]
    assert flat['ratio'] == pytest.approx(1.0)
    gt2 = pd.DataFrame({'t-start': [0.0], 't-end': [1.0], 'label': ['swim']})
    assert bg.temporal_reliance(windows, gt2, ['bg', 'jump'])['classes'][0]['reason'] == 'class not in the model'


def test_timeline_metrics_report_the_temporal_score_and_the_test_page_shows_it(tmp_path):
    from analysis.timeline import run_video_timelines
    from benchmarks.synthetic_motion import make_untrimmed_dataset
    from desktop.config import read_inference_results
    from tests.test_timeline import _redness_scorer
    data = make_untrimmed_dataset(tmp_path / 'u', n_videos=2, length_range=(120, 140), n_classes=1, seed=5, size=48,
                                  max_instances=2, background_motion='mixed', codec='mp4v')
    meta = data.load_metadata()
    label = data.classes[0]
    videos = [str(data.root / info['file']) for info in meta['videos'].values()]
    settings = dict(window_sec=0.6, stride_sec=0.2, smooth_windows=1, background=['background'])
    out = tmp_path / 'out'
    record = run_video_timelines(videos, out, ['background', label], _redness_scorer(label), settings,
                                 ground_truth=data.extra['gt_segments'], log=lambda *_: None)
    tr = record['metrics']['temporal_concentration']
    assert tr['summary']['videos'] == 2 and {p['label'] for p in tr['pairs']} == {label}
    assert tr['summary']['geometric_mean'] > 1.5  # the blob scorer's action probability sits in the true segments
    assert all(p['inside_share'] > 0.8 for p in tr['pairs'])
    saved = json.loads((out / 'timeline_metrics.json').read_text(encoding='utf-8'))
    assert saved['temporal_concentration']['summary']['videos'] == 2
    shown = read_inference_results(out)
    assert shown.metrics['class score inside true segments (x flat)'] == pytest.approx(tr['summary']['geometric_mean'], abs=1e-3)


# --- infer.py --explain --explain_masks end to end --------------------------------------------------------------------
from tests.test_explain import run_dir  # noqa: E402,F401 - the tiny dummy_video3d run on synthetic clips


def _masks_for(video: Path, folder: Path, box=(8, 24, 8, 24)):
    from datasets.video_io import VideoReader
    from spatial.segment import MaskWriter
    with VideoReader(str(video)) as reader:
        meta = reader.metadata()
    writer = MaskWriter([1], meta.height, meta.width)
    m = np.zeros((meta.height, meta.width), bool)
    m[box[0]:box[1], box[2]:box[3]] = True
    for t in range(meta.frame_count):
        writer.add(t, {1: m})
    writer.write(folder / video.stem / 'masks.npz')


def test_infer_explain_masks_scores_each_video_and_summarises(run_dir, tmp_path):
    import inference.video as infer_mod
    import infer
    from desktop.analyse import read_explanation
    from desktop.config import read_inference_results
    from tests.test_video_pipeline_e2e import SMALL
    run, root = run_dir
    weights = next(run.rglob('model_weights.pth'))
    masks = tmp_path / 'segment'
    _masks_for(root / 'left_0.mp4', masks)  # right_0 has none
    listing = tmp_path / 'two.csv'
    pd.DataFrame({'videos': [str(root / 'left_0.mp4'), str(root / 'right_0.mp4')]}).to_csv(listing, index=False)
    mp = pytest.MonkeyPatch()
    mp.setattr(infer_mod, 'transformations', SMALL)
    try:
        out = tmp_path / 'infer'
        assert infer.main(['--modality', 'video', '--checkpoint', str(weights), '--data', str(listing),
                           '--out', str(out), '--model_version', 'dummy_video3d', '--num_classes', '2',
                           '--added_layers', '1', '--embed_size', '16', '--num_frames', '4', '--explain',
                           '--explain_max', '2', '--explain_sanity', '--explain_masks', str(masks)]) == 0
    finally:
        mp.undo()
    table = pd.read_csv(out / 'explanations' / 'background_reliance.csv')
    assert len(table) == 2
    left = table[table['video'].str.contains('left_0')].iloc[0]
    right = table[table['video'].str.contains('right_0')].iloc[0]
    assert np.isfinite(left['ratio']) and np.isfinite(left['random_weights_ratio']) and np.isfinite(left['centre_prior_ratio'])
    record = json.loads(next((out / 'explanations').glob('*left_0*/explanation.json')).read_text(encoding='utf-8'))
    score, check = record['background_reliance'], record['sanity_check']
    # the baseline reuses the sanity check's random-weight maps: same method, one ratio per non-blank draw
    assert score['random_weights_method'] == check['random_method']
    assert score['random_weights_draws'] == check['seeds'] - check['blank_random_maps']
    assert 0 <= left['subject_share'] <= 1 and left['subject_area'] == pytest.approx(0.25, abs=0.02)
    assert np.isnan(right['ratio']) and 'no Segment masks' in right['note']
    summary = json.loads((out / 'explanations' / 'background_reliance.json').read_text(encoding='utf-8'))
    assert summary['ratio']['clips'] == 2 and summary['ratio']['clips_scored'] == 1 and summary['ratio']['ci95'] is None
    assert summary['random_weights_ratio']['clips_scored'] == 1 and summary['vs_random_weights']['clips'] == 1
    shown = read_inference_results(out)
    assert shown.metrics['videos with masks'] == 1 and shown.metrics['clips with masks'] == 1
    assert shown.metrics['heatmap on the subject (x uniform)'] == pytest.approx(left['ratio'], abs=1e-3)
    assert shown.metrics['heatmap on the subject, 95 % CI'].startswith('none')
    view = read_explanation(out)
    assert any('segmented subject' in line for line in view.lines)


def test_find_masks_by_folder_csv_and_single_video_output(tmp_path):
    from explain.run import find_masks
    video = tmp_path / 'clip a.mp4'
    nested = tmp_path / 'seg' / 'clip a' / 'masks.npz'
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b'x')
    assert find_masks(tmp_path / 'seg', video) == nested
    assert find_masks(tmp_path / 'seg', tmp_path / 'other.mp4') is None
    single = tmp_path / 'one'
    single.mkdir()
    (single / 'masks.npz').write_bytes(b'x')
    (single / 'summary.json').write_text(json.dumps({'video': 'clip a.mp4'}), encoding='utf-8')
    assert find_masks(single, video) == single / 'masks.npz'
    assert find_masks(single, tmp_path / 'other.mp4') is None
    listing = tmp_path / 'm.csv'
    pd.DataFrame({'video': ['D:/elsewhere/clip a.mp4'], 'masks': ['seg/clip a/masks.npz']}).to_csv(listing, index=False)
    assert find_masks(listing, video) == tmp_path / 'seg' / 'clip a' / 'masks.npz'
    assert find_masks(None, video) is None and find_masks(tmp_path / 'seg', b'bytes') is None


@pytest.mark.parametrize('extra, message', [
    (['--explain_masks', 'x'], 'only apply with --explain'),
    (['--explain', '--explain_masks', 'missing-folder'], 'does not exist'),
])
def test_explain_masks_mistakes_stop_before_anything_loads(tmp_path, capsys, extra, message):
    import infer
    extra = [str(tmp_path / e) if e in ('x', 'missing-folder') else e for e in extra]
    with pytest.raises(SystemExit) as exc:
        infer.main(['--modality', 'video', '--checkpoint', str(tmp_path / 'w.pth'), '--data', str(tmp_path),
                    '--out', str(tmp_path / 'o'), '--model_version', 'dummy_video3d', '--num_classes', '2', *extra])
    assert exc.value.code == 2 and message in capsys.readouterr().err


def test_the_gui_checks_the_masks_path_like_the_cli(tmp_path):
    from desktop import config
    cfg = config.InferenceConfig(modality='video')
    issues = config.explain_issues(cfg, {'explain': True, 'explain_masks': str(tmp_path / 'nope'), 'mode': 'cls'})
    assert any('Subject masks not found' in i for i in issues)
    assert not config.explain_issues(cfg, {'explain': True, 'explain_masks': str(tmp_path), 'mode': 'cls'})
    stray = config.explain_issues(cfg, {'explain': False, 'explain_masks': str(tmp_path)})
    assert stray and 'only apply' in stray[0]


# --- scripts/background_reliance_study.py ----------------------------------------------------------------------------
def test_study_turns_benchmark_blob_masks_into_segment_masks_and_centres_windows_in_the_true_segments(tmp_path):
    from benchmarks.synthetic_motion import load_blob_masks, make_untrimmed_dataset
    from scripts.background_reliance_study import convert_benchmark_masks, untrimmed_rows
    data = make_untrimmed_dataset(tmp_path / 'u', n_videos=4, length_range=(80, 100), n_classes=1, seed=3, size=32,
                                  max_instances=2, background_motion='static', codec='mp4v')
    split = str(pd.read_csv(data.root / 'manifest.csv')['split'].iloc[0])
    rows = untrimmed_rows(data.root, split)
    gt = pd.read_csv(data.root / 'gt_segments.csv', dtype={'video-id': str})
    assert len(rows) == gt['video-id'].isin({Path(v).stem for v in rows['videos']}).sum() > 0
    short = untrimmed_rows(data.root, split, window_sec=0.4)
    assert np.allclose(short['end_sec'] - short['start_sec'], np.minimum(0.4, rows['end_sec'] - rows['start_sec']))
    assert np.allclose((short['start_sec'] + short['end_sec']) / 2, (rows['start_sec'] + rows['end_sec']) / 2)
    stem = Path(rows['videos'].iloc[0]).stem
    convert_benchmark_masks(data.root, tmp_path / 'masks', [stem])
    loaded = bg.load_masks(tmp_path / 'masks' / stem / 'masks.npz')
    truth = load_blob_masks(data.root, stem)
    assert loaded['frames'] == list(range(len(truth)))
    assert all((loaded['union'][t] == truth[t]).all() for t in range(len(truth)))



# --- review V-078: intervals by video, frames the model saw, baselines, skipped windows, more transforms ------------
def test_clips_of_one_video_are_resampled_together():
    # 12 videos; video 0 has 30 near-identical clips. Treating them as independent narrows the interval a lot.
    rows = [{'video': 'v0', 'ratio': 3.0 + 0.01 * k} for k in range(30)]
    rows += [{'video': f'v{i}', 'ratio': r} for i, r in enumerate(np.linspace(0.8, 2.0, 11), start=1)]
    clustered = bg.summarise(rows)
    flat = bg.summarise([{**r, 'video': f'row{i}'} for i, r in enumerate(rows)])
    assert clustered['videos'] == 12 and flat['videos'] == 41
    width = lambda s: np.log(s['ci95'][1]) - np.log(s['ci95'][0])
    assert width(clustered) > 1.5 * width(flat)


def test_paired_comparison_is_per_clip():
    rows = [{'video': f'v{i}', 'ratio': 2.0 * b, 'base': b} for i, b in enumerate(np.linspace(0.5, 3.0, 12))]
    c = bg.paired(rows, 'ratio', 'base')
    assert c['times_larger'] == pytest.approx(2.0) and c['ci95'] == pytest.approx([2.0, 2.0])
    assert c['share_a_above_b'] == 1.0 and c['clips'] == 12


def test_frames_the_model_did_not_see_do_not_count():
    # a single-frame model looks at frame 0 only; the subject is absent on frame 1 (not yet in view)
    mask = np.zeros((2, 10, 10), bool)
    mask[0, 2:7, 2:7] = True
    sal = np.zeros(mask.shape)
    sal[0] = mask[0]  # all of the heatmap on the subject, on the one frame seen
    seen = bg.reliance(sal, mask, seen=[0])
    assert seen['ratio'] == pytest.approx(1 / mask[0].mean()) and seen['frames_used'] == 1
    every = bg.reliance(sal, mask)
    assert every['ratio'] == pytest.approx(2 * seen['ratio'])  # the inflation the fix removes


@pytest.mark.parametrize('pooling, frames', [('single_frame', {4}), ('late_fusion', {0, 7}), ('mean', None)])
def test_gradcam_reports_the_frames_the_model_sees(monkeypatch, pooling, frames):
    import torch
    from explain import video_saliency as vs
    from utils import build_video_model
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    torch.manual_seed(0)
    model = build_video_model('resnet_tiny', 3, 1, 16, False, 'cls', pooling=pooling).eval()
    clip = torch.randn(8, 3, 32, 32)
    want = 'gradcam_2d_frames' if frames else 'gradcam_2d_per_frame'
    for target in range(3):  # a blank class falls back to gradient x input (which sees every frame)
        sal = vs.gradcam(model, clip, target)
        if sal.method == want:
            break
    assert sal.method == want
    assert (set(sal.seen_frames) if sal.seen_frames is not None else None) == frames


def test_centre_prior_is_class_agnostic_and_centred():
    prior = bg.centre_prior((3, 20, 30))
    assert prior.shape == (3, 20, 30) and np.allclose(prior[0], prior[2])
    assert np.unravel_index(prior[0].argmax(), (20, 30)) in {(9, 14), (9, 15), (10, 14), (10, 15)}
    centre = np.zeros((3, 20, 30), bool)
    centre[:, 7:13, 11:19] = True
    corner = np.zeros_like(centre)
    corner[:, :6, :8] = True
    assert bg.reliance(prior, centre)['ratio'] > 2 > 1 > bg.reliance(prior, corner)['ratio']


def test_tiny_object_masks_are_not_subject(tmp_path):
    from spatial.segment import MaskWriter
    w = MaskWriter([1, 2], 20, 20)
    big, speck = np.zeros((20, 20), bool), np.zeros((20, 20), bool)
    big[2:10, 2:10] = True
    speck[15, 15] = True
    w.add(0, {1: big, 2: speck})
    w.write(tmp_path / 'm.npz')
    union = bg.load_masks(tmp_path / 'm.npz')['union'][0]
    assert union.sum() == big.sum() and not union[15, 15]
    assert bg.load_masks(tmp_path / 'm.npz', min_object_px=1)['union'][0][15, 15]


def test_windows_skipped_as_static_do_not_count_in_either_share():
    windows = pd.DataFrame({'owned_start_sec': [0, 1, 2, 3], 'owned_end_sec': [1, 2, 3, 4],
                            'label': ['jump', 'background', 'static', 'static'],
                            'probability_jump': [0.9, 0.1, 0.0, 0.0], 'probability_background': [0.1, 0.9, 0.0, 0.0]})
    gt = pd.DataFrame({'t-start': [0.0], 't-end': [1.0], 'label': ['jump']})
    out = bg.temporal_reliance(windows, gt, ['background', 'jump'])
    row = out['classes'][0]
    assert out['windows_skipped_as_static'] == 2
    assert row['time_share'] == pytest.approx(0.5) and row['inside_share'] == pytest.approx(0.9)
    assert row['ratio'] == pytest.approx(1.8)  # not 3.6: the two silent windows do not shrink the time share


def _moving_square(tmp_path, H=40, W=72, N=12, S=10):
    from datasets.video_synth import write_clip
    from spatial.segment import MaskWriter
    rng = np.random.default_rng(0)
    frames, truth = [], []
    for t in range(N):
        f = rng.integers(10, 50, (H, W, 3)).astype(np.uint8)
        m = np.zeros((H, W), bool)
        y0, x0 = 8 + t, 22 + 2 * t
        f[y0:y0 + S, x0:x0 + S] = 235
        m[y0:y0 + S, x0:x0 + S] = True
        frames.append(f)
        truth.append(m)
    video = write_clip(tmp_path / 'v.mp4', frames, options={'qp': '0'})
    w = MaskWriter([1], H, W)
    for t in range(N):
        w.add(t, {1: truth[t]})
    w.write(tmp_path / 'seg' / 'v' / 'masks.npz')
    return video, tmp_path / 'seg' / 'v' / 'masks.npz'


def _bright(clip):
    x = clip[:, :3].float().mean(1).numpy()
    lo, hi = x.min(axis=(1, 2), keepdims=True), x.max(axis=(1, 2), keepdims=True)
    return (x - lo) / (hi - lo) > 0.5


@pytest.mark.parametrize('case', ['hub_crop', 'frame_cache', 'frame_resize', 'start_end', 'dense', 'two_stream'])
def test_masks_line_up_through_every_clip_pipeline(tmp_path, case):
    import torchvision.transforms as T
    from datasets.video_datasets import VideoDataOptions, open_video_dataset
    video, mfile = _moving_square(tmp_path)
    df = pd.DataFrame({'videos': [str(video)]})
    tf = T.Compose([T.Resize((24, 32)), T.ToTensor()])
    if case == 'hub_crop':
        from src.video.hub_backbones import HubClipTransform
        ds = open_video_dataset(df, num_frames=6, clip_transform=HubClipTransform('vjepa2_tiny'))
    elif case == 'frame_cache':
        opts = VideoDataOptions(frame_cache=str(tmp_path / 'fc'), frame_cache_size=24)
        open_video_dataset(df, transform=tf, num_frames=6, options=opts)[0]  # fill the cache first
        ds = open_video_dataset(df, transform=tf, num_frames=6, options=opts)
    elif case == 'frame_resize':
        ds = open_video_dataset(df, transform=tf, num_frames=6, options=VideoDataOptions(frame_resize=20))
    elif case == 'start_end':
        ds = open_video_dataset(pd.DataFrame({'videos': [str(video)], 'start_sec': [0.12], 'end_sec': [0.4]}),
                                transform=tf, num_frames=4)
    elif case == 'dense':
        ds = open_video_dataset(df, transform=tf, num_frames=4,
                                options=VideoDataOptions(temporal_sampling='dense', clip_stride=2))
    else:
        ds = open_video_dataset(df, transform=tf, num_frames=6, options=VideoDataOptions(clip_motion='farneback'))
    clip = ds[0][0]
    mask, known, _ = bg.clip_masks(ds, 0, bg.load_masks(mfile))
    seen = _bright(clip)
    assert known.all() and mask.shape == seen.shape
    for t in range(len(mask)):
        iou = (mask[t] & seen[t]).sum() / max((mask[t] | seen[t]).sum(), 1)
        assert iou > 0.9, (case, t, iou)


# --- scripts/scene_bias_reliance.py (P-125): the data it trains and scores on --------------------------------------------
def test_scene_bias_preparation_keeps_the_bias_in_dev_and_breaks_it_in_test(tmp_path):
    from benchmarks.synthetic_motion import load_blob_masks, make_scene_bias_dataset
    from scripts.scene_bias_reliance import prepare, test_accuracy
    data = make_scene_bias_dataset(tmp_path / 'sb', n_train=8, n_val=4, n_test=8, num_frames=6, size=32, bias=1.0,
                                   codec='mp4v')
    info = prepare(data.root, tmp_path / 'prep')
    dev = pd.read_parquet(tmp_path / 'prep' / 'dev.parquet')
    test = pd.read_parquet(tmp_path / 'prep' / 'test.parquet')
    clips = pd.read_csv(tmp_path / 'prep' / 'test_clips.csv')
    assert (len(dev), len(test), len(clips)) == (12, 8, 8) and info['dev_texture_matches_class'] == 1.0
    assert info['test_texture_matches_class'] == 0.5  # independent: half the test clips have the "wrong" texture
    assert not set(dev['group']) & set(test['group']) and all(Path(v).is_absolute() for v in dev['videos'])
    stem = Path(clips['videos'][0]).stem
    masks = bg.load_masks(tmp_path / 'prep' / 'masks' / stem / 'masks.npz')
    truth = load_blob_masks(data.root, stem)
    assert len(masks['frames']) == len(truth) and (masks['union'][0] == truth[0]).all()
    run = tmp_path / 'run'
    (run / 'eval_output_x').mkdir(parents=True)
    (run / 'eval_output_x' / 'full_metrics.json').write_text(json.dumps({'loss': 0.4, 'accuracy': 0.75}), encoding='utf-8')
    assert test_accuracy(run) == 0.75 and test_accuracy(tmp_path) is None
