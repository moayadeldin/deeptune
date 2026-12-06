"""F3: explanations of video predictions (explain/). The phase-6 assurance checks on CPU with tiny models:
temporal occlusion finds the frames a stub depends on; Grad-CAM of a small trained 3D CNN puts its mass on the
object it learned (well beyond uniform) and fails to agree with a randomised copy of itself; maps are in [0, 1]
with the clip's shape; rendering writes what it says; infer.py --explain works end to end."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from explain import render
from explain import video_saliency as vs


class FramesFourToSix(nn.Module):
    """Logits depend only on the brightness of frames 4-6 (indices 3-5)."""

    def forward(self, x):
        s = x[:, 3:6].mean(dim=(1, 2, 3, 4)) * 6
        return torch.stack([s, -s], 1)


class Tiny3D(nn.Module):
    def __init__(self, classes=2):
        super().__init__()
        self.body = nn.Sequential(nn.Conv3d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv3d(8, 16, 3, padding=1), nn.ReLU())
        self.head = nn.Linear(16, classes)

    def forward(self, x):
        return self.head(self.body(x.permute(0, 2, 1, 3, 4)).mean(dim=(2, 3, 4)))


class TinyPerFrame(nn.Module):
    """A 2D CNN on every frame, mean over time (the frame-pooling shape)."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 8, 3, padding=1), nn.ReLU())
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        b, t = x.shape[:2]
        f = self.body(x.flatten(0, 1)).mean(dim=(2, 3)).view(b, t, -1).mean(1)
        return self.head(f)


class PatchEmbedOnly(nn.Module):
    """A transformer-like model whose only convolution is a patch embedding."""

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 8, 4, stride=4)
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        b, t = x.shape[:2]
        return self.head(self.patch(x.flatten(0, 1)).mean(dim=(2, 3)).view(b, t, -1).mean(1))


def square_clips(n, seed, T=8, size=32, side=8):
    """Class 1: a bright square somewhere in every frame (moving a little); class 0: noise only. Returns clips
    [n, T, 3, H, W], labels and the square masks [n, T, H, W]."""
    rng = np.random.default_rng(seed)
    clips = rng.normal(0, 0.3, (n, T, 3, size, size)).astype(np.float32)
    masks = np.zeros((n, T, size, size), bool)
    labels = rng.integers(0, 2, n)
    for i in np.flatnonzero(labels):
        x0, y0 = rng.integers(0, size - side - T, 2)
        for t in range(T):
            clips[i, t, :, y0:y0 + side, x0 + t:x0 + t + side] += 2.0
            masks[i, t, y0:y0 + side, x0 + t:x0 + t + side] = True
    return torch.from_numpy(clips), torch.from_numpy(labels), masks


@pytest.fixture(scope='module')
def trained():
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
    with torch.no_grad():
        accuracy = (model(test).argmax(1) == test_labels).float().mean().item()
    return model, test, test_labels, masks, accuracy


def test_temporal_occlusion_finds_exactly_the_frames_the_stub_uses():
    clip = torch.zeros(10, 3, 8, 8)
    clip[3:6] = 1.0
    occ = vs.temporal_occlusion(FramesFourToSix(), clip, window=1)
    assert occ.target == 0 and occ.probability > 0.99
    assert set(np.flatnonzero(occ.importance > 1e-6)) == {3, 4, 5}  # frames 4-6
    assert np.allclose(occ.importance[[0, 1, 2, 6, 7, 8, 9]], 0, atol=1e-6)
    assert occ.most_important_frame in (4, 5, 6)
    wide = vs.temporal_occlusion(FramesFourToSix(), clip, window=2).importance
    assert wide.argmax() in (3, 4, 5) and np.allclose(wide[[0, 1, 8, 9]], 0, atol=1e-6)


def test_gradcam_of_a_trained_3d_cnn_sits_on_the_square_well_beyond_uniform(trained):
    model, test, labels, masks, accuracy = trained
    assert accuracy >= 0.9, f'the tiny model did not learn the task ({accuracy:.2f})'
    ratios = []
    for i in np.flatnonzero(labels.numpy() == 1):
        sal = vs.gradcam(model, test[i], target=1)
        assert sal.method == 'gradcam_3d' and sal.layer == 'body'  # the block's output, after its ReLU
        ratios.append(vs.mass_inside(sal.saliency, masks[i])['ratio'])
    assert np.median(ratios) >= 2.0, ratios  # the phase-6 check: at least twice the square's share of the clip


def test_the_randomised_weights_check_passes_for_the_trained_model(trained):
    model, test, labels, _, _ = trained
    i = int(np.flatnonzero(labels.numpy() == 1)[0])
    sal = vs.gradcam(model, test[i], target=1)
    result = vs.sanity_check(model, test[i], sal)
    assert result['status'] == 'passed' and result['passed'] and len(result['rank_correlations']) == 3
    assert max(abs(r) for r in result['rank_correlations']) < vs.SANITY_MAX_RANK_CORRELATION
    same = vs.rank_correlation(sal.saliency, vs.gradcam(model, test[i], target=1).saliency)
    assert same == pytest.approx(1.0)  # and the method itself is deterministic


def test_randomised_copy_changes_every_weight_and_keeps_the_original(trained):
    model = trained[0]
    before = [p.detach().clone() for p in model.parameters()]
    other = vs.randomised_copy(model, seed=0)
    for p, q, b in zip(model.parameters(), other.parameters(), before):
        assert torch.equal(p, b) and not torch.equal(p, q)


@pytest.mark.parametrize('model, method', [(Tiny3D(), 'gradcam_3d'), (TinyPerFrame(), 'gradcam_2d_per_frame'),
                                           (PatchEmbedOnly(), 'gradient_x_input')])
def test_every_kind_of_model_gets_a_map_of_the_clips_shape_in_0_1(model, method):
    torch.manual_seed(0)
    clip = torch.randn(6, 3, 16, 20)
    sal = vs.gradcam(model, clip)
    assert sal.method == method and sal.saliency.shape == (6, 16, 20)
    assert sal.saliency.min() >= 0 and sal.saliency.max() == pytest.approx(1.0) and 0 <= sal.probability <= 1


def test_a_frozen_backbone_still_gets_a_gradcam_map():
    model = Tiny3D()
    for p in model.body.parameters():
        p.requires_grad_(False)
    sal = vs.gradcam(model, torch.randn(4, 3, 12, 12))
    assert sal.method == 'gradcam_3d' and sal.saliency.max() == pytest.approx(1.0)


def test_a_bad_target_is_refused():
    with pytest.raises(ValueError, match='not one of'):
        vs.gradcam(Tiny3D(), torch.randn(4, 3, 8, 8), target=5)


def test_rank_correlation_and_mass_inside_have_the_right_extremes():
    a = np.arange(20, dtype=float)
    assert vs.rank_correlation(a, a * 3) == pytest.approx(1.0)
    assert vs.rank_correlation(a, -a) == pytest.approx(-1.0)
    assert vs.rank_correlation(a, np.ones(20)) == 0.0
    mask = np.zeros((2, 4, 4), bool)
    mask[:, :2, :2] = True
    assert vs.mass_inside(mask.astype(float), mask)['ratio'] == pytest.approx(1 / mask.mean())  # the maximum
    assert vs.mass_inside(np.ones((2, 4, 4)), mask)['ratio'] == pytest.approx(1.0)  # uniform = area fraction
    assert vs.mass_inside((~mask).astype(float), mask)['mass_inside'] == 0.0  # background only


def test_rendering_writes_a_sheet_a_curve_and_a_video_of_the_right_length(tmp_path):
    import cv2
    clip = torch.randn(5, 3, 24, 32)
    frames = render.display_frames(clip)
    assert frames.shape == (5, 24, 32, 3) and frames.dtype == np.uint8 and frames.min() == 0 and frames.max() == 255
    over = render.overlay(frames, np.linspace(0, 1, 5 * 24 * 32).reshape(5, 24, 32))
    sheet = render.contact_sheet(over, columns=3, tile=64, labels=list('abcde'), path=tmp_path / 's.png')
    assert sheet.shape[1] == 3 * 64 and (tmp_path / 's.png').is_file()
    render.importance_plot(np.array([0.1, -0.05, 0.3, 0, 0]), list('12345'), tmp_path / 'c.png', 'x')
    assert cv2.imread(str(tmp_path / 'c.png')) is not None
    render.write_mp4(over, tmp_path / 'o.mp4', repeat=2)
    cap = cv2.VideoCapture(str(tmp_path / 'o.mp4'))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == 10


# --- infer.py --explain end to end ------------------------------------------------------------------------------------
@pytest.fixture(scope='module')
def run_dir(tmp_path_factory):
    """A tiny dummy_video3d run on synthetic clips (the e2e pipeline's settings)."""
    from tests.test_video_pipeline_e2e import SMALL, _clips
    import desktop.config as config
    import embed.video.embed as embed_mod
    import evaluators.video.evaluate as eval_mod
    import inference.video as infer_mod
    import trainers.video.train as train_mod
    mp = pytest.MonkeyPatch()
    for module in (train_mod, eval_mod, embed_mod, infer_mod):
        mp.setattr(module, 'transformations', SMALL)
    mp.setattr(config, 'MODEL_VERSIONS_BY_MODALITY', {**config.MODEL_VERSIONS_BY_MODALITY,
                                                      'video': [*config.MODEL_VERSIONS_BY_MODALITY['video'], 'dummy_video3d']})
    root = tmp_path_factory.mktemp('explain_run')
    manifest = root / 'clips.csv'
    _clips(root).to_csv(manifest, index=False)
    import deeptune
    deeptune.main(['--modality', 'video', '--out', str(root / 'out'), '--model_version', 'dummy_video3d', '--num_epochs', '1',
                   '--batch_size', '4', '--num_frames', '4', '--added_layers', '1', '--embed_size', '16', '--fixed-seed',
                   '--df', str(manifest), '--raw-data'])
    yield next((root / 'out').glob('deeptune-*')), root
    mp.undo()


def test_infer_explain_writes_the_pictures_and_points_to_them_from_predictions(run_dir):
    import infer
    from tests.test_video_pipeline_e2e import SMALL
    import inference.video as infer_mod
    run, root = run_dir
    weights = next(run.rglob('model_weights.pth'))
    mp = pytest.MonkeyPatch()
    mp.setattr(infer_mod, 'transformations', SMALL)
    try:
        out = root / 'infer'
        assert infer.main(['--modality', 'video', '--checkpoint', str(weights), '--data', str(root / 'left_0.mp4'),
                           '--out', str(out), '--model_version', 'dummy_video3d', '--num_classes', '2',
                           '--added_layers', '1', '--embed_size', '16', '--num_frames', '4', '--explain',
                           '--explain_sanity']) == 0
    finally:
        mp.undo()
    predictions = pd.read_csv(out / 'predictions.csv')
    folder = out / predictions['explanation'][0]
    record = json.loads((folder / 'explanation.json').read_text(encoding='utf-8'))
    assert record['method'] == 'gradcam_3d' and record['frames'] == 4 and record['kind'] == 'model_output'
    assert len(record['temporal_occlusion']['drop_per_frame']) == 4
    assert sum(record['saliency_mass_per_frame']) == pytest.approx(1.0, abs=1e-3)
    assert set(record['sanity_check']) >= {'rank_correlation', 'passed', 'threshold'}
    for name in record['files'].values():
        assert (folder / name).is_file()
    assert record['explained_index'] == int(predictions['predicted_class'][0])


@pytest.mark.parametrize('extra, message', [
    (['--explain_max', '2'], 'only apply with --explain'),
    (['--explain', '--timeline'], 'without --timeline'),
    (['--explain', '--explain_max', '0'], 'at least 1'),
    (['--explain', '--mode', 'reg'], 'classification'),
])
def test_explain_flag_mistakes_stop_before_anything_loads(tmp_path, capsys, extra, message):
    import infer
    with pytest.raises(SystemExit) as exc:
        infer.main(['--modality', 'video', '--checkpoint', str(tmp_path / 'w.pth'), '--data', str(tmp_path),
                    '--out', str(tmp_path / 'o'), '--model_version', 'dummy_video3d', '--num_classes', '2', *extra])
    assert exc.value.code == 2 and message in capsys.readouterr().err


# --- review round (V-073): the real model zoo, saturation, the predicted class, honest sanity verdicts ---------------
class Saturated(nn.Module):
    """Depends only on frames 4-6, so strongly that the probability is 1.0 with or without any one of them."""

    def forward(self, x):
        s = x[:, 3:6].mean(dim=(1, 2, 3, 4)) * 60
        return torch.stack([s, -s], 1)


class Ignores(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor([2.0, -2.0]))

    def forward(self, x):
        return self.bias.expand(x.shape[0], 2) + 0 * x.mean()


def test_a_saturated_probability_still_shows_the_frames_that_matter():
    clip = torch.ones(10, 3, 8, 8)
    occ = vs.temporal_occlusion(Saturated(), clip)
    assert occ.probability == pytest.approx(1.0) and np.allclose(occ.probability_drop, 0, atol=1e-6)
    assert occ.most_important_frame in (4, 5, 6) and set(np.flatnonzero(occ.importance > 1)) == {3, 4, 5}


def test_no_frame_stands_out_when_none_matters():
    occ = vs.temporal_occlusion(Ignores(), torch.randn(6, 3, 8, 8))
    assert occ.most_important_frame is None


def _square_clip(T=8, size=32):
    clip = torch.zeros(T, 3, size, size)
    clip[:, :, 8:16, 8:16] = 1.0
    return clip


def test_a_blank_map_makes_the_sanity_check_inconclusive_not_passed():
    model = Tiny3D()
    blank = vs.SaliencyMap(np.zeros((8, 32, 32), np.float32), 'gradcam_3d', 'body', 0, 0.5)
    result = vs.sanity_check(model, _square_clip(), blank)
    assert result['status'] == 'inconclusive' and not result['passed']
    one = vs.SaliencyMap(np.random.default_rng(0).random((8, 32, 32)).astype(np.float32), 'x', '', 0, 0.5)
    always_blank = lambda m, c, t: vs.SaliencyMap(np.zeros((8, 32, 32), np.float32), 'x', '', t, 0.5)  # noqa: E731
    result = vs.sanity_check(model, _square_clip(), one, method=always_blank)
    assert result['status'] == 'inconclusive' and 'blank' in result['reason']


def test_an_inverted_or_weight_independent_map_fails_the_sanity_check():
    model = Tiny3D()
    real = vs.SaliencyMap(np.random.default_rng(1).random((8, 32, 32)).astype(np.float32), 'x', '', 0, 0.5)
    inverted = lambda m, c, t: vs.SaliencyMap(1 - real.saliency, 'x', '', t, 0.5)  # noqa: E731
    result = vs.sanity_check(model, _square_clip(), real, method=inverted)
    assert result['status'] == 'failed' and result['rank_correlation'] == pytest.approx(1.0)
    intensity = lambda m, c, t: vs.SaliencyMap(c.abs().sum(1).numpy(), 'x', '', t, 0.5)  # noqa: E731 - ignores weights
    clip = torch.rand(8, 3, 32, 32)
    result = vs.sanity_check(model, clip, intensity(model, clip, 0), method=intensity)
    assert result['status'] == 'failed'


T_ZOO = 8


@pytest.mark.parametrize('version, pooling, freeze, peft, channels, method, layer_end, frames', [
    ('dummy_video3d', 'mean', False, False, 3, 'gradcam_3d', 'model.layer4', None),
    ('dummy_video3d', 'mean', False, True, 3, 'gradcam_3d', 'model.layer4', None),  # LoRA: never the adapter
    ('resnet_tiny', 'mean', False, False, 3, 'gradcam_2d_per_frame', 'layer4', None),
    ('resnet_tiny', 'tsm', False, False, 3, 'gradcam_2d_per_frame', 'layer4', None),
    ('resnet_tiny', 'cnn_rnn', True, False, 3, 'gradcam_2d_per_frame', 'layer4', None),
    ('resnet_tiny', 'temporal_transformer', False, False, 3, 'gradcam_2d_per_frame', 'layer4', None),
    ('resnet_tiny', 'early_fusion', False, False, 3, 'gradcam_2d_clip', 'layer4', None),
    ('resnet_tiny', 'single_frame', False, False, 3, 'gradcam_2d_frames', 'layer4', {T_ZOO // 2}),
    ('resnet_tiny', 'late_fusion', False, False, 3, 'gradcam_2d_frames', 'layer4', {0, T_ZOO - 1}),
    ('resnet_tiny', 'two_stream', False, False, 5, 'gradient_x_input', '(input)', None),
    ('vjepa2_tiny', 'attentive_probe', True, False, 3, 'gradient_x_input', '(input)', None),  # frozen hub encoder
    ('videomae_tiny', 'linear_probe', True, False, 3, 'gradient_x_input', '(input)', None),
])
def test_every_kind_of_deeptune_model_is_explained_on_the_right_layer_and_frames(monkeypatch, version, pooling, freeze,
                                                                                 peft, channels, method, layer_end,
                                                                                 frames):
    from utils import build_video_model
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    torch.manual_seed(0)
    model = build_video_model(version, 3, 1, 16, freeze, 'cls', use_peft=peft, pooling=pooling).eval()
    T = 4 if version.startswith('videomae') else T_ZOO
    clip = torch.randn(T, channels, 32, 32)
    for target in range(3):  # a class whose Grad-CAM is blank falls back to gradient x input: find one that is not
        sal = vs.gradcam(model, clip, target)
        if sal.method == method:
            break
    assert sal.method == method and sal.layer.endswith(layer_end) and 'lora' not in sal.layer
    assert sal.saliency.shape == (T, 32, 32) and sal.saliency.max() == pytest.approx(1.0)
    if frames is not None:  # only the frames the model saw carry the map
        lit = set(np.flatnonzero(sal.saliency.reshape(T, -1).sum(1) > 0))
        assert lit and lit <= frames
        assert sal.notes and 'only' in sal.notes[0]
    if method == 'gradcam_2d_clip':
        assert 'together' in sal.notes[0]


def test_attention_pooling_and_depthwise_convolutions_are_never_the_layer():
    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.Conv3d(4, 4, 3, padding=1)

        def forward(self, x):
            return self.pool(x)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv3d(3, 4, 3, padding=1)
            self.block = nn.Conv3d(4, 4, 3, padding=1)
            self.depthwise = nn.Conv3d(4, 4, 3, padding=1, groups=4)
            self.attn = Attn()
            self.head = nn.Linear(4, 2)

        def forward(self, x):
            h = self.attn(self.depthwise(self.block(self.stem(x.permute(0, 2, 1, 3, 4)))))
            return self.head(h.mean(dim=(2, 3, 4)))
    name, _ = vs.choose_layer(Net(), torch.randn(4, 3, 8, 8))
    assert name == 'block'


def test_the_explained_class_is_the_predicted_one_even_when_one_clip_alone_says_otherwise(tmp_path):
    from explain.run import explain_clip
    model = Tiny3D()
    clip = torch.randn(8, 3, 16, 16)
    with torch.no_grad():
        own = int(model(clip.unsqueeze(0)).argmax(1)[0])
    other = 1 - own
    record = explain_clip(model, clip, tmp_path / 'e', {0: 'walk', 1: 'run'}, target=other, prediction_confidence=0.7)
    assert record['explained_index'] == other and record['agrees_with_single_clip'] is False
    assert record['single_clip_class'] == ['walk', 'run'][own] and record['prediction_confidence'] == 0.7
    assert explain_clip(model, clip, tmp_path / 'f', {}, target=own)['agrees_with_single_clip'] is True


def test_a_video_that_cannot_be_explained_keeps_its_prediction(tmp_path, monkeypatch):
    import explain.run as er
    calls = []

    def flaky(model, clip, folder, *args, **kwargs):
        calls.append(folder.name)
        if len(calls) == 1:
            raise ValueError('no gradient reaches the input')
        return {'explained_class': 'x', 'probability': 0.5, 'method': 'm', 'temporal_occlusion':
                {'most_important_frame': None}}
    monkeypatch.setattr(er, 'load_model', lambda *a, **k: Tiny3D())
    monkeypatch.setattr(er, 'clip_dataset', lambda *a, **k: [(torch.randn(8, 3, 16, 16), None)] * 2)
    monkeypatch.setattr(er, 'explain_clip', flaky)
    df = pd.DataFrame({'videos': ['a.mp4', 'b.mp4']})
    preds = pd.DataFrame({'sample_id': [0, 1], 'predicted_class': [0, 1], 'confidence': [0.9, 0.8]})
    said = []
    out = er.explain_predictions(df, preds, tmp_path, 'w.pth', 'dummy_video3d', 2, 1, 16, False, 'cls', False, 8,
                                 'mean', None, None, log=said.append)
    assert list(out['explanation']) == ['', 'explanations/002_b'] and list(out['predicted_class']) == [0, 1]
    assert any('could not explain a' in m for m in said)


def when_and_where_clips(n, seed, T=8, size=32, side=8):
    """A green distractor square in every frame of both classes; class 1 also has a red target square in frames 2-4
    only. (The two must look different: Grad-CAM weights feature channels for the whole map, so a distractor that
    looks exactly like the target lights up with it.)"""
    rng = np.random.default_rng(seed)
    clips = rng.normal(0, 0.3, (n, T, 3, size, size)).astype(np.float32)
    clips[:, :, 1, 22:30, 22:30] += 2.0  # the distractor: present in both classes, so it says nothing
    target, labels = np.zeros((n, T, size, size), bool), rng.integers(0, 2, n)
    for i in np.flatnonzero(labels):
        x0, y0 = rng.integers(0, 12, 2)
        clips[i, 1:4, 0, y0:y0 + side, x0:x0 + side] += 3.0
        target[i, 1:4, y0:y0 + side, x0:x0 + side] = True
    return torch.from_numpy(clips), torch.from_numpy(labels), target


def test_gradcam_points_at_the_target_not_the_distractor_and_at_the_frames_it_is_in():
    """Review: a time-reversed, frame-shuffled or model-free (input intensity) map passed the old check; not this."""
    torch.manual_seed(0)
    model = Tiny3D()
    clips, labels, _ = when_and_where_clips(128, seed=3)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(80):
        for i in range(0, 128, 16):
            loss = nn.functional.cross_entropy(model(clips[i:i + 16]), labels[i:i + 16])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    test, test_labels, target = when_and_where_clips(24, seed=4)
    with torch.no_grad():
        assert (model(test).argmax(1) == test_labels).float().mean() >= 0.9
    distractor = np.zeros(target.shape[1:], bool)
    distractor[:, 22:30, 22:30] = True
    early, late = [], []
    for i in np.flatnonzero(test_labels.numpy() == 1):
        sal = vs.gradcam(model, test[i], target=1).saliency
        assert sal[target[i]].mean() > 2 * sal[distractor].mean()  # where: the target, not the always-there square
        per_frame = sal.reshape(len(sal), -1).sum(1)
        early.append(per_frame[1:4].sum())
        late.append(per_frame[5:8].sum())
    assert np.median(np.array(early) / np.maximum(late, 1e-9)) >= 2.0  # when: frames 2-4, not 6-8
