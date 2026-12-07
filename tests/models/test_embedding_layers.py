"""The DenseNet-style knowledge representation layer on every video learner.

adjustedDenseNet (src/vision/densenet.py) is the reference: with ``added_layers=2``, ``fc1`` maps the backbone's
features to ``embed_size`` units, then ReLU and the output layer; ``extract_embed=True`` returns ``fc1``'s output, so
``--embed_size`` sets the width of the embeddings DeepTune extracts. With ``added_layers=1`` the embedding is the raw
features. These tests hold every video model family to that, end to end through deeptune.py's embedding step and
train_feature_head.py's ``--save_embeddings``. CPU, tiny models, no downloads."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torchvision

from handlers.video_backbones import HUB_BACKBONES, reset_accepted_licences
from src.video.feature_heads import AttentiveProbe, LinearProbe, build_feature_head
from src.video.hub_backbones import HubVideoModel
from utils import build_video_model

B, FRAMES = 2, 4

# (model_version, pooling or architecture spec, use_peft, embedding width with added_layers=2 as a multiple of embed_size)
LEARNERS = {
    'native_3d': ('dummy_video3d', 'mean', False, 1),
    'native_3d_lora': ('dummy_video3d', 'mean', True, 1),
    'frame_pool_mean': ('resnet_tiny', 'mean', False, 1),
    'frame_pool_attention': ('resnet_tiny', 'attention', False, 1),
    'single_frame': ('resnet_tiny', 'single_frame', False, 1),
    'late_fusion': ('resnet_tiny', 'late_fusion', False, 1),
    'early_fusion': ('resnet_tiny', f'early_fusion:num_frames={FRAMES}', False, 1),
    'tsm': ('resnet_tiny', 'tsm', False, 1),
    'cnn_rnn': ('resnet_tiny', 'cnn_rnn', False, 1),
    'temporal_transformer': ('resnet_tiny', f'temporal_transformer:num_frames={FRAMES},tt_dim=16,tt_heads=2', False, 1),
    'two_stream_fc': ('resnet_tiny', f'two_stream:num_frames={FRAMES},fusion=fc', False, 1),
    'two_stream_avg': ('resnet_tiny', f'two_stream:num_frames={FRAMES}', False, 2),  # each stream's layer, concatenated
    'vjepa2_attentive_probe': ('vjepa2_tiny', 'attentive_probe:probe_width=16,probe_heads=2', False, 1),
    'vjepa2_linear_probe': ('vjepa2_tiny', 'linear_probe', False, 1),
    'videomae_attentive_probe': ('videomae_tiny', 'mean', False, 1),
}


@pytest.fixture(autouse=True)
def clean_acceptance():
    reset_accepted_licences()
    yield
    reset_accepted_licences()


def _clip(version, pooling):
    size = HUB_BACKBONES[version].input_size if version in HUB_BACKBONES else 32
    channels = 5 if pooling.startswith('two_stream') else 3
    return torch.randn(B, FRAMES, channels, size, size)


def _build(name, added_layers, embed_size, mode='cls'):
    version, pooling, peft, _ = LEARNERS[name]
    torch.manual_seed(0)
    return build_video_model(version, 3, added_layers, embed_size, False, mode, use_peft=peft, pooling=pooling,
                             lora_rank=2 if peft else None).eval()


@pytest.mark.parametrize('name', LEARNERS)
@pytest.mark.parametrize('mode,out', [('cls', 3), ('reg', 1)])
def test_embed_size_sets_the_embedding_width_of_every_video_learner(name, mode, out):
    factor = LEARNERS[name][3]
    for embed_size in (12, 20):
        model = _build(name, 2, embed_size, mode)
        x = _clip(LEARNERS[name][0], LEARNERS[name][1])
        with torch.no_grad():
            assert model(x).shape == (B, out)
            assert model(x, extract_embed=True).shape == (B, factor * embed_size), name


@pytest.mark.parametrize('name', ['late_fusion', 'vjepa2_attentive_probe', 'vjepa2_linear_probe', 'frame_pool_mean', 'tsm'])
def test_one_added_layer_embeds_the_raw_features_whatever_embed_size_says(name):
    x = _clip(LEARNERS[name][0], LEARNERS[name][1])
    with torch.no_grad():
        widths = {_build(name, 1, size)(x, extract_embed=True).shape[1] for size in (12, 20)}
    assert len(widths) == 1 and widths.pop() not in (12, 20)


# --- the learners this layer was added to: the prediction is the output layer on ReLU(embedding), as in DenseNet ---
def test_late_fusion_predicts_from_its_embedding_layer():
    model = _build('late_fusion', 2, 12)
    x = _clip('resnet_tiny', 'late_fusion')
    with torch.no_grad():
        embedding = model(x, extract_embed=True)
        assert torch.allclose(model(x), model.fc2(torch.relu(embedding)), atol=1e-6)
    assert model.embedding_dim == 12 == model.fc1.out_features


@pytest.mark.parametrize('name', ['vjepa2_attentive_probe', 'vjepa2_linear_probe', 'videomae_attentive_probe'])
def test_clip_models_predict_from_their_embedding_layer(name):
    model = _build(name, 2, 12)
    x = _clip(LEARNERS[name][0], LEARNERS[name][1])
    with torch.no_grad():
        embedding = model(x, extract_embed=True)
        assert torch.allclose(model(x), model.head.head(torch.relu(embedding)), atol=1e-5)
    assert model.embedding_dim == 12 == model.head.fc1.out_features


@pytest.mark.parametrize('head,options', [('linear_probe', {}), ('attentive_probe', {'width': 8, 'num_heads': 2})])
def test_probe_heads_take_the_embedding_layer(head, options):
    torch.manual_seed(0)
    probe = build_feature_head(head, 16, 3, embed_size=6, **options).eval()
    x = torch.randn(B, 4, 16)
    with torch.no_grad():
        embedding = probe(x, extract_embed=True)
        assert embedding.shape == (B, 6) and probe.embedding_dim == 6
        assert torch.allclose(probe(x), probe.head(torch.relu(embedding)), atol=1e-6)
    assert build_feature_head(head, 16, 3, **options).embedding_dim == options.get('width', 16), 'no embed_size: no layer'


@pytest.mark.parametrize('bad', [0, -3, 2.5, True])
def test_a_bad_embed_size_is_refused(bad):
    with pytest.raises(ValueError, match='embed_size'):
        LinearProbe(16, 3, embed_size=bad)


def test_clip_models_refuse_an_unknown_number_of_added_layers():
    with pytest.raises(ValueError, match='added_layers'):
        build_video_model('vjepa2_tiny', 3, 3, 8, True, 'cls')


# --- runs saved before the layer existed still load and predict the same -------------------------------------------
@pytest.mark.parametrize('cls,options', [(LinearProbe, {}), (AttentiveProbe, {'width': 8, 'num_heads': 2})])
def test_old_probe_weights_load_into_a_probe_built_with_the_layer(cls, options, capsys):
    torch.manual_seed(0)
    old = cls(16, 3, **options).eval()
    rebuilt = cls(16, 3, embed_size=6, **options).eval()
    rebuilt.load_state_dict(old.state_dict())
    assert 'predate the embedding layer' in capsys.readouterr().out
    x = torch.randn(B, 4, 16)
    with torch.no_grad():
        assert torch.equal(rebuilt(x), old(x)) and torch.equal(rebuilt(x, extract_embed=True), old(x, extract_embed=True))
    assert rebuilt.embedding_dim == old.embedding_dim


def test_a_clip_model_saved_before_the_layer_reloads_from_its_recorded_arguments(tmp_path):
    """Old hub runs recorded deeptune.py's default --added_layers 2 although their probe had no layer."""
    torch.manual_seed(0)
    old = HubVideoModel(3, 'vjepa2_tiny', 'attentive_probe', {'width': 16, 'num_heads': 2}).eval()
    torch.save(old.state_dict(), tmp_path / 'old.pth')
    rebuilt = build_video_model('vjepa2_tiny', 3, 2, 1000, True, 'cls', pooling='attentive_probe:probe_width=16,probe_heads=2')
    rebuilt.load_state_dict(torch.load(tmp_path / 'old.pth', weights_only=True))
    rebuilt.eval()
    x = _clip('vjepa2_tiny', 'mean')
    with torch.no_grad():
        assert torch.equal(rebuilt(x), old(x))
    assert rebuilt.embedding_dim == 16


def test_a_new_probe_checkpoint_does_not_load_into_the_one_layer_form():
    """The compatibility path is one way: weights with fc1 never lose it silently."""
    new = LinearProbe(16, 3, embed_size=6)
    with pytest.raises(RuntimeError, match='fc1'):
        LinearProbe(16, 3).load_state_dict(new.state_dict())


def test_old_late_fusion_weights_load_unchanged():
    old_state = _build('late_fusion', 2, 12).state_dict()
    model = _build('late_fusion', 2, 12)
    model.load_state_dict(old_state)  # strict: the layer was already there, only extract_embed's output changed


# --- end to end ------------------------------------------------------------------------------------------------------
def _features(root: Path):
    from datasets.snippet_features import FeatureStore
    store = FeatureStore(root / 'features')
    store.register_stream('rgb', {'fixture': 'separable'}, 5, None)  # 5 features per snippet
    rng = np.random.default_rng(3)
    paths = {}
    for split, count in [('train', 8), ('val', 4), ('test', 6)]:
        rows = []
        for i in range(count):
            vid = f'{split}-{i}'
            values = rng.normal(0, .1, (2, 5)).astype(np.float16)
            store.write('rgb', vid, values, {'video_id': vid})
            rows.append({'video_id': vid, 'labels': i % 2, 'group': f'{split}-g{i // 2}'})
        paths[split] = root / f'{split}.csv'
        pd.DataFrame(rows).to_csv(paths[split], index=False)
    return store.root, paths


def _probe(root, paths, out, *flags):
    import train_feature_head as tfh
    assert tfh.main(['--features', str(root), '--train_df', str(paths['train']), '--val_df', str(paths['val']),
                     '--test_df', str(paths['test']), '--out', str(out), '--head', 'linear_probe', '--num_epochs', '1',
                     '--batch_size', '4', '--num_snippets', '2', '--fixed-seed', *flags]) == 0
    return json.loads((out / 'cli_arguments.json').read_text())


def test_train_feature_head_saves_embeddings_of_the_chosen_width(tmp_path):
    root, paths = _features(tmp_path)
    out = tmp_path / 'probe'
    saved = _probe(root, paths, out, '--added_layers', '2', '--embed_size', '6', '--save_embeddings')
    assert saved['added_layers'] == 2 and saved['embed_size'] == 6 and saved['embedding_dim'] == 6
    state = torch.load(out / 'model_weights.pth', map_location='cpu', weights_only=True)
    head = build_feature_head('linear_probe', saved['input_dim'], saved['num_classes'], embed_size=saved['embed_size'])
    head.load_state_dict(state)  # strict: the record rebuilds the trained shape
    for split, source in paths.items():
        table = pd.read_parquet(out / f'embeddings_{split}.parquet')
        rows = pd.read_csv(source)
        assert list(table.columns) == [*map(str, range(6)), 'label', 'video_id', 'group'] or \
            list(table.columns) == [*range(6), 'label', 'video_id', 'group']
        assert table.video_id.tolist() == rows.video_id.tolist()
        assert table.label.tolist() == rows.labels.tolist() and table.group.tolist() == rows.group.tolist()


def test_train_feature_head_defaults_to_no_layer_and_a_default_width_with_two(tmp_path, capsys):
    root, paths = _features(tmp_path)
    plain = _probe(root, paths, tmp_path / 'plain', '--embed_size', '6')
    assert 'is ignored' in capsys.readouterr().out
    assert plain['added_layers'] == 1 and plain['embedding_dim'] == plain['input_dim']
    assert not any(k.startswith('fc1') for k in torch.load(tmp_path / 'plain' / 'model_weights.pth', weights_only=True))
    assert not list((tmp_path / 'plain').glob('embeddings_*.parquet')), 'only with --save_embeddings'
    two = _probe(root, paths, tmp_path / 'two', '--added_layers', '2')
    assert two['embed_size'] == 1000 == two['embedding_dim']


SMALL = torchvision.transforms.Compose([torchvision.transforms.Resize((32, 32)), torchvision.transforms.ToTensor()])


@pytest.mark.parametrize('version,flags', [
    ('resnet_tiny', ['--video_arch', 'late_fusion']),
    ('vjepa2_tiny', ['--video_arch', 'linear_probe', '--report_boot', '0']),
    ('vjepa2_tiny', ['--report_boot', '0']),
])
def test_deeptune_embeddings_have_embed_size_columns(version, flags, tmp_path, monkeypatch):
    pytest.importorskip('av')
    import deeptune
    import embed.video.embed as embed_mod
    import evaluators.video.evaluate as eval_mod
    import trainers.video.train as train_mod
    from datasets.video_synth import translating_clip
    for module in (train_mod, eval_mod, embed_mod):
        monkeypatch.setattr(module, 'transformations', SMALL)
    rows = []
    for label, dx in (('left', -2), ('right', 2)):
        for i in range(5):
            rows.append({'videos': str(translating_clip(tmp_path / f'{label}_{i}.mp4', 10, dx, 0, size=48, seed=i)), 'labels': label})
    pd.DataFrame(rows).to_csv(tmp_path / 'clips.csv', index=False)
    out = tmp_path / 'out'
    deeptune.main(['--modality', 'video', '--out', str(out), '--model_version', version, '--num_epochs', '1', '--batch_size', '2',
                   '--num_frames', str(FRAMES), '--added_layers', '2', '--embed_size', '7', '--fixed-seed',
                   '--df', str(tmp_path / 'clips.csv'), '--raw-data', *flags])
    run = next(out.glob('deeptune-*'))
    embeddings = pd.read_parquet(next(run.glob('embed_output_*/*.parquet')))
    test_split = pd.read_parquet(next(run.glob('data_splits_*/test_split.parquet')))
    assert embeddings.shape == (len(test_split), 7 + 1)  # the 7-unit layer and the label column


def test_deeptune_without_layer_flags_builds_and_prints_the_mlp_probe(tmp_path, monkeypatch, capsys):
    """The user chose two added layers as the default for every video learner, V-JEPA 2 / VideoMAE probes included
    (2026-11-13). A run without --added_layers must say so: the head layout and its size are printed. deeptune.py
    records flags the user did not give as null, and infer.py then uses its own defaults, so those must be the same
    2 and 1000 that built the head."""
    pytest.importorskip('av')
    import deeptune
    import embed.video.embed as embed_mod
    import evaluators.video.evaluate as eval_mod
    import trainers.video.train as train_mod
    from datasets.video_synth import translating_clip
    for module in (train_mod, eval_mod, embed_mod):
        monkeypatch.setattr(module, 'transformations', SMALL)
    rows = [{'videos': str(translating_clip(tmp_path / f'{label}_{i}.mp4', 10, dx, 0, size=48, seed=i)), 'labels': label}
            for label, dx in (('left', -2), ('right', 2)) for i in range(5)]
    pd.DataFrame(rows).to_csv(tmp_path / 'clips.csv', index=False)
    out = tmp_path / 'out'
    deeptune.main(['--modality', 'video', '--out', str(out), '--model_version', 'vjepa2_tiny', '--video_arch', 'linear_probe',
                   '--num_epochs', '1', '--batch_size', '2', '--num_frames', str(FRAMES), '--fixed-seed', '--report_boot', '0',
                   '--df', str(tmp_path / 'clips.csv'), '--raw-data'])
    printed = capsys.readouterr().out
    # vjepa2_tiny pools to 24 features; 2 classes: fc1 24*1000 + 1000, output 1000*2 + 2.
    assert 'linear_probe head: pooled 24 -> fc1 1000 -> ReLU -> output 2 (27,002 parameters).' in printed
    assert 'MLP probe' in printed and '--added_layers 1' in printed
    run = next(out.glob('deeptune-*'))
    recorded = json.loads(next(run.glob('trainval_output_*/cli_arguments.json')).read_text())
    assert recorded['added_layers'] is None and recorded['embed_size'] is None
    import infer
    rebuilt = infer.build_parser().parse_args(['--modality', 'video', '--data', 'x.csv', '--checkpoint', 'w.pth', '--out', 'o'])
    assert (rebuilt.added_layers, rebuilt.embed_size) == (2, 1000) == (deeptune.defaults['added_layers'],
                                                                         deeptune.defaults['embed_size'])


def test_the_one_layer_probe_prints_its_plain_layout(capsys):
    model = build_video_model('vjepa2_tiny', 3, 1, 1000, True, 'cls', pooling='linear_probe')
    assert 'linear_probe head: pooled 24 -> output 3 (75 parameters).' in capsys.readouterr().out
    assert model.added_layers == 1


def test_old_weights_report_the_layout_they_loaded_into(tmp_path, capsys):
    """After the compatibility load the model says it has one added layer, so nothing reads a stale 2."""
    torch.manual_seed(0)
    old = HubVideoModel(3, 'vjepa2_tiny', 'linear_probe')
    rebuilt = build_video_model('vjepa2_tiny', 3, 2, 1000, True, 'cls', pooling='linear_probe')
    assert rebuilt.added_layers == 2
    rebuilt.load_state_dict(old.state_dict())
    assert rebuilt.added_layers == 1 and rebuilt.head.layout() == 'pooled 24 -> output 3'
