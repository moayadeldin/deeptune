"""extract_features.py --precision: bf16 autocast for the frozen backbone, recorded so it never mixes with fp32."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('av')

import extract_features as ef
from datasets.snippet_features import FeatureConfigError
from datasets.video_synth import translating_clip

SMALL = dict(model_version='dummy_video3d', feature_weights='none', snippet_frames=8, snippet_stride=8, batch_size=2,
             feature_input_size=32, device='cpu')


@pytest.fixture(scope='module')
def manifest(tmp_path_factory):
    folder = tmp_path_factory.mktemp('clips')
    paths = [translating_clip(folder / f'v{i}.mp4', n, 2, 0, size=32, seed=i) for i, n in enumerate((16, 24))]
    return pd.DataFrame({'videos': [str(p) for p in paths], 'labels': ['a', 'b'], 'video_id': [p.stem for p in paths]})


def _config(root):
    return json.loads((Path(root) / 'features.json').read_text())['streams']['rgb']


def _arrays(root):
    return {p.stem: np.load(p).astype(np.float32) for p in sorted((Path(root) / 'rgb').glob('*.npy'))}


def test_fp32_config_has_no_precision_key_so_old_folders_keep_their_hash(manifest, tmp_path):
    ef.extract_features(manifest, tmp_path / 'a', **SMALL)
    ef.extract_features(manifest, tmp_path / 'b', **SMALL, precision='fp32')
    assert 'precision' not in _config(tmp_path / 'a')['config']
    assert _config(tmp_path / 'a')['config_hash'] == _config(tmp_path / 'b')['config_hash']


def test_bf16_is_recorded_and_changes_the_config_hash(manifest, tmp_path):
    ef.extract_features(manifest, tmp_path / 'fp32', **SMALL)
    report = ef.extract_features(manifest, tmp_path / 'bf16', **SMALL, precision='bf16')
    assert report.extracted['rgb'] == 2 and not report.failed
    assert _config(tmp_path / 'bf16')['config']['precision'] == 'bf16'
    assert _config(tmp_path / 'bf16')['config_hash'] != _config(tmp_path / 'fp32')['config_hash']


def test_bf16_really_runs_the_backbone_in_bfloat16(manifest, tmp_path):
    ef.extract_features(manifest, tmp_path / 'fp32', **SMALL)
    ef.extract_features(manifest, tmp_path / 'bf16', **SMALL, precision='bf16')
    full, half = _arrays(tmp_path / 'fp32'), _arrays(tmp_path / 'bf16')
    assert full.keys() == half.keys() and len(full) == 2
    for vid in full:
        assert full[vid].shape == half[vid].shape
        # bfloat16 keeps 8 mantissa bits: close to fp32, but not equal, or autocast never ran
        assert not np.array_equal(full[vid], half[vid])
        np.testing.assert_allclose(half[vid], full[vid], rtol=0.05, atol=0.05)


def test_bf16_into_an_fp32_folder_is_refused(manifest, tmp_path):
    ef.extract_features(manifest, tmp_path / 'f', **SMALL)
    with pytest.raises(FeatureConfigError):
        ef.extract_features(manifest, tmp_path / 'f', **SMALL, precision='bf16')


def test_unknown_precision_is_refused(manifest, tmp_path):
    with pytest.raises(ValueError, match='precision'):
        ef.extract_features(manifest, tmp_path / 'f', **SMALL, precision='fp16')


def test_cli_flag_reaches_the_folder_and_the_record(manifest, tmp_path):
    data = tmp_path / 'm.parquet'
    manifest.to_parquet(data, index=False)
    out = tmp_path / 'cli'
    code = ef.main(['--data', str(data), '--out', str(out), '--model_version', 'dummy_video3d', '--feature_weights', 'none',
                    '--snippet_frames', '8', '--batch_size', '2', '--feature_input_size', '32', '--precision', 'bf16'])
    assert code == 0
    assert _config(out)['config']['precision'] == 'bf16'
    assert json.loads((out / 'cli_arguments.json').read_text())['precision'] == 'bf16'
