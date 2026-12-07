"""CtxPL port (C2): ``deeptune.py --task localization`` and ``infer.py --localize`` end to end on CPU, and the flag checks.

Tiny data: 12 cached videos of 24 snippets (4 + 3 wide), a few iterations; for ``--localize`` three 32x32 clips through
the dummy 3D backbone. These check the plumbing and the files, not accuracy.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from test_ctxpl_data import CLASSES, synthetic_task

SMALL_RUN = ['--max_iter', '4', '--eval_interval', '2', '--max_seqlen', '16', '--num_similar', '1', '--batch_size', '4']


def _run_dir(out: Path) -> Path:
    (run,) = [p for p in out.iterdir() if p.is_dir() and p.name.startswith('deeptune-')]
    return run


def _only(folder: Path, prefix: str) -> Path:
    (path,) = [p for p in folder.iterdir() if p.name.startswith(prefix)]
    return path


def test_deeptune_task_localization_trains_saves_and_writes_part_a_outputs(tmp_path):
    import deeptune
    root, manifest, gt = synthetic_task(tmp_path)
    out = tmp_path / 'out'
    deeptune.main(['--modality', 'video', '--task', 'localization', '--df', str(manifest), '--features', str(root),
                   '--loc_ground_truth', str(gt), '--out', str(out), '--hncp', '--ctx_a', '0.8', '--ctx_b', '0.2',
                   '--fixed-seed', *SMALL_RUN])
    run = _run_dir(out)
    train_dir, split_dir, test_dir = _only(run, 'trainval_output'), _only(run, 'data_splits'), _only(run, 'test_output')
    recorded = json.loads((train_dir / 'cli_arguments.json').read_text(encoding='utf-8'))
    assert recorded['task'] == 'localization' and recorded['hncp'] is True
    assert (recorded['ctx_a'], recorded['ctx_b'], recorded['use_snippet_uncertainty']) == (0.8, 0.2, 'on')
    ckpt = torch.load(train_dir / 'ctxpl_checkpoint.pt', map_location='cpu', weights_only=False)
    assert ckpt['format'] == 'deeptune-ctxpl-1' and ckpt['classes'] == list(CLASSES)
    assert (ckpt['d_rgb'], ckpt['d_motion']) == (4, 3)
    assert ckpt['prototypes']['settings']['hncp'] is True and ckpt['prototypes']['settings']['ctx_a'] == 0.8
    assert set(ckpt['model_state_dict']) >= {'vAttn.bit_wise_attn.0.weight', 'classifier.4.weight', 'prototype_counts'}
    assert ckpt['settings']['learning_rate'] == 5e-5  # the paper's rate when --learning_rate is not given
    splits = pd.read_csv(split_dir / 'splits.csv')
    assert set(splits['split']) == {'train', 'val', 'test'}  # a val group was carved from train
    log = pd.read_csv(train_dir / 'training_log.csv')
    assert log['iteration'].tolist() == [2, 3] and 'prototype_attraction_repulsion_loss' in log.columns
    segments = pd.read_csv(test_dir / 'segments.csv')
    assert list(segments.columns) == ['video-id', 't-start', 't-end', 'label', 'score']
    assert set(segments['video-id']) <= set(splits.loc[splits['split'] == 'test', 'video_id'])
    metrics = json.loads((test_dir / 'localization_metrics.json').read_text(encoding='utf-8'))
    assert set(metrics['detection_map']['map_per_threshold']) == {f'{t / 10:.1f}' for t in range(1, 10)}
    assert 'mean_seconds' in metrics['boundary_error'] and 'reference_units_detection_map' in metrics
    for vid in splits.loc[splits['split'] == 'test', 'video_id']:
        seg = json.loads((test_dir / 'timeline' / vid / 'segments.json').read_text(encoding='utf-8'))
        assert seg['duration_sec'] == pytest.approx((23 * 4 + 8) / 10)  # from the sidecar: 10 fps, stride 4, 8 frames
        assert len(pd.read_csv(test_dir / 'timeline' / vid / 'timeline.csv')) == 24


def test_pretrained_checkpoint_with_zero_iterations_only_evaluates(tmp_path):
    import deeptune
    from localization.model import CtxPLHead
    root, manifest, gt = synthetic_task(tmp_path, n_train=4, n_test=2)
    head = CtxPLHead(2, 4, 3)
    torch.save(head.state_dict(), tmp_path / 'bare.pkl')  # a bare state_dict, like the released best_CTXPL.pkl
    out = tmp_path / 'out'
    deeptune.main(['--modality', 'video', '--task', 'localization', '--df', str(manifest), '--features', str(root),
                   '--loc_ground_truth', str(gt), '--out', str(out), '--pretrained_ckpt', str(tmp_path / 'bare.pkl'),
                   '--max_iter', '0'])
    train_dir = _only(_run_dir(out), 'trainval_output')
    saved = torch.load(train_dir / 'ctxpl_checkpoint.pt', map_location='cpu', weights_only=False)
    for key, value in head.state_dict().items():
        assert torch.equal(saved['model_state_dict'][key], value)
    assert not (train_dir / 'training_log.csv').exists()
    assert (_only(_run_dir(out), 'test_output') / 'full_metrics.json').is_file()


@pytest.mark.parametrize('extra, message', [
    (['--hncp'], '--hncp only apply with --task localization'),
    (['--task', 'localization'], 'needs --features'),
    (['--task', 'localization', '--features', 'f', '--num_similar', '3', '--batch_size', '4'], 'cannot hold --num_similar 3'),
    (['--task', 'localization', '--features', 'f', '--ctx_tau', '0'], '--ctx_tau must be above 0'),
    (['--task', 'localization', '--features', 'f', '--prototype_update', 'nearest'], "invalid choice: 'nearest'"),
])
def test_deeptune_refuses_bad_localization_flags(tmp_path, capsys, extra, message):
    import deeptune
    manifest = tmp_path / 'm.csv'
    pd.DataFrame({'video_id': ['a'], 'labels': ['jump'], 'split': ['train']}).to_csv(manifest, index=False)
    with pytest.raises(SystemExit):
        deeptune.main(['--modality', 'video', '--df', str(manifest), '--out', str(tmp_path / 'out'), *extra])
    captured = capsys.readouterr()
    assert message in captured.out + captured.err


# ---------------------------------------------------------------------------------------------------------------------
# infer.py --localize
# ---------------------------------------------------------------------------------------------------------------------
EXTRACT = dict(model_version='dummy_video3d', motion_backbone='dummy_video3d', feature_weights='none', snippet_frames=8,
               snippet_stride=4, batch_size=2, feature_input_size=32)


@pytest.fixture(scope='module')
def trained_from_clips(tmp_path_factory):
    """Six clips, features through the dummy backbone, a 3-iteration localisation run: (clips folder, run dir)."""
    pytest.importorskip('av')
    import deeptune
    import extract_features as ef
    from datasets.video_synth import translating_clip
    tmp = tmp_path_factory.mktemp('ctxpl_clips')
    clips = tmp / 'clips'
    clips.mkdir()
    paths = [translating_clip(clips / f'c{i}.mp4', 24, 2, 0, size=32, seed=i) for i in range(6)]
    rows = pd.DataFrame({'videos': [str(p) for p in paths], 'video_id': [p.stem for p in paths],
                         'labels': ['jump', 'wave'] * 3, 'split': ['train'] * 4 + ['test'] * 2, 'group': [p.stem for p in paths]})
    ef.extract_features(rows, tmp / 'features', streams=('rgb', 'motion'), **EXTRACT,
                        record_arguments={**EXTRACT, 'streams': ['rgb', 'motion']})
    manifest = tmp / 'manifest.csv'
    rows.drop(columns='videos').to_csv(manifest, index=False)
    deeptune.main(['--modality', 'video', '--task', 'localization', '--df', str(manifest), '--features', str(tmp / 'features'),
                   '--out', str(tmp / 'out'), '--loc_val_fraction', '0', '--max_iter', '3', '--eval_interval', '2',
                   '--max_seqlen', '8', '--num_similar', '1', '--batch_size', '2'])
    return clips, _run_dir(tmp / 'out')


def test_infer_localize_extracts_features_and_writes_segments(tmp_path, trained_from_clips):
    import infer
    clips, run = trained_from_clips
    ckpt = _only(run, 'trainval_output') / 'ctxpl_checkpoint.pt'
    truth = tmp_path / 'gt.csv'
    pd.DataFrame({'video-id': ['c0'], 't-start': [0.0], 't-end': [0.4], 'label': ['jump']}).to_csv(truth, index=False)
    out = tmp_path / 'pred'
    assert infer.main(['--modality', 'video', '--checkpoint', str(ckpt), '--data', str(clips), '--out', str(out), '--localize',
                       '--ground_truth', str(truth)]) == 0
    assert sorted(p.stem for p in (out / 'features' / 'rgb').glob('*.npy')) == [f'c{i}' for i in range(6)]
    assert list(pd.read_csv(out / 'segments.csv').columns) == ['video-id', 't-start', 't-end', 'label', 'score']
    run_record = json.loads((out / 'timeline_run.json').read_text(encoding='utf-8'))
    assert len(run_record['videos']) == 6
    assert (out / 'timeline' / 'c3' / 'timeline.csv').is_file() and (out / 'timeline_metrics.json').is_file()
    # a second call with that feature folder reuses it
    assert infer.main(['--modality', 'video', '--checkpoint', str(ckpt), '--data', str(clips), '--out', str(tmp_path / 'again'),
                       '--localize', '--localize_features', str(out / 'features')]) == 0
    assert not (tmp_path / 'again' / 'features').exists()


def test_infer_refuses_a_localization_run_without_localize(tmp_path, trained_from_clips, capsys):
    import infer
    clips, run = trained_from_clips
    ckpt = _only(run, 'trainval_output') / 'ctxpl_checkpoint.pt'
    with pytest.raises(SystemExit):
        infer.main(['--modality', 'video', '--checkpoint', str(ckpt), '--data', str(clips), '--out', str(tmp_path / 'p')])
    assert 'add --localize' in capsys.readouterr().err


def test_infer_localize_flag_checks(tmp_path, capsys):
    import infer
    with pytest.raises(SystemExit):
        infer.main(['--modality', 'video', '--checkpoint', str(tmp_path), '--data', str(tmp_path), '--out', str(tmp_path / 'o'),
                    '--localize_features', str(tmp_path)])
    assert '--localize_features only applies with --localize' in capsys.readouterr().err
    with pytest.raises(SystemExit):
        infer.main(['--modality', 'video', '--checkpoint', str(tmp_path), '--data', str(tmp_path), '--out', str(tmp_path / 'o'),
                    '--localize', '--timeline'])
    assert 'two different analyses' in capsys.readouterr().err
    # --explain would otherwise be skipped without a word: the localisation path returns before the explain step
    with pytest.raises(SystemExit):
        infer.main(['--modality', 'video', '--checkpoint', str(tmp_path), '--data', str(tmp_path), '--out', str(tmp_path / 'o'),
                    '--localize', '--explain'])
    assert 'Choose --localize or --explain' in capsys.readouterr().err


def test_synthetic_script_runs_both_tasks_with_and_without_context(tmp_path):
    """scripts/ctxpl_synthetic.py end to end at toy size (dummy backbone, 2 iterations): the files and the report."""
    pytest.importorskip('av')
    import importlib.util
    spec = importlib.util.spec_from_file_location('ctxpl_synthetic', Path(__file__).resolve().parents[1] / 'scripts' / 'ctxpl_synthetic.py')
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / 'exp'
    assert script.main(['--out', str(out), '--model', 'dummy_video3d', '--feature_weights', 'none', '--feature_input_size', '32',
                        '--n_videos', '8', '--scene_clips', '8', '4', '6', '--max_iter', '2', '--eval_interval', '1',
                        '--extra', '--batch_size', '6', '--num_similar', '1']) == 0
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert set(report['tasks']) == {'untrimmed', 'scene_bias'}
    for task, rec in report['tasks'].items():
        assert set(rec['variants']) == {'context', 'no_context'}
        for variant in rec['variants'].values():
            assert 'classification_map' in variant['metrics']
        assert ('detection_map' in rec['variants']['context']['metrics']) == (task == 'untrimmed')
    flags = json.loads(next((out / 'untrimmed' / 'runs' / 'no_context').glob('deeptune-*/trainval_output_*/cli_arguments.json'))
                       .read_text(encoding='utf-8'))
    assert flags['no_context_protos'] is True
    assert '| context |' in (out / 'report.md').read_text(encoding='utf-8')
