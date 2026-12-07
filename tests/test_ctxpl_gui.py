"""CtxPL port (C2): the desktop controls for --task localization and --localize, checked before launch, without torch.

Every flag of ``localization/config.py`` has a control (the coverage test in ``test_gui_coverage.py`` presses Start
with each one); these tests check the pre-launch checks and that the GUI side never imports torch.
"""
from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from desktop import cli_options as co
from desktop import config as gc

ROOT = Path(__file__).resolve().parents[1]


def test_every_localization_flag_has_a_control_with_the_cli_default():
    from localization.config import LOCALIZATION_ARG_NAMES, LOCALIZATION_CHOICES, LOCALIZATION_FLAGS
    specs = co.by_key(co.DEEPTUNE_OPTIONS)
    assert set(LOCALIZATION_ARG_NAMES) <= set(specs)
    for flag, _, default, _ in LOCALIZATION_FLAGS:
        assert specs[flag[2:]].default == default, flag
    for flag, choices, default, _ in LOCALIZATION_CHOICES:
        assert (specs[flag[2:]].default, tuple(specs[flag[2:]].choices)) == (default, choices), flag
    assert {'localize', 'localize_features'} <= set(co.by_key(co.INFER_OPTIONS))


def test_gui_side_imports_no_torch():
    code = ("import sys, desktop.cli_options, desktop.config, localization.config, localization.data, localization.proposals; "
            "sys.exit(int('torch' in sys.modules))")
    assert subprocess.run([sys.executable, '-c', code], cwd=ROOT).returncode == 0


def _run_cfg(tmp_path, **options):
    manifest = tmp_path / 'manifest.csv'
    pd.DataFrame({'video_id': ['a'], 'labels': ['jump'], 'split': ['train']}).to_csv(manifest, index=False)
    return replace(gc.RunConfig(modality='video', df=manifest, raw_data=False, out=tmp_path / 'out'), options=options)


def test_train_page_checks_localization_settings(tmp_path):
    stray = gc.validate_run(_run_cfg(tmp_path, hncp=True))
    assert any('only apply with Task = localization' in i for i in stray)
    missing = gc.validate_run(_run_cfg(tmp_path, task="localization"))
    assert any('needs the snippet features' in i for i in missing)
    ok = gc.validate_run(_run_cfg(tmp_path, task="localization", features=str(tmp_path), hncp=True))
    assert not any('localization' in i.lower() or 'parquet' in i.lower() for i in ok), ok
    argv = co.options_argv(co.DEEPTUNE_OPTIONS, {'task': 'localization', 'features': str(tmp_path), 'hncp': True, 'ctx_a': 0.8})
    assert argv[argv.index('--task') + 1] == 'localization' and '--hncp' in argv and argv[argv.index('--ctx_a') + 1] == '0.8'
    assert '--ctx_b' not in argv  # defaults are not sent


def _infer_cfg(tmp_path, checkpoint='w.pth', **options):
    data = tmp_path / 'clips'
    data.mkdir(exist_ok=True)
    return gc.InferenceConfig(modality='video', run_dir=tmp_path, checkpoint_path=tmp_path / checkpoint, data=data,
                              out=tmp_path / 'out', options=options)


def test_test_page_checks_localize_settings(tmp_path):
    issues = gc.validate_infer_config(_infer_cfg(tmp_path, localize_features=str(tmp_path)))
    assert any('only applies with "Localise actions"' in i for i in issues)
    issues = gc.validate_infer_config(_infer_cfg(tmp_path, 'ctxpl_checkpoint.pt'))
    assert any('tick "Localise actions' in i for i in issues)
    assert gc.validate_infer_config(_infer_cfg(tmp_path, 'ctxpl_checkpoint.pt', localize=True)) == []
    truth = tmp_path / 'gt.csv'
    truth.write_text('video-id,t-start,t-end,label\n', encoding='utf-8')
    assert gc.validate_infer_config(_infer_cfg(tmp_path, 'ctxpl_checkpoint.pt', localize=True, ground_truth=str(truth))) == []
    issues = gc.validate_infer_config(_infer_cfg(tmp_path, 'ctxpl_checkpoint.pt', localize=True, timeline=True))
    assert any('not both' in i for i in issues)
    issues = gc.validate_infer_config(_infer_cfg(tmp_path, 'ctxpl_checkpoint.pt', localize=True, explain=True))
    assert any('"Explain the first videos", not both' in i for i in issues)
    issues = gc.validate_infer_config(_infer_cfg(tmp_path, 'ctxpl_checkpoint.pt', localize=True, ground_truth=str(tmp_path / 'no.csv')))
    assert any('not found' in i for i in issues)


def test_results_reader_finds_a_localization_checkpoint(tmp_path):
    run = tmp_path / 'deeptune-x'
    (run / 'trainval_output_1').mkdir(parents=True)
    (run / 'trainval_output_1' / 'ctxpl_checkpoint.pt').write_bytes(b'')
    assert gc.read_run_results(run).checkpoint_path.name == 'ctxpl_checkpoint.pt'
