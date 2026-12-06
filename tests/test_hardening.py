"""H1 hardening pass: one section per backlog item."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

pytest.importorskip('av')


# --- 1. the saved arguments describe the head the weights have -------------------------------------------------------
def test_a_run_without_head_flags_records_the_head_it_trained(tmp_path, small_pipeline):
    import deeptune
    from tests.test_video_pipeline_e2e import _clips
    manifest = tmp_path / 'clips.csv'
    _clips(tmp_path).to_csv(manifest, index=False)
    deeptune.main(['--modality', 'video', '--out', str(tmp_path / 'out'), '--model_version', 'dummy_video3d',
                   '--num_epochs', '1', '--batch_size', '4', '--num_frames', '2', '--fixed-seed',
                   '--df', str(manifest), '--raw-data'])
    folder = next((tmp_path / 'out').glob('deeptune-*/trainval_output_*'))
    recorded = json.loads((folder / 'cli_arguments.json').read_text(encoding='utf-8'))
    weights = torch.load(folder / 'model_weights.pth', map_location='cpu', weights_only=True)
    from handlers.head_record import recorded_head
    assert recorded['added_layers'] is None and recorded['embed_size'] is None  # the flags as given (V-066 contract)
    assert recorded['effective_added_layers'] == 2 and recorded['effective_embed_size'] == 1000
    fc1 = next(v for k, v in weights.items() if k.endswith('fc1.weight'))
    assert fc1.shape[0] == recorded_head(recorded)[1] == recorded['effective_embed_size']


def test_given_head_flags_are_kept_and_the_reader_prefers_them(tmp_path):
    from cli import DeepTuneVisionOptions, RunType
    from handlers.head_record import recorded_head
    args = DeepTuneVisionOptions(RunType.ONECALL, args=['--modality', 'video', '--df', 'x', '--out', str(tmp_path),
                                                        '--added_layers', '1'])
    args.record_effective_head(1, 1000)
    assert args.added_layers == 1 and args.embed_size is None and args.effective_embed_size is None
    assert recorded_head(args.to_dict())[0] == 1
    args = DeepTuneVisionOptions(RunType.ONECALL, args=['--modality', 'video', '--df', 'x', '--out', str(tmp_path),
                                                        '--embed_size', '64'])
    args.record_effective_head(2, 64)
    assert recorded_head(args.to_dict()) == (2, 64)
    assert recorded_head({}) == (2, 1000)  # a run made before H1: the defaults
    assert recorded_head({'added_layers': None, 'effective_added_layers': 1, 'effective_embed_size': None}) == (1, 1000)


@pytest.fixture()
def small_pipeline(monkeypatch):
    import desktop.config as config
    import embed.video.embed as embed_mod
    import evaluators.video.evaluate as eval_mod
    import inference.video as infer_mod
    import trainers.video.train as train_mod
    from tests.test_video_pipeline_e2e import SMALL
    for module in (train_mod, eval_mod, embed_mod, infer_mod):
        monkeypatch.setattr(module, 'transformations', SMALL)
    versions = dict(config.MODEL_VERSIONS_BY_MODALITY)
    versions['video'] = [*versions['video'], 'dummy_video3d']
    monkeypatch.setattr(config, 'MODEL_VERSIONS_BY_MODALITY', versions)


# --- 2. a wrong ground-truth file is refused before any window is scored ---------------------------------------------
def _two_videos(tmp_path):
    from datasets.video_synth import translating_clip
    return [str(translating_clip(tmp_path / f'v{i}.mp4', 20, 1, 0, size=32, seed=i)) for i in range(2)]


def _counting_scorer():
    import numpy as np
    calls = []

    def score_rows(frame):
        calls.append(len(frame))
        return np.tile([0.7, 0.3], (len(frame), 1))
    score_rows.calls = calls
    return score_rows


@pytest.mark.parametrize('rows, message', [
    ([{'video-id': 'other', 't-start': 0.1, 't-end': 0.5, 'label': 'jump'}], 'no row matches'),
    ([{'video-id': 'v0', 't-start': 0.1, 't-end': 0.5, 'label': 'swim'}], 'every class would score 0'),
    ([{'video-id': 'v0', 't-start': 0.5, 't-end': 0.1, 'label': 'jump'}], 'end before they start'),
])
def test_ground_truth_mistakes_stop_before_scoring(tmp_path, rows, message):
    from analysis.timeline import run_video_timelines
    videos = _two_videos(tmp_path)
    scorer = _counting_scorer()
    settings = dict(window_sec=0.4, stride_sec=0.2, smooth_windows=1, background=['bg'])
    with pytest.raises(ValueError, match=message):
        run_video_timelines(videos, tmp_path / 'out', ['bg', 'jump'], scorer, settings,
                            ground_truth=pd.DataFrame(rows), log=lambda *_: None)
    assert scorer.calls == []  # nothing was scored
    assert not (tmp_path / 'out').exists()


def test_missing_columns_and_partly_unknown_labels_and_uncovered_videos(tmp_path):
    from analysis.timeline import check_ground_truth, run_video_timelines
    videos = _two_videos(tmp_path)
    problems, _ = check_ground_truth(pd.DataFrame({'video-id': ['v0'], 'label': ['jump']}), videos, ['bg', 'jump'])
    assert problems and 'missing column' in problems[0]
    gt = pd.DataFrame([{'video-id': 'v0', 't-start': 0.1, 't-end': 0.5, 'label': 'jump'},
                       {'video-id': 'v0', 't-start': 0.5, 't-end': 0.7, 'label': 'swim'}])
    problems, notes = check_ground_truth(gt, videos, ['bg', 'jump'])
    assert not problems and any('swim' in n for n in notes) and any('v1' in n for n in notes)
    said = []
    record = run_video_timelines(videos, tmp_path / 'out', ['bg', 'jump'], _counting_scorer(),
                                 dict(window_sec=0.4, stride_sec=0.2, smooth_windows=1, background=['bg']),
                                 ground_truth=gt, log=said.append)
    assert 'metrics' in record and any('WARNING' in s and 'swim' in s for s in said)


def test_ground_truth_matched_by_path_column(tmp_path):
    from analysis.timeline import check_ground_truth
    videos = _two_videos(tmp_path)
    gt = pd.DataFrame({'video': [videos[1]], 'video-id': ['whatever'], 't-start': [0.1], 't-end': [0.4], 'label': ['jump']})
    problems, notes = check_ground_truth(gt, videos, ['bg', 'jump'])
    assert not problems and any('v0' in n for n in notes)


def test_infer_timeline_reports_a_bad_ground_truth_as_a_clean_error(tmp_path, monkeypatch):
    import infer
    import analysis.timeline as tl

    def fake_run(videos, out, class_names, score_rows, settings, backend='auto', ground_truth=None, log=print):
        raise ValueError('--ground_truth: no row matches the analysed videos')
    monkeypatch.setattr(tl, 'run_video_timelines', fake_run)
    import argparse
    args = argparse.Namespace(num_classes=2, background_label=[], window_sec=1.0, stride_sec=0.5, smooth_windows=1,
                              min_segment_sec=0.0, min_confidence=0.0, skip_static=None, timeline_motion='auto',
                              checkpoint=tmp_path / 'w.pth', model_version='dummy_video3d', num_frames=2, pooling='mean',
                              out=tmp_path, ground_truth=tmp_path / 'gt.csv')
    df = pd.DataFrame({'videos': [str(tmp_path / 'a.mp4')]})
    with pytest.raises(SystemExit, match='no row matches'):
        infer._run_timeline(args, df, {'bg': 0, 'jump': 1})


# --- 3. a trainable-parameter budget never overrides a rank the user gave --------------------------------------------
def _opts(tmp_path, *extra):
    from cli import DeepTuneVisionOptions, RunType
    return DeepTuneVisionOptions(RunType.ONECALL, args=['--modality', 'video', '--df', 'x', '--out', str(tmp_path),
                                                        *extra])


@pytest.mark.parametrize('extra, flag', [
    (['--model_version', 'r3d_18', '--use-peft', '--lora_rank', '8', '--trainable_params', '100k'], '--lora_rank'),
    (['--model_version', 'resnet18', '--use-peft', '--embed_size', '64', '--trainable_params', '100k'], '--embed_size'),
])
def test_budget_with_an_explicit_rank_is_refused(tmp_path, capsys, extra, flag):
    with pytest.raises(SystemExit):
        _opts(tmp_path, *extra)
    err = capsys.readouterr().err
    assert flag in err and '--trainable_params' in err


@pytest.mark.parametrize('extra', [
    ['--model_version', 'r3d_18', '--use-peft', '--trainable_params', '100k'],              # the budget picks the rank
    ['--model_version', 'r3d_18', '--use-peft', '--lora_rank', '8'],                        # the rank as given
    ['--model_version', 'r3d_18', '--use-peft', '--embed_size', '64', '--trainable_params', '100k'],  # head width only
    ['--model_version', 'resnet18', '--embed_size', '64', '--trainable_params', '100k'],    # no PEFT: head width
])
def test_budget_alone_or_rank_alone_still_works(tmp_path, extra):
    args = _opts(tmp_path, *extra)
    assert args.trainable_params == (100_000 if '--trainable_params' in extra else None)


def test_gui_leaves_embed_size_out_when_the_budget_picks_it_and_the_cli_accepts_the_result(tmp_path):
    from cli import DeepTuneVisionOptions, RunType
    from desktop.config import RunConfig, build_argv
    base = dict(df=tmp_path / 'clips.csv', out=tmp_path / 'out', use_peft=True, trainable_params='100k')
    frame = build_argv(RunConfig(modality='video', model_version='resnet18', **base))
    native = build_argv(RunConfig(modality='video', model_version='r3d_18', **base))
    images = build_argv(RunConfig(modality='images', model_version='resnet18', **base))
    assert '--embed_size' not in frame and '--embed_size' not in images and '--embed_size' in native
    no_budget = build_argv(RunConfig(modality='video', model_version='resnet18', df=base['df'], out=base['out'], use_peft=True))
    assert '--embed_size' in no_budget
    for argv in (frame, native):  # deeptune.py's parser accepts what the GUI sends
        DeepTuneVisionOptions(RunType.ONECALL, args=argv[argv.index('--modality'):] if '--modality' in argv else argv)


# --- 4. a resume never compares a stored best value of one metric with another -----------------------------------------
def test_resume_with_another_selection_metric_is_refused(tmp_path):
    from handlers.training_args import TrainingOptions
    from trainers.vision.trainer import CHECKPOINT_FILENAME
    from tests.training.test_training_basics import make_trainer
    make_trainer(tmp_path / 'a', TrainingOptions(checkpoint_every=1, select_best=True, selection_metric='val_loss'),
                 epochs=1).train()
    checkpoint = str(tmp_path / 'a' / CHECKPOINT_FILENAME)
    with pytest.raises(ValueError, match='selection_metric'):
        make_trainer(tmp_path / 'b', TrainingOptions(resume=checkpoint, select_best=True,
                                                     selection_metric='val_accuracy'), epochs=2).train()
    same = make_trainer(tmp_path / 'c', TrainingOptions(resume=checkpoint, select_best=True, selection_metric='val_loss'),
                        epochs=2)
    same.train()
    assert same.completed_epochs == 2


# --- 5. labelling: background gaps, window cutting, export record, one-frame tolerance, moved projects, load checks ----
@pytest.fixture
def label_project(tmp_path):
    from analysis import labelling as lb
    from tests.test_video_search import write_video
    d = tmp_path / 'proj'
    d.mkdir()
    clips = [write_video(d / f'{n}.mp4', [('red', 4), ('blue', 4)]) for n in ('kitchen', 'garden', 'street')]  # 8 s, 10 fps
    p = lb.LabelProject(path=d / 'labels.json')
    p.add_videos(clips, duration_of=lb.video_duration, frame_sec_of=lb.video_frame_sec)
    return p, clips


def test_fully_labelled_videos_export_their_gaps_as_background(label_project, tmp_path):
    p, (a, b, c) = label_project
    p.add_segment(a, 1.0, 3.0, 'stir')
    p.add_segment(a, 3.2, 6.0, 'chop')  # the 0.2 s gap is below MIN_GAP_SEC
    p.add_segment(b, 2.0, 4.0, 'dig')
    p.add_segment(c, 0.0, 2.0, 'walk')
    p.set_fully_labelled(a, True)
    p.set_fully_labelled(c, True)
    p.set_held_out(c, True)  # held out: nothing of it goes to training, gaps included
    out = p.export_manifest(tmp_path / 'e' / 'list.csv', background_label='Background')
    rows = pd.read_csv(out)
    bg = rows[rows['labels'] == 'Background']
    assert sorted(zip(bg['start_sec'], bg['end_sec'])) == [(0.0, 1.0), (6.0, 8.0)]
    assert set(bg['videos']) == {str(a)}  # garden is not marked fully labelled, street is held out
    record = json.loads(out.with_suffix('.export.json').read_text(encoding='utf-8'))
    assert record['background']['rows'] == 2 and record['background']['seconds'] == pytest.approx(3.0)
    assert 'Background' not in set(pd.read_csv(p.export_ground_truth(tmp_path / 'e' / 'gt.csv'))['label'])
    assert 'Background' not in set(pd.read_csv(p.export_manifest(tmp_path / 'e' / 'plain.csv'))['labels'])


def test_a_fully_labelled_video_of_unknown_length_is_named_not_guessed(label_project, tmp_path):
    from analysis import labelling as lb
    p, (a, *_rest) = label_project
    p.add_segment(a, 1.0, 3.0, 'stir')
    p.set_fully_labelled(a, True)
    p.durations.pop(lb._key(a))
    out = p.export_manifest(tmp_path / 'list.csv', background_label='Background')
    record = json.loads(out.with_suffix('.export.json').read_text(encoding='utf-8'))
    assert record['background']['rows'] == 0 and record['background']['videos_without_length'] == [Path(a).name]


@pytest.mark.parametrize('start, end, window, expected', [
    (0.0, 4.8, 1.6, [(0.0, 1.6), (1.6, 3.2), (3.2, 4.8)]),
    (0.0, 4.0, 1.6, [(0.0, 1.6), (1.6, 3.2), (2.4, 4.0)]),  # 0.8 s left = half a window: one more, aligned to the end
    (0.0, 3.5, 1.6, [(0.0, 1.6), (1.6, 3.2)]),              # 0.3 s left: dropped
    (1.0, 2.0, 1.6, [(1.0, 2.0)]),                          # shorter than a window: whole
])
def test_long_segments_are_cut_into_windows(label_project, tmp_path, start, end, window, expected):
    p, (a, *_rest) = label_project
    p.add_segment(a, start, end, 'stir')
    out = p.export_manifest(tmp_path / 'list.csv', window_sec=window)
    rows = pd.read_csv(out)
    assert list(zip(rows['start_sec'], rows['end_sec'])) == expected
    record = json.loads(out.with_suffix('.export.json').read_text(encoding='utf-8'))
    assert record['window_sec'] == window
    assert record['clips_shorter_than_window'] == sum(1 for x, y in expected if y - x < window - 1e-6)
    with pytest.raises(ValueError, match='window'):
        p.export_manifest(tmp_path / 'bad.csv', window_sec=0)


def test_export_record_counts_what_came_from_model_proposals(label_project, tmp_path):
    p, (a, b, _c) = label_project
    p.add_segment(a, 1.0, 2.0, 'stir')
    seg = p.add_segment(b, 1.0, 2.0, 'dig', status='proposed', source='timeline:run1', score=0.9)
    p.accept(seg)
    p.add_segment(b, 3.0, 4.0, 'dig', status='proposed', source='search')  # not accepted: not exported
    record = json.loads(p.export_manifest(tmp_path / 'l.csv').with_suffix('.export.json').read_text(encoding='utf-8'))
    assert record['confirmed_segments'] == 2 and record['segments_from_model_proposals'] == 1
    assert record['share_from_model_proposals'] == 0.5
    assert record['per_label'] == {'dig': {'rows': 1, 'seconds': 1.0, 'videos': 1},
                                   'stir': {'rows': 1, 'seconds': 1.0, 'videos': 1}}


def test_segment_ends_get_one_frame_of_tolerance(label_project):
    from analysis import labelling as lb
    p, (a, b, _c) = label_project
    assert p.frame_secs[lb._key(a)] == pytest.approx(0.1)
    p.add_segment(a, 7.0, 8.08, 'stir')  # within one frame (0.1 s) of the 8 s end
    with pytest.raises(ValueError, match='after the video'):
        p.add_segment(b, 7.0, 8.15, 'dig')
    p.frame_secs.pop(lb._key(b))  # frame rate unknown: the 0.05 s floor
    with pytest.raises(ValueError, match='after the video'):
        p.add_segment(b, 7.0, 8.08, 'dig')


def test_a_moved_project_folder_keeps_its_videos_and_settings(label_project, tmp_path):
    import shutil
    from analysis import labelling as lb
    p, (a, b, _c) = label_project
    p.add_segment(a, 1.0, 2.0, 'stir')
    p.set_held_out(b, True)
    p.set_group(a, 'session1')
    p.set_fully_labelled(a, True)
    p.save()
    moved = tmp_path / 'elsewhere' / 'proj'
    shutil.copytree(p.path.parent, moved)
    shutil.rmtree(p.path.parent)
    q = lb.LabelProject.load(moved / 'labels.json')
    assert q.load_problems == []
    new_a, new_b = moved / Path(a).name, moved / Path(b).name
    assert [Path(v) for v in q.videos][:2] == [new_a, new_b]
    assert q.segments_of(new_a)[0].label == 'stir' and q.is_held_out(new_b) and q.is_fully_labelled(new_a)
    assert q.video_groups()[lb._key(new_a)] == 'session1'
    assert q.durations[lb._key(new_a)] == pytest.approx(8.0, abs=0.2)


def test_loading_reports_bad_entries_instead_of_failing(tmp_path):
    from analysis import labelling as lb
    from tests.test_video_search import write_video
    v = write_video(tmp_path / 'v.mp4', [('red', 2)])
    data = {'format_version': 1, 'videos': [str(v), str(tmp_path / 'gone.mp4')], 'labels': ['a'],
            'durations': {lb._key(v): 2.0, 'x': 'not a number'},
            'segments': [{'video': str(v), 'start_sec': 0.0, 'end_sec': 1.0, 'label': 'a'},
                         {'video': str(v), 'start_sec': 0.5, 'end_sec': 1.5, 'label': 'b'},  # overlaps
                         {'video': str(v), 'start_sec': 'soon', 'end_sec': 1.0, 'label': 'a'},  # unreadable
                         {'video': str(v), 'start_sec': 1.0, 'end_sec': 1.2, 'label': 'a', 'colour': 'red'}]}
    path = tmp_path / 'p.json'
    path.write_text(json.dumps(data), encoding='utf-8')
    q = lb.LabelProject.load(path)
    text = ' | '.join(q.load_problems)
    assert 'overlaps' in text and 'could not be read' in text and 'not found on disk' in text and 'gone.mp4' in text
    assert 'not a positive number' in text
    assert len(q.segments) == 3 and 'b' in q.labels  # kept, so nothing the user marked is lost
    path.write_text(json.dumps({'format_version': 1, 'videos': 'v.mp4'}), encoding='utf-8')
    with pytest.raises(ValueError, match='must be a list'):
        lb.LabelProject.load(path)
    path.write_text('{not json', encoding='utf-8')
    with pytest.raises(ValueError, match='not JSON'):
        lb.LabelProject.load(path)


def test_gui_fully_labelled_background_window_and_export_notes(tmp_path, monkeypatch):
    from tests.test_desktop_label import _mark, _open, _press
    from tests.test_video_search import write_video
    from desktop import app, label_page as page
    d = tmp_path / 'clips'
    d.mkdir()
    for name in ('kitchen', 'garden'):
        write_video(d / f'{name}.mp4', [('red', 3), ('blue', 3)])  # 6 s
    monkeypatch.setattr(app, 'SESSION_PATH', tmp_path / 'session.json')
    dpg = app.dpg
    dpg.create_context()
    app.build_ui()
    try:
        _open(dpg, page, tmp_path / 'p.json', d)
        video = page._video
        assert page._project.frame_secs  # frame lengths recorded when videos are added
        _mark(dpg, page, monkeypatch, 1.0, 4.2, 'stir')
        dpg.set_value('label_fully_labelled', True)
        _press(dpg, 'label_fully_labelled')
        assert page._project.is_fully_labelled(video) and 'gaps export' in dpg.get_value('label_message')
        page.on_video_chosen('label_video_list', page._video_names()[1])
        assert not dpg.get_value('label_fully_labelled')
        _mark(dpg, page, monkeypatch, 0.5, 1.5, 'dig')
        page.on_video_chosen('label_video_list', page._video_names()[0])
        assert dpg.get_value('label_fully_labelled')
        dpg.set_value('label_window_input', 1.6)
        dpg.set_value('label_export_input', str(tmp_path / 'out'))
        _press(dpg, 'label_export_button')
        rows = pd.read_csv(tmp_path / 'out' / 'training_list.csv')
        stir = rows[rows['labels'] == 'stir']
        assert list(zip(stir['start_sec'], stir['end_sec'])) == [(1.0, 2.6), (2.6, 4.2)]
        bg = rows[rows['labels'] == 'Background']
        assert set(bg['videos']) == {video} and len(bg) >= 2  # 0-1 s and 4.2-6 s (cut to 1.6 s clips)
        assert 'shorter than the window' in dpg.get_value('label_message')
        assert (tmp_path / 'out' / 'training_list.export.json').is_file()
    finally:
        page.shutdown()
        dpg.destroy_context()


def test_gui_opens_a_project_with_problems_and_says_what_they_are(tmp_path, monkeypatch):
    from tests.test_desktop_label import _press
    from desktop import app, label_page as page
    path = tmp_path / 'p.json'
    path.write_text(json.dumps({'format_version': 1, 'videos': [str(tmp_path / 'gone.mp4')], 'labels': [],
                                'segments': []}), encoding='utf-8')
    monkeypatch.setattr(app, 'SESSION_PATH', tmp_path / 'session.json')
    dpg = app.dpg
    dpg.create_context()
    app.build_ui()
    try:
        dpg.set_value('label_project_input', str(path))
        _press(dpg, 'label_open_button')
        assert page._project is not None and 'not found on disk' in dpg.get_value('label_message')
    finally:
        page.shutdown()
        dpg.destroy_context()


# --- 6. search: the true video length, failure notes pruned, a reused results folder starts clean ---------------------
def test_search_index_records_the_video_length_not_the_last_sample_plus_a_period(tmp_path):
    from analysis import video_search as vs
    from tests.test_video_search import ColourEmbedder, write_video
    v = write_video(tmp_path / 'short.mp4', [('red', 3.3)])  # 33 frames at 10 fps; samples at 0, 1, 2, 3 s
    times, _emb, duration = vs.embed_video(v, ColourEmbedder(), 1.0)
    assert len(times) == 4
    assert duration == pytest.approx(3.3, abs=0.02)  # was 4.0: the last sample (3 s) plus one sampling period


def test_failure_notes_of_files_that_are_gone_are_pruned(tmp_path):
    from analysis import video_search as vs
    from tests.test_video_search import ColourEmbedder, write_video
    bad = tmp_path / 'broken.mp4'
    bad.write_bytes(b'not a video')
    good = write_video(tmp_path / 'ok.mp4', [('red', 2)])
    index = vs.SearchIndex.open_or_create(tmp_path / 'index', ColourEmbedder().info(), 1.0)
    summary = vs.build_index([good, bad], index, ColourEmbedder(), log=lambda *_: None)
    assert summary['failed'] == 1 and str(bad.resolve()) in index.meta['failed']
    bad.unlink()
    vs.build_index([good], index, ColourEmbedder(), log=lambda *_: None)
    assert index.meta['failed'] == {}
    assert vs.SearchIndex.open(tmp_path / 'index').meta['failed'] == {}


def test_a_reused_results_folder_shows_only_the_new_run(tmp_path):
    import search_videos
    idx, other_idx = tmp_path / 'idx', tmp_path / 'other_idx'
    out = tmp_path / 'results'

    def fill(labels_index):
        (out / 'thumbnails').mkdir(parents=True, exist_ok=True)
        (out / 'search_results.csv').write_text('old', encoding='utf-8')
        (out / 'search_results.json').write_text(json.dumps({'index': str(idx)}), encoding='utf-8')
        (out / 'labels.csv').write_text('old', encoding='utf-8')
        (out / 'labels.json').write_text(json.dumps({'index': str(labels_index)}), encoding='utf-8')
        (out / 'thumbnails' / '001_old.jpg').write_bytes(b'x')
        (out / 'notes.txt').write_text('mine', encoding='utf-8')  # not ours: always kept
        (out / 'thumbnails' / 'cover.jpg').write_bytes(b'x')

    def left():
        return sorted(str(p.relative_to(out)).replace('\\', '/') for p in out.rglob('*') if p.is_file())
    fill(labels_index=idx)  # a new search of the same index: the old search goes, the labels of this index stay
    assert search_videos.clear_previous_results(out, 'search', idx) == 3
    assert left() == ['labels.csv', 'labels.json', 'notes.txt', 'thumbnails/cover.jpg']
    fill(labels_index=other_idx)  # labels made from another index: they go too
    assert search_videos.clear_previous_results(out, 'search', idx) == 5
    assert left() == ['notes.txt', 'thumbnails/cover.jpg']
    fill(labels_index=idx)  # a new labelling of the same index keeps the search and its pictures
    assert search_videos.clear_previous_results(out, 'labels', idx) == 2
    assert 'search_results.json' in left() and 'thumbnails/001_old.jpg' in left()


# --- 7. feature cache: same size and time but new content; arrays with no or a wrong sidecar ------------------------
def _same_size_same_time_rewrite(path: Path, other: Path) -> None:
    """Make ``path`` hold ``other``'s bytes (same length) and keep ``path``'s size and modification time."""
    import os
    st = path.stat()
    data = other.read_bytes()
    assert len(data) == st.st_size
    path.write_bytes(data)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def _raw_clip(path: Path, seed: int) -> Path:
    """An uncompressed clip: two of them with the same frame size and count have exactly the same file size."""
    import numpy as np
    from datasets.video_synth import write_clip
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [np.random.default_rng(seed * 100 + i).integers(0, 255, (32, 32, 3), dtype=np.uint8) for i in range(16)]
    return write_clip(path, frames, codec='rawvideo', pix_fmt='bgr24')


def test_a_video_rewritten_with_the_same_size_and_time_is_extracted_again(tmp_path):
    import extract_features as ef
    from datasets.video_io import source_fingerprint
    from tests.test_snippet_features import SMALL, _manifest
    a = _raw_clip(tmp_path / 'a.avi', 0)
    b = _raw_clip(tmp_path / 'spare' / 'a.avi', 7)  # other pixels, same size
    assert ef.extract_features(_manifest([a]), tmp_path / 'f', **SMALL).extracted['rgb'] == 1
    before = source_fingerprint(a)
    _same_size_same_time_rewrite(a, b)
    assert source_fingerprint(a) == before  # the cheap key cannot see it
    second = ef.extract_features(_manifest([a]), tmp_path / 'f', **SMALL)
    assert second.extracted['rgb'] == 1 and second.skipped['rgb'] == 0
    assert ef.extract_features(_manifest([a]), tmp_path / 'f', **SMALL).extracted['rgb'] == 0  # unchanged: skipped


def test_an_old_sidecar_without_the_content_hash_is_still_reused(tmp_path):
    import extract_features as ef
    from datasets.video_synth import translating_clip
    from tests.test_snippet_features import SMALL, _manifest
    a = translating_clip(tmp_path / 'a.mp4', 16, 2, 0, size=32, seed=0)
    ef.extract_features(_manifest([a]), tmp_path / 'f', **SMALL)
    side = tmp_path / 'f' / 'rgb' / 'a.json'
    data = json.loads(side.read_text(encoding='utf-8'))
    data.pop('source_sample_hash')
    side.write_text(json.dumps(data), encoding='utf-8')
    assert ef.extract_features(_manifest([a]), tmp_path / 'f', **SMALL).extracted['rgb'] == 0


def test_arrays_without_a_matching_sidecar_are_refused(tmp_path):
    import numpy as np
    import extract_features as ef
    from datasets.snippet_features import load_snippet_features
    from datasets.video_synth import translating_clip
    from tests.test_snippet_features import SMALL, _manifest
    a = translating_clip(tmp_path / 'a.mp4', 16, 2, 0, size=32, seed=0)
    ef.extract_features(_manifest([a]), tmp_path / 'f', **SMALL)
    assert len(load_snippet_features(tmp_path / 'f', 'a').features) > 0
    arr = tmp_path / 'f' / 'rgb' / 'a.npy'
    np.save(arr, np.zeros((1, 4), np.float16))  # replaced: the sidecar describes another shape
    with pytest.raises(ValueError, match='shape'):
        load_snippet_features(tmp_path / 'f', 'a')
    (tmp_path / 'f' / 'rgb' / 'a.json').unlink()  # an unfinished write: the array is there, the sidecar is not
    (tmp_path / 'f' / 'rgb' / 'b.json').write_text('{}', encoding='utf-8')  # keeps the stream listed
    with pytest.raises((ValueError, FileNotFoundError), match='sidecar|no extracted'):
        load_snippet_features(tmp_path / 'f', 'a')


# --- 8. hub models: the recorded head is the built one; a LoRA rank that falls back says so -------------------------
def test_the_trainer_records_the_head_the_model_reports(tmp_path, small_pipeline, monkeypatch):
    import deeptune
    import trainers.video.train as train_mod
    from tests.test_video_pipeline_e2e import _clips
    real = train_mod.build_training_model

    def reporting_one_layer(*a, **k):  # like a hub model built without the embedding layer
        model = real(*a, **k)
        model.added_layers = 1
        return model
    monkeypatch.setattr(train_mod, 'build_training_model', reporting_one_layer)
    manifest = tmp_path / 'clips.csv'
    _clips(tmp_path).to_csv(manifest, index=False)
    deeptune.main(['--modality', 'video', '--out', str(tmp_path / 'out'), '--model_version', 'dummy_video3d',
                   '--num_epochs', '1', '--batch_size', '4', '--num_frames', '2', '--fixed-seed',
                   '--df', str(manifest), '--raw-data'])
    folder = next((tmp_path / 'out').glob('deeptune-*/trainval_output_*'))
    recorded = json.loads((folder / 'cli_arguments.json').read_text(encoding='utf-8'))
    assert recorded['effective_added_layers'] == 1 and recorded['effective_embed_size'] is None  # not 2 / 1000


def test_hub_lora_without_a_rank_says_it_falls_back_to_embed_size(monkeypatch, capsys):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    from src.video.hub_backbones import HubVideoModel
    model = HubVideoModel(3, 'vjepa2_tiny', use_peft=True, lora_rank=None, embedding_layer_size=8, added_layers=2)
    assert model.lora_rank == 8 and 'no LoRA rank given' in capsys.readouterr().out
    model = HubVideoModel(3, 'vjepa2_tiny', use_peft=True, lora_rank=4, embedding_layer_size=8, added_layers=2)
    assert model.lora_rank == 4 and 'no LoRA rank given' not in capsys.readouterr().out


def test_deeptune_records_lora_rank_16_for_a_hub_model_without_the_flag(tmp_path):
    from cli import DEFAULT_LORA_RANK, DeepTuneVisionOptions, RunType
    args = DeepTuneVisionOptions(RunType.ONECALL, args=['--modality', 'video', '--df', 'x', '--out', str(tmp_path),
                                                        '--model_version', 'vjepa2_tiny', '--use-peft'])
    assert args.lora_rank == DEFAULT_LORA_RANK


# --- 9. a tool that writes into another run's folder never replaces that run's desktop-run.json -----------------------
def test_tools_writing_into_another_runs_folder_keep_their_record_apart(tmp_path, monkeypatch):
    import queue
    from desktop import runner, tools
    assert tools.run_record_name(tools.ToolConfig('abstention_fit', {})) == 'desktop-run-abstention_fit.json'
    assert tools.run_record_name(tools.ToolConfig('eval_report', {})) == 'desktop-run-eval_report.json'
    assert tools.run_record_name(tools.ToolConfig('localization_report', {})) == 'desktop-run.json'
    run = tmp_path / 'trainval_output_x'
    run.mkdir()
    (run / 'desktop-run.json').write_text(json.dumps({'status': 'success', 'script': 'deeptune.py'}), encoding='utf-8')
    (run / 'model_weights.pth').write_bytes(b'')

    class Done:
        stdout = None
        pid = 1

        def wait(self):
            return 0

        def poll(self):
            return 0
    started = {}

    def fake_thread(target, args, daemon, name):  # run the worker inline, as the thread would
        class T:
            def start(self):
                target(*args)
                started['args'] = args

            def join(self, timeout=None):
                pass
        return T()
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda cmd, **kw: Done())
    monkeypatch.setattr(runner.threading, 'Thread', fake_thread)
    monkeypatch.setattr(tools, 'validate_tool', lambda cfg, leading=(): [])
    cfg = tools.ToolConfig('abstention_fit', {'checkpoint': str(run / 'model_weights.pth')})
    handle = runner.start_tool_run(cfg)
    assert handle.done_queue.get_nowait()[0] == 'success'
    own = json.loads((run / 'desktop-run.json').read_text(encoding='utf-8'))
    assert own == {'status': 'success', 'script': 'deeptune.py'}  # the training run's record is untouched
    fit = json.loads((run / 'desktop-run-abstention_fit.json').read_text(encoding='utf-8'))
    assert fit['status'] == 'success' and fit['script'] == 'abstention_fit.py'


# --- review V-079: timeline ground truth ------------------------------------------------------------------------------
def _two_videos(tmp_path):
    from datasets.video_synth import translating_clip
    return [str(translating_clip(tmp_path / f'v{i}.mp4', 20, 1, 0, size=32, seed=i)) for i in range(2)]


_ALWAYS_ONE = dict(window_sec=0.4, stride_sec=0.2, smooth_windows=1, background=[])


def _always_one(frames):
    import numpy as np
    return np.tile([0.1, 0.9], (len(frames), 1))


def test_numeric_labels_in_a_ground_truth_csv_score_like_text_labels(tmp_path):
    from analysis.timeline import run_video_timelines
    videos = _two_videos(tmp_path)
    maps = {}
    for kind, label in (('numeric', 1), ('text', '1')):
        gt = tmp_path / f'gt_{kind}.csv'
        pd.DataFrame([{'video-id': 'v0', 't-start': 0.0, 't-end': 2.0, 'label': label}]).to_csv(gt, index=False)
        rec = run_video_timelines(videos, tmp_path / kind, ['0', '1'], _always_one, _ALWAYS_ONE, ground_truth=gt,
                                  log=lambda *_: None)
        maps[kind] = rec['metrics']['detection_map']['averages']
    assert maps['numeric'] == maps['text'] and max(maps['numeric'].values()) > 0


def test_a_path_only_ground_truth_is_scored_by_path(tmp_path):
    from analysis.timeline import run_video_timelines
    videos = _two_videos(tmp_path)
    gt = pd.DataFrame([{'video': videos[0], 't-start': 0.0, 't-end': 2.0, 'label': '1'}])
    rec = run_video_timelines(videos, tmp_path / 'out', ['0', '1'], _always_one, _ALWAYS_ONE, ground_truth=gt,
                              log=lambda *_: None)
    assert rec['metrics']['n_videos'] == 1 and max(rec['metrics']['detection_map']['averages'].values()) > 0


def test_only_the_analysed_videos_rows_are_checked_and_points_are_named(tmp_path):
    from analysis.timeline import check_ground_truth
    videos = _two_videos(tmp_path)
    good = {'video-id': 'v0', 't-start': 0.0, 't-end': 2.0, 'label': '1'}
    elsewhere = pd.DataFrame([good, {'video-id': 'other', 't-start': 3.0, 't-end': 1.0, 'label': '1'},
                              {'video-id': 'other', 't-start': None, 't-end': 1.0, 'label': '1'}])
    assert check_ground_truth(elsewhere, videos, ['0', '1'])[0] == []  # bad rows of a video not analysed here
    point = pd.DataFrame([good, {'video-id': 'v1', 't-start': 1.0, 't-end': 1.0, 'label': '1'}])
    problems = check_ground_truth(point, videos, ['0', '1'])[0]
    assert len(problems) == 1 and 'zero length' in problems[0] and 'end before' not in problems[0]
    backwards = pd.DataFrame([good, {'video-id': 'v1', 't-start': 2.0, 't-end': 1.0, 'label': '1'}])
    assert 'end before they start' in check_ground_truth(backwards, videos, ['0', '1'])[0][0]


# --- review V-079: labelling --------------------------------------------------------------------------------------------
def test_a_pending_proposal_is_not_exported_as_background(label_project, tmp_path):
    from desktop.label_page import export_notes
    p, (a, _b, _c) = label_project
    p.add_segment(a, 1.0, 3.0, 'stir')
    p.add_segment(a, 4.0, 6.0, 'chop', status='proposed', source='timeline:r1', score=0.9)  # not reviewed yet
    p.set_fully_labelled(a, True)
    out = p.export_manifest(tmp_path / 'e' / 'list.csv', background_label='Background')
    rows = pd.read_csv(out)[['labels', 'start_sec', 'end_sec']].values.tolist()
    assert [r[0] for r in rows] == ['Background', 'stir', 'Background', 'Background']
    assert [r[1:] for r in rows[:3]] == [[0.0, 1.0], [1.0, 3.0], [3.0, 4.0]] and rows[3][1] == 6.0
    assert not any(lab == 'Background' and s < 6.0 and e > 4.0 for lab, s, e in rows)
    record = json.loads(out.with_suffix('.export.json').read_text(encoding='utf-8'))
    assert record['background']['pending_proposals'] == 1
    assert any('not reviewed' in n for n in export_notes(out))


def test_a_background_label_that_is_also_an_action_label_is_flagged(label_project, tmp_path):
    from desktop.label_page import export_notes
    p, (a, _b, _c) = label_project
    p.add_segment(a, 1.0, 3.0, 'stir')
    p.set_fully_labelled(a, True)
    out = p.export_manifest(tmp_path / 'e' / 'list.csv', background_label='stir')
    assert json.loads(out.with_suffix('.export.json').read_text(encoding='utf-8'))['background']['also_an_action_label']
    assert any('also an action label' in n for n in export_notes(out))
    out = p.export_manifest(tmp_path / 'f' / 'list.csv', background_label='Background')
    assert not json.loads(out.with_suffix('.export.json').read_text(encoding='utf-8'))['background']['also_an_action_label']


def test_a_project_file_copied_without_its_videos_keeps_pointing_at_them(label_project, tmp_path):
    import shutil
    from analysis import labelling as lb
    p, (a, _b, _c) = label_project
    p.add_segment(a, 1.0, 2.0, 'stir')
    p.save()
    backup = tmp_path / 'backup'
    backup.mkdir()
    shutil.copy(p.path, backup / 'labels.json')
    q = lb.LabelProject.load(backup / 'labels.json')
    assert q.load_problems == [] and Path(q.videos[0]) == Path(a) and q.segments_of(a)[0].label == 'stir'


# --- review V-079: the GUI does not drop an embedding size typed next to a PEFT budget silently ------------------------
def test_the_gui_flags_an_embed_size_the_budget_would_replace(tmp_path):
    from desktop.config import RunConfig, build_argv, validate_config
    cfg = RunConfig(modality='video', model_version='resnet18', df=tmp_path / 'clips.csv', out=tmp_path / 'out',
                    use_peft=True, trainable_params='100k', embed_size=64)
    assert '--embed_size' not in build_argv(cfg)
    assert any('budget' in i and 'embedding size' in i.lower() for i in validate_config(cfg))
    cfg.embed_size = 1000  # the default: nothing to flag
    assert not any('budget' in i and 'embedding size' in i.lower() for i in validate_config(cfg))


# --- review V-079: a frame model whose head width a PEFT budget picked records that width -----------------------------
def test_a_budget_picked_head_width_is_recorded_as_the_effective_embed_size(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import torch
    import trainers.video.train as vt
    from cli import DeepTuneVisionOptions
    from handlers.head_record import recorded_head
    from utils import RunType, build_video_model

    def clip(p, seed):
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (32, 32))
        rng = np.random.default_rng(seed)
        for _ in range(6):
            w.write(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
        w.release()
        return p.read_bytes()
    frame = pd.DataFrame({'videos': [clip(tmp_path / f'c{i}.mp4', i) for i in range(4)], 'labels': [0, 1, 0, 1]})
    frame.to_parquet(tmp_path / 'tr.parquet')
    frame.iloc[:2].to_parquet(tmp_path / 'va.parquet')
    monkeypatch.setattr(vt, 'transformations', None)
    model = build_video_model('dummy', 2, 2, 3, False, 'cls', use_peft=True, pooling='mean')
    budget = sum(p.numel() for p in model.parameters() if p.requires_grad)
    args = DeepTuneVisionOptions(RunType.TRAIN, args=['--out', str(tmp_path), '--model_version', 'dummy',
                                                      '--num_frames', '4', '--trainable_params', str(budget), '--use-peft'])
    weights = vt.train(train_df=tmp_path / 'tr.parquet', val_df=tmp_path / 'va.parquet', out=tmp_path / 'out',
                       freeze_backbone=False, use_peft=True, fixed_seed=0, mode='cls', model_version='dummy',
                       batch_size=2, num_epochs=1, learning_rate=1e-3, added_layers=2, num_classes=2, embed_size=1000,
                       model_str='b', args=args, num_frames=4, pooling='mean', trainable_params=args.trainable_params)
    saved = json.loads((Path(weights).parent / 'cli_arguments.json').read_text(encoding='utf-8'))
    state = torch.load(weights, map_location='cpu', weights_only=True)
    width = next(v.shape[0] for k, v in state.items() if k.endswith('fc1.weight'))
    assert width != 1000 and saved['effective_embed_size'] == width == recorded_head(saved)[1]


def test_the_gui_budget_rule_matches_the_cli_native_rule_on_every_video_model():
    from desktop.config import RunConfig, VIDEO_CLI_ONLY_MODEL_VERSIONS, VIDEO_NATIVE_MODEL_VERSIONS, budget_picks_head_width
    from utils import is_native_video_architecture
    for version in [*VIDEO_NATIVE_MODEL_VERSIONS, *VIDEO_CLI_ONLY_MODEL_VERSIONS, 'resnet18', 'dummy']:
        cfg = RunConfig(modality='video', model_version=version, use_peft=True, trainable_params='100k')
        assert budget_picks_head_width(cfg) == (not is_native_video_architecture(version)), version


# --- review V-079: readers of a run's head use the recorded effective head when the flags were left out ----------------
def test_infer_rebuilds_the_recorded_effective_head(tmp_path):
    from infer import apply_recorded_video_settings, build_parser
    run = tmp_path / 'trainval_output_x'
    run.mkdir()
    (run / 'cli_arguments.json').write_text(json.dumps({'model_version': 'resnet18', 'added_layers': None,
                                                        'embed_size': None, 'effective_added_layers': 1,
                                                        'effective_embed_size': None}), encoding='utf-8')
    argv = ['--modality', 'video', '--checkpoint', str(run / 'model_weights.pth'), '--data', '.', '--out', '.']
    args = build_parser().parse_args(argv)
    used = apply_recorded_video_settings(args, argv)
    assert args.added_layers == 1 and used['added_layers'] == 1 and args.embed_size == 1000
