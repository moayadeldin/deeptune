"""F2: label projects (analysis/labelling.py). Segments are checked as they are made, proposals wait for a person,
only confirmed segments are exported, and the exports are what the trainer and the localisation report read."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from analysis import labelling as lb
from tests.test_video_search import write_video

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def clips(tmp_path):
    d = tmp_path / 'clips'
    d.mkdir()
    return [write_video(d / f'{name}.mp4', [('red', 4), ('blue', 4)]) for name in ('kitchen', 'garden', 'street')]


@pytest.fixture
def project(tmp_path, clips):
    p = lb.LabelProject(path=tmp_path / 'p' / 'labels.json')
    p.add_videos(clips, duration_of=lb.video_duration)
    return p


def test_the_video_length_is_read_and_ends_past_it_are_refused(project, clips):
    d = lb.video_duration(clips[0])
    assert d == pytest.approx(8.0, abs=0.15)  # 80 frames at 10 fps
    assert project.durations[lb._key(clips[0])] == pytest.approx(d)
    project.add_segment(clips[0], 0, d, 'cook')
    with pytest.raises(ValueError, match='after the video'):
        project.add_segment(clips[1], 0, d + 1, 'cook')


@pytest.mark.parametrize('start, end, message', [
    (2, 2, 'end after it starts'), (3, 1, 'end after it starts'), (-1, 1, 'before 0'),
    (float('nan'), 1, 'numbers'),
])
def test_a_bad_range_is_refused(project, clips, start, end, message):
    with pytest.raises(ValueError, match=message):
        project.add_segment(clips[0], start, end, 'cook')
    assert project.segments == []


def test_confirmed_segments_of_one_video_cannot_overlap_but_touching_is_fine(project, clips):
    project.add_segment(clips[0], 0, 2, 'cook')
    project.add_segment(clips[0], 2, 3, 'wash')  # touches
    project.add_segment(clips[1], 1, 2, 'wash')  # another video
    with pytest.raises(ValueError, match="overlaps the 'cook' segment"):
        project.add_segment(clips[0], 1.5, 2.5, 'eat')
    project.add_segment(clips[0], 1.5, 2.5, 'eat', status=lb.PROPOSED)  # proposals may overlap until accepted
    assert len(project.segments) == 4


def test_a_proposal_is_accepted_only_when_it_fits(project, clips):
    keep = project.add_segment(clips[0], 0, 2, 'cook')
    clash = project.add_segment(clips[0], 1, 3, 'eat', status=lb.PROPOSED, source='timeline:x', score=0.8)
    fine = project.add_segment(clips[0], 4, 6, 'eat', status=lb.PROPOSED, source='timeline:x', score=0.9)
    with pytest.raises(ValueError, match='overlaps'):
        project.accept(clash)
    assert clash.status == lb.PROPOSED
    project.accept(fine)
    assert fine.status == lb.CONFIRMED and keep.status == lb.CONFIRMED
    assert project.reject_proposals() == 1 and clash not in project.segments


def test_editing_a_segment_checks_it_against_the_others_but_not_itself(project, clips):
    a = project.add_segment(clips[0], 0, 2, 'cook')
    project.add_segment(clips[0], 3, 4, 'wash')
    project.update_segment(a, end_sec=2.5)  # overlaps only its old self
    assert a.end_sec == 2.5
    with pytest.raises(ValueError, match='overlaps'):
        project.update_segment(a, end_sec=3.5)
    assert a.end_sec == 2.5  # unchanged after a refusal
    project.update_segment(a, label='chop')
    assert a.label == 'chop' and 'chop' in project.labels


def test_labels_are_clean_names_and_renaming_moves_every_segment(project, clips):
    with pytest.raises(ValueError):
        project.add_label('a, b')
    with pytest.raises(ValueError):
        project.add_label('  ')
    project.add_segment(clips[0], 0, 1, 'cook')
    project.add_segment(clips[1], 0, 1, 'cook')
    assert project.rename_label('cook', 'cooking') == 2
    assert project.labels == ['cooking'] and {s.label for s in project.segments} == {'cooking'}


def test_a_project_saves_and_loads_the_same(project, clips, tmp_path):
    project.add_segment(clips[1], 1, 2, 'wash')
    project.add_segment(clips[0], 0, 1, 'cook', status=lb.PROPOSED, source='search', score=0.3)
    path = project.save()
    again = lb.LabelProject.load(path)
    assert again.videos == project.videos and again.labels == project.labels
    assert [(s.video, s.start_sec, s.end_sec, s.label, s.status, s.source, s.score) for s in again.sorted_segments()] == \
        [(s.video, s.start_sec, s.end_sec, s.label, s.status, s.source, s.score) for s in project.sorted_segments()]
    assert again.durations == project.durations
    assert not path.with_suffix('.json.tmp').exists()
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps({'format_version': 99}), encoding='utf-8')
    with pytest.raises(ValueError, match='not supported'):
        lb.LabelProject.load(bad)


def test_removing_a_video_takes_its_segments(project, clips):
    project.add_segment(clips[0], 0, 1, 'cook')
    project.add_segment(clips[1], 0, 1, 'cook')
    assert project.remove_video(clips[0]) == 1
    assert len(project.videos) == 2 and len(project.segments) == 1


# --- exports ----------------------------------------------------------------------------------------------------------
def test_the_training_list_has_one_group_per_video_and_only_confirmed_segments(project, clips, tmp_path):
    project.add_segment(clips[0], 0, 2, 'cook')
    project.add_segment(clips[0], 4, 6, 'wash')
    project.add_segment(clips[1], 0, 3, 'wash')
    project.add_segment(clips[2], 1, 2, 'cook', status=lb.PROPOSED)
    out = project.export_manifest(tmp_path / 'e' / 'training_list.csv')
    table = pd.read_csv(out)
    assert list(table.columns) == list(lb.MANIFEST_COLUMNS) and len(table) == 3
    assert set(table['group']) == {'kitchen', 'garden'}
    assert table.groupby('group')['videos'].nunique().max() == 1


def test_the_training_list_is_read_by_the_trainers_manifest_reader(project, clips, tmp_path):
    from handlers.video_manifest import read_video_manifest
    project.add_segment(clips[0], 0, 2, 'cook')
    project.add_segment(clips[0], 4, 6, 'wash')
    project.add_segment(clips[1], 0, 3, 'wash')
    frame = read_video_manifest(project.export_manifest(tmp_path / 'training_list.csv'))
    assert len(frame) == 3 and list(frame['labels']) == ['cook', 'wash', 'wash']


def test_two_videos_with_the_same_name_get_different_groups(tmp_path):
    a = write_video((tmp_path / 'a').mkdir() or tmp_path / 'a' / 'clip.mp4', [('red', 2)])
    b = write_video((tmp_path / 'b').mkdir() or tmp_path / 'b' / 'clip.mp4', [('red', 2)])
    p = lb.LabelProject(path=tmp_path / 'p.json')
    p.add_segment(a, 0, 1, 'x')
    p.add_segment(b, 0, 1, 'y')
    table = pd.read_csv(p.export_manifest(tmp_path / 'm.csv'))
    assert list(table['group']) == ['clip', 'clip_1']


def _red_then_blue(frame):
    import numpy as np
    mid = (frame['start_sec'].to_numpy() + frame['end_sec'].to_numpy()) / 2
    return np.stack([mid < 3, mid >= 3], 1).astype(float)


def _timeline(videos, out, ground_truth=None):
    from analysis import timeline
    return timeline.run_video_timelines([str(v) for v in videos], out, ['red', 'blue'], _red_then_blue,
                                        {'window_sec': 1.0, 'stride_sec': 1.0, 'smooth_windows': 1}, backend='opencv',
                                        ground_truth=ground_truth, log=lambda m: None)


def test_ground_truth_is_matched_by_path_whatever_the_order_and_names_of_the_analysed_videos(tmp_path):
    """Three videos called clip / clip / clip_1 (review repro C): the timeline runs on them in another order, and
    each video's truth is still scored against that video's predictions."""
    paths = []
    for folder, name in (('a', 'clip'), ('b', 'clip'), ('c', 'clip_1')):
        (tmp_path / folder).mkdir()
        paths.append(write_video(tmp_path / folder / f'{name}.mp4', [('red', 3), ('blue', 3)]))
    p = lb.LabelProject(path=tmp_path / 'p.json')
    p.add_videos(paths, duration_of=lb.video_duration)
    for v in paths:
        p.add_segment(v, 0, 3, 'red')
        p.add_segment(v, 3, 6, 'blue')
    truth = pd.read_csv(p.export_ground_truth(tmp_path / 'gt.csv'), dtype={'video-id': str})
    assert list(truth.columns) == list(lb.GROUND_TRUTH_COLUMNS) and truth['video-id'].nunique() == 3  # no collision
    record = _timeline(list(reversed(paths)), tmp_path / 'run', tmp_path / 'gt.csv')
    assert record['metrics']['n_videos'] == 3
    assert record['metrics']['detection_map']['map_per_threshold']['0.5'] == pytest.approx(1.0)
    wrong = truth.copy()  # control: if a's truth is swapped (blue first), the score must drop
    swap = wrong['video'] == str(paths[0].resolve())
    wrong.loc[swap, 'label'] = wrong.loc[swap, 'label'].map({'red': 'blue', 'blue': 'red'})
    wrong.to_csv(tmp_path / 'wrong.csv', index=False)
    worse = _timeline(list(reversed(paths)), tmp_path / 'run2', tmp_path / 'wrong.csv')
    assert worse['metrics']['detection_map']['map_per_threshold']['0.5'] < 1.0


def test_a_video_called_0001_keeps_its_id_through_import_and_scoring(tmp_path):
    (tmp_path / 'v').mkdir()
    clip = write_video(tmp_path / 'v' / '0001.mp4', [('red', 3), ('blue', 3)])
    _timeline([clip], tmp_path / 'run')
    p = lb.LabelProject(path=tmp_path / 'p.json')
    assert p.import_timeline(tmp_path / 'run') == (2, 0)
    for s in list(p.segments):
        p.accept(s)
    p.export_ground_truth(tmp_path / 'gt.csv')
    record = _timeline([clip], tmp_path / 'run2', tmp_path / 'gt.csv')
    assert record['metrics']['n_videos'] == 1
    from evaluators.video import localization_report
    assert localization_report.main(['--ground_truth', str(tmp_path / 'gt.csv'), '--predictions',
                                     str(tmp_path / 'run' / 'segments.csv'), '--out', str(tmp_path / 'rep')]) == 0
    report = json.loads((tmp_path / 'rep' / 'localization_report.json').read_text(encoding='utf-8'))
    assert report['detection']['map_per_threshold']['0.5'] == pytest.approx(1.0)


def test_held_out_videos_go_to_the_ground_truth_only(project, clips, tmp_path):
    for c in clips:
        project.add_segment(c, 0, 2, 'cook')
    project.set_held_out(clips[2], True)
    manifest = pd.read_csv(project.export_manifest(tmp_path / 'm.csv'))
    truth = pd.read_csv(project.export_ground_truth(tmp_path / 'g.csv'))
    held = str(clips[2].resolve())
    assert held not in set(manifest['videos']) and set(truth['video']) == {held}
    assert not any('held out' in w for w in project.training_warnings())
    project.set_held_out(clips[2], False)
    assert any('No labelled video is held out' in w for w in project.training_warnings())
    assert len(pd.read_csv(project.export_ground_truth(tmp_path / 'g2.csv'))) == 3  # none held out: all, with the warning
    for c in clips:
        project.set_held_out(c, True)
    with pytest.raises(ValueError, match='not held out'):
        project.export_manifest(tmp_path / 'm3.csv')


def test_videos_of_one_session_share_a_group_and_the_setting_is_saved(project, clips, tmp_path):
    for c in clips:
        project.add_segment(c, 0, 2, 'cook')
    project.set_group(clips[0], 'monday')
    project.set_group(clips[1], 'monday')
    with pytest.raises(ValueError, match='comma'):
        project.set_group(clips[2], 'a,b')
    project.set_held_out(clips[2], True)
    project.save()
    again = lb.LabelProject.load(project.path)
    table = pd.read_csv(again.export_manifest(tmp_path / 'm.csv'))
    assert set(table['group']) == {'monday'} and again.is_held_out(clips[2])
    again.set_group(clips[0], '')
    assert again.video_groups()[lb._key(clips[0])] == 'kitchen'
    assert again.remove_video(clips[2]) == 1 and not again.held_out


def test_the_exported_list_trains_with_the_command_the_app_shows(project, clips, tmp_path, monkeypatch):
    """The flags come from LabelProject.train_args, which the page's export message prints."""
    from tests.test_video_pipeline_e2e import SMALL
    import desktop.config as config
    import embed.video.embed as embed_mod
    import evaluators.video.evaluate as eval_mod
    import inference.video as infer_mod
    import trainers.video.train as train_mod
    for module in (train_mod, eval_mod, embed_mod, infer_mod):
        monkeypatch.setattr(module, 'transformations', SMALL)
    monkeypatch.setattr(config, 'MODEL_VERSIONS_BY_MODALITY',
                        {**config.MODEL_VERSIONS_BY_MODALITY,
                         'video': [*config.MODEL_VERSIONS_BY_MODALITY['video'], 'dummy_video3d']})
    more = []
    for i in range(3):
        d = tmp_path / f'more{i}'
        d.mkdir()
        more.append(write_video(d / f'extra{i}.mp4', [('red', 3), ('blue', 3)]))
    for c in [*clips, *more]:
        project.add_segment(c, 0, 3, 'red')
        project.add_segment(c, 3, 6, 'blue')
    manifest = project.export_manifest(tmp_path / 'export' / 'training_list.csv')
    import deeptune
    out = tmp_path / 'out'
    deeptune.main([*project.train_args(manifest), '--out', str(out), '--model_version', 'dummy_video3d',
                   '--num_epochs', '1', '--batch_size', '4', '--num_frames', '2', '--added_layers', '1',
                   '--embed_size', '16', '--fixed-seed'])
    run = next(out.glob('deeptune-*'))
    splits = {f.stem: pd.read_parquet(f) for f in run.glob('data_splits_*/*_split.parquet')}
    assert set(splits) == {'train_split', 'val_split', 'test_split'}
    groups = [set(f['group']) for f in splits.values()]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])  # a video in one split only
    assert {'start_sec', 'end_sec'} <= set(splits['train_split'].columns)


def test_nothing_confirmed_means_nothing_to_export(project, clips, tmp_path):
    project.add_segment(clips[0], 0, 1, 'cook', status=lb.PROPOSED)
    with pytest.raises(ValueError, match='nothing to export'):
        project.export_manifest(tmp_path / 'm.csv')
    with pytest.raises(ValueError, match='nothing to export'):
        project.export_ground_truth(tmp_path / 'g.csv')


def test_warnings_say_what_will_make_training_weak(project, clips):
    project.add_segment(clips[0], 0, 1, 'cook')
    warnings = project.training_warnings()
    assert any('two labels' in w for w in warnings) and any("'cook' is in 1 video" in w for w in warnings)
    for c in clips:
        project.add_segment(c, 2, 3, 'wash')
        project.add_segment(c, 4, 5, 'cook')
    project.add_segment(clips[0], 6, 7, 'eat', status=lb.PROPOSED)
    project.set_held_out(clips[0], True)
    assert project.training_warnings() == ['1 proposed segment(s) are not exported until you accept them.']


# --- proposals from models --------------------------------------------------------------------------------------------
def write_timeline(run: Path, clips) -> Path:
    run.mkdir(parents=True)
    (run / 'timeline_run.json').write_text(json.dumps({'videos': [
        {'video': str(clips[0]), 'video_id': 'kitchen'}, {'video': str(clips[1]), 'video_id': 'garden'},
        {'video': str(run / 'gone.mp4'), 'video_id': 'gone'}]}), encoding='utf-8')
    pd.DataFrame([['kitchen', 0.0, 2.0, 'cook', 0.9], ['kitchen', 2.0, 4.0, 'Background', 0.95],
                  ['garden', 1.0, 3.0, 'wash', 0.3], ['gone', 0.0, 1.0, 'cook', 0.9]],
                 columns=['video-id', 't-start', 't-end', 'label', 'score']).to_csv(run / 'segments.csv', index=False)
    return run


def test_a_timeline_runs_segments_become_proposals(project, clips, tmp_path):
    run = write_timeline(tmp_path / 'tl', clips)
    assert project.import_timeline(run, min_score=0.5, skip_labels=['Background']) == (1, 1)  # gone.mp4 skipped
    (seg,) = project.segments
    assert (Path(seg.video), seg.label, seg.status, seg.score, seg.source) == (
        clips[0].resolve(), 'cook', lb.PROPOSED, 0.9, 'timeline:tl')
    assert project.import_timeline(run, min_score=0.5, skip_labels=['Background']) == (0, 1)  # no duplicates
    assert project.import_timeline(run) == (2, 1)  # Background and the low-score one


def test_a_bad_timeline_row_is_skipped_and_an_end_past_the_video_is_cut(project, clips, tmp_path):
    """Review repro D: an end a little past the video's length used to raise half-way through the import."""
    run = tmp_path / 'tl'
    run.mkdir()
    (run / 'timeline_run.json').write_text(json.dumps({'videos': [{'video': str(clips[0]), 'video_id': 'kitchen'}]}),
                                           encoding='utf-8')
    d = project.durations[lb._key(clips[0])]
    pd.DataFrame([['kitchen', 0.0, 2.0, 'cook', 0.9], ['kitchen', 5.0, d + 0.1, 'wash', 0.9],
                  ['kitchen', 3.0, 3.0, 'eat', 0.9]],
                 columns=['video-id', 't-start', 't-end', 'label', 'score']).to_csv(run / 'segments.csv', index=False)
    assert project.import_timeline(run) == (2, 1)  # the empty one is skipped
    ends = sorted(s.end_sec for s in project.segments)
    assert ends == [2.0, pytest.approx(d, abs=1e-3)]


def test_a_failing_import_leaves_the_project_as_it_was(project, clips, tmp_path, monkeypatch):
    run = write_timeline(tmp_path / 'tl', clips)
    real = lb.LabelProject.add_segment
    calls = []

    def failing(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('disk gone')
        return real(self, *args, **kwargs)
    monkeypatch.setattr(lb.LabelProject, 'add_segment', failing)
    with pytest.raises(RuntimeError):
        project.import_timeline(run)
    assert project.segments == []  # the first proposal was made on a copy only


def test_the_real_timeline_writer_is_read(project, clips, tmp_path):
    """The columns and the run record come from analysis.timeline itself, not a copy."""
    from analysis import timeline
    assert lb.SEGMENT_TABLE_COLUMNS == timeline.SEGMENT_TABLE_COLUMNS
    import numpy as np

    def score_rows(frame):
        mid = (frame['start_sec'].to_numpy() + frame['end_sec'].to_numpy()) / 2
        return np.stack([mid < 4, mid >= 4], 1).astype(float)
    timeline.run_video_timelines([str(clips[0])], tmp_path / 'run', ['red', 'blue'], score_rows,
                                 {'window_sec': 1.0, 'stride_sec': 1.0, 'smooth_windows': 1}, backend='opencv')
    added, skipped = project.import_timeline(tmp_path / 'run')
    assert added >= 2 and skipped == 0
    assert {s.label for s in project.segments} == {'red', 'blue'}


def test_search_moments_become_proposals_with_the_given_label(project, clips, tmp_path):
    from tests.test_video_search import ColourEmbedder
    import search_videos
    emb = ColourEmbedder()
    search_videos.run(['--index', str(tmp_path / 'idx'), '--add', str(clips[0].parent)], embedder_factory=lambda n: emb)
    search_videos.run(['--index', str(tmp_path / 'idx'), '--text', 'red', '--smooth', '1', '--out', str(tmp_path / 's')],
                      embedder_factory=lambda n: emb)
    added, skipped = project.import_search(tmp_path / 's', 'red part', top_k=2)
    assert 1 <= added <= 2 and skipped == 0
    for seg in project.segments:
        assert seg.label == 'red part' and seg.status == lb.PROPOSED and seg.source == 'search'
        assert seg.start_sec < 4.5 and seg.end_sec <= project.durations[lb._key(seg.video)] + 1e-6


def test_the_core_does_not_import_torch():
    code = 'import sys; import analysis.labelling; print("torch" in sys.modules)'
    out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, 'PYTHONPATH': str(ROOT)})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == 'False'
