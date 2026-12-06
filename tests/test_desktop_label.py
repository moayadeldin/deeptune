"""F2: the Label Videos page. Driven through its own buttons on a built app: open a project, add videos, mark a
segment at the player's time, see refusals in words, accept a model's proposal, edit, export, and find it all
again after reopening the project."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from analysis import labelling as lb
from tests.test_labelling import write_timeline
from tests.test_video_search import write_video


@pytest.fixture
def clips(tmp_path):
    d = tmp_path / 'clips'
    d.mkdir()
    return [write_video(d / f'{name}.mp4', [('red', 3), ('blue', 3)]) for name in ('kitchen', 'garden', 'street')]


@pytest.fixture
def ui(tmp_path, monkeypatch):
    from desktop import app, label_page
    monkeypatch.setattr(app, 'SESSION_PATH', tmp_path / 'session.json')
    app.dpg.create_context()
    app.build_ui()
    try:
        yield app.dpg, label_page
    finally:
        label_page.shutdown()
        app.dpg.destroy_context()


def _press(dpg, tag):
    callback = dpg.get_item_callback(tag)
    callback(tag, None, dpg.get_item_user_data(tag))


def _open(dpg, page, path, clips_dir=None):
    dpg.set_value('label_project_input', str(path))
    _press(dpg, 'label_open_button')
    if clips_dir is not None:
        dpg.set_value('label_add_input', str(clips_dir))
        _press(dpg, 'label_add_button')


def _mark(dpg, page, monkeypatch, start, end, label):
    monkeypatch.setattr(page, 'position', lambda: start)
    _press(dpg, 'label_mark_start_button')
    monkeypatch.setattr(page, 'position', lambda: end)
    _press(dpg, 'label_mark_end_button')
    dpg.set_value('label_name_input', label)
    _press(dpg, 'label_add_segment_button')


def _rows(dpg):
    return dpg.get_item_children('label_segment_table', 1) or []


def test_the_page_is_in_the_app_and_needs_a_project_first(ui):
    from desktop import app
    dpg, page = ui
    assert ('label', '13   Label Videos') in app.NAV_ITEMS and dpg.does_item_exist(page.PAGE)
    _press(dpg, 'label_add_segment_button')
    assert 'Open or create a label project first' in dpg.get_value('label_message')


def test_open_add_mark_and_the_project_file_keeps_it(ui, clips, tmp_path, monkeypatch):
    dpg, page = ui
    project_file = tmp_path / 'proj' / 'kitchen.json'
    _open(dpg, page, project_file, clips[0].parent)
    assert project_file.is_file() and 'Added 3 video(s)' in dpg.get_value('label_message')
    assert page._video == page._project.videos[0]  # the first video is shown
    assert sorted(Path(v).name for v in page._project.videos) == sorted(c.name for c in clips)
    first = page._video
    _mark(dpg, page, monkeypatch, 0.5, 2.0, 'cook')
    assert "Added 'cook' 0.50-2.00 s." == dpg.get_value('label_message')
    assert len(_rows(dpg)) == 1
    assert dpg.get_value('label_start_input') == pytest.approx(2.0)  # the next segment starts where this one ended
    saved = json.loads(project_file.read_text(encoding='utf-8'))
    assert saved['segments'][0]['label'] == 'cook' and Path(saved['segments'][0]['video']) == Path(first)
    assert dpg.get_value('label_export_input') == str(project_file.parent / 'kitchen_export')


def test_a_refused_segment_says_why_and_changes_nothing(ui, clips, tmp_path, monkeypatch):
    dpg, page = ui
    _open(dpg, page, tmp_path / 'p.json', clips[0].parent)
    _mark(dpg, page, monkeypatch, 1.0, 3.0, 'cook')
    _mark(dpg, page, monkeypatch, 2.0, 4.0, 'eat')
    assert dpg.get_value('label_message').startswith("Not added: it overlaps the 'cook' segment")
    _mark(dpg, page, monkeypatch, 5.0, 4.0, 'eat')
    assert 'must end after it starts' in dpg.get_value('label_message')
    assert len(_rows(dpg)) == 1 and len(page._project.segments) == 1


def test_proposals_from_a_timeline_are_accepted_edited_or_deleted(ui, clips, tmp_path, monkeypatch):
    dpg, page = ui
    _open(dpg, page, tmp_path / 'p.json', clips[0].parent)
    run = write_timeline(tmp_path / 'tl', clips)
    dpg.set_value('label_timeline_input', str(run))
    dpg.set_value('label_timeline_min', 0.0)
    dpg.set_value('label_timeline_skip', 'Background')
    _press(dpg, 'label_import_timeline_button')
    assert dpg.get_value('label_message').startswith('2 proposal(s) added, 1 skipped')
    kitchen = next(v for v in page._project.videos if Path(v).stem == 'kitchen')
    dpg.set_value('label_video_list', page._video_names()[page._project.videos.index(kitchen)])
    page.on_video_chosen('label_video_list', dpg.get_value('label_video_list'))
    (proposal,) = page._project.segments_of(kitchen)
    buttons = {dpg.get_item_label(b): b for row in _rows(dpg) for cell in dpg.get_item_children(row, 1)
               for b in (dpg.get_item_children(cell, 1) or []) if dpg.get_item_type(b) == 'mvAppItemType::mvButton'}
    assert set(buttons) == {'Go', 'Accept', 'Delete'}
    _press(dpg, buttons['Go'])
    assert dpg.get_value('label_end_input') == pytest.approx(2.0) and dpg.get_item_configuration(
        'label_update_button')['enabled']
    dpg.set_value('label_end_input', 2.5)
    _press(dpg, 'label_update_button')
    assert proposal.end_sec == 2.5 and proposal.status == lb.PROPOSED
    page.on_accept(0, None, proposal)
    assert proposal.status == lb.CONFIRMED
    dpg.set_value('label_reject_all', True)
    _press(dpg, 'label_reject_button')
    assert dpg.get_value('label_message') == 'Removed 1 proposal(s).'
    assert [s.status for s in page._project.segments] == [lb.CONFIRMED]


def test_a_folder_that_is_not_a_timeline_run_is_refused_in_words(ui, clips, tmp_path):
    dpg, page = ui
    _open(dpg, page, tmp_path / 'p.json', clips[0].parent)
    dpg.set_value('label_timeline_input', str(tmp_path))
    _press(dpg, 'label_import_timeline_button')
    assert 'is not a timeline run' in dpg.get_value('label_message')
    dpg.set_value('label_search_input', str(tmp_path))
    _press(dpg, 'label_import_search_button')
    assert 'is not a search result' in dpg.get_value('label_message')


def test_export_writes_both_files_and_warns_about_thin_labels(ui, clips, tmp_path, monkeypatch):
    dpg, page = ui
    _open(dpg, page, tmp_path / 'p.json', clips[0].parent)
    _mark(dpg, page, monkeypatch, 0.0, 2.0, 'cook')
    dpg.set_value('label_export_input', str(tmp_path / 'out'))
    _press(dpg, 'label_export_button')
    message = dpg.get_value('label_message')
    manifest = str(tmp_path / 'out' / 'training_list.csv')
    shown = f'"{manifest}"' if ' ' in manifest else manifest  # a path with a space is quoted so it can be pasted
    command = f'python deeptune.py --modality video --df {shown} --raw-data'
    assert command in message and 'two labels' in message and 'No labelled video is held out' in message
    table = pd.read_csv(tmp_path / 'out' / 'training_list.csv')
    assert list(table.columns) == list(lb.MANIFEST_COLUMNS) and len(table) == 1
    assert (tmp_path / 'out' / 'ground_truth.csv').is_file()
    assert "cook: 1 segment(s), 2.0 s, in 1 video(s)" in dpg.get_value('label_summary')


def test_reopening_the_project_shows_the_same_videos_and_segments(ui, clips, tmp_path, monkeypatch):
    dpg, page = ui
    _open(dpg, page, tmp_path / 'p.json', clips[0].parent)
    dpg.set_value('label_new_name', 'wash')
    _press(dpg, 'label_new_name_button')
    assert dpg.get_value('label_name_input') == 'wash'
    _mark(dpg, page, monkeypatch, 1.0, 2.0, 'wash')
    _open(dpg, page, tmp_path / 'p.json')
    assert len(page._project.videos) == 3 and len(_rows(dpg)) == 1
    assert page._project.labels == ['wash']


def test_opening_another_project_does_not_keep_the_first_ones_export_folder_or_label(ui, clips, tmp_path,
                                                                                      monkeypatch):
    dpg, page = ui
    _open(dpg, page, tmp_path / 'A' / 'a.json', clips[0].parent)
    _mark(dpg, page, monkeypatch, 0.0, 1.0, 'cook')
    _open(dpg, page, tmp_path / 'B' / 'b.json', clips[0].parent)
    assert dpg.get_value('label_export_input') == str(tmp_path / 'B' / 'b_export')
    assert dpg.get_value('label_name_input') == ''
    _press(dpg, 'label_add_segment_button')
    assert 'Not added' in dpg.get_value('label_message') and page._project.labels == []


def test_a_failed_save_is_said_until_a_save_works(ui, clips, tmp_path, monkeypatch):
    dpg, page = ui
    _open(dpg, page, tmp_path / 'p.json', clips[0].parent)

    def full_disk(self, path=None):
        raise OSError(28, 'No space left on device')
    real = lb.LabelProject.save
    monkeypatch.setattr(lb.LabelProject, 'save', full_disk)
    _mark(dpg, page, monkeypatch, 0.0, 1.0, 'cook')
    assert dpg.get_value('label_message').startswith('NOT SAVED (OSError')
    monkeypatch.setattr(lb.LabelProject, 'save', real)
    _mark(dpg, page, monkeypatch, 1.0, 2.0, 'cook')
    assert dpg.get_value('label_message') == "Added 'cook' 1.00-2.00 s."
    assert len(json.loads((tmp_path / 'p.json').read_text(encoding='utf-8'))['segments']) == 2


def test_hold_out_and_group_are_set_per_video(ui, clips, tmp_path, monkeypatch):
    dpg, page = ui
    _open(dpg, page, tmp_path / 'p.json', clips[0].parent)
    first = page._video
    dpg.set_value('label_held_out', True)
    _press(dpg, 'label_held_out')
    assert page._project.is_held_out(first) and dpg.get_value('label_video_list').endswith('(held out)')
    dpg.set_value('label_group_input', 'session1')
    _press(dpg, 'label_group_button')
    assert 'Group of this video: session1' in dpg.get_value('label_message')
    second = page._project.videos[1]
    page.on_video_chosen('label_video_list', page._video_names()[1])
    assert page._video == second and not dpg.get_value('label_held_out') and dpg.get_value('label_group_input') == ''
    page.on_video_chosen('label_video_list', page._video_names()[0])
    assert dpg.get_value('label_held_out') and dpg.get_value('label_group_input') == 'session1'
    saved = json.loads((tmp_path / 'p.json').read_text(encoding='utf-8'))
    assert saved['held_out'] == [lb._key(first)] and saved['groups'] == {lb._key(first): 'session1'}


def test_removing_a_video_takes_its_segments_and_moves_on(ui, clips, tmp_path, monkeypatch):
    dpg, page = ui
    _open(dpg, page, tmp_path / 'p.json', clips[0].parent)
    _mark(dpg, page, monkeypatch, 1.0, 2.0, 'cook')
    gone = page._video
    _press(dpg, 'label_remove_video_button')
    assert dpg.get_value('label_message') == 'Removed the video and its 1 segment(s).'
    assert gone not in page._project.videos and page._video in page._project.videos and not _rows(dpg)


def test_the_player_loads_and_steps(ui, clips, tmp_path, monkeypatch):
    from desktop.video_player import VideoPlayer
    dpg, page = ui
    seeks = []
    monkeypatch.setattr(VideoPlayer, 'seek', lambda self, s: seeks.append(round(s, 3)))
    _open(dpg, page, tmp_path / 'p.json', clips[0].parent)
    assert page._player is not None and dpg.get_item_configuration('label_player_controls')['show']
    monkeypatch.setattr(page, 'position', lambda: 0.5)
    _press(dpg, 'label_back_button')
    _press(dpg, 'label_forward_button')
    assert seeks == [0.0, 1.5]  # never before 0
