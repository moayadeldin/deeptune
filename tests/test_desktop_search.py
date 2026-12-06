"""F1: the Search Videos page. Its checks mirror search_videos.py's, each card's argv parses back, the results view
reads what the CLI wrote and draws a picture per moment, "Show in Analyse Video" opens the moment there, and a search
without a results folder gets one under the index. Every flag reaching the argv is tests/test_gui_coverage.py's job."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from desktop import cli_options as co
from desktop import runner, tools
from tests.test_video_search import ColourEmbedder, write_video


def _cfg(tool, **values):
    return tools.ToolConfig(tool, values)


@pytest.fixture
def library(tmp_path):
    d = tmp_path / 'videos'
    d.mkdir()
    write_video(d / 'a_red_middle.mp4', [('blue', 3), ('red', 3), ('blue', 4)])
    write_video(d / 'b_all_green.mp4', [('green', 4)])
    return d


@pytest.fixture
def searched(library, tmp_path):
    """A real index and a real text search and labels run, written by the CLI (with the colour embedder)."""
    import search_videos
    emb = ColourEmbedder()
    factory = lambda name: emb  # noqa: E731
    idx = tmp_path / 'idx'
    search_videos.run(['--index', str(idx), '--add', str(library)], embedder_factory=factory)
    search_videos.run(['--index', str(idx), '--text', 'red', '--out', str(tmp_path / 'out'), '--smooth', '1'],
                      embedder_factory=factory)
    search_videos.run(['--index', str(idx), '--classes', 'Red,Green,Blue', '--out', str(tmp_path / 'out')],
                      embedder_factory=factory)
    return idx, tmp_path / 'out'


# --- checks ---------------------------------------------------------------------------------------------------------
def test_adding_needs_videos_that_exist(tmp_path, library):
    assert tools.validate_tool(_cfg('search_build', index=str(tmp_path / 'i'))) == [
        'Add at least one video or folder.']
    assert tools.validate_tool(_cfg('search_build', index=str(tmp_path / 'i'), add=[str(library)])) == []
    found = tools.validate_tool(_cfg('search_build', index=str(tmp_path / 'i'), add=[str(tmp_path / 'nope')]))
    assert found == [f'Not found: {tmp_path / "nope"}']
    assert tools.validate_tool(_cfg('search_build', add=[str(library)])) == ['Index folder is required.']


def test_a_search_needs_one_thing_to_look_for_and_an_index(tmp_path, searched, library):
    idx, _ = searched
    ok = dict(index=str(idx), text='a red ball')
    assert tools.validate_tool(_cfg('search_query', **ok)) == []
    assert 'Give one thing to look for' in tools.validate_tool(_cfg('search_query', index=str(idx)))[0]
    assert 'Give one thing to look for' in tools.validate_tool(
        _cfg('search_query', **ok, video=str(library / 'b_all_green.mp4'), at_sec=1.0))[0]
    assert tools.validate_tool(_cfg('search_query', index=str(idx), video=str(library / 'b_all_green.mp4'))) == [
        'A frame of a video needs both the video and the time.']
    assert tools.validate_tool(_cfg('search_query', index=str(idx), image=str(tmp_path / 'x.jpg'))) == [
        f'Example image not found: {tmp_path / "x.jpg"}']
    assert tools.validate_tool(_cfg('search_query', **ok, smooth=2)) == [
        'Smoothing must be an odd number of samples (1 = off).']
    assert tools.validate_tool(_cfg('search_query', **ok, strictness=1.5)) == ['Strictness must be between 0 and 1.']
    assert tools.validate_tool(_cfg('search_query', index=str(tmp_path), text='x')) == [
        f'No index in {tmp_path} yet: add videos to it first (card 1).']


def test_labels_need_two_unique_classes_and_templates_with_a_slot(searched, tmp_path):
    idx, _ = searched
    assert tools.validate_tool(_cfg('search_labels', index=str(idx), classes='a, b')) == []
    assert tools.validate_tool(_cfg('search_labels', index=str(idx), classes='a')) == ['Give at least two class names.']
    assert tools.validate_tool(_cfg('search_labels', index=str(idx), classes='a,a')) == ['Class names must be unique.']
    assert tools.validate_tool(_cfg('search_labels', index=str(idx))) == [
        'Give the class names, or a file of them (not both).']
    assert tools.validate_tool(_cfg('search_labels', index=str(idx), classes='a,b', templates=['no slot'])) == [
        'Each prompt template needs {} where the class name goes.']


@pytest.mark.parametrize('tool, values, sent, not_sent', [
    ('search_build', {'add': ['C:/my videos/a b.mp4'], 'recursive': True}, ['--add', '--recursive'], ['--text']),
    ('search_query', {'text': 'a dog', 'top_k': 5, 'add': ['x']}, ['--text', '--top_k'], ['--add', '--classes']),
    ('search_labels', {'classes': 'a,b', 'templates': ['a photo of {}.', '{} here']}, ['--classes', '--templates'],
     ['--text', '--add']),
])
def test_each_card_sends_the_library_and_its_own_settings_only(tool, values, sent, not_sent):
    import search_videos
    argv = runner.tool_argv(_cfg(tool, index='I', device='cpu', **values))
    for flag in ['--index', '--device', *sent]:
        assert flag in argv
    for flag in not_sent:
        assert flag not in argv
    parsed = search_videos.get_parser().parse_args(argv)
    assert parsed.index == 'I' and parsed.device == 'cpu'
    if 'add' in values and tool == 'search_build':
        assert parsed.add == ['C:/my videos/a b.mp4']  # one path per line: spaces survive
    if tool == 'search_labels':
        assert parsed.templates == ['a photo of {}.', '{} here']


def test_the_three_cards_run_the_search_videos_module():
    for tool in tools.SEARCH_TOOLS:
        spec = tools.TOOLS[tool]
        assert spec.script == 'search_videos.py' and spec.module == 'search_videos' and not spec.checkout_only
    assert {o.key for o in co.SEARCH_OPTIONS} == {
        a.dest for a in __import__('search_videos').get_parser()._actions if a.option_strings and a.dest != 'help'}


# --- results ----------------------------------------------------------------------------------------------------------
def test_the_results_view_reads_the_search_the_labels_and_the_index(searched):
    idx, out = searched
    data, moments = tools.read_search_results(out)
    assert tools.search_query_text(data) == '"red"'
    assert moments[0].video == 'a_red_middle.mp4' and moments[0].thumbnail is not None
    assert moments[0].start_sec == pytest.approx(3.0, abs=0.1) and moments[0].match_prob is not None
    titles = [s.title for s in tools.search_sections(out)]
    assert titles[0].startswith('Zero-shot labels for 2 video(s): Red, Green, Blue') and titles[1] == 'Search'
    labels = tools.search_sections(out)[0].table
    assert 'path' not in labels.columns and set(labels['label_1']) == {'Blue', 'Green'}
    index = tools.search_sections(idx)[0]
    assert index.title == 'Index' and dict(index.rows)['Videos in the index'] == 2
    assert tools.read_search_results(idx) == (None, [])


def test_an_unreadable_results_file_is_not_a_crash(tmp_path):
    (tmp_path / 'search_results.json').write_text('{not json', encoding='utf-8')
    assert tools.read_search_results(tmp_path) == (None, [])
    assert tools.search_sections(tmp_path) == []


# --- the page ---------------------------------------------------------------------------------------------------------
@pytest.fixture
def ui(tmp_path, monkeypatch):
    from desktop import analyse_page, app, tool_pages
    monkeypatch.setattr(app, 'SESSION_PATH', tmp_path / 'session.json')
    captured = []

    def fake_worker(*args):
        captured.append(list(args[4]))
        args[6].put(('success', ''))
    monkeypatch.setattr(runner, '_worker_process', fake_worker)
    app.dpg.create_context()
    app.build_ui()
    try:
        yield app, tool_pages, analyse_page, captured
    finally:
        analyse_page.shutdown()
        tool_pages.shutdown()
        app.stop_video_playback(timeout=2)
        app.dpg.destroy_context()


def test_the_page_draws_a_picture_and_a_show_button_per_moment(ui, searched, monkeypatch):
    app, pages, analyse_page, _ = ui
    dpg = app.dpg
    _, out = searched
    shown = []
    monkeypatch.setattr(analyse_page, 'preview_at', lambda path, seconds: shown.append((path, seconds)))
    pages.render_search(out)
    _, moments = tools.read_search_results(out)
    assert all(dpg.does_item_exist(pages.SEARCH_THUMB.format(i)) for i in range(len(moments)))
    buttons = [item for item in dpg.get_item_children(pages.RESULTS['search'], 1) or []]
    show = [b for b in _walk(dpg, pages.RESULTS['search']) if dpg.get_item_label(b) == 'Show in Analyse Video']
    assert len(show) == len(moments) and buttons
    dpg.get_item_callback(show[0])(show[0], None, dpg.get_item_user_data(show[0]))
    assert shown == [(moments[0].path, moments[0].start_sec)]
    assert dpg.get_value('nav_analyse') and dpg.is_item_shown('page_analyse')
    pages.render_search(out)  # drawn again: the old pictures are replaced, not duplicated
    assert dpg.does_item_exist(pages.SEARCH_THUMB.format(0))


def test_pictures_after_a_moment_without_one_are_replaced_too(ui, searched):
    app, pages, _, _ = ui
    dpg = app.dpg
    import search_videos
    idx, _ = searched
    out = idx.parent / 'loose'  # strictness 0: every video's frames count, so two moments with pictures
    search_videos.run(['--index', str(idx), '--text', 'red', '--strictness', '0', '--smooth', '1', '--out', str(out)],
                      embedder_factory=lambda name: ColourEmbedder())
    data = json.loads((out / 'search_results.json').read_text(encoding='utf-8'))
    assert len(data['moments']) >= 2
    first = out / data['moments'][0]['thumbnail']
    hidden = first.with_name('hidden.jpg')
    first.rename(hidden)  # moment 1 has no picture now; moment 2 still has one
    pages.render_search(out)
    assert not dpg.does_item_exist(pages.SEARCH_THUMB.format(0)) and dpg.does_item_exist(pages.SEARCH_THUMB.format(1))
    hidden.rename(first)
    pages.render_search(out)  # tag 1 is made again: it must have been deleted first, or the picture is lost
    shown = [t for t in _walk(dpg, pages.RESULTS['search']) if dpg.get_item_type(t) == 'mvAppItemType::mvImage']
    assert len(shown) == len(data['moments'])


def _walk(dpg, item):
    for slot in (0, 1, 2, 3):
        for child in dpg.get_item_children(item, slot) or []:
            yield child
            yield from _walk(dpg, child)


def test_a_search_without_a_results_folder_gets_one_under_the_index(ui, searched):
    from desktop import option_widgets as ow
    app, pages, _, captured = ui
    idx, _ = searched
    ow.apply(co.SEARCH_OPTIONS, 'srch', {'index': str(idx), 'text': 'a red ball'})
    assert pages.start_search('search_query')
    run = pages._running.pop('search')
    run.handle.thread.join(timeout=10)
    out = Path(app.dpg.get_value('srch_out'))
    assert out.parent == idx / 'results' and run.out == out
    argv = captured[-1]
    assert argv[argv.index('--out') + 1] == str(out) and argv[argv.index('--text') + 1] == 'a red ball'


def test_preview_at_loads_the_video_and_jumps_to_the_time(ui, library, monkeypatch):
    from desktop.video_player import VideoPlayer
    app, _, analyse_page, _ = ui
    seeks = []
    monkeypatch.setattr(VideoPlayer, 'seek', lambda self, s: seeks.append((self.path.name, s)))
    assert analyse_page.preview_at(library / 'a_red_middle.mp4', 3.0) is None
    assert analyse_page._player is not None
    assert Path(analyse_page._original).resolve() == (library / 'a_red_middle.mp4').resolve()
    assert analyse_page.preview_at(library / 'b_all_green.mp4', -2) is None
    assert seeks == [('a_red_middle.mp4', 3.0), ('b_all_green.mp4', 0.0)]
    problem = analyse_page.preview_at(library / 'missing.mp4', 1.0)
    assert problem and len(seeks) == 2


def test_preview_at_waits_for_a_running_analysis(ui, library):
    _, _, analyse_page, _ = ui
    analyse_page._active = object()  # a run in progress (reset before the page shuts down)
    try:
        assert 'busy' in analyse_page.preview_at(library / 'a_red_middle.mp4', 1.0)
    finally:
        analyse_page._active = None
