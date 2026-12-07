"""G1's new pages: Model Selection (select_model.py), Ensemble (ensemble.py) and Features & Probes
(extract_features.py, train_feature_head.py), and G2's Evaluate & Benchmarks (the video evaluators and the benchmark
scripts).

Every control comes from a desktop/cli_options spec, so each flag of these scripts has a widget (checked by
tests/test_gui_coverage.py). Each launch runs the script as a subprocess through desktop/runner.start_tool_run; this
process never imports torch. Results are read back from the output folder by desktop/tools.py.

Like analyse_page.py, the page borrows app.py's building blocks through a Shell instead of importing app.py.
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import dearpygui.dearpygui as dpg
import pandas as pd

from desktop import cli_options as co
from desktop import config as gc
from desktop import dpg_context as ui
from desktop import option_widgets as ow
from desktop import tools
from desktop.log_stream import LineBuffer
from desktop import runner
from desktop.runner import RunHandle, start_tool_run, tool_argv

PREFIX = {'select_model': 'sel', 'ensemble': 'ens', 'extract_features': 'feat', 'train_feature_head': 'probe',
          'analyse_embeddings': 'emb', 'localization_report': 'loc', 'eval_report': 'evrep', 'abstention_fit': 'absfit',
          'run_motion_benchmark': 'motion', 'timeline_untrimmed': 'tlx', 'benchmark_mot17_botsort': 'motpub',
          'benchmark_mot17_e2e': 'mote2e', 'train_cat_detector': 'cat', 'study_grouper_leakage': 'grp',
          'export_events': 'exev', **{tool: 'srch' for tool in tools.SEARCH_TOOLS}}  # F1: one prefix; each card holds different flags
PAGE = {'select_model': 'select', 'ensemble': 'ensemble', 'extract_features': 'features', 'train_feature_head': 'features',
        'analyse_embeddings': 'features', **{tool: 'evaluate' for tool in tools.EVALUATE_TOOLS},
        **{tool: 'search' for tool in tools.SEARCH_TOOLS}}
LOG = {'select': 'select_log', 'ensemble': 'ensemble_log', 'features': 'features_log', 'evaluate': 'evaluate_log',
       'search': 'search_log'}
RESULTS = {'select': 'select_results_container', 'ensemble': 'ensemble_results_container', 'features': 'features_results_container',
           'evaluate': 'evaluate_results_container', 'search': 'search_results_container'}


# G2: the Evaluate & Benchmarks page. Cards group the tools; each tool has its own collapsible block.
EVALUATE_GROUPS = (
    ('EXPORT EVENTS FROM MANY VIDEOS', 'Run a trained model over a folder first (Test page, Timeline on a folder of '
                                       'videos), or use a search or a label project: one table of what happens when, '
                                       'summaries, and one MP4 per event.', ('export_events',)),
    ('SCORE FINISHED RUNS', 'Read what a run already wrote; nothing is trained (Abstention fit runs the model once on '
                            'the calibration rows).', ('localization_report', 'eval_report', 'abstention_fit')),
    ('BENCHMARKS AND EXPERIMENTS', 'These train models or run detectors, usually on the GPU, for minutes to hours. Close '
                                   'other heavy programs first; lower the batch size or workers if memory runs out.',
     ('run_motion_benchmark', 'timeline_untrimmed', 'benchmark_mot17_botsort', 'benchmark_mot17_e2e', 'train_cat_detector',
      'study_grouper_leakage')),
)
EVALUATE_INTRO = {
    'export_events': 'events.csv (every event with its video, times, score and clip), summary_by_label.csv, '
                     'summary_by_video.csv (seconds and share of each label per video). Timeline and search events '
                     'are model output; the events of a label project are yours.',
    'localization_report': 'Detection mAP at tIoU 0.1-0.9, per-class AP and boundary error of predicted segments (e.g. '
                           'an infer.py --timeline run) against ground-truth segments.',
    'eval_report': "Metrics with bootstrap intervals over groups, calibration and a chance row for one evaluation "
                   "folder. Compare two: a paired test of two models' evaluations on the same test set.",
    'abstention_fit': 'Fit a "not sure" rule for a finished run on calibration rows from groups it never saw, with a '
                      'guarantee on the error of the answers it gives. Later Test runs use it automatically.',
    'run_motion_benchmark': 'Synthetic motion tasks where the answer is known (direction, background shortcut, '
                            'periodic motion, speed): compare temporal models on them.',
    'timeline_untrimmed': 'The long-video experiment: trains a clip model on synthetic untrimmed videos, runs it as a '
                          'timeline on held-out videos, and scores mAP against a random control and a pixel oracle.',
    'benchmark_mot17_botsort': "MOT17 with its public detections: ByteTrack, each BoT-SORT piece in turn, and the full "
                               "tracker, scored by TrackEval (HOTA, IDF1, MOTA). Set appearance and Re-ID here.",
    'benchmark_mot17_e2e': "MOT17 end to end: DeepTune's own detectors (prompt 'person') and trackers on the raw "
                           "frames, scored by TrackEval.",
    'train_cat_detector': 'Fine-tune the detector on Oxford-IIIT Pet cat boxes (dogs as negatives); the official test '
                          'images never choose epochs or thresholds.',
    'study_grouper_leakage': 'Does --grouper stop leakage? The same probe trains on a grouped and on a random validation '
                             'split of the same rows (cached features); both are scored on a group-disjoint test list.',
}
EVALUATE_BUTTON = {'export_events': 'Export', 'localization_report': 'Score segments', 'eval_report': 'Write report', 'abstention_fit': 'Fit rule',
                   'run_motion_benchmark': 'Run benchmark', 'timeline_untrimmed': 'Run experiment',
                   'benchmark_mot17_botsort': 'Run benchmark', 'benchmark_mot17_e2e': 'Run benchmark',
                   'train_cat_detector': 'Train', 'study_grouper_leakage': 'Run study'}
COMMAND_TAG = {'select_model': 'select_command', 'ensemble': 'ensemble_command',
               **{tool: f'{tool}_command' for tool in ('extract_features', 'train_feature_head', 'analyse_embeddings',
                                                       *tools.EVALUATE_TOOLS, *tools.SEARCH_TOOLS)}}
SEARCH_BUTTON = {'search_build': 'Add to index', 'search_query': 'Search', 'search_labels': 'Label videos'}
SEARCH_THUMB = 'search_thumb_{}'  # static textures of the moments shown
_search_textures: list = []  # the ones made by the last render_search, deleted before the next


@dataclass
class _Run:
    tool: str
    handle: RunHandle
    started: float
    out: Optional[Path]
    dry_run: bool = False
    argv: list = field(default_factory=list)
    device: str = 'auto'


_shell = None
_running: dict = {}  # page -> _Run
_buffers: dict = {page: LineBuffer() for page in LOG}
# select_model.py: the argv of the last dry run that passed. Start search is enabled only for those exact settings,
# so the counts and time estimate are always seen before a search trains anything. The device it ran on counts too: the
# estimate and the memory checks depend on it.
_checked_select_argv: Optional[list] = None
_checked_select_device: Optional[str] = None


def _colors():
    return _shell.palette


def config(tool: str) -> tools.ToolConfig:
    values, _ = ow.read(tools.TOOLS[tool].specs, PREFIX[tool])
    return tools.ToolConfig(tool, values)


def problems(tool: str, leading: Optional[list] = None) -> list[str]:
    values, found = ow.read(tools.TOOLS[tool].specs, PREFIX[tool])
    return found + tools.validate_tool(tools.ToolConfig(tool, values), leading)


def command_line(tool: str, extra: Optional[list] = None, leading: Optional[list] = None) -> str:
    cfg = config(tool)
    root = Path(gc.__file__).resolve().parents[1]
    entry = ['-m', cfg.spec.module] if cfg.spec.module else [str(root / cfg.spec.script)]
    return subprocess.list2cmdline([sys.executable, *entry, *tool_argv(cfg, extra, leading)])


# --- launching --------------------------------------------------------------------------------------------------------
def start(tool: str, extra: Optional[list] = None, leading: Optional[list] = None) -> bool:
    page = PAGE[tool]
    if page in _running:
        return False
    found = problems(tool, leading)
    status = f'{page}_status'
    if found:
        _say(status, found[0], _colors().warning)
        return False
    cfg = config(tool)
    try:
        handle = start_tool_run(cfg, extra, leading)
    except Exception as exc:  # noqa: BLE001 - shown to the user, as on the other pages
        _say(status, str(exc), _colors().error)
        return False
    _buffers[page].clear()
    dpg.set_value(f'{LOG[page]}_box', '')
    _running[page] = _Run(tool, handle, time.monotonic(), tools.output_folder(cfg, leading), dry_run='--dry_run' in (extra or []),
                          argv=tool_argv(cfg), device=runner.device())
    _say(status, f'Running {cfg.spec.module or cfg.spec.script}...', _colors().analysis)
    _shell.set_status(f'{cfg.spec.title} in progress', _colors().analysis)
    _update_buttons()
    return True


def stop(page: str) -> None:
    run = _running.get(page)
    if run is not None and run.handle.cancel():
        _say(f'{page}_status', 'Stopping...', _colors().warning)


def poll() -> None:
    for page, run in list(_running.items()):
        changed = False
        for _ in range(300):
            try:
                _buffers[page].feed(run.handle.log_queue.get_nowait())
            except queue.Empty:
                break
            changed = True
        if changed:
            dpg.set_value(f'{LOG[page]}_box', _buffers[page].render())
            if dpg.get_value(f'{LOG[page]}_follow'):
                dpg.set_y_scroll(f'{LOG[page]}_window', dpg.get_y_scroll_max(f'{LOG[page]}_window'))
        seconds = int(time.monotonic() - run.started)
        dpg.set_value(f'{page}_elapsed', f'Elapsed  {seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}')
        try:
            status, message = run.handle.done_queue.get_nowait()
        except queue.Empty:
            continue
        while True:
            try:
                _buffers[page].feed(run.handle.log_queue.get_nowait())
            except queue.Empty:
                break
        dpg.set_value(f'{LOG[page]}_box', _buffers[page].render())
        del _running[page]
        finished(page, run, status, message)


def finished(page: str, run: _Run, status: str, message: str) -> None:
    global _checked_select_argv, _checked_select_device
    colors = _colors()
    if status == 'success':
        if run.dry_run:
            _checked_select_argv, _checked_select_device = run.argv, run.device
            _say(f'{page}_status', 'Dry run passed: the counts and the time estimate are in the log above. Start search runs '
                                   'exactly these settings; change any setting and check again.', colors.success)
        else:
            _say(f'{page}_status', 'Complete.', colors.success)
        _shell.set_status(f'{tools.TOOLS[run.tool].title} complete', colors.success)
    elif status == 'cancelled':
        _say(f'{page}_status', 'Stopped. Partial output may remain in the output folder.', colors.warning)
        _shell.set_status('Stopped', colors.warning)
    else:
        _say(f'{page}_status', (message.splitlines() or ['Failed'])[0] + ' See the log.', colors.error)
        _shell.set_status(f'{tools.TOOLS[run.tool].title} failed - check the log', colors.error)
    if run.out is not None:
        show_results(run.tool, run.out)
    _update_buttons()


def shutdown() -> None:
    for run in list(_running.values()):
        run.handle.close()
    _running.clear()


# --- results ----------------------------------------------------------------------------------------------------------
def show_results(tool: str, out: Path) -> None:
    if tool in tools.SEARCH_TOOLS:
        render_search(out)
        return
    reader = {'select_model': tools.selection_sections, 'ensemble': tools.ensemble_sections,
              'extract_features': tools.feature_sections, 'train_feature_head': tools.probe_sections,
              'analyse_embeddings': tools.embedding_analysis_sections}.get(tool, lambda out: tools.tool_sections(tool, out))
    try:
        sections = reader(out)
    except OSError as exc:
        sections = [tools.Section('Could not read', notes=[str(exc)])]
    render_sections(RESULTS[PAGE[tool]], sections, _colors(), f'Nothing to show yet in {out}.')


def render_sections(container: str, sections: list, colors, empty: str = 'Nothing to show yet.') -> None:
    """Draw desktop/tools.Section blocks: a title, label/value rows, notes and an optional table."""
    dpg.delete_item(container, children_only=True)
    if not sections:
        dpg.add_text(empty, parent=container, color=colors.muted, wrap=850)
        return
    for section in sections:
        dpg.add_text(section.title, parent=container, color=colors.analysis)
        if section.rows:
            with dpg.table(parent=container, header_row=False, row_background=True, borders_innerH=True, resizable=True):
                dpg.add_table_column()
                dpg.add_table_column()
                for label, value in section.rows:
                    with dpg.table_row():
                        dpg.add_text(str(label))
                        dpg.add_text(str(value))
        if section.table is not None and not section.table.empty:
            frame = section.table.head(200)
            with dpg.table(parent=container, header_row=True, resizable=True, borders_innerV=True, scrollY=True,
                           scrollX=True, height=min(320, 34 + 30 * len(frame)), policy=dpg.mvTable_SizingFixedFit):
                for column in frame.columns:
                    dpg.add_table_column(label=str(column))
                for _, row in frame.iterrows():
                    with dpg.table_row():
                        for column in frame.columns:
                            value = row[column]
                            dpg.add_text('' if pd.isna(value) else tools.number(value) if isinstance(value, float) else str(value))
        for note in section.notes:
            if note:
                dpg.add_text(str(note), parent=container, color=colors.muted, wrap=850)
        if section.path is not None:
            dpg.add_text(f'From {section.path}', parent=container, color=colors.muted, wrap=850)
        dpg.add_spacer(height=6, parent=container)


# --- small helpers ----------------------------------------------------------------------------------------------------
def _say(tag: str, message: str, color) -> None:
    dpg.set_value(tag, message)
    dpg.configure_item(tag, color=color)


def _update_buttons() -> None:
    select_running = 'select' in _running
    dpg.configure_item('select_check_button', enabled=not select_running)
    dpg.configure_item('select_start_button', enabled=not select_running and _select_checked())
    dpg.configure_item('select_stop_button', enabled=select_running)
    dpg.configure_item('ensemble_start_button', enabled='ensemble' not in _running)
    dpg.configure_item('ensemble_stop_button', enabled='ensemble' in _running)
    for tool in ('extract_features', 'train_feature_head', 'analyse_embeddings'):
        dpg.configure_item(f'{tool}_start_button', enabled='features' not in _running)
    dpg.configure_item('features_stop_button', enabled='features' in _running)
    for tool in tools.EVALUATE_TOOLS:
        dpg.configure_item(f'{tool}_start_button', enabled='evaluate' not in _running)
    dpg.configure_item('eval_report_compare_button', enabled='evaluate' not in _running)
    dpg.configure_item('evaluate_stop_button', enabled='evaluate' in _running)
    for tool in tools.SEARCH_TOOLS:
        dpg.configure_item(f'{tool}_start_button', enabled='search' not in _running)
    dpg.configure_item('search_stop_button', enabled='search' in _running)


def _select_checked() -> bool:
    try:
        return (_checked_select_argv is not None and tool_argv(config('select_model')) == _checked_select_argv
                and _checked_select_device == runner.device())
    except ValueError:
        return False


def on_changed(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    """Any control changed: refresh the command line, the readiness text and the buttons."""
    for tool, tag in COMMAND_TAG.items():
        try:
            dpg.set_value(tag, command_line(tool))
        except ValueError as exc:
            dpg.set_value(tag, str(exc))
    found = problems('select_model')
    resumable = tools.is_resumable(config('select_model').get('out'))
    if found:
        message, color = found[0], _colors().warning
    elif _select_checked():
        message, color = 'Checked. Start search runs these settings.', _colors().success
    else:
        message, color = ('Check the grid first: the dry run prints the candidate count and the time estimate.'
                          + (' This folder already holds a search, which will resume.' if resumable else '')), _colors().analysis
    if 'select' not in _running:
        _say('select_status', message, color)
    _update_buttons()


def _results_tool() -> str:
    """The Evaluate & Benchmarks tool picked in the results view."""
    title = dpg.get_value('evaluate_results_tool')
    return next((tool for tool in tools.EVALUATE_TOOLS if tools.TOOLS[tool].title == title), tools.EVALUATE_TOOLS[0])


def _open_folder(path) -> None:
    try:
        if path is None or not Path(path).expanduser().is_dir():
            raise ValueError('Run it first, or choose an existing output folder.')
        target = str(Path(path).expanduser().resolve())
        if hasattr(os, 'startfile'):
            os.startfile(target)
        else:
            subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', target])
    except (OSError, ValueError) as exc:
        _shell.set_status(str(exc), _colors().error)


def on_check_grid(sender: Any = 0, app_data: Any = None) -> None:
    start('select_model', ['--dry_run'])


def on_start_search(sender: Any = 0, app_data: Any = None) -> None:
    if not _select_checked():
        _say('select_status', 'Check the grid first (dry run) with these exact settings.', _colors().warning)
        _update_buttons()
        return
    start('select_model')


def on_refresh(sender: Any = 0, app_data: Any = None, user_data: str = 'select_model') -> None:
    out = tools.output_folder(config(user_data))
    if out is None:
        _shell.set_status('Choose the output folder first.', _colors().warning)
        return
    show_results(user_data, out)


def on_fill_runs(sender: Any = 0, app_data: Any = None) -> None:
    """Fill the ensemble's runs with every video run under the Run page's output folder that has weights."""
    base = (_shell.output_folder() or '').strip()
    if not base:
        _shell.set_status('Choose an output folder on the Run page first.', _colors().warning)
        return
    members = []
    for run_dir in gc.list_runs(Path(base).expanduser()):
        results = gc.read_run_results(run_dir)
        if results.checkpoint_path is not None and (results.cli_arguments or {}).get('modality') == 'video':
            members.append(str(results.checkpoint_path))
    spec = co.by_key(co.ENSEMBLE_OPTIONS)['runs']
    dpg.set_value(ow.tag('ens', spec), '\n'.join(members))
    _shell.set_status(f'{len(members)} video run(s) with weights found. Remove the ones you do not want.', _colors().success)
    on_changed()


# --- F1: Search Videos --------------------------------------------------------------------------------------------------
def start_search(tool: str) -> bool:
    """A search or label run with no results folder chosen gets <index>/results/<time>, filled in where the user sees it,
    so the results view knows where to read."""
    if tool != 'search_build' and not config(tool).get('out') and config(tool).get('index'):
        folder = Path(config(tool).get('index')).expanduser() / 'results' / time.strftime('%Y%m%d_%H%M%S')
        dpg.set_value(ow.tag(PREFIX[tool], co.by_key(co.SEARCH_LIBRARY_OPTIONS)['out']), str(folder))
        on_changed()
    return start(tool)


def _show_moment(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    """Open the moment in Analyse Video's preview at its start."""
    from desktop import analyse_page
    path, seconds = user_data
    nav = 'nav_analyse'
    callback = dpg.get_item_callback(nav) if dpg.does_item_exist(nav) else None
    if callback is not None:
        callback(nav, True, 'analyse')
    problem = analyse_page.preview_at(path, seconds)
    if problem:
        _shell.set_status(problem, _colors().warning)
    else:
        _shell.set_status(f'Showing {Path(path).name} from {seconds:.1f} s', _colors().success)


def render_search(out: Path) -> None:
    """The search's header and labels (desktop/tools.search_sections), then each moment with its thumbnail and a
    button that shows it in Analyse Video."""
    container, colors = RESULTS['search'], _colors()
    render_sections(container, tools.search_sections(out), colors, f'Nothing to show yet in {out}.')
    _, moments = tools.read_search_results(out)
    while _search_textures:  # every one made last time, even after a moment that had no picture
        tag = _search_textures.pop()
        if dpg.does_item_exist(tag):
            dpg.delete_item(tag)
    for i, m in enumerate(moments):
        with ui.group(horizontal=True, parent=container):
            shown = False
            if m.thumbnail is not None:
                try:
                    width, height, _, data = dpg.load_image(str(m.thumbnail))
                    dpg.add_static_texture(width, height, data, tag=SEARCH_THUMB.format(i), parent='preview_textures')
                    _search_textures.append(SEARCH_THUMB.format(i))
                    scale = min(1.0, 160 / max(width, height))
                    dpg.add_image(SEARCH_THUMB.format(i), width=round(width * scale), height=round(height * scale))
                    shown = True
                except Exception:  # noqa: BLE001 - an unreadable thumbnail is skipped, not a crash
                    pass
            if not shown:
                dpg.add_text('(no picture)', color=colors.muted)
            with ui.group():
                match = '' if m.match_prob is None else f'   match {m.match_prob:.0%}'
                dpg.add_text(f'{m.rank}. {m.video}   {m.start_sec:.1f}-{m.end_sec:.1f} s   best at {m.peak_sec:.1f} s',
                             color=colors.analysis)
                dpg.add_text(f'score {m.score:.3f}{match}', color=colors.muted)
                dpg.add_button(label='Show in Analyse Video', callback=_show_moment, user_data=(m.path, m.start_sec))
        dpg.add_spacer(height=4, parent=container)


# --- building ---------------------------------------------------------------------------------------------------------
def _launch_row(page: str, buttons: list) -> None:
    with ui.group(horizontal=True):
        for tag, label, callback, user_data, primary in buttons:
            button = dpg.add_button(tag=tag, label=label, callback=callback, user_data=user_data, height=44)
            if primary:
                dpg.bind_item_theme(button, _shell.themes['run_button'])
        dpg.add_text('Elapsed  00:00:00', tag=f'{page}_elapsed', color=_colors().muted)


def _log_card(page: str, out_getter) -> None:
    with _shell.card('LIVE OUTPUT'):
        with ui.group(horizontal=True):
            dpg.add_checkbox(tag=f'{LOG[page]}_follow', label='Follow output', default_value=True)
            dpg.add_button(label='Open output folder', callback=lambda: _open_folder(out_getter()))
        with ui.child_window(tag=f'{LOG[page]}_window', height=220, horizontal_scrollbar=True):
            dpg.add_text('', tag=f'{LOG[page]}_box', wrap=0)


def _command(tag: str) -> None:
    with ui.collapsing_header(label='Reproducible command'):
        dpg.add_input_text(tag=tag, readonly=True, multiline=True, width=-1, height=70)


def build(shell) -> None:
    global _shell, _checked_select_argv
    _shell = shell
    _running.clear()
    _checked_select_argv = None
    colors = shell.palette
    with ui.group(tag='page_select', show=False):
        shell.heading('Model selection', 'Pick the best video model of a grid by grouped cross-validation. A sealed test set '
                                         'is set aside first, and only the final winner is scored on it, once.')
        with shell.card('SEARCH'):
            ow.render(co.SELECT_OPTIONS, 'sel', on_changed, open_sections=(co.G_DATA, co.G_GRID), sections=co.SELECT_SECTIONS)
        dpg.add_spacer(height=10)
        with shell.card('CHECK, THEN SEARCH'):
            dpg.add_text('1. Check the grid: a dry run prints the candidate count and a rough time estimate, and trains '
                         'nothing.  2. Start the search with the same settings. Rerunning into the same folder resumes.',
                         color=colors.muted, wrap=850)
            _launch_row('select', [('select_check_button', 'Check grid and estimate (dry run)', on_check_grid, None, False),
                                   ('select_start_button', 'Start search', on_start_search, None, True),
                                   ('select_stop_button', 'Stop', lambda: stop('select'), None, False)])
            dpg.add_text('', tag='select_status', color=colors.analysis, wrap=850)
            _command('select_command')
        dpg.add_spacer(height=10)
        _log_card('select', lambda: tools.output_folder(config('select_model')))
        dpg.add_spacer(height=10)
        with shell.card('RESULTS'):
            dpg.add_button(label='Refresh', callback=on_refresh, user_data='select_model')
            with ui.child_window(tag=RESULTS['select'], height=420, horizontal_scrollbar=True):
                dpg.add_text('The sealed-test score, the winner and the leaderboard appear here.', color=colors.muted)

    with ui.group(tag='page_ensemble', show=False):
        shell.heading('Ensemble', 'Average class probabilities across trained video runs, or across finished predictions '
                                  'tables. Class indices are verified unless you allow otherwise.')
        with shell.card('MEMBERS AND DATA'):
            dpg.add_button(label='Fill runs from the output folder', callback=on_fill_runs)
            ow.render(co.ENSEMBLE_OPTIONS, 'ens', on_changed, headers=False)
        dpg.add_spacer(height=10)
        with shell.card('LAUNCH'):
            _launch_row('ensemble', [('ensemble_start_button', 'Run ensemble', lambda: start('ensemble'), None, True),
                                     ('ensemble_stop_button', 'Stop', lambda: stop('ensemble'), None, False)])
            dpg.add_text('', tag='ensemble_status', color=colors.analysis, wrap=850)
            _command('ensemble_command')
        dpg.add_spacer(height=10)
        _log_card('ensemble', lambda: tools.output_folder(config('ensemble')))
        dpg.add_spacer(height=10)
        with shell.card('RESULTS'):
            dpg.add_button(label='Refresh', callback=on_refresh, user_data='ensemble')
            with ui.child_window(tag=RESULTS['ensemble'], height=360, horizontal_scrollbar=True):
                dpg.add_text('ensemble.json, the metrics and the predictions appear here.', color=colors.muted)

    with ui.group(tag='page_features', show=False):
        shell.heading('Features & probes', 'Decode once, extract features once: cache snippet features with a frozen '
                                           'backbone, then train a light probe on them in seconds.')
        with shell.card('1. EXTRACT FEATURES'):
            ow.render(co.EXTRACT_OPTIONS, 'feat', on_changed, headers=False)
            _launch_row('features_extract', [('extract_features_start_button', 'Extract features',
                                              lambda: start('extract_features'), None, True)])
            _command('extract_features_command')
        dpg.add_spacer(height=10)
        with shell.card('2. TRAIN A PROBE'):
            ow.render(co.PROBE_OPTIONS, 'probe', on_changed, headers=False)
            _launch_row('features_probe', [('train_feature_head_start_button', 'Train probe',
                                            lambda: start('train_feature_head'), None, True)])
            _command('train_feature_head_command')
        dpg.add_spacer(height=10)
        with shell.card('3. CLUSTER CLIPS AND FIND UNUSUAL ONES'):
            dpg.add_text('From a run\'s clip embeddings: PCA and LDA, K-Means and hierarchical clustering (checked '
                         'against the labels when there are any), and an autoencoder that flags clips unlike the rest.',
                         color=colors.muted, wrap=850)
            ow.render(co.EMBEDDING_ANALYSIS_OPTIONS, 'emb', on_changed, headers=False)
            _launch_row('features_embeddings', [('analyse_embeddings_start_button', 'Analyse embeddings',
                                                 lambda: start('analyse_embeddings'), None, True)])
            _command('analyse_embeddings_command')
        dpg.add_spacer(height=10)
        with shell.card('STATUS'):
            with ui.group(horizontal=True):
                dpg.add_button(tag='features_stop_button', label='Stop', callback=lambda: stop('features'), enabled=False)
                dpg.add_text('Elapsed  00:00:00', tag='features_elapsed', color=colors.muted)
            dpg.add_text('', tag='features_status', color=colors.analysis, wrap=850)
        dpg.add_spacer(height=10)
        _log_card('features', lambda: (_running['features'].out if 'features' in _running else
                                       tools.output_folder(config('train_feature_head')) or tools.output_folder(config('extract_features'))))
        dpg.add_spacer(height=10)
        with shell.card('RESULTS'):
            with ui.group(horizontal=True):
                dpg.add_button(label='Show feature folder', callback=on_refresh, user_data='extract_features')
                dpg.add_button(label='Show probe results', callback=on_refresh, user_data='train_feature_head')
                dpg.add_button(label='Show embedding analysis', callback=on_refresh, user_data='analyse_embeddings')
            with ui.child_window(tag=RESULTS['features'], height=320, horizontal_scrollbar=True):
                dpg.add_text('The feature folder, the probe metrics and the embedding analysis appear here.', color=colors.muted)

    with ui.group(tag='page_evaluate', show=False):
        shell.heading('Evaluate & benchmarks', 'Score finished runs (timelines, test predictions, "not sure" rules) and '
                                               'rerun the project\'s benchmarks and experiments. One job at a time.')
        for group, intro, names in EVALUATE_GROUPS:
            with shell.card(group):
                dpg.add_text(intro, color=colors.muted, wrap=850)
                for tool in names:
                    spec = tools.TOOLS[tool]
                    with ui.collapsing_header(label=spec.title, default_open=False):
                        dpg.add_text(EVALUATE_INTRO[tool], color=colors.muted, wrap=850)
                        if spec.checkout_only and getattr(sys, 'frozen', False):
                            dpg.add_text(f'Runs only from a source checkout: {spec.script} is not in the packaged app.',
                                         color=colors.warning, wrap=850)
                        ow.render(spec.specs, PREFIX[tool], on_changed, headers=False)
                        buttons = [(f'{tool}_start_button', EVALUATE_BUTTON[tool], lambda s, a, u: start(u), tool, True)]
                        if tool == 'eval_report':
                            buttons.append(('eval_report_compare_button', 'Compare two (paired)',
                                            lambda: start('eval_report', leading=['compare']), None, False))
                        _launch_row(f'evaluate_{tool}', buttons)
                        _command(COMMAND_TAG[tool])
            dpg.add_spacer(height=10)
        with shell.card('STATUS'):
            with ui.group(horizontal=True):
                dpg.add_button(tag='evaluate_stop_button', label='Stop', callback=lambda: stop('evaluate'), enabled=False)
                dpg.add_text('Elapsed  00:00:00', tag='evaluate_elapsed', color=colors.muted)
            dpg.add_text('', tag='evaluate_status', color=colors.analysis, wrap=850)
        dpg.add_spacer(height=10)
        _log_card('evaluate', lambda: (_running['evaluate'].out if 'evaluate' in _running else
                                       tools.output_folder(config(_results_tool()))))
        dpg.add_spacer(height=10)
        with shell.card('RESULTS'):
            with ui.group(horizontal=True):
                dpg.add_combo(tag='evaluate_results_tool', items=[tools.TOOLS[t].title for t in tools.EVALUATE_TOOLS],
                              default_value=tools.TOOLS[tools.EVALUATE_TOOLS[0]].title, width=360)
                dpg.add_button(label='Show results', callback=lambda: on_refresh(user_data=_results_tool()))
            dpg.add_text('Reads the output folder set in that tool above (Evaluation report: its evaluation folder; '
                         'Abstention fit: the folder of the weights). Compare two prints its result in the log.',
                         color=colors.muted, wrap=850)
            with ui.child_window(tag=RESULTS['evaluate'], height=420, horizontal_scrollbar=True):
                dpg.add_text('Reports, tables and benchmark scores appear here.', color=colors.muted)

    with ui.group(tag='page_search', show=False):
        shell.heading('Search videos', 'Find moments in your videos by describing them, or by an example picture, and '
                                       'label videos with your own class names. No training: SigLIP compares pictures '
                                       'and words. Results are model output, not checked.')
        with shell.card('YOUR LIBRARY'):
            ow.render(co.SEARCH_LIBRARY_OPTIONS, 'srch', on_changed, headers=False)
        dpg.add_spacer(height=10)
        cards = (('search_build', '1. ADD VIDEOS TO THE INDEX', co.SEARCH_BUILD_OPTIONS,
                  'One frame per second is turned into numbers the search compares. Do this once per folder; later only '
                  'new or changed videos are processed.'),
                 ('search_query', '2. FIND MOMENTS', co.SEARCH_QUERY_OPTIONS,
                  'Describe what you are looking for, or give an example picture or a frame of a video.'),
                 ('search_labels', '3. LABEL VIDEOS WITHOUT TRAINING', co.SEARCH_LABEL_OPTIONS,
                  'Give a few class names; each video gets the ones that fit it best.'))
        for tool, title, specs, intro in cards:
            with shell.card(title):
                dpg.add_text(intro, color=colors.muted, wrap=850)
                ow.render(specs, 'srch', on_changed, headers=False)
                _launch_row(f'search_{tool}', [(f'{tool}_start_button', SEARCH_BUTTON[tool],
                                                lambda s, a, u: start_search(u), tool, True)])
                _command(COMMAND_TAG[tool])
            dpg.add_spacer(height=10)
        with shell.card('STATUS'):
            with ui.group(horizontal=True):
                dpg.add_button(tag='search_stop_button', label='Stop', callback=lambda: stop('search'), enabled=False)
                dpg.add_text('Elapsed  00:00:00', tag='search_elapsed', color=colors.muted)
            dpg.add_text('', tag='search_status', color=colors.analysis, wrap=850)
        dpg.add_spacer(height=10)
        _log_card('search', lambda: (_running['search'].out if 'search' in _running else
                                     tools.output_folder(config('search_query')) or tools.output_folder(config('search_build'))))
        dpg.add_spacer(height=10)
        with shell.card('RESULTS'):
            with ui.group(horizontal=True):
                dpg.add_button(label='Show last search or labels', callback=on_refresh, user_data='search_query')
                dpg.add_button(label='Show the index', callback=on_refresh, user_data='search_build')
            with ui.child_window(tag=RESULTS['search'], height=520, horizontal_scrollbar=True):
                dpg.add_text('Moments, with a picture each, appear here.', color=colors.muted)
    on_changed()
