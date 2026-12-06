"""The Label Videos page (feature F2): mark time ranges in your own videos, take a model's proposals and correct
them, and export a training list and ground truth. The project logic is analysis/labelling.py (torch-free); this
module only draws it. Every change is saved to the project file at once, so nothing is lost when the app closes.

app.py hands over its building blocks in analyse_page.Shell, as for the other pages.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import dearpygui.dearpygui as dpg

from analysis import labelling as lb
from analysis.video_search import list_videos
from desktop import dpg_context as ui
from desktop.video_player import VideoPlayer

PAGE = 'page_label'
PREVIEW = 'label_preview'
TEXTURE = 'label_texture'
IMAGE = 'label_image'
TABLE = 'label_segment_table'
STEP_SEC = 1.0

_shell = None
_project: Optional[lb.LabelProject] = None
_video: Optional[str] = None
_selected: Optional[lb.Segment] = None
_player: Optional[VideoPlayer] = None
_texture_size: Optional[tuple[int, int]] = None
_save_error: Optional[str] = None  # the last save failed: every message says so until a save works


# --- messages ---------------------------------------------------------------------------------------------------------
def _say(text: str, kind: str = 'info') -> None:
    colors = _shell.palette
    if _save_error is not None:
        text, kind = f'NOT SAVED ({_save_error}); the change is only in this window. {text}', 'error'
    color = {'info': colors.analysis, 'ok': colors.success, 'error': colors.error, 'warning': colors.warning}[kind]
    dpg.set_value('label_message', text)
    dpg.configure_item('label_message', color=color)


def _need_project() -> Optional[lb.LabelProject]:
    if _project is None:
        _say('Open or create a label project first (card 1).', 'error')
    return _project


def _save() -> bool:
    global _save_error
    if _project is None or _project.path is None:
        return True
    try:
        _project.save()
    except OSError as exc:
        _save_error = f'{type(exc).__name__}: {exc}'
        return False
    _save_error = None
    return True


# --- project ----------------------------------------------------------------------------------------------------------
def on_open_project(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    global _project, _video, _selected
    text = str(dpg.get_value('label_project_input') or '').strip().strip('"')
    if not text:
        _say('Give a project file, for example D:/labels/my_project.json.', 'error')
        return
    path = Path(text).expanduser()
    if path.suffix.lower() != '.json':
        path = path / 'labels.json' if path.is_dir() or not path.suffix else path.with_suffix('.json')
    try:
        project = lb.LabelProject.open_or_create(path)
        if not path.exists():
            project.save()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _say(f'Could not open {path}: {exc}', 'error')
        return
    global _save_error
    _project, _video, _selected, _save_error = project, None, None, None
    dpg.set_value('label_project_input', str(path))
    dpg.set_value('label_export_input', str(path.parent / f'{path.stem}_export'))  # never another project's folder
    dpg.set_value('label_name_input', '')
    _refresh_all()
    _choose_video(project.videos[0] if project.videos else None)
    if project.load_problems:  # opened anyway: nothing the user marked is dropped
        _say(f'Opened {path}, with {len(project.load_problems)} problem(s): ' + '; '.join(project.load_problems[:4])
             + ('; ...' if len(project.load_problems) > 4 else '') + '.', 'warning')
        return
    _say(f'Opened {path}' if project.videos else f'New project {path}: add videos to it.', 'ok')


def on_add_videos(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    project = _need_project()
    if project is None:
        return
    text = str(dpg.get_value('label_add_input') or '').strip().strip('"')
    if not text:
        _say('Give a video or a folder of videos.', 'error')
        return
    try:
        found = list_videos([text], recursive=bool(dpg.get_value('label_add_recursive')))
    except (OSError, ValueError) as exc:
        _say(str(exc), 'error')
        return
    if not found:
        _say(f'No videos found in {text}.', 'error')
        return
    added = project.add_videos(found, duration_of=lb.video_duration, frame_sec_of=lb.video_frame_sec)
    _save()
    _refresh_all()
    if _video is None and project.videos:
        _choose_video(project.videos[0])
    _say(f'Added {added} video(s)' + (f' ({len(found) - added} already in the project)' if len(found) > added else '')
         + '.', 'ok')


def on_video_chosen(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    if _project is None:
        return
    names = _video_names()
    if app_data in names:
        _choose_video(_project.videos[names.index(app_data)])


def on_remove_video(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    project = _need_project()
    if project is None or _video is None:
        return
    gone = project.remove_video(_video)
    _save()
    _refresh_all()
    _choose_video(project.videos[0] if project.videos else None)
    _say(f'Removed the video and its {gone} segment(s).', 'ok')


def _video_names() -> list[str]:
    if _project is None:
        return []
    return [f'{i + 1:>3}. {Path(v).name}' + ('  (held out)' if _project.is_held_out(v) else '')
            for i, v in enumerate(_project.videos)]


def on_held_out(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    if _project is None or _video is None:
        dpg.set_value('label_held_out', False)
        return
    _project.set_held_out(_video, bool(dpg.get_value('label_held_out')))
    _save()
    names = _video_names()
    dpg.configure_item('label_video_list', items=names)
    dpg.set_value('label_video_list', names[_project.videos.index(_video)])
    _say('This video is held out: its segments go to the ground truth only, never to training.'
         if _project.is_held_out(_video) else 'This video is used for training again.', 'ok')


def on_fully_labelled(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    if _project is None or _video is None:
        dpg.set_value('label_fully_labelled', False)
        return
    _project.set_fully_labelled(_video, bool(dpg.get_value('label_fully_labelled')))
    _save()
    _say('Every action in this video is marked: its gaps export as the background label (Export, below).'
         if _project.is_fully_labelled(_video) else 'Gaps in this video are no longer exported as background.', 'ok')


def on_set_group(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    if _project is None or _video is None:
        return
    try:
        _project.set_group(_video, dpg.get_value('label_group_input'))
    except ValueError as exc:
        _say(str(exc).capitalize() + '.', 'error')
        return
    _save()
    group = _project.video_groups()[lb._key(_video)]
    _say(f'Group of this video: {group}. Videos with the same group always land in the same split.', 'ok')


def _choose_video(video: Optional[str]) -> None:
    global _video, _selected
    _video, _selected = video, None
    _stop_player()
    names = _video_names()
    dpg.configure_item('label_video_list', items=names)
    if video is None:
        dpg.set_value('label_video_list', '')
        dpg.set_value('label_video_status', 'No video chosen.')
        dpg.set_value('label_held_out', False)
        dpg.set_value('label_fully_labelled', False)
        dpg.set_value('label_group_input', '')
        _refresh_segments()
        return
    dpg.set_value('label_video_list', names[_project.videos.index(video)])
    dpg.set_value('label_held_out', _project.is_held_out(video))
    dpg.set_value('label_fully_labelled', _project.is_fully_labelled(video))
    dpg.set_value('label_group_input', _project.groups.get(lb._key(video), ''))
    if not Path(video).is_file():
        dpg.set_value('label_video_status', f'Missing on disk: {video}')
    else:
        _play(Path(video))
        d = _project.durations.get(lb._key(video))
        dpg.set_value('label_video_status', f'{Path(video).name}' + (f'  |  {d:.1f} s' if d else ''))
    _refresh_segments()


# --- player -----------------------------------------------------------------------------------------------------------
def _play(path: Path) -> None:
    global _player
    _stop_player()
    _player = VideoPlayer(path, autoplay=False, loop=False)
    dpg.configure_item('label_player_controls', show=True)


def _stop_player() -> None:
    global _player, _texture_size
    if _player is not None:
        _player.close(timeout=0)
        _player = None
    _texture_size = None
    for tag in (IMAGE, TEXTURE):
        if dpg.does_item_exist(tag):
            dpg.delete_item(tag)
    if dpg.does_item_exist('label_player_controls'):
        dpg.configure_item('label_player_controls', show=False)


def position() -> float:
    return float(_player.state.position) if _player is not None else 0.0


def seek(seconds: float) -> None:
    if _player is not None:
        _player.seek(max(0.0, float(seconds)))


def on_play_pause(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    if _player is not None:
        _player.pause() if _player.state.playing else _player.play()


def on_step(sender: Any = 0, app_data: Any = None, user_data: Any = 0.0) -> None:
    seek(position() + float(user_data))


def on_seek(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    seek(float(app_data))


def _clock(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, float(seconds)), 60)
    return f'{int(minutes)}:{rest:05.2f}'


def _poll_player() -> None:
    global _texture_size
    if _player is None:
        return
    state, frame = _player.poll()
    if frame is not None:
        if _texture_size != (frame.width, frame.height) or not dpg.does_item_exist(TEXTURE):
            for tag in (IMAGE, TEXTURE):
                if dpg.does_item_exist(tag):
                    dpg.delete_item(tag)
            dpg.add_dynamic_texture(frame.width, frame.height, frame.pixels, tag=TEXTURE, parent='preview_textures')
            _texture_size = (frame.width, frame.height)
        else:
            dpg.set_value(TEXTURE, frame.pixels)
        if not dpg.does_item_exist(IMAGE):
            scale = min(640 / frame.width, 360 / frame.height, 1.0)
            dpg.add_image(TEXTURE, tag=IMAGE, parent=PREVIEW, width=round(frame.width * scale),
                          height=round(frame.height * scale))
    ready = state.ready and not state.error
    dpg.configure_item('label_play_button', label='Pause' if state.playing else 'Play', enabled=ready)
    dpg.configure_item('label_seek_slider', enabled=ready and state.duration > 0, max_value=max(state.duration, 0.01))
    if not dpg.is_item_active('label_seek_slider'):
        dpg.set_value('label_seek_slider', state.position)
    dpg.set_value('label_time_text', f'{_clock(state.position)} / {_clock(state.duration) if state.duration else "--"}')
    if state.error:
        dpg.set_value('label_video_status', f'Could not play this video: {state.error}')


# --- segments ---------------------------------------------------------------------------------------------------------
def on_mark(sender: Any = 0, app_data: Any = None, user_data: Any = 'start') -> None:
    dpg.set_value(f'label_{user_data}_input', round(position(), 2))


def _fields() -> tuple[float, float, str]:
    return (float(dpg.get_value('label_start_input')), float(dpg.get_value('label_end_input')),
            str(dpg.get_value('label_name_input') or '').strip())


def on_add_segment(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    project = _need_project()
    if project is None:
        return
    if _video is None:
        _say('Choose a video first.', 'error')
        return
    start, end, name = _fields()
    try:
        seg = project.add_segment(_video, start, end, name)
    except ValueError as exc:
        _say(f'Not added: {exc}.', 'error')
        return
    _save()
    _refresh_after_change()
    dpg.set_value('label_start_input', seg.end_sec)
    _say(f'Added {seg.label!r} {seg.start_sec:.2f}-{seg.end_sec:.2f} s.', 'ok')


def on_select_segment(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    global _selected
    _selected = user_data
    dpg.set_value('label_start_input', user_data.start_sec)
    dpg.set_value('label_end_input', user_data.end_sec)
    dpg.set_value('label_name_input', user_data.label)
    seek(user_data.start_sec)
    dpg.set_value('label_selected_text', f'Selected: {user_data.label} {user_data.start_sec:.2f}-{user_data.end_sec:.2f} s '
                                         f'({user_data.status}). Change the fields and press "Save changes".')
    dpg.configure_item('label_update_button', enabled=True)


def on_update_segment(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    if _project is None or _selected is None:
        return
    start, end, name = _fields()
    try:
        _project.update_segment(_selected, start, end, name)
    except ValueError as exc:
        _say(f'Not changed: {exc}.', 'error')
        return
    _save()
    _refresh_after_change()
    _say('Saved the change.', 'ok')


def on_accept(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    try:
        _project.accept(user_data)
    except ValueError as exc:
        _say(f'Not accepted: {exc}. Change or delete the other segment first.', 'error')
        return
    _save()
    _refresh_after_change()
    _say(f'Accepted {user_data.label!r} {user_data.start_sec:.2f}-{user_data.end_sec:.2f} s.', 'ok')


def on_delete(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    global _selected
    _project.remove_segment(user_data)
    if _selected is user_data:
        _selected = None
    _save()
    _refresh_after_change()
    _say('Deleted.', 'ok')


def on_reject_proposals(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    project = _need_project()
    if project is None:
        return
    gone = project.reject_proposals(None if dpg.get_value('label_reject_all') else _video)
    _save()
    _refresh_after_change()
    _say(f'Removed {gone} proposal(s).', 'ok')


# --- proposals --------------------------------------------------------------------------------------------------------
def on_import_timeline(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    project = _need_project()
    if project is None:
        return
    folder = Path(str(dpg.get_value('label_timeline_input') or '').strip().strip('"'))
    if not (folder / 'timeline_run.json').is_file() or not (folder / 'segments.csv').is_file():
        _say(f'{folder} is not a timeline run (it needs timeline_run.json and segments.csv from infer.py --timeline).',
             'error')
        return
    skip = [s.strip() for s in str(dpg.get_value('label_timeline_skip') or '').split(',') if s.strip()]
    try:
        added, skipped = project.import_timeline(folder, float(dpg.get_value('label_timeline_min')), skip)
    except (OSError, ValueError, KeyError) as exc:
        _say(f'Could not read the timeline: {exc}', 'error')
        return
    _after_import(added, skipped)


def on_import_search(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    project = _need_project()
    if project is None:
        return
    folder = Path(str(dpg.get_value('label_search_input') or '').strip().strip('"'))
    name = str(dpg.get_value('label_search_label') or '').strip()
    if not (folder / 'search_results.json').is_file():
        _say(f'{folder} is not a search result (no search_results.json from the Search Videos page).', 'error')
        return
    if not name:
        _say('Give the label the found moments should get.', 'error')
        return
    try:
        added, skipped = project.import_search(folder, name, int(dpg.get_value('label_search_top')) or None)
    except (OSError, ValueError, KeyError) as exc:
        _say(f'Could not read the search: {exc}', 'error')
        return
    _after_import(added, skipped)


def _after_import(added: int, skipped: int = 0) -> None:
    _save()
    _refresh_all()
    if _video is None and _project.videos:
        _choose_video(_project.videos[0])
    else:
        _refresh_segments()
    _say(f'{added} proposal(s) added' + (f', {skipped} skipped (video missing, or the segment does not fit)'
                                         if skipped else '') + '. Check each one: Accept, change it, or Delete.', 'ok')


# --- export -----------------------------------------------------------------------------------------------------------
def on_export(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    project = _need_project()
    if project is None:
        return
    out = Path(str(dpg.get_value('label_export_input') or '').strip().strip('"'))
    if not str(out) or str(out) == '.':
        _say('Give an export folder.', 'error')
        return
    background = str(dpg.get_value('label_background_input') or '').strip() or None
    window = float(dpg.get_value('label_window_input') or 0.0)
    try:
        manifest = project.export_manifest(out / 'training_list.csv', background_label=background,
                                           window_sec=window if window > 0 else None)
        truth = project.export_ground_truth(out / 'ground_truth.csv')
    except (OSError, ValueError) as exc:
        _say(f'Not exported: {exc}.', 'error')
        return
    warnings = project.training_warnings() + export_notes(manifest)
    _say(train_message(project, manifest, truth) + ('  ' + ' '.join(warnings) if warnings else ''),
         'warning' if warnings else 'ok')


def export_notes(manifest: Path) -> list[str]:
    """What the export record says the user should know: the share from model proposals, background gaps that could
    not be cut (unknown length), clips shorter than the window."""
    import json
    try:
        record = json.loads(manifest.with_suffix('.export.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    notes = []
    if record.get('segments_from_model_proposals'):
        notes.append(f"{record['share_from_model_proposals']:.0%} of the exported segments are accepted model "
                     'proposals.')
    background = record.get('background') or {}
    if background.get('pending_proposals'):
        notes.append(f"{background['pending_proposals']} model proposal(s) in fully labelled videos are not reviewed "
                     'yet; their time is left out of the background, and out of the list.')
    if background.get('also_an_action_label'):
        notes.append(f"The background label '{background['label']}' is also an action label, so the gaps were "
                     'added to that action.')
    missing = background.get('videos_without_length') or []
    if missing:
        notes.append(f"No background from {', '.join(missing)}: the video's length is unknown.")
    if record.get('clips_shorter_than_window'):
        notes.append(f"{record['clips_shorter_than_window']} exported clip(s) are shorter than the window.")
    return notes


def train_message(project: lb.LabelProject, manifest: Path, truth: Path) -> str:
    """The export message: the deeptune.py command that trains on the list (the same flags the tests run)."""
    args = ' '.join(f'"{a}"' if ' ' in a else a for a in project.train_args(manifest))
    return (f'Exported. Train with: python deeptune.py {args} --model_version <model>. Ground truth for the '
            f'localisation report and infer.py --timeline --ground_truth: {truth}.')


# --- drawing ----------------------------------------------------------------------------------------------------------
def _refresh_after_change() -> None:
    _refresh_segments()
    _refresh_summary()


def _refresh_all() -> None:
    dpg.configure_item('label_video_list', items=_video_names())
    dpg.configure_item('label_name_input', items=list(_project.labels) if _project else [])
    _refresh_summary()


def _refresh_summary() -> None:
    if _project is None:
        dpg.set_value('label_summary', 'No project open.')
        return
    s = _project.summary()
    lines = [f"{s['videos']} video(s), {s['labelled_videos']} with labels; {s['confirmed']} confirmed segment(s), "
             f"{s['proposed']} proposed."]
    lines += [f"  {k}: {v['segments']} segment(s), {v['seconds']:.1f} s, in {v['videos']} video(s)"
              for k, v in s['per_label'].items()]
    dpg.set_value('label_summary', '\n'.join(lines))
    dpg.configure_item('label_name_input', items=list(_project.labels))


def _refresh_segments() -> None:
    global _selected
    if dpg.does_item_exist(TABLE):
        dpg.delete_item(TABLE, children_only=True, slot=1)
    if _selected is not None and (_project is None or _selected not in _project.segments):
        _selected = None
    dpg.configure_item('label_update_button', enabled=_selected is not None)
    if _selected is None:
        dpg.set_value('label_selected_text', 'Click "Go" on a segment to change it.')
    if _project is None or _video is None:
        return
    colors = _shell.palette
    for seg in _project.segments_of(_video):
        with dpg.table_row(parent=TABLE):
            dpg.add_text(f'{seg.start_sec:.2f}')
            dpg.add_text(f'{seg.end_sec:.2f}')
            dpg.add_text(seg.label)
            dpg.add_text(seg.status + ('' if seg.score is None else f' ({seg.score:.2f})'),
                         color=colors.success if seg.status == lb.CONFIRMED else colors.warning)
            dpg.add_text(seg.source, color=colors.muted)
            with ui.group(horizontal=True):
                dpg.add_button(label='Go', callback=on_select_segment, user_data=seg)
                if seg.status == lb.PROPOSED:
                    dpg.add_button(label='Accept', callback=on_accept, user_data=seg)
                dpg.add_button(label='Delete', callback=on_delete, user_data=seg)


# --- page -------------------------------------------------------------------------------------------------------------
def build(shell) -> None:
    global _shell
    _shell = shell
    _forget()
    colors = shell.palette
    with ui.group(tag=PAGE, show=False):
        shell.heading('Label Videos', 'Mark what happens when in your own videos, or let a model propose it and '
                                      'correct it; export a training list.')
        dpg.add_text('', tag='label_message', wrap=850)
        with shell.card('1. PROJECT AND VIDEOS'):
            with ui.group(horizontal=True):
                dpg.add_input_text(tag='label_project_input', hint='Project file, e.g. D:/labels/kitchen.json',
                                   width=-180, on_enter=True, callback=on_open_project)
                dpg.add_button(label='Open / create', tag='label_open_button', callback=on_open_project)
            with ui.group(horizontal=True):
                dpg.add_input_text(tag='label_add_input', hint='A video, or a folder of videos', width=-260)
                dpg.add_checkbox(label='Subfolders', tag='label_add_recursive')
                dpg.add_button(label='Add videos', tag='label_add_button', callback=on_add_videos)
            with ui.group(horizontal=True):
                dpg.add_combo(tag='label_video_list', items=[], width=-180, callback=on_video_chosen)
                dpg.add_button(label='Remove video', tag='label_remove_video_button', callback=on_remove_video)
            dpg.add_text('No video chosen.', tag='label_video_status', color=colors.muted, wrap=850)
            with ui.group(horizontal=True):
                dpg.add_checkbox(label='Hold out for evaluation (ground truth only, never trained on)',
                                 tag='label_held_out', callback=on_held_out)
                dpg.add_checkbox(label='Fully labelled (gaps are background)', tag='label_fully_labelled',
                                 callback=on_fully_labelled)
            with ui.group(horizontal=True):
                dpg.add_input_text(tag='label_group_input', width=220,
                                   hint='Group (blank: this video alone)')
                dpg.add_button(label='Set group', tag='label_group_button', callback=on_set_group)
                dpg.add_text('Same group = same split, e.g. videos of one recording session.', color=colors.muted)
        dpg.add_spacer(height=8)
        with shell.card('2. WATCH AND MARK'):
            with ui.group(tag='label_player_controls', show=False):
                with ui.group(horizontal=True):
                    dpg.add_button(label='Play', tag='label_play_button', callback=on_play_pause, enabled=False)
                    dpg.add_button(label=f'-{STEP_SEC:g} s', tag='label_back_button', callback=on_step,
                                   user_data=-STEP_SEC)
                    dpg.add_button(label=f'+{STEP_SEC:g} s', tag='label_forward_button', callback=on_step,
                                   user_data=STEP_SEC)
                    dpg.add_text('0:00 / --', tag='label_time_text')
                dpg.add_slider_float(tag='label_seek_slider', width=-1, min_value=0, max_value=1, format='%.2f s',
                                     callback=on_seek, clamped=True, no_input=True, enabled=False)
            with ui.child_window(tag=PREVIEW, height=380, horizontal_scrollbar=True):
                pass
            with ui.group(horizontal=True):
                dpg.add_button(label='Mark start', tag='label_mark_start_button', callback=on_mark, user_data='start')
                dpg.add_input_float(tag='label_start_input', width=110, step=0, format='%.2f', default_value=0.0)
                dpg.add_button(label='Mark end', tag='label_mark_end_button', callback=on_mark, user_data='end')
                dpg.add_input_float(tag='label_end_input', width=110, step=0, format='%.2f', default_value=0.0)
                dpg.add_combo(tag='label_name_input', items=[], width=200, label='label')
            with ui.group(horizontal=True):
                dpg.add_input_text(tag='label_new_name', hint='New label name', width=200)
                dpg.add_button(label='Use new label', tag='label_new_name_button', callback=_use_new_label)
                button = dpg.add_button(label='Add segment', tag='label_add_segment_button', callback=on_add_segment)
                dpg.bind_item_theme(button, shell.themes['run_button'])
                dpg.add_button(label='Save changes', tag='label_update_button', callback=on_update_segment,
                               enabled=False)
            dpg.add_text('Click "Go" on a segment to change it.', tag='label_selected_text', color=colors.muted,
                         wrap=850)
            with dpg.table(tag=TABLE, header_row=True, borders_innerH=True, policy=dpg.mvTable_SizingStretchProp):
                for name in ('start s', 'end s', 'label', 'status', 'from', ''):
                    dpg.add_table_column(label=name)
            with ui.group(horizontal=True):
                dpg.add_button(label='Remove proposals', tag='label_reject_button', callback=on_reject_proposals)
                dpg.add_checkbox(label='in every video (not only this one)', tag='label_reject_all')
        dpg.add_spacer(height=8)
        with shell.card('3. LET A MODEL PROPOSE (OPTIONAL)'):
            dpg.add_text('Proposals are model output: each one waits for you to Accept, change or Delete it, and '
                         'only accepted segments are exported.', color=colors.muted, wrap=850)
            with ui.group(horizontal=True):
                dpg.add_input_text(tag='label_timeline_input', hint='Timeline run folder (Test page, --timeline)',
                                   width=-420)
                dpg.add_input_float(tag='label_timeline_min', label='min score', width=80, default_value=0.5,
                                    step=0, min_value=0.0, max_value=1.0, min_clamped=True, max_clamped=True)
                dpg.add_input_text(tag='label_timeline_skip', hint='skip labels, e.g. Background', width=150)
                dpg.add_button(label='Import timeline', tag='label_import_timeline_button',
                               callback=on_import_timeline)
            with ui.group(horizontal=True):
                dpg.add_input_text(tag='label_search_input', hint='Search results folder (Search Videos page)',
                                   width=-420)
                dpg.add_input_text(tag='label_search_label', hint='as label', width=150)
                dpg.add_input_int(tag='label_search_top', label='best', width=80, default_value=10, step=0,
                                  min_value=0, min_clamped=True)
                dpg.add_button(label='Import moments', tag='label_import_search_button', callback=on_import_search)
        dpg.add_spacer(height=8)
        with shell.card('4. EXPORT'):
            dpg.add_text('No project open.', tag='label_summary', wrap=850)
            with ui.group(horizontal=True):
                dpg.add_input_text(tag='label_background_input', default_value='Background', width=160,
                                   hint='background label')
                dpg.add_text('for gaps in fully labelled videos (blank: none)', color=colors.muted)
                dpg.add_input_float(tag='label_window_input', label='cut into clips of (s; 0 = whole segments)',
                                    width=80, default_value=0.0, step=0, min_value=0.0, min_clamped=True)
            with ui.group(horizontal=True):
                dpg.add_input_text(tag='label_export_input', hint='Export folder', width=-200)
                button = dpg.add_button(label='Export', tag='label_export_button', callback=on_export)
                dpg.bind_item_theme(button, shell.themes['run_button'])
            dpg.add_text('training_list.csv (videos, labels, start_sec, end_sec, group; held-out videos left out), '
                         'its record training_list.export.json, and ground_truth.csv (video-id, t-start, t-end, label, '
                         'video; the held-out videos when there are any; background is never ground truth).',
                         color=colors.muted, wrap=850)
    dpg.bind_item_theme(PREVIEW, shell.themes['media'])


def _use_new_label(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    project = _need_project()
    if project is None:
        return
    try:
        name = project.add_label(dpg.get_value('label_new_name'))
    except ValueError as exc:
        _say(str(exc).capitalize() + '.', 'error')
        return
    _save()
    dpg.configure_item('label_name_input', items=list(project.labels))
    dpg.set_value('label_name_input', name)
    dpg.set_value('label_new_name', '')


def poll() -> None:
    _poll_player()


def on_page_changed(page: str) -> None:
    if page != 'label' and _player is not None:
        _player.pause()


def shutdown() -> None:
    if _player is not None:
        _player.close(timeout=2)
    _forget()


def _forget() -> None:
    global _project, _video, _selected, _player, _texture_size, _save_error
    _project = _video = _selected = _player = _texture_size = _save_error = None
