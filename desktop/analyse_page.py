"""The Analyse Video page: give a video to a model you trained, or to a detector.

Each action runs as a subprocess (see runner.py), so this process never imports
torch. The logic that needs no window is in desktop/analyse.py.

To add an action: give it a card in build(), start it with _begin(kind, ...), and
add a branch for it to _FINISHERS. Only one action runs at a time on this page,
because each may load a model into the same 8 GB GPU.

app.py hands over its shared building blocks in a Shell, instead of this module
importing app.py. `python desktop/app.py` runs that file as __main__, so importing
it again here would create a second copy of its state.
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ContextManager, Optional

import dearpygui.dearpygui as dpg

from desktop import analyse
from desktop import cli_options as co
from desktop import config as gc
from desktop import dpg_context as ui
from desktop import option_widgets as ow
from desktop.log_stream import LineBuffer
from desktop.runner import RunHandle, start_ask_run, start_chapters_run, start_infer_run, start_segment_run, start_track_run
from desktop.video_player import VideoPlayer
from handlers.video_manifest import VIDEO_EXTENSIONS

VIDEO_INPUT = 'analyse_video_input'
PREVIEW = 'analyse_preview_container'
TEXTURE = 'analyse_preview_texture'
IMAGE = 'analyse_preview_image'
VIDEO_DIALOG = 'file_dialog_analyse_video'
PREDICT, TRACK, SEGMENT, ASK, CHAPTERS = 'predict', 'track', 'segment', 'ask', 'chapters'
ACTIONS = (PREDICT, TRACK, SEGMENT, ASK, CHAPTERS)  # each has analyse_<name>_button / _stop_button / _message
SHEET_TEXTURE = 'analyse_ask_sheet_texture'  # the frames the model saw, one contact-sheet image
EXPLAIN_TEXTURES = ('analyse_explain_sheet_texture', 'analyse_explain_curve_texture')  # F3: heatmaps, importance curve


@dataclass(frozen=True)
class Palette:
    accent: tuple[int, int, int]
    analysis: tuple[int, int, int]
    success: tuple[int, int, int]
    error: tuple[int, int, int]
    warning: tuple[int, int, int]
    primary: tuple[int, int, int]
    muted: tuple[int, int, int]


@dataclass(frozen=True)
class Shell:
    """What the page borrows from app.py, so it matches the rest of the studio."""
    card: Callable[..., ContextManager[Any]]
    heading: Callable[[str, str], None]
    set_status: Callable[[str, tuple[int, int, int]], None]
    dialog_path: Callable[[Any], Optional[str]]
    show_dialog: Callable[..., None]
    themes: dict
    output_folder: Callable[[], str]
    palette: Palette


@dataclass
class _Running:
    kind: str
    handle: RunHandle
    out_dir: Path
    video: Path
    started: float
    detector: str = ''
    run: Optional[gc.RunResults] = None
    folder: Optional[Path] = None  # "Track a whole folder instead": every video of it, not the previewed one


TRACK_PREFIX = 'track'  # widget-tag prefix of "More tracking options" (desktop/cli_options.TRACK_OPTIONS)
SEGMENT_PREFIX = 'seg'  # widget-tag prefix of "More segmentation options" (desktop/cli_options.SEGMENT_OPTIONS)
ASK_PREFIX = 'ask'  # widget-tag prefix of "More options for Ask" (desktop/cli_options.ASK_OPTIONS)
CHAPTER_PREFIX = 'chap'  # widget-tag prefix of the Chapters card's options (desktop/cli_options.CHAPTER_OPTIONS)
CHAPTER_TEXTURE = 'analyse_chapters_sheet_texture'
_chapters: Optional[analyse.ChapterResults] = None
_shell: Optional[Shell] = None
_choices = analyse.RunChoices()
_selected_run: Optional[gc.RunResults] = None
_active: Optional[_Running] = None
_buffer = LineBuffer()
_last_out_dir: Optional[Path] = None
_prediction: Optional[analyse.PredictionView] = None
_tracking: Optional[analyse.TrackResults] = None
_segmentation: Optional[analyse.SegmentResults] = None
_asking: Optional[analyse.AskResults] = None

_player: Optional[VideoPlayer] = None
_texture_size: Optional[tuple[int, int]] = None
_original: Optional[Path] = None
_overlay: Optional[Path] = None
_showing_overlay = False
_overlay_kind = 'tracker'  # whose overlay _overlay is: 'tracker', 'segmentation' or 'heatmap'
_explanation: Optional[analyse.ExplanationView] = None


def _colors() -> Palette:
    assert _shell is not None
    return _shell.palette


def _message(kind: str, text: str, color: tuple[int, int, int]) -> None:
    dpg.set_value(f'analyse_{kind}_message', text)
    dpg.configure_item(f'analyse_{kind}_message', color=color)


def _problem(kind: str, text: str) -> None:
    """A problem with what the user entered: said next to the button they pressed."""
    _message(kind, text, _colors().warning)
    _shell.set_status(text.splitlines()[0][:120], _colors().warning)


# ---------------------------------------------------------------------------
# The video and its preview
# ---------------------------------------------------------------------------

def on_video_file_selected(sender: Any, app_data: Any) -> None:
    path = _shell.dialog_path(app_data)
    if path and _active is None:
        dpg.set_value(VIDEO_INPUT, path)
        on_load_video()


def on_load_video(sender: Any = 0, app_data: Any = None) -> None:
    """Check the typed path and preview it. Old results belong to the old video, so they go."""
    global _original
    if _active is not None:  # the running action's results belong to the current video
        return
    check = analyse.check_video(dpg.get_value(VIDEO_INPUT))
    _clear_prediction()
    _clear_tracking()
    _clear_segmentation()
    _clear_asking()
    _clear_chapters()
    _set_overlay_buttons()
    if not check.ok:
        _original = None
        _stop_player()
        dpg.set_value('analyse_video_status', check.error)
        dpg.configure_item('analyse_video_status', color=_colors().error)
        return
    _original = check.path
    dpg.set_value('analyse_video_status', check.description)
    dpg.configure_item('analyse_video_status', color=_colors().analysis)
    _play(check.path, overlay=False)
    _refresh_segment_notice()
    _refresh_ask_notice()


def _video_for_action(kind: str) -> Optional[Path]:
    """The video an action should use: what the box says now, even if never previewed."""
    check = analyse.check_video(dpg.get_value(VIDEO_INPUT))
    if not check.ok:
        _problem(kind, check.error)
        return None
    if check.path != _original:
        on_load_video()
    return check.path


def _page_is_open() -> bool:
    return bool(dpg.does_item_exist('nav_analyse') and dpg.get_value('nav_analyse'))


def _play(path: Path, overlay: bool) -> None:
    global _player, _showing_overlay
    _stop_player()
    _player = VideoPlayer(path, autoplay=_page_is_open(), loop=True)
    _showing_overlay = overlay
    dpg.configure_item('analyse_player_controls', show=True)
    dpg.set_value('analyse_showing_text', f'Showing: {_overlay_kind} overlay' if overlay else 'Showing: your video')
    _set_overlay_buttons()


def _stop_player() -> None:
    global _player, _texture_size
    if _player is not None:
        _player.close(timeout=0)
        _player = None
    _texture_size = None
    if dpg.does_item_exist(IMAGE):
        dpg.delete_item(IMAGE)
    if dpg.does_item_exist(TEXTURE):
        dpg.delete_item(TEXTURE)
    if dpg.does_item_exist('analyse_player_controls'):
        dpg.configure_item('analyse_player_controls', show=False)


def _set_overlay_buttons() -> None:
    # Hidden too: the theme draws a disabled button like an enabled one.
    has_overlay = _overlay is not None
    dpg.configure_item('analyse_show_original_button', show=has_overlay,
                       enabled=_showing_overlay and _original is not None)
    dpg.configure_item('analyse_show_overlay_button', show=has_overlay, enabled=has_overlay and not _showing_overlay,
                       label=f'Show {_overlay_kind} overlay')


def on_show_original(sender: Any = 0, app_data: Any = None) -> None:
    if _original is not None:
        _play(_original, overlay=False)


def on_show_overlay(sender: Any = 0, app_data: Any = None) -> None:
    if _overlay is not None:
        _play(_overlay, overlay=True)


def on_play_pause(sender: Any = 0, app_data: Any = None) -> None:
    if _player is not None:
        _player.pause() if _player.state.playing else _player.play()


def on_restart(sender: Any = 0, app_data: Any = None) -> None:
    if _player is not None:
        _player.seek(0)
        _player.play()


def on_seek(sender: Any = 0, app_data: Any = None) -> None:
    if _player is not None:
        _player.seek(float(app_data))


def preview_at(path, seconds: float) -> Optional[str]:
    """Load ``path`` into this page's preview and jump to ``seconds`` (the Search Videos page's "Show"). Returns a
    problem in words, or None. The page must already be shown, so playback starts there."""
    if _active is not None:
        return 'Analyse Video is busy with a run; wait for it to finish or stop it first.'
    dpg.set_value(VIDEO_INPUT, str(path))
    on_load_video()
    if _player is None or _original is None:
        return dpg.get_value('analyse_video_status') or f'Could not open {path}.'
    _player.seek(max(0.0, float(seconds)))
    return None


def fit_preview() -> None:
    """Fit the display only; the decoded frames stay untouched."""
    if not _texture_size or not dpg.does_item_exist(IMAGE):
        return
    width, height = _texture_size
    available = max(100, dpg.get_item_rect_size(PREVIEW)[0] - 44)
    scale = min(available / width, 360 / height, 1.0)
    dpg.configure_item(IMAGE, width=round(width * scale), height=round(height * scale))
    dpg.configure_item(PREVIEW, height=max(160, round(height * scale) + 44))


def _show_frame(width: int, height: int, pixels: Any) -> None:
    global _texture_size
    if _texture_size != (width, height) or not dpg.does_item_exist(TEXTURE):
        if dpg.does_item_exist(IMAGE):
            dpg.delete_item(IMAGE)
        if dpg.does_item_exist(TEXTURE):
            dpg.delete_item(TEXTURE)
        dpg.add_dynamic_texture(width, height, pixels, tag=TEXTURE, parent='preview_textures')
        _texture_size = (width, height)
    else:
        dpg.set_value(TEXTURE, pixels)
    if not dpg.does_item_exist(IMAGE):
        dpg.add_image(TEXTURE, tag=IMAGE, parent=PREVIEW)
    fit_preview()


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    return f'{minutes}:{seconds:02d}'


def _poll_player() -> None:
    if _player is None:
        return
    state, frame = _player.poll()
    if frame is not None:
        _show_frame(frame.width, frame.height, frame.pixels)
    ready = state.ready and not state.error
    dpg.configure_item('analyse_play_button', label='Pause' if state.playing else 'Play', enabled=ready)
    dpg.configure_item('analyse_restart_button', enabled=ready)
    dpg.configure_item('analyse_seek_slider', enabled=ready and state.duration > 0, max_value=max(state.duration, 0.01))
    if not dpg.is_item_active('analyse_seek_slider'):
        dpg.set_value('analyse_seek_slider', state.position)
    dpg.set_value('analyse_time_text',
                  f"{_clock(state.position)} / {_clock(state.duration) if state.duration else '--:--'}")
    if state.error:
        dpg.set_value('analyse_video_status', f'Could not play this video: {state.error}')
        dpg.configure_item('analyse_video_status', color=_colors().error)


# ---------------------------------------------------------------------------
# Trained runs
# ---------------------------------------------------------------------------

def on_refresh_runs(sender: Any = 0, app_data: Any = None) -> None:
    """List the video runs, keeping the current choice when it is still there."""
    global _choices
    if _active is not None:  # the running action's results belong to the current run
        return
    out_text = (_shell.output_folder() or '').strip()
    if not out_text:
        _choices = analyse.RunChoices()
        _show_run_list([], 'Choose an output folder on the Run page first.')
        return
    try:
        _choices = analyse.list_video_runs(Path(out_text).expanduser())
    except OSError as exc:
        _choices = analyse.RunChoices()
        _show_run_list([], f'Cannot read the output folder: {exc}')
        return
    _show_run_list(list(_choices.runs), _choices.message)


def _show_run_list(labels: list[str], note: str) -> None:
    global _selected_run
    dpg.configure_item('analyse_run_combo', items=labels)
    dpg.set_value('analyse_run_note', note)
    if not labels:
        _selected_run = None
        _clear_prediction()
        dpg.set_value('analyse_run_combo', '')
        dpg.set_value('analyse_run_info', 'No run chosen.')
        dpg.set_value('analyse_run_warning', '')
        return
    # By folder, not label: a label holds the folder's time, which a prediction changes.
    selected_dir = _selected_run.run_dir if _selected_run is not None else None
    kept = next((label for label, run_dir in _choices.runs.items() if run_dir == selected_dir), None)
    if kept is not None:
        dpg.set_value('analyse_run_combo', kept)
        _load_run(selected_dir)  # the record may have changed since it was read
        return
    dpg.set_value('analyse_run_combo', labels[0])
    on_run_selected()


def on_run_selected(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    run_dir = _choices.runs.get(dpg.get_value('analyse_run_combo'))
    if run_dir is None or _active is not None:
        return
    _clear_prediction()
    _load_run(run_dir)


def _load_run(run_dir: Path) -> None:
    global _selected_run
    dpg.set_value('analyse_run_warning', '')
    try:
        _selected_run = gc.read_run_results(run_dir)
    except (OSError, ValueError) as exc:
        _selected_run = None
        dpg.set_value('analyse_run_info', f'Cannot read this run: {exc}')
        return
    problems = analyse.run_problems(_selected_run)
    if problems:
        dpg.set_value('analyse_run_info', '\n'.join(problems))
        return
    dpg.set_value('analyse_run_warning', '\n'.join(analyse.run_warnings(_selected_run)))
    info = analyse.describe_run(_selected_run)
    classes = analyse.class_names_note(_selected_run)
    dpg.set_value('analyse_run_info', f'{info}. {classes}' if classes else info)


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

def _begin(kind: str, handle: RunHandle, out_dir: Path, video: Path, detector: str = '',
           run: Optional[gc.RunResults] = None, folder: Optional[Path] = None) -> None:
    global _active, _last_out_dir
    _active = _Running(kind, handle, out_dir, video, time.monotonic(), detector, run, folder)
    _last_out_dir = out_dir
    _message(kind, f'Starting on {(folder or video).name}...', _colors().analysis)
    _shell.set_status('Analysing video', _colors().analysis)
    _set_running(True)


def _set_running(running: bool) -> None:
    kind = _active.kind if _active is not None else None
    for name in ACTIONS:
        dpg.configure_item(f'analyse_{name}_button', enabled=not running)
        dpg.configure_item(f'analyse_{name}_stop_button', enabled=running and name == kind)
    # A result belongs to the video and run it started with, so neither can change under it.
    for item in (VIDEO_INPUT, 'analyse_browse_button', 'analyse_load_button', 'analyse_run_combo',
                 'analyse_refresh_button'):
        dpg.configure_item(item, enabled=not running)
    dpg.configure_item('analyse_active_indicator', show=running)


def on_predict_clicked(sender: Any = 0, app_data: Any = None) -> None:
    if _active is not None:
        return
    _clear_prediction()
    if _selected_run is None:
        _problem(PREDICT, 'Choose a trained run first. Runs are listed from the Run page\'s output folder.')
        return
    problems = analyse.run_problems(_selected_run)
    if problems:
        _problem(PREDICT, '\n'.join(problems))
        return
    video = _video_for_action(PREDICT)
    if video is None:
        return
    _buffer.clear()
    dpg.set_value('analyse_log_box', '')
    try:
        explain = bool(dpg.get_value('analyse_explain_checkbox'))
        if explain and (gc.checkpoint_arguments(_selected_run).get('mode') or 'cls') != 'cls':
            raise ValueError('"Also show where the model looked" is for classification runs.')
        out_dir = analyse.timestamped_folder(_selected_run.run_dir / 'desktop-inference')
        cfg = gc.infer_config_from_run(_selected_run, data=video, out=out_dir)
        if explain:
            cfg.options = {**(cfg.options or {}), **analyse.EXPLAIN_OPTIONS}
        handle = start_infer_run(cfg)
    except Exception as exc:
        _message(PREDICT, str(exc), _colors().error)
        _shell.set_status('Could not start the prediction', _colors().error)
        return
    _begin(PREDICT, handle, out_dir, video, run=_selected_run)


def on_track_clicked(sender: Any = 0, app_data: Any = None) -> None:
    if _active is not None:
        return
    _clear_tracking()
    if _showing_overlay:  # the overlay it was showing belongs to the results just cleared
        on_show_original()
    _set_overlay_buttons()
    prompts = analyse.parse_prompts(dpg.get_value('analyse_prompt_input'))
    if not prompts:
        _problem(TRACK, 'Type at least one thing to find, such as: person, car')
        return
    video = _video_for_action(TRACK)
    if video is None:
        return
    base = (_shell.output_folder() or '').strip()
    if not base:
        _problem(TRACK, 'Choose an output folder on the Run page first. Results are saved there.')
        return
    detector = analyse.detector_by_label(dpg.get_value('analyse_detector_combo')).key
    cfg = analyse.TrackConfig(video=video, prompts=prompts, out=analyse.new_output_folder(Path(base).expanduser()),
                              detector=detector, every_n_frames=int(dpg.get_value('analyse_every_n_input')),
                              track_score=round(float(dpg.get_value('analyse_score_input')), 4))
    if detector == 'pet_fasterrcnn':
        text = str(dpg.get_value('analyse_checkpoint_input') or '').strip().strip('"')
        cfg.detector_model = Path(text).expanduser() if text else None
    cfg.options, problems = ow.read(co.TRACK_OPTIONS, TRACK_PREFIX)
    if problems:
        _problem(TRACK, problems[0])
        return
    issues = analyse.validate_track_config(cfg)
    if issues:
        _problem(TRACK, issues[0])
        return
    _buffer.clear()
    dpg.set_value('analyse_log_box', '')
    try:
        handle = start_track_run(cfg)
    except Exception as exc:
        _message(TRACK, str(exc), _colors().error)
        _shell.set_status('Could not start tracking', _colors().error)
        return
    folder = cfg.options.get('video_dir')
    _begin(TRACK, handle, cfg.out, video, detector=detector, folder=Path(folder).expanduser() if folder else None)


def on_stop_clicked(sender: Any = 0, app_data: Any = None) -> None:
    if _active is not None and _active.handle.cancel():
        _shell.set_status('Stopping...', _colors().warning)
        for name in ACTIONS:
            dpg.configure_item(f'analyse_{name}_stop_button', enabled=False)


def on_detector_changed(sender: Any = 0, app_data: Any = None) -> None:
    """Each detector scores on its own scale, so its threshold starts at its own default."""
    key = analyse.detector_by_label(dpg.get_value('analyse_detector_combo')).key
    dpg.set_value('analyse_score_input', analyse.default_track_score(key))
    dpg.configure_item('analyse_checkpoint_input', show=key == 'pet_fasterrcnn')
    installed = analyse.installed_cat_checkpoint()
    if key == 'pet_fasterrcnn':
        dpg.set_value('analyse_prompt_input', 'cat')
        if installed and not str(dpg.get_value('analyse_checkpoint_input') or '').strip():
            dpg.set_value('analyse_checkpoint_input', str(installed))
    hint = analyse.installed_cat_hint(installed)
    dpg.set_value('analyse_cat_hint', hint)
    dpg.configure_item('analyse_cat_hint', show=bool(hint) and key != 'pet_fasterrcnn')
    _refresh_detector_notice()


def _refresh_detector_notice() -> None:
    """Whether a run would download anything can change after any run, so ask the cache again."""
    key = analyse.detector_by_label(dpg.get_value('analyse_detector_combo')).key
    dpg.set_value('analyse_detector_note', analyse.detector_note(key))
    dpg.configure_item('analyse_track_button', label=analyse.track_button_label(key))


def on_open_output(sender: Any = 0, app_data: Any = None) -> None:
    try:
        if _last_out_dir is None or not _last_out_dir.is_dir():
            raise ValueError('Run an action first.')
        path = str(_last_out_dir.resolve())
        if hasattr(os, 'startfile'):
            os.startfile(path)
        else:
            subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', path])
    except (OSError, ValueError) as exc:
        _shell.set_status(str(exc), _colors().warning)


def _finish_prediction(active: _Running) -> None:
    global _prediction
    results = gc.read_inference_results(active.out_dir)
    view = analyse.summarise_prediction(results, active.run, active.video)
    view.warnings.extend(analyse.run_warnings(active.run))
    view.warnings.extend(analyse.prediction_log_warnings(_buffer.render()))
    if view.error:
        _message(PREDICT, view.error, _colors().error)
        _shell.set_status('Prediction failed - check the log', _colors().error)
        return
    _prediction = view
    _message(PREDICT, 'Complete.', _colors().success)
    _shell.set_status('Prediction complete', _colors().success)
    _render_prediction(view)
    explanation = analyse.read_explanation(active.out_dir)
    if explanation is not None:
        _render_explanation(explanation)


def _finish_tracking(active: _Running) -> None:
    global _tracking, _overlay, _overlay_kind
    if active.folder is not None:  # one sub-folder per video: there is no single overlay to show here
        _message(TRACK, f'Complete: every video of {active.folder} was tracked. Open the output folder for one sub-folder '
                        'per video (tracks.csv, counts and overlay.mp4).', _colors().success)
        _shell.set_status('Folder tracking complete', _colors().success)
        return
    results = analyse.read_track_results(active.out_dir, active.video, active.detector)
    if results.error:
        _message(TRACK, results.error, _colors().error)
        _shell.set_status('Tracking failed - check the log', _colors().error)
        return
    _tracking = results
    if results.total_tracks:
        _message(TRACK, 'Complete.', _colors().success)
        _shell.set_status('Tracking complete', _colors().success)
    else:
        _message(TRACK, 'Complete: no tracks found. See below.', _colors().analysis)
        _shell.set_status('Tracking complete: no tracks found', _colors().analysis)
    _render_tracking(results)
    _overlay, _overlay_kind = results.overlay, 'tracker'
    if _overlay is not None:
        _play(_overlay, overlay=True)
    else:
        _set_overlay_buttons()


_FINISHERS: dict[str, Callable[[_Running], None]] = {PREDICT: _finish_prediction, TRACK: _finish_tracking}


# ---------------------------------------------------------------------------
# Segment (V1c)
# ---------------------------------------------------------------------------

def _segment_video_size() -> Optional[tuple[int, int, int, float]]:
    return analyse.video_size(_original) if _original is not None else None


def _segment_points() -> tuple[list, list[str]]:
    return analyse.parse_points(dpg.get_value('analyse_segment_points_input'))


def add_point_at_display(x: float, y: float, shown_w: float, shown_h: float, frame_index: int) -> bool:
    """A click at (x, y) on the preview image (shown at shown_w x shown_h) adds a point in video pixels. The point
    belongs to the frame shown, so the prompt frame moves there (snapped to the frames step); points of another
    frame are dropped. Returns False when the click was outside the image or no video is loaded."""
    size = _segment_video_size()
    if size is None or not size[0] or not size[1]:
        return False
    spot = analyse.display_to_video(x, y, shown_w, shown_h, size[0], size[1])
    if spot is None:
        return False
    step = max(1, int(dpg.get_value('analyse_segment_every_n_input')))
    frame = analyse.snap_prompt_frame(frame_index, step)
    points, _ = _segment_points()
    if frame != int(dpg.get_value('analyse_segment_frame_input')):
        points = []
        dpg.set_value('analyse_segment_frame_input', frame)
    sign = 1 if dpg.get_value('analyse_segment_sign_radio') == SIGN_ITEMS[0] else 0
    points.append((spot[0], spot[1], sign))
    dpg.set_value('analyse_segment_points_input', analyse.format_points(points))
    _refresh_segment_notice()
    return True


SIGN_ITEMS = ('+ on the object', '- not on it')


def on_mouse_clicked(sender: Any = 0, app_data: Any = None) -> None:
    """Pick points: a left click on the preview, while the box is ticked and nothing runs."""
    if _active is not None or not dpg.does_item_exist(IMAGE) or not dpg.get_value('analyse_segment_pick_checkbox'):
        return
    if not dpg.is_item_hovered(IMAGE):
        return
    if _overlay_is_shown():
        return
    mouse = dpg.get_mouse_pos(local=False)
    left, top = dpg.get_item_rect_min(IMAGE)
    width, height = dpg.get_item_rect_size(IMAGE)
    if _player is not None:
        _player.pause()
    frame = _player.state.frame_index if _player is not None else 0
    add_point_at_display(mouse[0] - left, mouse[1] - top, width, height, frame)


OVERLAY_FRAME_NOTE = ('Click "Show my video" first: points and the prompt frame are taken from your video. An overlay '
                      'shows only the frames it segmented or tracked, so its frame numbers are not your video\'s.')


def _overlay_is_shown() -> bool:
    """True (and says why) while an overlay plays: overlay frame k is video frame prompt_frame + k * step, not k."""
    if _showing_overlay:
        _problem(SEGMENT, OVERLAY_FRAME_NOTE)
        return True
    return False


def on_use_shown_frame(sender: Any = 0, app_data: Any = None) -> None:
    if _player is None or _overlay_is_shown():
        return
    _player.pause()
    step = max(1, int(dpg.get_value('analyse_segment_every_n_input')))
    dpg.set_value('analyse_segment_frame_input', analyse.snap_prompt_frame(_player.state.frame_index, step))
    _refresh_segment_notice()


def on_clear_points(sender: Any = 0, app_data: Any = None) -> None:
    dpg.set_value('analyse_segment_points_input', '')


def _segment_max_frames() -> Optional[int]:
    value = int(dpg.get_value('analyse_segment_max_frames_input'))
    return value if value > 0 else None


def _refresh_segment_notice(sender: Any = 0, app_data: Any = None) -> None:
    """The download note, and a warning before a long run."""
    if not dpg.does_item_exist('analyse_segment_button'):
        return
    dpg.configure_item('analyse_segment_button', label=analyse.segment_button_label())
    size = _segment_video_size()
    warning = ''
    if size is not None:
        warning = analyse.segment_length_warning(size[2], int(dpg.get_value('analyse_segment_frame_input')),
                                                 max(1, int(dpg.get_value('analyse_segment_every_n_input'))),
                                                 _segment_max_frames())
    dpg.set_value('analyse_segment_length_warning', warning)
    dpg.configure_item('analyse_segment_length_warning', show=bool(warning))


def on_segment_clicked(sender: Any = 0, app_data: Any = None) -> None:
    if _active is not None:
        return
    _clear_segmentation()
    if _showing_overlay:
        on_show_original()
    _set_overlay_buttons()
    points, problems = _segment_points()
    box, box_problem = analyse.parse_box(dpg.get_value('analyse_segment_box_input'))
    if problems or box_problem:
        _problem(SEGMENT, (problems + [box_problem])[0] if problems else box_problem)
        return
    video = _video_for_action(SEGMENT)
    if video is None:
        return
    base = (_shell.output_folder() or '').strip()
    if not base:
        _problem(SEGMENT, 'Choose an output folder on the Run page first. Results are saved there.')
        return
    cfg = analyse.SegmentConfig(
        video=video, out=analyse.new_output_folder(Path(base).expanduser()), points=points, box=box,
        prompts=analyse.parse_prompts(dpg.get_value('analyse_segment_words_input')),
        prompt_frame=int(dpg.get_value('analyse_segment_frame_input')),
        detector=analyse.segment_detector_key(dpg.get_value('analyse_segment_detector_combo')),
        every_n_frames=int(dpg.get_value('analyse_segment_every_n_input')), max_frames=_segment_max_frames(),
        save_video=bool(dpg.get_value('analyse_segment_save_video_checkbox')))
    cfg.options, problems = ow.read(co.SEGMENT_OPTIONS, SEGMENT_PREFIX)
    if problems:
        _problem(SEGMENT, problems[0])
        return
    issues = analyse.validate_segment_config(cfg)
    if issues:
        _problem(SEGMENT, issues[0])
        return
    _buffer.clear()
    dpg.set_value('analyse_log_box', '')
    try:
        handle = start_segment_run(cfg)
    except Exception as exc:
        _message(SEGMENT, str(exc), _colors().error)
        _shell.set_status('Could not start segmentation', _colors().error)
        return
    _begin(SEGMENT, handle, cfg.out, video)


def _finish_segmentation(active: _Running) -> None:
    global _segmentation, _overlay, _overlay_kind
    results = analyse.read_segment_results(active.out_dir, active.video)
    if results.error:
        _message(SEGMENT, results.error, _colors().error)
        _shell.set_status('Segmentation failed - check the log', _colors().error)
        return
    _segmentation = results
    if results.objects:
        _message(SEGMENT, 'Complete.', _colors().success)
        _shell.set_status('Segmentation complete', _colors().success)
    else:
        _message(SEGMENT, 'Complete: nothing to segment. See below.', _colors().analysis)
        _shell.set_status('Segmentation complete: no object', _colors().analysis)
    _render_segmentation(results)
    if results.overlay is not None:
        _overlay, _overlay_kind = results.overlay, 'segmentation'
        _play(_overlay, overlay=True)
    else:
        _set_overlay_buttons()


_FINISHERS[SEGMENT] = _finish_segmentation


# ---------------------------------------------------------------------------
# Ask (V1d)
# ---------------------------------------------------------------------------

def _ask_seconds(tag: str) -> Optional[float]:
    """The window fields: 0 means from the start / to the end."""
    value = float(dpg.get_value(tag))
    return value if value > 0 else None


def _ask_config(video: Optional[Path] = None, out: Optional[Path] = None) -> analyse.AskConfig:
    return analyse.AskConfig(
        video=video, out=out, question=str(dpg.get_value('analyse_ask_question_input') or ''),
        num_frames=int(dpg.get_value('analyse_ask_frames_input')),
        start_s=_ask_seconds('analyse_ask_start_input'), end_s=_ask_seconds('analyse_ask_end_input'),
        model=analyse.ask_model_key(dpg.get_value('analyse_ask_model_combo')))


def _refresh_ask_notice(sender: Any = 0, app_data: Any = None) -> None:
    """The download note and button, the frames the model will see, and the pointer to Track for counting."""
    if not dpg.does_item_exist('analyse_ask_button'):
        return
    key = analyse.ask_model_key(dpg.get_value('analyse_ask_model_combo'))
    dpg.configure_item('analyse_ask_button', label=analyse.ask_button_label(key))
    dpg.set_value('analyse_ask_model_note', analyse.ask_model_note(key))
    density = analyse.ask_density_note(_ask_config(video=_original)) if _original is not None else ''
    dpg.set_value('analyse_ask_density_text', density)
    dpg.configure_item('analyse_ask_density_text', show=bool(density))
    _refresh_ask_hint()


def _refresh_ask_hint(sender: Any = 0, app_data: Any = None) -> None:
    """While the question is typed: a "how many" question is pointed to Find, track and count."""
    hint = analyse.ask_question_hint(dpg.get_value('analyse_ask_question_input'))
    dpg.set_value('analyse_ask_how_many_hint', hint)
    dpg.configure_item('analyse_ask_how_many_hint', show=bool(hint))


def on_ask_clicked(sender: Any = 0, app_data: Any = None) -> None:
    if _active is not None:
        return
    _clear_asking()
    video = _video_for_action(ASK)
    if video is None:
        return
    base = (_shell.output_folder() or '').strip()
    if not base:
        _problem(ASK, 'Choose an output folder on the Run page first. Results are saved there.')
        return
    cfg = _ask_config(video, analyse.new_output_folder(Path(base).expanduser()))
    cfg.options, problems = ow.read(co.ASK_OPTIONS, ASK_PREFIX)
    if problems:
        _problem(ASK, problems[0])
        return
    issues = analyse.validate_ask_config(cfg)
    if issues:
        _problem(ASK, issues[0])
        return
    _buffer.clear()
    dpg.set_value('analyse_log_box', '')
    try:
        handle = start_ask_run(cfg)
    except Exception as exc:
        _message(ASK, str(exc), _colors().error)
        _shell.set_status('Could not start Ask', _colors().error)
        return
    _begin(ASK, handle, cfg.out, video)


def _finish_asking(active: _Running) -> None:
    global _asking
    results = analyse.read_ask_results(active.out_dir, active.video)
    if results.error:
        _message(ASK, results.error, _colors().error)
        _shell.set_status('Ask failed - check the log', _colors().error)
        return
    _asking = results
    if results.final_answer:
        _message(ASK, 'Complete.', _colors().success)
        _shell.set_status('Ask complete', _colors().success)
    else:
        _message(ASK, 'Complete, but the model gave no final answer. See below.', _colors().warning)
        _shell.set_status('Ask complete: no final answer', _colors().warning)
    _render_asking(results)


_FINISHERS[ASK] = _finish_asking


# ---------------------------------------------------------------------------
# Chapters (E1)
# ---------------------------------------------------------------------------

def on_chapters_clicked(sender: Any = 0, app_data: Any = None) -> None:
    if _active is not None:
        return
    _clear_chapters()
    video = _video_for_action(CHAPTERS)
    if video is None:
        return
    base = (_shell.output_folder() or '').strip()
    if not base:
        _problem(CHAPTERS, 'Choose an output folder on the Run page first. Results are saved there.')
        return
    options, problems = ow.read(co.CHAPTER_OPTIONS, CHAPTER_PREFIX)
    if problems:
        _problem(CHAPTERS, problems[0])
        return
    cfg = analyse.ChapterConfig(video, analyse.new_output_folder(Path(base).expanduser()), options)
    issues = analyse.validate_chapter_config(cfg)
    if issues:
        _problem(CHAPTERS, issues[0])
        return
    _buffer.clear()
    dpg.set_value('analyse_log_box', '')
    try:
        handle = start_chapters_run(cfg)
    except Exception as exc:
        _message(CHAPTERS, str(exc), _colors().error)
        _shell.set_status('Could not start Chapters', _colors().error)
        return
    _begin(CHAPTERS, handle, cfg.out, video)


def _finish_chapters(active: _Running) -> None:
    global _chapters
    results = analyse.read_chapter_results(active.out_dir)
    if results.error:
        _message(CHAPTERS, results.error, _colors().error)
        _shell.set_status('Chapters failed - see the message on the page', _colors().error)
        return
    _chapters = results
    _message(CHAPTERS, 'Complete.', _colors().success)
    _shell.set_status('Chapters found', _colors().success)
    _render_chapters(results)


_FINISHERS[CHAPTERS] = _finish_chapters


def on_chapter_go(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    """Play the video from the chapter's start (the original video, not an overlay)."""
    if user_data is None or _original is None:
        return
    if _player is None or _showing_overlay:
        _play(_original, overlay=False)
    if _player is not None:
        _player.seek(float(user_data))
        _player.play()


def _clear_chapters() -> None:
    global _chapters
    _chapters = None
    if dpg.does_item_exist('analyse_chapters_results'):
        dpg.delete_item('analyse_chapters_results', children_only=True)
    if dpg.does_item_exist(CHAPTER_TEXTURE):
        dpg.delete_item(CHAPTER_TEXTURE)
    if dpg.does_item_exist('analyse_chapters_message'):
        _message(CHAPTERS, '', _colors().muted)


def _render_chapters(results: analyse.ChapterResults) -> None:
    parent = 'analyse_chapters_results'
    dpg.delete_item(parent, children_only=True)
    for line in results.lines:
        dpg.add_text(line, parent=parent, color=_colors().muted if line.startswith(('Cuts', 'Labels')) else
                     _colors().primary, wrap=0)
    for c in results.chapters:
        with ui.group(horizontal=True, parent=parent):
            dpg.add_button(label='Go', tag=f"analyse_chapter_go_{c['chapter']}", callback=on_chapter_go,
                           user_data=float(c['start_sec']))
            dpg.add_text(analyse.chapter_line(c))
    if results.sheet is not None and not _add_picture(results.sheet, CHAPTER_TEXTURE, parent,
                                                      'analyse_chapters_sheet_image'):
        dpg.add_text('The summary sheet could not be shown.', parent=parent, color=_colors().warning, wrap=0)
    dpg.add_text(f'Saved in {results.out}', parent=parent, color=_colors().muted, wrap=0)


def _poll_action() -> None:
    global _active
    if _active is None:
        return
    seconds = int(time.monotonic() - _active.started)
    dpg.set_value('analyse_elapsed_text', f'Elapsed  {seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}')
    changed = False
    for _ in range(300):
        try:
            _buffer.feed(_active.handle.log_queue.get_nowait())
        except queue.Empty:
            break
        changed = True
    if changed:
        content = _buffer.render()
        dpg.set_value('analyse_log_box', content)
        if dpg.get_value('analyse_follow_log_checkbox'):
            dpg.set_y_scroll('analyse_log_window', dpg.get_y_scroll_max('analyse_log_window'))
        line = next((line.strip()[:200] for line in reversed(content.splitlines()) if line.strip()), '')
        if line:
            _message(_active.kind, line, _colors().analysis)
    try:
        status, message = _active.handle.done_queue.get_nowait()
    except queue.Empty:
        return
    while True:
        try:
            _buffer.feed(_active.handle.log_queue.get_nowait())
        except queue.Empty:
            break
    finished, _active = _active, None
    content = _buffer.render()
    dpg.set_value('analyse_log_box', content)
    _set_running(False)
    _refresh_detector_notice()
    _refresh_segment_notice()
    _refresh_ask_notice()
    if status == 'success':
        _FINISHERS[finished.kind](finished)
    elif status == 'cancelled':
        _message(finished.kind, 'Stopped. No result is shown; partial files may remain in the output folder.',
                 _colors().warning)
        _shell.set_status('Stopped', _colors().warning)
    else:
        summary = message.splitlines()[0] if message else 'Unknown failure'
        hint = analyse.failure_hint(content)
        summary = f'{hint}\n{summary}' if hint else summary
        tail = analyse.last_log_lines(content)
        _message(finished.kind, f'{summary}\nLast log lines:\n{tail}' if tail else summary, _colors().error)
        _shell.set_status('Failed - see the message on the page', _colors().error)


def poll() -> None:
    """Once per rendered frame."""
    _poll_action()
    _poll_player()


def on_page_changed(page: str) -> None:
    if page == 'analyse':
        on_refresh_runs()
        _refresh_detector_notice()
        _refresh_segment_notice()
        _refresh_ask_notice()
    elif _player is not None:
        _player.pause()


def shutdown() -> None:
    """Stop whatever is running. Called when the window closes."""
    global _active
    if _active is not None:
        _active.handle.close()
        _active = None
    if _player is not None:
        _player.close(timeout=2)
    _forget_state()


def _forget_state() -> None:
    global _choices, _selected_run, _prediction, _tracking, _segmentation, _asking, _last_out_dir, _overlay_kind
    global _player, _texture_size, _original, _overlay, _showing_overlay, _explanation, _chapters
    _explanation = _chapters = None
    _choices = analyse.RunChoices()
    _selected_run = _prediction = _tracking = _segmentation = _asking = _last_out_dir = None
    _overlay_kind = 'tracker'
    _player = _texture_size = _original = _overlay = None
    _showing_overlay = False
    _buffer.clear()


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def _clear_prediction() -> None:
    global _prediction, _explanation, _overlay
    _prediction = _explanation = None
    if _overlay_kind == 'heatmap':
        _overlay = None
        if _showing_overlay and _original is not None:
            _play(_original, overlay=False)
        elif dpg.does_item_exist('analyse_show_overlay_button'):
            _set_overlay_buttons()
    if dpg.does_item_exist('analyse_predict_results'):
        dpg.delete_item('analyse_predict_results', children_only=True)
    for tag in EXPLAIN_TEXTURES:
        if dpg.does_item_exist(tag):
            dpg.delete_item(tag)
    _message(PREDICT, '', _colors().muted)


def _clear_tracking() -> None:
    global _tracking, _overlay
    _tracking = None
    if _overlay_kind == 'tracker':
        _overlay = None
    if dpg.does_item_exist('analyse_track_results'):
        dpg.delete_item('analyse_track_results', children_only=True)
    _message(TRACK, '', _colors().muted)


def _clear_segmentation() -> None:
    global _segmentation, _overlay
    _segmentation = None
    if _overlay_kind == 'segmentation':
        _overlay = None
    if dpg.does_item_exist('analyse_segment_results'):
        dpg.delete_item('analyse_segment_results', children_only=True)
    if dpg.does_item_exist('analyse_segment_message'):
        _message(SEGMENT, '', _colors().muted)


def _clear_asking() -> None:
    global _asking
    _asking = None
    if dpg.does_item_exist('analyse_ask_results'):
        dpg.delete_item('analyse_ask_results', children_only=True)
    if dpg.does_item_exist(SHEET_TEXTURE):
        dpg.delete_item(SHEET_TEXTURE)
    if dpg.does_item_exist('analyse_ask_message'):
        _message(ASK, '', _colors().muted)


def _render_prediction(view: analyse.PredictionView) -> None:
    parent = 'analyse_predict_results'
    dpg.delete_item(parent, children_only=True)
    dpg.add_text(view.answer, parent=parent, color=_colors().primary, wrap=0)
    dpg.add_text(view.confidence, parent=parent, color=_colors().primary, wrap=0)
    dpg.add_text(view.expected_error, parent=parent, color=_colors().primary, wrap=0)
    dpg.add_text(f'Video: {view.video}', parent=parent, color=_colors().muted, wrap=0)
    dpg.add_text(f'Produced by your trained model: {view.model}', parent=parent, color=_colors().analysis, wrap=0)
    for warning in view.warnings:
        dpg.add_text(warning, parent=parent, color=_colors().warning, wrap=0)
    for note in view.notes:
        dpg.add_text(note, parent=parent, color=_colors().muted, wrap=0)


def _render_tracking(results: analyse.TrackResults) -> None:
    parent = 'analyse_track_results'
    dpg.delete_item(parent, children_only=True)
    if results.no_tracks_message:
        dpg.add_text(results.no_tracks_message, parent=parent, color=_colors().analysis, wrap=0)
    if results.labels:
        with ui.table(parent=parent, header_row=True, row_background=True, borders_innerH=True, resizable=True,
                      tag='analyse_counts_table'):
            for title in ('Prompt', 'Count', 'First seen', 'Last seen'):
                dpg.add_table_column(label=title)
            for label in results.labels:
                with ui.table_row():
                    for cell in label.row:
                        dpg.add_text(cell)
    dpg.add_text(f'Video: {results.video}', parent=parent, color=_colors().muted, wrap=0)
    frames = analyse.frames_note(results)
    if frames:
        dpg.add_text(frames, parent=parent, color=_colors().muted, wrap=0)
    if (results.every_n_frames or 1) > 1:
        dpg.add_text(analyse.FRAMES_STEP_NOTE, parent=parent, color=_colors().warning, wrap=0)
    if results.overlay is None:
        dpg.add_text('No overlay video was written for this run.', parent=parent, color=_colors().warning, wrap=0)
    source = ('Produced by your trained cat detector' if results.trained_detector
              else 'Produced by the detector, not your trained model')
    dpg.add_text(f'{source}: {results.model}', parent=parent,
                 color=_colors().analysis, wrap=0)
    dpg.add_text(analyse.TRACKER_NOTE, parent=parent, color=_colors().muted, wrap=0)
    hint = analyse.better_detector_hint(results.detector, [label.name for label in results.labels])
    if hint:
        dpg.add_text(hint, parent=parent, color=_colors().analysis, wrap=0, tag='analyse_better_detector_hint')


def _render_segmentation(results: analyse.SegmentResults) -> None:
    parent = 'analyse_segment_results'
    dpg.delete_item(parent, children_only=True)
    if results.no_objects_message:
        dpg.add_text(results.no_objects_message, parent=parent, color=_colors().analysis, wrap=0)
    if results.objects:
        with ui.table(parent=parent, header_row=True, row_background=True, borders_innerH=True, resizable=True,
                      tag='analyse_segment_table'):
            for title in ('Object', 'From', 'Frames present', 'First seen', 'Last seen', 'Mean area'):
                dpg.add_table_column(label=title)
            for obj in results.objects:
                with ui.table_row():
                    for cell in obj.row:
                        dpg.add_text(cell)
    dpg.add_text(f'Video: {results.video}', parent=parent, color=_colors().muted, wrap=0)
    dpg.add_text(analyse.segment_frames_note(results), parent=parent, color=_colors().muted, wrap=0)
    if results.stats_csv is not None:
        dpg.add_text(f'Per-frame areas and presence: {results.stats_csv}', parent=parent, color=_colors().muted, wrap=0)
    if results.overlay is None:
        dpg.add_text('No overlay video was written for this run.', parent=parent, color=_colors().warning, wrap=0)
    if results.sam_ran:
        source = f'Produced by SAM 2.1, not your trained model: {results.model}'
        if results.detector:
            source += f'; objects from words found by {results.detector}'
    else:
        source = 'SAM 2.1 was not run: no objects were found to segment'
        if results.detector:
            source += f' (words searched by {results.detector})'
    dpg.add_text(source, parent=parent, color=_colors().analysis, wrap=0)
    for caveat in results.caveats:  # the frames-step caveat is a warning, the rest are standing limits
        dpg.add_text(caveat, parent=parent, wrap=0,
                     color=_colors().warning if caveat.startswith('A frames step') else _colors().muted)


def _add_picture(path: Path, texture: str, parent: str, tag: str, max_width: int = 820) -> bool:
    try:
        width, height, _, data = dpg.load_image(str(path))
    except Exception:  # noqa: BLE001 - an unreadable image is reported, not a crash
        return False
    if data is None or not width or not height:
        return False
    if dpg.does_item_exist(texture):
        dpg.delete_item(texture)
    dpg.add_static_texture(width, height, data, tag=texture, parent='preview_textures')
    scale = min(1.0, max_width / width)
    dpg.add_image(texture, parent=parent, tag=tag, width=round(width * scale), height=round(height * scale))
    return True


def _render_explanation(view: analyse.ExplanationView) -> None:
    global _explanation
    _explanation = view
    parent = 'analyse_predict_results'
    dpg.add_spacer(height=6, parent=parent)
    dpg.add_text('Where and when the model looked', parent=parent, color=_colors().analysis)
    for line in view.lines:
        dpg.add_text(line, parent=parent, color=_colors().primary, wrap=0)
    for warning in view.warnings:
        dpg.add_text(warning, parent=parent, color=_colors().warning, wrap=0)
    for path, texture, tag in ((view.sheet, EXPLAIN_TEXTURES[0], 'analyse_explain_sheet_image'),
                               (view.curve, EXPLAIN_TEXTURES[1], 'analyse_explain_curve_image')):
        if path is not None and not _add_picture(path, texture, parent, tag):
            dpg.add_text(f'{path.name} could not be shown.', parent=parent, color=_colors().warning, wrap=0)
    if view.overlay is not None:
        dpg.add_button(label='Play heatmap video', parent=parent, tag='analyse_explain_play_button',
                       callback=on_play_heatmap)
    dpg.add_text(f'Saved in {view.folder}', parent=parent, color=_colors().muted, wrap=0)


def on_play_heatmap(sender: Any = 0, app_data: Any = None, user_data: Any = None) -> None:
    global _overlay, _overlay_kind
    if _explanation is None or _explanation.overlay is None:
        return
    _overlay, _overlay_kind = _explanation.overlay, 'heatmap'
    _play(_overlay, overlay=True)


def _render_asking(results: analyse.AskResults) -> None:
    parent = 'analyse_ask_results'
    dpg.delete_item(parent, children_only=True)
    dpg.add_text(f'Question: {results.question}', parent=parent, color=_colors().muted, wrap=0)
    dpg.add_text(f'Answer ({results.label}):', parent=parent, color=_colors().analysis, wrap=0)
    dpg.add_text(results.answer, parent=parent, tag='analyse_ask_answer_text', wrap=0,
                 color=_colors().primary if results.final_answer else _colors().warning)
    dpg.add_text(analyse.ask_model_line(results), parent=parent, color=_colors().analysis, wrap=0)
    for warning in results.warnings:
        dpg.add_text(warning, parent=parent, color=_colors().warning, wrap=0)
    dpg.add_text(f'Video: {results.video}', parent=parent, color=_colors().muted, wrap=0)
    if results.frames:
        dpg.add_text(analyse.ask_frames_note(results), parent=parent, color=_colors().muted, wrap=0)
    if results.contact_sheet is not None:
        try:
            width, height, _, data = dpg.load_image(str(results.contact_sheet))
        except Exception:  # noqa: BLE001 - an unreadable image is reported, not a crash
            width = height = 0
            data = None
        if data is not None and width and height:
            if dpg.does_item_exist(SHEET_TEXTURE):
                dpg.delete_item(SHEET_TEXTURE)
            dpg.add_static_texture(width, height, data, tag=SHEET_TEXTURE, parent='preview_textures')
            scale = min(1.0, 820 / width)
            dpg.add_image(SHEET_TEXTURE, parent=parent, tag='analyse_ask_sheet_image', width=round(width * scale),
                          height=round(height * scale))
        else:
            dpg.add_text('The frames image could not be shown.', parent=parent, color=_colors().warning, wrap=0)
    if results.frames:
        dpg.add_text(f'Frames saved in {results.video_dir / "frames"}', parent=parent, color=_colors().muted, wrap=0)


# ---------------------------------------------------------------------------
# Building the page
# ---------------------------------------------------------------------------

def build_dialogs() -> None:
    with ui.file_dialog(directory_selector=False, show=False, callback=on_video_file_selected,
                        tag=VIDEO_DIALOG, width=800, height=480):
        for ext in ('.*', *sorted(VIDEO_EXTENSIONS)):
            dpg.add_file_extension(ext)
    with dpg.handler_registry(tag='analyse_mouse_handlers'):
        dpg.add_mouse_click_handler(button=dpg.mvMouseButton_Left, callback=on_mouse_clicked)


def build(shell: Shell) -> None:
    global _shell, _active
    _shell = shell
    _active = None
    _forget_state()
    colors = shell.palette
    with ui.group(tag='page_analyse', show=False):
        shell.heading('Analyse Video', 'Give one video to a model you trained, or describe what to find in it.')
        dpg.add_text(analyse.LIMIT_NOTE, color=colors.analysis, wrap=850)
        dpg.add_spacer(height=8)
        _build_video_card(shell)
        dpg.add_spacer(height=10)
        _build_model_card(shell)
        dpg.add_spacer(height=10)
        _build_track_card(shell)
        dpg.add_spacer(height=10)
        _build_segment_card(shell)
        dpg.add_spacer(height=10)
        _build_ask_card(shell)
        dpg.add_spacer(height=10)
        _build_chapters_card(shell)
        dpg.add_spacer(height=10)
        _build_activity_card(shell)
        if analyse.RESERVED_ACTIONS:
            dpg.add_spacer(height=10)
            _build_reserved_card(shell)
    dpg.bind_item_theme(PREVIEW, shell.themes['media'])
    dpg.bind_item_theme('analyse_play_button', shell.themes['run_button'])
    _set_overlay_buttons()


def _build_video_card(shell: Shell) -> None:
    colors = shell.palette
    with shell.card('VIDEO'):
        with ui.group(horizontal=True):
            dpg.add_input_text(tag=VIDEO_INPUT, hint='Paste a video path or browse...', width=-280, on_enter=True,
                               callback=on_load_video)
            dpg.add_button(label='Browse file', tag='analyse_browse_button', callback=shell.show_dialog,
                           user_data=VIDEO_DIALOG)
            dpg.add_button(label='Load / preview', tag='analyse_load_button', callback=on_load_video)
        dpg.add_text('Choose a video to begin.', tag='analyse_video_status', color=colors.muted, wrap=850)
        with ui.group(tag='analyse_player_controls', show=False):
            with ui.group(horizontal=True):
                dpg.add_button(label='Play', tag='analyse_play_button', callback=on_play_pause, enabled=False)
                dpg.add_button(label='Restart', tag='analyse_restart_button', callback=on_restart, enabled=False)
                dpg.add_button(label='Show my video', tag='analyse_show_original_button', callback=on_show_original)
                dpg.add_button(label='Show tracker overlay', tag='analyse_show_overlay_button', callback=on_show_overlay)
                dpg.add_text('', tag='analyse_showing_text', color=colors.muted)
            with ui.group(horizontal=True):
                dpg.add_slider_float(tag='analyse_seek_slider', width=-150, min_value=0, max_value=1, format='%.1f s',
                                     callback=on_seek, clamped=True, no_input=True, enabled=False)
                dpg.add_text('0:00 / 0:00', tag='analyse_time_text')
        with ui.child_window(tag=PREVIEW, height=160, horizontal_scrollbar=True):
            pass


def _build_model_card(shell: Shell) -> None:
    colors = shell.palette
    with shell.card('USE MY TRAINED MODEL'):
        with ui.group(horizontal=True):
            dpg.add_button(label='Refresh', tag='analyse_refresh_button', callback=on_refresh_runs)
            dpg.add_text('Video runs from the Run page\'s output folder.', color=colors.muted)
        dpg.add_combo(tag='analyse_run_combo', items=[], width=-1, callback=on_run_selected)
        dpg.add_text('No run chosen.', tag='analyse_run_info', color=colors.analysis, wrap=850)
        dpg.add_text('', tag='analyse_run_warning', color=colors.warning, wrap=850)
        dpg.add_text('', tag='analyse_run_note', color=colors.muted, wrap=850)
        with ui.group(horizontal=True):
            button = dpg.add_button(tag='analyse_predict_button', label='Predict on this video', height=44,
                                    callback=on_predict_clicked)
            dpg.bind_item_theme(button, shell.themes['run_button'])
            dpg.add_button(tag='analyse_predict_stop_button', label='Stop', height=44, enabled=False,
                           callback=on_stop_clicked)
        dpg.add_checkbox(tag='analyse_explain_checkbox', label='Also show where and when the model looked',
                         default_value=False)
        dpg.add_text('Heatmaps over the frames the model saw, the frame that mattered most, and a check against a '
                     'randomly re-initialised model. Takes a few extra model passes.', color=colors.muted, wrap=850)
        dpg.add_text('', tag='analyse_predict_message', color=colors.muted, wrap=850)
        with ui.group(tag='analyse_predict_results'):
            pass


def _build_track_card(shell: Shell) -> None:
    colors = shell.palette
    checkpoint = analyse.installed_cat_checkpoint()
    first = analyse.DETECTORS[0]  # the user's choice (2026-11-02): an installed cat detector is offered by a hint, not preselected
    with shell.card('FIND, TRACK AND COUNT'):
        dpg.add_text('Type what to find. Separate several things with commas.', color=colors.muted, wrap=850)
        dpg.add_input_text(tag='analyse_prompt_input', hint='person, car', width=-1, default_value='')
        with ui.group(horizontal=True):
            dpg.add_combo(tag='analyse_detector_combo', items=[d.label for d in analyse.DETECTORS],
                          default_value=first.label, width=200, label='Detector', callback=on_detector_changed)
            dpg.add_input_int(tag='analyse_every_n_input', label='Frames step', default_value=1, width=130,
                              min_value=1, min_clamped=True)
            with ui.tooltip(dpg.last_item()):
                dpg.add_text(f'Detect on every n-th frame. 1 looks at every frame and is the slowest. '
                             f'{analyse.FRAMES_STEP_NOTE}', wrap=380)
            dpg.add_input_double(tag='analyse_score_input', label='Score threshold', width=150, step=0.05,
                                 format='%.2f', min_value=0.01, max_value=1.0, min_clamped=True, max_clamped=True,
                                 default_value=analyse.default_track_score(first.key))
            with ui.tooltip(dpg.last_item()):
                dpg.add_text('The score a box needs to start a track. Lower finds more, and finds more wrong things.',
                             wrap=380)
        dpg.add_text(analyse.FRAMES_STEP_NOTE, color=colors.muted, wrap=850)
        dpg.add_input_text(tag='analyse_checkpoint_input', label='Cat checkpoint',
                           hint='Full path to best.pt', width=-160, show=False,
                           default_value=str(checkpoint) if checkpoint else '')
        hint = analyse.installed_cat_hint(checkpoint)
        dpg.add_text(hint, tag='analyse_cat_hint', color=colors.accent, wrap=850, show=bool(hint))
        dpg.add_text(analyse.detector_note(first.key), tag='analyse_detector_note', color=colors.muted, wrap=850)
        with ui.collapsing_header(label=co.T_MORE, tag='analyse_track_more'):
            dpg.add_text('Blank or default leaves the choice to the controls above and track.py. A value here replaces '
                         'what the score threshold chose for the same setting.', color=colors.muted, wrap=850)
            ow.render(co.TRACK_OPTIONS, TRACK_PREFIX, None, headers=False)
        with ui.group(horizontal=True):
            button = dpg.add_button(tag='analyse_track_button', label=analyse.track_button_label(first.key), height=44,
                                    callback=on_track_clicked)
            dpg.bind_item_theme(button, shell.themes['run_button'])
            dpg.add_button(tag='analyse_track_stop_button', label='Stop', height=44, enabled=False,
                           callback=on_stop_clicked)
        dpg.add_text('', tag='analyse_track_message', color=colors.muted, wrap=850)
        with ui.group(tag='analyse_track_results'):
            pass


def _build_segment_card(shell: Shell) -> None:
    colors = shell.palette
    with shell.card('SEGMENT'):
        dpg.add_text(analyse.SEGMENT_NOTE, color=colors.muted, wrap=850)
        dpg.add_text('Mark the object on one frame: click it in the preview, type a box, or type words.',
                     color=colors.muted, wrap=850)
        with ui.group(horizontal=True):
            dpg.add_checkbox(tag='analyse_segment_pick_checkbox', label='Pick points on the preview', default_value=False)
            dpg.add_radio_button(SIGN_ITEMS, tag='analyse_segment_sign_radio', default_value=SIGN_ITEMS[0],
                                 horizontal=True)
            dpg.add_button(label='Clear points', tag='analyse_segment_clear_points_button', callback=on_clear_points)
        dpg.add_input_text(tag='analyse_segment_points_input', label='Points', hint='320,180,+; 300,200,-', width=-160)
        with ui.tooltip(dpg.last_item()):
            dpg.add_text(analyse.POINTS_HELP, wrap=380)
        dpg.add_input_text(tag='analyse_segment_box_input', label='Box', hint='x1,y1,x2,y2 in video pixels (optional)',
                           width=-160)
        dpg.add_input_text(tag='analyse_segment_words_input', label='Words', hint='dog, ball (optional)', width=-160)
        with ui.group(horizontal=True):
            dpg.add_input_int(tag='analyse_segment_frame_input', label='Prompt frame', default_value=0, width=130,
                              min_value=0, min_clamped=True, callback=_refresh_segment_notice)
            dpg.add_button(label='Use the frame shown', tag='analyse_segment_use_frame_button', callback=on_use_shown_frame)
            dpg.add_combo(tag='analyse_segment_detector_combo', items=[label for _, label in analyse.SEGMENT_DETECTORS],
                          default_value=analyse.SEGMENT_DETECTORS[0][1], width=260, label='Detector for words')
        with ui.group(horizontal=True):
            dpg.add_input_int(tag='analyse_segment_every_n_input', label='Frames step', default_value=1, width=130,
                              min_value=1, min_clamped=True, callback=_refresh_segment_notice)
            dpg.add_input_int(tag='analyse_segment_max_frames_input', label='Max frames (0 = to the end)',
                              default_value=0, width=130, min_value=0, min_clamped=True, callback=_refresh_segment_notice)
            dpg.add_checkbox(tag='analyse_segment_save_video_checkbox', label='Save overlay video', default_value=True)
        dpg.add_text('', tag='analyse_segment_length_warning', color=colors.warning, wrap=850, show=False)
        with ui.collapsing_header(label=co.SEG_MORE, tag='analyse_segment_more'):
            ow.render(co.SEGMENT_OPTIONS, SEGMENT_PREFIX, None, headers=False)
        with ui.group(horizontal=True):
            button = dpg.add_button(tag='analyse_segment_button', label=analyse.segment_button_label(), height=44,
                                    callback=on_segment_clicked)
            dpg.bind_item_theme(button, shell.themes['run_button'])
            dpg.add_button(tag='analyse_segment_stop_button', label='Stop', height=44, enabled=False,
                           callback=on_stop_clicked)
        dpg.add_text('', tag='analyse_segment_message', color=colors.muted, wrap=850)
        with ui.group(tag='analyse_segment_results'):
            pass


def _build_ask_card(shell: Shell) -> None:
    colors = shell.palette
    first = analyse.ASK_MODELS[0]
    with shell.card('ASK ABOUT THE VIDEO'):
        dpg.add_text(analyse.ASK_NOTE, color=colors.muted, wrap=850)
        dpg.add_input_text(tag='analyse_ask_question_input', label='Question', hint='What is the person cooking?',
                           width=-160, callback=_refresh_ask_hint)
        dpg.add_text('', tag='analyse_ask_how_many_hint', color=colors.accent, wrap=850, show=False)
        with ui.group(horizontal=True):
            dpg.add_input_int(tag='analyse_ask_frames_input', label='Frames', default_value=16, step=2, width=130,
                              min_value=2, max_value=analyse.ASK_MAX_FRAMES, min_clamped=True, max_clamped=True,
                              callback=_refresh_ask_notice)
            with ui.tooltip(dpg.last_item()):
                dpg.add_text('How many frames the model sees, in pairs (even numbers). More frames see more of the '
                             'video and take more memory.', wrap=380)
            dpg.add_input_double(tag='analyse_ask_start_input', label='From (s)', default_value=0.0, width=130,
                                 format='%.1f', min_value=0.0, min_clamped=True, callback=_refresh_ask_notice)
            dpg.add_input_double(tag='analyse_ask_end_input', label='To (s, 0 = the end)', default_value=0.0, width=130,
                                 format='%.1f', min_value=0.0, min_clamped=True, callback=_refresh_ask_notice)
        dpg.add_combo(tag='analyse_ask_model_combo', items=[label for _, label in analyse.ASK_MODELS],
                      default_value=first[1], width=420, label='Model', callback=_refresh_ask_notice)
        dpg.add_text(analyse.ask_model_note(first[0]), tag='analyse_ask_model_note', color=colors.muted, wrap=850)
        dpg.add_text('', tag='analyse_ask_density_text', color=colors.muted, wrap=850, show=False)
        with ui.collapsing_header(label=co.ASK_MORE, tag='analyse_ask_more'):
            ow.render(co.ASK_OPTIONS, ASK_PREFIX, None, headers=False)
        with ui.group(horizontal=True):
            button = dpg.add_button(tag='analyse_ask_button', label=analyse.ask_button_label(first[0]), height=44,
                                    callback=on_ask_clicked)
            dpg.bind_item_theme(button, shell.themes['run_button'])
            dpg.add_button(tag='analyse_ask_stop_button', label='Stop', height=44, enabled=False,
                           callback=on_stop_clicked)
        dpg.add_text('', tag='analyse_ask_message', color=colors.muted, wrap=850)
        with ui.group(tag='analyse_ask_results'):
            pass


def _build_chapters_card(shell: Shell) -> None:
    colors = shell.palette
    with shell.card('CHAPTERS'):
        dpg.add_text('Split the video where its scene changes: a list of chapters you can jump to, a thumbnail for each '
                     'and one summary picture. Measured from the frames, no model and no download. Give a timeline run '
                     'of this video to name each chapter by what your model saw.', color=colors.muted, wrap=850)
        ow.render(co.CHAPTER_OPTIONS, CHAPTER_PREFIX, None, headers=False)
        with ui.group(horizontal=True):
            button = dpg.add_button(tag='analyse_chapters_button', label='Find chapters', height=44,
                                    callback=on_chapters_clicked)
            dpg.bind_item_theme(button, shell.themes['run_button'])
            dpg.add_button(tag='analyse_chapters_stop_button', label='Stop', height=44, enabled=False,
                           callback=on_stop_clicked)
        dpg.add_text('', tag='analyse_chapters_message', color=colors.muted, wrap=850)
        with ui.group(tag='analyse_chapters_results'):
            pass


def _build_activity_card(shell: Shell) -> None:
    colors = shell.palette
    with shell.card('LIVE OUTPUT'):
        with ui.group(horizontal=True):
            dpg.add_checkbox(tag='analyse_follow_log_checkbox', label='Follow output', default_value=True)
            dpg.add_button(label='Open output folder', tag='analyse_open_output_button', callback=on_open_output)
            dpg.add_text('Elapsed  00:00:00', tag='analyse_elapsed_text', color=colors.muted)
            dpg.add_text('ACTIVE', tag='analyse_active_indicator', show=False, color=colors.accent)
        with ui.child_window(tag='analyse_log_window', height=160, horizontal_scrollbar=True):
            dpg.add_text('', tag='analyse_log_box', wrap=0)


def _build_reserved_card(shell: Shell) -> None:
    with shell.card('MORE ACTIONS'):
        for action in analyse.RESERVED_ACTIONS:
            with ui.group(horizontal=True):
                # Disabled and without a callback: pressing it does nothing at all.
                dpg.add_button(label=action.label, tag=f'analyse_{action.key}_button', enabled=False, width=220)
                dpg.add_text(action.description, color=shell.palette.muted, wrap=560)
