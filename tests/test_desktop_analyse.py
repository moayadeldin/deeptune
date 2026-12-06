"""The Analyse Video page: logic, subprocess handling and real widget callbacks.

CPU only, no network, no weights. Subprocess tests launch small fake scripts that
write the files track.py and infer.py write. Their contents come from what
spatial/io.py and inference/video.py produce, and test_fake_track_output_matches
_the_real_pipeline runs the real pipeline with a scripted detector to keep that honest.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from desktop import analyse, analyse_page, app, runner
from desktop import config as gc

REPO = Path(__file__).resolve().parents[1]


def write_clip(path: Path, frames: int = 12, size=(64, 48)) -> Path:
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, size)
    assert writer.isOpened()
    for value in range(frames):
        writer.write(np.full((size[1], size[0], 3), value * 10 % 256, dtype=np.uint8))
    writer.release()
    return path


@pytest.fixture
def clip(tmp_path):
    return write_clip(tmp_path / 'street.mp4')


def summary_for(labels: dict) -> dict:
    return {'video': 'street.mp4', 'num_frames': 12, 'duration_s': 1.2, 'every_n_frames': 2,
            'prompts': list(labels), 'fps': 10.0, 'total_tracks': sum(e['count'] for e in labels.values()),
            'labels': labels}


CAR = {'count': 3, 'first_seen_s': 0.2, 'last_seen_s': 1.1, 'tracks': []}
NOTHING = {'count': 0, 'first_seen_s': None, 'last_seen_s': None, 'tracks': []}


def write_track_output(out: Path, video: Path, labels: dict, overlay_from: Path | None = None, args: dict | None = None):
    folder = out / video.stem
    folder.mkdir(parents=True)
    (folder / 'summary.json').write_text(json.dumps(summary_for(labels)), encoding='utf-8')
    (out / 'track_arguments.json').write_text(json.dumps(args or {
        'detector_model': 'IDEA-Research/grounding-dino-tiny', 'detector_licence': 'Apache-2.0',
        'new_track_thresh': 0.45, 'detector_resolved': {'device': 'cuda'}}), encoding='utf-8')
    if overlay_from is not None:
        (folder / 'overlay.mp4').write_bytes(overlay_from.read_bytes())
    return folder


def video_run(tmp_path: Path, *, error_model: bool = False, mode: str = 'cls', name='deeptune-1',
              model_version: str = 'r3d_18') -> Path:
    run = tmp_path / 'out' / name
    train = run / 'train_output'
    train.mkdir(parents=True)
    (train / 'model_weights.pth').write_bytes(b'not read by these tests')
    (train / 'cli_arguments.json').write_text(json.dumps(
        {'modality': 'video', 'model_version': model_version, 'mode': mode, 'num_classes': 2, 'pooling': 'mean',
         'num_frames': 8}),
        encoding='utf-8')
    splits = run / 'data_splits_1'
    splits.mkdir()
    (splits / 'label_mapping.json').write_text(json.dumps({'walk': 0, 'run': 1}), encoding='utf-8')
    if error_model:
        (train / 'error_model.json').write_text('{}', encoding='utf-8')
    return run


# ---------------------------------------------------------------------------
# GUI stays torch-free
# ---------------------------------------------------------------------------

def test_importing_the_app_and_page_does_not_import_torch():
    code = ("import sys, desktop.app, desktop.analyse_page, desktop.analyse, desktop.runner\n"
            "import segment, spatial.segment\n"  # V1c: the Segment CLI and its module load torch lazily
            "import ask, spatial.ask\n"  # V1d: the Ask CLI and its module load torch/transformers lazily
            "bad = [m for m in ('torch', 'transformers', 'torchvision') if m in sys.modules]\n"
            "assert not bad, bad")
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


def test_frozen_track_worker_entry_runs_track_cli_without_the_gui():
    code = ("import runpy, sys\n"
            "sys.argv = ['app.py', '--track-worker', '--help']\n"
            "try:\n"
            "    runpy.run_path(r'desktop/app.py', run_name='__main__')\n"
            "except SystemExit as exc:\n"
            "    assert exc.code == 0, exc.code\n"
            "assert 'dearpygui' not in sys.modules and 'torch' not in sys.modules\n")
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert '--save_video' in result.stdout


# ---------------------------------------------------------------------------
# Building the command line
# ---------------------------------------------------------------------------

def parse_with_real_track_cli(argv):
    import track
    parser = track.get_parser()
    return track.resolve_args(parser.parse_args(argv), parser)


def test_track_argv_is_accepted_by_track_cli(tmp_path):
    cfg = analyse.TrackConfig(video=Path('clip one.mp4'), prompts=['person', 'red car'], out=tmp_path,
                              detector='owlv2', every_n_frames=4)
    args = parse_with_real_track_cli(analyse.build_track_argv(cfg))
    assert args.video == 'clip one.mp4' and args.out == str(tmp_path)
    assert args.prompt == ['person', 'red car']
    assert args.detector == 'owlv2' and args.every_n_frames == 4 and args.save_video


def test_prompt_starting_with_dash_is_not_taken_for_a_flag(tmp_path):
    cfg = analyse.TrackConfig(video=Path('a.mp4'), prompts=['-bird'], out=tmp_path)
    assert parse_with_real_track_cli(analyse.build_track_argv(cfg)).prompt == ['-bird']


@pytest.mark.parametrize('missing', ['video', 'prompts', 'out'])
def test_track_argv_requires_everything(tmp_path, missing):
    cfg = analyse.TrackConfig(video=Path('a.mp4'), prompts=['a'], out=tmp_path)
    setattr(cfg, missing, [] if missing == 'prompts' else None)
    with pytest.raises(ValueError):
        analyse.build_track_argv(cfg)


@pytest.mark.parametrize('detector', ['grounding_dino', 'owlv2'])
def test_default_score_matches_track_cli_and_adds_no_flags(tmp_path, detector):
    resolved = parse_with_real_track_cli(['--video', 'a.mp4', '--prompt', 'x', '--out', str(tmp_path),
                                          '--detector', detector])
    assert analyse.default_track_score(detector) == resolved.new_track_thresh
    assert analyse.threshold_flags(detector, None) == []
    assert analyse.threshold_flags(detector, resolved.new_track_thresh) == []


@pytest.mark.parametrize('detector,score', [('grounding_dino', 0.1), ('grounding_dino', 0.3), ('grounding_dino', 0.6),
                                            ('owlv2', 0.05), ('owlv2', 0.15), ('owlv2', 0.5)])
def test_a_box_at_the_chosen_score_can_reach_a_track(tmp_path, detector, score):
    """The setting must open every gate on the way to a new track, or lowering it does nothing."""
    cfg = analyse.TrackConfig(video=Path('a.mp4'), prompts=['x'], out=tmp_path, detector=detector, track_score=score)
    args = parse_with_real_track_cli(analyse.build_track_argv(cfg))
    assert args.new_track_thresh == score
    assert args.track_high_thresh <= score
    assert args.box_threshold <= score
    if detector == 'grounding_dino':
        assert args.text_threshold <= score


def test_real_tracker_starts_a_track_only_after_the_threshold_is_lowered(tmp_path):
    from spatial.detect import Detection
    from spatial.track import ByteTracker

    def tracks_with(score):
        cfg = analyse.TrackConfig(video=Path('a.mp4'), prompts=['x'], out=tmp_path, track_score=score)
        args = parse_with_real_track_cli(analyse.build_track_argv(cfg))
        import track
        tracker = ByteTracker(frame_rate=10, **track.tracker_kwargs(args))
        box = (10.0, 10.0, 30.0, 30.0)
        seen = []
        for _ in range(4):
            seen += tracker.update([Detection(box, 0.3, 'x')])
        return seen

    assert tracks_with(None) == []
    assert tracks_with(0.25)


def test_parse_prompts():
    assert analyse.parse_prompts(' person, red car ;bird\ndog ') == ['person', 'red car', 'bird', 'dog']
    assert analyse.parse_prompts('car, CAR') == ['car']
    assert analyse.parse_prompts('  , ;\n') == []
    assert analyse.parse_prompts(None) == []


def test_validate_track_config_reports_each_problem(tmp_path, clip):
    good = dict(video=clip, prompts=['x'], out=tmp_path)
    assert analyse.validate_track_config(analyse.TrackConfig(**good)) == []
    assert any('Type at least' in i for i in analyse.validate_track_config(analyse.TrackConfig(**{**good, 'prompts': []})))
    assert any('not found' in i for i in analyse.validate_track_config(
        analyse.TrackConfig(**{**good, 'video': tmp_path / 'gone.mp4'})))
    assert any('frames step' in i for i in analyse.validate_track_config(analyse.TrackConfig(**good, every_n_frames=0)))
    assert any('threshold' in i for i in analyse.validate_track_config(analyse.TrackConfig(**good, track_score=0)))
    assert any('identical' in i for i in analyse.validate_track_config(
        analyse.TrackConfig(**{**good, 'prompts': ['St. Bernard', 'st bernard']})))
    # OWLv2 has no phrase splitting, so those two prompts are fine for it.
    assert analyse.validate_track_config(
        analyse.TrackConfig(**{**good, 'prompts': ['St. Bernard', 'st bernard']}, detector='owlv2')) == []


# ---------------------------------------------------------------------------
# Checking the video
# ---------------------------------------------------------------------------

def test_check_video_accepts_a_real_clip_and_describes_it(clip):
    check = analyse.check_video(f'"{clip}"')
    assert check.ok and check.path == clip
    assert '64x48' in check.description and '1.2 s' in check.description


def test_check_video_error_cases(tmp_path):
    assert 'Choose a video' in analyse.check_video('').error
    assert 'Choose a video' in analyse.check_video(None).error
    assert 'not found' in analyse.check_video(tmp_path / 'gone.mp4').error
    assert 'folder' in analyse.check_video(tmp_path).error
    (tmp_path / 'notes.txt').write_text('x')
    assert 'not a supported' in analyse.check_video(tmp_path / 'notes.txt').error
    (tmp_path / 'broken.mp4').write_bytes(b'this is not a video' * 50)
    assert 'Could not read' in analyse.check_video(tmp_path / 'broken.mp4').error
    (tmp_path / 'empty.mp4').write_bytes(b'')
    assert 'Could not read' in analyse.check_video(tmp_path / 'empty.mp4').error


# ---------------------------------------------------------------------------
# Runs and predictions
# ---------------------------------------------------------------------------

def test_list_video_runs_hides_other_modalities(tmp_path):
    video_run(tmp_path, name='deeptune-video')
    images = tmp_path / 'out' / 'deeptune-images' / 'train_output'
    images.mkdir(parents=True)
    (images / 'cli_arguments.json').write_text('{"modality": "images"}', encoding='utf-8')
    broken = tmp_path / 'out' / 'deeptune-broken' / 'train_output'
    broken.mkdir(parents=True)
    (broken / 'cli_arguments.json').write_text('{not json', encoding='utf-8')
    choices = analyse.list_video_runs(tmp_path / 'out')
    assert [p.name for p in choices.runs.values()] == ['deeptune-video']
    assert choices.hidden == 2 and '2 run(s)' in choices.message


def test_list_video_runs_explains_an_empty_list(tmp_path):
    assert 'No trained runs' in analyse.list_video_runs(tmp_path / 'missing').message
    images = tmp_path / 'deeptune-images' / 'train_output'
    images.mkdir(parents=True)
    (images / 'cli_arguments.json').write_text('{"modality": "images"}', encoding='utf-8')
    assert 'None of the 1' in analyse.list_video_runs(tmp_path).message


def prediction(columns: dict) -> gc.InferenceResults:
    return gc.InferenceResults(out_dir=Path('.'), predictions=pd.DataFrame(columns))


def test_classifier_prediction_with_error_model(tmp_path):
    run = gc.read_run_results(video_run(tmp_path, error_model=True))
    view = analyse.summarise_prediction(prediction({'predicted_class': [1], 'predicted_label': ['run'],
                                                    'confidence': [0.873], 'expected_error': [0.12]}), run, Path('a.mp4'))
    assert not view.error
    assert view.answer == 'Predicted class: run'
    assert view.confidence == 'Confidence: 87.3%'
    assert 'about 12.0% were wrong' in view.expected_error and 'chance' not in view.expected_error
    assert 'deeptune-1' in view.model and 'r3d_18' in view.model and view.video == 'a.mp4'


def test_regression_prediction_has_no_confidence_and_states_its_error_in_units(tmp_path):
    run = gc.read_run_results(video_run(tmp_path, mode='reg', error_model=True))
    view = analyse.summarise_prediction(prediction({'predicted_value': [2.5], 'expected_error': [0.4]}), run, Path('a.mp4'))
    assert view.answer == 'Predicted value: 2.5'
    assert 'not available' in view.confidence
    assert 'about 0.4' in view.expected_error and 'absolute error' in view.expected_error


def test_run_without_error_model_says_so_plainly(tmp_path):
    run = gc.read_run_results(video_run(tmp_path))
    view = analyse.summarise_prediction(prediction({'predicted_label': ['run'], 'confidence': [0.9]}), run, Path('a.mp4'))
    assert not view.error
    assert 'This run has no error model' in view.expected_error


def test_error_model_that_was_refused_is_not_described_as_missing(tmp_path):
    run = gc.read_run_results(video_run(tmp_path, error_model=True))
    view = analyse.summarise_prediction(prediction({'predicted_label': ['run'], 'confidence': [0.9]}), run, Path('a.mp4'))
    assert 'could not be used' in view.expected_error


def test_nan_expected_error_is_not_shown_as_a_number(tmp_path):
    run = gc.read_run_results(video_run(tmp_path))
    view = analyse.summarise_prediction(prediction({'predicted_label': ['run'], 'confidence': [0.9],
                                                    'expected_error': [float('nan')]}), run, Path('a.mp4'))
    assert 'nan' not in view.expected_error.lower().replace('not available', '')
    assert 'not available' in view.expected_error


@pytest.mark.parametrize('results', [
    gc.InferenceResults(out_dir=Path('.')),
    gc.InferenceResults(out_dir=Path('.'), predictions=pd.DataFrame()),
    gc.InferenceResults(out_dir=Path('.'), predictions=pd.DataFrame({'sample_id': [0]})),
    gc.InferenceResults(out_dir=Path('.'), predictions=pd.DataFrame({'predicted_value': ['oops']})),
])
def test_unusable_predictions_are_errors_not_crashes(tmp_path, results):
    run = gc.read_run_results(video_run(tmp_path))
    assert analyse.summarise_prediction(results, run, Path('a.mp4')).error


def test_class_names_note(tmp_path):
    run = gc.read_run_results(video_run(tmp_path))
    assert analyse.class_names_note(run) == 'It can only answer with: run, walk.'
    run.label_mapping = {f'c{i:02d}': i for i in range(20)}
    assert analyse.class_names_note(run).endswith(', ....')
    run.label_mapping = None
    assert analyse.class_names_note(run) == ''


# ---------------------------------------------------------------------------
# Reading tracking results
# ---------------------------------------------------------------------------

def test_track_results_are_read_with_counts_times_and_model(tmp_path, clip):
    write_track_output(tmp_path, clip, {'car': CAR, 'bus': NOTHING}, overlay_from=clip)
    results = analyse.read_track_results(tmp_path, clip)
    assert not results.error and results.total_tracks == 3
    assert [label.row for label in results.labels] == [('car', '3', '0.2 s', '1.1 s'), ('bus', '0', '-', '-')]
    assert results.overlay == tmp_path / clip.stem / 'overlay.mp4'
    assert 'grounding-dino-tiny' in results.model and 'cuda' in results.model and 'Apache-2.0' in results.model
    assert analyse.frames_note(results) == 'Looked at 6 of 12 frames (every 2).'


def test_fake_track_output_matches_the_real_pipeline(tmp_path, clip):
    """The real pipeline and a scripted detector, so these tests follow track.py's real files."""
    import track
    from spatial.detect import Detection, FakeDetector
    box = (5.0, 5.0, 25.0, 25.0)
    detector = FakeDetector({i: [Detection(box, 0.9, 'car')] for i in range(12)})
    out = tmp_path / 'real'
    code = track.cli(['--video', str(clip), '--prompt', 'car', '--prompt', 'bus', '--out', str(out), '--save_video'],
                     detector=detector)
    assert code == 0
    results = analyse.read_track_results(out, clip, 'grounding_dino')
    assert not results.error
    assert [label.name for label in results.labels] == ['car', 'bus']
    assert results.labels[0].count == 1 and results.labels[1].count == 0
    assert results.labels[0].first_seen_s is not None
    assert results.overlay is not None and analyse.check_video(results.overlay).ok
    assert results.num_frames == 12


def test_empty_results_are_no_tracks_not_a_failure(tmp_path, clip):
    folder = write_track_output(tmp_path, clip, {'car': NOTHING})
    (folder / 'detections.json').write_text(json.dumps({'frames': [{'frame': 0, 'detections': []}]}), encoding='utf-8')
    results = analyse.read_track_results(tmp_path, clip)
    assert not results.error and results.total_tracks == 0
    assert 'No tracks found' in results.no_tracks_message
    assert 'no boxes' in results.no_tracks_message and 'lower score threshold' in results.no_tracks_message


def test_no_tracks_message_tells_apart_weak_boxes(tmp_path, clip):
    folder = write_track_output(tmp_path, clip, {'car': NOTHING})
    (folder / 'detections.json').write_text(json.dumps({'frames': [
        {'frame': 0, 'detections': [{'box_xyxy': [0, 0, 1, 1], 'score': 0.31, 'label': 'car'}]},
        {'frame': 1, 'detections': [{'box_xyxy': [0, 0, 1, 1], 'score': 0.22, 'label': 'car'}]},
    ]}), encoding='utf-8')
    message = analyse.read_track_results(tmp_path, clip).no_tracks_message
    assert '2 box(es)' in message and 'best score 0.31' in message and 'at least 0.45' in message


def test_empty_label_table_counts_as_no_tracks(tmp_path, clip):
    write_track_output(tmp_path, clip, {})
    results = analyse.read_track_results(tmp_path, clip)
    assert not results.error and 'No tracks found' in results.no_tracks_message


@pytest.mark.parametrize('content,expected', [
    ('{not json', 'could not be read'),
    ('[1, 2]', 'not a JSON object'),
    ('{"fps": 10}', 'no labels'),
    ('{"labels": ["car"]}', 'no labels'),
    ('{"labels": {"car": 3}}', 'not an object'),
    ('{"labels": {"car": {"count": "three"}}}', 'not a number of tracks'),
    ('{"labels": {"car": {"count": -1}}}', 'not a number of tracks'),
    ('{"labels": {"car": {"count": true}}}', 'not a number of tracks'),
    ('{"labels": {"car": {"count": 1, "first_seen_s": "soon"}}}', 'not a time'),
])
def test_malformed_summary_is_an_error_not_a_crash(tmp_path, clip, content, expected):
    folder = tmp_path / clip.stem
    folder.mkdir()
    (folder / 'summary.json').write_text(content, encoding='utf-8')
    results = analyse.read_track_results(tmp_path, clip, 'owlv2')
    assert expected in results.error
    assert 'owlv2' in results.model.lower()


def test_missing_summary_is_an_error(tmp_path, clip):
    assert 'summary.json is missing' in analyse.read_track_results(tmp_path, clip).error


def test_bad_track_arguments_still_name_the_requested_detector(tmp_path, clip):
    write_track_output(tmp_path, clip, {'car': CAR})
    (tmp_path / 'track_arguments.json').write_text('{broken', encoding='utf-8')
    results = analyse.read_track_results(tmp_path, clip, 'owlv2')
    assert not results.error and 'google/owlv2' in results.model


def test_empty_overlay_file_is_not_offered(tmp_path, clip):
    folder = write_track_output(tmp_path, clip, {'car': CAR})
    (folder / 'overlay.mp4').write_bytes(b'')
    assert analyse.read_track_results(tmp_path, clip).overlay is None


def test_last_log_lines_keeps_the_end():
    assert analyse.last_log_lines('a\n\nb\nc  \n', count=2) == 'b\nc'
    assert analyse.last_log_lines('') == ''


def test_detector_note_states_download_size_and_notices_the_cache(tmp_path, monkeypatch):
    monkeypatch.delenv('HF_HOME', raising=False)
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path))
    assert '0.7 GB' in analyse.detector_note('grounding_dino')
    assert '0.6 GB' in analyse.detector_note('owlv2')
    assert 'already in the local' not in analyse.detector_note('owlv2')
    snapshot = tmp_path / 'models--google--owlv2-base-patch16-ensemble' / 'snapshots' / 'abc'
    snapshot.mkdir(parents=True)
    assert 'already in the local' not in analyse.detector_note('owlv2')  # a stopped download leaves this
    assert '0.6 GB' in analyse.track_button_label('owlv2') and '1.3 GB' in analyse.detector_note('owlv2')
    (snapshot / 'model.safetensors').write_bytes(b'x')
    assert 'already in the local' in analyse.detector_note('owlv2')
    assert 'GB' not in analyse.track_button_label('owlv2')
    assert 'already in the local' not in analyse.detector_note('grounding_dino')


# ---------------------------------------------------------------------------
# start_track_run, with a fake script instead of track.py
# ---------------------------------------------------------------------------

FAKE_TRACK = r"""
import json, shutil, sys, time
from pathlib import Path
args = sys.argv[1:]
video = Path(args[args.index('--video') + 1])
out = Path(args[args.index('--out') + 1])
behaviour = %r
print('fake detector loading', flush=True)
if behaviour == 'crash':
    print('CUDA out of memory: tried to allocate 2 GB', flush=True)
    sys.exit(3)
if behaviour == 'hang':
    time.sleep(60)
if behaviour == 'no_summary':
    sys.exit(0)
folder = out / video.stem
folder.mkdir(parents=True)
labels = {a.split('=', 1)[1]: {'count': 0 if behaviour == 'empty' else 2, 'first_seen_s': None if behaviour == 'empty' else 0.1,
                               'last_seen_s': None if behaviour == 'empty' else 0.9, 'tracks': []}
          for a in args if a.startswith('--prompt=')}
(folder / 'summary.json').write_text(json.dumps({'num_frames': 12, 'every_n_frames': 1, 'labels': labels}))
(folder / 'detections.json').write_text(json.dumps({'frames': []}))
(out / 'track_arguments.json').write_text(json.dumps({'detector_model': 'fake/detector', 'new_track_thresh': 0.45}))
if '--save_video' in args:
    shutil.copy(video, folder / 'overlay.mp4')
print('[track] finished', flush=True)
"""

FAKE_INFER = r"""
import sys
from pathlib import Path
args = sys.argv[1:]
out = Path(args[args.index('--out') + 1])
out.mkdir(parents=True, exist_ok=True)
(out / 'predictions.csv').write_text('sample_id,predicted_class,predicted_label,confidence\n0,1,run,0.75\n')
print('Inference complete.', flush=True)
"""


def fake_track(monkeypatch, tmp_path, behaviour='ok'):
    script = tmp_path / 'fake_track.py'
    script.write_text(FAKE_TRACK % behaviour, encoding='utf-8')
    monkeypatch.setattr(runner, 'TRACK_SCRIPT', script)


def fake_infer(monkeypatch, tmp_path):
    script = tmp_path / 'fake_infer.py'
    script.write_text(FAKE_INFER, encoding='utf-8')
    monkeypatch.setattr(runner, 'INFER_SCRIPT', script)


def drain(handle, timeout=60):
    handle.thread.join(timeout=timeout)
    assert not handle.thread.is_alive()
    chunks = []
    while not handle.log_queue.empty():
        chunks.append(handle.log_queue.get_nowait())
    return handle.done_queue.get_nowait(), ''.join(chunks)


def test_start_track_run_refuses_a_bad_config_before_launching(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not launch'))
    with pytest.raises(ValueError, match='not found'):
        runner.start_track_run(analyse.TrackConfig(video=tmp_path / 'gone.mp4', prompts=['x'], out=tmp_path / 'o'))
    assert not (tmp_path / 'o').exists()


def test_start_track_run_streams_the_log_and_writes_results(tmp_path, monkeypatch, clip):
    monkeypatch.delenv('HF_HOME', raising=False)
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path / 'empty-cache'))
    fake_track(monkeypatch, tmp_path)
    out = tmp_path / 'o'
    done, log = drain(runner.start_track_run(analyse.TrackConfig(video=clip, prompts=['car'], out=out, detector='owlv2')))
    assert done == ('success', '')
    assert 'Loading OWLv2' in log and '0.6 GB' in log and 'fake detector loading' in log
    assert analyse.read_track_results(out, clip).labels[0].count == 2


def test_start_track_run_reports_a_non_zero_exit(tmp_path, monkeypatch, clip):
    fake_track(monkeypatch, tmp_path, 'crash')
    done, log = drain(runner.start_track_run(analyse.TrackConfig(video=clip, prompts=['car'], out=tmp_path / 'o')))
    assert done[0] == 'error' and 'Tracking exited with code 3' in done[1]
    assert 'out of memory' in log


def test_start_track_run_stop_ends_the_process_cleanly(tmp_path, monkeypatch, clip):
    fake_track(monkeypatch, tmp_path, 'hang')
    handle = runner.start_track_run(analyse.TrackConfig(video=clip, prompts=['car'], out=tmp_path / 'o'))
    deadline = time.monotonic() + 30
    while handle._process_state.process is None and time.monotonic() < deadline:
        time.sleep(.02)
    process = handle._process_state.process
    assert process is not None
    assert handle.cancel()
    done, _ = drain(handle, timeout=30)
    assert done[0] == 'cancelled'
    assert process.poll() is not None


def test_infer_run_still_uses_infer_script_and_wording(tmp_path, monkeypatch):
    script = tmp_path / 'bad_infer.py'
    script.write_text('import sys; print("boom", flush=True); sys.exit(4)', encoding='utf-8')
    monkeypatch.setattr(runner, 'INFER_SCRIPT', script)
    cfg = gc.InferenceConfig(run_dir=tmp_path, modality='video', checkpoint_path=tmp_path / 'w.pth', data=tmp_path,
                             out=tmp_path / 'o')
    done, log = drain(runner.start_infer_run(cfg))
    assert done[0] == 'error' and 'Inference exited with code 4' in done[1]
    assert 'Starting inference' in log and 'boom' in log


# ---------------------------------------------------------------------------
# The page, driven through the real widget callbacks
# ---------------------------------------------------------------------------

def dispatch(ui, item, data=None):
    callback = ui.dpg.get_item_callback(item)
    assert callback is not None
    ui.dpg.run_callbacks([[callback, item, data, ui.dpg.get_item_user_data(item)]])


@pytest.fixture
def ui():
    app.dpg.create_context()
    app.build_ui()
    try:
        yield app
    finally:
        analyse_page.shutdown()
        app.stop_video_playback(timeout=2)
        app.dpg.destroy_context()


def text_under(ui, item) -> str:
    """Every text value below an item, as the user would read it."""
    parts = []
    children = ui.dpg.get_item_children(item) or {}
    for slot in children.values():
        for child in slot:
            if ui.dpg.get_item_type(child) == 'mvAppItemType::mvText':
                parts.append(str(ui.dpg.get_value(child)))
            parts.append(text_under(ui, child))
    return '\n'.join(p for p in parts if p)


def wait_for_action(ui, timeout=60):
    deadline = time.monotonic() + timeout
    while analyse_page._active is not None and time.monotonic() < deadline:
        analyse_page.poll()
        time.sleep(.02)
    assert analyse_page._active is None, 'the action did not finish'


def open_page(ui, tmp_path, *, video=None, run=False, **run_kwargs):
    ui.dpg.set_value('outdir_input', str(tmp_path / 'out'))
    if run:
        video_run(tmp_path, **run_kwargs)
    ui.on_nav_selected(user_data='analyse')
    if video is not None:
        ui.dpg.set_value(analyse_page.VIDEO_INPUT, str(video))
        dispatch(ui, 'analyse_load_button')


def test_page_is_reachable_and_states_its_limit(ui):
    ui.on_nav_selected(user_data='analyse')
    assert ui.dpg.is_item_shown('page_analyse')
    assert not ui.dpg.is_item_shown('page_test')
    assert 'ANALYSE VIDEO' in ui.dpg.get_value('workspace_location')
    page = text_under(ui, 'page_analyse')
    assert 'answers only with its own classes' in page and 'not your model' in page
    assert '0.7 GB' in page


@pytest.mark.parametrize('action', ['segment', 'ask'])
def test_reserved_actions_say_coming_later_and_cannot_be_used(ui, action):
    # Changed with the user's approval (2026-11-13): Segment (V1c) and Ask (V1d) are real actions now, so they are not
    # reserved and their buttons are enabled with a callback. Any placeholder that remains still says "coming later",
    # is disabled and has no callback, so the rule holds for future placeholders.
    assert action not in {reserved.key for reserved in analyse.RESERVED_ACTIONS}
    button = f'analyse_{action}_button'
    assert 'coming later' not in ui.dpg.get_item_label(button)
    assert ui.dpg.get_item_configuration(button)['enabled'] is True
    assert ui.dpg.get_item_callback(button) is not None
    for reserved in analyse.RESERVED_ACTIONS:
        placeholder = f'analyse_{reserved.key}_button'
        assert 'coming later' in ui.dpg.get_item_label(placeholder)
        assert ui.dpg.get_item_configuration(placeholder)['enabled'] is False
        assert ui.dpg.get_item_callback(placeholder) is None


def test_every_app_page_still_switches(ui):
    for key, _ in ui.NAV_ITEMS:
        ui.on_nav_selected(user_data=key)
        assert ui.dpg.is_item_shown(f'page_{key}')
        for other, _ in ui.NAV_ITEMS:
            if other != key:
                assert not ui.dpg.is_item_shown(f'page_{other}')


def test_loading_a_video_previews_it(ui, tmp_path, clip):
    open_page(ui, tmp_path, video=clip)
    assert '64x48' in ui.dpg.get_value('analyse_video_status')
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not ui.dpg.does_item_exist(analyse_page.TEXTURE):
        analyse_page.poll()
        time.sleep(.01)
    assert ui.dpg.does_item_exist(analyse_page.IMAGE)
    assert ui.dpg.is_item_shown('analyse_player_controls')
    # Leaving the page pauses it, and the Dataset page's own player is not involved.
    ui.on_nav_selected(user_data='overview')
    assert not analyse_page._player.state.playing
    assert ui._video_player is None


@pytest.mark.parametrize('name,bytes_,expected', [
    ('gone.mp4', None, 'not found'), ('broken.mp4', b'junk' * 100, 'Could not read'), ('a.txt', b'x', 'not a supported'),
])
def test_bad_video_is_explained_and_clears_the_preview(ui, tmp_path, clip, name, bytes_, expected):
    open_page(ui, tmp_path, video=clip)
    assert analyse_page._player is not None
    bad = tmp_path / name
    if bytes_ is not None:
        bad.write_bytes(bytes_)
    ui.dpg.set_value(analyse_page.VIDEO_INPUT, str(bad))
    dispatch(ui, 'analyse_load_button')
    assert expected in ui.dpg.get_value('analyse_video_status')
    assert analyse_page._player is None


def test_predict_without_a_run_asks_for_one(ui, tmp_path, clip, monkeypatch):
    monkeypatch.setattr(analyse_page, 'start_infer_run', lambda cfg: pytest.fail('must not launch'))
    open_page(ui, tmp_path, video=clip)
    dispatch(ui, 'analyse_predict_button')
    assert 'Choose a trained run' in ui.dpg.get_value('analyse_predict_message')


def test_predict_without_a_video_asks_for_one(ui, tmp_path, monkeypatch):
    monkeypatch.setattr(analyse_page, 'start_infer_run', lambda cfg: pytest.fail('must not launch'))
    open_page(ui, tmp_path, run=True)
    dispatch(ui, 'analyse_predict_button')
    assert 'Choose a video' in ui.dpg.get_value('analyse_predict_message')


def test_run_without_a_checkpoint_is_explained(ui, tmp_path, clip, monkeypatch):
    monkeypatch.setattr(analyse_page, 'start_infer_run', lambda cfg: pytest.fail('must not launch'))
    run = video_run(tmp_path)
    (run / 'train_output' / 'model_weights.pth').unlink()
    open_page(ui, tmp_path, video=clip)
    assert 'no saved checkpoint' in ui.dpg.get_value('analyse_run_info')
    dispatch(ui, 'analyse_predict_button')
    assert 'no saved checkpoint' in ui.dpg.get_value('analyse_predict_message')


def test_predict_reuses_the_test_page_path_and_shows_the_answer(ui, tmp_path, clip, monkeypatch):
    fake_infer(monkeypatch, tmp_path)
    open_page(ui, tmp_path, video=clip, run=True)
    assert 'r3d_18' in ui.dpg.get_value('analyse_run_info')
    assert 'run, walk' in ui.dpg.get_value('analyse_run_info')
    seen = []
    real = runner.start_infer_run
    monkeypatch.setattr(analyse_page, 'start_infer_run', lambda cfg: seen.append(cfg) or real(cfg))
    dispatch(ui, 'analyse_predict_button')
    assert ui.dpg.get_item_configuration('analyse_track_button')['enabled'] is False
    wait_for_action(ui)
    cfg = seen[0]
    assert cfg.modality == 'video' and cfg.data == clip and cfg.model_version == 'r3d_18'
    assert cfg.label_mapping_path is not None
    assert cfg.out.parent.name == 'desktop-inference'
    results = text_under(ui, 'analyse_predict_results')
    assert 'Predicted class: run' in results and 'Confidence: 75.0%' in results
    assert 'This run has no error model' in results
    assert 'Produced by your trained model: deeptune-1 (r3d_18' in results
    assert ui.dpg.get_item_configuration('analyse_track_button')['enabled'] is True


def test_prediction_clears_when_another_run_or_video_is_chosen(ui, tmp_path, clip, monkeypatch):
    fake_infer(monkeypatch, tmp_path)
    open_page(ui, tmp_path, video=clip, run=True)
    dispatch(ui, 'analyse_predict_button')
    wait_for_action(ui)
    assert text_under(ui, 'analyse_predict_results')
    dispatch(ui, 'analyse_run_combo', None)
    assert not text_under(ui, 'analyse_predict_results')


def test_empty_prompt_is_refused_without_launching(ui, tmp_path, clip, monkeypatch):
    monkeypatch.setattr(analyse_page, 'start_track_run', lambda cfg: pytest.fail('must not launch'))
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_prompt_input', ' , ')
    dispatch(ui, 'analyse_track_button')
    assert 'Type at least one thing' in ui.dpg.get_value('analyse_track_message')


def test_track_without_a_video_is_refused(ui, tmp_path, monkeypatch):
    monkeypatch.setattr(analyse_page, 'start_track_run', lambda cfg: pytest.fail('must not launch'))
    open_page(ui, tmp_path)
    ui.dpg.set_value('analyse_prompt_input', 'car')
    dispatch(ui, 'analyse_track_button')
    assert 'Choose a video' in ui.dpg.get_value('analyse_track_message')


def test_track_without_an_output_folder_is_refused(ui, tmp_path, clip, monkeypatch):
    monkeypatch.setattr(analyse_page, 'start_track_run', lambda cfg: pytest.fail('must not launch'))
    ui.on_nav_selected(user_data='analyse')
    ui.dpg.set_value('outdir_input', '')
    ui.dpg.set_value(analyse_page.VIDEO_INPUT, str(clip))
    ui.dpg.set_value('analyse_prompt_input', 'car')
    dispatch(ui, 'analyse_track_button')
    assert 'output folder' in ui.dpg.get_value('analyse_track_message')


def test_detector_choice_moves_the_threshold_and_the_download_note(ui):
    dpg = ui.dpg
    assert dpg.get_value('analyse_score_input') == pytest.approx(analyse.default_track_score('grounding_dino'))
    dpg.set_value('analyse_score_input', 0.9)
    dpg.set_value('analyse_detector_combo', 'OWLv2')
    dispatch(ui, 'analyse_detector_combo', 'OWLv2')
    assert dpg.get_value('analyse_score_input') == pytest.approx(analyse.default_track_score('owlv2'))
    assert '0.6 GB' in dpg.get_value('analyse_detector_note')


def test_track_shows_counts_model_estimate_note_and_plays_the_overlay(ui, tmp_path, clip, monkeypatch):
    fake_track(monkeypatch, tmp_path)
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_prompt_input', 'car, bus')
    ui.dpg.set_value('analyse_every_n_input', 3)
    seen = []
    real = runner.start_track_run
    monkeypatch.setattr(analyse_page, 'start_track_run', lambda cfg: seen.append(cfg) or real(cfg))
    dispatch(ui, 'analyse_track_button')
    assert ui.dpg.is_item_shown('analyse_active_indicator')
    assert ui.dpg.get_item_configuration('analyse_track_stop_button')['enabled'] is True
    assert ui.dpg.get_item_configuration('analyse_predict_stop_button')['enabled'] is False
    wait_for_action(ui)
    cfg = seen[0]
    assert cfg.prompts == ['car', 'bus'] and cfg.every_n_frames == 3 and cfg.detector == 'grounding_dino'
    assert analyse.threshold_flags(cfg.detector, cfg.track_score) == []
    assert cfg.out.parent == tmp_path / 'out' / 'analyse-video'
    results = text_under(ui, 'analyse_track_results')
    for expected in ('car', 'bus', '0.1 s', '0.9 s', 'fake/detector', 'not your trained model', 'tracker estimates',
                     'not measured accuracy'):
        assert expected in results
    assert 'No tracks found' not in results
    assert analyse_page._player.path == cfg.out / clip.stem / 'overlay.mp4'
    assert 'overlay' in ui.dpg.get_value('analyse_showing_text')
    dispatch(ui, 'analyse_show_original_button')
    assert analyse_page._player.path == clip
    assert 'your video' in ui.dpg.get_value('analyse_showing_text')
    dispatch(ui, 'analyse_show_overlay_button')
    assert analyse_page._player.path.name == 'overlay.mp4'
    assert not ui.gc.list_runs(tmp_path / 'out')


def test_track_with_nothing_found_is_not_shown_as_a_failure(ui, tmp_path, clip, monkeypatch):
    fake_track(monkeypatch, tmp_path, 'empty')
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_prompt_input', 'unicorn')
    dispatch(ui, 'analyse_track_button')
    wait_for_action(ui)
    message_color = ui.dpg.get_item_configuration('analyse_track_message')['color']
    assert 'no tracks found' in ui.dpg.get_value('analyse_track_message')
    assert [round(c * 255) if c <= 1 else round(c) for c in message_color[:3]] != list(ui.ERROR)
    assert ui.dpg.get_value('status_text') == 'Tracking complete: no tracks found'
    results = text_under(ui, 'analyse_track_results')
    assert 'No tracks found' in results and 'lower score threshold' in results and 'different prompt' in results
    assert 'unicorn' in results


def test_track_failure_shows_the_last_log_lines(ui, tmp_path, clip, monkeypatch):
    fake_track(monkeypatch, tmp_path, 'crash')
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_prompt_input', 'car')
    dispatch(ui, 'analyse_track_button')
    wait_for_action(ui)
    message = ui.dpg.get_value('analyse_track_message')
    assert 'exited with code 3' in message and 'out of memory' in message
    assert not text_under(ui, 'analyse_track_results')
    assert analyse_page._player.path == clip  # the preview is untouched


def test_track_finishing_without_a_summary_is_an_error(ui, tmp_path, clip, monkeypatch):
    fake_track(monkeypatch, tmp_path, 'no_summary')
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_prompt_input', 'car')
    dispatch(ui, 'analyse_track_button')
    wait_for_action(ui)
    assert 'summary.json is missing' in ui.dpg.get_value('analyse_track_message')


def test_stop_cancels_and_shows_no_result(ui, tmp_path, clip, monkeypatch):
    fake_track(monkeypatch, tmp_path, 'hang')
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_prompt_input', 'car')
    dispatch(ui, 'analyse_track_button')
    deadline = time.monotonic() + 30
    state = analyse_page._active.handle._process_state
    while state.process is None and time.monotonic() < deadline:
        analyse_page.poll()
        time.sleep(.02)
    dispatch(ui, 'analyse_track_stop_button')
    wait_for_action(ui)
    assert 'Stopped' in ui.dpg.get_value('analyse_track_message')
    assert not text_under(ui, 'analyse_track_results')
    assert ui.dpg.get_item_configuration('analyse_track_button')['enabled'] is True


def test_second_action_cannot_start_while_one_runs(ui, tmp_path, clip, monkeypatch):
    fake_track(monkeypatch, tmp_path, 'hang')
    open_page(ui, tmp_path, video=clip, run=True)
    ui.dpg.set_value('analyse_prompt_input', 'car')
    dispatch(ui, 'analyse_track_button')
    active = analyse_page._active
    monkeypatch.setattr(analyse_page, 'start_infer_run', lambda cfg: pytest.fail('must not launch'))
    analyse_page.on_predict_clicked()
    assert analyse_page._active is active


def test_compact_layout_handles_the_page(ui):
    ui.on_nav_selected(user_data='analyse')
    ui.update_layout(900, 640)
    assert ui.dpg.get_item_configuration(analyse_page.VIDEO_INPUT)['width'] == -1
    ui.update_layout(1320, 920)
    assert ui.dpg.get_item_configuration(analyse_page.VIDEO_INPUT)['width'] == -280


# ---------------------------------------------------------------------------
# Runs whose recorded options differ, and what infer.py warned about
# ---------------------------------------------------------------------------

def add_eval_args(run: Path, **changes) -> None:
    train = json.loads((run / 'train_output' / 'cli_arguments.json').read_text(encoding='utf-8'))
    folder = run / 'eval_output'
    folder.mkdir()
    (folder / 'cli_arguments.json').write_text(json.dumps({**train, **changes}), encoding='utf-8')


def test_matching_recorded_settings_raise_nothing(tmp_path):
    run_dir = video_run(tmp_path)
    add_eval_args(run_dir)
    run = gc.read_run_results(run_dir)
    assert analyse.run_problems(run) == [] and analyse.run_warnings(run) == []


def test_model_settings_that_disagree_stop_predict(tmp_path):
    run_dir = video_run(tmp_path, model_version='resnet18')
    add_eval_args(run_dir, pooling='attention')
    problems = analyse.run_problems(gc.read_run_results(run_dir))
    assert len(problems) == 1 and "pooling: 'mean' in training, 'attention' in evaluation" in problems[0]


def test_clip_settings_that_disagree_only_warn(tmp_path):
    run_dir = video_run(tmp_path)
    add_eval_args(run_dir, num_frames=16)
    train = run_dir / 'train_output' / 'cli_arguments.json'
    train.write_text(json.dumps({**json.loads(train.read_text(encoding='utf-8')), 'num_frames': 8}), encoding='utf-8')
    run = gc.read_run_results(run_dir)
    assert analyse.run_problems(run) == []
    assert any('num_frames: 8 in training, 16 in evaluation' in w for w in analyse.run_warnings(run))


@pytest.mark.parametrize('field', ['model_version', 'num_classes'])
def test_run_missing_a_model_setting_is_not_rebuilt_from_defaults(tmp_path, field):
    run_dir = video_run(tmp_path)
    args = run_dir / 'train_output' / 'cli_arguments.json'
    saved = json.loads(args.read_text(encoding='utf-8'))
    del saved[field]
    args.write_text(json.dumps(saved), encoding='utf-8')
    assert any(field in p for p in analyse.run_problems(gc.read_run_results(run_dir)))


def test_regression_run_needs_no_class_count_or_names(tmp_path):
    run_dir = video_run(tmp_path, mode='reg')
    args = run_dir / 'train_output' / 'cli_arguments.json'
    saved = json.loads(args.read_text(encoding='utf-8'))
    del saved['num_classes']
    args.write_text(json.dumps(saved), encoding='utf-8')
    run = gc.read_run_results(run_dir)
    run.label_mapping = None
    assert analyse.run_problems(run) == [] and analyse.run_warnings(run) == []


def test_class_names_that_do_not_fit_the_class_count_are_flagged(tmp_path):
    run = gc.read_run_results(video_run(tmp_path))
    run.label_mapping = {'a': 0, 'b': 1, 'c': 2}
    assert any('3 class names for 2' in w for w in analyse.run_warnings(run))
    run.label_mapping = None
    assert any('no class names' in w for w in analyse.run_warnings(run))


def test_native_model_is_not_described_with_a_pooling_it_ignores(tmp_path):
    assert 'pooling' not in analyse.describe_run(gc.read_run_results(video_run(tmp_path)))
    frames = video_run(tmp_path, name='deeptune-2', model_version='resnet18')
    assert 'mean pooling' in analyse.describe_run(gc.read_run_results(frames))


def test_infer_warnings_are_read_from_what_the_real_code_prints(tmp_path):
    """Real warning functions, so a reworded message fails here and not silently on the page."""
    from evaluators.error_model import load_error_model_near
    from src.video.multi_clip import error_model_clips_mismatch
    lines = []
    (tmp_path / 'error_model.json').write_text('{}', encoding='utf-8')
    checkpoint = tmp_path / 'model_weights.pth'
    assert error_model_clips_mismatch(checkpoint, 3, warn=lines.append)
    assert load_error_model_near(checkpoint, 'cls', warn=lines.append) is None
    assert len(lines) == 2
    log = 'Loaded 1 sample(s)\n' + '\n'.join(lines) + '\nInference complete.\n'
    assert analyse.prediction_log_warnings(log) == lines
    assert analyse.prediction_log_warnings('Loaded 1 sample(s)\nInference complete.\n') == []


@pytest.mark.parametrize('log,expected', [
    ('RuntimeError: CUDA out of memory. Tried to allocate 2 GB', 'ran out of memory'),
    ("OSError: We couldn't connect to 'https://huggingface.co'", 'network connection'),
    ('huggingface_hub.errors.LocalEntryNotFoundError: cannot find', 'network connection'),
    ('OSError: [Errno 28] No space left on device', 'disk is full'),
    ('RuntimeError: Error(s) in loading state_dict: size mismatch for fc.weight', 'does not fit'),
    ('ValueError: something else', ''),
])
def test_failure_hint(log, expected):
    assert (expected in analyse.failure_hint(log)) and bool(analyse.failure_hint(log)) == bool(expected)


def test_predict_is_stopped_when_recorded_model_settings_disagree(ui, tmp_path, clip, monkeypatch):
    monkeypatch.setattr(analyse_page, 'start_infer_run', lambda cfg: pytest.fail('must not launch'))
    add_eval_args(video_run(tmp_path), model_version='resnet18')
    open_page(ui, tmp_path, video=clip)
    assert 'disagree' in ui.dpg.get_value('analyse_run_info')
    dispatch(ui, 'analyse_predict_button')
    assert 'model_version' in ui.dpg.get_value('analyse_predict_message')


def test_checkpoint_deleted_after_the_run_was_chosen_stops_predict(ui, tmp_path, clip, monkeypatch):
    monkeypatch.setattr(analyse_page, 'start_infer_run', lambda cfg: pytest.fail('must not launch'))
    open_page(ui, tmp_path, video=clip, run=True)
    (tmp_path / 'out' / 'deeptune-1' / 'train_output' / 'model_weights.pth').unlink()
    dispatch(ui, 'analyse_predict_button')
    assert 'checkpoint is missing' in ui.dpg.get_value('analyse_predict_message')


def test_prediction_and_run_survive_the_label_changing_when_the_page_reopens(ui, tmp_path, clip, monkeypatch):
    fake_infer(monkeypatch, tmp_path)
    first = video_run(tmp_path, name='deeptune-1')
    second = video_run(tmp_path, name='deeptune-2')
    os.utime(second, (1_000_000_000, 1_000_000_000))
    open_page(ui, tmp_path, video=clip)
    assert 'deeptune-1' in ui.dpg.get_value('analyse_run_combo')
    dispatch(ui, 'analyse_predict_button')
    wait_for_action(ui)
    os.utime(first, (1_100_000_000, 1_100_000_000))  # the same folder, so a different label
    ui.on_nav_selected(user_data='overview')
    ui.on_nav_selected(user_data='analyse')
    assert 'deeptune-1' in ui.dpg.get_value('analyse_run_combo')
    assert analyse_page._selected_run.run_dir == first
    assert 'Predicted class: run' in text_under(ui, 'analyse_predict_results')


FAKE_INFER_WARNS = FAKE_INFER.replace(
    "print('Inference complete.', flush=True)",
    "print('Warning: the error model (x) was fitted on 1 clip(s) per video, but this run averages 3; '\n"
    "      'expected_error may be miscalibrated.', flush=True)\nprint('Inference complete.', flush=True)")


def test_infer_warning_reaches_the_page_beside_the_result(ui, tmp_path, clip, monkeypatch):
    script = tmp_path / 'fake_infer.py'
    script.write_text(FAKE_INFER_WARNS, encoding='utf-8')
    monkeypatch.setattr(runner, 'INFER_SCRIPT', script)
    open_page(ui, tmp_path, video=clip, run=True)
    dispatch(ui, 'analyse_predict_button')
    wait_for_action(ui)
    assert 'may be miscalibrated' in text_under(ui, 'analyse_predict_results')


def test_failed_predict_says_why_in_plain_words(ui, tmp_path, clip, monkeypatch):
    script = tmp_path / 'bad_infer.py'
    script.write_text('import sys; print("RuntimeError: size mismatch for fc.weight", flush=True); sys.exit(1)',
                      encoding='utf-8')
    monkeypatch.setattr(runner, 'INFER_SCRIPT', script)
    open_page(ui, tmp_path, video=clip, run=True)
    dispatch(ui, 'analyse_predict_button')
    wait_for_action(ui)
    message = ui.dpg.get_value('analyse_predict_message')
    assert 'does not fit the model' in message and 'exited with code 1' in message and 'size mismatch' in message
    assert not text_under(ui, 'analyse_predict_results')


def test_a_new_track_run_drops_the_old_overlay(ui, tmp_path, clip, monkeypatch):
    fake_track(monkeypatch, tmp_path)
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_prompt_input', 'car')
    dispatch(ui, 'analyse_track_button')
    wait_for_action(ui)
    assert analyse_page._player.path.name == 'overlay.mp4'
    fake_track(monkeypatch, tmp_path, 'crash')
    dispatch(ui, 'analyse_track_button')
    wait_for_action(ui)
    assert analyse_page._player.path == clip
    assert ui.dpg.get_item_configuration('analyse_show_overlay_button')['enabled'] is False


def test_track_button_discloses_a_download_before_it_starts(ui, tmp_path, monkeypatch):
    monkeypatch.delenv('HF_HOME', raising=False)
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path))
    ui.on_nav_selected(user_data='analyse')
    assert '0.7 GB' in ui.dpg.get_item_label('analyse_track_button')
    assert str(tmp_path) in ui.dpg.get_value('analyse_detector_note')
    ui.dpg.set_value('analyse_detector_combo', 'OWLv2')
    dispatch(ui, 'analyse_detector_combo', 'OWLv2')
    assert '0.6 GB' in ui.dpg.get_item_label('analyse_track_button')
    weights = tmp_path / 'models--google--owlv2-base-patch16-ensemble' / 'snapshots' / 'abc'
    weights.mkdir(parents=True)
    (weights / 'model.safetensors').write_bytes(b'x')
    ui.on_nav_selected(user_data='analyse')
    assert ui.dpg.get_item_label('analyse_track_button') == 'Find, track and count'
    assert 'no download is expected' in ui.dpg.get_value('analyse_detector_note')


# ---------------------------------------------------------------------------
# A real tiny run: deeptune.py's files, infer.py's files and what the page reads
# ---------------------------------------------------------------------------

def test_real_run_layout_and_real_infer_reach_the_page_logic(tmp_path, monkeypatch, capsys):
    """Nothing faked but the model size: a dummy 3D model trained for one epoch on CPU."""
    pytest.importorskip('av')
    import torchvision

    import deeptune
    import embed.video.embed as embed_mod
    import evaluators.video.evaluate as eval_mod
    import infer
    import inference.video as infer_mod
    import trainers.video.train as train_mod
    from datasets.video_synth import translating_clip

    small = torchvision.transforms.Compose([torchvision.transforms.Resize((32, 32)), torchvision.transforms.ToTensor()])
    for module in (train_mod, eval_mod, embed_mod, infer_mod):
        monkeypatch.setattr(module, 'transformations', small)
    versions = dict(gc.MODEL_VERSIONS_BY_MODALITY)
    versions['video'] = [*versions['video'], 'dummy_video3d']
    monkeypatch.setattr(gc, 'MODEL_VERSIONS_BY_MODALITY', versions)

    rows = [{'videos': str(translating_clip(tmp_path / f'{name}_{i}.mp4', 10, dx, 0, size=32, seed=i)), 'labels': name}
            for name, dx in (('left', -2), ('right', 2)) for i in range(6)]
    pd.DataFrame(rows).to_csv(tmp_path / 'clips.csv', index=False)
    out = tmp_path / 'out'
    deeptune.main(['--modality', 'video', '--out', str(out), '--model_version', 'dummy_video3d', '--num_epochs', '1',
                   '--batch_size', '4', '--num_frames', '2', '--added_layers', '1', '--embed_size', '16',
                   '--fixed-seed', '--df', str(tmp_path / 'clips.csv'), '--raw-data'])

    choices = analyse.list_video_runs(out)
    assert list(p.parent.name for p in choices.runs.values()) == ['out'] and choices.hidden == 0
    run = gc.read_run_results(next(iter(choices.runs.values())))
    assert analyse.run_problems(run) == [] and analyse.run_warnings(run) == []
    clip = Path(rows[0]['videos'])

    def predict(name):
        target = analyse.timestamped_folder(tmp_path / name)
        capsys.readouterr()
        assert infer.main(gc.build_infer_argv(gc.infer_config_from_run(run, clip, target))) == 0
        log = capsys.readouterr().out
        return analyse.summarise_prediction(gc.read_inference_results(target), run, clip), log

    view, log = predict('fitted')
    assert not view.error
    assert view.answer in ('Predicted class: left', 'Predicted class: right')
    assert view.confidence.startswith('Confidence: ')
    # 12 clips are too few to fit on, so the real file says constant, and the page must say what that means.
    assert 'run-wide validation rate, the same for every video' in view.expected_error
    assert 'chance' not in view.expected_error
    assert analyse.prediction_log_warnings(log) == []

    # An error model fitted on other weights: refused, said on the page, and no number.
    error_model = Path(run.checkpoint_path).parent / 'error_model.json'
    saved = json.loads(error_model.read_text(encoding='utf-8'))
    saved['fit_info']['weights_sha256'] = 'f' * 64
    error_model.write_text(json.dumps(saved), encoding='utf-8')
    view, log = predict('refused')
    assert 'could not be used' in view.expected_error and '%' not in view.expected_error
    assert any('different weights' in line for line in analyse.prediction_log_warnings(log))

    # The file gone: the plain statement, and still no number.
    error_model.unlink()
    view, _ = predict('none')
    assert not view.error and 'This run has no error model' in view.expected_error
    assert view.answer.startswith('Predicted class: ')


# ---------------------------------------------------------------------------
# Review V-041
# ---------------------------------------------------------------------------

def moving_box(frame: int, speed: float = 12.0, score: float = 0.8):
    from spatial.detect import Detection
    return [Detection((5.0 + speed * frame, 5.0, 45.0 + speed * frame, 45.0), score, 'x')] if frame >= 1 else []


def count_through_real_cli(tmp_path, clip, source, name, track_score=None, every_n=1):
    """The real pipeline and tracker with the page's own flags. Only the detector is scripted."""
    import track
    from spatial.detect import FakeDetector
    out = tmp_path / name
    cfg = analyse.TrackConfig(video=clip, prompts=['x'], out=out, every_n_frames=every_n, track_score=track_score)
    assert track.cli(analyse.build_track_argv(cfg), detector=FakeDetector(source)) == 0
    return analyse.read_track_results(out, clip, 'grounding_dino')


def test_page_default_frames_step_counts_a_moving_object_that_enters_late(ui, tmp_path):
    clip = write_clip(tmp_path / 'long.mp4', frames=40, size=(640, 48))
    source = {i: moving_box(i) for i in range(40)}
    step = ui.dpg.get_value('analyse_every_n_input')
    assert step == 1
    assert count_through_real_cli(tmp_path, clip, source, 'page', every_n=step).labels[0].count == 1
    # What the old default did to the same video.
    assert count_through_real_cli(tmp_path, clip, source, 'five', every_n=5).labels[0].count == 0


def test_a_step_above_one_is_disclosed_before_and_after_the_run(ui, tmp_path, clip, monkeypatch):
    fake_track(monkeypatch, tmp_path)
    open_page(ui, tmp_path, video=clip)
    assert analyse.FRAMES_STEP_NOTE in text_under(ui, 'page_analyse')
    assert 'missed' in analyse.FRAMES_STEP_NOTE and 'split' in analyse.FRAMES_STEP_NOTE
    results = analyse.TrackResults(video_dir=tmp_path, video='a.mp4', labels=[], every_n_frames=5, num_frames=10)
    analyse_page._render_tracking(results)
    assert analyse.FRAMES_STEP_NOTE in text_under(ui, 'analyse_track_results')
    analyse_page._render_tracking(analyse.TrackResults(video_dir=tmp_path, video='a.mp4', every_n_frames=1, num_frames=10))
    assert analyse.FRAMES_STEP_NOTE not in text_under(ui, 'analyse_track_results')


@pytest.mark.parametrize('detector', ['grounding_dino', 'owlv2'])
@pytest.mark.parametrize('score', [0.05, 0.1, 0.15, 0.25, 0.3, 0.45, 0.6, 0.9])
def test_box_from_frame_2_is_tracked_at_a_threshold_equal_to_its_score(tmp_path, detector, score):
    import track
    from spatial.detect import Detection
    from spatial.track import ByteTracker
    cfg = analyse.TrackConfig(video=Path('a.mp4'), prompts=['x'], out=tmp_path, detector=detector, track_score=score)
    tracker = ByteTracker(frame_rate=30, **track.tracker_kwargs(parse_with_real_track_cli(analyse.build_track_argv(cfg))))
    box = Detection((10.0, 10.0, 50.0, 50.0), score, 'x')
    seen = set()
    for frame in range(50):
        seen |= {o.track_id for o in tracker.update([box] if frame >= 1 else [])}
    assert len(seen) == 1


def test_fusing_stays_the_default_for_other_callers_and_is_recorded(tmp_path, clip):
    import track
    from spatial.detect import FakeDetector
    from spatial.track import ByteTracker
    assert ByteTracker().fuse_score is True
    assert track.cli(['--video', str(clip), '--prompt', 'x', '--out', str(tmp_path / 'o')], detector=FakeDetector({})) == 0
    record = json.loads((tmp_path / 'o' / 'track_arguments.json').read_text(encoding='utf-8'))
    assert record['tracker_settings']['fuse_score'] is False


def test_advice_for_a_weak_box_is_true_when_followed(tmp_path):
    clip = write_clip(tmp_path / 'still.mp4', frames=30)
    source = {i: moving_box(i, speed=0.0, score=0.306) for i in range(30)}
    first = count_through_real_cli(tmp_path, clip, source, 'default')
    assert first.total_tracks == 0
    assert 'best score 0.31' in first.no_tracks_message and 'at least 0.45' in first.no_tracks_message
    assert 'Set the score threshold to 0.30 or lower' in first.no_tracks_message
    assert count_through_real_cli(tmp_path, clip, source, 'followed', track_score=0.30).total_tracks == 1


def test_message_does_not_advise_a_lower_threshold_that_cannot_help(tmp_path):
    """A strong box seen once, and a box too fast to match: the threshold is not the problem."""
    clip = write_clip(tmp_path / 'once.mp4', frames=30)
    for name, source in (('once', {3: moving_box(3, speed=0.0)}), ('fast', {i: moving_box(i, speed=40.0) for i in range(30)})):
        results = count_through_real_cli(tmp_path, clip, source, name)
        assert results.total_tracks == 0
        assert 'A lower threshold will not help' in results.no_tracks_message
        assert 'needs a score of at least' not in results.no_tracks_message
        assert 'at 0.45' in results.no_tracks_message
        assert count_through_real_cli(tmp_path, clip, source, f'{name}-low', track_score=0.1).total_tracks == 0


def test_message_for_no_boxes_names_the_lowest_score_kept(tmp_path):
    clip = write_clip(tmp_path / 'empty.mp4', frames=6)
    assert 'below 0.20' in count_through_real_cli(tmp_path, clip, {}, 'none').no_tracks_message


def fitted_error_model(run_dir: Path, **fit) -> None:
    (run_dir / 'train_output' / 'error_model.json').write_text(json.dumps({'method': fit.pop('method'), 'fit_info': fit}),
                                                               encoding='utf-8')


def stated(run_dir: Path, **columns):
    frame = {'predicted_label': ['run'], 'confidence': [0.9], 'expected_error': [0.12], **columns}
    return analyse.summarise_prediction(prediction(frame), gc.read_run_results(run_dir), Path('a.mp4'))


def test_isotonic_estimate_is_worded_as_what_validation_showed(tmp_path):
    run_dir = video_run(tmp_path)
    fitted_error_model(run_dir, method='isotonic', n_samples=240, fallback_reason=None)
    view = stated(run_dir)
    assert view.expected_error == 'Expected error: on validation clips with similar confidence, about 12.0% were wrong (240 clips).'
    assert any('never trained on' in note for note in view.notes)


def test_constant_estimate_gives_the_real_count_and_not_the_smoothed_value_as_observed(tmp_path):
    run_dir = video_run(tmp_path)
    fitted_error_model(run_dir, method='constant', n_samples=12, n_errors=0, fallback_reason='only 12 fit samples (< 30)')
    view = stated(run_dir, expected_error=[0.0714])
    assert '0 of 12 validation clips were wrong' in view.expected_error and '7.1%' in view.expected_error
    assert '7.1% were wrong' not in view.expected_error
    assert 'the same for every video' in view.expected_error


def test_constant_estimate_without_a_count_does_not_claim_an_observed_share(tmp_path):
    run_dir = video_run(tmp_path)
    fitted_error_model(run_dir, method='constant', n_samples=12, fallback_reason='only 12 fit samples (< 30)')
    view = stated(run_dir)
    assert 'were wrong' not in view.expected_error


def test_constant_estimate_says_it_is_the_same_for_every_video(tmp_path):
    run_dir = video_run(tmp_path)
    fitted_error_model(run_dir, method='constant', n_samples=12, fallback_reason='only 12 fit samples (< 30)')
    view = stated(run_dir)
    assert 'run-wide validation rate, the same for every video' in view.expected_error
    assert '12 clips' in view.expected_error and 'only 12 fit samples' in view.expected_error
    assert 'similar confidence' not in view.expected_error


def test_estimate_is_withheld_when_clip_settings_do_not_match(tmp_path):
    run_dir = video_run(tmp_path)
    fitted_error_model(run_dir, method='isotonic', n_samples=240, test_clips=1)
    args = run_dir / 'train_output' / 'cli_arguments.json'
    args.write_text(json.dumps({**json.loads(args.read_text(encoding='utf-8')), 'test_clips': 3}), encoding='utf-8')
    text = stated(run_dir).expected_error
    assert 'withheld' in text and 'fitted on 1 clip(s)' in text and 'averages 3' in text
    assert '12' not in text


def test_estimate_is_shown_when_clip_counts_match(tmp_path):
    run_dir = video_run(tmp_path)
    fitted_error_model(run_dir, method='isotonic', n_samples=240, test_clips=3)
    args = run_dir / 'train_output' / 'cli_arguments.json'
    args.write_text(json.dumps({**json.loads(args.read_text(encoding='utf-8')), 'test_clips': 3}), encoding='utf-8')
    assert 'about 12.0%' in stated(run_dir).expected_error


def test_changing_the_video_during_a_run_cannot_mislabel_its_result(ui, tmp_path, clip, monkeypatch):
    fake_track(monkeypatch, tmp_path)
    other = write_clip(tmp_path / 'video_B.mp4')
    open_page(ui, tmp_path, video=clip, run=True)
    ui.dpg.set_value('analyse_prompt_input', 'car')
    dispatch(ui, 'analyse_track_button')
    for item in (analyse_page.VIDEO_INPUT, 'analyse_browse_button', 'analyse_load_button', 'analyse_run_combo',
                 'analyse_refresh_button'):
        assert ui.dpg.get_item_configuration(item)['enabled'] is False, item
    # The callbacks refuse too: a click can be queued, and a file dialog can already be open.
    ui.dpg.set_value(analyse_page.VIDEO_INPUT, str(other))
    dispatch(ui, 'analyse_load_button')
    analyse_page.on_video_file_selected(0, {'file_path_name': str(other), 'selections': {other.name: str(other)}})
    run_before = analyse_page._selected_run
    dispatch(ui, 'analyse_run_combo')
    analyse_page.on_refresh_runs()
    assert analyse_page._selected_run is run_before
    assert analyse_page._original == clip
    wait_for_action(ui)
    assert f'Video: {clip.name}' in text_under(ui, 'analyse_track_results')
    assert analyse_page._player.path.parent.name == clip.stem
    for item in (analyse_page.VIDEO_INPUT, 'analyse_load_button', 'analyse_run_combo', 'analyse_refresh_button'):
        assert ui.dpg.get_item_configuration(item)['enabled'] is True, item


def test_train_settings_rebuild_the_model_when_the_eval_record_lacks_them(tmp_path):
    run_dir = video_run(tmp_path, model_version='resnet18')
    args = run_dir / 'train_output' / 'cli_arguments.json'
    saved = {**json.loads(args.read_text(encoding='utf-8')), 'pooling': 'single_frame', 'num_frames': 16}
    args.write_text(json.dumps(saved), encoding='utf-8')
    evaluated = {k: v for k, v in saved.items() if k not in ('pooling', 'num_frames')}
    (run_dir / 'eval_output').mkdir()
    (run_dir / 'eval_output' / 'cli_arguments.json').write_text(json.dumps(evaluated), encoding='utf-8')
    run = gc.read_run_results(run_dir)
    assert 'pooling' not in run.cli_arguments  # the eval record, which is the bug's source
    assert analyse.run_problems(run) == []
    argv = gc.build_infer_argv(gc.infer_config_from_run(run, Path('a.mp4'), tmp_path / 'o'))
    assert argv[argv.index('--num_frames') + 1] == '16' and argv[argv.index('--pooling') + 1] == 'single_frame'
    assert 'single_frame pooling' in analyse.describe_run(run)


def test_settings_that_do_not_change_the_weights_are_not_refused(tmp_path):
    native = video_run(tmp_path, name='deeptune-native')
    add_eval_args(native, pooling='attention')
    assert analyse.run_problems(gc.read_run_results(native)) == []
    plain = video_run(tmp_path, name='deeptune-plain')
    add_eval_args(plain, freeze_backbone=True)
    assert analyse.run_problems(gc.read_run_results(plain)) == []


def test_freeze_backbone_is_still_refused_for_a_peft_run(tmp_path):
    run_dir = video_run(tmp_path)
    args = run_dir / 'train_output' / 'cli_arguments.json'
    args.write_text(json.dumps({**json.loads(args.read_text(encoding='utf-8')), 'use_peft': True, 'freeze_backbone': False}),
                    encoding='utf-8')
    add_eval_args(run_dir, freeze_backbone=True)
    assert any('freeze_backbone' in p for p in analyse.run_problems(gc.read_run_results(run_dir)))


def test_frame_model_with_no_recorded_pooling_is_refused(tmp_path):
    run_dir = video_run(tmp_path, model_version='resnet18')
    args = run_dir / 'train_output' / 'cli_arguments.json'
    saved = json.loads(args.read_text(encoding='utf-8'))
    del saved['pooling']
    args.write_text(json.dumps(saved), encoding='utf-8')
    assert any('pooling' in p for p in analyse.run_problems(gc.read_run_results(run_dir)))


def test_run_that_records_no_frame_count_says_what_is_used(tmp_path):
    run_dir = video_run(tmp_path)
    args = run_dir / 'train_output' / 'cli_arguments.json'
    saved = json.loads(args.read_text(encoding='utf-8'))
    del saved['num_frames']
    args.write_text(json.dumps(saved), encoding='utf-8')
    assert any('so 8 are used' in w for w in analyse.run_warnings(gc.read_run_results(run_dir)))


def test_argv_of_a_run_whose_records_agree_is_unchanged(tmp_path):
    run_dir = video_run(tmp_path, model_version='resnet18')
    add_eval_args(run_dir)
    run = gc.read_run_results(run_dir)
    assert gc.checkpoint_arguments(run) == run.cli_arguments


def test_other_modalities_keep_their_eval_record(tmp_path):
    checkpoint = tmp_path / 'train_output' / 'weights.pth'
    checkpoint.parent.mkdir()
    (checkpoint.parent / 'cli_arguments.json').write_text('{"modality": "images", "model_version": "a"}', encoding='utf-8')
    run = gc.RunResults(run_dir=tmp_path, checkpoint_path=checkpoint, cli_arguments={'modality': 'images', 'model_version': 'b'})
    assert gc.checkpoint_arguments(run)['model_version'] == 'b'


@pytest.mark.parametrize('label', ['007', '1', 'NA', 'walk'])
def test_class_name_is_shown_exactly_as_written(tmp_path, label):
    out = tmp_path / 'infer'
    out.mkdir()
    pd.DataFrame({'sample_id': [0], 'predicted_class': [0], 'predicted_label': [label], 'confidence': [0.5]}).to_csv(
        out / 'predictions.csv', index=False)
    run = gc.read_run_results(video_run(tmp_path))
    view = analyse.summarise_prediction(gc.read_inference_results(out), run, Path('a.mp4'))
    assert view.answer == f'Predicted class: {label}'
    assert view.confidence == 'Confidence: 50.0%'


def test_empty_cells_stay_missing_in_numeric_columns(tmp_path):
    (tmp_path / 'predictions.csv').write_text('sample_id,predicted_value,confidence\n0,2.5,\n', encoding='utf-8')
    frame = gc.read_inference_results(tmp_path).predictions
    assert frame['predicted_value'].iloc[0] == 2.5 and pd.isna(frame['confidence'].iloc[0])


def test_empty_label_falls_back_to_the_class_number(tmp_path):
    (tmp_path / 'predictions.csv').write_text('sample_id,predicted_class,predicted_label,confidence\n0,1,,0.5\n', encoding='utf-8')
    run = gc.read_run_results(video_run(tmp_path))
    assert analyse.summarise_prediction(gc.read_inference_results(tmp_path), run, Path('a.mp4')).answer == 'Predicted class: 1'


def test_loading_message_mentions_a_download_only_when_one_will_happen(tmp_path, monkeypatch):
    monkeypatch.delenv('HF_HOME', raising=False)
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path))
    assert '0.6 GB' in analyse.loading_message('owlv2')
    weights = tmp_path / 'models--google--owlv2-base-patch16-ensemble' / 'snapshots' / 'abc'
    weights.mkdir(parents=True)
    (weights / 'model.safetensors').write_bytes(b'x')
    message = analyse.loading_message('owlv2')
    assert 'GB' not in message and 'Loading OWLv2' in message


def test_refresh_reads_the_run_record_again(ui, tmp_path, clip):
    open_page(ui, tmp_path, video=clip, run=True)
    assert 'r3d_18' in ui.dpg.get_value('analyse_run_info')
    args = tmp_path / 'out' / 'deeptune-1' / 'train_output' / 'cli_arguments.json'
    args.write_text(json.dumps({**json.loads(args.read_text(encoding='utf-8')), 'model_version': 'mc3_18'}), encoding='utf-8')
    dispatch(ui, 'analyse_refresh_button')
    assert 'mc3_18' in ui.dpg.get_value('analyse_run_info')
    assert analyse_page._selected_run.cli_arguments['model_version'] == 'mc3_18'


# ---------------------------------------------------------------------------
# V1c Segment: command line, validation, results and the card
# ---------------------------------------------------------------------------

def parse_with_real_segment_cli(argv):
    import segment
    parser = segment.get_parser()
    return segment.resolve_args(parser.parse_args(argv), parser)


def test_segment_argv_is_accepted_by_segment_cli(tmp_path):
    cfg = analyse.SegmentConfig(video=Path('clip one.mp4'), out=tmp_path, points=[(10.5, 20, 1), (3, 4, 0)],
                                box=(1, 2, 30, 40), prompts=['-odd word', 'dog'], prompt_frame=4, detector='owlv2',
                                every_n_frames=2, max_frames=9, save_video=True,
                                options={'min_area_px': 5, 'device': 'cpu'})
    args = parse_with_real_segment_cli(analyse.build_segment_argv(cfg))
    assert args.video == 'clip one.mp4' and args.out == str(tmp_path)
    assert args.point == [[10.5, 20.0, 1.0], [3.0, 4.0, 0.0]] and args.box == [1.0, 2.0, 30.0, 40.0]
    assert args.prompt == ['-odd word', 'dog'] and args.detector == 'owlv2'
    assert (args.prompt_frame, args.every_n_frames, args.max_frames, args.save_video) == (4, 2, 9, True)
    assert (args.min_area_px, args.device) == (5, 'cpu')


def test_segment_argv_leaves_out_what_was_not_set(tmp_path):
    argv = analyse.build_segment_argv(analyse.SegmentConfig(video=Path('v.mp4'), out=tmp_path, points=[(1, 1, 1)],
                                                            save_video=False))
    assert '--detector' not in argv and '--max_frames' not in argv and '--save_video' not in argv
    assert '--box' not in argv and not any(a.startswith('--prompt=') for a in argv)
    with pytest.raises(ValueError, match='something to segment'):
        analyse.build_segment_argv(analyse.SegmentConfig(video=Path('v.mp4'), out=tmp_path))


def test_points_text_round_trips_and_explains_mistakes():
    points, problems = analyse.parse_points('320,180,+; 300.5, 200, -\n10 20 1;  ;5,6,0')
    assert problems == [] and points == [(320.0, 180.0, 1), (300.5, 200.0, 0), (10.0, 20.0, 1), (5.0, 6.0, 0)]
    assert analyse.parse_points(analyse.format_points(points)) == (points, [])
    for bad in ('320,180', '1,2,x', 'a,b,+', '1,2,+,4', 'nan,2,+'):
        assert analyse.parse_points(bad)[1], bad
    assert analyse.parse_points('') == ([], [])


def test_box_text():
    assert analyse.parse_box('') == (None, '')
    assert analyse.parse_box('1, 2, 30, 40') == ((1.0, 2.0, 30.0, 40.0), '')
    assert 'x1,y1,x2,y2' in analyse.parse_box('1,2,3')[1]
    assert 'x1,y1,x2,y2' in analyse.parse_box('a,b,c,d')[1]


@pytest.mark.parametrize('click, shown, video, expected', [
    ((0, 0), (320, 180), (1920, 1080), (0.0, 0.0)),
    ((160, 90), (320, 180), (1920, 1080), (960.0, 540.0)),
    ((319.9, 179.9), (320, 180), (1920, 1080), (1919.0, 1079.0)),  # clipped inside the video
    ((50, 30), (64, 48), (64, 48), (50.0, 30.0)),  # shown at full size
    ((100, 50), (200, 150), (640, 480), (320.0, 160.0)),
    ((320, 10), (320, 180), (1920, 1080), None),  # right of the image
    ((-1, 10), (320, 180), (1920, 1080), None),
    ((10, 10), (0, 0), (1920, 1080), None),
])
def test_display_click_maps_to_video_pixels(click, shown, video, expected):
    assert analyse.display_to_video(*click, *shown, *video) == expected


def test_prompt_frame_snaps_to_a_sampled_frame():
    assert [analyse.snap_prompt_frame(f, 3) for f in (0, 1, 2, 3, 7, -4)] == [0, 0, 0, 3, 6, 0]
    assert analyse.snap_prompt_frame(7, 0) == 7  # a bad step counts as 1


def test_validate_segment_config_reports_each_problem(tmp_path, clip):
    good = analyse.SegmentConfig(video=clip, out=tmp_path, points=[(10, 10, 1)])
    assert analyse.validate_segment_config(good) == []
    cases = [
        (dict(points=[]), 'Mark the object first'),
        (dict(points=[(10, 10, 0)]), 'at least one point ON the object'),
        (dict(points=[(70, 10, 1)]), 'outside the 64x48 video'),
        (dict(box=(10, 10, 5, 20)), 'x2 > x1'),
        (dict(prompt_frame=3, every_n_frames=2), 'multiple of the frames step'),
        (dict(prompt_frame=40), 'past the end of the video (12 frames)'),
        (dict(every_n_frames=0), 'frames step must be 1 or more'),
        (dict(points=[], prompts=['zebra crossing'], detector='dfine'), 'Choose Grounding DINO or OWLv2'),
        (dict(options={'max_objects': 0}), 'must be at least 1'),
        (dict(video=tmp_path / 'gone.mp4'), 'Video not found'),
        (dict(out=None), 'Choose an output folder'),
    ]
    for change, expected in cases:
        cfg = analyse.SegmentConfig(**{**vars(good), **change})
        issues = analyse.validate_segment_config(cfg)
        assert any(expected in issue for issue in issues), (change, issues)
    words_only = analyse.SegmentConfig(video=clip, out=tmp_path, prompts=['dog'])
    assert analyse.validate_segment_config(words_only) == []


def test_long_runs_are_announced_with_advice():
    assert analyse.segment_length_warning(300, 0, 1, None) == ''
    warning = analyse.segment_length_warning(9000, 0, 1, None)
    assert '9000 frames' in warning and 'frames step' in warning and 'Max frames' in warning
    assert analyse.segment_length_warning(9000, 0, 4, None) and not analyse.segment_length_warning(9000, 0, 1, 500)
    assert analyse.frames_to_segment(10, 4, 2, None) == 3 and analyse.frames_to_segment(0, 0, 1, None) == 0


def run_real_segment_cli(tmp_path, clip, *extra):
    """segment.py's own main with the scripted segmenter, so the files are the real ones."""
    import segment
    from spatial.segment import FakeSegmenter
    out = tmp_path / 'seg-out'
    segment.main(['--video', str(clip), '--out', str(out), *extra], segmenter=FakeSegmenter())
    return out


def test_segment_results_are_read_from_what_segment_cli_writes(tmp_path, clip):
    out = run_real_segment_cli(tmp_path, clip, '--box', '5', '5', '25', '25', '--every_n_frames', '2', '--save_video')
    results = analyse.read_segment_results(out, clip)
    assert results.error == '' and len(results.objects) == 1
    obj = results.objects[0]
    assert obj.row == ('object #1', 'your points/box', '6 of 6', '0.0 s', '1.0 s', f'{400 / (64 * 48):.1%}')
    assert results.frames_segmented == 6 and results.every_n_frames == 2 and results.max_count == 1
    assert 'facebook/sam2.1-hiera-small' in results.model and 'Apache-2.0' in results.model
    assert results.overlay is not None and analyse.check_video(results.overlay).ok
    assert results.stats_csv is not None and results.stats_csv.name == 'mask_stats.csv'
    assert any('frames step above 1' in c for c in results.caveats)
    note = analyse.segment_frames_note(results)
    assert 'Segmented 6 frame(s) from frame 0 on, every 2' in note and 'not a count of objects in the scene' in note


@pytest.mark.parametrize('content, expected', [
    (None, 'summary.json is missing'),
    ('not json', 'could not be read'),
    ('{"objects": 3}', 'has no objects'),
    ('{"objects": [{"label": "x"}]}', 'malformed'),
])
def test_bad_segment_summary_is_an_error_not_a_crash(tmp_path, clip, content, expected):
    folder = tmp_path / clip.stem
    folder.mkdir()
    if content is not None:
        (folder / 'summary.json').write_text(content, encoding='utf-8')
    assert expected in analyse.read_segment_results(tmp_path, clip).error


FAKE_SEGMENT = r"""
import sys
sys.path.insert(0, %r)
import segment
from spatial.segment import FakeSegmenter
behaviour = %r
print('fake SAM 2 loading', flush=True)
if behaviour == 'crash':
    print('CUDA out of memory: tried to allocate 2 GB', flush=True)
    sys.exit(3)
if behaviour == 'hang':
    import time
    time.sleep(60)
segment.main(sys.argv[1:], segmenter=FakeSegmenter())
"""


def fake_segment(monkeypatch, tmp_path, behaviour='ok'):
    script = tmp_path / 'fake_segment.py'
    script.write_text(FAKE_SEGMENT % (str(REPO), behaviour), encoding='utf-8')
    monkeypatch.setattr(runner, 'SEGMENT_SCRIPT', script)


def test_start_segment_run_refuses_a_bad_config_before_launching(tmp_path, monkeypatch, clip):
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not launch'))
    with pytest.raises(ValueError, match='Mark the object first'):
        runner.start_segment_run(analyse.SegmentConfig(video=clip, out=tmp_path / 'o'))
    assert not (tmp_path / 'o').exists()


def test_start_segment_run_streams_the_log_and_writes_results(tmp_path, monkeypatch, clip):
    fake_segment(monkeypatch, tmp_path)
    out = tmp_path / 'o'
    done, log = drain(runner.start_segment_run(analyse.SegmentConfig(video=clip, out=out, points=[(10, 10, 1)])))
    assert done == ('success', ''), log
    assert 'Loading facebook/sam2.1-hiera-small' in log and 'fake SAM 2 loading' in log and '[segment] wrote' in log
    assert analyse.read_segment_results(out, clip).objects[0].frames_present == 12


def test_segment_card_is_a_real_action(ui):
    assert 'segment' not in {a.key for a in analyse.RESERVED_ACTIONS}
    assert ui.dpg.get_item_callback('analyse_segment_button') is not None
    assert ui.dpg.get_item_configuration('analyse_segment_stop_button')['enabled'] is False
    ui.on_nav_selected(user_data='analyse')
    page = text_under(ui, 'page_analyse')
    assert 'does not find new objects later' in page and 'click it in the preview' in page


def test_segment_without_a_target_is_refused_without_launching(ui, tmp_path, clip, monkeypatch):
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not launch'))
    open_page(ui, tmp_path, video=clip)
    dispatch(ui, 'analyse_segment_button')
    assert analyse_page._active is None
    assert 'Mark the object first' in ui.dpg.get_value('analyse_segment_message')
    ui.dpg.set_value('analyse_segment_points_input', '10,10')
    dispatch(ui, 'analyse_segment_button')
    assert 'x,y,+' in ui.dpg.get_value('analyse_segment_message')


def test_clicks_on_the_preview_become_points_on_the_shown_frame(ui, tmp_path, clip):
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_segment_every_n_input', 2)
    assert analyse_page.add_point_at_display(16, 12, 32, 24, frame_index=5)  # preview at half size
    assert ui.dpg.get_value('analyse_segment_frame_input') == 4  # snapped to the frames step
    assert ui.dpg.get_value('analyse_segment_points_input') == '32,24,+'
    ui.dpg.set_value('analyse_segment_sign_radio', analyse_page.SIGN_ITEMS[1])
    assert analyse_page.add_point_at_display(2, 2, 32, 24, frame_index=4)
    assert ui.dpg.get_value('analyse_segment_points_input') == '32,24,+; 4,4,-'
    assert not analyse_page.add_point_at_display(40, 2, 32, 24, frame_index=4)  # outside the image
    assert analyse_page.add_point_at_display(2, 2, 32, 24, frame_index=8)  # another frame: its own points only
    assert ui.dpg.get_value('analyse_segment_frame_input') == 8
    assert ui.dpg.get_value('analyse_segment_points_input') == '4,4,-'
    dispatch(ui, 'analyse_segment_clear_points_button')
    assert ui.dpg.get_value('analyse_segment_points_input') == ''


def test_segment_shows_objects_model_and_caveats_and_plays_its_overlay(ui, tmp_path, clip, monkeypatch):
    fake_segment(monkeypatch, tmp_path)
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_segment_box_input', '5,5,25,25')
    ui.dpg.set_value('analyse_segment_every_n_input', 2)
    dispatch(ui, 'analyse_segment_button')
    assert analyse_page._active is not None and analyse_page._active.kind == 'segment'
    assert ui.dpg.get_item_configuration('analyse_track_button')['enabled'] is False
    wait_for_action(ui)
    assert ui.dpg.get_value('analyse_segment_message') == 'Complete.'
    results = text_under(ui, 'analyse_segment_results')
    assert 'object #1' in results and '6 of 6' in results and 'your points/box' in results
    assert 'Produced by SAM 2.1, not your trained model: facebook/sam2.1-hiera-small' in results
    assert 'not a count of objects in the scene' in results and 'drift' in results
    assert 'frames step above 1' in results and 'mask_stats.csv' in results
    assert analyse_page._player.path.name == 'overlay.mp4'
    assert ui.dpg.get_value('analyse_showing_text') == 'Showing: segmentation overlay'
    assert ui.dpg.get_item_label('analyse_show_overlay_button') == 'Show segmentation overlay'
    dispatch(ui, 'analyse_load_button')  # a new video drops the result and its overlay
    assert text_under(ui, 'analyse_segment_results') == '' and analyse_page._overlay is None


def test_segment_failure_says_why(ui, tmp_path, clip, monkeypatch):
    fake_segment(monkeypatch, tmp_path, 'crash')
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_segment_points_input', '10,10,+')
    dispatch(ui, 'analyse_segment_button')
    wait_for_action(ui)
    message = ui.dpg.get_value('analyse_segment_message')
    assert 'GPU ran out of memory' in message and 'Segmentation exited with code 3' in message


def test_segment_stop_cancels(ui, tmp_path, clip, monkeypatch):
    fake_segment(monkeypatch, tmp_path, 'hang')
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_segment_points_input', '10,10,+')
    dispatch(ui, 'analyse_segment_button')
    deadline = time.monotonic() + 30
    while analyse_page._active.handle._process_state.process is None and time.monotonic() < deadline:
        time.sleep(.02)
    assert ui.dpg.get_item_configuration('analyse_segment_stop_button')['enabled'] is True
    dispatch(ui, 'analyse_segment_stop_button')
    wait_for_action(ui)
    assert 'Stopped' in ui.dpg.get_value('analyse_segment_message')
    assert text_under(ui, 'analyse_segment_results') == ''


def test_long_video_warning_appears_before_segmenting(ui, tmp_path, monkeypatch, clip):
    open_page(ui, tmp_path, video=clip)
    assert not ui.dpg.get_item_configuration('analyse_segment_length_warning')['show']
    monkeypatch.setattr(analyse, 'SEGMENT_LONG_FRAMES', 5)
    analyse_page._refresh_segment_notice()
    assert ui.dpg.get_item_configuration('analyse_segment_length_warning')['show']
    assert '12 frames' in ui.dpg.get_value('analyse_segment_length_warning')
    ui.dpg.set_value('analyse_segment_every_n_input', 3)
    analyse_page._refresh_segment_notice()
    assert not ui.dpg.get_item_configuration('analyse_segment_length_warning')['show']


# ---------------------------------------------------------------------------
# Ask (V1d)
# ---------------------------------------------------------------------------

def test_a_reserved_placeholder_is_shown_disabled_without_a_callback(monkeypatch):
    """The rule for placeholders survives Segment and Ask becoming real actions."""
    monkeypatch.setattr(analyse, 'RESERVED_ACTIONS', (analyse.ReservedAction('later', 'Later', 'A future action.'),))
    app.dpg.create_context()
    app.build_ui()
    try:
        assert app.dpg.get_item_label('analyse_later_button') == 'Later (coming later)'
        assert app.dpg.get_item_configuration('analyse_later_button')['enabled'] is False
        assert app.dpg.get_item_callback('analyse_later_button') is None
    finally:
        analyse_page.shutdown()
        app.stop_video_playback(timeout=2)
        app.dpg.destroy_context()


def parse_with_real_ask_cli(argv):
    import ask
    parser = ask.get_parser()
    return ask.resolve_args(parser.parse_args(argv), parser)


def test_ask_argv_is_accepted_by_ask_cli(tmp_path):
    cfg = analyse.AskConfig(video=tmp_path / 'v.mp4', out=tmp_path / 'o', question='  -why is it  red? ', num_frames=8,
                            start_s=1.5, end_s=4, model='Qwen3.5-0.8B',
                            options={'frame_tokens': 128, 'allow_large_on_cpu': True, 'fallback_model': 'none'})
    args = parse_with_real_ask_cli(analyse.build_ask_argv(cfg))
    assert args.question == '-why is it red?' and args.num_frames == 8
    assert (args.start_s, args.end_s, args.model) == (1.5, 4.0, 'Qwen3.5-0.8B')
    assert args.frame_tokens == 128 and args.allow_large_on_cpu is True and args.fallback_model == 'none'


def test_ask_argv_leaves_out_what_was_not_set(tmp_path):
    argv = analyse.build_ask_argv(analyse.AskConfig(video=tmp_path / 'v.mp4', out=tmp_path / 'o', question='What?'))
    assert not {'--start_s', '--end_s', '--model', '--frame_tokens', '--device'} & set(argv)
    args = parse_with_real_ask_cli(argv)
    assert args.model is None and args.num_frames == 16 and args.max_gpu_gb == 5.5
    with pytest.raises(ValueError, match='question'):
        analyse.build_ask_argv(analyse.AskConfig(video=tmp_path / 'v.mp4', out=tmp_path / 'o', question='  '))


def test_validate_ask_config_reports_each_problem(tmp_path, clip):
    def issues(**kw):
        base = dict(video=clip, out=tmp_path / 'o', question='What colour?')
        return '\n'.join(analyse.validate_ask_config(analyse.AskConfig(**{**base, **kw})))
    assert issues() == ''
    assert 'Type a question' in issues(question=' ')
    assert 'even number from 2 to 64' in issues(num_frames=7)
    assert 'even number from 2 to 64' in issues(num_frames=66)
    assert 'must end after it starts' in issues(start_s=1.0, end_s=0.5)
    assert 'The window from 5 s holds no frame of this video (1.2 s long).' in issues(start_s=5.0)
    assert 'not found' in issues(video=tmp_path / 'gone.mp4')
    assert 'Choose an output folder' in issues(out=None)
    assert 'too slow and large for the CPU' in issues(model='Qwen3.5-2B', options={'device': 'cpu'})
    assert issues(model='Qwen3.5-2B', options={'device': 'cpu', 'allow_large_on_cpu': True}) == ''
    assert 'Detail per frame pair must be at least 16' in issues(options={'frame_tokens': 4})


def test_density_note_says_how_many_frames_the_model_will_see(tmp_path, clip):
    cfg = analyse.AskConfig(video=clip, question='q')
    assert analyse.ask_density_note(cfg) == ('The model will see 12 frames (6 pairs, 1 frame pair per 0.2 s) from '
                                             '0.0 s to 1.2 s.')
    cfg.num_frames, cfg.start_s = 4, 0.4
    assert 'will see 4 frames (2 pairs' in analyse.ask_density_note(cfg) and 'from 0.4 s' in analyse.ask_density_note(cfg)


def test_how_many_questions_point_to_track():
    assert 'Find, track and count' in analyse.ask_question_hint('How many cars pass?')
    assert analyse.ask_question_hint('What is the man holding?') == ''


def run_real_ask_cli(tmp_path, clip, *extra, **fake):
    """ask.py's own main with a scripted answerer, so the files are the real ones."""
    import ask
    from spatial.ask import FakeAnswerer
    out = tmp_path / 'ask-out'
    ask.main(['--video', str(clip), '--question', 'What colour is it?', '--out', str(out), '--device', 'cpu', *extra],
             answerer_factory=lambda model: FakeAnswerer(model, 'cpu', **fake))
    return out


def test_ask_results_are_read_from_what_ask_cli_writes(tmp_path, clip):
    results = analyse.read_ask_results(run_real_ask_cli(tmp_path, clip, '--num_frames', '8'), clip)
    assert results.error == '' and results.final_answer and results.answer == 'A red square.'
    assert results.label == 'model output, not a measured result' and results.question == 'What colour is it?'
    assert 'Qwen3.5-0.8B' in results.model and results.licence == 'Apache-2.0' and not results.fallback_used
    assert len(results.frames) == 8 and all(f.path.is_file() for f in results.frames)
    assert results.contact_sheet is not None and results.window_s == (0.0, 1.2)
    assert results.density == '1 frame pair per 0.3 s'
    line = analyse.ask_model_line(results)
    assert 'Qwen3.5-0.8B, Apache-2.0' in line and 'not your trained model' in line
    note = analyse.ask_frames_note(results)
    assert note.startswith('The 8 frames the model saw from 0.0 s to 1.2 s (1 frame pair per 0.3 s)')


def test_an_answer_cut_off_is_read_as_not_final(tmp_path, clip):
    results = analyse.read_ask_results(run_real_ask_cli(tmp_path, clip, reply='It is', ended_on_eos=False), clip)
    assert results.error == '' and not results.final_answer and results.answer.startswith('No final answer')


@pytest.mark.parametrize('content, expected', [
    (None, 'answer.json is missing'),
    ('not json', 'could not be read'),
    ('{"answer": "x"}', 'not an ask.py answer'),
    ('{"kind": "model_output", "answer": "", "error": "No model could answer."}', 'No answer: No model could answer.'),
    ('{"kind": "model_output", "answer": "x", "frames": [{"file": "f.jpg"}]}', 'malformed'),
])
def test_bad_answer_file_is_an_error_not_a_crash(tmp_path, clip, content, expected):
    folder = tmp_path / clip.stem
    folder.mkdir()
    if content is not None:
        (folder / 'answer.json').write_text(content, encoding='utf-8')
    assert expected in analyse.read_ask_results(tmp_path, clip).error


def test_ask_button_and_model_note_disclose_downloads(tmp_path, monkeypatch):
    from spatial import ask as sask
    monkeypatch.setattr(sask, 'LOCAL_MODELS_DIR', tmp_path / 'models')
    monkeypatch.setattr(analyse, 'detector_is_cached', lambda model_id: False)
    assert analyse.ask_button_label('auto') == 'Download up to 6.4 GB, then ask'
    assert analyse.ask_button_label('Qwen3.5-0.8B') == 'Download up to 1.8 GB, then ask'
    assert 'downloads about 4.6 GB on first use' in analyse.ask_model_note('auto')
    assert 'Qwen3.5-0.8B answers if Qwen3.5-2B does not fit' in analyse.ask_model_note('auto')
    folder = tmp_path / 'models' / 'Qwen3.5-2B'
    folder.mkdir(parents=True)
    (folder / 'config.json').write_text('{}', encoding='utf-8')
    (folder / 'model.safetensors').write_bytes(b'0')
    assert analyse.ask_button_label('Qwen3.5-2B') == 'Download up to 1.8 GB, then ask'  # only the fallback is missing
    assert f'Qwen3.5-2B: local folder {folder}' in analyse.ask_model_note('Qwen3.5-2B')
    monkeypatch.setattr(analyse, 'detector_is_cached', lambda model_id: True)
    assert analyse.ask_button_label('auto') == 'Ask'
    assert 'download' not in analyse.ask_loading_message('auto')


FAKE_ASK = r"""
import sys
sys.path.insert(0, %r)
import ask
from spatial.ask import FakeAnswerer
behaviour = %r
print('fake Qwen loading', flush=True)
if behaviour == 'hang':
    import time
    time.sleep(60)
argv = sys.argv[1:]
if '--device' not in argv:
    argv += ['--device', 'cpu']
kw = {'cut': {'reply': 'The person is', 'ended_on_eos': False}, 'nofit': {'oom': True}}.get(behaviour, {})
record = ask.main(argv, answerer_factory=lambda model: FakeAnswerer(model, 'cpu', **kw))
sys.exit(1 if record['error'] else 0)  # as ask.cli
"""


def fake_ask(monkeypatch, tmp_path, behaviour='ok'):
    script = tmp_path / 'fake_ask.py'
    script.write_text(FAKE_ASK % (str(REPO), behaviour), encoding='utf-8')
    monkeypatch.setattr(runner, 'ASK_SCRIPT', script)


def test_start_ask_run_refuses_a_bad_config_before_launching(tmp_path, monkeypatch, clip):
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not launch'))
    with pytest.raises(ValueError, match='Type a question'):
        runner.start_ask_run(analyse.AskConfig(video=clip, out=tmp_path / 'o'))
    assert not (tmp_path / 'o').exists()


def test_start_ask_run_streams_the_log_and_writes_the_answer(tmp_path, monkeypatch, clip):
    fake_ask(monkeypatch, tmp_path)
    out = tmp_path / 'o'
    done, log = drain(runner.start_ask_run(analyse.AskConfig(video=clip, out=out, question='What colour?')))
    assert done == ('success', ''), log
    assert 'loading Qwen3.5 and asking' in log and 'fake Qwen loading' in log and '[ask] wrote' in log
    assert analyse.read_ask_results(out, clip).answer == 'A red square.'


def test_ask_card_is_a_real_action_and_says_its_answer_is_model_output(ui):
    assert ui.dpg.get_item_callback('analyse_ask_button') is not None
    assert ui.dpg.get_item_configuration('analyse_ask_stop_button')['enabled'] is False
    ui.on_nav_selected(user_data='analyse')
    page = text_under(ui, 'page_analyse')
    assert 'model output, not a measured result' in page and 'frames the model saw' in page


def test_ask_without_a_question_is_refused_without_launching(ui, tmp_path, clip, monkeypatch):
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not launch'))
    open_page(ui, tmp_path, video=clip)
    dispatch(ui, 'analyse_ask_button')
    assert analyse_page._active is None
    assert 'Type a question' in ui.dpg.get_value('analyse_ask_message')
    ui.dpg.set_value('analyse_ask_question_input', 'What?')
    ui.dpg.set_value('analyse_ask_frames_input', 7)
    dispatch(ui, 'analyse_ask_button')
    assert analyse_page._active is None and 'even number' in ui.dpg.get_value('analyse_ask_message')


def test_ask_card_shows_frames_density_and_the_how_many_pointer_before_running(ui, tmp_path, clip):
    open_page(ui, tmp_path, video=clip)
    assert ui.dpg.get_item_configuration('analyse_ask_density_text')['show']
    assert 'will see 12 frames' in ui.dpg.get_value('analyse_ask_density_text')
    ui.dpg.set_value('analyse_ask_frames_input', 4)
    analyse_page._refresh_ask_notice()
    assert 'will see 4 frames (2 pairs, 1 frame pair per 0.6 s)' in ui.dpg.get_value('analyse_ask_density_text')
    assert not ui.dpg.get_item_configuration('analyse_ask_how_many_hint')['show']
    ui.dpg.set_value('analyse_ask_question_input', 'How many cups are on the table?')
    dispatch(ui, 'analyse_ask_question_input')
    assert ui.dpg.get_item_configuration('analyse_ask_how_many_hint')['show']
    assert 'Find, track and count' in ui.dpg.get_value('analyse_ask_how_many_hint')


def test_ask_shows_the_labelled_answer_its_model_and_the_frames_it_saw(ui, tmp_path, clip, monkeypatch):
    fake_ask(monkeypatch, tmp_path)
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_ask_question_input', 'How many squares are there?')
    ui.dpg.set_value('analyse_ask_frames_input', 8)
    dispatch(ui, 'analyse_ask_button')
    assert analyse_page._active is not None and analyse_page._active.kind == 'ask'
    assert ui.dpg.get_item_configuration('analyse_segment_button')['enabled'] is False
    wait_for_action(ui)
    assert ui.dpg.get_value('analyse_ask_message') == 'Complete.'
    results = text_under(ui, 'analyse_ask_results')
    assert 'Answer (model output, not a measured result):' in results and 'A red square.' in results
    assert 'Qwen3.5-0.8B, Apache-2.0, a vision-language model, not your trained model' in results
    assert 'The 8 frames the model saw from 0.0 s to 1.2 s (1 frame pair per 0.3 s)' in results
    assert 'Find, track and count' in results  # the how-many pointer travels with the answer too
    assert ui.dpg.does_item_exist('analyse_ask_sheet_image') and ui.dpg.does_item_exist(analyse_page.SHEET_TEXTURE)
    dispatch(ui, 'analyse_load_button')  # a new video drops the answer and its frames
    assert text_under(ui, 'analyse_ask_results') == '' and not ui.dpg.does_item_exist(analyse_page.SHEET_TEXTURE)


def test_ask_without_a_final_answer_says_so(ui, tmp_path, clip, monkeypatch):
    fake_ask(monkeypatch, tmp_path, 'cut')
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_ask_question_input', 'What happens?')
    dispatch(ui, 'analyse_ask_button')
    wait_for_action(ui)
    assert 'no final answer' in ui.dpg.get_value('analyse_ask_message')
    assert ui.dpg.get_value('analyse_ask_answer_text').startswith('No final answer')


def test_ask_when_no_model_fits_says_why(ui, tmp_path, clip, monkeypatch):
    fake_ask(monkeypatch, tmp_path, 'nofit')
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_ask_question_input', 'What happens?')
    dispatch(ui, 'analyse_ask_button')
    wait_for_action(ui)
    message = ui.dpg.get_value('analyse_ask_message')
    assert 'GPU ran out of memory' in message and 'Ask exited with code 1' in message
    assert 'No model could answer' in message
    assert text_under(ui, 'analyse_ask_results') == ''


def test_ask_stop_cancels(ui, tmp_path, clip, monkeypatch):
    fake_ask(monkeypatch, tmp_path, 'hang')
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_ask_question_input', 'What happens?')
    dispatch(ui, 'analyse_ask_button')
    deadline = time.monotonic() + 30
    while analyse_page._active.handle._process_state.process is None and time.monotonic() < deadline:
        time.sleep(.02)
    assert ui.dpg.get_item_configuration('analyse_ask_stop_button')['enabled'] is True
    dispatch(ui, 'analyse_ask_stop_button')
    wait_for_action(ui)
    assert 'Stopped' in ui.dpg.get_value('analyse_ask_message')
    assert text_under(ui, 'analyse_ask_results') == ''


def test_frozen_ask_worker_entry_runs_the_ask_cli_without_the_gui():
    code = ("import runpy, sys\n"
            "sys.argv = ['app.py', '--ask-worker', '--help']\n"
            "try:\n"
            "    runpy.run_path(r'desktop/app.py', run_name='__main__')\n"
            "except SystemExit as exc:\n"
            "    assert exc.code == 0, exc.code\n"
            "assert 'dearpygui' not in sys.modules and 'torch' not in sys.modules\n")
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert '--question' in result.stdout and 'not a measured result' in result.stdout


# ---------------------------------------------------------------------------
# V-068 review fixes
# ---------------------------------------------------------------------------

def test_the_prompt_frame_is_not_taken_from_an_overlay(ui, tmp_path, clip):
    """Overlay frame k is video frame prompt_frame + k * step, so points and the prompt frame are refused there."""
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_segment_frame_input', 6)
    analyse_page._showing_overlay = True
    dispatch(ui, 'analyse_segment_use_frame_button')
    assert ui.dpg.get_value('analyse_segment_frame_input') == 6
    assert 'Show my video' in ui.dpg.get_value('analyse_segment_message')
    assert analyse_page._overlay_is_shown()
    analyse_page._showing_overlay = False
    analyse_page._message(analyse_page.SEGMENT, '', analyse_page._colors().muted)
    dispatch(ui, 'analyse_segment_use_frame_button')
    assert ui.dpg.get_value('analyse_segment_frame_input') == analyse_page._player.state.frame_index
    assert 'Show my video' not in ui.dpg.get_value('analyse_segment_message')


def test_segment_says_sam_did_not_run_when_the_words_found_nothing(ui, tmp_path, clip):
    import segment
    from spatial.detect import FakeDetector
    out = tmp_path / 'seg-out'
    segment.main(['--video', str(clip), '--out', str(out), '--prompt', 'unicorn', '--detector', 'owlv2'],
                 detector=FakeDetector({}))
    results = analyse.read_segment_results(out, clip)
    assert results.error == '' and results.sam_ran is False and results.model == 'not run (no objects found)'
    ui.on_nav_selected(user_data='analyse')
    analyse_page._render_segmentation(results)
    text = text_under(ui, 'analyse_segment_results')
    assert 'SAM 2.1 was not run: no objects were found to segment' in text
    assert 'Produced by SAM 2.1' not in text and 'found nothing for unicorn' in text



# ---------------------------------------------------------------------------
# F3: "Also show where and when the model looked"
# ---------------------------------------------------------------------------

FAKE_EXPLAIN = FAKE_INFER.replace("print('Inference complete.', flush=True)", r"""
import json
import cv2
import numpy as np
(out / 'argv.json').write_text(json.dumps(args))
if '--explain' in args:
    folder = out / 'explanations' / '001_clip'
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / 'saliency_sheet.png'), np.full((40, 120, 3), 200, np.uint8))
    cv2.imwrite(str(folder / 'temporal_importance.png'), np.full((30, 90, 3), 100, np.uint8))
    writer = cv2.VideoWriter(str(folder / 'overlay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 4, (32, 32))
    for _ in range(4):
        writer.write(np.zeros((32, 32, 3), np.uint8))
    writer.release()
    (folder / 'explanation.json').write_text(json.dumps({
        'kind': 'model_output', 'explained_class': 'run', 'explained_index': 1, 'probability': 0.75,
        'method': 'gradcam_3d', 'layer': 'layer4', 'notes': [], 'frames': 8,
        'temporal_occlusion': {'window_frames': 1, 'drop_per_frame': [0.0] * 8, 'most_important_frame': 3},
        'sanity_check': {'rank_correlation': 0.12, 'passed': True, 'threshold': 0.5},
        'files': {'saliency_sheet': 'saliency_sheet.png', 'frames_sheet': 'frames_sheet.png', 'overlay': 'overlay.mp4',
                  'temporal_importance': 'temporal_importance.png'}}))
print('Inference complete.', flush=True)""")


def fake_explain(monkeypatch, tmp_path):
    script = tmp_path / 'fake_explain_infer.py'
    script.write_text(FAKE_EXPLAIN, encoding='utf-8')
    monkeypatch.setattr(runner, 'INFER_SCRIPT', script)


def _explanation(tmp_path, record=None, files=('saliency_sheet.png', 'temporal_importance.png', 'overlay.mp4')):
    folder = tmp_path / 'explanations' / '001_v'
    folder.mkdir(parents=True)
    for name in files:
        (folder / name).write_bytes(b'x')
    base = {'explained_class': 'walk', 'probability': 0.9, 'method': 'gradient_x_input', 'frames': 16, 'notes': ['n1'],
            'temporal_occlusion': {'most_important_frame': 7},
            'files': {'saliency_sheet': 'saliency_sheet.png', 'overlay': 'overlay.mp4',
                      'temporal_importance': 'temporal_importance.png'}}
    text = '{' if record == 'bad' else json.dumps({**base, **(record or {})})
    (folder / 'explanation.json').write_text(text, encoding='utf-8')
    return folder


def test_read_explanation_states_class_method_frame_and_sanity(tmp_path):
    assert analyse.read_explanation(tmp_path) is None  # nothing was explained
    folder = _explanation(tmp_path, {'sanity_check': {'passed': True, 'rank_correlation': 0.1}})
    view = analyse.read_explanation(tmp_path)
    text = ' '.join(view.lines)
    assert 'walk (the predicted class; 90%' in text and 'gradient x input' in text and 'frame 7' in text
    assert 'of the 16 frames' in text
    assert 'n1' in text and 'Sanity check passed' in text and 'not that it is right' in text and not view.warnings
    assert (view.sheet, view.curve, view.overlay) == (folder / 'saliency_sheet.png', folder / 'temporal_importance.png',
                                                      folder / 'overlay.mp4')


def test_a_failed_sanity_check_is_a_warning_and_missing_or_empty_files_are_not_offered(tmp_path):
    folder = _explanation(tmp_path, {'sanity_check': {'passed': False, 'rank_correlation': 0.8}},
                          files=('saliency_sheet.png',))
    (folder / 'overlay.mp4').write_bytes(b'')
    view = analyse.read_explanation(tmp_path)
    assert any('FAILED' in w and '0.8' in w for w in view.warnings)
    assert view.sheet is not None and view.curve is None and view.overlay is None


@pytest.mark.parametrize('record', ['bad', {'temporal_occlusion': {}}])
def test_an_unreadable_explanation_is_a_warning_not_a_crash(tmp_path, record):
    _explanation(tmp_path, record)
    view = analyse.read_explanation(tmp_path)
    assert view.warnings and 'could not be read' in view.warnings[0] and not view.lines


def test_predict_without_the_box_sends_no_explain_flags(ui, tmp_path, clip, monkeypatch):
    fake_explain(monkeypatch, tmp_path)
    open_page(ui, tmp_path, video=clip, run=True)
    dispatch(ui, 'analyse_predict_button')
    wait_for_action(ui)
    out = next((tmp_path / 'out' / 'deeptune-1' / 'desktop-inference').iterdir())
    assert not any(a.startswith('--explain') for a in json.loads((out / 'argv.json').read_text()))
    assert 'Where and when' not in text_under(ui, 'analyse_predict_results')


def test_explain_box_shows_heatmaps_curve_and_plays_the_heatmap_video(ui, tmp_path, clip, monkeypatch):
    fake_explain(monkeypatch, tmp_path)
    open_page(ui, tmp_path, video=clip, run=True)
    ui.dpg.set_value('analyse_explain_checkbox', True)
    dispatch(ui, 'analyse_predict_button')
    wait_for_action(ui)
    out = next((tmp_path / 'out' / 'deeptune-1' / 'desktop-inference').iterdir())
    argv = json.loads((out / 'argv.json').read_text())
    assert {'--explain', '--explain_sanity'} <= set(argv) and argv[argv.index('--explain_max') + 1] == '1'
    import infer  # the same argv is accepted by the real CLI's parser
    parsed = infer.build_parser().parse_args(argv)
    assert parsed.explain and parsed.explain_sanity and parsed.explain_max == 1
    results = text_under(ui, 'analyse_predict_results')
    assert 'Predicted class: run' in results and 'Where and when the model looked' in results
    assert 'Grad-CAM on the last 3D convolution' in results and 'frame 3' in results and 'Sanity check passed' in results
    for tag in ('analyse_explain_sheet_image', 'analyse_explain_curve_image', *analyse_page.EXPLAIN_TEXTURES):
        assert ui.dpg.does_item_exist(tag), tag
    dispatch(ui, 'analyse_explain_play_button')
    assert analyse_page._overlay_kind == 'heatmap' and analyse_page._showing_overlay
    assert analyse_page._overlay.name == 'overlay.mp4'
    assert 'heatmap overlay' in ui.dpg.get_value('analyse_showing_text')
    # A new prediction drops the old heatmaps, its pictures and the heatmap video.
    ui.dpg.set_value('analyse_explain_checkbox', False)
    dispatch(ui, 'analyse_predict_button')
    wait_for_action(ui)
    assert analyse_page._overlay is None and not analyse_page._showing_overlay
    assert not any(ui.dpg.does_item_exist(t) for t in analyse_page.EXPLAIN_TEXTURES)
    assert 'Where and when' not in text_under(ui, 'analyse_predict_results')


def test_explain_box_on_a_regression_run_is_refused_before_launching(ui, tmp_path, clip, monkeypatch):
    monkeypatch.setattr(analyse_page, 'start_infer_run', lambda cfg: pytest.fail('must not launch'))
    video_run(tmp_path, mode='reg')
    open_page(ui, tmp_path, video=clip)
    ui.dpg.set_value('analyse_explain_checkbox', True)
    dispatch(ui, 'analyse_predict_button')
    assert 'for classification runs' in ui.dpg.get_value('analyse_predict_message')



# ---------------------------------------------------------------------------
# E1: Chapters
# ---------------------------------------------------------------------------

def test_chapters_card_runs_chapters_py_lists_the_chapters_and_go_jumps_the_player(ui, tmp_path):
    from tests.test_chapters import write_scenes
    video = write_scenes(tmp_path / 'scenes.mp4', [30, 30, 30])
    open_page(ui, tmp_path, video=video)
    dispatch(ui, 'analyse_chapters_button')
    assert ui.dpg.get_item_configuration('analyse_predict_button')['enabled'] is False
    wait_for_action(ui)
    assert 'Complete' in ui.dpg.get_value('analyse_chapters_message'), ui.dpg.get_value('analyse_log_box')[-800:]
    results = text_under(ui, 'analyse_chapters_results')
    assert '3 chapter(s)' in results and '2.  0:03 - 0:06' in results and 'no model' in results
    assert ui.dpg.does_item_exist('analyse_chapters_sheet_image')
    assert analyse_page._chapters is not None and analyse_page._chapters.out.parent.name == 'analyse-video'
    dispatch(ui, 'analyse_chapter_go_3')
    assert analyse_page._player is not None and not analyse_page._showing_overlay
    assert analyse_page._player.path == video
    # another video drops the chapters
    other = write_scenes(tmp_path / 'other.mp4', [20])
    ui.dpg.set_value(analyse_page.VIDEO_INPUT, str(other))
    dispatch(ui, 'analyse_load_button')
    assert not text_under(ui, 'analyse_chapters_results') and analyse_page._chapters is None


@pytest.mark.parametrize('values, message', [
    ({'threshold': 1.5}, 'at most 1'),
    ({'sample_fps': 0.0}, 'above 0'),
    ({'timeline': 'C:/nowhere-at-all'}, 'timeline run wrote'),
])
def test_chapters_settings_mistakes_are_refused_before_launching(ui, tmp_path, clip, monkeypatch, values, message):
    from desktop import cli_options as co
    from desktop import option_widgets as ow
    monkeypatch.setattr(analyse_page, 'start_chapters_run', lambda cfg: pytest.fail('must not launch'))
    open_page(ui, tmp_path, video=clip)
    ow.apply(co.CHAPTER_OPTIONS, analyse_page.CHAPTER_PREFIX, values)
    dispatch(ui, 'analyse_chapters_button')
    assert message in ui.dpg.get_value('analyse_chapters_message')


def test_chapters_without_a_video_asks_for_one(ui, tmp_path, monkeypatch):
    monkeypatch.setattr(analyse_page, 'start_chapters_run', lambda cfg: pytest.fail('must not launch'))
    open_page(ui, tmp_path)
    dispatch(ui, 'analyse_chapters_button')
    assert 'Choose a video' in ui.dpg.get_value('analyse_chapters_message')


def test_chapter_argv_is_accepted_by_chapters_py(tmp_path, clip):
    import chapters
    cfg = analyse.ChapterConfig(clip, tmp_path / 'o', {'threshold': 0.4, 'min_chapter_sec': 1.0})
    assert analyse.validate_chapter_config(cfg) == []
    parsed = chapters.get_parser().parse_args(analyse.build_chapter_argv(cfg))
    assert parsed.threshold == 0.4 and parsed.min_chapter_sec == 1.0 and parsed.sample_fps == 2.0


@pytest.mark.parametrize('content', ['{', '{"chapters": [{"chapter": 1}]}', '[]'])
def test_an_unusable_chapters_result_is_an_error_not_a_crash(tmp_path, content):
    (tmp_path / 'chapters.json').write_text(content, encoding='utf-8')
    results = analyse.read_chapter_results(tmp_path)
    assert results.error and not results.chapters


def test_chapter_lines_show_times_and_labels():
    line = analyse.chapter_line({'chapter': 2, 'start_sec': 65.0, 'end_sec': 3725.0, 'duration_sec': 3660.0,
                                 'label': 'cook', 'label_share': 0.8})
    assert line == '2.  1:05 - 1:02:05  (3660.0 s)  cook (80% of it)'


def test_read_explanation_words_no_standout_inconclusive_and_disagreement_honestly(tmp_path):
    _explanation(tmp_path, {'temporal_occlusion': {'most_important_frame': None}, 'agrees_with_single_clip': False,
                            'single_clip_class': 'run',
                            'sanity_check': {'status': 'inconclusive', 'reason': 'every random-weight heatmap was blank'}})
    view = analyse.read_explanation(tmp_path)
    text, warnings = ' '.join(view.lines), ' '.join(view.warnings)
    assert 'No single frame of the 16 stands out' in text and 'frame None' not in text
    assert 'top class is run' in warnings and 'explains the prediction' in warnings
    assert 'inconclusive' in warnings and 'passed' not in text



def test_chapter_results_say_when_the_timeline_gave_no_labels_or_matched_by_name_and_name_near_misses(tmp_path):
    import json as _json
    base = {'chapters': [{'chapter': 1, 'start_sec': 0.0, 'end_sec': 5.0, 'duration_sec': 5.0}], 'duration_sec': 5.0,
            'cuts_kept': 0, 'cuts_found': 0, 'threshold': 0.3, 'threshold_auto': True}
    (tmp_path / 'chapters.json').write_text(_json.dumps({**base, 'timeline': 'runs/tl', 'labels_kind': None,
                                                         'near_misses': 3}), encoding='utf-8')
    text = ' '.join(analyse.read_chapter_results(tmp_path).lines)
    assert 'no segments of this video' in text and '3 change(s) came close' in text
    (tmp_path / 'chapters.json').write_text(_json.dumps({**base, 'timeline': 'runs/tl', 'labels_kind': 'model_output',
                                                         'timeline_match': 'file name'}), encoding='utf-8')
    assert 'matched by file name' in ' '.join(analyse.read_chapter_results(tmp_path).lines)


@pytest.mark.parametrize('values, message', [({'min_chapter_sec': float('nan')}, 'Shortest chapter'),
                                             ({'sample_fps': float('nan')}, 'per second')])
def test_chapter_settings_refuse_nan(tmp_path, clip, values, message):
    issues = analyse.validate_chapter_config(analyse.ChapterConfig(clip, tmp_path / 'o', values))
    assert any(message in i for i in issues), issues


def test_chapter_settings_left_blank_use_the_defaults(tmp_path, clip):
    cfg = analyse.ChapterConfig(clip, tmp_path / 'o', {'sample_fps': None, 'min_chapter_sec': None})
    assert analyse.validate_chapter_config(cfg) == []
