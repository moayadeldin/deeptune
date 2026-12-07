"""F4: batch export of events (analysis/event_export.py, export_events.py). Events from a timeline run, a search and
a label project become one table and summaries; clips hold exactly the event's frames."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import event_export as ee
from analysis import labelling as lb
from tests.test_labelling import write_timeline
from tests.test_video_search import COLOURS, ColourEmbedder, write_video

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def clips(tmp_path):
    d = tmp_path / 'clips'
    d.mkdir()
    return [write_video(d / f'{name}.mp4', [('red', 3), ('blue', 3)]) for name in ('kitchen', 'garden', 'street')]


def frames_of(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def colour_of(frame):
    mean = frame.reshape(-1, 3).mean(0)
    return min(COLOURS, key=lambda c: np.abs(np.array(COLOURS[c]) - mean).sum())


def test_the_source_kind_is_recognised_and_anything_else_is_refused(tmp_path, clips):
    assert ee.detect_source(write_timeline(tmp_path / 'tl', clips)) == 'timeline'
    p = lb.LabelProject(path=tmp_path / 'p.json')
    p.save()
    assert ee.detect_source(tmp_path / 'p.json') == 'labels'
    with pytest.raises(ValueError, match='not a timeline run'):
        ee.detect_source(tmp_path)
    (tmp_path / 'other.json').write_text('{"a": 1}', encoding='utf-8')
    with pytest.raises(ValueError):
        ee.detect_source(tmp_path / 'other.json')


def test_timeline_events_are_filtered_numbered_and_summarised(tmp_path, clips):
    run = write_timeline(tmp_path / 'tl', clips)
    record = ee.export_events(run, tmp_path / 'out', skip_labels=['Background'], min_score=0.5, log=lambda m: None)
    assert record['kind'] == 'model_output' and record['events'] == 2  # kitchen cook 0.9, gone cook 0.9
    events = pd.read_csv(tmp_path / 'out' / 'events.csv')
    assert list(events.columns) == list(ee.EVENT_COLUMNS) and list(events['event']) == [1, 2]
    assert set(events['label']) == {'cook'}
    by_label = pd.read_csv(tmp_path / 'out' / 'summary_by_label.csv')
    assert by_label.to_dict('records')[0] == {'label': 'cook', 'events': 2, 'total_sec': 3.0, 'mean_sec': 1.5,
                                              'videos': 2, 'mean_score': 0.9}


def test_summary_by_video_gives_seconds_and_shares_of_known_lengths(tmp_path, clips):
    p = lb.LabelProject(path=tmp_path / 'p.json')
    p.add_videos(clips, duration_of=lb.video_duration)
    p.add_segment(clips[0], 0, 3, 'red')
    p.add_segment(clips[0], 3, 6, 'blue')
    p.add_segment(clips[1], 0, 1.5, 'red')
    p.add_segment(clips[2], 0, 1, 'red', status=lb.PROPOSED)  # not confirmed: not exported
    p.save()
    record = ee.export_events(p.path, tmp_path / 'out', log=lambda m: None)
    assert record['kind'] == 'labels' and record['events'] == 3
    by_video = pd.read_csv(tmp_path / 'out' / 'summary_by_video.csv').set_index('video_id')
    assert by_video.loc['kitchen', 'sec_red'] == 3.0 and by_video.loc['kitchen', 'share_blue'] == pytest.approx(0.5, abs=0.02)
    assert by_video.loc['garden', 'share_red'] == pytest.approx(0.25, abs=0.02)
    # street has only a proposal: it is a row (so averages are over every video) marked as not labelled yet
    assert by_video.loc['street', 'events'] == 0 and by_video.loc['street', 'sec_red'] == 0
    assert list(by_video['labelled']) == [True, True, False] or dict(by_video['labelled']) == {
        'kitchen': True, 'garden': True, 'street': False}


def test_a_clip_holds_exactly_the_events_frames(tmp_path, clips):
    out = tmp_path / 'c.mp4'
    info = ee.cut_clip(clips[0], 2.5, 3.5, out)  # 10 fps: frames 25..34, red until 30 then blue
    assert info == {'frames': 10, 'clip_start_sec': 2.5, 'clip_end_sec': 3.5}
    colours = [colour_of(f) for f in frames_of(out)]
    assert colours == ['red'] * 5 + ['blue'] * 5
    padded = ee.cut_clip(clips[0], 0.0, 1.0, tmp_path / 'p.mp4', pad_sec=1.0)  # clipped at 0
    assert padded['clip_start_sec'] == 0.0 and padded['frames'] == 20
    end = ee.cut_clip(clips[0], 5.5, 9.0, tmp_path / 'e.mp4')  # clipped at the last frame
    assert end['frames'] == 5
    small = ee.cut_clip(clips[0], 0, 1, tmp_path / 's.mp4', max_side=16)
    assert frames_of(tmp_path / 's.mp4')[0].shape[:2] == (16, 16) and small['frames'] == 10
    with pytest.raises(ValueError, match='nothing to cut'):
        ee.cut_clip(clips[0], 3.0, 3.0, tmp_path / 'z.mp4')


def test_clips_are_written_per_label_and_failures_are_recorded(tmp_path, clips):
    run = write_timeline(tmp_path / 'tl', clips)
    record = ee.export_events(run, tmp_path / 'out', clips=True, log=lambda m: None)
    assert record['clips']['made'] == 3 and len(record['clips']['failed']) == 1  # gone.mp4 does not exist
    assert 'video not found' in record['clips']['failed'][0]['error']
    events = pd.read_csv(tmp_path / 'out' / 'events.csv', keep_default_na=False)
    made = events[events['clip'] != '']
    assert len(made) == 3 and all((tmp_path / 'out' / c).is_file() for c in made['clip'])
    assert all(c.startswith(f'clips/{ee.safe_name(l)}/') for c, l in zip(made['clip'], made['label']))
    record = ee.export_events(run, tmp_path / 'out2', clips=True, max_clips=1, log=lambda m: None)
    assert record['clips']['made'] == 1 and record['clips']['not_made_over_max_clips'] == 3


def test_search_moments_are_events_labelled_with_the_query(tmp_path, clips):
    import search_videos
    emb = ColourEmbedder()
    search_videos.run(['--index', str(tmp_path / 'idx'), '--add', str(clips[0].parent)], embedder_factory=lambda n: emb)
    search_videos.run(['--index', str(tmp_path / 'idx'), '--text', 'red', '--smooth', '1', '--out', str(tmp_path / 's')],
                      embedder_factory=lambda n: emb)
    record = ee.export_events(tmp_path / 's', tmp_path / 'out', clips=True, log=lambda m: None)
    events = pd.read_csv(tmp_path / 'out' / 'events.csv')
    assert record['events'] >= 1 and set(events['label']) == {'red'}
    first = frames_of(tmp_path / 'out' / events['clip'][0])
    assert colour_of(first[len(first) // 2]) == 'red'


def test_the_real_timeline_writer_feeds_the_export(tmp_path, clips):
    from analysis import timeline

    def score_rows(frame):
        mid = (frame['start_sec'].to_numpy() + frame['end_sec'].to_numpy()) / 2
        return np.stack([mid < 3, mid >= 3], 1).astype(float)
    timeline.run_video_timelines([str(c) for c in clips], tmp_path / 'run', ['red', 'blue'], score_rows,
                                 {'window_sec': 1.0, 'stride_sec': 1.0, 'smooth_windows': 1}, backend='opencv',
                                 log=lambda m: None)
    ee.export_events(tmp_path / 'run', tmp_path / 'out', clips=True, log=lambda m: None)
    events = pd.read_csv(tmp_path / 'out' / 'events.csv')
    assert set(events['label']) == {'red', 'blue'} and events['video'].nunique() == 3
    for row in events.itertuples():
        frames = frames_of(tmp_path / 'out' / row.clip)
        assert colour_of(frames[len(frames) // 2]) == row.label


@pytest.mark.parametrize('argv, message', [
    (['--min_duration_sec', '-1'], 'min_duration_sec'),
    (['--max_clips', '0'], 'max_clips'),
    (['--max_side', '8'], 'max_side'),
    (['--labels', 'a', '--skip_labels', 'a'], 'both kept'),
])
def test_cli_mistakes_fail_before_anything_is_written(tmp_path, clips, capsys, argv, message):
    import export_events
    run = write_timeline(tmp_path / 'tl', clips)
    with pytest.raises(SystemExit) as exc:
        export_events.run(['--source', str(run), '--out', str(tmp_path / 'out'), *argv])
    assert exc.value.code == 2 and message in capsys.readouterr().err and not (tmp_path / 'out').exists()


def test_cli_refuses_a_score_floor_for_labels_and_an_unknown_source(tmp_path, capsys):
    import export_events
    lb.LabelProject(path=tmp_path / 'p.json').save()
    with pytest.raises(SystemExit):
        export_events.run(['--source', str(tmp_path / 'p.json'), '--out', str(tmp_path / 'o'), '--min_score', '0.5'])
    assert 'no scores' in capsys.readouterr().err
    with pytest.raises(SystemExit):
        export_events.run(['--source', str(tmp_path), '--out', str(tmp_path / 'o')])
    assert 'not a timeline run' in capsys.readouterr().err


def test_cli_end_to_end(tmp_path, clips, capsys):
    import export_events
    run = write_timeline(tmp_path / 'tl', clips)
    assert export_events.main(['--source', str(run), '--out', str(tmp_path / 'o'), '--clips', '--skip_labels',
                               'Background', '--pad_sec', '0.5']) == 0
    out = capsys.readouterr().out
    assert '3 event(s) from 3 video(s)' in out and 'clips: 2 made, 1 failed' in out
    assert json.loads((tmp_path / 'o' / 'export.json').read_text(encoding='utf-8'))['clips']['pad_sec'] == 0.5


def test_the_core_does_not_import_torch():
    code = 'import sys; import analysis.event_export, export_events; print("torch" in sys.modules)'
    out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, 'PYTHONPATH': str(ROOT)})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == 'False'


def test_a_video_called_0001_keeps_its_id_and_path(tmp_path):
    from tests.test_labelling import _timeline
    (tmp_path / 'v').mkdir()
    clip = write_video(tmp_path / 'v' / '0001.mp4', [('red', 3), ('blue', 3)])
    _timeline([clip], tmp_path / 'run')
    ee.export_events(tmp_path / 'run', tmp_path / 'out', log=lambda m: None)
    events = pd.read_csv(tmp_path / 'out' / 'events.csv', dtype={'video_id': str})
    assert set(events['video_id']) == {'0001'} and set(events['video']) == {str(clip)}


# --- review fixes (V-072) ---------------------------------------------------------------------------------------------
INDEX_BITS, CELL = 10, 16


def _index_frame(i, w=80, h=32):
    """A frame that shows its own index as 10 black/white cells."""
    img = np.zeros((h, w, 3), np.uint8)
    for b in range(INDEX_BITS):
        if (i >> b) & 1:
            r, c = divmod(b, 5)
            img[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = 255
    return img


def _index_of(rgb):
    g = rgb.mean(axis=2)
    return sum(1 << b for b in range(INDEX_BITS)
               if g[divmod(b, 5)[0] * CELL + 4:(divmod(b, 5)[0] + 1) * CELL - 4,
                    divmod(b, 5)[1] * CELL + 4:(divmod(b, 5)[1] + 1) * CELL - 4].mean() > 127)


def _write_vfr(path, pts_ms):
    """MPEG-4 video whose frame i is shown at pts_ms[i] ms and shows the number i."""
    import av
    from fractions import Fraction
    container = av.open(str(path), 'w')
    stream = container.add_stream('mpeg4', rate=30)
    stream.width, stream.height, stream.pix_fmt = 80, 32, 'yuv420p'
    stream.bit_rate = 2_000_000
    stream.codec_context.time_base = stream.time_base = Fraction(1, 1000)
    for i, pts in enumerate(pts_ms):
        frame = av.VideoFrame.from_ndarray(_index_frame(i), format='rgb24')
        frame.pts, frame.time_base = pts, Fraction(1, 1000)
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return path


@pytest.fixture
def vfr_video(tmp_path):
    """60 frames at 30 fps (2 s), then 30 frames at 10 fps (3 s)."""
    pts = [round(i * 1000 / 30) for i in range(60)] + [2000 + round(i * 100) for i in range(30)]
    return _write_vfr(tmp_path / 'vfr.mp4', pts)


@pytest.mark.parametrize('start, end', [(0.5, 1.5), (1.8, 2.6), (2.0, 2.5), (3.3, 4.0)])
def test_a_variable_frame_rate_clip_holds_the_frames_shown_in_the_event_and_keeps_their_timing(tmp_path, vfr_video,
                                                                                                start, end):
    from datasets.video_io import VideoReader
    with VideoReader(str(vfr_video), backend='pyav') as reader:
        assert reader.metadata().variable_fps
        want = list(range(reader.time_to_index(start), reader.time_to_end_index(end)))
        source_times = reader.frame_times()
    info = ee.cut_clip(vfr_video, start, end, tmp_path / 'c.mp4')
    with VideoReader(str(tmp_path / 'c.mp4'), backend='pyav') as clip:
        got = [_index_of(f) for f in clip.get_frames(range(clip.metadata().frame_count))]
        clip_times = clip.frame_times()
    assert got == want and info['frames'] == len(want)
    assert info['clip_start_sec'] == pytest.approx(source_times[want[0]], abs=1e-3)
    # each frame keeps its place in time: the gaps between frames are the source's, not an average frame rate's
    assert np.allclose(np.diff(clip_times), np.diff(source_times[want]), atol=2e-3)


def test_an_event_after_the_end_of_the_video_is_refused(tmp_path, clips):
    with pytest.raises(ValueError, match='after the video ends'):
        ee.cut_clip(clips[0], 7.0, 8.0, tmp_path / 'z.mp4')
    assert not (tmp_path / 'z.mp4').exists()


def test_a_used_output_folder_is_refused_and_overwrite_leaves_only_the_new_clips(tmp_path, clips):
    run = write_timeline(tmp_path / 'tl', clips)
    out = tmp_path / 'out'
    ee.export_events(run, out, clips=True, log=lambda m: None)
    before = sorted(p.name for p in (out / 'clips').rglob('*.mp4'))
    with pytest.raises(FileExistsError, match='already holds an export'):
        ee.export_events(run, out, labels=['wash'], clips=True, log=lambda m: None)
    assert sorted(p.name for p in (out / 'clips').rglob('*.mp4')) == before  # nothing touched
    ee.export_events(run, out, labels=['wash'], clips=True, overwrite=True, log=lambda m: None)
    events = pd.read_csv(out / 'events.csv', keep_default_na=False)
    listed = {c for c in events['clip'] if c}
    on_disk = {str(p.relative_to(out)).replace('\\', '/') for p in (out / 'clips').rglob('*.mp4')}
    assert listed == on_disk and len(listed) == 1 and set(events['label']) == {'wash'}


def test_the_cli_and_the_app_refuse_a_used_folder_without_overwrite(tmp_path, clips, capsys):
    import export_events
    from desktop import tools
    run = write_timeline(tmp_path / 'tl', clips)
    out = tmp_path / 'out'
    export_events.run(['--source', str(run), '--out', str(out)])
    with pytest.raises(SystemExit) as exc:
        export_events.run(['--source', str(run), '--out', str(out), '--labels', 'cook'])
    assert exc.value.code == 2 and '--overwrite' in capsys.readouterr().err
    assert export_events.run(['--source', str(run), '--out', str(out), '--labels', 'cook', '--overwrite'])['events'] == 2
    issues = tools.validate_tool(tools.ToolConfig('export_events', {'source': str(run), 'out': str(out)}))
    assert any('already holds an export' in i for i in issues)
    assert tools.validate_tool(tools.ToolConfig('export_events', {'source': str(run), 'out': str(out),
                                                                  'overwrite': True})) == []


def test_every_analysed_video_is_in_the_summary_and_export_json_says_how_many(tmp_path, clips):
    run = write_timeline(tmp_path / 'tl', clips)
    record = ee.export_events(run, tmp_path / 'out', labels=['wash'], log=lambda m: None)
    by_video = pd.read_csv(tmp_path / 'out' / 'summary_by_video.csv').set_index('video_id')
    assert sorted(by_video.index) == ['garden', 'gone', 'kitchen'] and record['videos_analysed'] == 3
    assert by_video.loc['kitchen', 'events'] == 0 and by_video.loc['kitchen', 'sec_wash'] == 0
    assert by_video.loc['garden', 'events'] == 1 and record['videos'] == 1


def test_label_folders_are_distinct_safe_and_inside_clips(tmp_path):
    labels = ['..', '\u0637\u0628\u062e', '\u70f9\u996a', 'a b', 'a_b', 'nul', 'NUL', 'cook']
    folders = ee.label_folders(labels)
    assert len({f.lower() for f in folders.values()}) == len(labels)
    for label, name in folders.items():
        assert name not in ('.', '..') and '/' not in name and '\\' not in name
        assert name.split('.')[0].lower() not in ('nul', 'con', 'prn', 'aux')
        target = (tmp_path / 'clips' / name).resolve()
        assert target.parent == (tmp_path / 'clips').resolve()
        target.mkdir(parents=True)  # Windows accepts it
    assert folders['\u0637\u0628\u062e'] == '\u0637\u0628\u062e' and folders['\u70f9\u996a'] == '\u70f9\u996a'
    assert folders['cook'] == 'cook'


def test_odd_labels_get_their_own_clip_folders_end_to_end(tmp_path, clips):
    p = lb.LabelProject(path=tmp_path / 'p.json')
    p.add_videos(clips[:1], duration_of=lb.video_duration)
    for i, label in enumerate(['..', 'nul', 'a b', 'a_b']):
        p.add_segment(clips[0], i, i + 1, label)
    p.save()
    record = ee.export_events(p.path, tmp_path / 'out', clips=True, log=lambda m: None)
    assert record['clips']['made'] == 4 and not record['clips']['failed']
    events = pd.read_csv(tmp_path / 'out' / 'events.csv', keep_default_na=False)
    assert all(c.startswith('clips/') and c.count('/') == 2 for c in events['clip'])
    assert events['clip'].map(lambda c: c.split('/')[1]).nunique() == 4
    assert set(record['clips']['label_folders']) == {'..', 'nul', 'a b', 'a_b'}


def test_the_tables_are_there_even_if_cutting_stops_half_way(tmp_path, clips, monkeypatch):
    run = write_timeline(tmp_path / 'tl', clips)
    calls = []

    def stop_on_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return {'frames': 1, 'clip_start_sec': 0.0, 'clip_end_sec': 0.1}
    monkeypatch.setattr(ee, 'cut_clip', stop_on_second)
    with pytest.raises(KeyboardInterrupt):
        ee.export_events(run, tmp_path / 'out', clips=True, log=lambda m: None)
    events = pd.read_csv(tmp_path / 'out' / 'events.csv')
    assert len(events) == 4 and (tmp_path / 'out' / 'summary_by_video.csv').is_file()


def test_clip_times_are_kept_and_a_broken_video_is_listed_not_fatal(tmp_path, clips):
    run = write_timeline(tmp_path / 'tl', clips)
    clips[1].write_bytes(b'not a video')  # garden
    record = ee.export_events(run, tmp_path / 'out', clips=True, pad_sec=0.5, log=lambda m: None)
    assert record['clips']['made'] == 2 and len(record['clips']['failed']) == 2  # garden broken, gone missing
    events = pd.read_csv(tmp_path / 'out' / 'events.csv', keep_default_na=False)
    first = events[(events['video_id'] == 'kitchen') & (events['label'] == 'cook')].iloc[0]  # 0-2 s, padded: 0 to 2.5
    assert (float(first['clip_start_sec']), float(first['clip_end_sec']), int(first['clip_frames'])) == (0.0, 2.5, 25)


def test_labels_that_are_not_in_the_source_and_empty_results_are_warned_about(tmp_path, clips):
    run = write_timeline(tmp_path / 'tl', clips)
    said = []
    record = ee.export_events(run, tmp_path / 'out', labels=['cokk'], log=said.append)
    assert record['events'] == 0 and len(record['warnings']) == 2
    assert any('cokk not in this source' in m and 'Background, cook, wash' in m for m in said)
    assert any('no events are left' in m for m in said)
