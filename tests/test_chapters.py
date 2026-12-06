"""Auto chapters (analysis/chapters.py, chapters.py): scene changes found on the exact frame, motion inside a scene is
not a cut, short chapters are merged, thumbnails and the summary sheet match the chapters, and a timeline run labels
them."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import chapters as ch

ROOT = Path(__file__).resolve().parents[1]
FPS = 10
PALETTES = [((200, 60, 40), (90, 20, 10)), ((30, 120, 200), (10, 40, 90)), ((60, 180, 70), (200, 220, 120)),
            ((230, 210, 60), (120, 60, 160))]


def _scene_frames(palette, n, seed, size=64):
    """A textured background in two colours with a square moving over it and per-frame noise: changes every frame,
    but stays one scene."""
    rng = np.random.default_rng(seed)
    a, b = (np.array(c, np.float32) for c in palette)
    blend = rng.random((8, 8)).repeat(size // 8, 0).repeat(size // 8, 1)[..., None]
    background = blend * a + (1 - blend) * b
    out = []
    for t in range(n):
        frame = background + rng.normal(0, 6, background.shape)
        x = (t * 2) % (size - 12)
        frame[20:32, x:x + 12] = 255 - a
        out.append(np.clip(frame, 0, 255).astype(np.uint8))
    return out


def write_scenes(path, lengths_frames, fps=FPS, size=64, palettes=PALETTES):
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (size, size))
    assert writer.isOpened()
    for k, n in enumerate(lengths_frames):
        for frame in _scene_frames(palettes[k % len(palettes)], n, seed=k, size=size):
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return Path(path)


def test_scene_changes_are_found_on_the_exact_frame(tmp_path):
    video = write_scenes(tmp_path / 'v.mp4', [33, 21, 40])  # cuts at frames 33 and 54
    record = ch.find_chapters(video, tmp_path / 'out', log=lambda m: None)
    starts = [c['start_frame'] for c in record['chapters']]
    assert starts == [0, 33, 54]
    assert [c['start_sec'] for c in record['chapters']] == pytest.approx([0.0, 3.3, 5.4], abs=1e-3)
    assert record['chapters'][-1]['end_sec'] == pytest.approx(9.4, abs=0.01)
    assert record['kind'].startswith('measured') and record['threshold_auto'] and record['labels_kind'] is None


def test_motion_and_noise_inside_one_scene_are_not_cuts(tmp_path):
    video = write_scenes(tmp_path / 'one.mp4', [80])
    record = ch.find_chapters(video, tmp_path / 'out', log=lambda m: None)
    assert len(record['chapters']) == 1 and record['cuts_found'] == 0
    assert record['largest_change'] < record['threshold']


def test_a_chapter_shorter_than_the_minimum_is_merged_and_the_stronger_cut_kept(tmp_path):
    video = write_scenes(tmp_path / 'v.mp4', [40, 5, 40])  # a half-second scene at 4.0-4.5 s
    short = ch.find_chapters(video, tmp_path / 'a', min_chapter_sec=0.3, log=lambda m: None)
    assert [c['start_frame'] for c in short['chapters']] == [0, 40, 45]
    merged = ch.find_chapters(video, tmp_path / 'b', min_chapter_sec=2.0, log=lambda m: None)
    assert len(merged['chapters']) == 2 and merged['cuts_found'] == 2 and merged['cuts_kept'] == 1
    assert merged['chapters'][1]['start_frame'] in (40, 45)


def test_a_higher_threshold_finds_fewer_chapters(tmp_path):
    video = write_scenes(tmp_path / 'v.mp4', [30, 30, 30])
    assert len(ch.find_chapters(video, tmp_path / 'a', log=lambda m: None)['chapters']) == 3
    record = ch.find_chapters(video, tmp_path / 'b', threshold=1.0, log=lambda m: None)
    assert len(record['chapters']) == 1 and record['threshold'] == 1.0 and not record['threshold_auto']


def test_thumbnails_csv_and_sheet_match_the_chapters(tmp_path):
    import cv2
    video = write_scenes(tmp_path / 'v.mp4', [30, 30, 30])
    out = tmp_path / 'out'
    record = ch.find_chapters(video, out, log=lambda m: None)
    table = pd.read_csv(out / 'chapters.csv', keep_default_na=False)
    assert list(table['chapter']) == [1, 2, 3] and len(list((out / 'thumbnails').glob('*.jpg'))) == 3
    for row, palette in zip(table.itertuples(), PALETTES):  # each thumbnail is from its own scene
        thumb = cv2.imread(str(out / row.thumbnail))[:, :, ::-1].reshape(-1, 3).mean(0)
        scene = np.mean([np.array(c) for c in palette], 0)
        others = [np.mean([np.array(c) for c in p], 0) for p in PALETTES[:3] if p is not palette]
        assert np.abs(thumb - scene).sum() < min(np.abs(thumb - o).sum() for o in others)
    sheet = cv2.imread(str(out / 'summary_sheet.png'))
    assert sheet is not None and sheet.shape[1] == 4 * 240
    assert json.loads((out / 'chapters.json').read_text(encoding='utf-8')) == record


def test_auto_threshold_is_robust_and_never_below_the_floor():
    assert ch.auto_threshold(np.zeros(50)) == ch.THRESHOLD_FLOOR
    d = np.r_[np.full(98, 0.1), 0.9, 0.95]  # two big changes do not drag the threshold up
    assert ch.THRESHOLD_FLOOR <= ch.auto_threshold(d) < 0.9
    noisy = np.random.default_rng(0).uniform(0.3, 0.5, 200)  # a busy video: the threshold rises with it
    assert ch.auto_threshold(noisy) > 0.5


def test_keep_apart_prefers_strong_cuts_and_leaves_room_at_both_ends():
    time_of = lambda f: f / 10  # noqa: E731
    cuts = [(5, 0.9), (30, 0.4), (32, 0.8), (95, 0.9)]
    assert ch.keep_apart(cuts, time_of, 10.0, 2.0) == [(32, 0.8)]
    assert ch.keep_apart(cuts, time_of, 10.0, 0.0) == sorted(cuts)


def write_timeline_run(run, video, rows):
    run.mkdir(parents=True)
    (run / 'timeline_run.json').write_text(json.dumps({'videos': [{'video': str(video), 'video_id': video.stem}]}),
                                           encoding='utf-8')
    pd.DataFrame([[video.stem, *r] for r in rows], columns=['video-id', 't-start', 't-end', 'label', 'score']).to_csv(
        run / 'segments.csv', index=False)
    return run


def test_a_timeline_run_labels_each_chapter_by_most_of_its_time(tmp_path):
    video = write_scenes(tmp_path / 'v.mp4', [30, 30, 30])
    run = write_timeline_run(tmp_path / 'tl', video, [[0.0, 2.5, 'cook', 0.9], [2.5, 3.5, 'wash', 0.8],
                                                      [3.5, 6.0, 'wash', 0.7], [6.0, 9.0, 'eat', 0.9]])
    record = ch.find_chapters(video, tmp_path / 'out', timeline=run, log=lambda m: None)
    labels = [(c['label'], c['label_share']) for c in record['chapters']]
    assert labels == [('cook', pytest.approx(0.833, abs=0.01)), ('wash', 1.0), ('eat', 1.0)]
    assert record['labels_kind'] == 'model_output'


def test_a_timeline_without_this_video_leaves_the_chapters_unlabelled_with_a_warning(tmp_path):
    video = write_scenes(tmp_path / 'v.mp4', [30, 30])
    other = write_scenes(tmp_path / 'other.mp4', [30])
    run = write_timeline_run(tmp_path / 'tl', other, [[0.0, 3.0, 'cook', 0.9]])
    said = []
    record = ch.find_chapters(video, tmp_path / 'out', timeline=run, log=said.append)
    assert all(c['label'] == '' for c in record['chapters']) and any('no segments of this video' in m for m in said)


@pytest.mark.parametrize('extra, message', [
    (['--sample_fps', '0'], 'sample_fps'), (['--threshold', '1.5'], 'threshold'),
    (['--min_chapter_sec', '-1'], 'min_chapter_sec'), (['--min_chapter_sec', 'nan'], 'min_chapter_sec'),
    (['--sample_fps', 'nan'], 'sample_fps'), (['--threshold', 'nan'], 'threshold'),
    (['--timeline', '.'], 'not a timeline run'),
])
def test_cli_mistakes_stop_before_anything_is_written(tmp_path, capsys, extra, message):
    import chapters
    video = write_scenes(tmp_path / 'v.mp4', [20])
    with pytest.raises(SystemExit) as exc:
        chapters.main(['--video', str(video), '--out', str(tmp_path / 'o'), *extra])
    assert exc.value.code == 2 and message in capsys.readouterr().err and not (tmp_path / 'o').exists()


def test_cli_end_to_end(tmp_path):
    import chapters
    video = write_scenes(tmp_path / 'v.mp4', [25, 25])
    assert chapters.cli(['--video', str(video), '--out', str(tmp_path / 'o'), '--sample_fps', '5']) == 0
    assert len(pd.read_csv(tmp_path / 'o' / 'chapters.csv')) == 2


def test_the_core_does_not_import_torch():
    code = 'import sys; import analysis.chapters, chapters; print("torch" in sys.modules)'
    out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, 'PYTHONPATH': str(ROOT)})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == 'False'



# --- review round (V-074) ---------------------------------------------------------------------------------------------
def test_fast_cutting_does_not_raise_the_automatic_threshold_above_its_own_cuts(tmp_path):
    """1 s shots: half of the sampled pairs straddle a cut. A threshold fitted on all changes rose above the cuts."""
    video = write_scenes(tmp_path / 'fast.mp4', [FPS] * 15)  # 14 cuts, at frames 10, 20, ... 140
    record = ch.find_chapters(video, tmp_path / 'out', min_chapter_sec=0.5, log=lambda m: None)
    assert [c['start_frame'] for c in record['chapters']] == list(range(0, 150, FPS))
    assert record['threshold'] == pytest.approx(ch.THRESHOLD_FLOOR)
    changes = pd.read_csv(tmp_path / 'out' / 'distances.csv')
    assert len(changes) == record['cuts_found'] + (changes['change'] <= record['threshold']).sum()


def test_auto_threshold_reads_the_noise_within_scenes():
    within = np.random.default_rng(0).uniform(0.0, 0.08, 40)
    many_cuts = np.concatenate([within, np.full(40, 0.45)])  # half the pairs straddle a cut
    assert ch.auto_threshold(many_cuts) < 0.45
    assert ch.auto_threshold(within) == pytest.approx(ch.THRESHOLD_FLOOR)


def test_samples_far_apart_are_halved_until_the_cut_is_on_its_exact_frame(tmp_path):
    video = write_scenes(tmp_path / 'long.mp4', [1013, 1387], fps=60, size=32)  # samples 300 frames apart
    record = ch.find_chapters(video, tmp_path / 'out', sample_fps=0.2, log=lambda m: None)
    assert [c['start_frame'] for c in record['chapters']] == [0, 1013]
    assert record['cuts_placed_after_halving'] == 1
    assert record['chapters'][1]['start_sec'] == pytest.approx(1013 / 60, abs=1e-3)


def test_a_chapter_only_partly_covered_by_the_timeline_gets_its_true_share(tmp_path):
    video = write_scenes(tmp_path / 'v.mp4', [30, 30, 30])
    run = write_timeline_run(tmp_path / 'tl', video, [[0.0, 1.5, 'cook', 0.9], [3.0, 6.0, 'wash', 0.8]])
    record = ch.find_chapters(video, tmp_path / 'out', timeline=run, log=lambda m: None)
    labels = [(c['label'], c['label_share']) for c in record['chapters']]
    assert labels == [('cook', pytest.approx(0.5, abs=0.01)), ('wash', 1.0), ('', None)]
    assert record['timeline_match'] == 'path'


def test_a_timeline_that_recorded_another_path_matches_by_file_name_with_a_warning(tmp_path):
    video = write_scenes(tmp_path / 'v.mp4', [30, 30])
    run = write_timeline_run(tmp_path / 'tl', tmp_path / 'somewhere-else' / 'v.mp4', [[0.0, 6.0, 'cook', 0.9]])
    said = []
    record = ch.find_chapters(video, tmp_path / 'out', timeline=run, log=said.append)
    assert record['timeline_match'] == 'file name' and record['chapters'][0]['label'] == 'cook'
    assert any('matched by file name' in m for m in said)


def test_changes_just_under_the_threshold_are_reported_as_near_misses(tmp_path):
    video = write_scenes(tmp_path / 'v.mp4', [30, 30, 30])
    record = ch.find_chapters(video, tmp_path / 'out', threshold=1.0, log=lambda m: None)
    assert record['cuts_found'] == 0 and record['near_misses'] == 2
