"""Feature F1: search videos by text or example, zero-shot labels (analysis/video_search.py, search_videos.py)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from analysis import video_search as vs

ROOT = Path(__file__).resolve().parents[1]
COLOURS = {'red': (255, 0, 0), 'green': (0, 255, 0), 'blue': (0, 0, 255)}


def write_video(path, segments, fps=10, size=32):
    """segments: [(colour, seconds)]; RGB colours drawn as solid frames."""
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (size, size))
    assert writer.isOpened()
    for colour, seconds in segments:
        rgb = np.zeros((size, size, 3), np.uint8)
        rgb[:] = COLOURS[colour]
        for _ in range(int(round(seconds * fps))):
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()
    return Path(path)


class ColourEmbedder:
    """Image -> its mean colour; text 'red'/'green'/'blue' -> that colour's axis. A known, checkable embedding."""

    def __init__(self, name='fake-colour', dim=4):
        self.name, self.dim, self.image_calls = name, dim, 0

    def info(self):
        return {'name': self.name, 'dim': self.dim, 'revision': None, 'family': 'siglip', 'logit_scale': 10.0,
                'logit_bias': -5.0, 'licence': 'test'}

    def image(self, frames):
        self.image_calls += 1
        out = []
        for f in frames:
            m = np.asarray(f, np.float32).reshape(-1, 3).mean(0) / 255.0
            out.append(np.r_[m, 0.05, np.zeros(self.dim - 4)])
        return vs.normalize(np.array(out))

    def text(self, texts):
        out = []
        for t in texts:
            v = np.zeros(self.dim)
            hit = [i for i, c in enumerate(('red', 'green', 'blue')) if c in t.lower()]
            v[hit[0] if hit else 3] = 1.0
            out.append(v)
        return vs.normalize(np.array(out))


@pytest.fixture
def library(tmp_path):
    d = tmp_path / 'videos'
    d.mkdir()
    write_video(d / 'a_red_middle.mp4', [('blue', 3), ('red', 3), ('blue', 4)])
    write_video(d / 'b_all_green.mp4', [('green', 6)])
    write_video(d / 'c_all_blue.mp4', [('blue', 5)])
    return d


def build(library, tmp_path, embedder=None, fps=1.0, **kw):
    embedder = embedder or ColourEmbedder()
    index = vs.SearchIndex.open_or_create(tmp_path / 'index', embedder.info(), fps)
    summary = vs.build_index(vs.list_videos([library]), index, embedder, batch_size=4, log=lambda m: None, **kw)
    return index, summary, embedder


# --------------------------------------------------------------------------- helpers

@pytest.mark.parametrize('name, phrase', [('ApplyEyeMakeup', 'apply eye makeup'), ('apply_eye_makeup', 'apply eye makeup'),
                                          ('YoYo', 'yo yo'), ('PlayingDaf', 'playing daf'), ('TV-show', 'tv show'),
                                          ('HTMLParser', 'html parser'), ('  two  words ', 'two words')])
def test_class_names_become_prompt_phrases(name, phrase):
    assert vs.class_phrase(name) == phrase


def test_median_smoothing_removes_a_one_sample_flicker_and_keeps_a_real_change():
    x = np.array([0, 0, 1, 0, 0, 1, 1, 1, 1], np.float32)
    np.testing.assert_array_equal(vs.median_smooth(x, 3), [0, 0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(vs.median_smooth(x, 1), x)
    with pytest.raises(ValueError):
        vs.median_smooth(x, 2)


def test_runs_join_across_short_gaps_only():
    mask = np.array([1, 1, 0, 1, 0, 0, 1, 0], bool)
    assert vs.runs_above(mask) == [(0, 1), (3, 3), (6, 6)]
    assert vs.runs_above(mask, max_gap=1) == [(0, 3), (6, 6)]
    assert vs.runs_above(mask, max_gap=2) == [(0, 6)]
    assert vs.runs_above(np.zeros(4, bool)) == []


def test_video_ids_are_stable_and_keep_same_named_files_apart(tmp_path):
    (tmp_path / 'x').mkdir()
    (tmp_path / 'y').mkdir()
    a, b = tmp_path / 'x' / 'clip.mp4', tmp_path / 'y' / 'clip.mp4'
    assert vs.video_id(a) == vs.video_id(a)
    assert vs.video_id(a) != vs.video_id(b)
    assert vs.video_id(a).startswith('clip-')


def test_listing_finds_videos_in_folders_and_subfolders_once(library, tmp_path):
    sub = library / 'sub'
    sub.mkdir()
    write_video(sub / 'd.mp4', [('red', 1)])
    (library / 'notes.txt').write_text('x')
    assert [p.name for p in vs.list_videos([library])] == ['a_red_middle.mp4', 'b_all_green.mp4', 'c_all_blue.mp4']
    found = vs.list_videos([library, library / 'a_red_middle.mp4'], recursive=True)
    assert sorted(p.name for p in found) == ['a_red_middle.mp4', 'b_all_green.mp4', 'c_all_blue.mp4', 'd.mp4']
    with pytest.raises(ValueError):
        vs.list_videos([tmp_path / 'missing'])


def test_frames_are_sampled_at_the_requested_rate_by_the_decoders_clock(library):
    times = [t for t, _ in vs.sampled_frames(library / 'a_red_middle.mp4', 1.0)]
    assert times == pytest.approx(list(range(10)), abs=0.06)
    times2 = [t for t, _ in vs.sampled_frames(library / 'a_red_middle.mp4', 2.0)]
    assert len(times2) == 20 and times2[1] == pytest.approx(0.5, abs=0.06)
    frames = [f for _, f in vs.sampled_frames(library / 'a_red_middle.mp4', 1.0, max_side=16)]
    assert frames[0].shape == (16, 16, 3)


# --------------------------------------------------------------------------- index

def test_building_embeds_every_video_and_saves_the_index(library, tmp_path):
    index, summary, _ = build(library, tmp_path)
    assert summary == {'added': 3, 'skipped': 0, 'failed': 0, 'pruned': 0}
    reopened = vs.SearchIndex.open(tmp_path / 'index')
    recs = {Path(r.path).name: r for r in reopened.records}
    assert recs['a_red_middle.mp4'].num_samples == 10
    assert recs['a_red_middle.mp4'].duration_sec == pytest.approx(10.0, abs=0.1)
    times, emb = reopened.load(recs['a_red_middle.mp4'].video_id)
    assert emb.shape == (10, 4)
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-2)


def test_rebuilding_skips_unchanged_videos_and_redoes_changed_ones(library, tmp_path):
    index, _, emb = build(library, tmp_path)
    calls = emb.image_calls
    index, summary, emb = build(library, tmp_path, embedder=emb)
    assert summary['skipped'] == 3 and summary['added'] == 0 and emb.image_calls == calls
    time.sleep(0.05)
    write_video(library / 'b_all_green.mp4', [('red', 2)])
    index, summary, emb = build(library, tmp_path, embedder=emb)
    assert summary['added'] == 1 and summary['skipped'] == 2
    rec = next(r for r in index.records if r.path.endswith('b_all_green.mp4'))
    assert rec.num_samples == 2


def test_deleted_videos_are_dropped_unless_pruning_is_off(library, tmp_path):
    build(library, tmp_path)
    (library / 'c_all_blue.mp4').unlink()
    index, summary, _ = build(library, tmp_path, prune=False)
    assert summary['pruned'] == 0 and len(index.records) == 3
    index, summary, _ = build(library, tmp_path)
    assert summary['pruned'] == 1 and len(index.records) == 2
    assert not list((tmp_path / 'index' / 'embeddings').glob('c_all_blue*'))


def test_a_broken_file_is_recorded_and_the_rest_are_indexed(library, tmp_path):
    (library / 'broken.mp4').write_bytes(b'not a video at all')
    index, summary, _ = build(library, tmp_path)
    assert summary['added'] == 3 and summary['failed'] == 1
    assert any('broken.mp4' in k for k in index.meta['failed'])


def test_an_index_refuses_a_different_model_or_sampling_rate(library, tmp_path):
    build(library, tmp_path)
    with pytest.raises(ValueError, match='name'):
        vs.SearchIndex.open_or_create(tmp_path / 'index', ColourEmbedder(name='other').info(), 1.0)
    with pytest.raises(ValueError, match='dim'):
        vs.SearchIndex.open_or_create(tmp_path / 'index', ColourEmbedder(dim=5).info(), 1.0)
    with pytest.raises(ValueError, match='frames per second'):
        vs.SearchIndex.open_or_create(tmp_path / 'index', ColourEmbedder().info(), 2.0)
    index = vs.SearchIndex.open(tmp_path / 'index')
    other = dict(ColourEmbedder().info(), revision='abc')
    index.meta['model']['revision'] = 'def'
    with pytest.raises(ValueError, match='revision'):
        index.check_model(other)


def test_opening_a_folder_without_an_index_says_how_to_make_one(tmp_path):
    with pytest.raises(FileNotFoundError, match='index'):
        vs.SearchIndex.open(tmp_path)


# --------------------------------------------------------------------------- search

def test_a_text_query_finds_the_moment_and_the_right_video_first(library, tmp_path):
    index, _, emb = build(library, tmp_path)
    q = vs.text_query_embedding(emb, 'red')
    moments = vs.search(index, q, top_k=5, smooth=1, logit_scale=10.0, logit_bias=-5.0)
    best = moments[0]
    assert Path(best.path).name == 'a_red_middle.mp4'
    assert best.start_sec == pytest.approx(3.0, abs=0.1)
    assert best.end_sec == pytest.approx(6.0, abs=0.1)
    assert 3.0 - 0.1 <= best.peak_sec <= 6.0
    assert best.match_prob == pytest.approx(float(vs.sigmoid(10.0 * best.score - 5.0)))
    assert all(Path(m.path).name == 'a_red_middle.mp4' for m in moments)  # nothing else is red
    green = vs.search(index, vs.text_query_embedding(emb, 'green'), smooth=1)
    assert Path(green[0].path).name == 'b_all_green.mp4'
    assert (green[0].start_sec, green[0].end_sec) == pytest.approx((0.0, 6.0), abs=0.1)


def test_strictness_and_top_k_bound_the_results(library, tmp_path):
    index, _, emb = build(library, tmp_path)
    q = vs.text_query_embedding(emb, 'blue')
    loose = vs.search(index, q, top_k=50, strictness=0.0, smooth=1)
    strict = vs.search(index, q, top_k=50, strictness=1.0, smooth=1)
    assert len(strict) >= 1 and all(m.score == pytest.approx(strict[0].score) for m in strict)
    assert sum(m.end_sec - m.start_sec for m in loose) >= sum(m.end_sec - m.start_sec for m in strict)
    assert len(vs.search(index, q, top_k=1, strictness=0.0, smooth=1)) == 1
    with pytest.raises(ValueError):
        vs.search(index, q, strictness=1.5)
    with pytest.raises(ValueError):
        vs.search(index, q, top_k=0)
    assert [m.score for m in loose] == sorted((m.score for m in loose), reverse=True)


def test_hits_closer_than_the_gap_join_into_one_moment(tmp_path):
    d = tmp_path / 'v'
    d.mkdir()
    write_video(d / 'two_reds.mp4', [('red', 2), ('blue', 1), ('red', 2), ('blue', 5)])
    index, _, emb = build(d, tmp_path)
    q = vs.text_query_embedding(emb, 'red')
    apart = vs.search(index, q, smooth=1, max_gap_sec=0.0)
    joined = vs.search(index, q, smooth=1, max_gap_sec=1.0)
    assert len(apart) == 2 and len(joined) == 1
    assert (joined[0].start_sec, joined[0].end_sec) == pytest.approx((0.0, 5.0), abs=0.1)


def test_an_example_image_finds_frames_that_look_like_it(library, tmp_path):
    index, _, emb = build(library, tmp_path)
    red = np.zeros((8, 8, 3), np.uint8)
    red[:] = COLOURS['red']
    moments = vs.search(index, emb.image([red])[0], smooth=1)
    assert Path(moments[0].path).name == 'a_red_middle.mp4' and moments[0].match_prob is None


def test_an_empty_index_returns_nothing_and_a_wrong_sized_query_is_refused(library, tmp_path):
    index = vs.SearchIndex.create(tmp_path / 'empty', ColourEmbedder().info(), 1.0)
    assert vs.search(index, np.ones(4)) == []
    index, _, _ = build(library, tmp_path)
    with pytest.raises(ValueError, match='dimensions'):
        vs.search(index, np.ones(7))
    with pytest.raises(ValueError):
        vs.text_query_embedding(ColourEmbedder(), '   ')


# --------------------------------------------------------------------------- zero-shot labels

def test_zero_shot_labels_name_each_videos_main_colour(library, tmp_path):
    index, _, emb = build(library, tmp_path)
    rows = {r['video']: r for r in vs.zero_shot_labels(index, emb, ['Red', 'Green', 'Blue'], templates=['{}'])}
    assert rows['b_all_green.mp4']['label_1'] == 'Green'
    assert rows['c_all_blue.mp4']['label_1'] == 'Blue'
    assert rows['a_red_middle.mp4']['label_1'] == 'Blue'  # 7 of 10 s are blue
    assert rows['a_red_middle.mp4']['label_2'] == 'Red'
    for r in rows.values():
        assert r['share_1'] >= r['share_2'] >= r['share_3']
        assert 0.0 <= r['match_prob'] <= 1.0
    with pytest.raises(ValueError):
        vs.zero_shot_labels(index, emb, ['Red'])
    with pytest.raises(ValueError):
        vs.zero_shot_labels(index, emb, ['Red', 'Red'])


def test_class_names_come_from_a_string_or_a_file(tmp_path):
    assert vs.read_classes('a, b ,c,') == ['a', 'b', 'c']
    f = tmp_path / 'classes.csv'
    f.write_text('Cooking,1\nCycling,2\n\n', encoding='utf-8')
    assert vs.read_classes(classes_file=f) == ['Cooking', 'Cycling']
    with pytest.raises(ValueError):
        vs.read_classes('a,b', f)
    with pytest.raises(ValueError):
        vs.read_classes()


# --------------------------------------------------------------------------- the real SigLIP code path (tiny)

@pytest.fixture(scope='module')
def tiny():
    from analysis.siglip_embedder import SiglipEmbedder, tiny_siglip
    model, tok = tiny_siglip()
    return SiglipEmbedder('tiny-siglip', device='cpu', _model=model, _tokenize=tok), model, tok


def test_siglip_image_embeddings_match_the_frame_backbones_preprocessing_and_model(tiny):
    import torch
    from src.video.siglip_backbone import SiglipClipTransform
    emb, model, _ = tiny
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (40, 56, 3), dtype=np.uint8) for _ in range(3)]
    clip = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    expected_pixels = SiglipClipTransform('siglip_tiny')(clip)
    torch.testing.assert_close(emb.preprocess(frames), expected_pixels)
    with torch.no_grad():
        ref = model.vision_model(pixel_values=expected_pixels).pooler_output.numpy()
    np.testing.assert_allclose(emb.image(frames), vs.normalize(ref), atol=1e-5)


def test_siglip_match_probability_equals_the_models_own_sigmoid(tiny):
    import torch
    emb, model, tok = tiny
    frame = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    info = emb.info()
    cos = float(emb.image([frame])[0] @ emb.text(['a cat'])[0])
    with torch.no_grad():
        out = model(input_ids=tok(['a cat']), pixel_values=emb.preprocess([frame]))
    expected = torch.sigmoid(out.logits_per_image)[0, 0].item()
    assert float(vs.sigmoid(info['logit_scale'] * cos + info['logit_bias'])) == pytest.approx(expected, abs=1e-5)
    assert emb.text(['a cat', 'a dog']).shape == (2, 16)
    with pytest.raises(ValueError):
        emb.text([])


def test_missing_weights_are_not_downloaded_without_permission(tmp_path, monkeypatch):
    from analysis.siglip_embedder import SiglipEmbedder
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path / 'empty-cache'))
    with pytest.raises(FileNotFoundError, match='allow_download'):
        SiglipEmbedder('google/not-on-this-computer', device='cpu')


# --------------------------------------------------------------------------- CLI

def run_cli(argv, tiny_model=None):
    import search_videos
    factory = None
    if tiny_model is not None:
        def factory(name):
            return tiny_model
    return search_videos.run([str(a) for a in argv], embedder_factory=factory)


def test_cli_builds_an_index_searches_by_text_and_by_example_and_labels(library, tmp_path, tiny):
    emb = tiny[0]
    idx, out = tmp_path / 'idx', tmp_path / 'out'
    rep = run_cli(['--index', idx, '--add', library, '--sample_fps', 2], emb)
    assert rep['build']['added'] == 3 and rep['videos_in_index'] == 3
    rep = run_cli(['--index', idx, '--text', 'a red square', '--top_k', 4, '--out', out], emb)
    rows = list(__import__('csv').DictReader(open(out / 'search_results.csv', encoding='utf-8')))
    assert 1 <= len(rows) <= 4 and rep['moments'] == len(rows)
    assert all(Path(r['thumbnail']).is_file() for r in rows)
    result = json.loads((out / 'search_results.json').read_text(encoding='utf-8'))
    assert result['kind'] == 'model_output' and result['query'] == {'type': 'text', 'text': 'a red square'}
    assert all(0 <= m['match_prob'] <= 1 for m in result['moments'])
    assert json.loads((out / 'search_args.json').read_text(encoding='utf-8'))['model']['name'] == 'tiny-siglip'
    rep = run_cli(['--index', idx, '--video', library / 'a_red_middle.mp4', '--at_sec', 4, '--out', tmp_path / 'o2',
                   '--no_thumbnails'], emb)
    res = json.loads((tmp_path / 'o2' / 'search_results.json').read_text(encoding='utf-8'))
    assert res['query']['type'] == 'video_frame' and res['moments'][0]['match_prob'] is None
    assert not (tmp_path / 'o2' / 'thumbnails').exists()
    rep = run_cli(['--index', idx, '--classes', 'Red,Green,Blue', '--out', tmp_path / 'o3'], emb)
    labels = json.loads((tmp_path / 'o3' / 'labels.json').read_text(encoding='utf-8'))
    assert len(labels['videos']) == 3 and labels['classes'] == ['Red', 'Green', 'Blue']


@pytest.mark.parametrize('argv, message', [
    ([], 'nothing to do'),
    (['--text', 'a', '--classes', 'x,y'], 'one search per run'),
    (['--text', '  '], 'empty'),
    (['--video', 'v.mp4'], 'go together'),
    (['--text', 'a', '--strictness', '2'], 'strictness'),
    (['--text', 'a', '--smooth', '2'], 'odd'),
    (['--text', 'a', '--top_k', '0'], 'top_k'),
    (['--classes', 'x'], 'two classes'),
    (['--classes', 'x,x'], 'unique'),
    (['--classes', 'x,y', '--templates', 'no braces'], 'templates'),
    (['--classes', 'x,y', '--templates', '{}', 'no braces'], 'templates'),  # each one, not just one of them
    (['--text', 'a'], 'no index'),
    (['--image', 'missing.jpg'], 'not found'),
    (['--add', 'missing-folder'], 'not found'),
    (['--add', '.', '--sample_fps', '0'], 'sample_fps'),
])
def test_cli_argument_mistakes_fail_before_any_model_loads(tmp_path, capsys, argv, message):
    import search_videos

    def factory(name):
        raise AssertionError('the model must not load')
    with pytest.raises(SystemExit) as exc:
        search_videos.run(['--index', str(tmp_path / 'idx'), *argv], embedder_factory=factory)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_another_frame_rate_for_an_existing_index_fails_before_the_model_loads(tmp_path, capsys):
    import search_videos
    vs.SearchIndex.create(tmp_path / 'idx', ColourEmbedder().info(), 1.0).save()
    (tmp_path / 'v').mkdir()

    def factory(name):
        raise AssertionError('the model must not load')
    with pytest.raises(SystemExit) as exc:
        search_videos.run(['--index', str(tmp_path / 'idx'), '--add', str(tmp_path / 'v'), '--sample_fps', '2'],
                          embedder_factory=factory)
    assert exc.value.code == 2 and 'samples 1.0 frames per second' in capsys.readouterr().err


def test_the_search_core_does_not_import_torch():
    code = 'import sys; import analysis.video_search; print("torch" in sys.modules)'
    out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, 'PYTHONPATH': str(ROOT)})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == 'False'
