"""V1d Ask: ask.py and spatial/ask.py on CPU, with no weights and no download.

A FakeAnswerer stands in for Qwen3.5 in the CLI tests. The frame sampling is checked against the real transformers
Qwen3-VL video processor and its timestamp code, built from its defaults (no files needed).
"""
import json
from pathlib import Path

import numpy as np
import pytest

import ask
from spatial import ask as sask

W, H, FPS = 64, 48, 10


def write_coded_clip(path: Path, frames: int = 60, fps: int = FPS) -> Path:
    """Frame i shows i in binary as 8 vertical bands (white = 1), so every decoded frame says which frame it is."""
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    assert writer.isOpened()
    for i in range(frames):
        img = np.zeros((H, W, 3), dtype=np.uint8)
        for bit in range(8):
            if i >> bit & 1:
                img[:, bit * 8:(bit + 1) * 8] = 255
        writer.write(img)
    writer.release()
    return path


def index_of(frame: np.ndarray) -> int:
    """Read the band code back (bands' centre columns, so codec blur at the edges does not matter)."""
    gray = frame.mean(axis=2) if frame.ndim == 3 else frame
    return sum(1 << bit for bit in range(8) if gray[:, bit * 8 + 2:bit * 8 + 6].mean() > 127)


@pytest.fixture
def clip(tmp_path):
    return write_coded_clip(tmp_path / 'kitchen.mp4')


@pytest.fixture(autouse=True)
def no_local_models(tmp_path, monkeypatch):
    """Model names resolve to hub ids unless a test builds a local folder (the D: drive must not matter)."""
    monkeypatch.setattr(sask, 'LOCAL_MODELS_DIR', tmp_path / 'no-models')


def fakes(**per_model):
    """answerer_factory for main(): per-model FakeAnswerer keyword arguments; every answerer made is kept."""
    made = []

    def factory(model):
        kw = next((v for k, v in per_model.items() if k in model), {})
        made.append(sask.FakeAnswerer(model, 'cpu', **kw))
        return made[-1]
    factory.made = made
    return factory


def run(clip, tmp_path, *extra, factory=None):
    factory = factory or fakes()
    record = ask.main(['--video', str(clip), '--question', 'What colour is shown?', '--out', str(tmp_path / 'out'),
                       '--device', 'cpu', *extra], answerer_factory=factory)
    return record, factory


# --------------------------------------------------------------------------- sampling

def test_pairs_sit_at_segment_midpoints_about_pair_gap_apart():
    plan = sask.sample_pairs(600, 30.0, num_frames=16, pair_gap_s=0.5)
    assert len(plan.indices) == 16 and plan.positions == 8 and plan.gap_frames == 15
    assert plan.indices == sorted(plan.indices) and len(set(plan.indices)) == 16
    firsts, seconds = plan.indices[0::2], plan.indices[1::2]
    assert all(b - a == 15 for a, b in zip(firsts, seconds))
    segment = 600 / 8
    for k, (a, b) in enumerate(zip(firsts, seconds)):
        assert abs((a + b) / 2 - (k + 0.5) * segment) <= 1  # the pair is centred on its segment's midpoint
    assert plan.seconds_per_pair == pytest.approx(2.5) and plan.density_text() == '1 frame pair per 2.5 s'


def test_a_window_keeps_every_frame_inside_it():
    plan = sask.sample_pairs(3000, 25.0, num_frames=8, start_s=60, end_s=70)
    assert plan.start_frame == 1500 and plan.end_frame == 1750 and plan.positions == 4
    assert all(1500 <= i < 1750 for i in plan.indices)


@pytest.mark.parametrize('total, want_pairs', [(5, 2), (3, 1), (2, 1)])
def test_a_short_video_gives_fewer_pairs_not_repeated_frames(total, want_pairs):
    plan = sask.sample_pairs(total, 10.0, num_frames=16)
    assert plan.positions == want_pairs and len(plan.indices) == 2 * want_pairs
    assert all(0 <= i < total for i in plan.indices) and len(set(plan.indices)) == len(plan.indices)


def test_a_one_frame_window_repeats_its_frame_for_the_pair():
    plan = sask.sample_pairs(100, 10.0, num_frames=16, start_s=3.0, end_s=3.1)
    assert plan.indices == [30, 30] and plan.positions == 1


@pytest.mark.parametrize('kw, message', [
    (dict(total_frames=0, fps=10), 'no frames'),
    (dict(total_frames=10, fps=0), 'bad frame rate'),
    (dict(total_frames=10, fps=10, num_frames=3), 'even'),
    (dict(total_frames=10, fps=10, start_s=5), 'holds no frame'),
])
def test_impossible_sampling_is_refused(kw, message):
    with pytest.raises(ValueError, match=message):
        sask.sample_pairs(**kw)


def test_our_timestamps_are_the_processors_own():
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    for idx, fps in (([10, 15, 40, 45, 70, 75], 25.0), ([0, 3, 7], 30.0), ([5, 5], 10.0)):
        expected = Qwen3VLProcessor._calculate_timestamps(None, list(idx), fps, 2)
        assert sask.processor_timestamps(idx, fps) == pytest.approx(expected)


def test_the_default_qwen3_vl_video_processor_keeps_our_frames_and_makes_one_patch_per_pair():
    """No weights: the processor built from its defaults, called as QwenAnswerer calls it."""
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
    vp = Qwen3VLVideoProcessor()
    plan = sask.sample_pairs(300, 30.0, num_frames=8)
    frames = np.random.default_rng(0).integers(0, 255, (8, 96, 128, 3), dtype=np.uint8)
    tokens = 32
    vp.max_video_tokens = tokens
    factor = vp.patch_size * vp.merge_size
    out = vp(videos=[frames], video_metadata=[{'fps': 30.0, 'frames_indices': plan.indices, 'total_num_frames': 300}],
             do_sample_frames=False, size={'shortest_edge': int(vp.size['shortest_edge']),
                                           'longest_edge': tokens * factor * factor * len(frames)},
             cap_pixels_per_frame=True, return_tensors='pt', return_metadata=True)
    t, h, w = out['video_grid_thw'][0].tolist()
    assert t == len(frames) // 2  # every pair is one temporal patch: nothing resampled or dropped
    assert h * w // vp.merge_size ** 2 <= tokens  # the per-frame cap holds
    assert list(out['video_metadata'][0].frames_indices) == plan.indices


# --------------------------------------------------------------------------- frames and prompt

def test_read_frames_returns_the_asked_frames_in_order_with_their_times(clip):
    frames, times = sask.read_frames(clip, [3, 17, 17, 42])
    assert [index_of(f) for f in frames] == [3, 17, 17, 42]
    assert times == pytest.approx([0.3, 1.7, 1.7, 4.2], abs=0.051)


def test_read_frames_refuses_frames_past_the_end(clip):
    with pytest.raises(ValueError, match='could not decode'):
        sask.read_frames(clip, [5, 500])


def test_the_prompt_has_the_question_and_no_times():
    prompt = sask.build_prompt('  what   is the cat\n doing? ')
    assert 'Question: what is the cat doing?' in prompt
    assert 'seconds' not in prompt and 'cannot tell' in prompt


@pytest.mark.parametrize('text, want', [
    ('<think>\nlet me see\n</think>\n\nA red cup.', 'A red cup.'),
    ('<think>\n\n</think>\n\nTwo dogs.', 'Two dogs.'),
    ('A cat. <think>unfinished reasoning', 'A cat.'),
    ('</think>Blue.', 'Blue.'),
    ('Plain answer.', 'Plain answer.'),
    ('', ''),
])
def test_thinking_is_removed(text, want):
    assert sask.strip_thinking(text) == want


def test_how_many_questions_are_spotted():
    assert sask.is_how_many('How many people enter?') and sask.is_how_many('count the cars')
    assert not sask.is_how_many('What is the man holding?')


# --------------------------------------------------------------------------- which model

def make_local_model(folder: Path, shards=('model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'),
                     present=None) -> Path:
    folder.mkdir(parents=True)
    (folder / 'config.json').write_text('{}', encoding='utf-8')
    (folder / 'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {f'w{i}': s for i, s in enumerate(shards)}}), encoding='utf-8')
    for s in shards if present is None else present:
        (folder / s).write_bytes(b'0')
    return folder


def test_a_complete_local_folder_is_used_and_a_partial_download_is_not(tmp_path):
    root = tmp_path / 'models'
    make_local_model(root / sask.LARGE)
    make_local_model(root / sask.SMALL, present=['model-00001-of-00002.safetensors'])
    assert sask.resolve_model(sask.LARGE, root) == str(root / sask.LARGE)
    assert sask.resolve_model(sask.SMALL, root) == 'Qwen/Qwen3.5-0.8B'
    assert sask.resolve_model('someone/other-vlm', root) == 'someone/other-vlm'
    assert not sask.local_model_ready(tmp_path / 'nothing')


def test_model_size_is_read_from_the_name():
    assert sask.model_size('Qwen/Qwen3.5-2B') == sask.LARGE
    assert sask.model_size(r'D:\models\Qwen3.5-0.8B') == sask.SMALL
    assert sask.model_size('some/vlm') is None


def parsed(argv):
    parser = ask.get_parser()
    return ask.resolve_args(parser.parse_args(['--video', 'v.mp4', '--question', 'q?', '--out', 'o', *argv]),
                            parser), parser


def test_default_models_follow_the_device():
    args, parser = parsed([])
    assert ask.choose_models(args, 'cuda', parser) == ('Qwen/Qwen3.5-2B', 'Qwen/Qwen3.5-0.8B')
    assert ask.choose_models(args, 'cpu', parser) == ('Qwen/Qwen3.5-0.8B', None)
    args, parser = parsed(['--fallback_model', 'none'])
    assert ask.choose_models(args, 'cuda', parser) == ('Qwen/Qwen3.5-2B', None)


def test_the_large_model_on_the_cpu_needs_an_explicit_yes(capsys):
    args, parser = parsed(['--model', sask.LARGE])
    with pytest.raises(SystemExit):
        ask.choose_models(args, 'cpu', parser)
    assert 'too slow and large for the CPU' in capsys.readouterr().err
    args, parser = parsed(['--model', sask.LARGE, '--allow_large_on_cpu'])
    assert ask.choose_models(args, 'cpu', parser)[0] == 'Qwen/Qwen3.5-2B'


@pytest.mark.parametrize('argv, message', [
    (['--num_frames', '7'], 'even number'),
    (['--num_frames', '0'], 'even number'),
    (['--num_frames', '66'], 'at most 64'),
    (['--pair_gap_s', '0'], 'pair_gap_s must be > 0'),
    (['--start_s', '-1'], 'start_s must be >= 0'),
    (['--start_s', '5', '--end_s', '5'], 'end_s must be after'),
    (['--frame_tokens', '8'], 'frame_tokens must be >= 16'),
    (['--max_new_tokens', '0'], 'max_new_tokens must be >= 1'),
    (['--max_gpu_gb', '0'], 'max_gpu_gb must be > 0'),
])
def test_bad_arguments_are_refused_before_anything_loads(capsys, argv, message):
    with pytest.raises(SystemExit) as exc:
        parsed(argv)
    assert exc.value.code == 2 and message in capsys.readouterr().err


def test_a_blank_question_is_refused(capsys):
    parser = ask.get_parser()
    with pytest.raises(SystemExit):
        ask.resolve_args(parser.parse_args(['--video', 'v', '--question', '  ', '--out', 'o']), parser)
    assert 'must not be blank' in capsys.readouterr().err


# --------------------------------------------------------------------------- fallback

def scripted(**per_model):
    made = []

    def factory(model):
        made.append(sask.FakeAnswerer(model, 'cuda', **per_model.get(model, {})))
        return made[-1]
    return factory, made


FRAMES = np.zeros((4, 8, 8, 3), np.uint8)
META = {'fps': 10.0, 'frames_indices': [0, 2, 5, 7], 'total_num_frames': 10}


def test_out_of_memory_falls_back_to_the_small_model_after_releasing_the_large_one():
    factory, made = scripted(big={'oom': True}, small={'reply': 'A blue ball.'})
    outcome = sask.ask_with_fallback(factory, 'big', 'small', FRAMES, META, 'p', 32, 5.5)
    assert outcome.model == 'small' and outcome.fallback_used and 'ran out of GPU memory' in outcome.fallback_reason
    assert outcome.result.text == 'A blue ball.' and not outcome.error
    assert made[0].released and made[1].released


def test_a_failed_memory_precheck_skips_loading_and_falls_back():
    factory, made = scripted(big={'precheck_reason': '3.0 GB free'})
    outcome = sask.ask_with_fallback(factory, 'big', 'small', FRAMES, META, 'p', 32, 5.5)
    assert not made[0].loaded and made[1].loaded
    assert outcome.model == 'small' and outcome.fallback_reason == 'big was not loaded: 3.0 GB free'


def test_an_answer_over_the_budget_is_kept_with_a_warning():
    factory, made = scripted(big={'peak_gpu_gb': 6.2})
    outcome = sask.ask_with_fallback(factory, 'big', 'small', FRAMES, META, 'p', 32, 5.5)
    assert outcome.model == 'big' and not outcome.fallback_used and len(made) == 1
    assert outcome.result.text and '6.20 GB, above the 5.5 GB' in outcome.warnings[0]


def test_other_errors_are_not_hidden_by_the_fallback():
    def factory(model):
        a = sask.FakeAnswerer(model)
        a.answer = lambda *_: (_ for _ in ()).throw(ValueError('bad video tensor'))
        return a
    with pytest.raises(ValueError, match='bad video tensor'):
        sask.ask_with_fallback(factory, 'big', 'small', FRAMES, META, 'p', 32, 5.5)


def test_when_no_model_fits_the_outcome_is_an_error():
    factory, _ = scripted(big={'oom': True}, small={'oom': True})
    outcome = sask.ask_with_fallback(factory, 'big', 'small', FRAMES, META, 'p', 32, 5.5)
    assert outcome.result is None and outcome.error.startswith('No model could answer.')


# --------------------------------------------------------------------------- the CLI end to end (fake model)

def test_the_cli_writes_a_labelled_answer_with_its_evidence(clip, tmp_path):
    record, factory = run(clip, tmp_path, '--num_frames', '8')
    vdir = tmp_path / 'out' / 'kitchen'
    saved = json.loads((vdir / 'answer.json').read_text(encoding='utf-8'))
    assert saved['kind'] == 'model_output' and saved['label'] == 'model output, not a measured result'
    assert saved['answer'] == 'A red square.' and saved['final_answer'] is True
    assert saved['model'] == 'Qwen/Qwen3.5-0.8B' and saved['licence'] == 'Apache-2.0'  # CPU default
    assert saved['question'] == 'What colour is shown?' and saved['error'] == ''
    assert saved['sampling']['num_frames'] == 8 and saved['sampling']['pairs'] == 4
    assert (vdir / 'frames' / 'contact_sheet.jpg').is_file() and (vdir / 'ask_args.json').is_file()
    args = json.loads((vdir / 'ask_args.json').read_text(encoding='utf-8'))
    assert args['model_resolved'] == 'Qwen/Qwen3.5-0.8B' and args['licence'] == 'Apache-2.0' and 'transformers' in args
    # the fake saw exactly the frames the record lists, with the question in its prompt
    call = factory.made[0].calls[0]
    assert call['metadata']['frames_indices'] == [f['frame'] for f in saved['frames']]
    assert 'Question: What colour is shown?' in call['prompt']


def test_evidence_frame_time_and_index_agree(clip, tmp_path):
    """Each saved evidence JPEG shows the frame its record names, at the time its file name and record give, and the
    model was handed that same frame."""
    import cv2
    record, factory = run(clip, tmp_path)
    seen = factory.made[0].calls[0]['frames']
    vdir = record['out_dir']
    for k, entry in enumerate(record['frames']):
        img = cv2.imread(str(vdir / entry['file']))
        assert index_of(img) == entry['frame'] == index_of(seen[k])
        assert entry['time_s'] == pytest.approx(entry['frame'] / FPS, abs=0.051)
        assert f"t{entry['time_s']:07.2f}s" in entry['file']
    assert record['prompt_timestamps_s'] == pytest.approx(record['processor_timestamps_s'], abs=1e-3)
    pairs = [(record['frames'][2 * i]['frame'] + record['frames'][2 * i + 1]['frame']) / 2 / FPS
             for i in range(len(record['frames']) // 2)]
    assert record['processor_timestamps_s'] == pytest.approx(pairs, abs=1e-3)


def test_a_window_only_shows_the_model_frames_inside_it(clip, tmp_path):
    record, _ = run(clip, tmp_path, '--start_s', '2', '--end_s', '4', '--num_frames', '4')
    assert all(20 <= f['frame'] < 40 for f in record['frames'])
    assert record['sampling']['window_s'] == [2.0, 4.0]


def test_an_answer_cut_off_at_the_token_limit_is_not_final(clip, tmp_path):
    record, _ = run(clip, tmp_path, factory=fakes(**{'0.8B': {'reply': 'The person is', 'ended_on_eos': False}}))
    assert record['final_answer'] is False and record['answer'] == ask.NO_FINAL_ANSWER
    assert record['raw_answer'] == 'The person is'


def test_a_how_many_question_points_to_track(clip, tmp_path):
    record = ask.main(['--video', str(clip), '--question', 'How many cups are there?', '--out', str(tmp_path / 'o'),
                       '--device', 'cpu'], answerer_factory=fakes())
    assert ask.HOW_MANY_HINT in record['warnings']


def test_the_fallback_is_recorded(clip, tmp_path):
    record, factory = run(clip, tmp_path, '--model', 'Qwen3.5-2B', '--allow_large_on_cpu',
                          factory=fakes(**{'2B': {'oom': True}}))
    assert [a.model_id for a in factory.made] == ['Qwen/Qwen3.5-2B', 'Qwen/Qwen3.5-0.8B']
    assert record['model'] == 'Qwen/Qwen3.5-0.8B' and record['fallback_used'] is True
    assert 'ran out of GPU memory' in record['fallback_reason']


def test_no_answer_gives_exit_code_1_and_a_recorded_error(clip, tmp_path, monkeypatch):
    factory = fakes(**{'0.8B': {'oom': True}})
    monkeypatch.setattr(ask, 'QwenAnswerer', lambda model, device, tokens: factory(model))
    code = ask.cli(['--video', str(clip), '--question', 'What?', '--out', str(tmp_path / 'o'), '--device', 'cpu'])
    saved = json.loads((tmp_path / 'o' / 'kitchen' / 'answer.json').read_text(encoding='utf-8'))
    assert code == 1 and saved['error'].startswith('No model could answer') and saved['answer'] == ''


def test_a_frame_rate_mismatch_is_reported(clip, tmp_path, monkeypatch):
    real = sask.read_frames

    def late(video, indices, **kw):  # **kw: read_frames also takes max_side (V-068)
        frames, times = real(video, indices, **kw)
        return frames, [t + 1.0 for t in times]  # as a variable-frame-rate phone video can decode
    monkeypatch.setattr(ask, 'read_frames', late)
    record, _ = run(clip, tmp_path)
    assert any('variable frame rate' in w for w in record['warnings'])
    assert record['frames'][0]['time_s'] == pytest.approx(record['frames'][0]['frame'] / FPS + 1.0, abs=0.051)


def test_a_constant_frame_rate_video_has_no_frame_rate_warning(clip, tmp_path):
    record, _ = run(clip, tmp_path)
    assert not any('variable frame rate' in w for w in record['warnings'])


@pytest.mark.parametrize('extra, message', [
    (['--start_s', '30'], 'holds no frame'),
    (['--model', 'Qwen3.5-2B'], 'too slow and large for the CPU'),
])
def test_cli_refusals_exit_2_before_any_model_is_made(clip, tmp_path, capsys, extra, message):
    factory = fakes()
    with pytest.raises(SystemExit) as exc:
        run(clip, tmp_path, *extra, factory=factory)
    assert exc.value.code == 2 and message in capsys.readouterr().err and not factory.made


def test_a_missing_video_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit):
        ask.main(['--video', str(tmp_path / 'nope.mp4'), '--question', 'q', '--out', str(tmp_path)],
                 answerer_factory=fakes())
    assert 'video not found' in capsys.readouterr().err


def test_the_contact_sheet_holds_every_frame():
    frames = np.zeros((6, 48, 64, 3), np.uint8)
    sheet = sask.contact_sheet(frames, [str(i) for i in range(6)], columns=4, thumb_w=80)
    assert sheet.shape == (2 * (60 + 18), 4 * 80, 3)


def test_the_smoke_script_clip_shows_a_red_square(tmp_path):
    """scripts/smoke_ask.py runs with real weights; its known-answer clip is checked here."""
    import importlib.util
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'smoke_ask.py'
    spec = importlib.util.spec_from_file_location('smoke_ask', path)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    clip = smoke.synthetic_clip(tmp_path / 'red.mp4', seconds=1.0)
    frames, _ = sask.read_frames(clip, [0, 9])
    for rgb in frames:
        red = (rgb[:, :, 0] > 150) & (rgb[:, :, 1] < 100) & (rgb[:, :, 2] < 100)
        assert red.mean() > 0.25


# --------------------------------------------------------------------------- V-068 review fixes

def test_the_failed_model_is_freed_before_release_and_before_the_fallback_starts():
    """The out-of-memory fallback releases the first model only after leaving the except block: inside it the
    traceback still holds the failed call's frames, and with them the model."""
    import weakref

    class Model:
        pass

    class Failing(sask.FakeAnswerer):
        def answer(self, frames, metadata, prompt, max_new_tokens):
            model = Model()  # what generate's frames hold while it runs
            self.ref = weakref.ref(model)
            raise RuntimeError('CUDA out of memory. Tried to allocate 2.00 GiB (simulated)')

        def release(self):
            self.alive_at_release = self.ref() is not None
            super().release()

    made, seen = {}, {}

    def factory(model):
        if model == 'big':
            made['big'] = Failing(model)
            return made['big']
        small = sask.FakeAnswerer(model)
        check = small.precheck

        def precheck():
            seen['big_alive_at_fallback'] = made['big'].ref() is not None
            return check()
        small.precheck = precheck
        return small
    outcome = sask.ask_with_fallback(factory, 'big', 'small', FRAMES, META, 'p', 32, 5.5)
    assert outcome.model == 'small' and outcome.fallback_used
    assert made['big'].alive_at_release is False
    assert seen['big_alive_at_fallback'] is False


def test_a_failed_precheck_releases_its_answerer_too():
    factory, made = scripted(big={'precheck_reason': 'not enough'})
    sask.ask_with_fallback(factory, 'big', 'small', FRAMES, META, 'p', 32, 5.5)
    assert made[0].released and not made[0].loaded


def test_the_cpu_precheck_needs_the_ram_for_float32_weights(monkeypatch):
    monkeypatch.setattr(sask, 'weights_gb', lambda model: 1.8)
    monkeypatch.setattr(sask, 'available_ram_gb', lambda: 3.0)
    ok, why = sask.QwenAnswerer('Qwen/Qwen3.5-0.8B', 'cpu').precheck()
    assert not ok and '3.0 GB of system RAM is available' in why and 'about 4.6 GB' in why
    monkeypatch.setattr(sask, 'available_ram_gb', lambda: 8.0)
    assert sask.QwenAnswerer('Qwen/Qwen3.5-0.8B', 'cpu').precheck() == (True, '')


def test_without_psutil_the_ram_check_is_skipped_and_said(monkeypatch):
    monkeypatch.setattr(sask, 'available_ram_gb', lambda: None)

    def factory(model):
        answerer = sask.QwenAnswerer(model, 'cpu')
        answerer.load = lambda: None
        answerer.answer = lambda *a: sask.AnswerResult('Red.', True, 2)
        return answerer
    outcome = sask.ask_with_fallback(factory, 'small', None, FRAMES, META, 'p', 32, 5.5)
    assert outcome.result.text == 'Red.'
    assert 'The system RAM check was skipped (psutil is not installed).' in outcome.warnings


def test_the_cuda_precheck_compares_free_memory_and_caps_the_process(monkeypatch):
    import torch
    calls = {}
    monkeypatch.setattr(sask, 'weights_gb', lambda model: 4.6)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (3 * 1024 ** 3, 8 * 1024 ** 3))
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda f, d: calls.setdefault('fraction', f))
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda d: calls.setdefault('reset', True))
    ok, why = sask.QwenAnswerer('Qwen/Qwen3.5-2B', 'cuda').precheck()
    assert not ok and '3.0 GB of GPU memory is free' in why and 'about 5.6 GB' in why and not calls
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (7 * 1024 ** 3, 8 * 1024 ** 3))
    assert sask.QwenAnswerer('Qwen/Qwen3.5-2B', 'cuda').precheck() == (True, '')
    assert calls['fraction'] == pytest.approx(0.95 * 7 / 8) and calls['reset']


def test_the_cuda_precheck_gives_the_memory_cap_a_device_index(monkeypatch):
    """torch.cuda.set_per_process_memory_fraction refuses a bare 'cuda' device (found by the GPU smoke run)."""
    import torch
    from torch.cuda._utils import _get_device_index
    seen = []
    monkeypatch.setattr(sask, 'weights_gb', lambda model: 1.0)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (7 * 1024 ** 3, 8 * 1024 ** 3))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda f, d: seen.append(_get_device_index(d)))
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda d: None)
    assert sask.QwenAnswerer('Qwen/Qwen3.5-2B', 'cuda').precheck() == (True, '')
    assert sask.QwenAnswerer('Qwen/Qwen3.5-2B', 'cuda:1').precheck() == (True, '')
    assert seen == [0, 1]


def test_loading_puts_the_weights_straight_on_the_device(monkeypatch):
    import transformers
    seen = {}

    class Loaded:
        def eval(self):
            return self

        def to(self, *a, **k):
            raise AssertionError('the model must not be staged in RAM and then moved')

    monkeypatch.setattr(transformers.AutoProcessor, 'from_pretrained', staticmethod(lambda model_id: 'processor'))
    monkeypatch.setattr(transformers.Qwen3_5ForConditionalGeneration, 'from_pretrained',
                        staticmethod(lambda model_id, **kw: seen.update(kw) or Loaded()))
    answerer = sask.QwenAnswerer('Qwen/Qwen3.5-0.8B', 'cpu')
    answerer.load()
    assert seen['device_map'] == 'cpu' and str(seen['dtype']) == 'torch.float32'


class StubVideoProcessor:
    patch_size, merge_size, max_video_tokens = 16, 2, 768
    size = {'shortest_edge': 4096, 'longest_edge': 25165824}


class StubTokenizer:
    def __init__(self, generated_text):
        self.generated_text, self.decoded = generated_text, []

    def decode(self, ids, skip_special_tokens=False):
        ids = ids.tolist() if hasattr(ids, 'tolist') else list(ids)
        self.decoded.append((ids, skip_special_tokens))
        if skip_special_tokens:
            return self.generated_text
        return '<|im_start|>user\n<0.8 seconds><|vision_start|><|video_pad|><|vision_end|><2.3 seconds>...'


class StubProcessor:
    def __init__(self, generated_text):
        self.video_processor, self.tokenizer, self.calls = StubVideoProcessor(), StubTokenizer(generated_text), {}

    def apply_chat_template(self, messages, **kw):
        self.calls['template'] = (messages, kw)
        return 'CHAT'

    def __call__(self, **kw):
        import torch
        self.calls['process'] = kw
        pairs = len(kw['videos'][0]) // 2
        return {'input_ids': torch.arange(10)[None], 'attention_mask': torch.ones(1, 10, dtype=torch.long),
                'pixel_values_videos': torch.zeros(4, 8), 'video_grid_thw': torch.tensor([[pairs, 4, 6]])}


class StubModel:
    def __init__(self, new_tokens, eos=248044):
        from types import SimpleNamespace
        self.new_tokens, self.calls = new_tokens, []
        self.generation_config = SimpleNamespace(eos_token_id=[eos, 248046])

    def generate(self, **kw):
        import torch
        self.calls.append(kw)
        return torch.cat([kw['input_ids'], torch.tensor([self.new_tokens])], dim=1)


def stub_answerer(generated_text, new_tokens, frame_tokens=64):
    answerer = sask.QwenAnswerer('stub', 'cpu', frame_tokens=frame_tokens)
    answerer.processor, answerer.model = StubProcessor(generated_text), StubModel(new_tokens)
    return answerer


def test_qwen_answerer_routes_frames_and_settings_to_the_processor_and_generate():
    answerer = stub_answerer('<think>\nhmm\n</think>\n\nA red cup.', [11, 12, 248044])
    frames = np.zeros((4, 48, 64, 3), np.uint8)
    meta = {'fps': 10.0, 'frames_indices': [5, 10, 20, 25], 'total_num_frames': 40}
    result = answerer.answer(frames, meta, 'Question: what?', max_new_tokens=8)
    messages, kw = answerer.processor.calls['template']
    assert kw['enable_thinking'] is False and kw['add_generation_prompt'] is True and kw['tokenize'] is False
    assert messages[0]['content'] == [{'type': 'video'}, {'type': 'text', 'text': 'Question: what?'}]
    process = answerer.processor.calls['process']
    assert process['do_sample_frames'] is False and process['cap_pixels_per_frame'] is True
    assert process['video_metadata'] == [meta] and process['text'] == ['CHAT']
    assert process['size'] == {'shortest_edge': 4096, 'longest_edge': 64 * 32 * 32 * 4}
    assert answerer.processor.video_processor.max_video_tokens == 64
    generate = answerer.model.calls[0]
    assert generate['do_sample'] is False and generate['max_new_tokens'] == 8
    assert generate['input_ids'].shape == (1, 10) and 'video_grid_thw' in generate
    assert answerer.processor.tokenizer.decoded[-1] == ([11, 12, 248044], True)  # only the new tokens
    assert result.text == 'A red cup.' and result.ended_on_eos and result.generated_tokens == 3
    assert result.prompt_timestamps == [0.8, 2.3] and result.video_grid_thw == [[2, 4, 6]]
    assert result.video_tokens == 2 * 4 * 6 // 4 and result.peak_gpu_gb is None


def test_qwen_answerer_without_eos_at_the_token_limit_has_no_final_answer():
    answerer = stub_answerer('The person is', [11, 12, 13, 14])
    result = answerer.answer(np.zeros((2, 8, 8, 3), np.uint8), {'fps': 10.0, 'frames_indices': [0, 1],
                                                               'total_num_frames': 2}, 'p', max_new_tokens=4)
    assert result.ended_on_eos is False and result.text == 'The person is'


def test_effective_tokens_per_pair_are_recorded_and_a_floor_is_reported(clip, tmp_path):
    def factory(model):
        fake = sask.FakeAnswerer(model)
        real_answer = fake.answer

        def answer(*a):
            result = real_answer(*a)
            result.video_grid_thw, result.video_tokens = [[4, 24, 24]], 4 * 24 * 24 // 4  # 144 tokens per pair
            return result
        fake.answer = answer
        return fake
    record = ask.main(['--video', str(clip), '--question', 'q', '--out', str(tmp_path / 'o'), '--device', 'cpu',
                       '--num_frames', '8', '--frame_tokens', '64'], answerer_factory=factory)
    assert record['tokens_per_pair_requested'] == 64 and record['tokens_per_pair_effective'] == 144.0
    assert any('about 144 vision tokens per frame pair, not the 64 asked for' in w for w in record['warnings'])
    record, _ = run(clip, tmp_path / 'again')
    assert not any('vision tokens per frame pair' in w for w in record['warnings'])


def test_frames_are_shrunk_while_reading(clip):
    frames, _ = sask.read_frames(clip, [0, 3], max_side=32)
    assert frames.shape == (2, 24, 32, 3)
    assert sask.frame_max_side(256) == 1024 and sask.frame_max_side(16) == 448


def test_a_video_shorter_than_its_header_is_a_clean_error(clip, tmp_path, capsys, monkeypatch):
    from spatial import io as sio
    real = sio.video_info
    monkeypatch.setattr(sio, 'video_info', lambda path, *a, **k: sio.VideoInfo(**{**vars(real(path)), 'num_frames': 600}))
    with pytest.raises(SystemExit) as exc:
        run(clip, tmp_path)
    assert exc.value.code == 2 and 'fewer than its header says' in capsys.readouterr().err


def test_ask_args_say_what_the_snapshot_is_and_which_model_answered(clip, tmp_path):
    record, _ = run(clip, tmp_path)
    saved = json.loads((record['out_dir'] / 'ask_args.json').read_text(encoding='utf-8'))
    assert saved['model_snapshot_source'] == 'hub cache refs/main at run time'
    assert saved['answered_by'] == 'Qwen/Qwen3.5-0.8B' and 'answered_by_loaded_commit' in saved
    answerer = sask.QwenAnswerer('stub', 'cpu')
    assert answerer.describe()['loaded_commit'] is None  # nothing loaded


def test_the_smoke_script_clip_turns_from_red_to_blue(tmp_path):
    """V-068: the smoke run's known answer depends on time (red before the switch, blue after)."""
    import importlib.util
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'smoke_ask.py'
    spec = importlib.util.spec_from_file_location('smoke_ask', path)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    clip = smoke.synthetic_clip(tmp_path / 'rb.mp4', seconds=2.0, switch_s=1.0)
    (red_frame, blue_frame), _ = sask.read_frames(clip, [2, 15])
    red = lambda rgb: ((rgb[:, :, 0] > 150) & (rgb[:, :, 1] < 100) & (rgb[:, :, 2] < 100)).mean()  # noqa: E731
    blue = lambda rgb: ((rgb[:, :, 2] > 150) & (rgb[:, :, 0] < 100) & (rgb[:, :, 1] < 100)).mean()  # noqa: E731
    assert red(red_frame) > 0.25 and blue(red_frame) == 0
    assert blue(blue_frame) > 0.25 and red(blue_frame) == 0
    assert [expect for _, expect in smoke.QUESTIONS] == ['blue', 'red']
