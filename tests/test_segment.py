"""V1c Segment: segment.py and spatial/segment.py on CPU, with no download.

Fakes stand in for SAM 2 and the detector in the CLI tests. The last tests run the real transformers Sam2VideoModel
streaming session with a tiny random config (about 1.3 M parameters, 128x128 input) to check the adapter, the
pruning (identical masks, flat state) and the frame numbering against the real code.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

import segment
from spatial import segment as sseg
from spatial.detect import Detection, FakeDetector

W, H = 64, 48


def write_clip(path: Path, frames: int = 8, size=(W, H), fps: int = 10) -> Path:
    """Frame i is a flat grey of value 20 * i, so a frame tells its own index (mp4 is lossy: within +-8)."""
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    assert writer.isOpened()
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), 20 * i, dtype=np.uint8))
    writer.release()
    return path


def frame_index_of(frame: np.ndarray) -> int:
    return int(round(float(frame.mean()) / 20))


@pytest.fixture
def clip(tmp_path):
    return write_clip(tmp_path / 'walk.mp4')


def parse(argv):
    parser = segment.get_parser()
    return segment.resolve_args(parser.parse_args(argv), parser)


# --------------------------------------------------------------------------- parser and validation

def test_points_box_and_words_parse(tmp_path):
    args = parse(['--video', 'v.mp4', '--out', str(tmp_path), '--point', '10', '20', '1', '--point', '5', '6', '0',
                  '--box', '1', '2', '30', '40', '--prompt', 'dog', '--prompt_frame', '4', '--every_n_frames', '2'])
    assert args.point == [[10.0, 20.0, 1.0], [5.0, 6.0, 0.0]] and args.box == [1.0, 2.0, 30.0, 40.0]
    assert args.prompt == ['dog'] and args.detector in ('dfine', 'grounding_dino')
    assert args.box_threshold is not None and args.detector_model


@pytest.mark.parametrize('argv, message', [
    ([], 'say what to segment'),
    (['--point', '1', '2', '2'], 'label must be 1'),
    (['--point', '1', '2', '0'], 'at least one positive'),
    (['--point', '1', '2', '1', '--prompt_frame', '3', '--every_n_frames', '2'], 'not one of the sampled frames'),
    (['--point', '1', '2', '1', '--prompt_frame', '-1'], 'must be >= 0'),
    (['--point', '1', '2', '1', '--every_n_frames', '0'], 'every_n_frames must be >= 1'),
    (['--point', '1', '2', '1', '--max_frames', '0'], 'max_frames must be >= 1'),
    (['--prompt', 'dog', '--max_objects', '0'], 'max_objects must be >= 1'),
    (['--prompt', ' '], 'must not be blank'),
    (['--prompt', 'zebra crossing', '--detector', 'dfine'], 'COCO'),
    (['--prompt', 'dog', '--box_threshold', '2'], 'box_threshold must be in'),
])
def test_bad_arguments_are_refused_before_anything_loads(tmp_path, capsys, argv, message):
    with pytest.raises(SystemExit) as exc:
        parse(['--video', 'v.mp4', '--out', str(tmp_path), *argv])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_a_negative_point_with_a_box_is_fine(tmp_path):
    args = parse(['--video', 'v.mp4', '--out', str(tmp_path), '--point', '3', '3', '0', '--box', '0', '0', '9', '9'])
    assert args.point == [[3.0, 3.0, 0.0]]


@pytest.mark.parametrize('extra, message', [
    (['--point', str(W), '10', '1'], 'outside the 64x48 video'),
    (['--point', '10', '-1', '1'], 'outside'),
    (['--box', '10', '10', '5', '20'], 'x2 > x1'),
    (['--box', '0', '0', str(W + 5), '20'], 'outside'),
    (['--point', '1', '1', '1', '--prompt_frame', '50'], 'past the end'),
])
def test_prompts_outside_the_video_are_refused(clip, tmp_path, capsys, extra, message):
    with pytest.raises(SystemExit):
        segment.main(['--video', str(clip), '--out', str(tmp_path / 'o'), *extra], segmenter=sseg.FakeSegmenter())
    assert message in capsys.readouterr().err


def test_check_points_and_box_directly():
    assert sseg.check_points_and_box([(0, 0, 1), (63.5, 47.5, 0)], None, W, H) == []
    assert sseg.check_points_and_box([], [0, 0, W, H], W, H) == []
    assert any('outside' in p for p in sseg.check_points_and_box([(64, 0, 1)], None, W, H))


# --------------------------------------------------------------------------- RLE and frame numbering

@pytest.mark.parametrize('mask', [
    np.zeros((5, 7), bool), np.ones((5, 7), bool), np.eye(6, dtype=bool),
    np.random.default_rng(0).random((48, 64)) > 0.7, np.pad(np.ones((3, 3), bool), 2),
])
def test_rle_round_trip(mask):
    runs = sseg.rle_encode(mask)
    assert int(runs.sum()) == mask.size
    assert np.array_equal(sseg.rle_decode(runs, *mask.shape), mask)
    assert (runs[0] == 0) == bool(mask.ravel()[0])  # the first run is background, empty when pixel 0 is set


def test_rle_decode_rejects_the_wrong_size():
    with pytest.raises(ValueError, match='cover'):
        sseg.rle_decode([3, 2], 2, 2)


def test_frame_map_converts_both_ways_and_refuses_unsampled_prompt_frames():
    fmap = sseg.FrameMap(prompt_frame=6, every_n=3)
    assert [fmap.to_video(k) for k in range(4)] == [6, 9, 12, 15]
    assert [fmap.to_session(f) for f in (3, 6, 7, 9, 15)] == [None, 0, None, 1, 3]
    for k in range(10):
        assert fmap.to_session(fmap.to_video(k)) == k
    with pytest.raises(ValueError, match='not one of the sampled frames'):
        sseg.FrameMap(prompt_frame=4, every_n=3)


# --------------------------------------------------------------------------- the run with a fake segmenter

def run_cli(clip, tmp_path, *extra, segmenter=None, detector=None):
    return segment.main(['--video', str(clip), '--out', str(tmp_path / 'o'), *extra],
                        segmenter=segmenter if segmenter is not None else sseg.FakeSegmenter(), detector=detector)


def test_every_segmented_frame_is_the_frame_its_session_index_names(clip, tmp_path):
    seen = {}

    def source(k, frame, prompt):
        seen[k] = frame_index_of(frame)
        return sseg.prompt_region(prompt, H, W), 3.0

    result = run_cli(clip, tmp_path, '--box', '5', '5', '20', '20', '--prompt_frame', '2', '--every_n_frames', '2',
                     segmenter=sseg.FakeSegmenter(source))
    fmap = sseg.FrameMap(2, 2)
    assert seen == {k: fmap.to_video(k) for k in range(3)}  # frames 2, 4, 6: forward only, nothing before frame 2
    summary = result['summary']
    assert summary['frames_segmented'] == 3 and summary['first_frame'] == 2 and summary['last_frame'] == 6
    assert summary['every_n_frames'] == 2 and summary['propagation'].startswith('forward only')
    assert any('frames step above 1' in c for c in summary['caveats'])


def test_max_frames_counts_segmented_frames_from_the_prompt_frame(clip, tmp_path):
    fake = sseg.FakeSegmenter()
    result = run_cli(clip, tmp_path, '--point', '10', '10', '1', '--prompt_frame', '2', '--max_frames', '3',
                     segmenter=fake)
    assert fake.calls == [0, 1, 2]
    assert result['summary']['first_frame'] == 2 and result['summary']['last_frame'] == 4


def test_presence_counts_and_areas(clip, tmp_path):
    """Object 1 (manual box 10x10) is always there; object 2 (a detector box) leaves on frames 3-4 (score < 0) and is
    a 2-pixel speck on frame 5 (below --min_area_px). Counts are prompted objects visible per frame."""
    def source(k, frame, prompt):
        mask = sseg.prompt_region(prompt, H, W)
        if prompt.obj_id == 2:
            if k in (3, 4):
                return mask, -2.0
            if k == 5:
                speck = np.zeros((H, W), bool)
                speck[0, :2] = True
                return speck, 4.0
        return mask, 4.0

    detector = FakeDetector({0: [Detection((30, 10, 50, 30), 0.9, 'dog')]})
    result = run_cli(clip, tmp_path, '--box', '0', '0', '10', '10', '--prompt', 'dog', '--min_area_px', '4',
                     segmenter=sseg.FakeSegmenter(source), detector=detector)
    s = result['summary']
    counts = [c['count'] for c in s['count_over_time']]
    assert counts == [2, 2, 2, 1, 1, 1, 2, 2]
    assert s['max_count'] == 2 and s['mean_count'] == pytest.approx(13 / 8)
    one, two = s['objects']
    assert (one['source'], one['label'], one['frames_present']) == ('manual', 'object', 8)
    assert one['mean_area_px'] == 100 and one['mean_area_frac'] == pytest.approx(100 / (W * H), rel=1e-4)
    assert (two['source'], two['label'], two['detector_score']) == ('text', 'dog', 0.9)
    assert two['frames_present'] == 5 and two['present_frames'] == [0, 1, 2, 6, 7]
    assert two['mean_area_px'] == 400
    assert s['count_meaning'] == sseg.COUNT_MEANING
    assert any('drift' in c for c in s['caveats']) and any('overlap' in c for c in s['caveats'])


def test_outputs_are_written_and_read_back(clip, tmp_path):
    def source(k, frame, prompt):
        mask = np.zeros((H, W), bool)
        mask[k:k + 5, 2 * k:2 * k + 7] = True  # moves every frame
        return mask, 1.0

    result = run_cli(clip, tmp_path, '--point', '3', '3', '1', '--save_video', segmenter=sseg.FakeSegmenter(source))
    vdir = result['out_dir']
    assert vdir == tmp_path / 'o' / 'walk'
    data = sseg.read_masks(vdir / 'masks.npz')
    assert data['frames'] == list(range(8)) and data['object_ids'] == [1] and (data['height'], data['width']) == (H, W)
    for k in range(8):
        assert np.array_equal(data['masks'][(k, 1)], source(k, None, None)[0])
    with (vdir / 'mask_stats.csv').open(newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == list(sseg.STATS_COLUMNS)
    assert [int(r['frame']) for r in rows] == list(range(8))
    assert float(rows[3]['time_s']) == pytest.approx(0.3) and int(rows[3]['area_px']) == 35 and rows[3]['present'] == '1'
    summary = json.loads((vdir / 'summary.json').read_text(encoding='utf-8'))
    assert summary['objects'][0]['frames_present'] == 8 and summary['overlay'] == 'overlay.mp4'
    import cv2
    cap = cv2.VideoCapture(str(vdir / 'overlay.mp4'))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 8
    cap.release()


def test_args_record_round_trips_to_the_same_command(clip, tmp_path):
    run_cli(clip, tmp_path, '--point', '3', '4', '1', '--point', '9', '9', '0', '--box', '1', '1', '30', '30',
            '--every_n_frames', '2', '--max_frames', '3', '--min_area_px', '5')
    record = json.loads((tmp_path / 'o' / 'walk' / 'segment_args.json').read_text(encoding='utf-8'))
    for key in ('transformers', 'model_snapshot', 'model_licence', 'created', 'command'):
        assert key in record
    assert record['model'] == sseg.DEFAULT_SAM_MODEL and record['model_licence'] == 'Apache-2.0'
    argv = ['--video', record['video'], '--out', record['out'], '--every_n_frames', str(record['every_n_frames']),
            '--max_frames', str(record['max_frames']), '--min_area_px', str(record['min_area_px']),
            '--box', *map(str, record['box'])]
    for x, y, lab in record['point']:
        argv += ['--point', str(x), str(y), str(lab)]
    again = parse(argv)
    assert again.point == record['point'] and again.box == record['box'] and again.every_n_frames == 2


def test_words_become_one_object_per_box_after_nms_and_the_cap(clip, tmp_path, capsys):
    detector = FakeDetector({0: [Detection((0, 0, 20, 20), 0.9, 'dog'), Detection((1, 1, 20, 21), 0.8, 'puppy'),
                                 Detection((30, 5, 50, 40), 0.7, 'dog'), Detection((40, 30, 60, 46), 0.6, 'dog')]})
    result = run_cli(clip, tmp_path, '--prompt', 'dog', '--prompt', 'puppy', '--detector', 'owlv2',
                     '--max_objects', '2', detector=detector)
    prompts = result['prompts']
    assert [(p.obj_id, p.label, p.box) for p in prompts] == [(1, 'dog', (0.0, 0.0, 20.0, 20.0)),
                                                             (2, 'dog', (30.0, 5.0, 50.0, 40.0))]
    assert detector.calls == [[0]]  # the detector looked at the prompt frame only
    assert 'starting from 2 object(s)' in capsys.readouterr().out


def test_manual_prompt_and_words_together(clip, tmp_path):
    detector = FakeDetector({4: [Detection((30, 5, 50, 40), 0.7, 'cat')]})
    result = run_cli(clip, tmp_path, '--point', '5', '5', '1', '--prompt', 'cat', '--detector', 'owlv2',
                     '--prompt_frame', '4', detector=detector)
    assert [(p.obj_id, p.source) for p in result['prompts']] == [(1, 'manual'), (2, 'text')]
    assert detector.calls == [[4]]


def test_words_that_find_nothing_give_an_empty_result_not_a_crash(clip, tmp_path):
    result = segment.main(['--video', str(clip), '--out', str(tmp_path / 'o'), '--prompt', 'unicorn', '--detector',
                           'owlv2'], detector=FakeDetector({}))
    s = result['summary']
    assert s['objects'] == [] and s['max_count'] == 0
    assert 'found nothing for unicorn' in s['no_objects_message']
    assert (result['out_dir'] / 'masks.npz').is_file()


def test_text_prompts_helper_keeps_the_best_boxes():
    dets = [Detection((0, 0, 10, 10), 0.5, 'a'), Detection((0, 0, 10, 10), 0.9, 'b'), Detection((20, 20, 30, 30), 0.7, 'a')]
    found = sseg.text_prompts(dets, 0.5, 5, first_id=3)
    assert [(p.obj_id, p.label, p.score) for p in found] == [(3, 'b', 0.9), (4, 'a', 0.7)]
    assert len(sseg.text_prompts(dets, 1.0, 5)) == 3  # NMS off


# --------------------------------------------------------------------------- the real SAM 2 adapter, tiny random config

def tiny_sam2(seed: int = 0):
    """A real Sam2VideoModel with random weights, small enough for CPU. Notes on this transformers version: the
    memory attention's key/value width is fixed at 64 (memory_encoder_output_channels must be 64), the object pointer
    is split into mem_dim chunks (hidden sizes must be a multiple of 64 above it), and a dict mask_decoder_config is
    built as a prompt-encoder config, so config objects are passed."""
    torch = pytest.importorskip('torch')
    tr = pytest.importorskip('transformers')
    if not hasattr(tr, 'Sam2VideoModel'):
        pytest.skip('this transformers has no Sam2VideoModel')
    from transformers import Sam2VideoConfig, Sam2VideoModel, Sam2VideoProcessor
    from transformers.models.sam2.image_processing_sam2 import Sam2ImageProcessor
    from transformers.models.sam2_video.configuration_sam2_video import (Sam2VideoMaskDecoderConfig,
                                                                         Sam2VideoPromptEncoderConfig)
    from transformers.models.sam2_video.video_processing_sam2_video import Sam2VideoVideoProcessor
    s = 128
    cfg = Sam2VideoConfig(
        vision_config=dict(model_type='sam2_vision_model',
                           backbone_config=dict(model_type='sam2_hiera_det_model', hidden_size=16, num_attention_heads=1,
                                                blocks_per_stage=[1, 1, 2, 1], embed_dim_per_stage=[16, 32, 64, 128],
                                                num_attention_heads_per_stage=[1, 1, 1, 1],
                                                window_size_per_stage=[4, 4, 4, 4], global_attention_blocks=[3],
                                                image_size=[s, s], window_positional_embedding_background_size=[2, 2]),
                           backbone_channel_list=[128, 64, 32, 16],
                           backbone_feature_sizes=[[s // 4, s // 4], [s // 8, s // 8], [s // 16, s // 16]],
                           fpn_hidden_size=128),
        prompt_encoder_config=Sam2VideoPromptEncoderConfig(hidden_size=128, image_size=s, patch_size=16),
        mask_decoder_config=Sam2VideoMaskDecoderConfig(hidden_size=128, mlp_dim=64, num_attention_heads=2,
                                                       iou_head_hidden_dim=32),
        image_size=s, memory_attention_hidden_size=128, memory_attention_num_layers=1,
        memory_attention_feed_forward_hidden_size=64, memory_attention_rope_feat_sizes=[s // 16, s // 16],
        memory_encoder_hidden_size=128, memory_encoder_output_channels=64, mask_downsampler_embed_dim=128,
        memory_fuser_embed_dim=128, memory_fuser_intermediate_dim=64, num_maskmem=3, max_object_pointers_in_encoder=4)
    torch.manual_seed(seed)
    model = Sam2VideoModel(cfg).eval()
    processor = Sam2VideoProcessor(Sam2ImageProcessor(size={'height': s, 'width': s}, mask_size={'height': s // 4, 'width': s // 4}),
                                   Sam2VideoVideoProcessor(size={'height': s, 'width': s}))
    return model, processor


def textured_frames(n: int = 14, seed: int = 1):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    return [np.roll(base, shift=2 * i, axis=1) for i in range(n)]


PROMPTS = [sseg.ObjectPrompt(1, ((20.0, 20.0, 1), (50.0, 40.0, 0))), sseg.ObjectPrompt(2, (), (30.0, 5.0, 60.0, 30.0))]


def stream(segmenter, frames):
    segmenter.start(W, H, PROMPTS)
    out, sizes = [], []
    for k, frame in enumerate(frames):
        out.append(segmenter.step(frame, k))
        sizes.append(segmenter.state_size())
    return out, sizes


def test_tiny_real_sam2_pruned_and_unpruned_masks_are_identical_and_pruned_state_stays_flat():
    model, processor = tiny_sam2()
    frames = textured_frames()
    pruned, pruned_sizes = stream(sseg.Sam2Segmenter(model, processor, 'cpu', prune=True, model_id='tiny-random'), frames)
    full, full_sizes = stream(sseg.Sam2Segmenter(model, processor, 'cpu', prune=False, model_id='tiny-random'), frames)
    for a_frame, b_frame in zip(pruned, full):
        assert [m.obj_id for m in a_frame] == [1, 2]
        for a, b in zip(a_frame, b_frame):
            assert a.mask.shape == (H, W) and a.mask.dtype == bool  # upscaled to the video resolution
            assert np.array_equal(a.mask, b.mask)
            assert a.score == pytest.approx(b.score, abs=1e-5)
    window = sseg.memory_window(model)
    assert window == 3
    assert pruned_sizes[-1] == pruned_sizes[window + 2]  # flat once the window is full
    assert pruned_sizes[-1]['frames'] == 1 and pruned_sizes[-1]['non_cond_outputs'] <= 2 * window
    assert full_sizes[-1]['frames'] == len(frames) and full_sizes[-1]['non_cond_outputs'] == 2 * (len(frames) - 1)


def test_tiny_real_sam2_through_the_cli_pipeline(clip, tmp_path):
    model, processor = tiny_sam2()
    seg = sseg.Sam2Segmenter(model, processor, 'cpu', model_id='tiny-random')
    result = segment.main(['--video', str(clip), '--out', str(tmp_path / 'o'), '--box', '5', '5', '40', '30',
                           '--point', '20', '20', '1', '--prompt_frame', '2', '--every_n_frames', '2'], segmenter=seg)
    s = result['summary']
    assert s['frames_segmented'] == 3 and s['segmenter']['name'] == 'sam2_video'
    assert s['segmenter']['dtype'] == 'torch.float32' and s['peak_gpu_gb'] is None
    data = sseg.read_masks(result['out_dir'] / 'masks.npz')
    assert data['frames'] == [2, 4, 6] and data['masks'][(2, 1)].shape == (H, W)


def test_the_smoke_script_prompt_box_is_the_red_square_it_draws(tmp_path):
    """scripts/smoke_segment.py runs on the GPU with real weights; its clip and IoU helper are checked here."""
    import importlib.util
    import cv2
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'smoke_segment.py'
    spec = importlib.util.spec_from_file_location('smoke_segment', path)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    clip, box = smoke.synthetic_clip(tmp_path / 'sq.mp4', frames=12)
    ok, frame = cv2.VideoCapture(str(clip)).read()
    assert ok
    red = (frame[:, :, 2] > 150) & (frame[:, :, 1] < 100)
    assert smoke.box_iou(red, box) > 0.9
    assert smoke.box_iou(np.zeros_like(red), box) == 0.0


# --------------------------------------------------------------------------- V-068 review fixes

def test_words_that_find_nothing_record_that_sam_did_not_run(clip, tmp_path):
    result = segment.main(['--video', str(clip), '--out', str(tmp_path / 'o'), '--prompt', 'unicorn', '--detector',
                           'owlv2'], detector=FakeDetector({}))
    saved = json.loads((result['out_dir'] / 'summary.json').read_text(encoding='utf-8'))
    assert saved['segmenter'] == {'name': 'not run', 'reason': 'no objects found to segment'}
    assert saved['model'] == 'not run (no objects found)' and saved['model_requested'] == sseg.DEFAULT_SAM_MODEL
    assert saved['model_licence'] is None and saved['peak_gpu_gb'] is None


def test_frame_times_come_from_the_decoder(clip, tmp_path, monkeypatch):
    """Times are the decoder's (CAP_PROP_POS_MSEC), so a variable-frame-rate video keeps its real times."""
    from spatial import io as sio
    frames = list(sio.iter_frames_timed(clip))
    assert [i for i, _, _ in frames] == list(range(8))
    assert [t for _, _, t in frames] == pytest.approx([i / 10 for i in range(8)], abs=0.011)
    real = sio.iter_frames_timed

    def late(video, fps=None):  # as a phone video whose frames come later than index / fps
        for i, frame, t in real(video, fps):
            yield i, frame, round(t + 1.0, 4)
    monkeypatch.setattr(sio, 'iter_frames_timed', late)
    result = segment.main(['--video', str(clip), '--out', str(tmp_path / 'o'), '--box', '0', '0', '20', '20'],
                          segmenter=sseg.FakeSegmenter())
    rows = list(csv.DictReader((result['out_dir'] / 'mask_stats.csv').open(encoding='utf-8')))
    assert float(rows[0]['time_s']) == pytest.approx(1.0) and float(rows[-1]['time_s']) == pytest.approx(1.7)
    assert result['summary']['objects'][0]['first_present_s'] == pytest.approx(1.0)


def test_the_snapshot_record_says_what_it_is_and_the_loaded_commit_is_read_from_the_config(clip, tmp_path):
    from types import SimpleNamespace
    from spatial import io as sio
    result = segment.main(['--video', str(clip), '--out', str(tmp_path / 'o'), '--box', '0', '0', '20', '20'],
                          segmenter=sseg.FakeSegmenter())
    saved = json.loads((result['out_dir'] / 'segment_args.json').read_text(encoding='utf-8'))
    assert saved['model_snapshot_source'] == 'hub cache refs/main at run time'
    assert 'model_loaded_commit' in saved
    assert sio.model_snapshot_source(str(tmp_path)).startswith('local folder download metadata')
    assert sio.loaded_commit(SimpleNamespace(config=SimpleNamespace(_commit_hash='abc123'))) == 'abc123'
    assert sio.loaded_commit(SimpleNamespace(config=SimpleNamespace())) is None and sio.loaded_commit(None) is None


def test_the_smoke_script_knows_where_the_square_is_later(tmp_path):
    """V-068: the smoke run checks the mask against square_at(f) at frames 30, 90 and 150."""
    import importlib.util
    import cv2
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'smoke_segment.py'
    spec = importlib.util.spec_from_file_location('smoke_segment', path)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    clip, _ = smoke.synthetic_clip(tmp_path / 'sq.mp4')
    capture = cv2.VideoCapture(str(clip))
    try:
        for f in range(151):
            ok, frame = capture.read()
            assert ok
            if f in (30, 90, 150):
                red = (frame[:, :, 2] > 150) & (frame[:, :, 1] < 100)
                assert smoke.box_iou(red, smoke.square_at(f, 320, smoke.FRAMES)) > 0.9, f
    finally:
        capture.release()
