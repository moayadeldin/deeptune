"""Ask (V1d) smoke run with the REAL Qwen3.5 weights. Asserts; it does not just print.

Uses the local folder under DEEPTUNE_LOCAL_MODELS (default ~/.deeptune/models/Qwen3.5-2B / -0.8B) when it
is complete, else downloads from Hugging Face (Apache-2.0; about 4.6 GB for 2B, 1.8 GB for 0.8B). Not part of the
unit tests. Uses the GPU when present.

Without ``--video`` it renders a synthetic clip whose answer depends on time: a large square on a white background
that is red for the first 5 s and blue for the last 5 s. It asks the colour at the end (expects "blue") and at the
start (expects "red"), so a model that ignores the frame times, or sees only some of the frames, fails. Checks
(reviews V-067 item 16 and V-068):

1. the expanded prompt carries the ``<t seconds>`` the processor should write: index / fps averaged over each frame
   pair, for exactly the frames sampled (so nothing was resampled), and the video grid has one patch per pair;
2. generation ended on an end-of-sequence token (a final answer, not one cut off at the token limit);
3. the known answers ("blue" at the end, "red" at the start; or ``--expect`` with ``--video``);
4. the records: ``"kind": "model_output"``, the label, the evidence files, the transformers version and the model
   snapshot hash (and the loaded config's commit, when transformers records one, equals it).

``--force_fallback`` makes the first model's memory pre-check fail, so the fallback path (release, then the smaller
model) runs once on the real GPU; the run must then say the fallback answered.

Run from the repository root:
    python scripts/smoke_ask.py                                   # 2B on a GPU (0.8B if it does not fit)
    python scripts/smoke_ask.py --model Qwen3.5-0.8B
    python scripts/smoke_ask.py --force_fallback                  # 2B refused by the pre-check, 0.8B answers
    python scripts/smoke_ask.py --video kitchen.mp4 --question "What is on the table?" --expect cup
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

SWITCH_S = 5.0  # the square turns from red to blue here
QUESTIONS = (
    ('What colour is the large square at the end of the video? Answer with one word.', 'blue'),
    ('What colour is the large square at the start of the video? Answer with one word.', 'red'),
)


def synthetic_clip(path: Path, seconds: float = 10.0, fps: float = 10.0, size=(320, 240),
                   switch_s: float = SWITCH_S) -> Path:
    """A large square, red (BGR 0,0,230) before ``switch_s`` and blue (BGR 230,0,0) from it on, on white."""
    w, h = size
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    if not out.isOpened():
        raise SystemExit(f'Could not write the synthetic clip {path}.')
    for f in range(int(seconds * fps)):
        img = np.full((h, w, 3), 255, np.uint8)
        x = 60 + (f % 20)  # a small drift, so frames differ
        colour = (0, 0, 230) if f / fps < switch_s else (230, 0, 0)
        cv2.rectangle(img, (x, 50), (x + 160, 190), colour, -1)
        out.write(img)
    out.release()
    return path


def check_record(record: dict, expect, transformers_version: str, label: str, small_model: str | None) -> None:
    from spatial import ask as sask
    vdir = Path(record['out_dir'])
    print(f"[smoke_ask] model {record['model']} on {record['device']}; fallback used: {record['fallback_used']} "
          f"{record['fallback_reason']}")
    print(f"[smoke_ask] Q: {record['question']}")
    print(f"[smoke_ask] answer: {record['raw_answer']!r}; peak GPU {record['peak_gpu_gb']} GB; grid "
          f"{record['video_grid_thw']}, {record['video_tokens']} video tokens "
          f"({record['tokens_per_pair_effective']} per pair), {record['generated_tokens']} new")
    assert not record['error'], record['error']
    if small_model is not None:
        assert record['fallback_used'] and 'forced by --force_fallback' in record['fallback_reason'], \
            'the fallback did not answer'
        assert sask.model_size(record['model']) == sask.SMALL, f"{record['model']} answered, not the small model"

    # 1. the processor's own timestamps, for exactly our frames
    indices = [f['frame'] for f in record['frames']]
    fps = record['sampling']['fps']
    expected = [round(t, 1) for t in sask.processor_timestamps(indices, fps)]
    got = record['prompt_timestamps_s']
    print(f'[smoke_ask] <t seconds> in the expanded prompt: {got}')
    assert len(got) == len(indices) // 2, f'{len(got)} timestamps for {len(indices)} frames: the processor resampled'
    assert np.allclose(got, expected, atol=0.051), f'prompt timestamps {got} != expected {expected}'
    grid_t = sum(t for t, _, _ in record['video_grid_thw'])
    assert grid_t == len(indices) // 2, f'grid T {grid_t} != {len(indices) // 2} frame pairs'

    # 2. a final answer
    assert record['final_answer'] is True, f"no final answer (generation did not end on EOS): {record['raw_answer']!r}"

    # 3. the known answer
    if expect:
        assert expect.lower() in record['answer'].lower(), f"expected {expect!r} in the answer {record['answer']!r}"

    # 4. the records
    saved = json.loads((vdir / 'answer.json').read_text(encoding='utf-8'))
    assert saved['kind'] == 'model_output' and saved['label'] == label
    assert (vdir / 'frames' / 'contact_sheet.jpg').is_file() and all((vdir / f['file']).is_file() for f in saved['frames'])
    args_saved = json.loads((vdir / 'ask_args.json').read_text(encoding='utf-8'))
    print(f"[smoke_ask] transformers {args_saved.get('transformers')}, model snapshot {args_saved.get('model_snapshot')} "
          f"({args_saved.get('model_snapshot_source')}); answered by {args_saved.get('answered_by')}, loaded commit "
          f"{args_saved.get('answered_by_loaded_commit')}")
    assert args_saved.get('transformers') == transformers_version, 'ask_args.json has the wrong transformers version'
    assert args_saved.get('model_snapshot'), 'ask_args.json has no model snapshot hash'
    loaded = args_saved.get('answered_by_loaded_commit')
    if loaded and args_saved.get('answered_by') == args_saved.get('model_resolved'):
        assert loaded == args_saved['model_snapshot'], f"loaded commit {loaded} != snapshot {args_saved['model_snapshot']}"
    for warning in record['warnings']:
        print(f'[smoke_ask] warning: {warning}')
    print(f'[smoke_ask] outputs in {vdir}')


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', type=str, default=None, help='A real clip. Default: the synthetic red-then-blue clip.')
    p.add_argument('--question', type=str, default=None, help='Question for --video (the synthetic clip has its own).')
    p.add_argument('--expect', type=str, default=None, help='A word the answer about --video must contain.')
    p.add_argument('--model', type=str, default=None, help='Qwen3.5-2B or Qwen3.5-0.8B (default: ask.py default).')
    p.add_argument('--num_frames', type=int, default=16)
    p.add_argument('--force_fallback', action='store_true',
                   help='Fail the first model\'s memory pre-check, so the fallback model answers.')
    p.add_argument('--out', type=str, default=None, help='Output folder (default: a temporary folder).')
    args = p.parse_args(argv)
    if args.video and not args.question:
        p.error('--video needs --question')

    import transformers
    import ask
    from spatial import ask as sask
    from spatial.detect import pick_device

    out = Path(args.out or tempfile.mkdtemp(prefix='smoke_ask_'))
    out.mkdir(parents=True, exist_ok=True)
    if args.video:
        video, questions = Path(args.video), [(args.question, args.expect)]
    else:
        video, questions = synthetic_clip(out / 'red_then_blue.mp4'), list(QUESTIONS)
    device = pick_device('auto')
    factory, small = None, None
    if args.force_fallback:
        if not device.startswith('cuda') or sask.model_size(args.model or sask.LARGE) != sask.LARGE:
            p.error('--force_fallback needs a GPU and Qwen3.5-2B first (its fallback is Qwen3.5-0.8B)')
        small = sask.SMALL
        refused: list = []

        def factory(model):
            answerer = sask.QwenAnswerer(model, device)
            if not refused:
                refused.append(model)
                answerer.precheck = lambda: (False, 'forced by --force_fallback')
            return answerer

    for n, (question, expect) in enumerate(questions):
        if factory is not None:
            refused.clear()  # each question refuses its own first model
        argv = ['--video', str(video), '--question', question, '--out', str(out / f'ask{n}'),
                '--num_frames', str(args.num_frames)]
        if args.model:
            argv += ['--model', args.model]
        record = ask.main(argv, answerer_factory=factory)
        check_record(record, expect, transformers.__version__, sask.LABEL, small)
    print('SMOKE ASK PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
