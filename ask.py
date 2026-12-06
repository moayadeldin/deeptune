"""Ask a local vision-language model a question about a video (Analyse Video step V1d).

Examples::

    python ask.py --video kitchen.mp4 --question "What is the person cooking?" --out runs/ask
    python ask.py --video match.mp4 --question "Which team scores?" --start_s 60 --end_s 90 --num_frames 24 --out runs/ask

The model (Qwen3.5-2B by default on a GPU, Qwen3.5-0.8B on the CPU; Apache-2.0) sees ``--num_frames`` frames as pairs
spread evenly over the video or the ``--start_s``/``--end_s`` window (see ``spatial/ask.py``) and answers in words.
The answer is **model output, not a measured result**: it can be wrong or invented. For "how many" questions use
Track, which counts objects with a detector and a tracker.

GPU memory: before loading, the free GPU memory is checked against the model's weights plus headroom and the process is
capped to what is free. If the 2B model does not fit, or runs out of memory, the 0.8B model answers instead and the
result says so. A successful answer whose peak was above ``--max_gpu_gb`` is kept, with a warning.

Writes ``<out>/<video stem>/``: ``answer.json`` (``"kind": "model_output"``, the question, the answer, the model and
its licence, the frames the model saw with their times, sampling, tokens, peak GPU memory, fallback, warnings),
``frames/NN_tSSSS.SSs.jpg`` and ``frames/contact_sheet.jpg`` (the evidence) and ``ask_args.json``.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

from spatial import io as sio
from spatial.ask import (HUB_MODELS, KIND, LABEL, LARGE, LICENCE, SMALL, QwenAnswerer, ask_with_fallback,
                         build_prompt, frame_max_side, is_how_many, model_size, processor_timestamps, read_frames,
                         resolve_model, sample_pairs, save_evidence)

NO_FINAL_ANSWER = 'No final answer: the model was cut off at the token limit before it finished.'
HOW_MANY_HINT = ('For "how many" questions, use Find, track and count: it counts objects with a detector and a '
                 'tracker. This model only estimates from a few frames.')


def tokens_per_pair(result) -> float | None:
    """Vision tokens the model got per frame pair (video_tokens / temporal patches), or None when unknown."""
    if result is None or not result.video_tokens or not result.video_grid_thw:
        return None
    pairs = sum(int(t) for t, _, _ in result.video_grid_thw)
    return result.video_tokens / pairs if pairs else None


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='ask.py', description='Ask a local vision-language model (Qwen3.5) a question '
                                                            'about a video. The answer is model output, not a '
                                                            'measured result.')
    p.add_argument('--video', type=str, required=True, help='Path to one video file.')
    p.add_argument('--question', type=str, required=True, help='The question, in words.')
    p.add_argument('--out', type=str, required=True, help='Output folder (results go to <out>/<video stem>/).')
    p.add_argument('--model', type=str, default=None,
                   help=f'{LARGE} or {SMALL} (a complete local folder under DEEPTUNE_LOCAL_MODELS is used when there, '
                        'else the Hugging Face download), or any Hugging Face id or folder of a Qwen3.5 model. '
                        f'Default: {LARGE} on a GPU, {SMALL} on the CPU.')
    p.add_argument('--fallback_model', type=str, default=None,
                   help=f'Model that answers when the first one does not fit in GPU memory. Default: {SMALL} after '
                        f'{LARGE}; "none" turns the fallback off.')
    p.add_argument('--num_frames', type=int, default=16,
                   help='Frames the model sees, as pairs (default 16 = 8 pairs). Must be even.')
    p.add_argument('--pair_gap_s', type=float, default=0.5,
                   help='Seconds between the two frames of a pair (default 0.5).')
    p.add_argument('--start_s', type=float, default=None, help='Look only from this time on (seconds).')
    p.add_argument('--end_s', type=float, default=None, help='Look only up to this time (seconds).')
    p.add_argument('--frame_tokens', type=int, default=256,
                   help='Vision tokens per frame pair; sets the resolution the model sees (default 256, about '
                        '512x512 for a square frame).')
    p.add_argument('--max_new_tokens', type=int, default=256, help='Longest answer, in tokens (default 256).')
    p.add_argument('--device', type=str, default='auto', help='auto (CUDA if available), cpu or cuda[:N].')
    p.add_argument('--max_gpu_gb', type=float, default=5.5,
                   help='Warn when the peak GPU memory is above this many GB (default 5.5). The answer is kept.')
    p.add_argument('--allow_large_on_cpu', action='store_true',
                   help=f'Allow {LARGE} on the CPU (slow, and about 9 GB of RAM in float32).')
    return p


def resolve_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Check everything that needs no video, no torch and no weights."""
    args.question = ' '.join(str(args.question).split())
    if not args.question:
        parser.error('--question must not be blank')
    if args.num_frames < 2 or args.num_frames % 2:
        parser.error('--num_frames must be an even number >= 2 (the model reads frames in pairs)')
    if args.num_frames > 64:
        parser.error('--num_frames must be at most 64')
    if args.pair_gap_s <= 0:
        parser.error('--pair_gap_s must be > 0')
    for name in ('start_s', 'end_s'):
        v = getattr(args, name)
        if v is not None and v < 0:
            parser.error(f'--{name} must be >= 0')
    if args.start_s is not None and args.end_s is not None and args.end_s <= args.start_s:
        parser.error('--end_s must be after --start_s')
    if args.frame_tokens < 16:
        parser.error('--frame_tokens must be >= 16')
    if args.max_new_tokens < 1:
        parser.error('--max_new_tokens must be >= 1')
    if args.max_gpu_gb <= 0:
        parser.error('--max_gpu_gb must be > 0')
    return args


def choose_models(args: argparse.Namespace, device: str, parser: argparse.ArgumentParser) -> tuple[str, str | None]:
    """(first model, fallback or None) for this device. On the CPU the 2B model is refused unless allowed."""
    on_cpu = not device.startswith('cuda')
    requested = args.model or (SMALL if on_cpu else LARGE)
    if on_cpu and model_size(requested) == LARGE and not args.allow_large_on_cpu:
        parser.error(f'{requested} is too slow and large for the CPU; use {SMALL}, a GPU, or --allow_large_on_cpu')
    primary = resolve_model(requested)
    if args.fallback_model is not None:
        fallback = None if args.fallback_model.lower() == 'none' else resolve_model(args.fallback_model)
    else:
        fallback = resolve_model(SMALL) if model_size(requested) == LARGE else None
    return primary, fallback


def save_ask_args(args, vdir: Path, primary: str, fallback, device: str, started: float,
                  answerer: dict | None = None) -> Path:
    """``answerer`` is the describe() of the model that answered (with the commit its loaded config records)."""
    record = {**vars(args), 'device_resolved': device, 'model_resolved': primary, 'fallback_resolved': fallback,
              'model_snapshot': sio.model_snapshot(primary),
              'model_snapshot_source': sio.model_snapshot_source(primary),
              'answered_by': (answerer or {}).get('model_id'),
              'answered_by_loaded_commit': (answerer or {}).get('loaded_commit'),
              'fallback_snapshot': sio.model_snapshot(fallback) if fallback else None,
              'licence': LICENCE, 'transformers': sio.library_version('transformers'),
              'torch': sio.library_version('torch'), 'seconds': round(time.monotonic() - started, 2),
              'created': datetime.now().isoformat(timespec='seconds'), 'python': platform.python_version(),
              'command': sys.argv}
    return sio.write_json(vdir / 'ask_args.json', record)


def main(argv=None, answerer_factory=None) -> dict:
    """Run the CLI and return the answer record (also written to answer.json) plus ``out_dir``.

    ``answerer_factory(model_id) -> Answerer`` lets tests pass fakes instead of loading weights. Argument problems
    exit through ``parser.error`` before any weights load."""
    started = time.monotonic()
    parser = get_parser()
    args = resolve_args(parser.parse_args(argv), parser)
    video = Path(args.video)
    if not video.is_file():
        parser.error(f'video not found: {args.video}')
    try:
        info = sio.video_info(video)
    except ValueError as exc:
        parser.error(str(exc))
    total = info.num_frames or sum(1 for _ in sio.iter_frames(video))
    try:
        plan = sample_pairs(total, info.fps, args.num_frames, args.start_s, args.end_s, args.pair_gap_s)
    except ValueError as exc:
        parser.error(str(exc))
    from spatial.detect import pick_device
    device = pick_device(args.device)
    primary, fallback = choose_models(args, device, parser)
    vdir = Path(args.out) / video.stem
    vdir.mkdir(parents=True, exist_ok=True)

    try:
        frames, times = read_frames(video, plan.indices, max_side=frame_max_side(args.frame_tokens))
    except ValueError as exc:
        parser.error(f'{exc}. Try --end_s inside the part of the video that plays.')
    evidence = save_evidence(vdir, frames, plan.indices, times)
    metadata = {'fps': float(info.fps), 'frames_indices': list(plan.indices), 'total_num_frames': int(total)}
    print(f'[ask] {len(plan.indices)} frames ({plan.positions} pairs, {plan.density_text()}) from '
          f'{plan.start_frame / info.fps:.1f}-{plan.end_frame / info.fps:.1f} s; asking {primary}', flush=True)
    factory = answerer_factory or (lambda model: QwenAnswerer(model, device, args.frame_tokens))
    outcome = ask_with_fallback(factory, primary, fallback, frames, metadata, build_prompt(args.question),
                                args.max_new_tokens, args.max_gpu_gb)

    pair_times = processor_timestamps(plan.indices, info.fps)
    decoded_pairs = [(times[2 * i] + times[2 * i + 1]) / 2 for i in range(len(pair_times))]
    warnings = list(outcome.warnings)
    drift = max(abs(a - b) for a, b in zip(pair_times, decoded_pairs)) if pair_times else 0.0
    if drift > 0.25:
        warnings.append(f'The times the model was told (frame index / fps) differ from the decoded frame times by up '
                        f'to {drift:.2f} s; this video may have a variable frame rate.')
    result = outcome.result
    effective = tokens_per_pair(result)
    if effective is not None and effective > 1.1 * args.frame_tokens:
        warnings.append(f'The processor used about {effective:.0f} vision tokens per frame pair, not the '
                        f'{args.frame_tokens} asked for: its minimum frame size sets a floor.')
    if is_how_many(args.question):
        warnings.append(HOW_MANY_HINT)
    final = bool(result and result.ended_on_eos and result.text)
    answer_text = (result.text if final else NO_FINAL_ANSWER) if result else ''
    if result is not None and not result.text and result.ended_on_eos:
        answer_text = 'No final answer: the model returned no text.'
    record = {
        'kind': KIND, 'label': LABEL, 'question': args.question, 'answer': answer_text,
        'final_answer': final, 'raw_answer': result.text if result else None,
        'model': outcome.model, 'model_requested': args.model or (SMALL if not device.startswith('cuda') else LARGE),
        'licence': LICENCE, 'answerer': outcome.answerer, 'device': device,
        'fallback_used': outcome.fallback_used, 'fallback_reason': outcome.fallback_reason,
        'frames': [{**e, 'pair': i // 2} for i, e in enumerate(evidence)],
        'contact_sheet': 'frames/contact_sheet.jpg',
        'sampling': {'num_frames': len(plan.indices), 'pairs': plan.positions, 'pair_gap_frames': plan.gap_frames,
                     'window_s': [round(plan.start_frame / info.fps, 3), round(plan.end_frame / info.fps, 3)],
                     'seconds_per_pair': round(plan.seconds_per_pair, 3), 'density': plan.density_text(),
                     'fps': info.fps, 'total_frames': total},
        'processor_timestamps_s': [round(t, 3) for t in pair_times],
        'prompt_timestamps_s': result.prompt_timestamps if result else [],
        'video_grid_thw': result.video_grid_thw if result else None,
        'video_tokens': result.video_tokens if result else None,
        'tokens_per_pair_requested': args.frame_tokens,
        'tokens_per_pair_effective': None if effective is None else round(effective, 1),
        'generated_tokens': result.generated_tokens if result else None,
        'decoding': 'greedy (do_sample=False), thinking off (enable_thinking=False)',
        'max_new_tokens': args.max_new_tokens,
        'peak_gpu_gb': result.peak_gpu_gb if result else None, 'gpu_budget_gb': args.max_gpu_gb,
        'warnings': warnings, 'error': outcome.error,
        'seconds': round(time.monotonic() - started, 2), 'video': video.name,
    }
    sio.write_json(vdir / 'answer.json', record)
    save_ask_args(args, vdir, primary, fallback, device, started, outcome.answerer)
    if outcome.error:
        print(f'[ask] FAILED: {outcome.error}', file=sys.stderr, flush=True)
    else:
        if outcome.fallback_used:
            print(f'[ask] fallback: {outcome.fallback_reason}; {outcome.model} answered', flush=True)
        print(f'[ask] answer ({LABEL}): {answer_text}', flush=True)
    print(f'[ask] wrote {vdir}', flush=True)
    return {**record, 'out_dir': vdir}


def cli(argv=None) -> int:
    """Process exit code: 0 with an answer, 1 when no model could answer (argument errors exit with 2)."""
    return 1 if main(argv)['error'] else 0


if __name__ == '__main__':
    sys.exit(cli())
