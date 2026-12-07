"""Segment (V1c) smoke run with the REAL SAM 2.1 weights, on the GPU. Asserts; it does not just print.

Downloads ``facebook/sam2.1-hiera-small`` (Apache-2.0, about 0.18 GB) into the Hugging Face cache on first use, so it
is not part of the unit tests. Needs CUDA: the memory check is about GPU memory.

Without ``--video`` it renders a synthetic clip (a red square moving across a grey background, 180 frames) and prompts
SAM 2 with the square's box on frame 0. Checks (review V-067 item 16):

1. the prompt-frame mask overlaps the prompt box with IoU > 0.5; on the synthetic clip the mask also overlaps
   where the square really is at frames 30, 90 and 150 with IoU > 0.5, and the square is present on >= 95% of
   the frames;
2. GPU memory stays flat: the peak after frame 150 is within 10% (+32 MB) of the peak after frame 30, because the
   session prunes its per-frame state;
3. segment_args.json records the transformers version that ran and the model snapshot hash.

Run from the repository root:
    python scripts/smoke_segment.py
    python scripts/smoke_segment.py --video clip.mp4 --box 100 80 220 200 --prompt_frame 0
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

SQUARE = 60
FRAMES = 180  # the synthetic clip's length


def square_at(frame: int, width: int, frames: int) -> tuple[int, int, int, int]:
    x = int(20 + frame * (width - SQUARE - 40) / max(1, frames - 1))
    return x, 90, x + SQUARE, 90 + SQUARE


def synthetic_clip(path: Path, frames: int = FRAMES, size=(320, 240), fps: float = 15.0) -> tuple[Path, tuple]:
    w, h = size
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    if not out.isOpened():
        raise SystemExit(f'Could not write the synthetic clip {path}.')
    for f in range(frames):
        img = np.full((h, w, 3), 170, np.uint8)
        x1, y1, x2, y2 = square_at(f, w, frames)
        cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), (0, 0, 220), -1)
        out.write(img)
    out.release()
    return path, square_at(0, w, frames)


def box_iou(mask: np.ndarray, box) -> float:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    target = np.zeros_like(mask, dtype=bool)
    target[max(0, y1):y2, max(0, x1):x2] = True
    union = np.logical_or(mask, target).sum()
    return float(np.logical_and(mask, target).sum() / union) if union else 0.0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', type=str, default=None, help='A real clip (needs --box). Default: a synthetic clip.')
    p.add_argument('--box', type=float, nargs=4, default=None, help='x1 y1 x2 y2 of the object on --prompt_frame.')
    p.add_argument('--prompt_frame', type=int, default=0)
    p.add_argument('--model', type=str, default=None, help='SAM 2 model (default: segment.py default).')
    p.add_argument('--out', type=str, default=None, help='Output folder (default: a temporary folder).')
    args = p.parse_args(argv)

    import torch
    if not torch.cuda.is_available():
        sys.exit('smoke_segment needs CUDA (the memory check is about GPU memory).')
    import transformers
    import segment
    from spatial.segment import DEFAULT_SAM_MODEL, Sam2Segmenter, read_masks

    out = Path(args.out or tempfile.mkdtemp(prefix='smoke_segment_'))
    out.mkdir(parents=True, exist_ok=True)
    if args.video:
        if args.box is None:
            sys.exit('--video needs --box')
        video, box = Path(args.video), tuple(args.box)
    else:
        video, box = synthetic_clip(out / 'red_square.mp4')
    model_id = args.model or DEFAULT_SAM_MODEL

    segmenter = Sam2Segmenter.from_pretrained(model_id, device='cuda')
    peaks: dict[int, float] = {}
    step = segmenter.step

    def measured_step(*a, **kw):
        result = step(*a, **kw)
        torch.cuda.synchronize()
        peaks[len(peaks)] = torch.cuda.max_memory_allocated() / 1024 ** 2
        return result
    segmenter.step = measured_step
    torch.cuda.reset_peak_memory_stats()

    record = segment.main(['--video', str(video), '--out', str(out / 'segment'), '--box', *(f'{v:g}' for v in box),
                           '--prompt_frame', str(args.prompt_frame), '--model', model_id, '--device', 'cuda',
                           '--save_video'], segmenter=segmenter)
    vdir = Path(record['out_dir'])

    # 1. the prompt-frame mask matches the box
    masks = read_masks(vdir / 'masks.npz')
    mask = masks['masks'].get((args.prompt_frame, 1))
    assert mask is not None, f'no mask for object 1 on the prompt frame {args.prompt_frame}'
    iou = box_iou(mask, box)
    print(f'[smoke_segment] prompt-frame mask IoU with the box: {iou:.3f}')
    assert iou > 0.5, f'prompt-frame mask IoU {iou:.3f} <= 0.5'

    summary = json.loads((vdir / 'summary.json').read_text(encoding='utf-8'))
    if not args.video:
        # 1b. the mask follows the square: IoU with where it really is, later in the clip, and present nearly always
        width = masks['width']
        for f in (30, 90, 150):
            later = masks['masks'].get((f, 1))
            assert later is not None, f'no mask for object 1 on frame {f}'
            iou_f = box_iou(later, square_at(f, width, FRAMES))
            print(f'[smoke_segment] frame {f}: mask IoU with the square {iou_f:.3f}')
            assert iou_f > 0.5, f'frame {f}: mask IoU with the square {iou_f:.3f} <= 0.5 (the mask did not follow it)'
        obj = summary['objects'][0]
        share = obj['frames_present'] / max(1, obj['frames_segmented'])
        print(f"[smoke_segment] present on {obj['frames_present']} of {obj['frames_segmented']} frames ({share:.1%})")
        assert share >= 0.95, f'the square is present on only {share:.1%} of the frames (< 95%)'

    # 2. flat GPU memory
    if len(peaks) > 150:
        at30, at150 = peaks[30], peaks[150]
        print(f'[smoke_segment] peak GPU memory after frame 30: {at30:.0f} MB, after frame 150: {at150:.0f} MB')
        assert at150 <= at30 * 1.10 + 32, f'GPU memory grew: {at30:.0f} MB at frame 30 -> {at150:.0f} MB at frame 150'
    else:
        print(f'[smoke_segment] only {len(peaks)} frames segmented; the frame-150 memory check needs more')
        assert args.video, 'the synthetic clip must give more than 150 frames'
    sizes = record.get('state_sizes') or []
    if len(sizes) > 150:
        print(f'[smoke_segment] session state at frame 30: {sizes[30]}, at frame 150: {sizes[150]}')
        assert sizes[150] == sizes[30], 'the session state kept growing: pruning did not hold it flat'

    # 3. the records
    saved = json.loads((vdir / 'segment_args.json').read_text(encoding='utf-8'))
    print(f"[smoke_segment] transformers {saved.get('transformers')}, model snapshot {saved.get('model_snapshot')}")
    assert saved.get('transformers') == transformers.__version__, 'segment_args.json has the wrong transformers version'
    assert saved.get('model_snapshot'), 'segment_args.json has no model snapshot hash'
    loaded = saved.get('model_loaded_commit')
    print(f"[smoke_segment] snapshot source: {saved.get('model_snapshot_source')}; loaded config commit: {loaded}")
    if loaded:
        assert loaded == saved['model_snapshot'], f"loaded commit {loaded} != recorded snapshot {saved['model_snapshot']}"
    print(f"[smoke_segment] {summary.get('frames_segmented')} frames; object 1 present on "
          f"{summary['objects'][0]['frames_present']}; peak {summary.get('peak_gpu_gb')} GB; outputs in {vdir}")
    print('SMOKE SEGMENT PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
