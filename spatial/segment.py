"""Video object segmentation with SAM 2.1 (V1c): masks that follow prompted objects through a video.

Model: ``facebook/sam2.1-hiera-small`` (Ravi et al., "SAM 2: Segment Anything in Images and Videos", 2024; Apache-2.0)
through ``transformers.Sam2VideoModel`` in **streaming mode**: frames are decoded one at a time, preprocessed one at a
time (``processor(images=frame)``) and handed to ``model(session, frame_idx=k, frame=pixels)``. The whole video is
never preprocessed at once (at 1024x1024 float32 that is more than 3.8 GB for 300 frames).

Two frame numberings
--------------------
SAM 2 sees only the sampled frames, from the prompt frame on: its *session index* ``k`` is 0 on the prompt frame and
counts sampled frames after it. With ``every_n_frames = n`` the *video frame index* is ``prompt_frame + k * n``.
:class:`FrameMap` converts both ways; a prompt frame that is not sampled is refused. Propagation runs forward only.

Memory
------
The session keeps frames and per-frame outputs; on a long video both grow without bound. :func:`prune_session`
drops what SAM 2 can no longer read after each frame: preprocessed frames before the current one, non-conditioning
outputs older than the memory window (``max(num_maskmem, max_object_pointers_in_encoder) - 1`` frames), their
full-resolution mask logits, and old tracking flags. tests/test_segment.py checks that pruned and unpruned runs give
identical masks and that the pruned state stays flat.

Interface
---------
A :class:`Segmenter` gets ``start(width, height, prompts)`` once, then ``step(frame_rgb, k)`` per sampled frame and
returns one :class:`ObjectMask` per prompted object. :class:`FakeSegmenter` scripts masks for tests;
:class:`Sam2Segmenter` is the real model. torch and transformers are imported lazily, so this module is safe to import
in the GUI process.

Mask files
----------
``masks.npz`` holds row-major run-length encodings (:func:`rle_encode`, first run = background) of each object's mask
on each segmented frame: ``frames`` (video frame index, int64 [K]), ``object_ids`` (int64 [M]), ``height``, ``width``,
``counts`` (uint32, every run of every mask, concatenated) and ``offsets`` (int64 [K, M, 2]: start and length of that
mask's runs in ``counts``). :func:`read_masks` gives back boolean masks.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

DEFAULT_SAM_MODEL = 'facebook/sam2.1-hiera-small'
SAM_LICENCES = {
    'facebook/sam2.1-hiera-tiny': 'Apache-2.0', 'facebook/sam2.1-hiera-small': 'Apache-2.0',
    'facebook/sam2.1-hiera-base-plus': 'Apache-2.0', 'facebook/sam2.1-hiera-large': 'Apache-2.0',
}
COUNT_MEANING = 'number of prompted objects visible on the frame, not a count of objects in the scene'
CAVEATS = (
    'Objects come only from the prompts on the prompt frame; SAM 2 does not find new objects later.',
    'An object\'s identity can drift to a look-alike without notice.',
    'Masks of different objects may overlap.',
    'Propagation runs forward only, from the prompt frame to the end; earlier frames are not segmented.',
)
STRIDE_WARNING = ('A frames step above 1 shows SAM 2 fewer frames, so objects move further between the frames it '
                  'sees and tracking is weaker. Use 1 for masks you mean to rely on.')


# --------------------------------------------------------------------------- prompts and frame numbering

@dataclass(frozen=True)
class ObjectPrompt:
    """What one SAM 2 object starts from, on the prompt frame, in original-video pixels.

    ``points`` are ``(x, y, label)`` with label 1 (positive) or 0 (negative); ``box`` is ``(x1, y1, x2, y2)``.
    ``source`` is ``manual`` (clicks/box) or ``text`` (a detector box for ``label``)."""

    obj_id: int
    points: tuple = ()
    box: Optional[tuple] = None
    label: str = 'object'
    source: str = 'manual'
    score: Optional[float] = None

    def to_dict(self) -> dict:
        return {'object_id': self.obj_id, 'label': self.label, 'source': self.source,
                'points': [[float(x), float(y), int(lab)] for x, y, lab in self.points],
                'box_xyxy': None if self.box is None else [round(float(v), 2) for v in self.box],
                'detector_score': None if self.score is None else round(float(self.score), 4)}


def check_points_and_box(points: Sequence, box: Optional[Sequence], width: int, height: int) -> list[str]:
    """Problems with manual prompts on a ``width`` x ``height`` video (empty list = fine)."""
    problems = []
    for x, y, lab in points:
        if int(lab) not in (0, 1) or float(lab) != int(lab):
            problems.append(f'point label must be 1 (positive) or 0 (negative), got {lab}')
        if not (0 <= float(x) < width and 0 <= float(y) < height):
            problems.append(f'point ({x}, {y}) is outside the {width}x{height} video')
    if points and not any(int(lab) == 1 for _, _, lab in points) and box is None:
        problems.append('at least one positive point (label 1) or a box is needed to say which object to segment')
    if box is not None:
        x1, y1, x2, y2 = (float(v) for v in box)
        if not (x2 > x1 and y2 > y1):
            problems.append(f'box must have x2 > x1 and y2 > y1, got {list(box)}')
        elif x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            problems.append(f'box {list(box)} is outside the {width}x{height} video')
    return problems


def manual_prompt(points: Sequence, box: Optional[Sequence], obj_id: int = 1) -> Optional[ObjectPrompt]:
    """All manual points and the box form one object."""
    if not points and box is None:
        return None
    pts = tuple((float(x), float(y), int(lab)) for x, y, lab in points)
    return ObjectPrompt(obj_id, pts, None if box is None else tuple(float(v) for v in box), 'object', 'manual')


def text_prompts(detections: Sequence, nms_iou: float, max_objects: int, first_id: int = 1) -> list[ObjectPrompt]:
    """One object per detector box: class-agnostic NMS removes duplicates (one thing found by two prompts), then the
    ``max_objects`` best boxes are kept, highest score first."""
    from spatial.detect import cross_label_suppress
    kept = cross_label_suppress(list(detections), nms_iou if nms_iou < 1 else None)[:max_objects]
    return [ObjectPrompt(first_id + i, (), tuple(float(v) for v in d.box), d.label, 'text', float(d.score))
            for i, d in enumerate(kept)]


@dataclass(frozen=True)
class FrameMap:
    """Session index k <-> video frame index, for sampled frames from the prompt frame on."""

    prompt_frame: int = 0
    every_n: int = 1

    def __post_init__(self):
        if self.every_n < 1:
            raise ValueError('every_n_frames must be >= 1')
        if self.prompt_frame < 0:
            raise ValueError('the prompt frame must be >= 0')
        if self.prompt_frame % self.every_n:
            raise ValueError(f'prompt frame {self.prompt_frame} is not one of the sampled frames (every '
                             f'{self.every_n}th frame: 0, {self.every_n}, {2 * self.every_n}, ...); choose a multiple '
                             f'of {self.every_n}')

    def to_video(self, k: int) -> int:
        if k < 0:
            raise ValueError('session index must be >= 0')
        return self.prompt_frame + k * self.every_n

    def to_session(self, frame: int) -> Optional[int]:
        """The session index of a video frame, or None if SAM 2 never sees that frame."""
        offset = frame - self.prompt_frame
        if offset < 0 or offset % self.every_n:
            return None
        return offset // self.every_n


# --------------------------------------------------------------------------- run-length encoding

def rle_encode(mask: np.ndarray) -> np.ndarray:
    """Row-major runs of a boolean mask, starting with a (possibly empty) background run."""
    flat = np.asarray(mask, dtype=bool).ravel()
    if flat.size == 0:
        return np.zeros(1, dtype=np.uint32)
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], changes, [flat.size]))
    runs = np.diff(bounds)
    if flat[0]:
        runs = np.concatenate(([0], runs))
    return runs.astype(np.uint32)


def rle_decode(runs: Sequence[int], height: int, width: int) -> np.ndarray:
    runs = np.asarray(runs, dtype=np.int64)
    if runs.sum() != height * width:
        raise ValueError(f'runs cover {int(runs.sum())} pixels, the mask has {height * width}')
    values = np.zeros(len(runs), dtype=bool)
    values[1::2] = True
    return np.repeat(values, runs).reshape(height, width)


class MaskWriter:
    """Collects RLE masks frame by frame (small in memory) and writes masks.npz."""

    def __init__(self, object_ids: Sequence[int], height: int, width: int):
        self.object_ids = [int(i) for i in object_ids]
        self.height, self.width = int(height), int(width)
        self.frames: list[int] = []
        self.offsets: list[list[list[int]]] = []
        self._chunks: list[np.ndarray] = []
        self._used = 0

    def add(self, frame: int, masks: dict) -> None:
        row = []
        for oid in self.object_ids:
            mask = masks.get(oid)
            runs = rle_encode(mask if mask is not None else np.zeros((self.height, self.width), bool))
            row.append([self._used, len(runs)])
            self._chunks.append(runs)
            self._used += len(runs)
        self.frames.append(int(frame))
        self.offsets.append(row)

    def write(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        counts = np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.uint32)
        offsets = np.asarray(self.offsets, dtype=np.int64).reshape(len(self.frames), len(self.object_ids), 2)
        np.savez_compressed(path, frames=np.asarray(self.frames, np.int64), object_ids=np.asarray(self.object_ids, np.int64),
                            height=np.int64(self.height), width=np.int64(self.width), counts=counts, offsets=offsets)
        return path


def read_masks(path) -> dict:
    """``{"frames", "object_ids", "height", "width", "masks": {(frame, object_id): bool [H, W]}}`` from masks.npz."""
    with np.load(path) as data:
        frames, ids = data['frames'].tolist(), data['object_ids'].tolist()
        h, w = int(data['height']), int(data['width'])
        counts, offsets = data['counts'], data['offsets']
        masks = {}
        for i, f in enumerate(frames):
            for j, oid in enumerate(ids):
                start, length = offsets[i, j]
                masks[(f, oid)] = rle_decode(counts[start:start + length], h, w)
    return {'frames': frames, 'object_ids': ids, 'height': h, 'width': w, 'masks': masks}


# --------------------------------------------------------------------------- segmenters

@dataclass
class ObjectMask:
    obj_id: int
    mask: np.ndarray  # bool [H, W], original video resolution
    score: float  # SAM 2's object-score logit; > 0 means "the object is on this frame"


class Segmenter:
    """Base class: ``start`` once with the prompts of the prompt frame, then ``step`` on each sampled frame."""

    name = 'base'

    def start(self, width: int, height: int, prompts: Sequence[ObjectPrompt]) -> None:
        raise NotImplementedError

    def step(self, frame_rgb: np.ndarray, k: int) -> list[ObjectMask]:
        raise NotImplementedError

    def state_size(self) -> dict:
        """How much per-frame state the session holds (flat when pruning works)."""
        return {}

    def peak_gpu_gb(self) -> Optional[float]:
        return None

    def describe(self) -> dict:
        return {'name': self.name}


def box_mask(box, height: int, width: int) -> np.ndarray:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    mask = np.zeros((height, width), bool)
    mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
    return mask


def prompt_region(prompt: ObjectPrompt, height: int, width: int, radius: int = 4) -> np.ndarray:
    """The box, or small squares around the positive points: what FakeSegmenter returns by default."""
    if prompt.box is not None:
        return box_mask(prompt.box, height, width)
    mask = np.zeros((height, width), bool)
    for x, y, lab in prompt.points:
        if lab == 1:
            mask[max(0, int(y) - radius):int(y) + radius + 1, max(0, int(x) - radius):int(x) + radius + 1] = True
    return mask


class FakeSegmenter(Segmenter):
    """Scripted masks for tests; never looks at pixels unless ``source`` does.

    ``source(k, frame_rgb, prompt) -> (mask, score)`` or None for the default: the prompt's region on every frame with
    score 5.0. ``calls`` records the session indices it was stepped on."""

    name = 'fake'

    def __init__(self, source: Optional[Callable] = None):
        self.source = source
        self.calls: list[int] = []
        self.prompts: list[ObjectPrompt] = []
        self.size: Optional[tuple[int, int]] = None

    def start(self, width, height, prompts):
        self.size = (int(height), int(width))
        self.prompts = list(prompts)

    def step(self, frame_rgb, k):
        if self.size is None:
            raise RuntimeError('start() first')
        self.calls.append(int(k))
        h, w = self.size
        out = []
        for p in self.prompts:
            if self.source is None:
                mask, score = prompt_region(p, h, w), 5.0
            else:
                mask, score = self.source(k, frame_rgb, p)
            out.append(ObjectMask(p.obj_id, np.asarray(mask, bool), float(score)))
        return out


def memory_window(model) -> int:
    """How many past non-conditioning frames SAM 2 can still read (mask memory and object pointers)."""
    return max(int(model.num_maskmem) - 1, int(model.config.max_object_pointers_in_encoder) - 1, 1)


def prune_session(session, k: int, window: int) -> None:
    """Drop what the next frame (k + 1) cannot read; see the module docstring. Mutates ``session``."""
    if session.processed_frames:
        for old in [i for i in session.processed_frames if i < k]:
            del session.processed_frames[old]
    oldest_needed = k + 1 - window
    for outputs in session.output_dict_per_obj.values():
        non_cond = outputs['non_cond_frame_outputs']
        for old in [i for i in non_cond if i < oldest_needed]:
            del non_cond[old]
        for store in (non_cond, outputs['cond_frame_outputs']):
            if k in store:
                store[k].pop('high_res_masks', None)  # only used for the memory encoder within the same step
        if k in non_cond:
            non_cond[k].pop('pred_masks', None)  # read back only for conditioning frames
    for tracked in session.frames_tracked_per_obj.values():
        for old in [i for i in tracked if i < k]:
            del tracked[old]


def session_size(session) -> dict:
    return {'frames': len(session.processed_frames or {}),
            'non_cond_outputs': sum(len(o['non_cond_frame_outputs']) for o in session.output_dict_per_obj.values()),
            'cond_outputs': sum(len(o['cond_frame_outputs']) for o in session.output_dict_per_obj.values()),
            'tracked_flags': sum(len(t) for t in session.frames_tracked_per_obj.values())}


def pick_dtype(device: str):
    import torch
    if str(device).startswith('cuda'):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


class Sam2Segmenter(Segmenter):
    """SAM 2.1 video propagation through transformers, in streaming mode (see the module docstring).

    Frames and the memory bank stay on the CPU (``video_storage_device`` and ``inference_state_device``); inference
    runs in bf16 (fp16 without bf16 support) on CUDA and fp32 on CPU."""

    name = 'sam2_video'

    def __init__(self, model, processor, device: str = 'cpu', dtype=None, prune: bool = True,
                 model_id: str = DEFAULT_SAM_MODEL):
        self.model, self.processor = model, processor
        self.device = str(device)
        self.dtype = dtype if dtype is not None else pick_dtype(self.device)
        self.prune = prune
        self.model_id = model_id
        self.window = memory_window(model)
        self.session = None
        self.original_size: Optional[tuple[int, int]] = None
        self._prompts: list[ObjectPrompt] = []

    @classmethod
    def from_pretrained(cls, model_id: str = DEFAULT_SAM_MODEL, device: str = 'auto', **kw) -> 'Sam2Segmenter':
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        from spatial.detect import pick_device
        device = pick_device(device)
        dtype = pick_dtype(device)
        processor = Sam2VideoProcessor.from_pretrained(model_id)
        model = Sam2VideoModel.from_pretrained(model_id).to(device, dtype=dtype).eval()
        if device.startswith('cuda'):
            import torch
            torch.cuda.reset_peak_memory_stats()
        return cls(model, processor, device, dtype, model_id=model_id, **kw)

    def describe(self) -> dict:
        return {'name': self.name, 'model_id': self.model_id, 'device': self.device, 'dtype': str(self.dtype),
                'licence': SAM_LICENCES.get(self.model_id, 'see the model card'), 'pruned_memory': self.prune,
                'memory_window_frames': self.window, 'loaded_commit': _loaded_commit(self.model)}

    def start(self, width, height, prompts):
        self.original_size = (int(height), int(width))
        self._prompts = list(prompts)
        self.session = self.processor.init_video_session(
            inference_device=self.device, inference_state_device='cpu', video_storage_device='cpu', dtype=self.dtype)

    def _add_prompts(self) -> None:
        session, size = self.session, self.original_size
        for p in self._prompts:
            kw = {}
            if p.points:
                kw['input_points'] = [[[[float(x), float(y)] for x, y, _ in p.points]]]
                kw['input_labels'] = [[[int(lab) for _, _, lab in p.points]]]
            if p.box is not None:
                kw['input_boxes'] = [[[float(v) for v in p.box]]]  # placed before the points (clear_old_inputs=True)
            self.processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=[p.obj_id],
                                                           original_size=size, clear_old_inputs=True, **kw)
        # Each call marks only its own object as new; every prompted object must be initialised on frame 0.
        session.obj_with_new_inputs = [p.obj_id for p in self._prompts]

    def step(self, frame_rgb, k):
        import torch
        if self.session is None:
            raise RuntimeError('start() first')
        if not self._prompts:
            return []
        with torch.inference_mode():
            inputs = self.processor(images=frame_rgb, return_tensors='pt')
            if k == 0:
                self._add_prompts()
            out = self.model(inference_session=self.session, frame_idx=int(k),
                             frame=inputs.pixel_values[0].to(self.device, dtype=self.dtype))
            masks = self.processor.post_process_masks([out.pred_masks.float()], original_sizes=[list(self.original_size)],
                                                      binarize=False)[0]
            binary = (masks[:, 0] > 0).cpu().numpy()
            scores = out.object_score_logits.float().reshape(-1).cpu().numpy()
        if self.prune:
            prune_session(self.session, int(k), self.window)
        return [ObjectMask(int(oid), binary[i], float(scores[i])) for i, oid in enumerate(out.object_ids)]

    def state_size(self) -> dict:
        return session_size(self.session) if self.session is not None else {}

    def peak_gpu_gb(self) -> Optional[float]:
        if not self.device.startswith('cuda'):
            return None
        import torch
        return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)


# --------------------------------------------------------------------------- the run

@dataclass
class SegmentRun:
    """What :func:`segment_video` produced (also written to summary.json)."""

    summary: dict
    stats_rows: list = field(default_factory=list)
    state_sizes: list = field(default_factory=list)  # segmenter.state_size() after each frame, for memory checks


def mask_area_stats(masks: Sequence[ObjectMask], frame: int, time_s: float, labels: dict, min_area_px: int,
                    frame_pixels: int) -> list[dict]:
    rows = []
    for m in masks:
        area = int(np.count_nonzero(m.mask))
        rows.append({'frame': int(frame), 'time_s': round(time_s, 4), 'object_id': m.obj_id,
                     'label': labels.get(m.obj_id, 'object'), 'area_px': area,
                     'area_frac': round(area / frame_pixels, 6) if frame_pixels else 0.0,
                     'score_logit': round(float(m.score), 4),
                     'present': bool(m.score > 0 and area >= min_area_px)})
    return rows


STATS_COLUMNS = ('frame', 'time_s', 'object_id', 'label', 'area_px', 'area_frac', 'score_logit', 'present')


def write_stats(path, rows: Sequence[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=STATS_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({**r, 'present': int(r['present'])})
    return path


def build_segment_summary(rows: Sequence[dict], prompts: Sequence[ObjectPrompt], frames: Sequence[int], fps: float,
                          every_n: int, prompt_frame: int, min_area_px: int) -> dict:
    by_obj: dict[int, list[dict]] = {p.obj_id: [] for p in prompts}
    for r in rows:
        by_obj.setdefault(r['object_id'], []).append(r)
    objects = []
    for p in prompts:
        rs = by_obj.get(p.obj_id, [])
        present = [r for r in rs if r['present']]
        areas = [r['area_px'] for r in present]
        fracs = [r['area_frac'] for r in present]
        objects.append({
            **p.to_dict(), 'frames_segmented': len(rs), 'frames_present': len(present),
            'present_frames': [r['frame'] for r in present],
            'first_present_s': present[0]['time_s'] if present else None,
            'last_present_s': present[-1]['time_s'] if present else None,
            'mean_area_px': round(float(np.mean(areas)), 2) if areas else 0.0,
            'max_area_px': int(max(areas)) if areas else 0,
            'mean_area_frac': round(float(np.mean(fracs)), 6) if fracs else 0.0,
            'max_area_frac': round(float(max(fracs)), 6) if fracs else 0.0,
        })
    counts = {}
    for r in rows:
        counts.setdefault(r['frame'], [r['time_s'], 0])
        counts[r['frame']][1] += int(r['present'])
    over_time = [{'frame': f, 'time_s': t, 'count': c} for f, (t, c) in sorted(counts.items())]
    values = [c['count'] for c in over_time]
    return {
        'fps': fps, 'every_n_frames': every_n, 'prompt_frame': prompt_frame,
        'prompt_time_s': round(prompt_frame / fps, 4) if fps else None,
        'frames_segmented': len(frames), 'first_frame': frames[0] if frames else None,
        'last_frame': frames[-1] if frames else None,
        'propagation': 'forward only, from the prompt frame',
        'present_rule': f'object score logit > 0 and mask area >= {min_area_px} px',
        'min_area_px': min_area_px,
        'objects': objects,
        'count_meaning': COUNT_MEANING,
        'count_over_time': over_time,
        'max_count': max(values) if values else 0,
        'mean_count': round(float(np.mean(values)), 4) if values else 0.0,
        'caveats': list(CAVEATS) + ([STRIDE_WARNING] if every_n > 1 else []),
    }


def _loaded_commit(model):
    from spatial.io import loaded_commit
    return loaded_commit(model)


SEGMENTER_NOT_RUN ={'name': 'not run', 'reason': 'no objects found to segment'}


def segment_video(video, segmenter: Segmenter, prompts: Sequence[ObjectPrompt], out_dir, fmap: FrameMap,
                  max_frames: Optional[int] = None, min_area_px: int = 16, save_video: bool = False,
                  fps: Optional[float] = None, on_frame: Optional[Callable[[int, int], None]] = None) -> SegmentRun:
    """Stream the video through ``segmenter`` from the prompt frame on and write masks.npz, mask_stats.csv and
    summary.json (and overlay.mp4 when ``save_video``) into ``out_dir``. ``max_frames`` caps the frames segmented."""
    from spatial import io as sio
    info = sio.video_info(video)
    fps = fps or info.fps
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = {p.obj_id: p.label for p in prompts}
    rows: list[dict] = []
    frames: list[int] = []
    sizes: list[dict] = []
    writer: Optional[MaskWriter] = None
    overlay = None
    started = False
    try:
        for idx, frame, time_s in sio.iter_frames_timed(video, fps):  # the decoder's own time (VFR video)
            k = fmap.to_session(idx)
            if k is None:
                continue
            if max_frames is not None and k >= max_frames:
                break
            h, w = frame.shape[:2]
            if not started:
                segmenter.start(w, h, prompts)
                writer = MaskWriter([p.obj_id for p in prompts], h, w)
                started = True
            masks = segmenter.step(frame, k) if prompts else []
            sizes.append(segmenter.state_size())
            rows.extend(mask_area_stats(masks, idx, time_s, labels, min_area_px, h * w))
            writer.add(idx, {m.obj_id: m.mask for m in masks})
            frames.append(idx)
            if save_video:
                if overlay is None:
                    overlay = _OverlayWriter(out_dir / 'overlay.mp4', fps / fmap.every_n, w, h)
                present = {r['object_id'] for r in rows[-len(masks):] if r['present']} if masks else set()
                overlay.write(draw_masks(frame, masks, labels, present))
            if on_frame is not None:
                on_frame(idx, k)
    finally:
        if overlay is not None:
            overlay.close()
    if not started:
        raise ValueError(f'the prompt frame {fmap.prompt_frame} is past the end of the video '
                         f'({info.num_frames} frames by the container estimate)')
    writer.write(out_dir / 'masks.npz')
    write_stats(out_dir / 'mask_stats.csv', rows)
    summary = build_segment_summary(rows, prompts, frames, fps, fmap.every_n, fmap.prompt_frame, min_area_px)
    summary.update({'video': Path(video).name, 'width': info.width, 'height': info.height,
                    'segmenter': segmenter.describe(), 'peak_gpu_gb': segmenter.peak_gpu_gb(),
                    'overlay': 'overlay.mp4' if save_video else None})
    if save_video:
        summary['overlay_note'] = (f'overlay.mp4 shows only the segmented frames, at {fps / fmap.every_n:.3g} fps.')
    if not prompts:
        summary['no_objects_message'] = 'No object to segment: the prompts gave no box or point.'
        summary['segmenter'] = dict(SEGMENTER_NOT_RUN)
        summary['peak_gpu_gb'] = None
    sio.write_json(out_dir / 'summary.json', summary)
    return SegmentRun(summary, rows, sizes)


# --------------------------------------------------------------------------- overlay

def draw_masks(frame_rgb: np.ndarray, masks: Sequence[ObjectMask], labels: dict, present: set) -> np.ndarray:
    """BGR copy of the frame with each present object's mask tinted in its id colour and labelled ``label #id``."""
    import cv2
    from spatial.draw import id_color
    img = cv2.cvtColor(np.ascontiguousarray(frame_rgb), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    scale = max(0.3, min(w, h) / 640)
    for m in masks:
        if m.obj_id not in present:
            continue
        col = np.array(id_color(m.obj_id), dtype=np.float32)
        sel = m.mask
        img[sel] = (0.55 * img[sel] + 0.45 * col).astype(np.uint8)
        contours, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, tuple(int(c) for c in col), max(1, int(round(2 * scale))))
        ys, xs = np.nonzero(sel)
        if len(xs):
            text = f'{labels.get(m.obj_id, "object")} #{m.obj_id}'
            x, y = int(xs.min()), max(12, int(ys.min()))
            cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, tuple(int(c) for c in col), 1,
                        cv2.LINE_AA)
    return img


class _OverlayWriter:
    def __init__(self, path: Path, fps: float, width: int, height: int):
        import cv2
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), max(float(fps), 1.0), (width, height))
        if not self.writer.isOpened():
            raise RuntimeError(f'cannot write video: {path}')

    def write(self, img_bgr: np.ndarray) -> None:
        self.writer.write(img_bgr)

    def close(self) -> None:
        self.writer.release()


def read_frame(video, index: int) -> np.ndarray:
    """The RGB frame at ``index``, decoding from the start (exact on variable-frame-rate files)."""
    from spatial import io as sio
    for idx, frame, _ in sio.iter_frames(video, 1, index + 1):
        if idx == index:
            return frame
    raise ValueError(f'frame {index} is past the end of {Path(video).name}')


def count_note(summary: dict) -> str:
    """One line for logs and the page."""
    n = len(summary.get('objects', []))
    return (f'{n} prompted object(s); on {summary.get("frames_segmented", 0)} segmented frame(s) up to '
            f'{summary.get("max_count", 0)} of them were visible at once ({COUNT_MEANING}).')
