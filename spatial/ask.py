"""Ask a local vision-language model a question about a video (Analyse Video step V1d).

Model: Qwen3.5 (``Qwen/Qwen3.5-2B``, fallback ``Qwen/Qwen3.5-0.8B``; Qwen Team, Apache-2.0) through
``transformers.Qwen3_5ForConditionalGeneration`` and its ``Qwen3VLProcessor``. The answer is model output, not a
measured result: it can be wrong or invented, so the frames the model saw are saved as evidence.

Frame sampling
--------------
The video processor fuses every two consecutive frames into one temporal patch (``temporal_patch_size = 2``). So
:func:`sample_pairs` picks K positions at the midpoints of K equal segments of the window (as TSN does) and, at each,
a pair of frames about ``pair_gap_s`` apart: 2K frames, K temporal patches. The processor is called with
``do_sample_frames=False`` and the absolute frame indices in ``video_metadata``, so it neither resamples our frames
nor invents timestamps; it writes ``<t seconds>`` before each patch itself, from ``index / fps`` averaged over the pair
(:func:`processor_timestamps` reproduces that). The question text carries no timestamps.

The saved evidence uses the decoded frames' own times (``CAP_PROP_POS_MSEC``), which stay right on
variable-frame-rate phone video; a gap between those and the processor's ``index / fps`` times is reported.

Decoding is greedy (``do_sample=False``) with thinking off (``enable_thinking=False``); any ``<think>`` text is
removed. A generation that stops at ``max_new_tokens`` without an end-of-sequence token has no final answer.

torch and transformers are imported lazily, so the GUI can import this module.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

HUB_MODELS = {'Qwen3.5-2B': 'Qwen/Qwen3.5-2B', 'Qwen3.5-0.8B': 'Qwen/Qwen3.5-0.8B'}
LARGE, SMALL = 'Qwen3.5-2B', 'Qwen3.5-0.8B'
LICENCE = 'Apache-2.0'
LABEL = 'model output, not a measured result'
KIND = 'model_output'
# Folder of local model copies (hf download --local-dir); DEEPTUNE_LOCAL_MODELS puts it on another drive.
LOCAL_MODELS_DIR = Path(os.environ.get('DEEPTUNE_LOCAL_MODELS', Path.home() / '.deeptune' / 'models'))
# Weights in bf16, GB, used when the files cannot be measured (the pre-check adds headroom for activations).
WEIGHT_GB = {LARGE: 4.6, SMALL: 1.8}
HEADROOM_GB = 1.0
HOW_MANY = re.compile(r'\b(how many|count|number of)\b', re.IGNORECASE)
PROMPT_TEMPLATE = ('Answer the question using only what is visible in these video frames. If the frames do not show '
                   'enough to answer, say that you cannot tell. Answer briefly.\nQuestion: {question}')


# --------------------------------------------------------------------------- which model

def local_model_ready(folder) -> bool:
    """A local model folder whose config and every weight file listed by its index are present (a download that is
    still running is not ready)."""
    folder = Path(folder)
    if not (folder / 'config.json').is_file():
        return False
    index = folder / 'model.safetensors.index.json'
    if index.is_file():
        import json
        try:
            files = set(json.loads(index.read_text(encoding='utf-8'))['weight_map'].values())
        except (OSError, ValueError, KeyError, TypeError):
            return False
        return bool(files) and all((folder / f).is_file() for f in files)
    return any(folder.glob('*.safetensors'))


def resolve_model(name: str, local_dir: Optional[Path] = None) -> str:
    """``Qwen3.5-2B`` / ``Qwen3.5-0.8B`` -> the local folder when it is complete, else the hub id. Anything else
    (a hub id or a folder) is returned as given."""
    if name not in HUB_MODELS:
        return name
    folder = Path(local_dir or LOCAL_MODELS_DIR) / name
    return str(folder) if local_model_ready(folder) else HUB_MODELS[name]


def model_size(model: str) -> Optional[str]:
    """LARGE or SMALL when the name says which, else None."""
    text = str(model).replace('\\', '/').rsplit('/', 1)[-1].lower()
    if '0.8b' in text:
        return SMALL
    if '2b' in text:
        return LARGE
    return None


def weights_gb(model: str) -> float:
    """Size of the weight files (local folder or hub cache), else the known size, else the 2B size."""
    folder = Path(str(model))
    if not folder.is_dir():
        from spatial.io import hf_hub_cache
        snapshots = hf_hub_cache() / f"models--{str(model).replace('/', '--')}" / 'snapshots'
        folder = next((d for d in sorted(snapshots.glob('*')) if any(d.glob('*.safetensors'))), folder)
    files = list(folder.glob('*.safetensors')) if folder.is_dir() else []
    if files:
        return sum(f.stat().st_size for f in files) / 1024 ** 3
    return WEIGHT_GB.get(model_size(model) or LARGE, WEIGHT_GB[LARGE])


def cpu_ram_needed_gb(model: str) -> float:
    """System RAM to run ``model`` on the CPU: float32 weights (twice the bf16 files) plus headroom."""
    return 2 * weights_gb(model) + HEADROOM_GB


def available_ram_gb() -> Optional[float]:
    """Available system RAM in GB, or None when psutil is not installed."""
    try:
        import psutil
    except ImportError:
        return None
    return psutil.virtual_memory().available / 1024 ** 3


def is_how_many(question: str) -> bool:
    return bool(HOW_MANY.search(question or ''))


# --------------------------------------------------------------------------- frames

@dataclass
class SamplePlan:
    indices: list[int]  # absolute frame indices, 2 per position, ascending
    positions: int
    gap_frames: int
    start_frame: int
    end_frame: int  # exclusive
    fps: float

    @property
    def seconds_per_pair(self) -> float:
        return (self.end_frame - self.start_frame) / self.fps / max(1, self.positions)

    def density_text(self) -> str:
        return f'1 frame pair per {self.seconds_per_pair:.1f} s'


def sample_pairs(total_frames: int, fps: float, num_frames: int = 16, start_s: Optional[float] = None,
                 end_s: Optional[float] = None, pair_gap_s: float = 0.5) -> SamplePlan:
    """K = num_frames // 2 positions at segment midpoints of [start_s, end_s), each with a second frame about
    ``pair_gap_s`` later. A short window gives fewer pairs, never more frames than it has (a one-frame window repeats
    its frame, since the processor needs pairs)."""
    if total_frames < 1:
        raise ValueError('the video has no frames')
    if fps <= 0 or not math.isfinite(fps):
        raise ValueError(f'bad frame rate: {fps}')
    if num_frames < 2 or num_frames % 2:
        raise ValueError('num_frames must be an even number >= 2 (the model reads frames in pairs)')
    start = 0 if start_s is None else max(0, int(math.floor(start_s * fps)))
    end = total_frames if end_s is None else min(total_frames, int(math.ceil(end_s * fps)))
    if end <= start:
        window = f'{start_s or 0:g}-{end_s:g} s' if end_s is not None else f'from {start_s or 0:g} s'
        raise ValueError(f'the window {window} holds no frame of this video ({total_frames / fps:.1f} s long)')
    span = end - start
    if span == 1:
        return SamplePlan([start, start], 1, 0, start, end, fps)
    positions = min(num_frames // 2, span // 2)
    segment = span / positions
    gap = max(1, int(round(pair_gap_s * fps)))
    gap = max(1, min(gap, int(segment // 2) or 1))
    indices = []
    for i in range(positions):
        first = start + int(math.floor((i + 0.5) * segment - gap / 2))
        first = min(max(start, first), end - 1 - gap)
        indices += [first, first + gap]
    return SamplePlan(indices, positions, gap, start, end, fps)


def frame_max_side(frame_tokens: int, factor: int = 32) -> int:
    """Longest side to keep while reading: about twice the side the processor resizes a frame to for
    ``frame_tokens`` tokens (``sqrt(tokens) * patch * merge``), so 4K frames are not held at full size."""
    return max(448, int(2 * factor * math.sqrt(max(1, frame_tokens))))


def _shrink(rgb: np.ndarray, max_side: Optional[int]) -> np.ndarray:
    import cv2
    h, w = rgb.shape[:2]
    if not max_side or max(h, w) <= max_side:
        return rgb
    scale = max_side / max(h, w)
    return cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def read_frames(video, indices: Sequence[int], max_side: Optional[int] = None) -> tuple[np.ndarray, list[float]]:
    """RGB frames at ``indices`` (repeats allowed), decoded in order from the start, and each frame's own time in
    seconds from the decoder (``CAP_PROP_POS_MSEC``; ``index / fps`` when the decoder gives none). Frames larger than
    ``max_side`` are shrunk (aspect kept) as they are read. Raises ValueError when the video ends before a wanted
    frame (the container's frame count can be wrong)."""
    import cv2
    from spatial.io import _open, decoded_time_s, video_info
    wanted = sorted(set(int(i) for i in indices))
    fps = video_info(video).fps
    found: dict[int, tuple[np.ndarray, float]] = {}
    cap = _open(video)
    try:
        i = 0
        while wanted and i <= wanted[-1]:
            ok, bgr = cap.read()
            if not ok:
                break
            if i in wanted:
                found[i] = (_shrink(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), max_side), decoded_time_s(cap, i, fps))
            i += 1
    finally:
        cap.release()
    missing = [i for i in wanted if i not in found]
    if missing:
        raise ValueError(f'could not decode frame(s) {missing[:5]} of {Path(video).name}: the video ended after '
                         f'{i} frame(s), fewer than its header says')
    return np.stack([found[i][0] for i in indices]), [found[i][1] for i in indices]


def processor_timestamps(indices: Sequence[int], fps: float, temporal_patch_size: int = 2) -> list[float]:
    """The times the Qwen3-VL processor writes before each temporal patch: index / fps, averaged over the patch (as
    ``Qwen3VLProcessor._calculate_timestamps``)."""
    idx = list(indices)
    if len(idx) % temporal_patch_size:
        idx += [idx[-1]] * (temporal_patch_size - len(idx) % temporal_patch_size)
    times = [i / fps for i in idx]
    return [(times[i] + times[i + temporal_patch_size - 1]) / 2 for i in range(0, len(times), temporal_patch_size)]


def build_prompt(question: str) -> str:
    return PROMPT_TEMPLATE.format(question=' '.join(str(question).split()))


_THINK = re.compile(r'<think>.*?</think>', re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove reasoning blocks and stray think tags; a block left open removes everything after it."""
    text = _THINK.sub('', text or '')
    if '<think>' in text:
        text = text.split('<think>', 1)[0]
    return text.replace('</think>', '').strip()


# --------------------------------------------------------------------------- answerers

@dataclass
class AnswerResult:
    text: str  # what the model wrote, thinking removed
    ended_on_eos: bool
    generated_tokens: int
    video_grid_thw: Optional[list] = None
    video_tokens: Optional[int] = None
    prompt_timestamps: list = field(default_factory=list)  # the <t seconds> the processor wrote, as floats
    peak_gpu_gb: Optional[float] = None


class Answerer:
    """Base class. ``precheck`` before ``load``; ``release`` frees the model (before a fallback)."""

    name = 'base'

    def __init__(self, model_id: str, device: str = 'cpu'):
        self.model_id, self.device = str(model_id), str(device)
        self.notes: list[str] = []  # said with the answer (e.g. a check that could not run)

    def precheck(self) -> tuple[bool, str]:
        return True, ''

    def load(self) -> None:
        pass

    def answer(self, frames: np.ndarray, metadata: dict, prompt: str, max_new_tokens: int) -> AnswerResult:
        raise NotImplementedError

    def release(self) -> None:
        pass

    def describe(self) -> dict:
        return {'name': self.name, 'model_id': self.model_id, 'device': self.device}


class FakeAnswerer(Answerer):
    """Scripted answers for tests. ``reply`` is text or ``f(frames, metadata, prompt) -> text``; ``oom`` raises a
    simulated out-of-memory error from ``answer``; ``precheck_reason`` makes the pre-check fail."""

    name = 'fake'

    def __init__(self, model_id: str, device: str = 'cpu', reply='A red square.', ended_on_eos: bool = True,
                 oom: bool = False, peak_gpu_gb: Optional[float] = None, precheck_reason: str = ''):
        super().__init__(model_id, device)
        self.reply, self.ended_on_eos, self.oom = reply, ended_on_eos, oom
        self.peak, self.precheck_reason = peak_gpu_gb, precheck_reason
        self.calls: list[dict] = []
        self.loaded = self.released = False

    def precheck(self):
        return (False, self.precheck_reason) if self.precheck_reason else (True, '')

    def load(self):
        self.loaded = True

    def answer(self, frames, metadata, prompt, max_new_tokens):
        self.calls.append({'frames': frames, 'metadata': dict(metadata), 'prompt': prompt,
                           'max_new_tokens': max_new_tokens})
        if self.oom:
            raise RuntimeError('CUDA out of memory. Tried to allocate 1.00 GiB (simulated)')
        text = self.reply(frames, metadata, prompt) if callable(self.reply) else str(self.reply)
        idx = metadata['frames_indices']
        return AnswerResult(strip_thinking(text), self.ended_on_eos, 7, [[len(idx) // 2, 2, 2]], len(idx) // 2,
                            processor_timestamps(idx, metadata['fps']), self.peak)

    def release(self):
        self.released = True


def is_oom(exc: BaseException) -> bool:
    if type(exc).__name__ in ('OutOfMemoryError', 'OOMError'):
        return True
    return 'out of memory' in str(exc).lower()


class QwenAnswerer(Answerer):
    """Qwen3.5 through transformers. bf16 on CUDA (fp32 on CPU), greedy, thinking off."""

    name = 'qwen3_5'

    def __init__(self, model_id: str, device: str = 'cuda', frame_tokens: int = 256):
        super().__init__(model_id, device)
        self.frame_tokens = int(frame_tokens)
        self.model = self.processor = None

    def precheck(self):
        """On CUDA: enough free memory for the weights plus headroom, and the process capped to what is free, so the
        Windows driver does not spill into shared system RAM. On the CPU: enough available system RAM for the weights
        in float32 plus headroom (psutil; without it the check is skipped and the answer says so)."""
        if not self.device.startswith('cuda'):
            need = cpu_ram_needed_gb(self.model_id)
            available = available_ram_gb()
            if available is None:
                self.notes.append('The system RAM check was skipped (psutil is not installed).')
                return True, ''
            if available < need:
                return False, (f'{available:.1f} GB of system RAM is available and {self.model_id} needs about '
                               f'{need:.1f} GB on the CPU')
            return True, ''
        import torch
        device = torch.device(self.device)
        free, total = torch.cuda.mem_get_info(device)
        need = weights_gb(self.model_id) + HEADROOM_GB
        if free / 1024 ** 3 < need:
            return False, (f'{free / 1024 ** 3:.1f} GB of GPU memory is free and {self.model_id} needs about '
                           f'{need:.1f} GB')
        # set_per_process_memory_fraction needs a device index; a bare 'cuda' means the current device.
        index = device.index if device.index is not None else (
            torch.cuda.current_device() if torch.cuda.is_initialized() else 0)
        torch.cuda.set_per_process_memory_fraction(min(0.95, 0.95 * free / total), index)
        torch.cuda.reset_peak_memory_stats(device)
        return True, ''

    def load(self):
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        dtype = torch.bfloat16 if self.device.startswith('cuda') else torch.float32
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        # device_map loads the weights straight onto the device, instead of staging the whole model in system RAM
        # first and then copying it (.to(device)), which needs about the model's size in free RAM.
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(self.model_id, dtype=dtype,
                                                                     device_map=self.device).eval()

    def answer(self, frames, metadata, prompt, max_new_tokens):
        import torch
        vp = self.processor.video_processor
        vp.max_video_tokens = self.frame_tokens  # read by the per-frame pixel cap (cap_pixels_per_frame=True)
        factor = vp.patch_size * vp.merge_size
        size = {'shortest_edge': int(vp.size['shortest_edge']),
                'longest_edge': self.frame_tokens * factor * factor * len(frames)}
        messages = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        inputs = self.processor(text=[text], videos=[np.asarray(frames)], video_metadata=[dict(metadata)],
                                do_sample_frames=False, size=size, cap_pixels_per_frame=True, return_tensors='pt')
        expanded = self.processor.tokenizer.decode(inputs['input_ids'][0])
        stamps = [float(t) for t in re.findall(r'<([0-9]+(?:\.[0-9]+)?) seconds>', expanded)]
        grid = inputs['video_grid_thw'].tolist()
        tokens = int(sum(t * h * w for t, h, w in grid) // vp.merge_size ** 2)
        inputs = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        prompt_len = inputs['input_ids'].shape[1]
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
        generated = out[0, prompt_len:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        ended = bool(generated) and (generated[-1] in eos or len(generated) < int(max_new_tokens))
        answer = strip_thinking(self.processor.tokenizer.decode(generated, skip_special_tokens=True))
        peak = (round(torch.cuda.max_memory_allocated(torch.device(self.device)) / 1024 ** 3, 3)
                if self.device.startswith('cuda') else None)
        return AnswerResult(answer, ended, len(generated), grid, tokens, stamps, peak)

    def release(self):
        import gc
        self.model = self.processor = None
        gc.collect()
        torch = __import__('sys').modules.get('torch')
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def describe(self):
        from spatial.io import loaded_commit
        return {**super().describe(), 'frame_tokens': self.frame_tokens,
                'dtype': 'bfloat16' if self.device.startswith('cuda') else 'float32',
                'loaded_commit': loaded_commit(self.model)}


@dataclass
class AskOutcome:
    result: Optional[AnswerResult]
    model: str  # the model that answered (or the last one tried)
    answerer: Optional[dict] = None
    fallback_used: bool = False
    fallback_reason: str = ''
    warnings: list = field(default_factory=list)
    error: str = ''


def ask_with_fallback(factory: Callable[[str], Answerer], primary: str, fallback: Optional[str], frames: np.ndarray,
                      metadata: dict, prompt: str, max_new_tokens: int, budget_gb: float) -> AskOutcome:
    """Try ``primary``; only after an out-of-memory error or a failed memory pre-check try ``fallback`` (the first
    model released first). A successful answer is kept even when its peak was above ``budget_gb``: that is a warning."""
    models = [primary] + ([fallback] if fallback and fallback != primary else [])
    reason = ''
    for i, model in enumerate(models):
        answerer = factory(model)
        ok, why = answerer.precheck()
        if not ok:
            reason = f'{model} was not loaded: {why}'
            answerer.release()
            del answerer
            continue
        oom = ''
        try:
            answerer.load()
            result = answerer.answer(frames, metadata, prompt, max_new_tokens)
        except Exception as exc:  # noqa: BLE001 - only out-of-memory falls back; the rest is a failure
            if not is_oom(exc):
                answerer.release()
                raise
            oom = f'{model} ran out of GPU memory ({str(exc).splitlines()[0][:160]})'
        if oom:
            # Released only here, outside the except block: inside it the traceback still holds the failed call's
            # frames (and through them the model and its activations), so freeing memory there frees nothing.
            reason = oom
            answerer.release()
            del answerer
            continue
        outcome = AskOutcome(result, model, answerer.describe(), fallback_used=i > 0, fallback_reason=reason if i else '')
        outcome.warnings.extend(answerer.notes)
        if result.peak_gpu_gb is not None and result.peak_gpu_gb > budget_gb:
            outcome.warnings.append(f'Peak GPU memory was {result.peak_gpu_gb:.2f} GB, above the {budget_gb:g} GB '
                                    'budget; the answer is kept. Use fewer frames or the smaller model if the laptop '
                                    'slows down.')
        answerer.release()
        return outcome
    return AskOutcome(None, models[-1], fallback_used=len(models) > 1, fallback_reason=reason,
                      error=f'No model could answer. {reason}' if reason else 'No model could answer.')


# --------------------------------------------------------------------------- evidence

def frame_file_name(i: int, time_s: float) -> str:
    return f'{i:02d}_t{time_s:07.2f}s.jpg'


def contact_sheet(frames: np.ndarray, captions: Sequence[str], columns: int = 4, thumb_w: int = 240) -> np.ndarray:
    """One RGB image of the frames in a grid, each captioned (the page shows it as one texture)."""
    import cv2
    n = len(frames)
    columns = max(1, min(columns, n))
    rows = math.ceil(n / columns)
    h, w = frames[0].shape[:2]
    thumb_h = max(1, int(round(thumb_w * h / w)))
    bar = 18
    sheet = np.full((rows * (thumb_h + bar), columns * thumb_w, 3), 24, dtype=np.uint8)
    for i, (frame, caption) in enumerate(zip(frames, captions)):
        r, c = divmod(i, columns)
        y, x = r * (thumb_h + bar), c * thumb_w
        sheet[y:y + thumb_h, x:x + thumb_w] = cv2.resize(np.ascontiguousarray(frame), (thumb_w, thumb_h),
                                                          interpolation=cv2.INTER_AREA)
        cv2.putText(sheet, caption, (x + 4, y + thumb_h + bar - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1,
                    cv2.LINE_AA)
    return sheet


def save_evidence(out_dir, frames: np.ndarray, indices: Sequence[int], times: Sequence[float]) -> list[dict]:
    """JPEG of every frame the model saw (``frames/NN_tSSSS.SSs.jpg``) and ``frames/contact_sheet.jpg``."""
    import cv2
    folder = Path(out_dir) / 'frames'
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (frame, idx, t) in enumerate(zip(frames, indices, times)):
        name = frame_file_name(i, t)
        cv2.imwrite(str(folder / name), cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        records.append({'file': f'frames/{name}', 'frame': int(idx), 'time_s': float(t)})
    sheet = contact_sheet(frames, [f'#{i} {t:.1f}s' for i, t in enumerate(times)])
    cv2.imwrite(str(folder / 'contact_sheet.jpg'), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return records
