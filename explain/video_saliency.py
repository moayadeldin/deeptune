"""Where and when a video model looked (feature F3, a slim Phase 6).

- :func:`gradcam` - Grad-CAM (Selvaraju et al., ICCV 2017) on the output of the model's last spatial block, found by
  a dry run (the last module *executed* whose output is still a feature map: e.g. ``layer4`` of a ResNet / r3d_18 /
  r2plus1d_18, ``features`` of EfficientNet / ConvNeXt / DenseNet). Never a LoRA adapter, an attention-pooling or
  grouped (depthwise) convolution, a pooling layer, or a lone patch embedding. Each call of that block is mapped to
  the frames it saw:
  * a 3D block gives a spatio-temporal map [T', h, w], upsampled to the clip's [T, H, W] (T' can be much smaller
    than T: read "when" from the temporal occlusion then);
  * a 2D block run on every frame (frame pooling, TSM, CNN+RNN, temporal transformer) gives one map per frame;
  * late fusion (first and last frame) and single frame (the middle one) get maps on the frames they saw only;
  * early fusion (frames stacked into channels) gets one map for the clip.
  Transformers without such a block (ViT, Swin, MViT, V-JEPA, VideoMAE), two-stream models (RGB + motion) and
  anything that does not map cleanly to frames get gradient x input instead. ``SaliencyMap.method`` says which.
- :func:`temporal_occlusion` - model-agnostic importance over time: a window of frames is replaced by a frame of the
  dataset's mean colour (0 after normalisation) and the drop in the target class's log-odds is measured (log-odds, not
  probability, so a saturated probability of 1.0 does not hide which frames matter).
- :func:`sanity_check` - the randomised-weights test (Adebayo et al., NeurIPS 2018): the same method on the same clip
  with every weight re-drawn (three draws) should give a different map. The verdict is "failed" when any random map's
  rank correlation with the real one is |r| >= 0.5 (a heuristic cut-off: the paper sets none), "inconclusive" when a
  map is blank, else "passed".

Clips are ``[T, C, H, W]`` tensors as the run's own pipeline makes them (the model gets ``[1, T, C, H, W]``).
"""
from __future__ import annotations

import copy
import functools
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SANITY_MAX_RANK_CORRELATION = 0.5  # heuristic: |r| at or above this with a random-weight map fails the check
SANITY_SEEDS = (0, 1, 2)
FLAT = 1e-8
NO_STANDOUT_LOGODDS = 1e-3  # a frame whose hiding moves the log-odds less than this does not "stand out"
_POOLS = (nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d, nn.AvgPool2d, nn.AvgPool3d, nn.MaxPool2d, nn.MaxPool3d,
          nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d)


@dataclass
class SaliencyMap:
    saliency: np.ndarray  # [T, H, W] in [0, 1]
    method: str  # gradcam_3d | gradcam_2d_per_frame | gradcam_2d_frames | gradcam_2d_clip | gradient_x_input
    layer: str
    target: int
    probability: float  # of the target class, on the unchanged clip
    notes: list = field(default_factory=list)
    seen_frames: Optional[list] = None  # 0-based frames the model looked at (None: all of them)


@dataclass
class Occlusion:
    importance: np.ndarray  # [T] drop in the target's log-odds when the frame is hidden (averaged over windows)
    probability_drop: np.ndarray  # [T] the same in probability (saturates near 0 and 1)
    target: int
    probability: float
    window: int

    @property
    def most_important_frame(self) -> Optional[int]:
        """1-based, or None when no frame stands out (hiding any one barely moves the answer)."""
        if not len(self.importance) or float(np.max(self.importance)) <= NO_STANDOUT_LOGODDS:
            return None
        return int(np.argmax(self.importance)) + 1


@contextmanager
def _gradients_on(model: nn.Module):
    """Gradients reach the input even through a frozen hub encoder (which otherwise runs under no_grad), and a cuDNN
    RNN can run backward in eval mode."""
    flagged = [m for m in model.modules() if hasattr(m, '_encoder_is_fixed')]
    for m in flagged:
        m.keep_input_gradients = True
    try:
        with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
            yield
    finally:
        for m in flagged:
            m.keep_input_gradients = False


def _logits(model: nn.Module, clips: torch.Tensor) -> torch.Tensor:
    return model(clips).float()


def _target(probs: torch.Tensor, target: Optional[int]) -> int:
    t = int(probs[0].argmax()) if target is None else int(target)
    if not 0 <= t < probs.shape[1]:
        raise ValueError(f'target class {t} is not one of the model\'s {probs.shape[1]} classes')
    return t


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x = np.maximum(x, 0.0)
    top = float(x.max()) if x.size else 0.0
    return x / top if top > 0 else np.zeros_like(x)


def frame_plan(model: nn.Module, T: int) -> tuple[str, Optional[list]]:
    """How the model's backbone sees the clip: ('generic', None), ('calls', [frames of call 1, ...]), ('clip', None)
    for frames stacked into channels, or ('two_stream', None)."""
    try:
        from src.video.single_frame import VideoSingleFrameClassifier
        from src.video.temporal import VideoEarlyFusion, VideoLateFusion, VideoTwoStream
    except ImportError:  # explain used outside DeepTune's model zoo
        return 'generic', None
    for m in model.modules():
        if isinstance(m, VideoTwoStream):
            return 'two_stream', None
        if isinstance(m, VideoLateFusion):
            return 'calls', [[0], [T - 1]]
        if isinstance(m, VideoSingleFrameClassifier):
            return 'calls', [[m.middle_index(T)]]
        if isinstance(m, VideoEarlyFusion):
            return 'clip', None
    return 'generic', None


def _excluded(name: str, module: nn.Module) -> bool:
    parts = name.lower().split('.')
    if any(p.startswith('lora_') or 'attn' in p or 'attention' in p for p in parts):
        return True
    if isinstance(module, _POOLS):
        return True
    return isinstance(module, (nn.Conv2d, nn.Conv3d)) and module.groups > 1


def choose_layer(model: nn.Module, clip: torch.Tensor) -> tuple[Optional[str], Optional[nn.Module]]:
    """The last module executed whose output is a feature map (4D/5D, batch 1 or T, at least 2 spatial cells) after at
    least two convolutions ran, and which is not excluded (LoRA, attention, pooling, grouped convolution). None when
    there is none (a transformer whose only convolution is the patch embedding)."""
    T = clip.shape[0]
    names = {id(m): n for n, m in model.named_modules()}
    convs, finished, handles = [0], [], []

    def hook(m, _i, out):
        if isinstance(m, (nn.Conv2d, nn.Conv3d)):
            convs[0] += 1
        if isinstance(out, torch.Tensor):
            finished.append((names.get(id(m), ''), m, tuple(out.shape), convs[0]))
    for m in model.modules():
        if m is not model:
            handles.append(m.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model.eval()(clip.unsqueeze(0))
    finally:
        for h in handles:
            h.remove()
    for name, m, shape, seen in reversed(finished):
        if (name and len(shape) in (4, 5) and shape[0] in (1, T) and shape[-1] * shape[-2] >= 2 and seen >= 2
                and not _excluded(name, m)):
            return name, m
    return None, None


def _cam(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(2, a.dim()))
    return F.relu((g.mean(dim=dims, keepdim=True) * a).sum(1, keepdim=True))


def gradcam(model: nn.Module, clip: torch.Tensor, target: Optional[int] = None,
            layer: Optional[str] = None, fallback: bool = True) -> SaliencyMap:
    """Grad-CAM for one clip ``[T, C, H, W]`` (see the module docstring for which form each model gets). With
    ``fallback``, a blank Grad-CAM map (no positive evidence for the class in that layer) becomes gradient x input."""
    model.eval()
    T, _, H, W = clip.shape
    plan, frames_of_call = frame_plan(model, T)
    if plan == 'two_stream':
        sal = gradient_x_input(model, clip, target)
        sal.notes.append('two streams (an RGB frame and stacked motion): gradient x input covers both')
        return sal
    name, module = (layer, dict(model.named_modules())[layer]) if layer else choose_layer(model, clip)
    if module is None:
        return gradient_x_input(model, clip, target)
    acts = []

    def keep(_m, _i, out):
        if isinstance(out, torch.Tensor) and out.requires_grad:
            out.retain_grad()
            acts.append(out)
    handle = module.register_forward_hook(keep)
    try:
        x = clip.unsqueeze(0).detach().clone().requires_grad_(True)  # a frozen backbone still passes gradients
        with _gradients_on(model):
            logits = _logits(model, x)
            probs = torch.softmax(logits.detach(), dim=1)
            t = _target(probs, target)
            model.zero_grad(set_to_none=True)
            logits[0, t].backward()
    finally:
        handle.remove()
    if not acts or any(a.grad is None for a in acts):
        return gradient_x_input(model, clip, t)
    cams = [_cam(a.detach().float(), a.grad.detach().float()) for a in acts]
    seen_frames = None
    shapes = [a.shape for a in acts]
    notes = []
    if plan == 'generic' and len(cams) == 1 and len(shapes[0]) == 5 and shapes[0][0] == 1:
        cam = F.interpolate(cams[0], size=(T, H, W), mode='trilinear', align_corners=False)[0, 0]
        method = 'gradcam_3d'
        if shapes[0][2] < T:
            notes.append(f'the layer has {shapes[0][2]} time step(s) for {T} frames, so the heatmap is smooth over '
                         'time: read "when" from the frame-importance curve')
    elif plan == 'generic' and len(cams) == 1 and len(shapes[0]) == 4 and shapes[0][0] == T:
        cam = F.interpolate(cams[0], size=(H, W), mode='bilinear', align_corners=False)[:, 0]
        method = 'gradcam_2d_per_frame'
    elif plan == 'clip' and len(cams) == 1 and len(shapes[0]) == 4 and shapes[0][0] == 1:
        cam = F.interpolate(cams[0], size=(H, W), mode='bilinear', align_corners=False)[0, 0].expand(T, H, W)
        method = 'gradcam_2d_clip'
        notes.append('one map for the whole clip: this model sees its frames together in one 2D convolution')
    elif plan == 'calls' and len(cams) == len(frames_of_call) and all(len(s) == 4 and s[0] == 1 for s in shapes):
        cam = torch.zeros(T, H, W)
        for c, frames in zip(cams, frames_of_call):
            up = F.interpolate(c, size=(H, W), mode='bilinear', align_corners=False)[0, 0]
            for f in frames:
                cam[f] = up
        method = 'gradcam_2d_frames'
        seen_frames = sorted({f for frames in frames_of_call for f in frames})
        notes.append(f'this model looks at frame(s) {", ".join(str(f + 1) for f in seen_frames)} only; the other frames '
                     'are blank')
    else:
        sal = gradient_x_input(model, clip, t)
        sal.notes.append(f'Grad-CAM on {name} did not map onto frames ({len(cams)} call(s)); gradient x input instead')
        return sal
    saliency = _normalise(cam.cpu().numpy())
    if fallback and is_blank(saliency):
        sal = gradient_x_input(model, clip, t)
        sal.notes.append(f'Grad-CAM on {name} was blank for this class (no positive evidence there); gradient x input '
                         'instead')
        return sal
    return SaliencyMap(saliency, method, name, t, float(probs[0, t]), notes, seen_frames=seen_frames)


def gradient_x_input(model: nn.Module, clip: torch.Tensor, target: Optional[int] = None) -> SaliencyMap:
    """|gradient x input| summed over channels, lightly smoothed (3x3) so single pixels do not dominate."""
    model.eval()
    x = clip.unsqueeze(0).detach().clone().requires_grad_(True)
    with _gradients_on(model):
        logits = _logits(model, x)
        probs = torch.softmax(logits.detach(), dim=1)
        t = _target(probs, target)
        model.zero_grad(set_to_none=True)
        logits[0, t].backward()
    if x.grad is None:
        raise ValueError('no gradient reaches the input of this model, so it cannot be explained')
    sal = (x.grad[0] * x[0]).abs().sum(1, keepdim=True).float()  # [T, 1, H, W]
    sal = F.avg_pool2d(sal, 3, stride=1, padding=1)[:, 0]
    return SaliencyMap(_normalise(sal.detach().cpu().numpy()), 'gradient_x_input', '(input)', t, float(probs[0, t]))


def _log_odds(logits: torch.Tensor, t: int) -> torch.Tensor:
    others = torch.cat([logits[:, :t], logits[:, t + 1:]], dim=1)
    return logits[:, t] - torch.logsumexp(others, dim=1) if others.shape[1] else logits[:, t]


def temporal_occlusion(model: nn.Module, clip: torch.Tensor, target: Optional[int] = None, window: int = 1,
                       batch_size: int = 8) -> Occlusion:
    """Importance of each frame: the drop in the target class's log-odds when a window of ``window`` frames starting
    there is replaced by mean-colour frames (zeros of the normalised input), averaged over every window that covers the
    frame. Negative values mean hiding the frames made the model more sure."""
    model.eval()
    T = clip.shape[0]
    window = max(1, min(int(window), T - 1)) if T > 1 else 1
    with torch.no_grad():
        base = _logits(model, clip.unsqueeze(0))
        t = _target(torch.softmax(base, 1), target)
        lo0, p0 = float(_log_odds(base, t)[0]), float(torch.softmax(base, 1)[0, t])
        starts = list(range(0, T - window + 1))
        drops, pdrops = [], []
        for i in range(0, len(starts), batch_size):
            batch = []
            for s in starts[i:i + batch_size]:
                occluded = clip.clone()
                occluded[s:s + window] = 0.0
                batch.append(occluded)
            out = _logits(model, torch.stack(batch))
            drops.extend((lo0 - _log_odds(out, t)).cpu().tolist())
            pdrops.extend((p0 - torch.softmax(out, 1)[:, t]).cpu().tolist())
    importance, pdrop, covered = np.zeros(T), np.zeros(T), np.zeros(T)
    for s, d, pd_ in zip(starts, drops, pdrops):
        importance[s:s + window] += d
        pdrop[s:s + window] += pd_
        covered[s:s + window] += 1
    covered = np.maximum(covered, 1)
    return Occlusion((importance / covered).astype(np.float32), (pdrop / covered).astype(np.float32), t, p0, window)


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's rank correlation of two maps (ties get their mean rank); 0.0 when either is constant."""
    def ranks(x):
        x = np.asarray(x, dtype=np.float64).ravel()
        order = np.argsort(x, kind='stable')
        r = np.empty(len(x), np.float64)
        r[order] = np.arange(len(x))
        _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        sums = np.bincount(inverse, weights=r)
        return (sums / counts)[inverse]
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def is_blank(saliency: np.ndarray) -> bool:
    s = np.asarray(saliency, dtype=np.float64)
    return not s.size or float(s.max() - s.min()) <= FLAT


def randomised_copy(model: nn.Module, seed: int = 0) -> nn.Module:
    """The same architecture with every weight drawn again (reset_parameters where a layer has it, else normal)."""
    torch.manual_seed(seed)
    other = copy.deepcopy(model)
    done = set()
    for module in other.modules():
        reset = getattr(module, 'reset_parameters', None)
        if callable(reset) and any(True for _ in module.parameters(recurse=False)):
            reset()
            done.update(id(p) for p in module.parameters(recurse=False))
    with torch.no_grad():
        for p in other.parameters():
            if id(p) not in done:
                p.normal_(0.0, 0.02)
    return other.eval()


def sanity_check(model: nn.Module, clip: torch.Tensor, explained: SaliencyMap, method: Callable = None,
                 seeds=SANITY_SEEDS, keep_maps: Optional[list] = None) -> dict:
    """Randomised-weights test for ``explained`` (made by ``method``, default :func:`gradcam`), same target, one map per
    seed. ``status``: passed / failed / inconclusive. ``keep_maps``: a list that receives every random-weight map
    (the background-reliance baseline reuses them: same layer, no fallback, every seed)."""
    if method is None:  # the same method, on the same layer, without the blank-map fallback
        method = (gradient_x_input if explained.method == 'gradient_x_input'
                  else functools.partial(gradcam, layer=explained.layer, fallback=False))
    result = {'test': 'randomised weights (Adebayo et al. 2018)', 'threshold': SANITY_MAX_RANK_CORRELATION,
              'threshold_note': 'a heuristic cut-off on |rank correlation|; the paper compares maps but sets none',
              'seeds': len(seeds), 'method': explained.method}
    if is_blank(explained.saliency):
        return {**result, 'status': 'inconclusive', 'passed': False, 'reason': 'the explained heatmap is blank',
                'rank_correlation': None, 'rank_correlations': []}
    rs, blank, random_method = [], 0, None
    for seed in seeds:
        random_map = method(randomised_copy(model, seed), clip, explained.target)
        random_method = random_map.method
        if keep_maps is not None:
            keep_maps.append(random_map)
        if is_blank(random_map.saliency):
            blank += 1
            continue
        rs.append(round(rank_correlation(explained.saliency, random_map.saliency), 4))
    result.update({'random_method': random_method, 'blank_random_maps': blank, 'rank_correlations': rs})
    if not rs:
        return {**result, 'status': 'inconclusive', 'passed': False, 'rank_correlation': None,
                'reason': 'every random-weight heatmap was blank'}
    worst = max(abs(r) for r in rs)
    status = 'passed' if worst < SANITY_MAX_RANK_CORRELATION else 'failed'
    return {**result, 'status': status, 'passed': status == 'passed', 'rank_correlation': worst,
            'median_rank_correlation': float(np.median(rs))}


def mass_inside(saliency: np.ndarray, mask: np.ndarray) -> dict:
    """Share of the saliency inside a mask, against the mask's share of the clip (1x = no better than uniform)."""
    saliency, mask = np.asarray(saliency, np.float64), np.asarray(mask, bool)
    total = saliency.sum()
    inside = float(saliency[mask].sum() / total) if total > 0 else 0.0
    area = float(mask.mean())
    return {'mass_inside': inside, 'area_fraction': area, 'ratio': inside / area if area > 0 else float('nan')}
