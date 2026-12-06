"""Training, evaluation and checkpoints of the CtxPL port (re-implemented from CtxPL's ``main.py``, ``train.py``,
``test.py`` and ``CTXPL.criterion``; Hussain & Gondra, CRV 2026, MIT).

Per iteration: a :class:`~localization.data.PairBatchSampler` batch, resampled to ``max_seqlen`` snippets; the forward
pass; the base losses (:func:`localization.losses.base_losses`); the prototype bank updated without gradient; the
alignment loss (and with HNCPs the attraction-repulsion loss); one Adam step. Every ``eval_interval`` iterations the
validation videos are scored (average mAP at tIoU 0.1-0.7, the public selection rule) and the best weights and
prototypes are kept. The public code selects on the **test** split; here the validation split is used, and without
one the last iteration is kept (``docs/video-plan/ctxpl-port.md``).

Checkpoint (``ctxpl_checkpoint.pt``): ``model_state_dict`` (loads strictly into the public ``CTXPL``),
``prototypes`` (:meth:`PrototypeBank.state_dict`), ``classes``, ``d_rgb``, ``d_motion``, ``settings``, ``iteration``.
"""
from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from localization import losses as L
from localization.data import PairBatchSampler, SnippetVideo, training_batch
from localization.model import CtxPLHead
from localization.prototypes import PrototypeBank
from localization.proposals import classification_scores, multi_threshold_proposals, proposals_to_rows

CHECKPOINT_NAME = 'ctxpl_checkpoint.pt'


def loss_weights_from(settings: dict) -> L.LossWeights:
    names = L.LossWeights.__dataclass_fields__
    return L.LossWeights(**{name: float(settings[name]) for name in names if name in settings})


def bank_from(settings: dict, num_classes: int) -> PrototypeBank:
    return PrototypeBank(num_classes, max_per_class=int(settings.get('max_prototypes_per_class', 6)),
                         max_hncp_per_class=int(settings.get('max_hncp_per_class', 8)),
                         momentum=float(settings.get('prototype_momentum', 0.9)),
                         uncertainty_threshold=float(settings.get('uncertainty_threshold', 0.7)),
                         hncp=bool(settings.get('hncp', False)), context=not settings.get('no_context_protos', False),
                         use_snippet_uncertainty=settings.get('use_snippet_uncertainty', 'on') == 'on',
                         update=settings.get('prototype_update', 'reference'),
                         topk_ratio=float(settings.get('ctx_topk_ratio', 0.1)), tau=float(settings.get('ctx_tau', 0.05)),
                         ctx_a=float(settings.get('ctx_a', 0.9)), ctx_b=float(settings.get('ctx_b', 0.1)))


def criterion(outputs: dict, labels: torch.Tensor, pairs, bank: PrototypeBank, weights: L.LossWeights, iteration: float,
              max_iter: float) -> tuple[torch.Tensor, dict]:
    """The public ``CTXPL.criterion``: base losses, prototype update, alignment (+ attraction-repulsion with HNCPs)."""
    n_class = bank.num_classes
    terms, snippet_unc, video_unc = L.base_losses(outputs, labels, pairs, weights, n_class, iteration, max(max_iter, 1))
    bank.update_from_batch(outputs['feat'], labels, video_unc, cas=outputs['cas'], snippet_unc=snippet_unc)
    terms['prototype_loss'] = weights.prototype_loss_weight * bank.alignment_loss(outputs['feat'], labels, video_unc)
    if bank.hncp:
        terms['prototype_attraction_repulsion_loss'] = bank.attraction_repulsion_loss(outputs['feat'], labels)
    total = L.total_loss(terms)
    return total, terms


@torch.no_grad()
def predict(head: CtxPLHead, video: SnippetVideo, device) -> dict:
    """CAS ``[T, C + 1]``, attention ``[T, 1]`` and snippet uncertainty ``[T]`` of one whole video (no resampling)."""
    head.eval()
    x = torch.as_tensor(np.asarray(video.features, dtype=np.float32), device=device).unsqueeze(0)
    out = head(x)
    supp = L.multiply_attention(out['cas'], out['attn'], include_min=True)
    unc = L.snippet_uncertainty(supp, head.num_classes)
    return {'cas': out['cas'][0].cpu().numpy(), 'attn': out['attn'][0].cpu().numpy(), 'uncertainty': unc[0].cpu().numpy()}


def proposal_settings(settings: dict) -> dict:
    return {'class_threshold': float(settings.get('proposal_class_threshold', 0.2)), 'gamma': float(settings.get('gamma_oic', 0.2)),
            'sigma': float(settings.get('nms_sigma', 0.3))}


def localize_videos(head, videos: Sequence[SnippetVideo], classes, settings: dict, device, ambiguous=None,
                    keep_outputs: bool = False) -> dict:
    """Proposals of every video (seconds), video scores, and (optionally) the per-video CAS."""
    rows, scores, labels, outputs = [], [], [], {}
    for video in videos:
        pred = predict(head, video, device)
        props = multi_threshold_proposals(pred['cas'], pred['attn'], **proposal_settings(settings))
        rows.extend(proposals_to_rows(props, video.clock, video.video_id, classes, (ambiguous or {}).get(video.video_id)))
        scores.append(classification_scores(pred['cas']))
        labels.append(video.labels)
        if keep_outputs:
            outputs[video.video_id] = pred
    table = pd.DataFrame(rows, columns=['video-id', 't-start', 't-end', 'label', 'score', 'start_snippet', 'end_snippet'])
    return {'segments': table, 'scores': np.array(scores), 'labels': np.array(labels), 'outputs': outputs}


def ground_truth_table(videos: Sequence[SnippetVideo], classes) -> pd.DataFrame:
    rows = [{'video-id': v.video_id, 't-start': a, 't-end': b, 'label': classes[c]} for v in videos for a, b, c in v.segments]
    return pd.DataFrame(rows, columns=['video-id', 't-start', 't-end', 'label'])


def reference_units(table: pd.DataFrame, clocks: dict, ground_truth: bool) -> pd.DataFrame:
    """Times in snippet units as the public evaluation uses them: ground truth ``round(t * fps / stride)``, predictions
    the snippet indices themselves."""
    out = table.copy()
    if ground_truth:
        factor = out['video-id'].map(lambda v: clocks[v].fps / clocks[v].stride)
        out['t-start'] = (out['t-start'] * factor).round()
        out['t-end'] = (out['t-end'] * factor).round()
    else:
        out['t-start'], out['t-end'] = out['start_snippet'].astype(float), out['end_snippet'].astype(float)
    return out


def score_localization(result: dict, videos: Sequence[SnippetVideo], classes) -> Optional[dict]:
    """With video labels, video classification mAP (and top-1 accuracy over single-label videos); with ground-truth
    segments, detection mAP (tIoU 0.1-0.9) and boundary error in seconds with
    ``evaluators/video/localization_report.py``, and the detection mAP in the public code's snippet units
    (``reference_units``). None when there is neither."""
    from evaluators.video.localization_report import boundary_error, classification_map, detection_map
    metrics = {'n_videos': len(videos)}
    labels = np.asarray(result['labels'])
    if len(labels) and labels.any():
        metrics['classification_map'] = classification_map(result['scores'], labels)['map']
        single = labels.sum(axis=1) == 1
        if single.any():
            hits = np.argmax(result['scores'][single], axis=1) == np.argmax(labels[single], axis=1)
            metrics['classification_accuracy'] = float(hits.mean())
    truth = ground_truth_table(videos, classes)
    if not truth.empty:
        pred = result['segments']
        clocks = {v.video_id: v.clock for v in videos}
        metrics['detection_map'] = detection_map(truth, pred)
        metrics['boundary_error'] = boundary_error(truth, pred, 0.5)
        metrics['reference_units_detection_map'] = detection_map(reference_units(truth, clocks, True),
                                                                 reference_units(pred, clocks, False))
    return metrics if len(metrics) > 1 else None


def _numpy_state(head):
    return {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}


def train_ctxpl(head: CtxPLHead, bank: PrototypeBank, train_videos: Sequence[SnippetVideo], val_videos: Sequence[SnippetVideo],
                classes, settings: dict, device, learning_rate: float, batch_size: int, seed: int, log_path: Optional[Path] = None,
                log: Callable = print, start_iteration: int = 0) -> dict:
    """Train in place. ``settings`` holds the flags of :mod:`localization.config`. Returns the training record; the head
    and bank hold the selected (best validation, else last) weights and prototypes at the end."""
    weights = loss_weights_from(settings)
    max_iter, interval = int(settings['max_iter']), int(settings['eval_interval'])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    sampler = PairBatchSampler(np.stack([v.labels for v in train_videos]), batch_size, int(settings['num_similar']), seed)
    optimizer = torch.optim.Adam(head.parameters(), lr=learning_rate, weight_decay=float(settings['weight_decay']))
    can_select = any(v.segments for v in val_videos)
    best = {'iteration': None, 'score': -1.0, 'state': None, 'bank': None}
    history, running, began = [], [], time.perf_counter()
    writer, handle = None, None
    if log_path is not None:
        handle = open(log_path, 'w', newline='', encoding='utf-8')
    try:
        for itr in range(start_iteration, max_iter):
            index, pairs = sampler.sample()
            feats, labels = training_batch(train_videos, index, int(settings['max_seqlen']), rng)
            head.train()
            outputs = head(torch.as_tensor(feats, device=device))
            total, terms = criterion(outputs, torch.as_tensor(labels, device=device), pairs, bank, weights, itr, max_iter)
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
            running.append(float(total.detach()))
            row = None
            if itr % interval == 0 and itr != 0 or itr == max_iter - 1:
                row = {'iteration': itr, 'loss': float(np.mean(running)), **{k: float(v.detach()) for k, v in terms.items()},
                       'seconds': round(time.perf_counter() - began, 2)}
                running = []
                if can_select:
                    metrics = score_localization(localize_videos(head, val_videos, classes, settings, device), val_videos, classes)
                    score = metrics['detection_map']['averages']['avg_0.1_0.7']
                    row.update(val_map_avg_01_07=score, val_map_05=metrics['detection_map']['map_per_threshold']['0.5'])
                    if score > best['score']:
                        best = {'iteration': itr, 'score': score, 'state': _numpy_state(head), 'bank': copy.deepcopy(bank.state_dict())}
                log(f'Iteration {itr}: loss {row["loss"]:.4f}' + (f', val avg mAP 0.1-0.7 {row["val_map_avg_01_07"]:.4f}'
                                                                 if 'val_map_avg_01_07' in row else ''))
                history.append(row)
                if handle is not None:
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=sorted(set(row) | {'val_map_avg_01_07', 'val_map_05'},
                                                                          key=lambda k: (k != 'iteration', k)))
                        writer.writeheader()
                    writer.writerow(row)
                    handle.flush()
    finally:
        if handle is not None:
            handle.close()
    selected = 'last'
    if best['state'] is not None:
        head.load_state_dict(best['state'])
        bank.load_state_dict(best['bank'], device)
        selected = 'best_validation'
    return {'iterations': max_iter - start_iteration, 'selected': selected, 'best_iteration': best['iteration'],
            'best_val_map_avg_01_07': best['score'] if best['state'] is not None else None, 'history': history,
            'seconds': round(time.perf_counter() - began, 2), 'prototypes': bank.summary()}


# ---------------------------------------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------------------------------------
def save_checkpoint(path, head: CtxPLHead, bank: PrototypeBank, classes, settings: dict, iteration: int, extra=None) -> Path:
    path = Path(path)
    payload = {'format': 'deeptune-ctxpl-1', 'model_state_dict': head.state_dict(), 'prototypes': bank.state_dict(),
               'classes': list(classes), 'd_rgb': head.d_rgb, 'd_motion': head.d_motion, 'num_classes': head.num_classes,
               'settings': dict(settings), 'iteration': int(iteration), **(extra or {})}
    torch.save(payload, path)
    return path


def load_checkpoint(path, device='cpu') -> dict:
    """A DeepTune ctxpl checkpoint, or a bare CtxPL ``state_dict`` (the released ``best_CTXPL.pkl``, or one saved as
    ``{'model_state_dict': ...}`` by the public ``main.py``). Returns a dict with at least ``model_state_dict``."""
    data = torch.load(path, map_location=device, weights_only=False)
    if isinstance(data, dict) and 'model_state_dict' in data:
        return data
    if isinstance(data, dict) and 'classifier.4.weight' in data:
        return {'format': 'ctxpl-state-dict', 'model_state_dict': data}
    raise ValueError(f'{path} is neither a DeepTune ctxpl checkpoint nor a CtxPL state_dict.')


def write_json(path, payload) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, default=str), encoding='utf-8')
