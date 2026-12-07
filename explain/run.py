"""``infer.py --explain``: explanations for the first videos of an inference run (feature F3).

The model and the clip come from the same code as the predictions (utils.build_video_model, the run's recorded
sampling through open_video_dataset), one clip per video; test-time crops are not used, so the explained
probability can differ a little from a prediction made with --test_crops / --test_clips. For each video,
``<out>/explanations/<n>_<name>/`` gets:

- ``saliency_sheet.png`` - each sampled frame with the Grad-CAM (or gradient x input) heatmap over it;
- ``frames_sheet.png`` - the same frames without it;
- ``overlay.mp4`` - the overlaid frames as a short video;
- ``temporal_importance.png`` and the numbers in ``explanation.json`` - the drop in the explained class's
  log-odds when each frame is hidden (temporal occlusion; the probability drop is recorded too);
- ``explanation.json`` - method, layer, the explained class (always the *predicted* class, also when the prediction
  averaged several clips or crops; ``agrees_with_single_clip`` says whether this one clip alone gives it too), per-frame
  importance and saliency mass, and with ``--explain_sanity`` the randomised-weights check (three draws);
- with ``--explain_masks`` (Segment output: ``<folder>/<video stem>/masks.npz``, or a CSV ``video,masks``): the
  background-reliance score of the heatmap against the subject mask (:mod:`explain.background`) in
  ``explanation.json``, and over all explained videos ``explanations/background_reliance.csv`` / ``.json``.

A video that cannot be explained is skipped with a warning; its prediction is kept.

These show what the model's output depends on; they are not proof that the model is right.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from explain import render
from explain import video_saliency as vs


def load_model(checkpoint, model_version, num_classes, added_layers, embed_size, freeze_backbone, mode, use_peft,
               pooling, lora_rank=None, device='cpu'):
    from utils import build_video_model
    model = build_video_model(model_version=model_version, num_classes=num_classes, added_layers=added_layers,
                              embed_size=embed_size, freeze_backbone=freeze_backbone, mode=mode, use_peft=use_peft,
                              pooling=pooling, lora_rank=lora_rank)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device).eval()


def clip_dataset(df: pd.DataFrame, model_version: str, num_frames: int, video_options):
    """One clip per row (``dataset[i][0]``), made exactly as predict_video makes them (without test-time clips or
    crops)."""
    from dataclasses import replace

    from datasets.video_datasets import native_video_transform, open_video_dataset
    from inference.video import transformations  # the very transform the predictions used
    options = replace(video_options, test_clips=1) if hasattr(video_options, 'test_clips') else video_options
    data = df.drop(columns=['labels']) if 'labels' in df.columns else df
    return open_video_dataset(data, transform=transformations, num_frames=num_frames,
                              clip_transform=native_video_transform(model_version), options=options, num_clips=1)


def clips_of(df: pd.DataFrame, model_version: str, num_frames: int, video_options):
    dataset = clip_dataset(df, model_version, num_frames, video_options)
    for i in range(len(dataset)):
        yield i, dataset[i][0]


def find_masks(masks: Optional[Path], video) -> Optional[Path]:
    """The Segment ``masks.npz`` of ``video``: ``<masks>/<stem>/masks.npz`` (or ``<masks>/masks.npz`` when the
    folder is this one video's Segment output), or the ``masks`` column of a CSV with ``video,masks`` (matched by
    path, then by file name). None when there is none."""
    if masks is None or not isinstance(video, (str, Path)):
        return None
    masks, video = Path(masks), Path(video)
    if masks.suffix.lower() == '.csv':
        table = pd.read_csv(masks)
        by_path = lambda p: str(Path(str(p)).expanduser().resolve()).lower()
        by_name = lambda p: Path(str(p)).name.lower()
        for key in (by_path, by_name):
            hit = table[table['video'].map(key) == key(video)]
            if len(hit):
                found = Path(str(hit['masks'].iloc[0]))
                found = found if found.is_absolute() else masks.parent / found
                return found if found.is_file() else None
        return None
    nested = masks / video.stem / 'masks.npz'
    if nested.is_file():
        return nested
    single = masks / 'masks.npz'
    summary = masks / 'summary.json'
    if single.is_file() and summary.is_file():  # one video's output: only when it names this video
        if json.loads(summary.read_text(encoding='utf-8')).get('video') == video.name:
            return single
    return None


def explain_clip(model, clip: torch.Tensor, out_dir: Path, class_names: dict, window: int = 1, sanity: bool = False,
                 title: str = '', device='cpu', target: Optional[int] = None,
                 prediction_confidence: Optional[float] = None, subject=None, keep: Optional[dict] = None) -> dict:
    """Explain ``target`` (the predicted class; the clip's own top class when None) on one clip. ``subject`` =
    ``(mask [T, H, W], known [T])`` in the clip's own geometry adds the background-reliance score; ``keep`` (a dict)
    receives the heatmap and the frames the model saw, for baselines across clips."""
    clip = clip.to(device).float()
    if clip.dim() == 5:  # [N, T, C, H, W] from a multi-clip dataset: the first clip
        clip = clip[0]
    with torch.no_grad():
        single_top = int(model(clip.unsqueeze(0)).argmax(1)[0])
    target = single_top if target is None else int(target)
    sal = vs.gradcam(model, clip, target)
    occ = vs.temporal_occlusion(model, clip, target, window)
    importance = occ.importance
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = render.display_frames(clip)
    T = len(frames)
    labels = [str(k + 1) for k in range(T)]
    overlaid = render.overlay(frames, sal.saliency)
    render.contact_sheet(overlaid, labels=labels, path=out_dir / 'saliency_sheet.png')
    render.contact_sheet(frames, labels=labels, path=out_dir / 'frames_sheet.png')
    render.write_mp4(overlaid, out_dir / 'overlay.mp4', fps=4.0, repeat=2)
    name = class_names.get(target, str(target))
    render.importance_plot(importance, labels, out_dir / 'temporal_importance.png',
                           f'{title}: hiding a frame lowers the log-odds of {name} by' if title
                           else f'Hiding a frame lowers the log-odds of {name} by')
    record = {
        'kind': 'model_output', 'explained_class': name, 'explained_index': target,
        'probability': round(occ.probability, 4), 'prediction_confidence': prediction_confidence,
        'single_clip_class': class_names.get(single_top, str(single_top)),
        'agrees_with_single_clip': single_top == target,
        'method': sal.method, 'layer': sal.layer, 'notes': sal.notes,
        'frames': T, 'temporal_occlusion': {'window_frames': occ.window, 'fill': 'mean colour (0 after normalisation)',
                                            'unit': 'log-odds of the explained class',
                                            'drop_per_frame': [round(float(v), 4) for v in importance],
                                            'probability_drop_per_frame': [round(float(v), 4)
                                                                           for v in occ.probability_drop],
                                            'most_important_frame': occ.most_important_frame},
        'saliency_mass_per_frame': [round(float(v), 4) for v in
                                    (sal.saliency.sum(axis=(1, 2)) / max(sal.saliency.sum(), 1e-12))],
        'files': {'saliency_sheet': 'saliency_sheet.png', 'frames_sheet': 'frames_sheet.png',
                  'overlay': 'overlay.mp4', 'temporal_importance': 'temporal_importance.png'},
    }
    random_maps: list = []
    if sanity:  # the maps are kept: the background-reliance baseline reuses them (same layer, no fallback, 3 seeds)
        record['sanity_check'] = vs.sanity_check(model, clip, sal, keep_maps=random_maps)
    if keep is not None:
        keep.update(saliency=sal.saliency, seen=sal.seen_frames)
    if subject is not None:
        from explain import background
        mask, known = subject
        score = background.reliance(sal.saliency, mask, known, sal.seen_frames)
        score['centre_prior_ratio'] = background.reliance(background.centre_prior(sal.saliency.shape), mask, known,
                                                          sal.seen_frames)['ratio']
        if random_maps:  # geometric mean over the random-weight draws; blank draws give no ratio
            ratios = [background.reliance(m.saliency, mask, known, sal.seen_frames)['ratio'] for m in random_maps]
            ratios = [r for r in ratios if np.isfinite(r) and r > 0]
            score['random_weights_ratio'] = float(np.exp(np.mean(np.log(ratios)))) if ratios else float('nan')
            score['random_weights_draws'] = len(ratios)
            score['random_weights_method'] = random_maps[0].method
        score['method'] = sal.method
        if sal.seen_frames is not None:
            score['seen_frames'] = [f + 1 for f in sal.seen_frames]
        record['background_reliance'] = {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v)
                                         for k, v in score.items()}
    (out_dir / 'explanation.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record


def explain_predictions(df: pd.DataFrame, predictions: pd.DataFrame, out: Path, checkpoint, model_version,
                        num_classes, added_layers, embed_size, freeze_backbone, mode, use_peft, num_frames, pooling,
                        label_mapping: Optional[dict], video_options, lora_rank=None, max_videos: int = 3,
                        window: int = 1, sanity: bool = False, device='cpu', log=print,
                        masks: Optional[Path] = None) -> pd.DataFrame:
    """Explain the first ``max_videos`` rows; adds an ``explanation`` column (folder, relative to ``out``). With
    ``masks`` (see :func:`find_masks`) also scores background reliance."""
    if mode != 'cls':
        raise ValueError('--explain is for classification runs')
    model = load_model(checkpoint, model_version, num_classes, added_layers, embed_size, freeze_backbone, mode,
                       use_peft, pooling, lora_rank, device)
    names = {int(v): str(k) for k, v in (label_mapping or {}).items()}
    column = [''] * len(predictions)
    rows = df.head(max_videos).reset_index(drop=True)
    predicted = predictions['predicted_class'].tolist() if 'predicted_class' in predictions else []
    confidence = predictions['confidence'].tolist() if 'confidence' in predictions else []
    dataset = clip_dataset(rows, model_version, num_frames, video_options)
    reliance_rows, kept = [], []  # kept: (row index, heatmap, seen frames, mask, known) for the other-mask baseline
    for i in range(len(rows)):
        source = rows['videos'].iloc[i]
        stem = Path(source).stem if isinstance(source, (str, Path)) else f'clip{i}'
        folder = out / 'explanations' / f'{i + 1:03d}_{"".join(c if c.isalnum() or c in "-_." else "_" for c in stem)[:40]}'
        subject, mask_note = None, ''
        if masks is not None:
            mask_file = find_masks(masks, source)
            if mask_file is None:
                mask_note = 'no Segment masks for this video'
            else:
                try:
                    from explain import background
                    mask, known, _ = background.clip_masks(dataset, i, background.load_masks(mask_file))
                    subject = (mask, known)
                except Exception as exc:  # noqa: BLE001 - reported; the explanation still runs
                    mask_note = f'masks not usable: {type(exc).__name__}: {exc}'
            if mask_note:
                log(f'WARNING: {stem}: {mask_note}; no background-reliance score.')
        keep: dict = {}
        try:  # one video that cannot be explained must not cost the predictions
            clip = dataset[i][0]  # a video that cannot be decoded fails here, alone
            record = explain_clip(model, clip, folder, names, window, sanity, title=stem, device=device,
                                  target=int(predicted[i]) if i < len(predicted) else None,
                                  prediction_confidence=float(confidence[i]) if i < len(confidence) else None,
                                  subject=subject, keep=keep)
        except Exception as exc:  # noqa: BLE001 - reported, the prediction stays
            log(f'WARNING: could not explain {stem}: {type(exc).__name__}: {exc}')
            continue
        if masks is not None:
            score = record.get('background_reliance', {})
            reliance_rows.append({'video': str(source), 'clip': i + 1, 'explained_class': record['explained_class'],
                                  'method': record['method'], 'note': mask_note or score.get('reason', ''),
                                  **{k: score.get(k, float('nan')) for k in RELIANCE_COLUMNS}})
            if subject is not None:
                kept.append((len(reliance_rows) - 1, keep['saliency'], keep['seen'], *subject))
        column[i] = str(folder.relative_to(out)).replace('\\', '/')
        frame = record['temporal_occlusion']['most_important_frame']
        sanity_text = ''
        if sanity:
            check = record['sanity_check']
            sanity_text = f"; sanity check {check['status'].upper()} (max |rank correlation| {check['rank_correlation']})"
        log(f'Explained {stem}: {record["explained_class"]} ({record["probability"]:.2f}) by {record["method"]}; '
            + (f'most important frame {frame}' if frame else 'no single frame stands out') + sanity_text)
    if masks is not None:
        other_mask_baseline(reliance_rows, kept)
        write_reliance_summary(out / 'explanations', reliance_rows, sanity, log)
    predictions = predictions.copy()
    predictions['explanation'] = column[:len(predictions)]
    return predictions


RELIANCE_COLUMNS = ('subject_share', 'subject_area', 'ratio', 'normalised_share', 'saliency_outside_mask',
                    'centre_prior_ratio', 'random_weights_ratio', 'frames_used', 'frames')


def other_mask_baseline(rows: list, kept: list) -> None:
    """``other_mask_ratio``: each clip's heatmap scored against the mask of the next clip from another video (same
    clip geometry), so a heatmap that sits where subjects usually are, rather than on this subject, is caught."""
    from explain import background
    for k, (row, saliency, seen, _mask, _known) in enumerate(kept):
        for step in range(1, len(kept)):
            other_row, _s, _seen, mask, known = kept[(k + step) % len(kept)]
            if rows[other_row]['video'] != rows[row]['video'] and mask.shape == saliency.shape:
                rows[row]['other_mask_ratio'] = background.reliance(saliency, mask, known, seen)['ratio']
                break


def write_reliance_summary(folder: Path, rows: list, sanity: bool, log=print) -> dict:
    """``background_reliance.csv`` (one row per explained clip) and ``background_reliance.json``: summaries over clips
    (intervals resample whole videos) and paired comparisons with the baselines on the same clips."""
    from explain import background
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / 'background_reliance.csv', index=False)
    summary = {'unit': 'ratio = share of the heatmap on the subject / share of the frames the subject covers '
                       '(1 = a uniform heatmap); normalised_share = (share - area) / (1 - area) (0 = uniform, '
                       '1 = all on the subject)',
               'min_videos_for_interval': background.MIN_VIDEOS_FOR_CI,
               'ratio': background.summarise(rows, 'ratio'),
               'normalised_share': background.summarise(rows, 'normalised_share'),
               'centre_prior_ratio': background.summarise(rows, 'centre_prior_ratio'),
               'other_mask_ratio': background.summarise(rows, 'other_mask_ratio'),
               'vs_centre_prior': background.paired(rows, 'ratio', 'centre_prior_ratio'),
               'vs_other_mask': background.paired(rows, 'ratio', 'other_mask_ratio')}
    if sanity:
        summary['random_weights_ratio'] = background.summarise(rows, 'random_weights_ratio')
        summary['vs_random_weights'] = background.paired(rows, 'ratio', 'random_weights_ratio')
    (folder / 'background_reliance.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    r = summary['ratio']
    if r['clips_scored']:
        interval = (f"95 % CI {r['ci95'][0]:.2f}-{r['ci95'][1]:.2f}" if r['ci95'] else r['ci_note'])
        c = summary['vs_centre_prior']
        log(f"Heatmap on the subject over {r['clips_scored']} clip(s) of {r['videos']} video(s): {r['geometric_mean']:.2f}x "
            f"a uniform map (geometric mean; {interval}); {c['times_larger']:.2f}x a centred Gaussian on the same clips. "
            f"Details in {folder / 'background_reliance.csv'}")
    else:
        log('Background reliance: no explained clip had usable masks.')
    return summary
