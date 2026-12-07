"""F1 on real data: zero-shot UCF101 labels and text-to-video retrieval with search_videos' own code, no training.

    python docs/video-plan/experiments/text-search/eval_ucf101_zero_shot.py \
        --test_df <data>/manifests/ucf101/split1/test.parquet \
        --out <data>/results/f1-text-search-ucf101

Protocol: zero-shot, no UCF101 labels used, the 101 class names (CamelCase split, lowercase), the 3 fixed CLI
templates (analysis.video_search.DEFAULT_TEMPLATES, committed before any result was seen), SigLIP so400m, one frame
per second. The index is built with the product's build_index (``search_videos.py --add``), so it holds SigLIP's
pooled image embeddings. (A DeepTune feature cache cannot be used: it stores the patch-token mean, another space.)

Measured on the 3,783 split-1 test videos:
- zero-shot top-1 / top-5 of analysis.video_search.zero_shot_labels (video mean embedding);
- text-to-video retrieval per class prompt, scored two ways: the video's best sample (what a search's peak is;
  favours long clips, which have more samples) and the video's mean embedding (what the labels use);
  mean AP and precision at 10.
95 % intervals: bootstrap over the actor-and-scene groups (all clips of a group are drawn together), 1,000 draws,
for top-1, top-5 and both mAPs. Chance: top-1 1/101; AP of a random ranking = the class's share of the videos.

Not comparable with the supervised probes (88-89 %, trained on split-1 training videos, patch-mean features): a
different protocol, never to be put in one table as a competitor. SigLIP was pre-trained on WebLI, which may hold
frames of these YouTube videos; that cannot be ruled out.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from analysis import video_search as vs  # noqa: E402


def average_precision(scores: np.ndarray, relevant: np.ndarray) -> float:
    order = np.argsort(-scores, kind='stable')
    hits = relevant[order].astype(float)
    if hits.sum() == 0:
        return float('nan')
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def mean_ap(scores: np.ndarray, truth: np.ndarray, classes) -> float:
    return float(np.nanmean([average_precision(scores[:, j], truth == c) for j, c in enumerate(classes)]))


def group_bootstrap(stat, groups: np.ndarray, draws: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95 % interval of ``stat(rows)`` with whole groups resampled."""
    rng = np.random.default_rng(seed)
    names, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(names))]
    values = []
    for _ in range(draws):
        pick = rng.integers(0, len(names), len(names))
        values.append(stat(np.concatenate([members[g] for g in pick])))
    return float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))


def main(argv=None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument('--test_df', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--model', default=None)
    p.add_argument('--device', default='auto')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--draws', type=int, default=1000)
    args = p.parse_args(argv)
    from analysis.siglip_embedder import DEFAULT_MODEL, SiglipEmbedder
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test = pd.read_parquet(args.test_df)
    classes = sorted(test['labels'].unique())
    embedder = SiglipEmbedder(args.model or DEFAULT_MODEL, device=args.device)
    info = embedder.info()

    index = vs.SearchIndex.open_or_create(out / 'index', info, 1.0)
    build = vs.build_index([Path(v) for v in test['videos']], index, embedder, batch_size=args.batch_size, prune=False,
                           log=lambda m: None)
    t_index = time.time() - started
    by_path = {Path(r.path).name.lower(): r for r in index.records}
    missing = [v for v in test['videos'] if Path(v).name.lower() not in by_path]
    if missing:
        raise SystemExit(f'{len(missing)} test videos could not be indexed, e.g. {missing[:3]}')

    rows = {r['video'].lower(): r for r in vs.zero_shot_labels(index, embedder, classes, top=5)}
    preds = [[rows[Path(v).name.lower()][f'label_{k}'] for k in range(1, 6)] for v in test['videos']]
    truth = test['labels'].to_numpy()
    groups = test['group'].to_numpy()
    top1 = np.array([p[0] == t for p, t in zip(preds, truth)], float)
    top5 = np.array([t in p for p, t in zip(preds, truth)], float)

    class_emb = np.stack([vs.text_query_embedding(embedder, vs.class_phrase(c), vs.DEFAULT_TEMPLATES)
                          for c in classes])
    best = np.zeros((len(test), len(classes)), np.float32)
    mean = np.zeros_like(best)
    samples = np.zeros(len(test), int)
    for i, v in enumerate(test['videos']):
        _, emb = index.load(by_path[Path(v).name.lower()].video_id)
        best[i] = (emb @ class_emb.T).max(0)
        mean[i] = vs.normalize(emb.mean(0)) @ class_emb.T
        samples[i] = len(emb)

    per_class = []
    for j, c in enumerate(classes):
        relevant = truth == c
        per_class.append({'class': c, 'phrase': vs.class_phrase(c), 'test_videos': int(relevant.sum()),
                          'ap_best_sample': average_precision(best[:, j], relevant),
                          'ap_mean_embedding': average_precision(mean[:, j], relevant),
                          'precision_at_10_best': float(relevant[np.argsort(-best[:, j], kind='stable')[:10]].mean()),
                          'chance_ap': float(relevant.mean()), 'zero_shot_recall': float(top1[relevant].mean()),
                          'mean_samples': float(samples[relevant].mean())})
    table = pd.DataFrame(per_class).sort_values('ap_best_sample')
    table.to_csv(out / 'per_class.csv', index=False)
    pd.DataFrame({'video': test['videos'], 'label': truth, 'pred_1': [p[0] for p in preds], 'group': groups,
                  'samples': samples}).to_csv(out / 'predictions.csv', index=False)

    ci = lambda stat: group_bootstrap(stat, groups, args.draws)  # noqa: E731
    result = {
        'kind': 'measured',
        'protocol': 'zero-shot, no UCF101 labels, 101 class names, 3 fixed templates, SigLIP so400m pooled image '
                    'embedding, 1 frame/s; split-1 test videos',
        'model': info['name'], 'model_revision': info['revision'], 'templates': list(vs.DEFAULT_TEMPLATES),
        'templates_chosen_on_test': False, 'test_videos': int(len(test)), 'classes': len(classes),
        'groups': int(len(np.unique(groups))), 'bootstrap': f'{args.draws} draws over groups',
        'top1': float(top1.mean()), 'top1_ci95': ci(lambda r: top1[r].mean()),
        'top5': float(top5.mean()), 'top5_ci95': ci(lambda r: top5[r].mean()),
        'chance_top1': 1 / len(classes),
        'map_best_sample': float(table['ap_best_sample'].mean()),
        'map_best_sample_ci95': ci(lambda r: mean_ap(best[r], truth[r], classes)),
        'map_mean_embedding': float(table['ap_mean_embedding'].mean()),
        'map_mean_embedding_ci95': ci(lambda r: mean_ap(mean[r], truth[r], classes)),
        'precision_at_10_best_sample': float(table['precision_at_10_best'].mean()),
        'chance_map': float(table['chance_ap'].mean()),
        'worst_classes_ap': table.head(5)[['class', 'ap_best_sample']].to_dict('records'),
        'best_classes_ap': table.tail(5)[['class', 'ap_best_sample']].to_dict('records'),
        'index_build': build, 'index_seconds': round(t_index, 1), 'seconds': round(time.time() - started, 1),
        'caveat': 'SigLIP was pre-trained on WebLI, which may contain frames of these videos.',
    }
    (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('top1', 'top1_ci95', 'top5', 'top5_ci95', 'map_best_sample',
                                               'map_best_sample_ci95', 'map_mean_embedding', 'map_mean_embedding_ci95',
                                               'chance_map', 'index_seconds', 'seconds')}, indent=2))
    return result


if __name__ == '__main__':
    main()
