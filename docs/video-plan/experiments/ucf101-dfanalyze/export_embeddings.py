"""The supervisor's request: the final model's embeddings into df-analyze (UCF101 split 1).

The final model is two linear probes (frozen V-JEPA 2 ViT-L and SigLIP features). Each is retrained here with DeepTune's
knowledge representation layer (--added_layers 2 --embed_size N, as in the DenseNet learner) and --save_embeddings, on the
same seed-0 grouped split as the 92.3 % run. This script joins the two N-unit layers per video and writes the df-analyze
export with handlers/dfanalyze_export.py: test rows only (the probes never trained on them), the group column for
df-analyze's --grouper, ids kept in dfanalyze_ids.csv.

    python docs/video-plan/experiments/ucf101-dfanalyze/export_embeddings.py VJEPA_PROBE_DIR SIGLIP_PROBE_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from handlers.dfanalyze_export import SplitBlocks, write_dfanalyze_export  # noqa: E402

META = ('label', 'video_id', 'group')


def load(probe: Path, split: str) -> pd.DataFrame:
    frame = pd.read_parquet(probe / f'embeddings_{split}.parquet')
    return frame.sort_values('video_id').reset_index(drop=True)


def main(vjepa: Path, siglip: Path, out: Path) -> None:
    parts, widths = {}, {}
    for split in ('train', 'val', 'test'):
        a, b = load(vjepa, split), load(siglip, split)
        if not ((a['video_id'] == b['video_id']).all() and (a['label'] == b['label']).all()):
            raise ValueError(f'{split}: the two probes embedded different videos or labels.')
        ea = a.drop(columns=[c for c in META if c in a]).to_numpy(np.float32)
        eb = b.drop(columns=[c for c in META if c in b]).to_numpy(np.float32)
        widths = {'vjepa2': ea.shape[1], 'siglip': eb.shape[1]}
        parts[split] = SplitBlocks(target=a['label'].to_numpy(), video_ids=a['video_id'].astype(str).tolist(),
                                   embedding=np.concatenate([ea, eb], axis=1), groups=a['group'].astype(str).tolist())
    provenance = {'source': 'UCF101 split 1, seed-0 grouped split; train_feature_head.py linear probes with --added_layers 2',
                  'probes': {'vjepa2': str(vjepa), 'siglip': str(siglip)}, 'embedding_widths': widths,
                  'probe_test_metrics': {name: json.loads((p / 'metrics.json').read_text(encoding='utf-8')).get('accuracy')
                                         for name, p in (('vjepa2', vjepa), ('siglip', siglip)) if (p / 'metrics.json').exists()}}
    manifest = write_dfanalyze_export(parts, out, 'cls', rows=('test',), fit_split='train', model_saw_fit_split=True,
                                      provenance=provenance)
    print(json.dumps({k: manifest[k] for k in ('n_rows', 'n_features', 'warnings')}, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
