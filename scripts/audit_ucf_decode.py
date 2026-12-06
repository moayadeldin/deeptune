"""Check every UCF101 video's sampled frames against independent sequential PyAV decoding."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import av
import numpy as np
import pandas as pd
from datasets.video_io import VideoReader


def audit_video(path, samples=16):
    with VideoReader(path, backend='pyav') as reader:
        meta = reader.metadata()
        wanted = np.linspace(0, meta.frame_count - 1, samples).astype(int)
        actual = reader.get_frames(wanted)
        wanted_set = set(wanted)
        expected = {}
        count = 0
        with av.open(str(path)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index in wanted_set:
                    image = frame.to_ndarray(format='rgb24')
                    if meta.rotation:
                        image = np.ascontiguousarray(np.rot90(image, k=int(round(meta.rotation / 90)) % 4))
                    expected[index] = image
                count += 1
        if count != meta.frame_count:
            raise ValueError(f'Decoded count differs: {path}: {count} vs {meta.frame_count}')
        for slot, index in enumerate(wanted):
            if not np.array_equal(actual[slot], expected[index]):
                raise ValueError(f'Seek/ordinal pixel mismatch: {path}, displayed frame {index}')
        return dict(videos=str(path), decoded_frames=count, sampled_indices=wanted.tolist(),
                    pixels_sha256=hashlib.sha256(actual.tobytes()).hexdigest(), variable_fps=meta.variable_fps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifests', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cohort = pd.concat([pd.read_parquet(args.manifests / 'split1' / name) for name in ('development.parquet', 'test.parquet')])
    if len(cohort) != 13320 or cohort.videos.nunique() != 13320 or cohort.labels.nunique() != 101:
        raise ValueError('The audit requires the complete official UCF101 cohort')
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    checked = 0
    with (args.out / 'videos.jsonl').open('x', encoding='utf-8') as handle:
        for path in sorted(cohort.videos):
            record = audit_video(path)
            handle.write(json.dumps(record) + '\n')
            checked += 1
            if checked % 100 == 0:
                handle.flush()
                print(f'Pixel-exact videos: {checked}/13320; {time.time()-started:.1f}s', flush=True)
    result = dict(videos=checked, classes=101, samples_per_video=16, sequential_pixel_comparison=True,
                  elapsed_seconds=time.time()-started)
    (args.out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)
