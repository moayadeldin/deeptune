"""Pictures of an explanation: heatmap over the frames the model saw, a contact sheet, the importance curve."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np


def display_frames(clip) -> np.ndarray:
    """The clip as the model got it ([T, C, H, W], normalised) shown as RGB uint8 [T, H, W, 3]: each colour channel
    is stretched over the clip's own range, so what the model saw is visible whatever its normalisation was."""
    x = np.asarray(clip.detach().float().cpu() if hasattr(clip, 'detach') else clip, dtype=np.float32)
    if x.shape[1] == 1:
        x = np.repeat(x, 3, axis=1)
    x = x[:, :3]
    low = x.min(axis=(0, 2, 3), keepdims=True)
    high = x.max(axis=(0, 2, 3), keepdims=True)
    x = (x - low) / np.where(high > low, high - low, 1.0)
    return (x.transpose(0, 2, 3, 1) * 255).round().astype(np.uint8)


def overlay(frames: np.ndarray, saliency: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Heatmap (JET: blue low, red high) blended over each frame; both [T, H, W(, 3)]."""
    import cv2
    out = []
    for frame, sal in zip(frames, saliency):
        heat = cv2.applyColorMap((np.clip(sal, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
        out.append(((1 - alpha) * frame + alpha * heat).round().astype(np.uint8))
    return np.stack(out)


def contact_sheet(frames: np.ndarray, columns: int = 8, tile: int = 160, labels: Optional[Sequence[str]] = None,
                  path=None) -> np.ndarray:
    """Frames side by side (rows of ``columns``), each scaled to ``tile`` px wide, with an optional label."""
    import cv2
    T, H, W = frames.shape[:3]
    th = max(1, round(H * tile / W))
    columns = max(1, min(columns, T))
    rows = -(-T // columns)
    sheet = np.full((rows * (th + 18), columns * tile, 3), 255, np.uint8)
    for i, frame in enumerate(frames):
        r, c = divmod(i, columns)
        y, x = r * (th + 18), c * tile
        sheet[y:y + th, x:x + tile] = cv2.resize(frame, (tile, th), interpolation=cv2.INTER_AREA)
        if labels is not None:
            cv2.putText(sheet, str(labels[i]), (x + 3, y + th + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1,
                        cv2.LINE_AA)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), sheet[:, :, ::-1])
    return sheet


def importance_plot(values: np.ndarray, labels: Sequence[str], path, title: str) -> Path:
    """A bar per frame: how much the target's log-odds drop when that frame is hidden."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 2.4), dpi=110)
    colours = ['#c0392b' if v > 0 else '#7f8c8d' for v in values]
    ax.bar(np.arange(len(values)), values, color=colours)
    ax.set_xticks(np.arange(len(values)), [str(x) for x in labels], fontsize=7)
    ax.set_xlabel('sampled frame (as the model got them)', fontsize=8)
    ax.set_ylabel('drop in log-odds', fontsize=8)
    ax.axhline(0, color='black', linewidth=0.6)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def write_mp4(frames: np.ndarray, path, fps: float = 4.0, repeat: int = 1) -> Path:
    """Frames as an MP4 (mp4v), each shown ``repeat`` times so a short clip can be watched."""
    import cv2
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    H, W = frames.shape[1:3]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    if not writer.isOpened():
        raise ValueError(f'cannot write {path}')
    try:
        for frame in frames:
            for _ in range(max(1, repeat)):
                writer.write(frame[:, :, ::-1].copy())
    finally:
        writer.release()
    return path
