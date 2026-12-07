"""SigLIP image and text embeddings for video search (feature F1).

Images are prepared exactly as DeepTune's SigLIP frame backbone prepares them (``SiglipClipTransform``: the
checkpoint's resize, antialiased, mean and std 0.5). The embedding is the pooled one
(``vision_model(...).pooler_output``, what the text tower is trained against), not the patch-token mean that a
DeepTune feature cache (``extract_features.py --model_version siglip``) stores.
Text is padded to the checkpoint's 64 tokens, as SigLIP was trained (padding='max_length').

Weights: ``google/siglip-so400m-patch14-384`` (Apache-2.0), the copy the images modality uses.
They load from a local folder or the Hugging Face cache; nothing is downloaded unless ``allow_download``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

DEFAULT_MODEL = 'google/siglip-so400m-patch14-384'
MODEL_LICENCE = 'Apache-2.0 (google/siglip-so400m-patch14-384 model card)'
TEXT_LENGTH = 64


def _features(out):
    """transformers 5 returns an output object from get_*_features; older versions a tensor."""
    return out.pooler_output if hasattr(out, 'pooler_output') else out


def local_snapshot(model: str) -> Optional[Path]:
    """The folder that holds ``model``'s weights: the folder itself, else a complete hub-cache snapshot."""
    folder = Path(str(model))
    if folder.is_dir():
        return folder if any(folder.glob('*.safetensors')) else None
    from spatial.io import hf_hub_cache
    snapshots = hf_hub_cache() / f"models--{str(model).replace('/', '--')}" / 'snapshots'
    for d in sorted(snapshots.glob('*')) if snapshots.is_dir() else []:
        if any(d.glob('*.safetensors')) and (d / 'config.json').is_file():
            return d
    return None


class SiglipEmbedder:
    """``image(frames)`` and ``text(texts)`` -> L2-normalised numpy embeddings; ``info()`` for the index."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = 'auto', allow_download: bool = False,
                 _model=None, _tokenize: Optional[Callable[[Sequence[str]], 'object']] = None):
        import torch
        self.torch = torch
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.name = str(model)
        self.revision = None
        if _model is not None:  # tests: a tiny random SigLIP and a stand-in tokenizer
            self.model, self._tokenize = _model, _tokenize
        else:
            from transformers import AutoTokenizer, SiglipModel
            snapshot = local_snapshot(model)
            if snapshot is None and not allow_download:
                raise FileNotFoundError(
                    f'SigLIP weights for {model!r} are not on this computer. Pass --allow_download to fetch them '
                    '(about 3.5 GB, into the Hugging Face cache; set HF_HOME to put it on another drive), or give '
                    'the folder that holds them with --model.')
            source = str(snapshot) if snapshot else model
            dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
            self.model = SiglipModel.from_pretrained(source, dtype=dtype, local_files_only=snapshot is not None)
            tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=snapshot is not None)
            self._tokenize = lambda texts: tokenizer(list(texts), padding='max_length', max_length=TEXT_LENGTH,
                                                     truncation=True, return_tensors='pt')['input_ids']
            if snapshot is not None and snapshot.parent.name == 'snapshots':
                self.revision = snapshot.name
            self.revision = self.revision or getattr(self.model.config, '_commit_hash', None)
        self.model.to(self.device).eval()
        self.image_size = int(self.model.config.vision_config.image_size)
        self.dim = int(self.model.config.vision_config.hidden_size)
        self.dtype = next(self.model.parameters()).dtype

    def info(self) -> dict:
        return {'name': self.name, 'revision': self.revision, 'dim': self.dim, 'family': 'siglip',
                'logit_scale': float(self.model.logit_scale.detach().float().exp()),
                'logit_bias': float(self.model.logit_bias.detach().float()), 'licence': MODEL_LICENCE}

    def preprocess(self, frames: Sequence[np.ndarray]):
        """RGB uint8 [H, W, 3] frames -> pixel values [B, 3, S, S] (the frame backbone's transform)."""
        torch = self.torch
        import torch.nn.functional as F
        out = []
        for f in frames:
            x = torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1)[None].float() / 255.0
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode='bicubic', align_corners=False,
                              antialias=True)
            out.append((x.clamp(0.0, 1.0) - 0.5) / 0.5)
        return torch.cat(out, 0)

    def image(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        if len(frames) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self.torch.inference_mode():
            pixels = self.preprocess(frames).to(self.device, self.dtype)
            emb = _features(self.model.get_image_features(pixel_values=pixels)).float()
        return _normalise(emb.cpu().numpy())

    def text(self, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            raise ValueError('no text given')
        with self.torch.inference_mode():
            ids = self._tokenize(list(texts)).to(self.device)
            emb = _features(self.model.get_text_features(input_ids=ids)).float()
        return _normalise(emb.cpu().numpy())


def _normalise(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(n > 0, n, 1.0)).astype(np.float32)


def tiny_siglip(seed: int = 0, image_size: int = 32, dim: int = 16, vocab: int = 64):
    """An untrained tiny SigLIP for tests and CPU smoke runs (no download), and a tokenizer that maps characters to
    ids, padded to 16."""
    import torch
    from transformers import SiglipConfig, SiglipModel
    torch.manual_seed(seed)
    cfg = SiglipConfig(
        text_config=dict(vocab_size=vocab, hidden_size=dim, intermediate_size=2 * dim, num_hidden_layers=1,
                         num_attention_heads=2, max_position_embeddings=16, projection_size=dim, pad_token_id=0,
                         bos_token_id=1, eos_token_id=2),
        vision_config=dict(hidden_size=dim, intermediate_size=2 * dim, num_hidden_layers=1, num_attention_heads=2,
                           image_size=image_size, patch_size=8))
    model = SiglipModel(cfg).eval()

    def tokenize(texts):
        rows = [[3 + (ord(c) % (vocab - 3)) for c in t][:16] for t in texts]
        return torch.tensor([r + [0] * (16 - len(r)) for r in rows], dtype=torch.long)
    return model, tokenize
