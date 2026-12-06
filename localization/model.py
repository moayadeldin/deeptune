"""``CtxPLHead``: the CtxPL / DELU / CO2-Net network on snippet features.

Re-implemented from ``model.py`` of CtxPL (Hussain & Gondra, CRV 2026, MIT; github.com/moayadeldin/CtxPL), which
inherits the architecture of DELU (ECCV 2022) and CO2-Net (MM 2021). Attribute names and parameter shapes are those
of the public ``CTXPL`` class (``vAttn``, ``fAttn``, ``feat_encoder``, ``fusion``, ``classifier`` and the buffer
``prototype_counts``), so its released ``state_dict`` loads with ``strict=True``. Differences, all listed in
``docs/video-plan/ctxpl-port.md``:

- the stream widths are parameters (``d_rgb``, ``d_motion``) instead of the hard-coded 1024 + 1024 = 2048;
- no ``torch.set_default_tensor_type('torch.cuda.FloatTensor')`` or ``.cuda()``: the module runs where it is moved;
- one ``forward`` (the public class defines the same one twice);
- prototypes are not stored on the module but in :class:`localization.prototypes.PrototypeBank`, saved next to the
  weights (the public code keeps them in plain dicts that ``state_dict`` never sees).

Input ``[B, T, d_rgb + d_motion]`` (RGB stream first). Output dict: ``feat`` ``[B, T, D]`` (fused features),
``cas`` ``[B, T, C + 1]`` (class activation sequence, background last), ``attn``, ``v_atn``, ``f_atn`` ``[B, T, 1]``.
"""
from __future__ import annotations

import torch
from torch import nn


def weights_init(module: nn.Module) -> None:
    """Kaiming-uniform weights and zero biases for every conv / linear layer, as the public code initialises."""
    name = module.__class__.__name__
    if 'Conv' in name or 'Linear' in name:
        nn.init.kaiming_uniform_(module.weight)
        if module.bias is not None:
            module.bias.data.fill_(0)


class CrossModalAttention(nn.Module):
    """One stream's features filtered by attention computed from the other stream (public ``BWA_fusion_dropout_feat_v2``).

    ``channel_conv`` sees the time-averaged own stream, ``bit_wise_attn`` the other stream; their product gates the own
    features, and ``attention`` turns the gated features into a per-snippet attention in [0, 1]."""

    def __init__(self, d_self: int, d_other: int, hidden: int = 512, dropout: float = 0.5):
        super().__init__()
        self.bit_wise_attn = nn.Sequential(nn.Conv1d(d_other, d_self, 3, padding=1), nn.LeakyReLU(0.2), nn.Dropout(dropout))
        self.channel_conv = nn.Sequential(nn.Conv1d(d_self, d_self, 3, padding=1), nn.LeakyReLU(0.2), nn.Dropout(dropout))
        self.attention = nn.Sequential(nn.Conv1d(d_self, hidden, 3, padding=1), nn.LeakyReLU(0.2), nn.Dropout(dropout),
                                       nn.Conv1d(hidden, hidden, 3, padding=1), nn.LeakyReLU(0.2),
                                       nn.Conv1d(hidden, 1, 1), nn.Dropout(dropout), nn.Sigmoid())
        self.channel_avg = nn.AdaptiveAvgPool1d(1)

    def forward(self, own: torch.Tensor, other: torch.Tensor):
        """``own`` ``[B, d_self, T]``, ``other`` ``[B, d_other, T]`` -> (attention ``[B, 1, T]``, filtered ``[B, d_self, T]``)."""
        channel_attn = self.channel_conv(self.channel_avg(own))
        bit_wise_attn = self.bit_wise_attn(other)
        filtered = torch.sigmoid(bit_wise_attn * channel_attn) * own
        return self.attention(filtered), filtered


class CtxPLHead(nn.Module):
    """CtxPL's network. ``feat_encoder`` is unused in the forward pass, as in the public code; it is kept so that
    checkpoints load strictly. ``prototype_counts`` is a buffer the public code registers and never updates."""

    def __init__(self, num_classes: int, d_rgb: int = 1024, d_motion: int = 1024, dropout_ratio: float = 0.7):
        super().__init__()
        if num_classes < 1 or d_rgb < 1 or d_motion < 1:
            raise ValueError('num_classes, d_rgb and d_motion must be positive.')
        self.num_classes, self.d_rgb, self.d_motion = int(num_classes), int(d_rgb), int(d_motion)
        width = self.d_rgb + self.d_motion
        self.vAttn = CrossModalAttention(self.d_rgb, self.d_motion)
        self.fAttn = CrossModalAttention(self.d_motion, self.d_rgb)
        self.feat_encoder = nn.Sequential(nn.Conv1d(width, width, 3, padding=1), nn.LeakyReLU(0.2), nn.Dropout(dropout_ratio))
        self.fusion = nn.Sequential(nn.Conv1d(width, width, 1, padding=0), nn.LeakyReLU(0.2), nn.Dropout(dropout_ratio))
        self.classifier = nn.Sequential(nn.Dropout(dropout_ratio), nn.Conv1d(width, width, 3, padding=1), nn.LeakyReLU(0.2),
                                        nn.Dropout(0.7), nn.Conv1d(width, self.num_classes + 1, 1))
        self.register_buffer('prototype_counts', torch.zeros(self.num_classes))
        self.apply(weights_init)

    @property
    def feature_size(self) -> int:
        return self.d_rgb + self.d_motion

    def forward(self, inputs: torch.Tensor) -> dict:
        if inputs.dim() != 3 or inputs.shape[-1] != self.feature_size:
            raise ValueError(f'Expected snippet features [B, T, {self.feature_size}] (rgb {self.d_rgb} + motion '
                             f'{self.d_motion}), got {tuple(inputs.shape)}.')
        feat = inputs.transpose(-1, -2)
        rgb, motion = feat[:, :self.d_rgb], feat[:, self.d_rgb:]
        v_atn, vfeat = self.vAttn(rgb, motion)
        f_atn, ffeat = self.fAttn(motion, rgb)
        x_atn = (f_atn + v_atn) / 2
        fused = self.fusion(torch.cat((vfeat, ffeat), 1))
        cas = self.classifier(fused)
        return {'feat': fused.transpose(-1, -2), 'cas': cas.transpose(-1, -2), 'attn': x_atn.transpose(-1, -2),
                'v_atn': v_atn.transpose(-1, -2), 'f_atn': f_atn.transpose(-1, -2)}


def head_from_state_dict(state_dict: dict, dropout_ratio: float = 0.7) -> CtxPLHead:
    """A head shaped like a CtxPL ``state_dict`` (classes and stream widths read from the weights), loaded strictly."""
    classes = int(state_dict['classifier.4.weight'].shape[0]) - 1
    d_rgb = int(state_dict['vAttn.channel_conv.0.weight'].shape[0])
    d_motion = int(state_dict['fAttn.channel_conv.0.weight'].shape[0])
    head = CtxPLHead(classes, d_rgb, d_motion, dropout_ratio)
    head.load_state_dict(state_dict, strict=True)
    return head
