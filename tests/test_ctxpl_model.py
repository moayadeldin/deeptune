"""CtxPL port (C2): ``CtxPLHead`` keeps the public module names and shapes, so the released checkpoint loads strictly.

Reference: CtxPL ``model.py`` (Hussain & Gondra, CRV 2026, MIT): ``BWA_fusion_dropout_feat_v2`` lines 22-46
(``bit_wise_attn`` 26-27, ``channel_conv`` 28-29, ``attention`` 30-37, ``channel_avg`` 38, forward 40-46) and
``CTXPL.__init__`` lines 49-110 (``vAttn``/``fAttn`` 57-58, ``feat_encoder`` 60-64, ``fusion`` 66-70, ``classifier``
72-78, the ``prototype_counts`` buffer 84), forward 159-174. The table below is the released ``best_CTXPL.pkl``
``state_dict`` (THUMOS'14: 20 classes, 1024 RGB + 1024 flow), read once from the file; CI has no file, so it is
hard-coded. A second test loads the real file on CPU when this machine has it.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from localization.model import CtxPLHead, head_from_state_dict

RELEASED_KEYS = {
    'prototype_counts': (20,),
    'feat_encoder.0.weight': (2048, 2048, 3), 'feat_encoder.0.bias': (2048,),
    'fusion.0.weight': (2048, 2048, 1), 'fusion.0.bias': (2048,),
    'classifier.1.weight': (2048, 2048, 3), 'classifier.1.bias': (2048,),
    'classifier.4.weight': (21, 2048, 1), 'classifier.4.bias': (21,),
}
for _stream in ('vAttn', 'fAttn'):
    RELEASED_KEYS.update({
        f'{_stream}.bit_wise_attn.0.weight': (1024, 1024, 3), f'{_stream}.bit_wise_attn.0.bias': (1024,),
        f'{_stream}.channel_conv.0.weight': (1024, 1024, 3), f'{_stream}.channel_conv.0.bias': (1024,),
        f'{_stream}.attention.0.weight': (512, 1024, 3), f'{_stream}.attention.0.bias': (512,),
        f'{_stream}.attention.3.weight': (512, 512, 3), f'{_stream}.attention.3.bias': (512,),
        f'{_stream}.attention.5.weight': (1, 512, 1), f'{_stream}.attention.5.bias': (1,),
    })

RELEASED_CHECKPOINT = Path(os.environ.get('DEEPTUNE_CTXPL_CHECKPOINT', 'best_CTXPL.pkl'))


def test_state_dict_keys_and_shapes_match_the_released_checkpoint():
    assert len(RELEASED_KEYS) == 29
    with torch.device('meta'):  # 100M parameters: shapes only, no memory
        head = CtxPLHead(20, 1024, 1024)
    got = {k: tuple(v.shape) for k, v in head.state_dict().items()}
    assert got == RELEASED_KEYS


def test_state_dict_round_trip_is_strict_and_reads_the_widths():
    head = CtxPLHead(3, d_rgb=8, d_motion=6)
    clone = head_from_state_dict(head.state_dict())
    assert (clone.num_classes, clone.d_rgb, clone.d_motion) == (3, 8, 6)
    for key, value in head.state_dict().items():
        assert torch.equal(clone.state_dict()[key], value)
    broken = dict(head.state_dict())
    broken.pop('prototype_counts')
    with pytest.raises(RuntimeError):
        CtxPLHead(3, 8, 6).load_state_dict(broken, strict=True)


def _bwa(sd, prefix, own, other):
    """``BWA_fusion_dropout_feat_v2.forward`` written out with functional ops (eval: no dropout)."""
    p = lambda name: sd[f'{prefix}.{name}']  # noqa: E731
    channel = own.mean(dim=-1, keepdim=True)
    channel_attn = F.leaky_relu(F.conv1d(channel, p('channel_conv.0.weight'), p('channel_conv.0.bias'), padding=1), 0.2)
    bit_wise = F.leaky_relu(F.conv1d(other, p('bit_wise_attn.0.weight'), p('bit_wise_attn.0.bias'), padding=1), 0.2)
    filtered = torch.sigmoid(bit_wise * channel_attn) * own
    a = F.leaky_relu(F.conv1d(filtered, p('attention.0.weight'), p('attention.0.bias'), padding=1), 0.2)
    a = F.leaky_relu(F.conv1d(a, p('attention.3.weight'), p('attention.3.bias'), padding=1), 0.2)
    return torch.sigmoid(F.conv1d(a, p('attention.5.weight'), p('attention.5.bias'))), filtered


def test_forward_matches_the_public_forward_written_out():
    torch.manual_seed(0)
    head = CtxPLHead(3, d_rgb=8, d_motion=6).eval()
    sd = head.state_dict()
    x = torch.randn(2, 7, 14)
    out = head(x)
    feat = x.transpose(-1, -2)
    v_atn, vfeat = _bwa(sd, 'vAttn', feat[:, :8], feat[:, 8:])
    f_atn, ffeat = _bwa(sd, 'fAttn', feat[:, 8:], feat[:, :8])
    fused = F.leaky_relu(F.conv1d(torch.cat((vfeat, ffeat), 1), sd['fusion.0.weight'], sd['fusion.0.bias']), 0.2)
    hidden = F.leaky_relu(F.conv1d(fused, sd['classifier.1.weight'], sd['classifier.1.bias'], padding=1), 0.2)
    cas = F.conv1d(hidden, sd['classifier.4.weight'], sd['classifier.4.bias'])
    torch.testing.assert_close(out['cas'], cas.transpose(-1, -2))
    torch.testing.assert_close(out['attn'], ((v_atn + f_atn) / 2).transpose(-1, -2))
    torch.testing.assert_close(out['v_atn'], v_atn.transpose(-1, -2))
    torch.testing.assert_close(out['f_atn'], f_atn.transpose(-1, -2))
    torch.testing.assert_close(out['feat'], fused.transpose(-1, -2))
    assert out['cas'].shape == (2, 7, 4) and out['attn'].shape == (2, 7, 1)


def test_forward_refuses_the_wrong_width():
    with pytest.raises(ValueError, match='rgb 8 \\+ motion 6'):
        CtxPLHead(3, 8, 6)(torch.randn(1, 5, 12))


@pytest.mark.skipif(not RELEASED_CHECKPOINT.is_file(),
                    reason=f'The released CtxPL checkpoint is not here ({RELEASED_CHECKPOINT}; set DEEPTUNE_CTXPL_CHECKPOINT); CI checks the '
                           'hard-coded key/shape table instead.')
def test_released_checkpoint_loads_strictly_on_cpu():
    state = torch.load(RELEASED_CHECKPOINT, map_location='cpu', weights_only=True)
    assert {k: tuple(v.shape) for k, v in state.items()} == RELEASED_KEYS
    head = head_from_state_dict(state).eval()
    assert (head.num_classes, head.d_rgb, head.d_motion) == (20, 1024, 1024)
    with torch.no_grad():
        out = head(torch.randn(1, 12, 2048))
    assert out['cas'].shape == (1, 12, 21)
    assert bool(((out['attn'] >= 0) & (out['attn'] <= 1)).all())
