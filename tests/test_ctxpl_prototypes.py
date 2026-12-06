"""CtxPL port (C2): context prototypes, HNCPs and the two prototype losses, by hand.

Reference: CtxPL ``model.py`` (Hussain & Gondra, CRV 2026, MIT): ``_contextual_video_repr`` 112-157,
``_compute_similarity_threshold`` 201-229, ``_update_prototypes`` 252-349, ``prototype_attraction_repulsion_loss``
352-404 (temperature 0.3), ``prototype_alignment_loss`` 406-450. CPU only, vectors of width 2.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from localization.prototypes import PrototypeBank, class_probability, context_weights, soft_topk_mask


def _sig(x):
    return 1 / (1 + math.exp(-x))


def test_soft_topk_mask_hand_worked():
    p = torch.tensor([0.1, 0.9, 0.5, 0.3])  # ratio 0.5 -> k = 2, threshold = 2nd largest = 0.5
    got = soft_topk_mask(p, 0.5, 0.05)
    assert got.tolist() == pytest.approx([_sig(-8), _sig(8), 0.5, _sig(-4)], rel=1e-5)


def test_context_weights_match_the_formula():
    p = np.array([0.1, 0.9, 0.5, 0.3])
    u = np.array([0.2, 0.0, 0.5, 1.5])  # clamped to [0, 1]
    a, b, tau = 0.9, 0.1, 0.05
    m_fg = 1 / (1 + np.exp(-(p - 0.5) / tau))
    p_norm = (p - p.min()) / (p.max() - p.min() + 1e-6)
    m_ctx = (1 - m_fg) * (1 - p_norm) * (1 - np.clip(u, 0, 1))
    w = a * m_fg + b * m_ctx + 1e-6
    got = context_weights(torch.tensor(p), torch.tensor(u), 0.5, tau, a, b)
    np.testing.assert_allclose(got.numpy(), w / w.sum(), rtol=1e-9)
    no_unc = context_weights(torch.tensor(p), None, 0.5, tau, a, b)
    w0 = a * m_fg + b * (1 - m_fg) * (1 - p_norm) + 1e-6
    np.testing.assert_allclose(no_unc.numpy(), w0 / w0.sum(), rtol=1e-9)


def test_class_probability_sigmoid_only_for_logits():
    probs = torch.tensor([0.2, 0.7])
    assert torch.equal(class_probability(probs), probs)
    logits = torch.tensor([-1.0, 2.0])
    assert class_probability(logits).tolist() == pytest.approx([_sig(-1), _sig(2)], rel=1e-6)


def test_context_vector_is_mean_of_weighted_features_with_the_one_over_t_scale():
    # Constant features v: W sums to 1, so mean_t(W_t v) = v / T (the scale the public code has; ctxpl-port.md).
    bank = PrototypeBank(1)
    feat = torch.tensor([[2.0, 4.0]] * 4)
    cas = torch.tensor([[0.1], [0.9], [0.5], [0.3]])
    got = bank.context_vector(feat, cas, 0, None)
    assert got.tolist() == pytest.approx([0.5, 1.0], rel=1e-6)
    feat = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [3.0, 0.0]])
    w = context_weights(cas[:, 0], None, 0.1, 0.05, 0.9, 0.1)
    assert got.shape == (2,)
    torch.testing.assert_close(bank.context_vector(feat, cas, 0, None), (feat * w[:, None]).mean(0))


def test_snippet_uncertainty_switch():
    feat = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    cas = torch.tensor([[0.2], [0.9], [0.1]])
    unc = torch.tensor([0.9, 0.0, 0.9])
    on = PrototypeBank(1, use_snippet_uncertainty=True).context_vector(feat, cas, 0, unc)
    off = PrototypeBank(1, use_snippet_uncertainty=False).context_vector(feat, cas, 0, unc)
    torch.testing.assert_close(off, PrototypeBank(1).context_vector(feat, cas, 0, None))
    assert not torch.allclose(on, off)


def _batch(*means):
    """Videos of one snippet each (the mean is the snippet), all of class 0."""
    feat = torch.tensor([[m] for m in means], dtype=torch.float32)
    return feat, torch.ones(len(means), 1)


def test_first_prototype_is_the_context_vector_or_the_mean():
    feat = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [3.0, 0.0]]])
    cas = torch.tensor([[[0.1, 0.0], [0.9, 0.0], [0.5, 0.0], [0.3, 0.0]]])  # [B, T, C + 1]
    labels = torch.tensor([[1.0]])
    bank = PrototypeBank(1)
    bank.update_from_batch(feat, labels, torch.tensor([0.2]), cas=cas)
    torch.testing.assert_close(bank.foreground[0]['prototypes'][0], bank.context_vector(feat[0], cas[0], 0, None))
    plain = PrototypeBank(1, context=False)  # --no_context_protos
    plain.update_from_batch(feat, labels, torch.tensor([0.2]), cas=cas)
    torch.testing.assert_close(plain.foreground[0]['prototypes'][0], feat[0].mean(0))
    assert bank.foreground[0]['counts'] == [1] and bank.foreground[0]['uncertainties'] == [pytest.approx(0.2)]


def test_momentum_update_of_the_nearest_and_addition_of_a_far_video():
    bank = PrototypeBank(1, context=False)
    bank.foreground[0] = {'prototypes': [torch.tensor([1.0, 0.0])], 'uncertainties': [0.5], 'counts': [1]}
    feat, labels = _batch([1.1, 0.0], [1.5, 0.0])
    # distances to the nearest prototype 0.1 and 0.5 -> threshold 0.3 (computed before updating)
    assert bank.similarity_threshold(feat, labels) == pytest.approx(0.3)
    bank.update_from_batch(feat, labels, torch.tensor([0.4, 0.1]))
    protos = bank.foreground[0]['prototypes']
    assert protos[0].tolist() == pytest.approx([0.9 * 1.0 + 0.1 * 1.1, 0.0])
    # the second video is 0.49 from the updated prototype, above 0.3: added
    assert protos[1].tolist() == pytest.approx([1.5, 0.0])
    assert bank.foreground[0]['counts'] == [2, 1]
    assert bank.foreground[0]['uncertainties'] == [pytest.approx(0.4), pytest.approx(0.1)]


def test_full_class_replaces_the_most_uncertain_prototype_only_with_a_less_uncertain_video():
    bank = PrototypeBank(1, max_per_class=2, context=False)
    bank.foreground[0] = {'prototypes': [torch.tensor([0.0, 0.0]), torch.tensor([10.0, 0.0])], 'uncertainties': [0.5, 0.6],
                          'counts': [3, 4]}
    feat, labels = _batch([5.0, 5.0])
    bank.update_from_batch(feat, labels, torch.tensor([0.3]))
    assert bank.foreground[0]['prototypes'][1].tolist() == pytest.approx([5.0, 5.0])
    assert bank.foreground[0]['uncertainties'] == [pytest.approx(0.5), pytest.approx(0.3)]
    assert bank.foreground[0]['counts'] == [3, 1]
    feat, labels = _batch([-5.0, -5.0])
    bank.update_from_batch(feat, labels, torch.tensor([0.65]))  # more uncertain than the worst (0.5): kept as is
    assert [p.tolist() for p in bank.foreground[0]['prototypes']] == [[0.0, 0.0], [5.0, 5.0]]


def test_replacement_uses_the_plain_mean_by_default_and_the_context_vector_with_update_context():
    feat = torch.tensor([[[5.0, 5.0], [5.0, 5.0]]])
    cas = torch.tensor([[[0.2, 0.0], [0.8, 0.0]]])
    labels = torch.tensor([[1.0]])
    for update, expected in (('reference', [5.0, 5.0]), ('context', [2.5, 2.5])):
        bank = PrototypeBank(1, max_per_class=1, update=update)
        bank.foreground[0] = {'prototypes': [torch.tensor([-50.0, 0.0])], 'uncertainties': [0.6], 'counts': [1]}
        bank.update_from_batch(feat, labels, torch.tensor([0.1]), cas=cas)
        assert bank.foreground[0]['prototypes'][0].tolist() == pytest.approx(expected, rel=1e-5), update


def test_uncertain_videos_become_hncps_only_with_hncp_on():
    feat, labels = _batch([1.0, 2.0])
    off = PrototypeBank(1)
    off.update_from_batch(feat, labels, torch.tensor([0.8]))
    assert off.foreground == {} and off.background == {}
    on = PrototypeBank(1, hncp=True)
    on.update_from_batch(feat, labels, torch.tensor([0.8]))
    assert on.foreground == {}
    assert on.background[0]['prototypes'][0].tolist() == [1.0, 2.0]


def test_full_hncp_set_replaces_its_least_uncertain_entry_with_a_less_uncertain_video():
    bank = PrototypeBank(1, hncp=True, max_hncp_per_class=2)
    bank.background[0] = {'prototypes': [torch.tensor([0.0, 9.0]), torch.tensor([0.0, 8.0])], 'uncertainties': [0.9, 0.8]}
    feat, labels = _batch([7.0, 7.0])
    bank.update_from_batch(feat, labels, torch.tensor([0.75]))
    assert [p.tolist() for p in bank.background[0]['prototypes']] == [[0.0, 9.0], [7.0, 7.0]]
    feat, labels = _batch([6.0, 6.0])
    bank.update_from_batch(feat, labels, torch.tensor([0.85]))  # not below the least uncertain (0.75): no change
    assert [p.tolist() for p in bank.background[0]['prototypes']] == [[0.0, 9.0], [7.0, 7.0]]


def test_alignment_loss_hand_worked_confident_videos_only():
    bank = PrototypeBank(1)
    bank.foreground[0] = {'prototypes': [torch.tensor([0.0, 0.0]), torch.tensor([2.0, 2.0])], 'uncertainties': [0.1, 0.1],
                          'counts': [1, 1]}
    feat = torch.tensor([[[1.0, 0.0]], [[9.0, 9.0]]], requires_grad=True)
    labels = torch.ones(2, 1)
    loss = bank.alignment_loss(feat, labels, torch.tensor([0.3, 0.9]))  # the second video is uncertain: left out
    # mean_d([1, 0] - [0, 0])^2 = 0.5 ; mean_d([1, 0] - [2, 2])^2 = 2.5 -> min 0.5
    assert float(loss.detach()) == pytest.approx(0.5)
    loss.backward()
    assert feat.grad[0, 0].tolist() == pytest.approx([1.0, 0.0])  # d/dx mean_d (x - 0)^2 = x
    assert feat.grad[1].abs().sum() == 0
    assert float(PrototypeBank(1).alignment_loss(feat, labels, torch.tensor([0.3, 0.3]))) == 0.0


def test_attraction_repulsion_loss_at_temperature_point_three():
    bank = PrototypeBank(1, hncp=True)
    bank.foreground[0] = {'prototypes': [torch.tensor([2.0, 0.0])], 'uncertainties': [0.1], 'counts': [1]}
    bank.background[0] = {'prototypes': [torch.tensor([0.0, 3.0])], 'uncertainties': [0.9]}
    feat = torch.tensor([[[1.0, 0.0]]])
    # cos to the positive 1, to the negative 0: -log(e^(1/0.3) / (e^(1/0.3) + e^0)) = log(1 + e^(-1/0.3))
    got = float(bank.attraction_repulsion_loss(feat, torch.ones(1, 1)))
    assert got == pytest.approx(math.log(1 + math.exp(-1 / 0.3)), rel=1e-6)
    feat = torch.tensor([[[1.0, 1.0]]])  # cos 1/sqrt(2) to both: log 2
    assert float(bank.attraction_repulsion_loss(feat, torch.ones(1, 1))) == pytest.approx(math.log(2), rel=1e-6)
    assert float(PrototypeBank(1).attraction_repulsion_loss(feat, torch.ones(1, 1))) == 0.0  # no HNCPs: no term


def test_similarity_threshold_without_prototypes_is_one():
    feat, labels = _batch([1.0, 1.0])
    assert PrototypeBank(1).similarity_threshold(feat, labels) == 1.0


def test_bank_state_dict_round_trip():
    bank = PrototypeBank(2, hncp=True, max_per_class=3, update='context', ctx_a=0.8, ctx_b=0.2)
    bank.foreground[1] = {'prototypes': [torch.tensor([1.0, 2.0])], 'uncertainties': [0.25], 'counts': [5]}
    bank.background[0] = {'prototypes': [torch.tensor([3.0, 4.0])], 'uncertainties': [0.95]}
    state = bank.state_dict()
    copy = PrototypeBank.from_state_dict(state)
    assert (copy.num_classes, copy.hncp, copy.max_per_class, copy.update, copy.ctx_a, copy.ctx_b) == (2, True, 3, 'context', 0.8, 0.2)
    assert copy.foreground[1]['prototypes'][0].tolist() == [1.0, 2.0] and copy.foreground[1]['counts'] == [5]
    assert copy.background[0]['uncertainties'] == [0.95]
    assert copy.summary() == {'foreground': {1: 1}, 'hncp': {0: 1}}
    with pytest.raises(ValueError):
        PrototypeBank(1, update='nearest')
