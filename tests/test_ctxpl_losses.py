"""CtxPL port (C2): every training loss checked against hand-worked values or an independent numpy formula.

The references are CtxPL's ``model.py`` (``criterion`` 452-575, ``uct_guide_loss`` 577-609, ``edl_loss`` 611-650,
``course_function`` 652-659, ``topkloss`` 661-686, ``Contrastive`` 688-719) and ``edl_loss.py`` (``EvidenceLoss.edl_loss``
116-161, annealing 163-176) of Hussain & Gondra (CRV 2026, MIT). CPU only, tiny tensors.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from localization import losses as L


def _np_log_softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=axis, keepdims=True))


def _np_softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# ---------------------------------------------------------------------------------------------------------------------
# small pieces
# ---------------------------------------------------------------------------------------------------------------------
def test_exp_evidence_clamps_at_ten():
    out = L.exp_evidence(torch.tensor([-20.0, 0.0, math.log(3.0), 20.0]))
    assert out.tolist() == pytest.approx([math.exp(-10), 1.0, 3.0, math.exp(10)], rel=1e-6)


def test_multiply_attention_with_class_minimum():
    x = torch.tensor([[[1.0, 3.0, -1.0]]])  # [B=1, T=1, C+1=3], class minimum -1
    atn = torch.tensor([[[0.5]]])
    # 0.5 * (x - (-1)) + (-1) = [0, 1, -1]
    assert L.multiply_attention(x, atn, include_min=True)[0, 0].tolist() == pytest.approx([0.0, 1.0, -1.0])
    assert L.multiply_attention(x, atn, include_min=False)[0, 0].tolist() == pytest.approx([0.5, 1.5, -0.5])


def test_topk_count():
    assert L.topk_count(320, 7) == 45
    assert L.topk_count(5, 7) == 1
    assert L.topk_count(20, 9) == 2


# ---------------------------------------------------------------------------------------------------------------------
# MIL top-k
# ---------------------------------------------------------------------------------------------------------------------
def _np_mil(cas, labels, is_back, rat):
    b, t, _ = cas.shape
    k = max(1, int(t // rat))
    back = np.ones((b, 1)) if is_back else np.zeros((b, 1))
    target = np.concatenate([labels, back], axis=1)
    target = target / (target.sum(axis=1, keepdims=True) + 1e-4)
    video = np.sort(cas, axis=1)[:, ::-1][:, :k].mean(axis=1)
    return -(target * _np_log_softmax(video)).sum(axis=1)


@pytest.mark.parametrize('is_back', [True, False])
def test_topk_mil_loss_matches_numpy(is_back):
    rng = np.random.default_rng(0)
    cas = rng.normal(size=(3, 15, 4))
    labels = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=np.float64)
    got = L.topk_mil_loss(torch.tensor(cas), torch.tensor(labels), is_back=is_back, rat=7)
    np.testing.assert_allclose(got.numpy(), _np_mil(cas, labels, is_back, 7), rtol=1e-10)


def test_topk_mil_loss_hand_worked():
    # T=2, rat 7 -> k=1: video logits are the column maxima [ln 3, 0] (C=1 + background).
    cas = torch.tensor([[[math.log(3.0), -5.0], [0.0, 0.0]]])
    labels = torch.tensor([[1.0]])
    # without background the target is [1/(1+1e-4), 0]; log_softmax of class 0 = ln(3/4)
    assert float(L.topk_mil_loss(cas, labels, is_back=False, rat=7)) == pytest.approx(-math.log(0.75) / 1.0001, rel=1e-6)
    # with background the target is [1, 1] / 2.0001
    expected = -(math.log(0.75) + math.log(0.25)) / 2.0001
    assert float(L.topk_mil_loss(cas, labels, is_back=True, rat=7)) == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------------------------------------------------
# EDL
# ---------------------------------------------------------------------------------------------------------------------
def test_edl_annealing_coefficient_exp_schedule():
    assert L.edl_annealing_coefficient(0, 100) == pytest.approx(0.01)
    assert L.edl_annealing_coefficient(50, 100) == pytest.approx(0.1)
    assert L.edl_annealing_coefficient(100, 100) == pytest.approx(1.0)


def test_evidential_log_loss_hand_worked():
    # z = [0, ln 3] -> alpha = [2, 4], S = 6, u = C / S = 1/3.
    z = torch.tensor([[0.0, math.log(3.0)], [0.0, math.log(3.0)], [0.0, math.log(3.0)]])
    y = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    got = L.evidential_log_loss(z, y, num_classes=2)
    # one label: g = (2/3) * 1 * [1, 0] -> (2/3) ln(6/2)
    assert float(got[0]) == pytest.approx(2 / 3 * math.log(3.0), rel=1e-6)
    # two labels: y/alpha = [1/2, 1/4] -> normalised [2/3, 1/3]; g = (2/3) * 2 * [2/3, 1/3] = [8/9, 4/9]
    assert float(got[1]) == pytest.approx(8 / 9 * math.log(3.0) + 4 / 9 * math.log(1.5), rel=1e-6)
    # no label: 0 (the public code divides 0 by 0 here)
    assert float(got[2]) == 0.0


def test_evidential_log_loss_with_kl_matches_closed_form():
    from scipy.special import digamma, gammaln
    z = np.array([[0.3, -1.2, 2.0]])
    y = np.array([[0.0, 1.0, 0.0]])
    coef = 0.25
    got = float(L.evidential_log_loss(torch.tensor(z), torch.tensor(y), 3, annealing_coef=coef, with_kldiv=True)[0])
    alpha = np.exp(z) + 1
    s = alpha.sum()
    g = (1 - 3 / s) * 1 * (y / alpha) / (y / alpha).sum()
    base = float((g * (np.log(s) - np.log(alpha))).sum())
    kl_alpha = (alpha - 1) * (1 - y) + 1
    k = kl_alpha.shape[1]
    kl = (gammaln(kl_alpha.sum()) - gammaln(k) - gammaln(kl_alpha).sum()
          + ((kl_alpha - 1) * (digamma(kl_alpha) - digamma(kl_alpha.sum()))).sum())
    assert got == pytest.approx(base + coef * kl, rel=1e-6)


def test_edl_loss_takes_top_attention_snippets_without_background():
    # T = 4, rat 2 -> k = 2 snippets with the highest attention (t = 1 and 3); background column dropped.
    supp = torch.tensor([[[9.0, 9.0, 9.0], [0.0, math.log(3.0), 5.0], [9.0, 9.0, 9.0], [0.0, math.log(3.0), -5.0]]])
    atn = torch.tensor([[[0.1], [0.9], [0.2], [0.8]]])
    labels = torch.tensor([[1.0, 0.0]])
    got = float(L.edl_loss(supp, atn, labels, rat=2, num_classes=2))
    assert got == pytest.approx(2 / 3 * math.log(3.0), rel=1e-6)


def test_uncertainties_sum_over_all_columns():
    cas = torch.zeros(1, 2, 3)  # alpha = 2 everywhere, S = 6 with background
    assert L.snippet_uncertainty(cas, 2)[0].tolist() == pytest.approx([2 / 6, 2 / 6])
    cas = torch.tensor([[[0.0, 0.0, 0.0], [2 * math.log(2.0), 0.0, 0.0]]])  # time mean [ln 2, 0, 0] -> alpha [3, 2, 2]
    assert float(L.video_uncertainty(cas, 2)[0]) == pytest.approx(2 / 7)


# ---------------------------------------------------------------------------------------------------------------------
# uncertainty-guided loss
# ---------------------------------------------------------------------------------------------------------------------
def test_course_function_hand_worked():
    t5 = math.tanh(0.5)
    assert L.course_function(0, 10, 2, 0.7).tolist() == pytest.approx([1 - 0.7 * t5, 1 + 0.7 * t5], rel=1e-6)
    assert L.course_function(10, 10, 2, 0.7).tolist() == pytest.approx([1 + 0.7 * t5, 1 - 0.7 * t5], rel=1e-6)
    assert L.course_function(5, 10, 2, 0.7).tolist() == pytest.approx([1.0, 1.0])


def _np_uct_guide(cas, supp, atn, v_atn, f_atn, n_class, epoch, total, amplitude):
    unc = n_class / (np.exp(np.clip(supp, -10, 10)) + 1).sum(axis=-1)
    t = cas.shape[1]
    theta = 2 * (np.arange(t) + 0.5) / t - 1
    curve = amplitude * np.tanh(theta * (1 - 2 * epoch / total)) + 1
    p_back = _np_softmax(cas)[..., -1]
    guide = (np.abs(1 - atn[..., 0] - p_back) + np.abs(1 - v_atn[..., 0] - p_back) + np.abs(1 - f_atn[..., 0] - p_back)) / 3
    order = np.argsort(unc, axis=1, kind='stable')
    sorted_curve = curve[order]  # the public gather(curve, 1, argsort(unc)): position t takes curve[order[t]]
    return unc, float((sorted_curve * guide).mean())


@pytest.mark.parametrize('batch', [1, 3, 12])
def test_uct_guide_loss_matches_numpy_for_any_batch_size(batch):
    # The public code repeats the curve 10 times, so it only runs with batch size 10; the port uses the real size.
    rng = np.random.default_rng(batch)
    t, c = 9, 3
    cas = rng.normal(size=(batch, t, c + 1))
    atn, v_atn, f_atn = (rng.uniform(size=(batch, t, 1)) for _ in range(3))
    supp = cas * atn
    to = lambda a: torch.tensor(a)  # noqa: E731
    unc, loss = L.uct_guide_loss(to(cas), to(supp), to(atn), to(v_atn), to(f_atn), c, 30, 100, 0.7)
    exp_unc, exp_loss = _np_uct_guide(cas, supp, atn, v_atn, f_atn, c, 30, 100, 0.7)
    np.testing.assert_allclose(unc.numpy(), exp_unc, rtol=1e-10)
    assert float(loss) == pytest.approx(exp_loss, rel=1e-6)  # the curve is float32, as in the public code


def test_guide_terms_hand_worked():
    cas = torch.tensor([[[0.0, 0.0]]])  # softmax background prob 0.5
    assert float(L.guide_terms(torch.tensor([[[0.2]]]), cas)) == pytest.approx(0.3)
    assert float(L.guide_terms(torch.tensor([[[0.9]]]), cas)) == pytest.approx(0.4)


# ---------------------------------------------------------------------------------------------------------------------
# co-activity
# ---------------------------------------------------------------------------------------------------------------------
def _np_co_activity(x, logits, labels, pairs, margin=0.5):
    labels = np.concatenate([labels, np.zeros((len(labels), 1))], axis=1)
    t = logits.shape[1]
    n = max(t - 1, 1)
    total, count = 0.0, 0.0
    cos_d = lambda a, b: 1 - (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0))  # noqa: E731
    for i, j in pairs:
        a1, a2 = _np_softmax(logits[i], axis=0), _np_softmax(logits[j], axis=0)
        h1, h2 = x[i].T @ a1, x[j].T @ a2
        l1, l2 = x[i].T @ ((1 - a1) / n), x[j].T @ ((1 - a2) / n)
        d1, d2, d3 = cos_d(h1, h2), cos_d(h1, l2), cos_d(h2, l1)
        shared = labels[i] * labels[j]
        total += 0.5 * (np.maximum(d1 - d2 + margin, 0) * shared).sum() + 0.5 * (np.maximum(d1 - d3 + margin, 0) * shared).sum()
        count += shared.sum()
    return total / count


def test_co_activity_loss_uses_the_sampler_pairs():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5, 6, 4))
    logits = rng.normal(size=(5, 6, 3))
    labels = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 1]], dtype=np.float64)
    pairs = [(0, 2), (1, 3), (3, 4)]  # not the first six videos in order: the public code assumes (0,1), (2,3), (4,5)
    got = float(L.co_activity_loss(torch.tensor(x), torch.tensor(logits), torch.tensor(labels), pairs))
    assert got == pytest.approx(_np_co_activity(x, logits, labels, pairs), rel=1e-9)


def test_co_activity_loss_is_zero_without_a_shared_class():
    x = torch.randn(2, 5, 3)
    got = L.co_activity_loss(x, torch.randn(2, 5, 3), torch.tensor([[1.0, 0.0], [0.0, 1.0]]), [(0, 1)])
    assert float(got) == 0.0
    assert float(L.co_activity_loss(x, torch.randn(2, 5, 3), torch.tensor([[1.0, 0.0], [1.0, 0.0]]), [])) == 0.0


# ---------------------------------------------------------------------------------------------------------------------
# mutual, norm, guide, total
# ---------------------------------------------------------------------------------------------------------------------
def test_mutual_attention_loss_hand_worked_and_detached():
    v = torch.tensor([[[0.2], [0.6]]], requires_grad=True)
    f = torch.tensor([[[0.4], [0.2]]], requires_grad=True)
    loss = L.mutual_attention_loss(v, f)
    # mse = mean([0.04, 0.16]) = 0.1, both halves equal
    assert float(loss.detach()) == pytest.approx(0.1)
    loss.backward()
    # d/dv of 0.5 * mean((v - f_detached)^2) = (v - f) / 2 (mean over 2)
    assert v.grad.flatten().tolist() == pytest.approx([-0.1, 0.2])


def test_base_losses_weighting_matches_the_public_criterion():
    torch.manual_seed(0)
    b, t, c = 6, 14, 2
    outputs = {'feat': torch.randn(b, t, 5), 'cas': torch.randn(b, t, c + 1)}
    outputs.update(attn=torch.rand(b, t, 1), v_atn=torch.rand(b, t, 1), f_atn=torch.rand(b, t, 1))
    labels = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    pairs = [(0, 1), (2, 3)]
    w = L.LossWeights()
    terms, snippet_unc, video_unc = L.base_losses(outputs, labels, pairs, w, c, 10, 100)
    cas, atn, v, f = outputs['cas'], outputs['attn'], outputs['v_atn'], outputs['f_atn']
    supp = L.multiply_attention(cas, atn, include_min=True)
    assert float(terms['norm_loss']) == pytest.approx(0.8 * float(atn.mean() + v.mean() + f.mean()) / 3, rel=1e-6)
    p_back = cas.softmax(-1)[..., -1:]
    guide = sum(float((1 - a - p_back).abs().mean()) for a in (atn, v, f)) / 3
    assert float(terms['guide_loss']) == pytest.approx(0.8 * guide, rel=1e-6)
    assert float(terms['loss_mil_orig']) == pytest.approx(float(L.topk_mil_loss(cas, labels, True, 7).mean()), rel=1e-6)
    assert float(terms['loss_mil_supp']) == pytest.approx(float(L.topk_mil_loss(supp, labels, False, 7).mean()), rel=1e-6)
    assert float(terms['edl_loss']) == pytest.approx(float(L.edl_loss(supp, atn, labels, 9, c, 10, 100)), rel=1e-6)
    _, uct = L.uct_guide_loss(cas, supp, atn, v, f, c, 10, 100, 0.7)
    assert float(terms['uct_guide_loss']) == pytest.approx(0.4 * float(uct), rel=1e-6)
    assert snippet_unc.shape == (b, t) and video_unc.shape == (b,)
    assert float(L.total_loss(terms)) == pytest.approx(sum(float(v) for v in terms.values()), rel=1e-6)


def test_video_scores_top_tenth_softmax_without_background():
    cas = torch.zeros(10, 3)
    cas[0] = torch.tensor([math.log(2.0), 0.0, 0.0])  # T // 10 = 1 snippet: the top row per class
    got = L.video_scores(cas)
    assert got.tolist() == pytest.approx([0.5, 0.25])
