"""CtxPL's training losses, as functions of tensors.

Re-implemented from ``model.py`` and ``edl_loss.py`` of CtxPL (Hussain & Gondra, CRV 2026, MIT), which take them from
DELU (Chen et al., ECCV 2022: evidential and uncertainty-guided losses) and CO2-Net (Hong et al., MM 2021: MIL top-k,
co-activity, mutual, norm and guide losses). Shapes: ``element_logits`` (the CAS) ``[B, T, C + 1]`` with the
background class last, attentions ``[B, T, 1]``, labels multi-hot ``[B, C]``, features ``[B, T, D]``.

Deviations from the public code (``docs/video-plan/ctxpl-port.md``): the uncertainty curve uses the real batch size
(the public code repeats it 10 times), the co-activity loss takes its same-class pairs from the sampler (the public
code assumes the first 6 videos are 3 pairs), and videos without a label are left out of the evidential loss (the
public code divides by zero for them). The prototype losses are in :mod:`localization.prototypes`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn.functional as F


def exp_evidence(logits: torch.Tensor) -> torch.Tensor:
    """Evidence ``exp(clamp(x, -10, 10))``."""
    return torch.exp(torch.clamp(logits, -10, 10))


def multiply_attention(x: torch.Tensor, atn: torch.Tensor, include_min: bool = False) -> torch.Tensor:
    """``atn * (x - m) + m``; with ``include_min`` ``m`` is the minimum over the last axis (the classes, as in the
    public ``_multiply`` with ``dim=-1``), else 0."""
    shift = x.min(dim=-1, keepdim=True)[0] if include_min else 0
    return atn * (x - shift) + shift


def topk_count(length: int, ratio: float) -> int:
    """``max(1, T // ratio)``: how many snippets a top-k mean takes."""
    return max(1, int(length // ratio))


def topk_mil_loss(element_logits: torch.Tensor, labels: torch.Tensor, is_back: bool = True, rat: float = 7) -> torch.Tensor:
    """Multiple-instance loss per video ``[B]``: cross-entropy of the softmax of the top-k mean CAS against the labels
    normalised to sum 1. ``is_back`` adds the background class as a positive (every untrimmed video has background)."""
    back = torch.ones_like(labels[:, :1]) if is_back else torch.zeros_like(labels[:, :1])
    target = torch.cat((labels, back), dim=-1)
    topk = torch.topk(element_logits, k=topk_count(element_logits.shape[-2], rat), dim=-2)[0]
    video_logits = topk.mean(dim=-2)
    target = target / (target.sum(dim=1, keepdim=True) + 1e-4)
    return -(target * F.log_softmax(video_logits, dim=-1)).sum(dim=-1)


def edl_annealing_coefficient(epoch: float, total_epoch: float, start: float = 0.01) -> float:
    """``start * exp(-ln(start) / total * epoch)``: rises from ``start`` to 1 over training (DELU's 'exp' annealing).
    It weighs the KL term, which the paper's configuration leaves off."""
    start_t = torch.tensor(start, dtype=torch.float64)
    return float(start_t * torch.exp(-torch.log(start_t) / total_epoch * epoch))


def dirichlet_kl_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    """KL(Dir(alpha) || Dir(1)) per row ``[B, 1]``."""
    ones = torch.ones_like(alpha)
    s_alpha = alpha.sum(dim=1, keepdim=True)
    log_b = torch.lgamma(s_alpha) - torch.lgamma(alpha).sum(dim=1, keepdim=True)
    log_b_uniform = torch.lgamma(ones).sum(dim=1, keepdim=True) - torch.lgamma(ones.sum(dim=1, keepdim=True))
    return ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(s_alpha))).sum(dim=1, keepdim=True) + log_b + log_b_uniform


def evidential_log_loss(video_logits: torch.Tensor, target: torch.Tensor, num_classes: int,
                        annealing_coef: float = 0.0, with_kldiv: bool = False) -> torch.Tensor:
    """DELU's evidential loss, ``loss_type='log'`` with exp evidence, per video ``[B]``.

    ``alpha = exp_evidence(z) + 1``, ``S = sum(alpha)``, ``u = C / S``; the weights ``g = (1 - u) * |y| * (y / alpha) /
    sum(y / alpha)`` (``u`` detached) spread the video's labels over its classes, and the loss is ``sum g (log S - log
    alpha)``. Videos without a label get 0 (the public code divides by zero). ``with_kldiv`` adds ``annealing_coef *
    KL`` of the non-target evidence, as ``EvidenceLoss(with_kldiv=True)``; the paper runs without it."""
    alpha = exp_evidence(video_logits) + 1
    strength = alpha.sum(dim=1, keepdim=True)
    uncertainty = num_classes / strength
    count = target.sum(dim=1, keepdim=True)
    ratio = target / alpha
    weights = (1 - uncertainty.detach()) * count * torch.where(count > 0, ratio / ratio.sum(dim=1, keepdim=True).clamp_min(1e-12),
                                                                 torch.zeros_like(ratio))
    loss = (weights * (torch.log(strength) - torch.log(alpha))).sum(dim=1, keepdim=True)
    if with_kldiv:
        loss = loss + annealing_coef * dirichlet_kl_to_uniform((alpha - 1) * (1 - target) + 1)
    return loss.squeeze(1)


def edl_loss(element_logits_supp: torch.Tensor, element_atn: torch.Tensor, labels: torch.Tensor, rat: float, num_classes: int,
             epoch: float = 0, total_epoch: float = 5000, with_kldiv: bool = False) -> torch.Tensor:
    """Evidential loss on the mean of the CAS over the ``T // rat`` snippets with the highest attention (no background)."""
    k = topk_count(element_logits_supp.shape[-2], rat)
    index = torch.topk(element_atn, k=k, dim=1)[1].expand(-1, -1, num_classes + 1)
    video_logits = torch.gather(element_logits_supp, 1, index)[:, :, :-1].mean(dim=1)
    coef = edl_annealing_coefficient(epoch, total_epoch)
    return evidential_log_loss(video_logits, labels, num_classes, coef, with_kldiv).mean()


def snippet_uncertainty(element_logits_supp: torch.Tensor, num_classes: int) -> torch.Tensor:
    """``C / sum(exp_evidence + 1)`` per snippet ``[B, T]``; the sum runs over all ``C + 1`` columns, background too."""
    return num_classes / (exp_evidence(element_logits_supp) + 1).sum(dim=-1)


def video_uncertainty(element_logits_supp: torch.Tensor, num_classes: int) -> torch.Tensor:
    """The same on the time-averaged CAS, per video ``[B]`` (``_compute_video_uncertainty``)."""
    return num_classes / (exp_evidence(element_logits_supp.mean(dim=1)) + 1).sum(dim=-1)


def course_function(epoch: float, total_epoch: float, length: int, amplitude: float) -> torch.Tensor:
    """DELU's curve over ``length`` positions: ``amplitude * tanh(theta * delta) + 1`` with ``theta`` from -1 to 1
    over positions and ``delta = 1 - 2 * epoch / total`` from 1 to -1 over training."""
    idx = torch.arange(length, dtype=torch.float32)
    theta = 2 * (idx + 0.5) / length - 1
    delta = -2 * epoch / total_epoch + 1
    return amplitude * torch.tanh(theta * delta) + 1


def guide_terms(atn: torch.Tensor, element_logits: torch.Tensor) -> torch.Tensor:
    """``|1 - atn - p_background|`` per snippet ``[B, T, 1]``: attention should be the complement of background."""
    return (1 - atn - element_logits.softmax(-1)[..., -1:]).abs()


def uct_guide_loss(element_logits, element_logits_supp, element_atn, v_atn, f_atn, num_classes: int, epoch: float,
                   total_epoch: float, amplitude: float):
    """Uncertainty-guided attention loss. Returns ``(snippet uncertainty [B, T], loss)``.

    The guide terms of the three attentions are weighted by the curve; the curve is reordered with
    ``gather(curve, argsort(uncertainty))`` exactly as the public code (and DELU) does, with the batch's real size."""
    uncertainty = snippet_uncertainty(element_logits_supp, num_classes)
    batch, length = element_logits.shape[0], element_logits.shape[1]
    curve = course_function(epoch, total_epoch, length, amplitude).to(element_logits.device)
    total = ((guide_terms(element_atn, element_logits) + guide_terms(v_atn, element_logits)
              + guide_terms(f_atn, element_logits)) / 3).squeeze(-1)
    order = torch.sort(uncertainty, dim=1)[1]
    sorted_curve = torch.gather(curve.unsqueeze(0).expand(batch, length), 1, order)
    return uncertainty, (sorted_curve * total).mean()


def co_activity_loss(features: torch.Tensor, element_logits: torch.Tensor, labels: torch.Tensor,
                     pairs: Sequence[tuple[int, int]], is_back: bool = False, margin: float = 0.5) -> torch.Tensor:
    """CO2-Net's co-activity similarity loss over same-class video pairs ``(i, j)`` of the batch.

    Per pair and class: high-attention features ``H = X^T softmax_t(CAS)`` and low-attention ones ``L = X^T (1 -
    softmax_t(CAS)) / max(T - 1, 1)``; ``d(a, b) = 1 - cos(a, b)``; hinge ``max(d(H_i, H_j) - d(H_i, L_j) + margin, 0)``
    and the same with ``L_i``, half each, over the classes both videos have. 0 when no pair shares a class."""
    back = torch.ones_like(labels[:, :1]) if is_back else torch.zeros_like(labels[:, :1])
    labels = torch.cat((labels, back), dim=-1)
    total = features.new_zeros(())
    shared_total = features.new_zeros(())
    length = element_logits.shape[1]
    scale = float(max(length - 1, 1))

    def distance(a, b):
        return 1 - (a * b).sum(dim=0) / (torch.norm(a, 2, dim=0) * torch.norm(b, 2, dim=0))

    for i, j in pairs:
        atn_i, atn_j = F.softmax(element_logits[i], dim=0), F.softmax(element_logits[j], dim=0)
        high_i, high_j = features[i].t() @ atn_i, features[j].t() @ atn_j
        low_i, low_j = features[i].t() @ ((1 - atn_i) / scale), features[j].t() @ ((1 - atn_j) / scale)
        shared = labels[i] * labels[j]
        d_hh, d_hl, d_lh = distance(high_i, high_j), distance(high_i, low_j), distance(high_j, low_i)
        total = total + 0.5 * (torch.clamp(d_hh - d_hl + margin, min=0) * shared).sum()
        total = total + 0.5 * (torch.clamp(d_hh - d_lh + margin, min=0) * shared).sum()
        shared_total = shared_total + shared.sum()
    return total / shared_total if float(shared_total) > 0 else total


def mutual_attention_loss(v_atn: torch.Tensor, f_atn: torch.Tensor) -> torch.Tensor:
    """Each stream's attention regressed onto the other's, the target detached."""
    return 0.5 * F.mse_loss(v_atn, f_atn.detach()) + 0.5 * F.mse_loss(f_atn, v_atn.detach())


@dataclass
class LossWeights:
    """The paper's ``options.py`` defaults."""
    alpha_edl: float = 1.0
    alpha_uct_guide: float = 0.4
    alpha1: float = 0.8  # norm
    alpha2: float = 0.8  # guide
    alpha3: float = 1.0  # co-activity
    alpha4: float = 1.0  # mutual
    mil_k: float = 7.0  # the public --k: top-k ratio of the MIL losses
    rat_atn: float = 9.0
    amplitude: float = 0.7
    prototype_loss_weight: float = 1.0


def base_losses(outputs: dict, labels: torch.Tensor, pairs: Sequence[tuple[int, int]], weights: LossWeights, num_classes: int,
                iteration: float, max_iter: float) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Every loss except the prototype ones, weighted as the public ``criterion``.

    Returns (weighted terms by name, snippet uncertainty ``[B, T]``, video uncertainty ``[B]``)."""
    feat, cas, atn = outputs['feat'], outputs['cas'], outputs['attn']
    v_atn, f_atn = outputs['v_atn'], outputs['f_atn']
    supp = multiply_attention(cas, atn, include_min=True)
    snippet_unc, uct = uct_guide_loss(cas, supp, atn, v_atn, f_atn, num_classes, iteration, max_iter, weights.amplitude)
    terms = {
        'edl_loss': weights.alpha_edl * edl_loss(supp, atn, labels, weights.rat_atn, num_classes, iteration, max_iter),
        'uct_guide_loss': weights.alpha_uct_guide * uct,
        'loss_mil_orig': topk_mil_loss(cas, labels, is_back=True, rat=weights.mil_k).mean(),
        'loss_mil_supp': topk_mil_loss(supp, labels, is_back=False, rat=weights.mil_k).mean(),
        'loss_supp_contrastive': weights.alpha3 * co_activity_loss(feat, supp, labels, pairs),
        'mutual_loss': weights.alpha4 * mutual_attention_loss(v_atn, f_atn),
        'norm_loss': weights.alpha1 * (atn.mean() + v_atn.mean() + f_atn.mean()) / 3,
        'guide_loss': weights.alpha2 * (guide_terms(atn, cas).mean() + guide_terms(v_atn, cas).mean()
                                        + guide_terms(f_atn, cas).mean()) / 3,
    }
    return terms, snippet_unc, video_uncertainty(supp, num_classes)


def total_loss(terms: dict) -> torch.Tensor:
    return sum(terms.values())


def video_scores(cas: torch.Tensor, atn: Optional[torch.Tensor] = None, rat: float = 10) -> torch.Tensor:
    """Video-level class scores used for proposals (public ``get_cls_score``): softmax of the top-k mean of
    ``cas * atn`` over ``C + 1`` classes, background dropped. ``cas`` ``[T, C + 1]`` or ``[B, T, C + 1]``."""
    values = cas if atn is None else cas * atn
    topk = torch.topk(values, k=topk_count(values.shape[-2], rat), dim=-2)[0].mean(dim=-2)
    return torch.softmax(topk, dim=-1)[..., :-1]
