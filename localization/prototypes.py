"""Context prototypes, hard-negative context prototypes (HNCPs) and their two losses.

Re-implemented from ``CTXPL._contextual_video_repr``, ``_update_prototypes``, ``prototype_alignment_loss`` and
``prototype_attraction_repulsion_loss`` in CtxPL's ``model.py`` (Hussain & Gondra, CRV 2026, MIT).

Per class, up to ``max_per_class`` foreground prototypes are kept. A training video whose video-level uncertainty is
at most ``uncertainty_threshold`` ("confident") updates them for each of its classes:

- with no prototype yet, its **context representation** becomes the first one;
- else the nearest prototype (Euclidean) is updated by momentum when nearer than the batch's similarity threshold
  (the mean, over the batch's videos and classes, of the distance to their nearest prototype);
- else, while there is room, its context representation is added; when full, it replaces the prototype with the
  highest stored uncertainty if it is itself less uncertain.

The context representation weights snippets with ``W_t = a * m_fg(t) + b * m_ctx(t)``: ``m_fg`` is a soft top-k mask
of the class's CAS (``sigmoid((p - p_(k)) / tau)``, ``p_(k)`` the k-th largest, k = ``topk_ratio * T``) and ``m_ctx =
(1 - m_fg)(1 - p_norm)(1 - u_t)`` with ``p_norm`` the min-max normalised CAS and ``u_t`` the snippet uncertainty;
``W`` is normalised to sum 1 and the vector is ``mean_t(W_t x_t)``.

With HNCPs on, uncertain videos (above the threshold) become hard-negative context prototypes of their classes (up to
``max_hncp_per_class``; when full, the least uncertain one is replaced by a still less uncertain video, as in the
public code). The attraction-repulsion loss is an InfoNCE over a video's foreground (positive) and HNCP (negative)
prototypes at temperature 0.3; the alignment loss pulls a confident video's mean feature to its nearest prototype.

Faithful by default. Options for the inconsistencies of the public code (``docs/video-plan/ctxpl-port.md``):
``use_snippet_uncertainty`` (the public code reads an attribute it never defines; on, as the paper describes),
``update='context'`` (the public code adds context vectors but updates and replaces with plain means; 'context' uses
the context vector for all three, and also matches and thresholds with it), ``context=False`` (``--no_context_protos``:
plain mean vectors, the ablation without context). The bank lives outside the module's ``state_dict`` and is saved
explicitly (:meth:`PrototypeBank.state_dict`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F

UPDATE_RULES = ('reference', 'context')


def class_probability(cas_column: torch.Tensor) -> torch.Tensor:
    """The class's CAS as a probability: sigmoid when it holds logits (any value outside [0, 1]), else unchanged."""
    return cas_column.sigmoid() if bool(cas_column.min() < 0) or bool(cas_column.max() > 1) else cas_column


def soft_topk_mask(p: torch.Tensor, ratio: float, tau: float) -> torch.Tensor:
    """``sigmoid((p - p_(k)) / tau)``, ``p_(k)`` the k-th largest value, ``k = max(1, int(ratio * T))``."""
    length = p.shape[0]
    k = max(1, int(ratio * length))
    theta = torch.kthvalue(p, length - k + 1)[0]
    return torch.sigmoid((p - theta) / tau)


def context_weights(p: torch.Tensor, snippet_unc: Optional[torch.Tensor], ratio: float, tau: float, a: float, b: float) -> torch.Tensor:
    """``W = a * m_fg + b * m_ctx`` (+1e-6), normalised to sum 1. ``snippet_unc`` None means no uncertainty term."""
    m_fg = soft_topk_mask(p, ratio, tau)
    p_norm = (p - p.min()) / (p.max() - p.min() + 1e-6)
    u = torch.zeros_like(p) if snippet_unc is None else snippet_unc.clamp(0, 1)
    m_ctx = (1.0 - m_fg) * (1.0 - p_norm) * (1.0 - u)
    weights = a * m_fg + b * m_ctx + 1e-6
    return weights / weights.sum()


@dataclass
class PrototypeBank:
    num_classes: int
    max_per_class: int = 6
    max_hncp_per_class: int = 8
    momentum: float = 0.9
    uncertainty_threshold: float = 0.7
    hncp: bool = False
    context: bool = True
    use_snippet_uncertainty: bool = True
    update: str = 'reference'
    topk_ratio: float = 0.10
    tau: float = 0.05
    ctx_a: float = 0.9
    ctx_b: float = 0.1
    foreground: dict = field(default_factory=dict)  # class -> {'prototypes': [D], 'uncertainties': [float], 'counts': [int]}
    background: dict = field(default_factory=dict)  # class -> {'prototypes': [D], 'uncertainties': [float]} (HNCPs)

    def __post_init__(self):
        if self.update not in UPDATE_RULES:
            raise ValueError(f'update must be one of {UPDATE_RULES}.')

    # -- vectors --------------------------------------------------------------------------------------------------------
    def context_vector(self, feat_td: torch.Tensor, cas_tc: torch.Tensor, cls: int, snippet_unc: Optional[torch.Tensor]) -> torch.Tensor:
        """``mean_t(W_t x_t)`` for one video and class (``feat_td`` ``[T, D]``, ``cas_tc`` ``[T, >= C]``)."""
        p = class_probability(cas_tc[:, cls])
        unc = snippet_unc if self.use_snippet_uncertainty else None
        weights = context_weights(p, unc, self.topk_ratio, self.tau, self.ctx_a, self.ctx_b)
        return (feat_td * weights.unsqueeze(1)).mean(dim=0)

    def _new_vector(self, feat, i, cls, cas, snippet_unc, mean):
        if not self.context or cas is None:
            return mean[i]
        return self.context_vector(feat[i], cas[i], cls, None if snippet_unc is None else snippet_unc[i])

    def _match_vector(self, feat, i, cls, cas, snippet_unc, mean):
        return self._new_vector(feat, i, cls, cas, snippet_unc, mean) if self.update == 'context' else mean[i]

    def similarity_threshold(self, feat, labels, cas=None, snippet_unc=None) -> float:
        """Mean over (video, class) of the distance to that class's nearest prototype; 1.0 when there is none."""
        mean = feat.mean(dim=1)
        distances = []
        for i in range(feat.shape[0]):
            for cls in torch.where(labels[i, :self.num_classes] > 0)[0].tolist():
                entry = self.foreground.get(cls)
                if entry and entry['prototypes']:
                    vector = self._match_vector(feat, i, cls, cas, snippet_unc, mean)
                    distances.append(float(torch.norm(torch.stack(entry['prototypes']) - vector, dim=1).min()))
        return sum(distances) / len(distances) if distances else 1.0

    # -- update ---------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def update_from_batch(self, feat: torch.Tensor, labels: torch.Tensor, video_unc: torch.Tensor,
                          cas: Optional[torch.Tensor] = None, snippet_unc: Optional[torch.Tensor] = None) -> None:
        """``feat`` ``[B, T, D]``, ``labels`` ``[B, C]``, ``video_unc`` ``[B]``, ``cas`` ``[B, T, C(+1)]``, ``snippet_unc`` ``[B, T]``."""
        feat, video_unc = feat.detach(), video_unc.detach()
        cas = None if cas is None else cas.detach()[..., :self.num_classes]
        snippet_unc = None if snippet_unc is None else snippet_unc.detach()
        mean = feat.mean(dim=1)
        threshold = self.similarity_threshold(feat, labels, cas, snippet_unc)
        for i in range(feat.shape[0]):
            unc = float(video_unc[i])
            for cls in torch.where(labels[i, :self.num_classes] > 0)[0].tolist():
                if unc > self.uncertainty_threshold:
                    if self.hncp:
                        self._add_hncp(cls, mean[i].clone(), unc)
                    continue
                self._add_foreground(feat, i, cls, cas, snippet_unc, mean, unc, threshold)

    def _add_hncp(self, cls: int, vector: torch.Tensor, unc: float) -> None:
        entry = self.background.setdefault(cls, {'prototypes': [], 'uncertainties': []})
        if len(entry['prototypes']) < self.max_hncp_per_class:
            entry['prototypes'].append(vector)
            entry['uncertainties'].append(unc)
            return
        least = min(range(len(entry['uncertainties'])), key=entry['uncertainties'].__getitem__)
        if unc < entry['uncertainties'][least]:
            entry['prototypes'][least], entry['uncertainties'][least] = vector, unc

    def _add_foreground(self, feat, i, cls, cas, snippet_unc, mean, unc, threshold) -> None:
        entry = self.foreground.setdefault(cls, {'prototypes': [], 'uncertainties': [], 'counts': []})
        new = lambda: self._new_vector(feat, i, cls, cas, snippet_unc, mean).clone()  # noqa: E731
        if not entry['prototypes']:
            entry['prototypes'].append(new())
            entry['uncertainties'].append(unc)
            entry['counts'].append(1)
            return
        vector = self._match_vector(feat, i, cls, cas, snippet_unc, mean)
        distances = torch.norm(torch.stack(entry['prototypes']) - vector, dim=1)
        nearest = int(distances.argmin())
        if float(distances[nearest]) < threshold:
            entry['prototypes'][nearest] = entry['prototypes'][nearest] * self.momentum + vector * (1 - self.momentum)
            entry['uncertainties'][nearest] = min(entry['uncertainties'][nearest], unc)
            entry['counts'][nearest] += 1
        elif len(entry['prototypes']) < self.max_per_class:
            entry['prototypes'].append(new())
            entry['uncertainties'].append(unc)
            entry['counts'].append(1)
        else:
            worst = max(range(len(entry['uncertainties'])), key=entry['uncertainties'].__getitem__)
            if unc < entry['uncertainties'][worst]:
                # The public code replaces with the plain mean here even though new prototypes are context vectors.
                entry['prototypes'][worst] = vector.clone() if self.update == 'context' else mean[i].clone()
                entry['uncertainties'][worst] = unc
                entry['counts'][worst] = 1

    # -- losses ---------------------------------------------------------------------------------------------------------
    def alignment_loss(self, feat: torch.Tensor, labels: torch.Tensor, video_unc: torch.Tensor) -> torch.Tensor:
        """Confident videos only: per class, min over the class's prototypes of ``mean_d (x_mean - p)^2``; averaged
        over classes, then videos. 0 when nothing qualifies."""
        video_unc = video_unc.detach()
        mean = feat.mean(dim=1)
        per_video = []
        for i in range(feat.shape[0]):
            if float(video_unc[i]) > self.uncertainty_threshold:
                continue
            per_class = []
            for cls in torch.where(labels[i, :self.num_classes] > 0)[0].tolist():
                entry = self.foreground.get(cls)
                if entry and entry['prototypes']:
                    protos = torch.stack(entry['prototypes']).to(feat.device)
                    per_class.append(((mean[i].unsqueeze(0) - protos) ** 2).mean(dim=1).min())
            if per_class:
                per_video.append(torch.stack(per_class).mean())
        return torch.stack(per_video).mean() if per_video else feat.new_zeros(())

    def attraction_repulsion_loss(self, feat: torch.Tensor, labels: torch.Tensor, temperature: float = 0.3) -> torch.Tensor:
        """Per (video, class) with both foreground prototypes and HNCPs: ``-log(sum exp(cos(x, p+) / t) / (sum exp(cos(x,
        p+) / t) + sum exp(cos(x, p-) / t)))``; averaged. Every video counts, uncertain ones too (as the public code)."""
        anchors = F.normalize(feat.mean(dim=1), dim=1)
        losses = []
        for i in range(feat.shape[0]):
            for cls in torch.where(labels[i, :self.num_classes] > 0)[0].tolist():
                fg, bg = self.foreground.get(cls), self.background.get(cls)
                if not fg or not fg['prototypes'] or not bg or not bg['prototypes']:
                    continue
                positive = F.normalize(torch.stack(fg['prototypes']).to(feat.device), dim=1)
                negative = F.normalize(torch.stack(bg['prototypes']).to(feat.device), dim=1)
                s_pos = torch.exp(F.cosine_similarity(anchors[i:i + 1], positive) / temperature).sum()
                s_neg = torch.exp(F.cosine_similarity(anchors[i:i + 1], negative) / temperature).sum()
                losses.append(-torch.log(s_pos / (s_pos + s_neg)))
        return torch.stack(losses).mean() if losses else feat.new_zeros(())

    # -- saving ---------------------------------------------------------------------------------------------------------
    SETTINGS = ('num_classes', 'max_per_class', 'max_hncp_per_class', 'momentum', 'uncertainty_threshold', 'hncp', 'context',
                'use_snippet_uncertainty', 'update', 'topk_ratio', 'tau', 'ctx_a', 'ctx_b')

    def state_dict(self) -> dict:
        def pack(entries):
            return {int(cls): {key: ([p.detach().cpu() for p in value] if key == 'prototypes' else list(value))
                               for key, value in entry.items()} for cls, entry in entries.items()}
        return {'settings': {name: getattr(self, name) for name in self.SETTINGS},
                'foreground': pack(self.foreground), 'background': pack(self.background)}

    def load_state_dict(self, state: dict, device=None) -> None:
        def unpack(entries):
            return {int(cls): {key: ([p.to(device) if device is not None else p for p in value] if key == 'prototypes'
                                     else list(value)) for key, value in entry.items()} for cls, entry in entries.items()}
        self.foreground, self.background = unpack(state.get('foreground', {})), unpack(state.get('background', {}))

    @classmethod
    def from_state_dict(cls, state: dict, device=None) -> 'PrototypeBank':
        bank = cls(**state['settings'])
        bank.load_state_dict(state, device)
        return bank

    def summary(self) -> dict:
        return {'foreground': {cls: len(e['prototypes']) for cls, e in sorted(self.foreground.items())},
                'hncp': {cls: len(e['prototypes']) for cls, e in sorted(self.background.items())}}
