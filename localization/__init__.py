"""Weakly-supervised temporal action localisation: a DeepTune port of CtxPL.

CtxPL: Hussain & Gondra, "Context-based Prototype Learning for Weakly-Supervised Temporal Action Localization",
CRV 2026 (https://github.com/moayadeldin/CtxPL, MIT licence, commit 9209139). CtxPL builds on DELU (Chen et al.,
"Dual-Evidential Learning for Weakly-supervised Temporal Action Localization", ECCV 2022) and CO2-Net (Hong et al.,
"Cross-modal Consensus Network for Weakly Supervised Temporal Action Localization", ACM MM 2021).

This package re-implements the method; no file of the public code is copied. Module and parameter names of the
network follow the public ``model.py`` so its released ``state_dict`` loads strictly. Every deviation from the public
code, with its reason, is listed in ``docs/video-plan/ctxpl-port.md``.

- :mod:`localization.model` - ``CtxPLHead`` (cross-modal attention, fusion, classifier -> CAS and attention).
- :mod:`localization.losses` - MIL, evidential, uncertainty-guided, co-activity, mutual, norm and guide losses.
- :mod:`localization.prototypes` - context prototypes, hard-negative context prototypes (HNCPs), their losses' inputs.
- :mod:`localization.data` - snippet features (Phase 1 cache or CO2-Net ``.npy``), pair sampling, resampling, clocks.
- :mod:`localization.proposals` - multi-threshold proposals, outer-inner contrast, soft-NMS, Part A output files.
- :mod:`localization.train` - training loop, evaluation, checkpoints; :mod:`localization.run` - the CLI glue.
"""
