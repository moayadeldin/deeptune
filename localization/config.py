"""deeptune.py flags of ``--task localization`` (CtxPL), with the paper's defaults. Torch-free.

Defaults are those of CtxPL's ``options.py`` and of the attributes ``CTXPL.__init__`` reads with ``hasattr`` fallbacks
(Hussain & Gondra, CRV 2026, MIT). Where a public option name clashes with a DeepTune flag it is renamed: ``--k`` (top-k
ratio of the MIL losses) is ``--mil_k`` (DeepTune's ``--k`` is the number of folds), ``--interval`` is
``--eval_interval``, ``--activate_HNCPs`` is ``--hncp``, ``--lr`` and ``--batch_size`` are DeepTune's
``--learning_rate`` and ``--batch_size`` (when not given on the command line, a localisation run uses the paper's
5e-5 and 10).
"""
from __future__ import annotations

import argparse

TASKS = ('classification', 'localization')
FEATURE_FORMATS = ('cache', 'co2net')
PAPER_LEARNING_RATE = 5e-5
PAPER_BATCH_SIZE = 10
PAPER_SEED = 3552

# (flag, type, default, help). Every one is recorded by save_args and refused without --task localization.
LOCALIZATION_FLAGS = (
    ('--features', str, None, 'Localisation: snippet features. A folder from extract_features.py --streams rgb motion '
                              '(--feature_format cache), or a CO2-Net <name>-I3D-JOINTFeatures.npy (co2net).'),
    ('--feature_format', str, 'cache', "Localisation: 'cache' (the Phase 1 feature folder; --df is a manifest with videos or "
                                        "video_id, labels joined by ';', and split train/val/test) or 'co2net' (THUMOS'14 as "
                                        'released by CO2-Net/CtxPL; --df is its <name>-Annotations folder).'),
    ('--d_rgb', int, None, 'Localisation: width of the RGB stream (default: from the features; CO2-Net 1024).'),
    ('--d_motion', int, None, 'Localisation: width of the motion stream (default: from the features; CO2-Net 1024).'),
    ('--feature_fps', float, 25.0, 'Localisation, co2net only: frame rate the features were extracted at (default 25).'),
    ('--feature_stride_frames', int, 16, 'Localisation, co2net only: frames per snippet step (default 16). A cache folder '
                                         'records both per video.'),
    ('--loc_ground_truth', str, None, 'Localisation, cache only: CSV of video-id,t-start,t-end,label (seconds) for the val '
                                      'and test videos; used only to score them, never to train.'),
    ('--loc_val_fraction', float, 0.1, 'Localisation: share of training videos (whole groups) held out to pick the best '
                                       'iteration when the manifest has no val split (default 0.1; 0 = keep the last).'),
    ('--pretrained_ckpt', str, None, 'Localisation: start from these weights (a CtxPL state_dict such as the released '
                                     'best_CTXPL.pkl, or a DeepTune ctxpl_checkpoint.pt). With --max_iter 0 only evaluates.'),
    ('--max_iter', int, 20000, 'Localisation: training iterations (default 20000).'),
    ('--eval_interval', int, 200, 'Localisation: evaluate on the val split every N iterations (public --interval; default 200).'),
    ('--max_seqlen', int, 320, 'Localisation: snippets per training video after resampling (default 320).'),
    ('--num_similar', int, 3, 'Localisation: same-class video pairs per batch, for the co-activity loss (default 3).'),
    ('--weight_decay', float, 5e-4, 'Localisation: Adam weight decay (default 5e-4).'),
    ('--dropout_ratio', float, 0.7, 'Localisation: dropout of the fusion and classifier layers (default 0.7).'),
    ('--mil_k', float, 7.0, 'Localisation: the MIL losses average the top T/k snippets (public --k; default 7).'),
    ('--rat_atn', float, 9.0, 'Localisation: the evidential loss uses the top T/rat_atn snippets by attention (default 9).'),
    ('--amplitude', float, 0.7, 'Localisation: amplitude of the uncertainty curve (default 0.7).'),
    ('--alpha_edl', float, 1.0, 'Localisation: weight of the evidential loss (default 1).'),
    ('--alpha_uct_guide', float, 0.4, 'Localisation: weight of the uncertainty-guided attention loss (default 0.4).'),
    ('--alpha1', float, 0.8, 'Localisation: weight of the attention norm loss (default 0.8).'),
    ('--alpha2', float, 0.8, 'Localisation: weight of the guide loss (default 0.8).'),
    ('--alpha3', float, 1.0, 'Localisation: weight of the co-activity contrastive loss (default 1).'),
    ('--alpha4', float, 1.0, 'Localisation: weight of the mutual attention loss (default 1).'),
    ('--gamma_oic', float, 0.2, 'Localisation: proposal score = outer-inner contrast + gamma x video score (default 0.2).'),
    ('--proposal_class_threshold', float, 0.2, 'Localisation: classes with a video score of at least this get proposals '
                                               '(default 0.2).'),
    ('--nms_sigma', float, 0.3, 'Localisation: sigma of the Gaussian soft-NMS (default 0.3).'),
    ('--uncertainty_threshold', float, 0.7, 'Localisation: videos above this evidential uncertainty do not update '
                                            'prototypes (with --hncp they become hard-negative ones; default 0.7).'),
    ('--prototype_momentum', float, 0.9, 'Localisation: momentum of prototype updates (default 0.9).'),
    ('--prototype_loss_weight', float, 1.0, 'Localisation: weight of the prototype alignment loss (default 1; 0 = no '
                                            'prototype loss, the DELU baseline).'),
    ('--max_prototypes_per_class', int, 6, 'Localisation: foreground prototypes per class (default 6).'),
    ('--max_hncp_per_class', int, 8, 'Localisation: hard-negative context prototypes per class (default 8).'),
    ('--ctx_a', float, 0.9, 'Localisation: weight of the foreground mask in the context weights W_t (default 0.9).'),
    ('--ctx_b', float, 0.1, 'Localisation: weight of the context (background) mask in W_t (default 0.1).'),
    ('--ctx_topk_ratio', float, 0.1, 'Localisation: share of snippets in the soft top-k foreground mask (default 0.1).'),
    ('--ctx_tau', float, 0.05, 'Localisation: softness of the top-k mask (default 0.05).'),
)
LOCALIZATION_CHOICES = (
    ('--use_snippet_uncertainty', ('on', 'off'), 'on', 'Localisation: use snippet uncertainty in the context mask '
                                                       '(default on, as the paper describes; the public code never sets it).'),
    ('--prototype_update', ('reference', 'context'), 'reference',
     "Localisation: 'reference' adds context vectors but updates and replaces prototypes with plain means (the public "
     "code); 'context' uses the context vector for all of them."),
)
LOCALIZATION_SWITCHES = (
    ('--hncp', 'Localisation: hard-negative context prototypes and the attraction-repulsion loss (public --activate_HNCPs).'),
    ('--no_context_protos', 'Localisation: prototypes from plain mean features instead of context-weighted ones (ablation).'),
)


def _dest(flag: str) -> str:
    return flag.lstrip('-').replace('-', '_')


LOCALIZATION_ARG_NAMES = ('task', *(_dest(f[0]) for f in LOCALIZATION_FLAGS), *(_dest(f[0]) for f in LOCALIZATION_CHOICES),
                          *(_dest(f[0]) for f in LOCALIZATION_SWITCHES))
LOCALIZATION_ONLY_NAMES = tuple(name for name in LOCALIZATION_ARG_NAMES if name != 'task')


def add_localization_arguments(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group('Action localisation (video, --task localization: CtxPL on cached snippet features)')
    g.add_argument('--task', choices=TASKS, default='classification',
                   help="Video: 'classification' (default) trains a clip model; 'localization' trains CtxPL (Hussain & "
                        'Gondra, CRV 2026) on cached snippet features from video-level labels only, and writes '
                        'segments with times.')
    for flag, kind, default, text in LOCALIZATION_FLAGS:
        if flag == '--feature_format':
            g.add_argument(flag, choices=FEATURE_FORMATS, default=default, help=text)
        else:
            g.add_argument(flag, type=kind, default=default, help=text)
    for flag, choices, default, text in LOCALIZATION_CHOICES:
        g.add_argument(flag, choices=choices, default=default, help=text)
    for flag, text in LOCALIZATION_SWITCHES:
        g.add_argument(flag, action='store_true', help=text)


def localization_issues(args, given: set) -> list[str]:
    """Cheap checks of a deeptune.py command line, before anything loads. `given` = flag names on the command line."""
    if getattr(args, 'task', 'classification') != 'localization':
        stray = sorted(f'--{name}' for name in LOCALIZATION_ONLY_NAMES if name in given)
        return [f'{", ".join(stray)} only apply with --task localization.'] if stray else []
    issues = []
    if args.modality != 'video':
        issues.append('--task localization is for the video modality.')
    if not args.features:
        issues.append('--task localization needs --features (a feature folder or a CO2-Net .npy).')
    for name in ('max_iter', 'eval_interval', 'max_seqlen', 'num_similar', 'max_prototypes_per_class', 'max_hncp_per_class',
                 'feature_stride_frames'):
        value = getattr(args, name)
        if value < (0 if name in ('max_iter', 'num_similar') else 1):
            issues.append(f'--{name} must be {"0 or more" if name in ("max_iter", "num_similar") else "at least 1"}.')
    for name in ('d_rgb', 'd_motion'):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            issues.append(f'--{name} must be at least 1.')
    for name in ('mil_k', 'rat_atn', 'feature_fps', 'nms_sigma', 'ctx_tau'):
        if not getattr(args, name) > 0:
            issues.append(f'--{name} must be above 0.')
    for name in ('loc_val_fraction', 'dropout_ratio', 'ctx_topk_ratio', 'prototype_momentum'):
        if not 0 <= getattr(args, name) < 1:
            issues.append(f'--{name} must be in [0, 1).')
    batch = args.batch_size if 'batch_size' in given else PAPER_BATCH_SIZE
    if batch < 2 * args.num_similar:
        issues.append(f'--batch_size {batch} cannot hold --num_similar {args.num_similar} pairs (needs at least '
                      f'{2 * args.num_similar}).')
    return issues


def localization_settings(args) -> dict:
    """The run's localisation settings, as recorded."""
    return {name: getattr(args, name) for name in LOCALIZATION_ARG_NAMES}
