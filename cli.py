from argparse import ArgumentParser, RawTextHelpFormatter
from enum import Enum
from pathlib import Path
from typing import Optional
from utils import UseCase, RunType, get_model_architecture, is_native_video_architecture, lora_rank_ignored_reason, set_seed
from trainers.param_count import parse_param_count
from handlers.video_args import VIDEO_DATA_ARG_NAMES, add_video_data_arguments
from handlers.video_arch import PROBE_ARCHITECTURES, VIDEO_ARCH_ARG_NAMES, add_video_arch_arguments, flag_was_given, parse_pooling_spec, pooling_argument, pooling_from_args, resolve_model_version, spec_num_frames
from handlers.training_args import TRAINING_BASICS_ARG_NAMES, add_training_basics_arguments, apply_config_defaults
from handlers.evaluation_args import (DFANALYZE_ARG_NAMES, DFANALYZE_EMBED_ARG_NAMES, EVALUATION_ARG_NAMES, add_dfanalyze_arguments,
                                      add_evaluation_arguments)
from handlers.abstention_args import ABSTENTION_ARG_NAMES, add_abstention_arguments
from localization.config import LOCALIZATION_ARG_NAMES, add_localization_arguments
import json
import os, shutil

DEFAULT_LORA_RANK = 16


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise ValueError(text)
    return value


class DeepTuneVisionOptions:
    """
    Class for dynamically creating DeepTune's CLI arguments.
    """
    def __init__(self, run_type: RunType, args=None):
        self._build_parser(run_type)

        # --- training basics (T1): --config file values become defaults, explicit flags win ---
        apply_config_defaults(self.parser, args)
        # --- end training basics ---
        parsed_args = self.parser.parse_args(args)
        self._read_parsed_args(run_type, parsed_args, args)

    @classmethod
    def build_parser(cls, run_type: RunType) -> ArgumentParser:
        """The parser of `run_type` with every flag, without parsing, seeding or printing anything. For tools that read
        the flags, such as the desktop GUI coverage test (tests/test_gui_coverage.py)."""
        options = cls.__new__(cls)
        options._build_parser(run_type)
        return options.parser

    def _build_parser(self, run_type: RunType) -> None:
        self.parser = ArgumentParser(
            description=(
                "Run DeepTune's multimodal training pipeline. "
                "Provide a dataset with --df and select its input type with --modality."
            ),
            epilog=(
                "Example:\n"
                "  python -m deeptune --modality images --df path/to/data.parquet"
            ),
            formatter_class=RawTextHelpFormatter
        )
        self.mode = run_type
        self._add_default_args()

        if run_type == RunType.TabPFNTRAIN:
            self._add_tabpfn_train_args()
        if run_type == RunType.TabPFNEVAL:
            self._add_tabpfn_eval_args()
        if run_type == RunType.TabPFNEMBD:
            self._add_tabpfn_embed_args()
        if run_type == RunType.ONECALL:
            self._add_onecall_args()
        if run_type == RunType.TRAIN:
            self._add_training_args()
        if run_type in (RunType.EVAL, RunType.EMBED):
            self._add_eval_embed_args()
        if run_type == (RunType.GANDALF):
            self._add_gandalf_args()
        if run_type == (RunType.TIMESERIES):
            self._add_timeseries_args()
        if run_type == RunType.COORDINATE_REGRESSION:
            self._add_coordinate_regression_args()

    def _read_parsed_args(self, run_type: RunType, parsed_args, args) -> None:
        # --- training basics (T1) ---
        self.config: Optional[str] = parsed_args.config
        if run_type in (RunType.TRAIN, RunType.ONECALL):
            for name in TRAINING_BASICS_ARG_NAMES:
                setattr(self, name, getattr(parsed_args, name))
        # --- end training basics ---
        # --- evaluation suite and df-analyze export (B3) ---
        evaluation_names = {RunType.ONECALL: EVALUATION_ARG_NAMES + DFANALYZE_ARG_NAMES,
                            RunType.EMBED: DFANALYZE_ARG_NAMES + DFANALYZE_EMBED_ARG_NAMES}.get(run_type, ())
        for name in evaluation_names:
            setattr(self, name, getattr(parsed_args, name))
        # --- end B3 ---
        # --- abstention (R2) ---
        if run_type == RunType.ONECALL:
            for name in ABSTENTION_ARG_NAMES:
                setattr(self, name, getattr(parsed_args, name))
        # --- end R2 ---
        # --- action localisation (C2, CtxPL): --task localization and its flags ---
        if run_type == RunType.ONECALL:
            for name in LOCALIZATION_ARG_NAMES:
                setattr(self, name, getattr(parsed_args, name))
        # --- end C2 ---
        # self.input_dir: Optional[Path] = parsed_args.input_dir.resolve() if parsed_args.input_dir else None
        self.out: Optional[Path] = parsed_args.out.resolve() if parsed_args.out else None
        self.batch_size: Optional[int] = parsed_args.batch_size
        self.num_frames: int = parsed_args.num_frames
        self.pooling: str = parsed_args.pooling
        self._parse_video_data_args(parsed_args)
        self.mode : Optional[str] = parsed_args.mode
        self.grouper: Optional[str] = parsed_args.grouper
        self.fixed_seed: bool = parsed_args.fixed_seed
        # Per-prediction error model (A4): recorded in cli_arguments.json;
        # trainers/*/train.py pass it to the Trainer as fit_error_model.
        self.no_error_model: bool = parsed_args.no_error_model

        if run_type == RunType.TabPFNTRAIN:
            self.target_column: Optional[str] = parsed_args.target_column
            self.train_df: Optional[Path] = parsed_args.train_df
            self.val_df: Optional[Path] = parsed_args.val_df
            self.num_epochs: Optional[int] = parsed_args.num_epochs
            self.finetuning_mode: bool = parsed_args.finetuning_mode
        if run_type == RunType.TabPFNEVAL:
            self.target_column: Optional[str] = parsed_args.target_column
            self.eval_df: Optional[Path] = parsed_args.eval_df
            self.model_weights: Optional[Path] = (
                parsed_args.model_weights.resolve() if parsed_args.model_weights else None
            )
            self.finetuning_mode: bool = parsed_args.finetuning_mode

        if run_type == RunType.TabPFNEMBD:
            self.train_df = parsed_args.train_df
            self.eval_df = parsed_args.eval_df
            self.model_weights: Optional[Path] = (
                parsed_args.model_weights.resolve() if parsed_args.model_weights else None
            )
            self.mode : Optional[str] = parsed_args.mode
            self.target_column: Optional[str] = parsed_args.target_column
            self.finetuning_mode: bool = parsed_args.finetuning_mode


        if run_type == RunType.ONECALL:
            self.modality: str = parsed_args.modality
            self.df: Optional[Path] = parsed_args.df
            self.model_version: str = parsed_args.model_version
            self.num_classes: Optional[int] = parsed_args.num_classes
            self.use_peft: bool = parsed_args.use_peft
            self.target: Optional[str] = parsed_args.target
            self.raw_data: bool = parsed_args.raw_data
            self.finetuning_mode: bool = parsed_args.finetuning_mode
            self.freeze_backbone: bool = parsed_args.freeze_backbone
            self.num_epochs: int = parsed_args.num_epochs
            self.learning_rate: float = parsed_args.learning_rate
            self.added_layers: Optional[int] = parsed_args.added_layers
            self.embed_size: Optional[int] = parsed_args.embed_size
            self.trainable_params: Optional[int] = parsed_args.trainable_params


            # ganadalf specific
            self.type: Optional[str] = parsed_args.type
            self.continuous_cols = parsed_args.continuous_cols
            self.categorical_cols = parsed_args.categorical_cols

            # timeseries specific
            self.time_idx_column = parsed_args.time_idx_column

        
        if run_type in (RunType.TRAIN, RunType.GANDALF, RunType.TIMESERIES):
            self.num_epochs: Optional[int] = parsed_args.num_epochs
            
        if run_type in (RunType.TRAIN, RunType.EVAL,RunType.EMBED):
            self.num_classes: Optional[int] = parsed_args.num_classes
            self.mode: Optional[str] = parsed_args.mode
            self.use_peft: bool = parsed_args.use_peft
        
        if run_type in (RunType.TRAIN, RunType.EVAL, RunType.EMBED):
            self.model_version: Optional[str] = parsed_args.model_version
            self.added_layers: Optional[int] = parsed_args.added_layers
            self.embed_size: Optional[int] = parsed_args.embed_size
            self.freeze_backbone: bool = parsed_args.freeze_backbone
            
        if run_type == RunType.TRAIN:
            self.fixed_seed: bool = parsed_args.fixed_seed
            self.num_epochs: Optional[int] = parsed_args.num_epochs
            self.learning_rate: Optional[float] = parsed_args.learning_rate
            self.train_df: Optional[Path] = parsed_args.train_df
            self.val_df:Optional[Path] = parsed_args.val_df
            self.trainable_params: Optional[int] = parsed_args.trainable_params
            set_seed(self.fixed_seed)
        if run_type == RunType.GANDALF:
            self.learning_rate: Optional[float] = parsed_args.learning_rate
            self.train_df: Optional[Path] = parsed_args.train_df
            self.val_df:Optional[Path] = parsed_args.val_df
            self.tabular_target_column = parsed_args.tabular_target_column
            self.continuous_cols = parsed_args.continuous_cols
            self.categorical_cols = parsed_args.categorical_cols
            self.gflu_stages = parsed_args.gflu_stages
            self.type = parsed_args.type
            self.model_weights: Optional[Path] = (
                parsed_args.model_weights.resolve() if parsed_args.model_weights else None
            )
            self.eval_df: Optional[Path] = parsed_args.eval_df
            self.df: Optional[Path] = parsed_args.df
            
        if run_type == RunType.TIMESERIES:
            self.df: Optional[Path] = parsed_args.df
            self.train_df: Optional[Path] = parsed_args.train_df
            self.val_df:Optional[Path] = parsed_args.val_df
            self.max_encoder_length: Optional[int] = parsed_args.max_encoder_length
            self.max_prediction_length: Optional[int] = parsed_args.max_prediction_length
            self.time_varying_known_categoricals = parsed_args.time_varying_known_categoricals
            self.time_varying_unknown_categoricals = parsed_args.time_varying_unknown_categoricals
            self.static_categoricals = parsed_args.static_categoricals
            self.time_varying_unknown_reals = parsed_args.time_varying_unknown_reals
            self.time_varying_known_reals = parsed_args.time_varying_known_reals
            self.static_reals = parsed_args.static_reals
            self.time_idx_column = parsed_args.time_idx_column
            self.target_column = parsed_args.target_column
            self.group_ids = parsed_args.group_ids
            self.eval_df: Optional[Path] = parsed_args.eval_df
            self.model_weights: Optional[Path] = (
                parsed_args.model_weights.resolve() if parsed_args.model_weights else None
            )

        if run_type == RunType.COORDINATE_REGRESSION:
            self.df : Optional[Path] = parsed_args.df
            self.learning_rate: Optional[float] = parsed_args.learning_rate
            self.num_epochs: Optional[int] = parsed_args.num_epochs
            self.fixed_seed: bool = parsed_args.fixed_seed
            self.heatmap_size: Optional[int] = parsed_args.heatmap_size
            self.model_version: Optional[str] = parsed_args.model_version
            
            
        if run_type in (RunType.EVAL, RunType.EMBED):
            self.eval_df: Optional[Path] = parsed_args.eval_df
            self.df: Optional[Path] = parsed_args.df
            self.model_weights: Optional[Path] = (
                parsed_args.model_weights.resolve() if parsed_args.model_weights else None
            )
        
        # TODO: use_peft should be only for training, use_case for embed and eval;
        #       Requires making sure pretrained models are supported for embed and eval...
        if run_type == RunType.EMBED:
            self.use_case: UseCase = UseCase.from_string(parsed_args.use_case)
        
        self._parse_video_arch_args(parsed_args, args)  # temporal video architectures (Phase 3)
        self.model = self._parse_model_str(run_type)
        self.model_architecture = ( get_model_architecture(self.model_version) ) if self.model_version else 'not_provided'
        if run_type in (RunType.TRAIN, RunType.ONECALL, RunType.EVAL, RunType.EMBED):
            self.lora_rank: Optional[int] = self._parse_lora_rank(parsed_args.lora_rank, run_type)

    def _parse_lora_rank(self, given: Optional[int], run_type: RunType) -> Optional[int]:
        """What to record as lora_rank. Evaluation and embedding keep None when the
        flag is absent, since the value then comes from the run's record. A training
        run records the rank only when the model reads it, so that None keeps meaning
        'the rank is embed_size', both for old runs and for the other PEFT models."""
        if run_type in (RunType.EVAL, RunType.EMBED):
            return given
        if getattr(self, 'trainable_params', None) is not None and self.use_peft:
            # the budget chooses the LoRA rank; a rank the user also gave would be silently replaced
            if is_native_video_architecture(self.model_version) and given is not None:
                self.parser.error(f'--lora_rank {given} and --trainable_params both set the LoRA rank (the budget picks '
                                  'the largest rank that fits). Give one of them.')
            if not is_native_video_architecture(self.model_version) and getattr(self, 'embed_size', None) is not None:
                self.parser.error(f'--embed_size {self.embed_size} and --trainable_params: on {self.model_version} the '
                                  'LoRA rank is also the head width (embed_size), and the budget picks it. Give one '
                                  'of them.')
        if self.use_peft and is_native_video_architecture(self.model_version):
            return DEFAULT_LORA_RANK if given is None else given
        if given is not None:
            print(f'--lora_rank {given} is ignored: {lora_rank_ignored_reason(self.model_version, self.use_peft)}')
        return None

    
    def to_dict(self) -> dict:
        d = {}
        for k, v in vars(self).items():
            if k == "parser":
                continue
            if isinstance(v, Path):
                d[k] = str(v.resolve())
            elif isinstance(v, Enum):
                d[k] = v.value
            else:
                d[k] = v
        return d

    def record_effective_head(self, added_layers, embed_size) -> None:
        """See :func:`record_effective_head`."""
        record_effective_head(self, added_layers, embed_size)

    def save_args(self, outdir: str) -> None:
        """
        Save the CLI arguments to a JSON file.
        """
        from desktop.config import write_json
        write_json(Path(outdir) / 'cli_arguments.json', self.to_dict())

    def _add_default_args(self):
        p = self.parser

        # --- training basics (T1) ---
        p.add_argument('--config', type=str, default=None, metavar='FILE',
                       help="""JSON or YAML file of default values, keyed by flag name without the dashes, e.g. num_epochs: 20.
Flags on the command line win. An unknown key is an error. Paths are relative to the current folder.
A store_true flag set to true in the file cannot be turned off on the command line.""")
        # --- end training basics ---

        # Dataset args
        # p.add_argument('--input_dir', type=Path, help='Directory containing input data.')
        p.add_argument('--mode', type=str, required=False, choices=['reg','cls'], help='Mode: Classification or Regression')
        # p.add_argument('--num_classes', type=int,required=False, help='Number of classes in your dataset.')
        p.add_argument('--out', type=Path, required=True, help='Destination directory name for results.')
        p.add_argument('--grouper', type=str, required=False, help='Column name to be used as grouper for stratified splitting.')

        # Model args
        p.add_argument('--model_version', type=str, help='Model version to use.')
        p.add_argument('--added_layers', type=int, choices=[1,2], help='Number of layers to add to the model.')
        p.add_argument('--embed_size', type=int, help='The number of features desired to obtain when using the model to extract embeddings. With --added_layers 2 this is the width of the hidden head layer.')
        p.add_argument('--lora_rank', type=_positive_int, default=None, metavar='R',
                       help=f"""LoRA rank for --use-peft on native video models (r3d_18, swin3d_t, ...), default {DEFAULT_LORA_RANK} for training.
Evaluation and embedding read it from the run's cli_arguments.json. A run recorded without it used --embed_size as the rank.
Other PEFT models ignore this flag and use --embed_size as their rank.""")
        p.add_argument('--freeze-backbone', action='store_true', help='Freeze backbone.')
        p.add_argument('--fixed-seed', action='store_true', help='Use fixed seed 42.')
        p.add_argument('--batch_size', type=int, help='Batch size.')

        # Video-modality args (ignored for other modalities)
        p.add_argument('--num_frames', type=int, default=8, help='Number of frames to uniformly sample per video clip (video modality only).')
        p.add_argument('--pooling', type=pooling_argument, default='mean', help="How per-frame outputs are pooled into a clip-level prediction for frame-sampling video models (video modality only). 'single_frame' is the Karpathy single-frame baseline: the 2D backbone sees only the middle frame. Ignored for DeepTune's native video architectures (which reject 'single_frame'). Other architectures: see --video_arch; a run records its architecture here.")
        add_video_arch_arguments(p)
        self._add_video_data_args()

        # Per-prediction error estimate (images/video). On by default.
        p.add_argument('--no_error_model', action='store_true',
                       help='Do not fit the per-prediction error model (error_model.json) on the validation split after '
                            'training. Without it, eval/inference outputs have no expected_error column.')

    # --- video data layer (Phase 1): decoding, sampling, augmentation, TTA, workers ---
    def _add_video_data_args(self):
        add_video_data_arguments(self.parser)

    def _parse_video_data_args(self, parsed_args):
        for name in VIDEO_DATA_ARG_NAMES:
            setattr(self, name, getattr(parsed_args, name))

    # --- temporal video architectures (Phase 3, handlers/video_arch.py) ---
    def _parse_video_arch_args(self, parsed_args, argv):
        for name in VIDEO_ARCH_ARG_NAMES:
            setattr(self, name, getattr(parsed_args, name))
        if self.video_arch is not None:
            self.pooling = pooling_from_args(self, flag_was_given(self.parser, argv, 'num_frames'))
            self.num_frames = spec_num_frames(self.pooling, self.num_frames)
        if hasattr(self, 'model_version'):
            self.model_version = resolve_model_version(self, is_native_video_architecture)
        self._apply_hub_backbone_rules(parsed_args, argv)

    def _apply_hub_backbone_rules(self, parsed_args, argv):
        """V-JEPA 2, VideoMAE, SigLIP 2, DINOv3 (handlers/video_backbones.py): the licence, and the default recipe."""
        from handlers.video_backbones import accept_weights_licences, check_frame_count, hub_backbone, require_weights_choice
        accept_weights_licences(self.accept_weights_licence)
        version = getattr(self, 'model_version', None)
        info = hub_backbone(version)
        if self.unfreeze_backbone:
            if info is None or not info.frozen_by_default:
                self.parser.error(f'--unfreeze_backbone does nothing on {version}: it is not frozen by default. Leave the flag out.')
            if getattr(self, 'freeze_backbone', False) or getattr(self, 'use_peft', False):
                self.parser.error('--unfreeze_backbone trains the whole encoder, so it cannot go with --freeze-backbone or --use-peft.')
        if info is None:
            return
        try:
            require_weights_choice(version)
            check_frame_count(version, parsed_args.num_frames)
        except ValueError as exc:
            self.parser.error(str(exc))
        if info.kind == 'video':
            self._apply_probe_rule(version, argv)
        if (info.frozen_by_default and hasattr(self, 'freeze_backbone') and not self.freeze_backbone
                and not self.unfreeze_backbone and not getattr(self, 'use_peft', False)):
            print(f'{version}: the backbone stays frozen (the default recipe). --unfreeze_backbone or --use-peft train it.')
            self.freeze_backbone = True

    def _apply_probe_rule(self, version, argv):
        """Clip models read their tokens through a probe. The default --pooling is replaced, and the run says so. An explicit
        frame pooling is refused: an ablation of `mean` against the probe would otherwise compare two identical models."""
        advice = f'{version} reads its tokens through a probe; for a plain mean of them use --video_arch linear_probe.'
        if self.video_arch is not None:
            if self.video_arch not in PROBE_ARCHITECTURES:
                self.parser.error(f'--video_arch {self.video_arch} does not apply. {advice}')
            return
        if parse_pooling_spec(self.pooling)[0] in PROBE_ARCHITECTURES:
            return
        if self.pooling != 'mean' or flag_was_given(self.parser, argv, 'pooling'):
            self.parser.error(f'--pooling {self.pooling} does not apply. {advice}')
        self.pooling = pooling_from_args({'video_arch': 'attentive_probe', 'pooling': 'mean', 'probe_width': self.probe_width,
                                          'probe_depth': self.probe_depth, 'probe_heads': self.probe_heads})
        print(f'{version}: using the head {self.pooling} (the default recipe). --video_arch linear_probe is the plain mean of the tokens.')

    def _add_tabpfn_train_args(self):
        p = self.parser
        p.add_argument('--target_column', type=str, required=False, help="Specify the name of your target column.")
        p.add_argument('--train_df', type=Path, help='Path to the train dataset (parquet file).', required=True)
        p.add_argument('--val_df', type=Path, help='Path to the validation dataset (parquet file).', required=True)
        p.add_argument('--finetuning-mode', action='store_true', help='If set, perform fine-tuning instead of training from scratch.')
        p.add_argument('--num_epochs', type=int, help='Number of epochs.')

    def _add_tabpfn_eval_args(self):

        p = self.parser
        p.add_argument('--target_column', type=str, required=False, help="Specify the name of your target column.")
        p.add_argument('--eval_df', type=Path, help='Path to the evaluation dataset (parquet file).', required=True)
        p.add_argument('--model_weights', type=Path, help='Path to the model weights.', required=True)
        p.add_argument('--finetuning-mode', action='store_true', help='If set, perform fine-tuning instead of training from scratch.')

    def _add_tabpfn_embed_args(self):
        p = self.parser
        p.add_argument('--train_df', type=Path, help='Path to the train dataset (parquet file).', required=True)
        p.add_argument('--eval_df', type=Path, help='Path to the evaluation dataset (parquet file).', required=True)
        p.add_argument('--model_weights', type=Path, help='Path to the model weights.', required=True)
        p.add_argument('--target_column', type=str, required=False, help="Specify the name of your target column.")
        p.add_argument('--finetuning-mode', action='store_true', help='If set, perform fine-tuning instead of training from scratch.')

    def _add_onecall_args(self):
        p = self.parser
        p.set_defaults(mode='cls', batch_size=16, model_version='resnet18')
        p.add_argument('--num_classes', type=int,required=False, help='Number of classes in your dataset.')
        p.add_argument('--use-peft', action='store_true', help='Use PEFT-adapted model.')
        p.add_argument("--modality", help="Modality you work on", choices=["text", "images", "tabular", "timeseries", "video"], required=True)
        p.add_argument('--df', type=Path, required=True, help='Path to the dataframe (parquet file) to be used for training.')
        p.add_argument('--target', type=str, default='labels', help="Specify the name of your target column. Default is 'labels'.")
        p.add_argument('--raw-data', action='store_true', help='Use raw data instead of ready-to-use parquet.')
        p.add_argument('--num_epochs', type=int,default=10, help='Number of epochs. Default is 10.')
        p.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate. Default is 1e-4.')
        # tabpfn specific
        p.add_argument('--finetuning-mode', action='store_true', help='If set, perform fine-tuning instead of training from scratch for TabPFN.')
        # gandalf specific
        p.add_argument('--type', type=str, required=False, choices=['classification','regression'], help='Type: Classification or Regression for GANDALF')
        p.add_argument('--continuous_cols', nargs='+', help='List of continuous column names for GANDALF',required=False)
        p.add_argument('--categorical_cols', nargs='+', help='List of categorical column names for GANDALF',required=False)
        # timeseries specific
        p.add_argument('--time_idx_column', type=str, default='labels', help='integer typed column denoting the time index within data.')
        self._add_trainable_params_arg()
        add_training_basics_arguments(p)  # T1
        add_evaluation_arguments(p)  # B3
        add_dfanalyze_arguments(p)  # B3
        add_abstention_arguments(p)  # R2
        add_localization_arguments(p)  # C2: --task localization (CtxPL)

    def _add_trainable_params_arg(self):
        self.parser.add_argument(
            '--trainable_params', type=parse_param_count, default=None, metavar='COUNT',
            help="""Trainable-parameter budget for images/video, e.g. 250000, 100k or 1.5M (default: no limit).
Without --use-peft: the new head is always trained, then the top (output-side)
backbone layers are unfrozen while they fit in the budget; the rest stays frozen.
With --use-peft on native video models: picks the largest LoRA rank whose trainable
count fits and records it as lora_rank; --embed_size stays the head's width.
With --use-peft on other models: the same, but the rank is also the head's width,
so it is recorded as embed_size.
Overrides --freeze-backbone. The trainable/total count of every run is written
to parameter_summary.json next to the model weights.""")

    def _add_training_args(self):
        p = self.parser
        p.add_argument('--num_classes', type=int,required=False, help='Number of classes in your dataset.')
        p.add_argument('--use-peft', action='store_true', help='Use PEFT-adapted model.')
        p.add_argument('--num_epochs', type=int, help='Number of epochs.')
        p.add_argument('--learning_rate', type=float, help='Learning rate.')
        p.add_argument('--train_df', type=Path, help='PARQUET file containing train data.')
        p.add_argument('--val_df', type=Path, help='PARQUET file containing validation data.')
        self._add_trainable_params_arg()
        add_training_basics_arguments(p)  # T1

    def _add_timeseries_args(self):
        
        p = self.parser
  
        p.add_argument('--df', type=Path, help='PARQUET file containing data.')
        p.add_argument('--max_encoder_length', type=int, default=30, help='maximum history length used by the time series dataset.')
        p.add_argument('--max_prediction_length', type=int, default=1, help='maximum prediction/decoder length')
        p.add_argument('--time_varying_known_categoricals', nargs='+', type=str, default=[], help='list of categorical variables that change over time and are known in the future.')
        p.add_argument('--time_varying_unknown_categoricals', nargs='+', type=str, default=[], help='list of categorical variables that are not known in the future and change over time. Target Variables should be included here if they are categorical.')
        p.add_argument('--static_categoricals', nargs='+', type=str, default=[], help='list of categorical variables that do not change over time.')        
        p.add_argument('--time_varying_unknown_reals', nargs='+', type=str, default=[], help='list of continuous variables that are not known in the future and change over time. Target Variables should be included here if they are continuous.')
        p.add_argument('--time_varying_known_reals', nargs='+', type=str, default=[], help='list of continuous variables that change over time and are known in the future.')
        p.add_argument('--static_reals', nargs='+', type=str, default=[], help='list of continuous variables that do not change over time.')
        p.add_argument('--time_idx_column', type=str, default='labels', help='integer typed column denoting the time index within data.')
        p.add_argument('--group_ids',type=str,default=None, help='List of column names identifying a time series instance within your data. If you have only one timeseries, set this to the name of column that is constant.')
        p.add_argument('--train_df', type=Path, help='PARQUET file containing train data.')
        p.add_argument('--val_df', type=Path, help='PARQUET file containing validation data.')
        p.add_argument('--num_epochs', type=int, help='Number of epochs.')
        p.add_argument('--target_column', type=str, help='Target Column')
        p.add_argument('--eval_df', type=Path, help='PARQUET file containing testing data.')
        p.add_argument('--model_weights', required=False, type=Path, help='Path to model weights.')
        
    def _add_eval_embed_args(self):
        p = self.parser
        p.add_argument('--df', type=Path, help='PARQUET file containing data.')
        p.add_argument('--use-peft', action='store_true', help='Use PEFT-adapted model.')
        p.add_argument('--eval_df', type=Path, help='PARQUET file containing testing data.')
        p.add_argument('--num_classes', type=int,required=False, help='Number of classes in your dataset.')
        p.add_argument('--model_weights', required=False, type=Path, help='Path to model weights.')
        p.add_argument(
            '--use_case',
            type=UseCase.parse,
            choices=UseCase.choices(),
            default=None,
            help="""
            The type of training applied to the model in use.
            
            Options: pretrained, finetuned, peft

                pretrained (default): Use the pretrained model. Model weights file will be ignored.
                finetuned: Load the model using fine-tuned model weights file.
                peft: Load the model using peft-tuned model weights file.

            """
        )
        if self.mode == RunType.EMBED:
            add_dfanalyze_arguments(p, embed_run=True)  # B3

    def _add_gandalf_args(self):

        p = self.parser
        p.add_argument('--tabular_target_column', nargs='+', type=str, default='labels', help='Target column for GANDALF')
        p.add_argument('--continuous_cols', nargs='+', help='List of continuous column names for GANDALF')
        p.add_argument('--categorical_cols', nargs='+', help='List of categorical column names for GANDALF')
        p.add_argument('--gflu_stages', type=int, default=6, help='Number of GFLU stages for GANDALF')
        p.add_argument('--type', type=str, choices=['classification', 'regression'], help='Task type for GANDALF')
        p.add_argument('--num_epochs', type=int, help='Number of epochs.')
        p.add_argument('--learning_rate', type=float, help='Learning rate.')
        p.add_argument('--train_df', type=Path, help='PARQUET file containing train data.')
        p.add_argument('--val_df', type=Path, help='PARQUET file containing validation data.')
        p.add_argument('--eval_df', type=Path, help='PARQUET file containing testing data.')
        p.add_argument('--model_weights', type=Path, help='Path to model weights.')
        p.add_argument('--df', type=Path, help='PARQUET file containing data.')

    def _add_coordinate_regression_args(self):
        p = self.parser
        p.add_argument('--df', type=Path, help='PARQUET file containing data.')
        p.add_argument('--learning_rate', type=float, help='Learning rate.')
        p.add_argument('--num_epochs', type=int, help='Number of epochs.')
        p.add_argument('--heatmap_size', type=int, default=56, help='Size of the heatmap output for coordinate regression.')


    def _parse_model_str(self, mode: RunType) -> str:
        if mode == RunType.TRAIN or mode == RunType.EVAL:
            prefix_str = "PEFT" if self.use_peft else "FINETUNED"
        elif mode == RunType.GANDALF:
            prefix_str = "GANDALF"
            self.model_version=None
            return f"{prefix_str}"
        elif mode == RunType.TIMESERIES:
            prefix_str = "TIMESERIES"
            self.model_version=None
            return f"{prefix_str}"
        elif mode == RunType.ONECALL:
            prefix_str = "PEFT" if self.use_peft else "FINETUNED"
        elif mode == RunType.TabPFNTRAIN or mode == RunType.TabPFNEVAL or mode == RunType.TabPFNEMBD:
            prefix_str = "TABPFN"
            self.model_version=None
        elif mode == RunType.COORDINATE_REGRESSION:
            prefix_str = "COORDINATE_REGRESSION"
        else:
            prefix_str = self.use_case.value.upper()

        return f"{prefix_str}-{self.model_version}"
        


if __name__ == "__main__":
    # Tests
    args = DeepTuneVisionOptions(RunType.TRAIN)
    # args = DeepTuneOptions(RunType.EVAL)
    # args = DeepTuneOptions(RunType.EMBED)

    for name, arg in args.to_dict().items():
        print(f"{name}    {arg}")
    args.save_args(Path(__file__).parent / "cli_testing")

    # print(args.input_dir)
    # print(args.batch_size)
    # print(args.num_epochs)


def record_effective_head(args, added_layers, embed_size) -> None:
    """Record the head the model was built with as ``args.effective_added_layers`` / ``args.effective_embed_size``
    (None for a head without the embedding layer), so cli_arguments.json describes the saved weights. The flags
    themselves stay as given (null when left out; infer.py applies the same defaults); read both with
    :func:`handlers.head_record.recorded_head`. Works on any arguments object (the train scripts are also called with
    plain namespaces)."""
    if added_layers is None:
        return
    args.effective_added_layers = int(added_layers)
    args.effective_embed_size = int(embed_size) if int(added_layers) == 2 and embed_size is not None else None
