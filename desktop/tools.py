"""The GUI side of the other entry points (G1): select_model.py, ensemble.py, extract_features.py and
train_feature_head.py, plus readers for what runs leave on disk (selection leaderboard, validation report, abstention,
ensemble and probe results). G2 adds the Evaluate & Benchmarks page: the video evaluators (run as modules) and the
benchmark scripts in scripts/ (source checkout only).

Pure Python (json, csv via pandas, pathlib): no torch and no Dear PyGui, so tests drive it directly. The widgets are
in desktop/tool_pages.py; the processes start through desktop/runner.start_tool_run.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from desktop import cli_options as co


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Tool:
    name: str
    script: str  # relative to the repository root
    specs: tuple
    title: str
    module: str = ''  # run as `python -m module` (the evaluators set up no import path of their own)
    checkout_only: bool = False  # scripts/ benchmarks: not part of the packaged app
    out_key: str = 'out'  # the setting that names the output folder ('checkpoint': the folder of that file)
    results: tuple = ()  # files the results view reads from the output folder (G1 tools have readers of their own)


TOOLS = {tool.name: tool for tool in (
    Tool('select_model', 'select_model.py', co.SELECT_OPTIONS, 'Model selection'),
    Tool('ensemble', 'ensemble.py', co.ENSEMBLE_OPTIONS, 'Ensemble'),
    Tool('extract_features', 'extract_features.py', co.EXTRACT_OPTIONS, 'Feature extraction'),
    Tool('train_feature_head', 'train_feature_head.py', co.PROBE_OPTIONS, 'Feature probe'),
    Tool('analyse_embeddings', 'analyse_embeddings.py', co.EMBEDDING_ANALYSIS_OPTIONS, 'Embedding analysis'),
    Tool('localization_report', 'evaluators/video/localization_report.py', co.LOCALIZATION_OPTIONS, 'Localisation report',
         module='evaluators.video.localization_report', results=('localization_report.json', 'per_class_ap.csv')),
    Tool('eval_report', 'evaluators/video/report.py', co.EVAL_REPORT_OPTIONS, 'Evaluation report',
         module='evaluators.video.report', out_key='eval_dir',
         results=('evaluation_report.json', 'metric_intervals.csv', 'per_class_metrics.csv')),
    Tool('abstention_fit', 'evaluators/video/abstention_fit.py', co.ABSTENTION_FIT_OPTIONS, 'Abstention fit',
         module='evaluators.video.abstention_fit', out_key='checkpoint', results=('abstention.json',)),
    Tool('run_motion_benchmark', 'scripts/run_motion_benchmark.py', co.MOTION_BENCHMARK_OPTIONS, 'Motion benchmark',
         checkout_only=True, results=('results.csv', 'results.md')),
    Tool('timeline_untrimmed', 'scripts/timeline_untrimmed.py', co.TIMELINE_EXPERIMENT_OPTIONS, 'Timeline experiment',
         checkout_only=True, results=('report.md', 'report.json')),
    Tool('benchmark_mot17_botsort', 'scripts/benchmark_mot17_botsort.py', co.MOT17_BOTSORT_OPTIONS,
         'MOT17 tracking benchmark (public detections)', checkout_only=True, results=('report.json',)),
    Tool('benchmark_mot17_e2e', 'scripts/benchmark_mot17_e2e.py', co.MOT17_E2E_OPTIONS, 'MOT17 end-to-end benchmark',
         checkout_only=True, results=('report.json',)),
    Tool('train_cat_detector', 'scripts/train_cat_detector.py', co.CAT_DETECTOR_OPTIONS, 'Cat detector training',
         checkout_only=True, results=('report.json',)),
    Tool('study_grouper_leakage', 'scripts/study_grouper_leakage.py', co.GROUPER_STUDY_OPTIONS, 'Grouper leakage study',
         checkout_only=True, results=('result.json', 'runs.csv')),
    Tool('export_events', 'export_events.py', co.EXPORT_EVENTS_OPTIONS, 'Export events', module='export_events',
         results=('summary_by_label.csv', 'events.csv', 'export.json')),
    # F1, the Search Videos page: one script, three buttons (each sends the library settings and its own card's).
    Tool('search_build', 'search_videos.py', co.SEARCH_LIBRARY_OPTIONS + co.SEARCH_BUILD_OPTIONS, 'Build the search index',
         module='search_videos', out_key='index'),
    Tool('search_query', 'search_videos.py', co.SEARCH_LIBRARY_OPTIONS + co.SEARCH_QUERY_OPTIONS, 'Search videos',
         module='search_videos'),
    Tool('search_labels', 'search_videos.py', co.SEARCH_LIBRARY_OPTIONS + co.SEARCH_LABEL_OPTIONS, 'Label videos (zero-shot)',
         module='search_videos'),
)}
SEARCH_TOOLS = ('search_build', 'search_query', 'search_labels')


@dataclass
class ToolConfig:
    tool: str
    values: dict = field(default_factory=dict)

    @property
    def spec(self) -> Tool:
        return TOOLS[self.tool]

    def get(self, key):
        return self.values.get(key, co.by_key(self.spec.specs)[key].empty)


def build_tool_argv(cfg: ToolConfig) -> list[str]:
    """The entry point's arguments: every value that differs from the CLI default, required ones always."""
    return co.options_argv(cfg.spec.specs, cfg.values)


RUN_RECORD = 'desktop-run.json'
FOLDERS_OF_OTHER_RUNS = ('checkpoint', 'eval_dir')  # out keys that point into a run another command made


def run_record_name(cfg: ToolConfig) -> str:
    """The file the GUI writes its run record to. A tool that writes into another run's folder (an abstention fit
    beside a checkpoint, a report into an evaluation folder) gets its own name, so that run's desktop-run.json (its
    status on the Results page) is never replaced."""
    return f'desktop-run-{cfg.tool}.json' if cfg.spec.out_key in FOLDERS_OF_OTHER_RUNS else RUN_RECORD


def run_record_path(cfg: ToolConfig, out: Optional[Path]) -> Optional[Path]:
    """Where the worker writes the run record: the output folder (its desktop-run.json), or the record file itself
    when the tool writes into another run's folder."""
    if out is None:
        return None
    name = run_record_name(cfg)
    return out if name == RUN_RECORD else out / name


def output_folder(cfg: ToolConfig, leading=()) -> Optional[Path]:
    """Where the tool writes (and the results view reads). Relative paths are under the repository root, where every
    tool runs. None when nothing is written: no folder chosen, or a leading word (report.py compare) that only prints."""
    key = cfg.spec.out_key
    value = cfg.get(key)
    if not value or leading:
        return None
    path = Path(value).expanduser()
    path = path if path.is_absolute() else ROOT / path
    return path.parent if key == 'checkpoint' else path


def validate_tool(cfg: ToolConfig, leading=()) -> list[str]:
    values, issues = co.coerce_values(cfg.spec.specs, cfg.values)
    if issues:
        return issues
    for opt in cfg.spec.specs:
        if opt.required and not values.get(opt.key):
            issues.append(f'{opt.label} is required.')
    cfg = ToolConfig(cfg.tool, values)
    if cfg.tool == 'eval_report':
        return issues + _eval_report_issues(cfg, comparing=list(leading or []) == ['compare'])
    check = {'select_model': _select_issues, 'ensemble': _ensemble_issues, 'extract_features': _extract_issues,
             'train_feature_head': _probe_issues, 'analyse_embeddings': _embedding_issues,
             'localization_report': _localization_issues, 'abstention_fit': _abstention_fit_issues,
             'benchmark_mot17_botsort': _mot17_issues, 'benchmark_mot17_e2e': _mot17_issues,
             'timeline_untrimmed': _timeline_experiment_issues, 'run_motion_benchmark': _motion_issues,
             'train_cat_detector': _cat_detector_issues, 'study_grouper_leakage': _grouper_study_issues,
             'search_build': _search_build_issues, 'search_query': _search_query_issues,
             'search_labels': _search_labels_issues, 'export_events': _export_events_issues}[cfg.tool]
    return issues + check(cfg)


def _embedding_issues(cfg: ToolConfig) -> list[str]:
    """analyse_embeddings.py's own argument checks (analysis/unsupervised.main), before anything runs."""
    issues = _exists('Embedding table', cfg.get('embeddings'))
    path = cfg.get('embeddings')
    if path and Path(path).suffix.lower() not in ('.parquet', '.csv'):
        issues.append('The embedding table must be a .parquet or .csv file.')
    if not 2 <= cfg.get('k_min') <= cfg.get('k_max'):
        issues.append('Cluster range: need 2 <= fewest <= most.')
    if not 0 < cfg.get('target_fpr') < 1:
        issues.append('The false alarm rate must be between 0 and 1.')
    for key in ('ae_epochs', 'ae_bottleneck', 'ae_hidden', 'n_init'):
        if cfg.get(key) < 1:
            issues.append(f'{co.by_key(co.EMBEDDING_ANALYSIS_OPTIONS)[key].label} must be at least 1.')
    if cfg.get('pca_components') is not None and cfg.get('pca_components') < 1:
        issues.append('PCA components must be at least 1, or blank.')
    if cfg.get('outlier_label') and not cfg.get('label_column'):
        issues.append('Known outlier labels need a label column.')
    return issues


def embedding_analysis_sections(out_dir: Path) -> list[Section]:
    """What analyse_embeddings.py wrote: PCA, clusters (with agreement to the labels), unusual clips."""
    out_dir, warnings, sections = Path(out_dir), [], []
    summary = read_json(out_dir / 'summary.json', warnings) if (out_dir / 'summary.json').exists() else None
    if summary:
        def overview():
            km, agg, pca, anomaly = (_dict(summary.get(k)) for k in ('kmeans', 'agglomerative', 'pca', 'anomaly'))
            rows = [('clips', str(summary.get('rows'))), ('dimensions', str(summary.get('dimensions'))),
                    ('PCA: variance in the first two components', number(pca.get('first_two'))),
                    ('PCA: components for 90% of the variance', str(pca.get('components_for_90pct'))),
                    ('K-Means: suggested k (silhouette)', str(km.get('suggested_k_silhouette'))),
                    ('K-Means: elbow k', str(km.get('elbow_k')))]
            for name, block in (('K-Means', km), (f"Hierarchical ({agg.get('linkage')})", agg)):
                agreement = _dict(block.get('agreement'))
                if agreement:
                    rows.append((f'{name}: agreement with labels (ARI / NMI)',
                                 f"{number(agreement.get('ari'))} / {number(agreement.get('nmi'))}"))
            if 'lda' in summary:
                rows.append(('LDA: training accuracy', number(_dict(summary['lda']).get('training_accuracy'))))
            rows += [('Unusual clips flagged', f"{anomaly.get('flagged')} (threshold {number(anomaly.get('threshold'))}, "
                                               f"target false alarm rate {number(anomaly.get('target_fpr'))})")]
            for key, label in (('test_false_positive_rate', 'Observed false alarm rate (test rows)'),
                               ('detection_rate', 'Known outliers detected'), ('auc', 'Anomaly AUC (known outliers)')):
                if key in anomaly:
                    rows.append((label, number(anomaly[key])))
            notes = ['Plots: ' + ', '.join(summary['plots'])] if summary.get('plots') else []
            return Section('Embedding analysis', rows, notes, path=out_dir / 'summary.json')
        _guarded('summary.json', out_dir / 'summary.json', overview, sections)
    clusters = out_dir / 'clusters.csv'
    if clusters.exists():
        def table():
            frame = pd.read_csv(clusters)
            if 'anomaly_score' in frame.columns:
                frame = frame.sort_values('anomaly_score', ascending=False)
            return Section('Clips, most unusual first', table=frame.head(200), path=clusters)
        _guarded('clusters.csv', clusters, table, sections)
    if warnings:
        sections.append(Section('Could not read', notes=warnings))
    return sections


def _exists(label: str, path) -> list[str]:
    return [] if not path or Path(path).expanduser().exists() else [f'{label} not found: {path}']


# select_model.py refuses a strategy's own flags under another strategy (select_model.STRATEGY_FLAGS, kept equal by a
# test), and --include under any strategy but smart (select_model.options_from_args, with its own message).
SELECT_STRATEGY_FLAGS = {('smart',): ('screen', 'screen_views', 'screen_epochs', 'top_families', 'top_backbones', 'tune_epochs',
                                      'recheck_models', 'recheck_full_product', 'final_top'),
                         ('random', 'bayes'): ('n_trials',), ('bayes',): ('bayes_startup',)}


def _select_issues(cfg: ToolConfig) -> list[str]:
    issues = _exists('Dataset', cfg.get('df')) + _exists('Grid file', cfg.get('grid'))
    if cfg.get('k') < 2:
        issues.append('Folds (k) must be at least 2.')
    if not 0 < cfg.get('test_fraction') <= 0.5:
        issues.append('The sealed test share must be in (0, 0.5].')
    if set(cfg.get('augmentations')) & {'aug_flip', 'aug_mix_flip'} and not cfg.get('allow_flip'):
        issues.append('Flip augmentations turn left motion into right motion: tick "My labels do not depend on direction" '
                      'only if that is true.')
    if not cfg.get('backbones') and not cfg.get('grid'):
        issues.append('Name at least one backbone, or choose a grid file.')
    strategy = cfg.get('search')
    for owners, keys in SELECT_STRATEGY_FLAGS.items():
        given = [co.by_key(co.SELECT_OPTIONS)[key].label for key in keys if cfg.values.get(key) not in (None, [], ())]
        if given and strategy not in owners:
            issues.append(f'{", ".join(given)}: only for the {" or ".join(owners)} strategy; clear them or change the strategy.')
    if cfg.values.get('include') and strategy != 'smart':
        issues.append("Keep past the cuts (--include) keeps values past the smart search's screening cuts; the other strategies "
                      'have no cuts. Use Fix or Exclude.')
    metric = cfg.get('metric')
    if metric is not None and metric not in (co.SELECTION_METRICS[:5] if cfg.get('mode') == 'cls' else co.SELECTION_METRICS[5:]):
        issues.append(f'The metric {metric} does not fit the task {cfg.get("mode")}.')
    for key in ('learning_rates',):
        for word in cfg.get(key):
            try:
                float(word)
            except ValueError:
                issues.append(f'Learning rates must be numbers, not {word!r}.')
    gpu = str(cfg.get('gpu_memory_gb')).strip().lower()
    if gpu not in ('auto', 'none'):
        try:
            float(gpu)
        except ValueError:
            issues.append('GPU memory must be auto, none or a number of GB.')
    return issues


def _ensemble_issues(cfg: ToolConfig) -> list[str]:
    runs, predictions = cfg.get('runs'), cfg.get('predictions')
    if bool(runs) == bool(predictions):
        return ['Give either trained runs or predictions files, not both.' if runs else 'Give trained runs or predictions files.']
    issues = []
    members = runs or predictions
    if len(members) < 2:
        issues.append('An ensemble needs at least two members, one per line.')
    for member in members:
        issues += _exists('Member', member)
    if runs and not cfg.get('data'):
        issues.append('Trained runs need data to predict on.')
    issues += _exists('Data', cfg.get('data')) + _exists('Label mapping', cfg.get('label_mapping'))
    if cfg.get('batch_size') < 1:
        issues.append('Batch size must be at least 1.')
    return issues


def _extract_issues(cfg: ToolConfig) -> list[str]:
    issues = _exists('Videos', cfg.get('data'))
    if not cfg.get('streams'):
        issues.append('Choose at least one stream.')
    for key in ('snippet_frames', 'batch_size'):
        if cfg.get(key) < 1:
            issues.append(f'{co.by_key(co.EXTRACT_OPTIONS)[key].label} must be at least 1.')
    if cfg.get('motion_gain') <= 0:
        issues.append('Motion gain must be positive.')
    return issues


def _probe_issues(cfg: ToolConfig) -> list[str]:
    issues = (_exists('Feature folder', cfg.get('features')) + _exists('Training rows', cfg.get('train_df'))
              + _exists('Validation rows', cfg.get('val_df')) + _exists('Test rows', cfg.get('test_df')))
    if cfg.get('mode') == 'cls' and cfg.get('num_classes') < 2:
        issues.append('Number of classes must be at least 2 for classification.')
    if not 1 <= cfg.get('probe_depth') <= 4:
        issues.append('Probe depth must be 1 to 4.')
    return issues


# ---------------------------------------------------------------------------------------------------------------------
# Reading results back (best effort: a missing or broken file becomes a warning, never an exception)
# ---------------------------------------------------------------------------------------------------------------------
def _guarded(title: str, path: Path, build, sections: list) -> None:
    """Run one reader block; a file with unexpected content becomes a "could not read" section, never an exception."""
    try:
        built = build()
    except (TypeError, ValueError, KeyError, AttributeError, IndexError, OSError) as exc:
        sections.append(Section(f'Could not read {title}', notes=[f'{Path(path).name}: {type(exc).__name__}: {exc}'], path=path))
        return
    if built is not None:
        sections.extend(built if isinstance(built, list) else [built])


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value) -> list:
    return value if isinstance(value, list) else []


def read_json(path: Path, warnings: Optional[list] = None) -> Optional[dict]:
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        if warnings is not None:
            warnings.append(f'{Path(path).name}: {exc}')
        return None
    return value if isinstance(value, dict) else None


def _latest(root: Path, pattern: str) -> Optional[Path]:
    found = sorted(Path(root).glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return found[0] if found else None


def number(value) -> str:
    if isinstance(value, bool) or value is None:
        return 'Unavailable' if value is None else str(value)
    if isinstance(value, (int, float)):
        return f'{value:.4g}' if math.isfinite(value) else 'Unavailable'
    return str(value)


def interval_text(interval) -> str:
    if not isinstance(interval, dict) or interval.get('low') is None:
        return ''
    level = interval.get('level')
    level_text = f'{level:.0%} ' if isinstance(level, (int, float)) else ''
    return f"{level_text}[{number(interval['low'])}, {number(interval['high'])}]"


@dataclass
class Section:
    """One block of a results view: a title, (label, value) rows, notes and an optional table."""
    title: str
    rows: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    table: Optional[pd.DataFrame] = None
    path: Optional[Path] = None


def _metric_rows(metrics, intervals=None) -> list:
    rows, intervals = [], _dict(intervals)
    for name, value in _dict(metrics).items():
        if isinstance(value, (dict, list)):
            continue
        rows.append((name, number(value) + (f'  {interval_text(intervals.get(name))}' if intervals else '')))
    return rows


def run_reports(run_dir: Path) -> list[Section]:
    """What a deeptune.py run wrote beyond full_metrics.json: the evaluation report with intervals, the k-fold or bootstrap
    validation summary, the abstention report, and the df-analyze export."""
    run_dir = Path(run_dir)
    sections, warnings = [], []
    report_path = _latest(run_dir, 'eval*/evaluation_report.json')
    if report_path is not None and (report := read_json(report_path, warnings)) is not None:
        def test_report():
            section = Section(f"Test report ({report.get('n', '?')} clips, {report.get('split', 'test')})",
                              _metric_rows(report.get('metrics'), report.get('intervals')), path=report_path)
            section.notes += [str(w) for w in _list(report.get('warnings'))]
            return section
        _guarded('the test report', report_path, test_report, sections)
    for summary_path in sorted(run_dir.glob('validation_*/cv_summary.json')):
        summary = read_json(summary_path, warnings)
        if summary is None:
            continue

        def validation(summary=summary, summary_path=summary_path):
            scheme = summary.get('scheme', summary_path.parent.name)
            rows = [('rows used', number(summary.get('n_rows'))), ('grouped', str(summary.get('grouped')))]
            if summary.get('k'):
                rows.append(('folds', number(summary['k'])))
            oof = _dict(summary.get('out_of_fold'))
            rows += [(f'out-of-fold {name}', value) for name, value in _metric_rows(oof.get('metrics'), oof.get('intervals'))]
            for name, stats in _dict(summary.get('across_folds')).items():
                if isinstance(stats, dict) and stats.get('mean') is not None:
                    rows.append((f'{name} across folds', f"mean {number(stats.get('mean'))}, sd {number(stats.get('std'))}"))
            b632 = _dict(summary.get('bootstrap632'))
            for name, value in _dict(b632.get('estimates') or b632.get('metrics')).items():
                if not isinstance(value, (dict, list)):
                    rows.append((f'.632+ {name}', number(value)))
            return Section(f'Validation: {scheme}', rows, [str(c) for c in _list(summary.get('caveats'))], path=summary_path)
        _guarded('the validation summary', summary_path, validation, sections)
    abstention_path = _latest(run_dir, 'eval*/abstention_report.json')
    if abstention_path is not None and (report := read_json(abstention_path, warnings)) is not None:
        def abstention():
            chosen = _dict(report.get('at_fitted_threshold'))
            rows = [('target error', number(report.get('target_error'))), ('guarantee', str(report.get('guarantee_kind'))),
                    ('status', str(report.get('status'))), ('guarantee holds', str(report.get('guarantee_holds'))),
                    ('coverage (answered share)', number(chosen.get('coverage'))),
                    ('error among answered clips', number(chosen.get('error')) + f"  {interval_text(chosen.get('error_interval'))}"),
                    ('"not sure" clips', number(chosen.get('not_sure_clips')))]
            notes = [str(report['headline'])] if report.get('headline') else []
            return Section('Not sure (abstention) on the test split', rows,
                           notes + [str(w) for w in _list(report.get('warnings'))], path=abstention_path)
        _guarded('the abstention report', abstention_path, abstention, sections)
    export_path = _latest(run_dir, 'dfanalyze_export*/dfanalyze_export.json')
    if export_path is not None and (export := read_json(export_path, warnings)) is not None:
        def dfanalyze():
            rows = [(key, str(value)) for key, value in export.items() if isinstance(value, (str, int, float)) and key != 'command']
            notes = [f"Command: {export['command']}"] if isinstance(export.get('command'), str) else []
            return Section('df-analyze export', rows[:12], notes, path=export_path)
        _guarded('the df-analyze export', export_path, dfanalyze, sections)
    if warnings:
        sections.append(Section('Could not read', notes=warnings))
    return sections


def inference_reports(out_dir: Path) -> list[Section]:
    """The abstention summary of an infer.py run, and the ensemble record when it was an ensemble."""
    out_dir, sections, warnings = Path(out_dir), [], []
    overrides = read_json(out_dir / 'overrides.json', warnings) if (out_dir / 'overrides.json').exists() else None
    if overrides:
        def overrides_section():
            rows = [(f'test-time: {k}', str(v)) for k, v in _dict(overrides.get('test_time_overrides')).items()]
            rows += [(f'model: {k}', str(v)) for k, v in _dict(overrides.get('model_overrides')).items()]
            notes = [str(overrides['warning'])] if overrides.get('warning') else []
            return Section('Overrides of the recorded settings', rows, notes, path=out_dir / 'overrides.json')
        _guarded('overrides.json', out_dir / 'overrides.json', overrides_section, sections)
    summary = read_json(out_dir / 'abstention_summary.json', warnings) if (out_dir / 'abstention_summary.json').exists() else None
    if summary:
        _guarded('the abstention summary', out_dir / 'abstention_summary.json', lambda: Section(
            'Not sure (abstention)', [(key, number(value) if isinstance(value, (int, float)) else str(value))
                                      for key, value in summary.items() if not isinstance(value, (dict, list))],
            path=out_dir / 'abstention_summary.json'), sections)
    sections += ensemble_sections(out_dir, warnings)
    record = read_json(out_dir / 'timeline_run.json', warnings) if (out_dir / 'timeline_run.json').exists() else None
    if record:
        def timeline_section():
            settings = _dict(record.get('settings'))
            rows = [(key, str(settings[key])) for key in ('window_sec', 'stride_sec', 'smooth_windows', 'min_segment_sec',
                                                         'background', 'min_confidence', 'skip_static') if key in settings]
            rows += [('windows scored', f"{record.get('scored_windows')} of {record.get('total_windows')}"),
                     ('seconds', number(record.get('seconds')))]
            table = pd.DataFrame([{k: v.get(k) for k in ('video_id', 'duration_sec', 'windows', 'scored_windows', 'segments', 'seconds')}
                                  for v in record.get('videos', []) if isinstance(v, dict)])
            return Section('Timeline', rows, ['Per-video timeline.csv and segments.json are in the timeline folder; the '
                                              'segments of all videos are listed below and in segments.csv.'],
                           table=table if not table.empty else None, path=out_dir / 'timeline')
        _guarded('timeline_run.json', out_dir / 'timeline_run.json', timeline_section, sections)
    if warnings:
        sections.append(Section('Could not read', notes=warnings))
    return sections


def ensemble_sections(out_dir: Path, warnings: Optional[list] = None) -> list[Section]:
    out_dir, warnings = Path(out_dir), warnings if warnings is not None else []
    sections = []
    record_path = out_dir / 'ensemble.json'
    if record_path.exists() and (record := read_json(record_path, warnings)) is not None:
        def ensemble():
            rows = [(key, str(value)) for key, value in record.items() if isinstance(value, (str, int, float, bool))]
            if isinstance(record.get('members'), list):
                rows.append(('members', str(len(record['members']))))
            return Section('Ensemble', rows, [str(n) for n in _list(record.get('notes'))], path=record_path)
        _guarded('ensemble.json', record_path, ensemble, sections)
    metrics_path = out_dir / 'inference_metrics.json'
    if metrics_path.exists() and (metrics := read_json(metrics_path, warnings)) is not None:
        _guarded('the metrics', metrics_path, lambda: Section('Metrics on the labelled data', _metric_rows(metrics), path=metrics_path),
                 sections)
    predictions = out_dir / 'predictions.csv'
    if predictions.exists():
        try:
            sections.append(Section('Predictions (first 50 rows)', table=pd.read_csv(predictions, nrows=50), path=predictions))
        except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            warnings.append(f'predictions.csv: {exc}')
    return sections


HONEST_NOTE = ('No stage of the search read the sealed test set; it scored the final winner once. The cross-validation scores '
               'below picked the winner, so they flatter it.')


def sealed_test_section(selection: dict, path: Path) -> Section:
    """The sealed-test block, worded from what selection.json records: the honest number only when this sealed set has
    scored exactly one winner and that score exists."""
    test = _dict(selection.get('test'))
    metrics = _dict(test.get('metrics'))
    uses = selection.get('sealed_test_uses')
    final = _dict(selection.get('final'))
    rows = _metric_rows(metrics, test.get('intervals'))
    if not metrics:
        reason = final.get('reason') or selection.get('reason') or 'the search has not finished.'
        notes = [f'Not scored: {reason}']
        if isinstance(uses, int) and uses >= 1:
            notes.append(f'This sealed test set has already scored {uses} winner(s) of this folder.')
        return Section('Sealed test score: not scored', rows, notes, path=path)
    if uses == 1:
        return Section('Sealed test score (the honest number)', rows + [('times this sealed test set has scored a winner', '1')],
                       [HONEST_NOTE], path=path)
    if isinstance(uses, int) and uses > 1:
        return Section(f'Sealed test score (sealed set reused {uses} times: not an unbiased estimate)',
                       rows + [('times this sealed test set has scored a winner', str(uses))],
                       [f'This sealed test set was reused: it has scored {uses} different winners of this folder '
                        '(--rescore_sealed_test). A test set read more than once is no longer an unbiased estimate of how the '
                        'model does on new data.'], path=path)
    return Section('Sealed test score (use count not recorded)', rows,
                   ['selection.json does not say how many winners this sealed test set has scored, so this page cannot tell '
                    'whether the number is untouched.'], path=path)


def selection_sections(out_dir: Path) -> list[Section]:
    """select_model.py's results: the sealed-test score (the honest number when the sealed set was used once), the winner
    and the leaderboard."""
    out_dir, sections, warnings = Path(out_dir), [], []
    selection_path = out_dir / 'selection.json'
    selection = read_json(selection_path, warnings) if selection_path.exists() else None
    if selection is not None:
        _guarded('the sealed test score', selection_path, lambda: sealed_test_section(selection, selection_path), sections)

        def winner_section():
            winner = _dict(selection.get('winner'))
            rows = [('winner', str(winner.get('label', 'none')))]
            rows += [(key, number(value)) for key, value in winner.items() if key.startswith('cv_') and not isinstance(value, (dict, list))]
            if isinstance(selection.get('runner_up'), dict):
                rows.append(('runner-up', str(selection['runner_up'].get('label'))))
            notes = [str(selection.get('reason', ''))] + [str(n) for n in _list(selection.get('notes'))]
            return Section('Selection', rows, notes, path=selection_path)
        _guarded('the selection', selection_path, winner_section, sections)
    leaderboard = out_dir / 'leaderboard.csv'
    if leaderboard.exists():
        try:
            sections.append(Section('Leaderboard (cross-validation on the development rows)', table=pd.read_csv(leaderboard),
                                    path=leaderboard))
        except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            warnings.append(f'leaderboard.csv: {exc}')
    if (out_dir / 'ledger.jsonl').exists() and selection is None:
        sections.append(Section('Search in progress or stopped', notes=[
            'This folder has a ledger of finished trainings. Start the search again with the same folder to resume; '
            '"Resume with a changed grid" and "Retry failed candidates" are under Limits, resume and checks.']))
    if warnings:
        sections.append(Section('Could not read', notes=warnings))
    return sections


def is_resumable(out_dir) -> bool:
    return bool(out_dir) and (Path(out_dir).expanduser() / 'ledger.jsonl').exists()


def probe_sections(out_dir: Path) -> list[Section]:
    out_dir, sections, warnings = Path(out_dir), [], []
    metrics_path = out_dir / 'metrics.json'
    if metrics_path.exists() and (metrics := read_json(metrics_path, warnings)) is not None:
        _guarded('the probe metrics', metrics_path, lambda: Section('Probe test metrics', _metric_rows(metrics), path=metrics_path),
                 sections)
    audit_path = out_dir / 'split_audit.json'
    if audit_path.exists() and (audit := read_json(audit_path, warnings)) is not None:
        _guarded('the split audit', audit_path, lambda: Section(
            'Split audit', [(k, str(v)) for k, v in audit.items() if not isinstance(v, (dict, list))], path=audit_path), sections)
    predictions = out_dir / 'predictions.csv'
    if predictions.exists():
        try:
            sections.append(Section('Predictions (first 50 rows)', table=pd.read_csv(predictions, nrows=50), path=predictions))
        except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            warnings.append(f'predictions.csv: {exc}')
    if warnings:
        sections.append(Section('Could not read', notes=warnings))
    return sections


def feature_sections(out_dir: Path) -> list[Section]:
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        return []
    files = [p for p in out_dir.rglob('*') if p.is_file()]
    rows = [('files', str(len(files)))]
    record = out_dir / 'cli_arguments.json'
    notes = []
    if record.exists() and (args := read_json(record, notes)) is not None:
        rows += [(key, str(args.get(key))) for key in ('model_version', 'streams', 'snippet_frames', 'cache_tokens') if key in args]
    return [Section('Feature folder', rows, notes, path=out_dir)]


# --- G2: the Evaluate & Benchmarks page ------------------------------------------------------------------------------
EVALUATE_TOOLS = ('export_events', 'localization_report', 'eval_report', 'abstention_fit', 'run_motion_benchmark', 'timeline_untrimmed',
                  'benchmark_mot17_botsort', 'benchmark_mot17_e2e', 'train_cat_detector', 'study_grouper_leakage')
NOT_FIT_NAMES = ('validation', 'test', 'train')  # abstention_fit.py refuses these as the calibration rows' name


def _at_least(cfg: ToolConfig, keys, low=1) -> list[str]:
    by = co.by_key(cfg.spec.specs)
    return [f'{by[key].label} must be at least {low}.' for key in keys
            if cfg.get(key) is not None and cfg.get(key) < low]


def _positive(cfg: ToolConfig, keys) -> list[str]:
    by = co.by_key(cfg.spec.specs)
    return [f'{by[key].label} must be above 0.' for key in keys if cfg.get(key) is not None and not cfg.get(key) > 0]


def _localization_issues(cfg: ToolConfig) -> list[str]:
    issues = _exists('Ground-truth segments', cfg.get('ground_truth')) + _exists('Predicted segments', cfg.get('predictions'))
    if not 0 < cfg.get('boundary_tiou') <= 1:
        issues.append('The boundary-error tIoU must be above 0 and at most 1.')
    return issues


def _export_events_issues(cfg: ToolConfig) -> list[str]:
    """export_events.py's checks (analysis/event_export is torch-free)."""
    from analysis.event_export import detect_source
    issues, source = [], cfg.get('source')
    if source:
        try:
            if detect_source(Path(source).expanduser()) == 'labels' and cfg.get('min_score') is not None:
                issues.append('A label project has no scores: leave Minimum score blank.')
        except ValueError:
            issues.append('Events from: choose a timeline run folder, a search results folder or a label project '
                          '(.json).')
    for key, label in (('min_duration_sec', 'Minimum length'), ('pad_sec', 'Padding')):
        if cfg.get(key) < 0:
            issues.append(f'{label} cannot be negative.')
    if cfg.get('max_clips') < 1:
        issues.append('At most this many clips must be at least 1.')
    if cfg.get('max_side') < 0 or 0 < cfg.get('max_side') < 16:
        issues.append('Shrink clips to: 0 (keep) or at least 16 px.')
    if set(cfg.get('labels') or ()) & set(cfg.get('skip_labels') or ()):
        issues.append('A label cannot be both kept and left out.')
    from analysis.event_export import used_outputs
    out = cfg.get('out')
    used = used_outputs(Path(out).expanduser()) if out else []
    if used and not cfg.get('overwrite'):
        issues.append(f'The output folder already holds an export ({", ".join(used)}): choose another folder or tick '
                      '"Replace an earlier export there".')
    return issues


def _abstention_fit_issues(cfg: ToolConfig) -> list[str]:
    issues = _exists('Run weights', cfg.get('checkpoint')) + _exists('Calibration rows', cfg.get('calib_df'))
    checkpoint = cfg.get('checkpoint')
    if checkpoint and Path(checkpoint).expanduser().is_file() and not (Path(checkpoint).expanduser().parent / 'cli_arguments.json').is_file():
        issues.append("cli_arguments.json is not beside the weights: choose a DeepTune run's model_weights.pth.")
    target = cfg.get('target_error')
    if target is not None and not 0 < target < 1:
        issues.append('The target error must be between 0 and 1.')
    if not 0 < cfg.get('abstain_delta') < 1:
        issues.append('The failure chance must be between 0 and 1.')
    if (cfg.get('split_name') or '').strip().lower() in NOT_FIT_NAMES:
        issues.append("The rows' name may not be validation, test or train: the rule must be fitted on rows of their own.")
    for path in cfg.get('other_df'):
        issues += _exists('Overlap file', path)
    return issues + _at_least(cfg, ('batch_size',))


def _eval_report_issues(cfg: ToolConfig, comparing: bool) -> list[str]:
    def predictions(label, folder):
        if not folder:
            return [f'Choose the {label} (a folder with predictions.csv).']
        return [] if (Path(folder).expanduser() / 'predictions.csv').is_file() else [f'No predictions.csv in the {label}: {folder}']
    if comparing:
        issues = predictions('first evaluation folder', cfg.get('a')) + predictions('second evaluation folder', cfg.get('b'))
    else:
        issues = predictions('evaluation folder', cfg.get('eval_dir'))
        if cfg.get('fit_dir') and not cfg.get('fit_split'):
            issues.append('The temperature-fit folder needs the name of its rows (e.g. validation).')
    if (cfg.get('fit_split') or '').strip().lower() == 'test':
        issues.append('The temperature may not be fitted on test rows.')
    for key in ('test_df', 'fit_dir', 'mapping', 'train_df'):
        issues += _exists(co.by_key(co.EVAL_REPORT_OPTIONS)[key].label, cfg.get(key))
    return issues + _at_least(cfg, ('n_boot',))


def _mot17_issues(cfg: ToolConfig) -> list[str]:
    issues = _exists('MOT17 folder', cfg.get('data')) + _exists('TrackEval folder', cfg.get('trackeval'))
    for key in ('variants', 'detectors', 'trackers'):
        if key in co.by_key(cfg.spec.specs) and not cfg.get(key):
            issues.append(f'Pick at least one: {co.by_key(cfg.spec.specs)[key].label}.')
    for key in ('appearance_thresh', 'link_appearance_thresh'):
        if key in co.by_key(cfg.spec.specs) and cfg.get(key) is not None and cfg.get(key) < 0:
            issues.append(f'{co.by_key(cfg.spec.specs)[key].label} may not be negative.')
    return issues + (_at_least(cfg, ('batch_size',)) if 'batch_size' in co.by_key(cfg.spec.specs) else [])


def _timeline_experiment_issues(cfg: ToolConfig) -> list[str]:
    issues = _at_least(cfg, ('epochs', 'batch_size', 'smooth_windows')) + _at_least(cfg, ('num_frames', 'n_classes', 'n_videos'), 2)
    issues += _positive(cfg, ('window_sec', 'stride_sec', 'train_stride_sec', 'min_segment_sec'))
    if cfg.get('skip_static') < 0:
        issues.append('The still-window threshold may not be negative.')
    return issues


def _motion_issues(cfg: ToolConfig) -> list[str]:
    issues = _exists('Existing benchmark folder', cfg.get('data'))
    if cfg.get('data') and Path(cfg.get('data')).expanduser().is_dir() and not (Path(cfg.get('data')).expanduser() / 'dataset.json').is_file():
        issues.append('The existing benchmark folder has no dataset.json: leave it blank to generate one.')
    if cfg.get('hflip') and cfg.get('task') == 'direction':
        issues.append('Horizontal flip is refused on the direction task: a flip changes the label.')
    if cfg.get('added_layers') not in (1, 2):
        issues.append('Added layers must be 1 or 2.')
    issues += _at_least(cfg, ('n_train', 'n_test', 'n_val', 'epochs', 'batch_size', 'embed_size', 'threads'))
    issues += _at_least(cfg, ('size', 'resize'), 16) + _at_least(cfg, ('num_frames',), 2)
    return issues + _positive(cfg, ('lr',))


def _grouper_study_issues(cfg: ToolConfig) -> list[str]:
    issues = (_exists('Feature folder', cfg.get('features')) + _exists('Development rows', cfg.get('df'))
              + _exists('Test rows', cfg.get('test_df')))
    if cfg.get('num_classes') is not None and cfg.get('num_classes') < 2:
        issues.append('Classes must be at least 2.')
    if any(not str(seed).lstrip('-').isdigit() for seed in cfg.get('seeds') or ()):
        issues.append('Split seeds must be whole numbers.')
    return issues


def _cat_detector_issues(cfg: ToolConfig) -> list[str]:
    issues = [] if cfg.get('download') or cfg.get('mirror_subset') else _exists('Oxford-IIIT Pet folder', cfg.get('data'))
    return issues + _at_least(cfg, ('epochs', 'train_count', 'val_count', 'test_count'))


def _scalar(value) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def json_rows(value, prefix: str = '', limit: int = 80) -> list:
    """Nested JSON as (label, value) rows: 'a / b / c' labels, short lists of scalars joined, longer ones counted."""
    rows = []

    def walk(item, label):
        if len(rows) >= limit:
            return
        if _scalar(item):
            rows.append((label or 'value', number(item)))
        elif isinstance(item, dict):
            for key, child in item.items():
                walk(child, f'{label} / {key}' if label else str(key))
        elif isinstance(item, list) and all(_scalar(v) for v in item):
            rows.append((label, ', '.join(number(v) for v in item) if len(item) <= 12 else f'{len(item)} values'))
        elif isinstance(item, list):
            rows.append((label, f'{len(item)} entries (see the file)'))
    walk(value, prefix)
    return rows


def experiments_table(experiments: dict) -> pd.DataFrame:
    """A benchmark's {'experiments': {key: {...}}} as one row per experiment: its settings and its metrics."""
    records = []
    for key, entry in experiments.items():
        record = {'experiment': key}
        for name, value in _dict(entry).items():
            if _scalar(value):
                record[name] = value
            elif isinstance(value, dict) and all(_scalar(v) for v in value.values()):
                record.update(value)
        records.append(record)
    return pd.DataFrame(records)


def _json_file_sections(path: Path, warnings: list) -> list[Section]:
    data = read_json(path, warnings)
    if data is None:
        return []
    sections, rest = [], {}
    for key, value in data.items():
        if key == 'experiments' and isinstance(value, dict) and value:
            sections.append(Section(f'{path.name}: experiments', table=experiments_table(value), path=path))
        elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            sections.append(Section(f'{path.name}: {key}', table=pd.json_normalize(value).head(200), path=path))
        else:
            rest[key] = value
    rows = json_rows(rest)
    return ([Section(path.name, rows, path=path)] if rows else []) + sections


def file_sections(folder: Path, names) -> list[Section]:
    """What a tool left in its output folder: JSON as rows (and tables), CSV as tables, Markdown as text."""
    folder, warnings, sections = Path(folder), [], []
    for name in names:
        path = folder / name
        if not path.is_file():
            continue
        if path.suffix == '.json':
            _guarded(name, path, lambda path=path: _json_file_sections(path, warnings), sections)
        elif path.suffix == '.csv':
            _guarded(name, path, lambda path=path: Section(name, table=pd.read_csv(path).head(200), path=path), sections)
        else:
            _guarded(name, path, lambda path=path: Section(name, notes=[path.read_text(encoding='utf-8', errors='replace')[:6000]],
                                                           path=path), sections)
    if warnings:
        sections.append(Section('Could not read', notes=warnings))
    return sections


def tool_sections(tool: str, out_dir: Path) -> list[Section]:
    """The results view of an Evaluate & Benchmarks tool."""
    return file_sections(out_dir, TOOLS[tool].results)


# --- F1: the Search Videos page ----------------------------------------------------------------------------------------
# The same checks search_videos.py makes before loading a model, without importing it (the GUI never imports torch).
SEARCH_INDEX_FILE = 'index.json'  # analysis/video_search.INDEX_FILE


def _index_issues(cfg: ToolConfig) -> list[str]:
    index = cfg.get('index')
    if index and not (Path(index).expanduser() / SEARCH_INDEX_FILE).is_file():
        return [f'No index in {index} yet: add videos to it first (card 1).']
    return []


def _search_build_issues(cfg: ToolConfig) -> list[str]:
    issues = []
    add = [a for a in cfg.get('add') if str(a).strip()]
    if not add:
        issues.append('Add at least one video or folder.')
    for item in add:
        if not Path(item).expanduser().exists():
            issues.append(f'Not found: {item}')
    if not cfg.get('sample_fps') > 0:
        issues.append('Frames per second must be above 0.')
    return issues + _at_least(cfg, ['batch_size'])


def _search_query_issues(cfg: ToolConfig) -> list[str]:
    text, image, video = (cfg.get(k) for k in ('text', 'image', 'video'))
    given = [k for k, v in (('text', text), ('image', image), ('video', video)) if v not in (None, '')]
    issues = []
    if len(given) != 1:
        issues.append('Give one thing to look for: a description, an example image, or a frame of a video.')
    if text is not None and text != '' and not str(text).strip():
        issues.append('The description is empty.')
    if (video not in (None, '')) != (cfg.get('at_sec') is not None):
        issues.append('A frame of a video needs both the video and the time.')
    if cfg.get('at_sec') is not None and cfg.get('at_sec') < 0:
        issues.append('The time must be 0 or more.')
    for label, path in (('Example image', image), ('Video', video)):
        if path not in (None, '') and not Path(path).expanduser().is_file():
            issues.append(f'{label} not found: {path}')
    if not 0 <= cfg.get('strictness') <= 1:
        issues.append('Strictness must be between 0 and 1.')
    if cfg.get('smooth') < 1 or cfg.get('smooth') % 2 == 0:
        issues.append('Smoothing must be an odd number of samples (1 = off).')
    if cfg.get('max_gap_sec') < 0:
        issues.append('The join gap must be 0 or more.')
    return issues + _at_least(cfg, ['top_k']) + _index_issues(cfg)


def search_class_names(classes: Optional[str]) -> list[str]:
    return [c.strip() for c in str(classes or '').split(',') if c.strip()]


def _search_labels_issues(cfg: ToolConfig) -> list[str]:
    classes, file = cfg.get('classes'), cfg.get('classes_file')
    issues = []
    if bool(classes) == bool(file):
        issues.append('Give the class names, or a file of them (not both).')
    elif classes:
        names = search_class_names(classes)
        if len(names) < 2:
            issues.append('Give at least two class names.')
        elif len(set(names)) != len(names):
            issues.append('Class names must be unique.')
    elif not Path(file).expanduser().is_file():
        issues.append(f'Class file not found: {file}')
    templates = [t for t in cfg.get('templates') if str(t).strip()]
    if not templates or not all('{}' in t for t in templates):
        issues.append('Each prompt template needs {} where the class name goes.')
    return issues + _index_issues(cfg)


@dataclass
class SearchMoment:
    rank: int
    video: str
    path: str
    start_sec: float
    end_sec: float
    peak_sec: float
    score: float
    match_prob: Optional[float]
    thumbnail: Optional[Path]


def read_search_results(out_dir: Path) -> tuple[Optional[dict], list[SearchMoment]]:
    """search_results.json -> (the run's header, its moments); (None, []) when the folder has none."""
    data = read_json(Path(out_dir) / 'search_results.json')
    if not data:
        return None, []
    moments = []
    for m in _list(data.get('moments')):
        m = _dict(m)
        thumb = m.get('thumbnail')
        moments.append(SearchMoment(int(m.get('rank', 0)), str(m.get('video', '')), str(m.get('path', '')),
                                    float(m.get('start_sec', 0.0)), float(m.get('end_sec', 0.0)),
                                    float(m.get('peak_sec', 0.0)), float(m.get('score', 0.0)),
                                    None if m.get('match_prob') is None else float(m['match_prob']),
                                    Path(thumb) if thumb and Path(thumb).is_file() else None))
    return data, moments


def search_query_text(data: dict) -> str:
    q = _dict(data.get('query'))
    if q.get('type') == 'text':
        return f'"{q.get("text", "")}"'
    if q.get('type') == 'image':
        return f'looks like {Path(str(q.get("image", ""))).name}'
    return f'looks like {Path(str(q.get("video", ""))).name} at {number(q.get("at_sec"))} s'


def search_sections(out_dir: Path) -> list[Section]:
    """Labels (labels.json) as a table; a search's header (its moments are drawn with thumbnails by the page)."""
    out_dir, sections = Path(out_dir), []
    index = read_json(out_dir / SEARCH_INDEX_FILE)
    if index:
        videos, failed = _dict(index.get('videos')), _dict(index.get('failed'))
        model = _dict(index.get('model'))
        hours = sum(float(_dict(v).get('duration_sec') or 0) for v in videos.values()) / 3600
        rows = [('Videos in the index', len(videos)), ('Hours of video', f'{hours:.2f}'),
                ('Frames per second embedded', index.get('sample_fps')), ('Model', model.get('name')),
                ('Could not be read', len(failed))]
        table = pd.DataFrame([{'file': k, 'problem': v} for k, v in list(failed.items())[:200]]) if failed else None
        sections.append(Section('Index', rows, table=table, path=out_dir / SEARCH_INDEX_FILE))
    labels = read_json(out_dir / 'labels.json')
    if labels:
        table = pd.DataFrame(_list(labels.get('videos')))
        keep = [c for c in table.columns if c not in ('path', 'video_id')]
        sections.append(Section(f"Zero-shot labels for {len(table)} video(s): {', '.join(_list(labels.get('classes')))}",
                                table=table[keep] if keep else table, path=out_dir / 'labels.json',
                                notes=['share: how the given classes compare with each other for that video (they sum '
                                       'to 1, so it is high even when no class fits); match_prob: SigLIP\'s approximate '
                                       'probability that the best class matches. Model output, not checked labels.']))
    data, moments = read_search_results(out_dir)
    if data:
        rows = [('Looked for', search_query_text(data)), ('Videos searched', data.get('videos_searched')),
                ('Moments found', len(moments)), ('Model', data.get('model'))]
        sections.append(Section('Search', rows, path=out_dir / 'search_results.json', notes=[
            'score: similarity to what you asked for (higher is closer). Moments stand out for this search over the '
            'whole index, so the closest frames are listed even when nothing really matches; for a description, '
            'match is the model\'s own probability that the best frame fits it. Model output, not checked results.']))
    return sections
