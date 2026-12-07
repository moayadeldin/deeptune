"""F4 in the app: the "Export events" block on Evaluate & Benchmarks. Its checks mirror export_events.py's, its
argv parses back, and the results view reads what a real export wrote. Every flag reaching the argv is
tests/test_gui_coverage.py's job."""
from __future__ import annotations

import pytest

from desktop import runner, tools
from tests.test_labelling import write_timeline
from tests.test_video_search import write_video


def _cfg(**values):
    return tools.ToolConfig('export_events', values)


@pytest.fixture
def run(tmp_path):
    d = tmp_path / 'clips'
    d.mkdir()
    clips = [write_video(d / f'{n}.mp4', [('red', 3), ('blue', 3)]) for n in ('kitchen', 'garden')]
    return write_timeline(tmp_path / 'tl', clips)


def test_the_checks_say_what_is_wrong(tmp_path, run):
    ok = dict(source=str(run), out=str(tmp_path / 'o'))
    assert tools.validate_tool(_cfg(**ok)) == []
    assert 'choose a timeline run folder' in tools.validate_tool(_cfg(source=str(tmp_path), out='o'))[0]
    (tmp_path / 'p.json').write_text('{"format_version": 1, "segments": []}', encoding='utf-8')
    assert tools.validate_tool(_cfg(source=str(tmp_path / 'p.json'), out='o', min_score=0.5)) == [
        'A label project has no scores: leave Minimum score blank.']
    assert tools.validate_tool(_cfg(**ok, max_side=8)) == ['Shrink clips to: 0 (keep) or at least 16 px.']
    assert tools.validate_tool(_cfg(**ok, labels=['a'], skip_labels=['a'])) == ['A label cannot be both kept and left out.']
    assert tools.validate_tool(_cfg(**ok, pad_sec=-1)) == ['Padding cannot be negative.']


def test_the_argv_parses_back_and_the_results_view_reads_a_real_export(tmp_path, run):
    import export_events
    cfg = _cfg(source=str(run), out=str(tmp_path / 'o'), skip_labels=['Background'], clips=True, pad_sec=0.5)
    argv = runner.tool_argv(cfg)
    parsed = export_events.get_parser().parse_args(argv)
    assert parsed.skip_labels == ['Background'] and parsed.clips and parsed.pad_sec == 0.5 and parsed.min_score is None
    export_events.run(argv)
    sections = tools.tool_sections('export_events', tmp_path / 'o')
    names = [s.path.name for s in sections if s.path is not None]
    assert names[:2] == ['summary_by_label.csv', 'events.csv']


def test_it_runs_as_a_module_in_the_packaged_app():
    spec = tools.TOOLS['export_events']
    assert spec.module == 'export_events' and not spec.checkout_only
    assert 'export_events' in tools.EVALUATE_TOOLS
