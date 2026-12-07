"""CtxPL port (C2): proposals (multi-threshold, outer-inner contrast, soft-NMS), snippet -> seconds, Part A outputs.

Reference: CtxPL ``proposal_methods.py`` (``multiple_threshold_hamnet``) and ``utils/wsad_utils.py``
(``get_proposal_oic_2``, ``soft_nms``) of Hussain & Gondra (CRV 2026, MIT). Torch-free, hand-worked numbers.
"""
from __future__ import annotations

import csv
import json
import math

import numpy as np
import pytest

from localization.data import SnippetClock
from localization.proposals import (ACTION_THRESHOLDS, classification_scores, multi_threshold_proposals, outer_inner_score,
                                    proposals_to_rows, runs, soft_nms, video_class_scores, write_video_outputs)


def test_thresholds_are_twenty_from_point_one_to_point_nine():
    assert len(ACTION_THRESHOLDS) == 20
    assert ACTION_THRESHOLDS[0] == pytest.approx(0.1) and ACTION_THRESHOLDS[-1] == pytest.approx(0.9)


def test_runs():
    assert [r.tolist() for r in runs(np.array([1, 2, 3, 7, 8, 10]))] == [[1, 2, 3], [7, 8], [10]]
    assert runs(np.array([], dtype=int)) == []


def test_outer_inner_score_hand_worked():
    signal = np.array([0.0, 0.2, 1.0, 1.0, 1.0, 1.0, 0.4, 0.0])
    # run 2..5 (4 snippets): int(0.25 * 4) = 1 snippet each side -> outer {1, 6}, mean 0.3; inner 1.0
    assert outer_inner_score(signal, np.arange(2, 6), video_score=0.5, gamma=0.2) == pytest.approx(1.0 - 0.3 + 0.1)
    # a run of 3: outer from int(2 - 0.75) = 1 to int(4 + 0.75) = 4 -> only snippet 1 (0.2) is outside
    assert outer_inner_score(signal, np.arange(2, 5), video_score=0.0, gamma=0.2) == pytest.approx(1.0 - 0.2)
    # at the start: nothing on the left
    assert outer_inner_score(signal, np.arange(0, 4), video_score=0.0) == pytest.approx(np.mean(signal[:4]) - signal[4])


def test_soft_nms_hand_worked():
    props = [[0, 0.8, 2, 6], [0, 0.9, 0, 4], [0, 0.5, 10, 12]]
    got = soft_nms(props, sigma=0.3)
    # the best first; areas end - start + 1 = 5 and 5, overlap min(4, 6) - max(0, 2) + 1 = 3 -> IoU 3 / 7
    assert got[0] == [0, 0.9, 0, 4]
    # [10, 12] does not overlap and keeps 0.5, now above the decayed 0.8 * exp(-(3/7)^2 / 0.3) = 0.434: picked next
    assert got[1] == [0, 0.5, 10, 12]
    assert got[2][1] == pytest.approx(0.8 * math.exp(-(3 / 7) ** 2 / 0.3))
    assert got[2][2:] == [2, 6]
    assert soft_nms([]) == []


def _scene(length=12, first=3, end=8):
    cas = np.zeros((length, 3))
    cas[first:end, 0] = 3.0
    cas[:, 2] = 1.0
    attn = np.full((length, 1), 0.05)
    attn[first:end] = 0.95
    return cas, attn


def test_video_class_scores_softmax_of_the_top_tenth():
    cas, attn = _scene()
    # T // 10 = 1: the column maxima of cas * attn are [2.85, 0, 0.95]
    expected = np.exp([2.85, 0.0, 0.95]) / np.exp([2.85, 0.0, 0.95]).sum()
    np.testing.assert_allclose(video_class_scores(cas, attn), expected[:2])


def test_multi_threshold_proposals_find_the_action_and_soft_nms_keeps_all():
    cas, attn = _scene()
    props = multi_threshold_proposals(cas, attn)
    score0 = video_class_scores(cas, attn)[0]
    assert len(props) == 20  # one run per threshold, class 1 (score 0.05) below the 0.2 class threshold
    assert props[0][0] == 0 and props[0][2:] == [3, 8]
    # inside 2.85, outside (one snippet each side) 0, plus gamma * video score
    assert props[0][1] == pytest.approx(2.85 + 0.2 * score0)
    assert props[1][1] == pytest.approx(props[0][1] * math.exp(-1 / 0.3))  # identical proposal: IoU 1
    assert all(p[2:] == [3, 8] for p in props)


def test_multi_threshold_keeps_the_best_class_when_none_passes_and_a_run_at_snippet_zero():
    cas = np.zeros((10, 4))
    attn = np.full((10, 1), 0.05)
    attn[0] = 0.95
    props = multi_threshold_proposals(cas, attn, class_threshold=0.9)
    assert {p[0] for p in props} == {0}  # equal scores: argmax picks the first class
    assert all(p[2:] == [0, 1] for p in props)  # the public positions.any() would drop the run [0]


def test_proposals_to_rows_convert_with_the_clock_and_filter():
    clock = SnippetClock(10.0, 4, 8, 20)
    props = [[0, 0.9, 2, 5], [1, 0.7, 0, 1], [1, 0.6, 10, 14]]
    rows = proposals_to_rows(props, clock, 'vid', ['a', 'b'], ambiguous=[(4.5, 5.0)])
    # [2, 5) -> [0.8 s, 2.0 s]; [0, 1) is one snippet (dropped); [10, 14) overlaps the ambiguous snippets
    # [round(4.5 * 2.5), round(5.0 * 2.5)) = [11, 12)
    assert rows == [{'video-id': 'vid', 't-start': 0.8, 't-end': 2.0, 'label': 'a', 'score': 0.9, 'start_snippet': 2,
                     'end_snippet': 5}]
    assert len(proposals_to_rows(props, clock, 'vid', ['a', 'b'], min_snippets=1)) == 3
    # touching is not overlapping: [5.6 s, 6.0 s] -> snippets [14, 15), right after the proposal [10, 14)
    assert len(proposals_to_rows(props, clock, 'vid', ['a', 'b'], ambiguous=[(5.6, 6.0)])) == 2
    # Python rounds halves to even, as the public code: round(13.5) = 14 (no overlap), round(12.5) = 12 (overlap)
    assert len(proposals_to_rows(props, clock, 'vid', ['a', 'b'], ambiguous=[(5.4, 6.0)])) == 2
    assert len(proposals_to_rows(props, clock, 'vid', ['a', 'b'], ambiguous=[(5.0, 6.0)])) == 1


def test_classification_scores_top_eighth():
    cas = np.zeros((16, 3))
    cas[0, 0] = cas[1, 0] = math.log(4.0)  # ceil(16 / 8) = 2 snippets -> means [ln 4, 0, 0]
    assert classification_scores(cas).tolist() == pytest.approx([4 / 6, 1 / 6])


def test_write_video_outputs_matches_part_a_files(tmp_path):
    cas, attn = _scene()
    clock = SnippetClock(10.0, 4, 8, 12)
    rows = [{'video-id': 'v', 't-start': 0.4, 't-end': 0.8, 'label': 'b', 'score': 0.3, 'start_snippet': 1, 'end_snippet': 2},
            {'video-id': 'v', 't-start': 1.2, 't-end': 3.2, 'label': 'a', 'score': 2.9, 'start_snippet': 3, 'end_snippet': 8}]
    paths = write_video_outputs(tmp_path / 'v', 'v', clock, ['a', 'b'], cas, attn, rows, uncertainty=np.full(12, 0.5))
    with paths['timeline'].open(encoding='utf-8') as fh:
        table = list(csv.reader(fh))
    part_a = ['video', 'window', 'start_sec', 'end_sec', 'owned_start_sec', 'owned_end_sec', 'label', 'confidence']
    names = ['a', 'b', 'background']
    assert table[0] == part_a + [f'probability_{n}' for n in names] + [f'raw_probability_{n}' for n in names] + ['attention', 'uncertainty']
    assert len(table) == 13
    # snippet 4: starts at 1.6 s, spans 8 frames (to 2.4 s), owns its stride step [1.6, 2.0]
    assert table[5][:7] == ['v', '4', '1.600', '2.400', '1.600', '2.000', 'a']
    seg = json.loads(paths['segments'].read_text(encoding='utf-8'))
    assert set(seg) == {'video', 'duration_sec', 'classes', 'settings', 'segments'}
    assert seg['duration_sec'] == pytest.approx((11 * 4 + 8) / 10)
    assert [s['label'] for s in seg['segments']] == ['a', 'b']  # highest score first
    assert seg['segments'][0] == {'start_sec': 1.2, 'end_sec': 3.2, 'label': 'a', 'confidence': 2.9, 'windows': 5}
