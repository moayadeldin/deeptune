"""Display-order indices must count decoded frames, not container packets."""
import numpy as np
import pytest

from datasets import video_io
from datasets.video_io import VideoReader
from datasets.video_synth import decode_frame_index, index_coded_clip


def test_non_display_packets_do_not_enter_the_frame_index(tmp_path, monkeypatch):
    path = index_coded_clip(tmp_path / 'with-nondisplay.mp4', 390, width=16, height=16, options={'g': '48'})
    original_open = video_io._open_av
    hidden = {45, 100, 200, 280, 350}
    # Emulate packets that produce no display frame. Real MPEG-4 AVI may do
    # this without setting is_discard. Packets and seeks remain real PyAV IO.
    with original_open(path) as container:
        pts = {index: frame.pts for index, frame in enumerate(container.decode(video=0))}
    hidden_pts = {pts[index] for index in hidden}

    class NonDisplayContainer:
        def __init__(self, container):
            self.container = container
            self.streams = container.streams

        def demux(self, *a, **k):
            return self.container.demux(*a, **k)

        def decode(self, *a, **k):
            return (frame for frame in self.container.decode(*a, **k) if frame.pts not in hidden_pts)

        def seek(self, *a, **k):
            return self.container.seek(*a, **k)

        def close(self):
            return self.container.close()

    monkeypatch.setattr(video_io, '_open_av', lambda source: NonDisplayContainer(original_open(source)))
    shown = [index for index in range(390) if index not in hidden]
    reader = VideoReader(path, backend='pyav')
    assert reader.metadata().frame_count == len(shown)
    assert reader.metadata().frame_count_exact
    assert len(reader._impl._pts) == len(shown)
    assert np.array_equal(reader._impl._pts, [pts[index] for index in shown])
    # Short reads count from zero; long reads seek. Both use the same ordinal
    # display index and agree with an independent sequential decode cohort.
    for wanted in ([0, 44, 45, 100, 200], [384, 5, 301, 150, 302, 200]):
        frames = reader.get_frames(wanted)
        assert [decode_frame_index(frame) for frame in frames] == [shown[index] for index in wanted]


def test_full_data_audit_detects_incorrect_sample_order(tmp_path, monkeypatch):
    from scripts.audit_ucf_decode import audit_video
    path = index_coded_clip(tmp_path / 'audit.mp4', 40)
    record = audit_video(path)
    assert record['decoded_frames'] == 40
    assert len(record['sampled_indices']) == 16
    original = VideoReader.get_frames
    monkeypatch.setattr(VideoReader, 'get_frames', lambda self, indices: original(self, indices)[::-1])
    with pytest.raises(ValueError, match='pixel mismatch'):
        audit_video(path)


@pytest.mark.parametrize('metadata_before_loss', [False, True])
def test_tolerant_sparse_read_past_display_end_repeats_last_frame_without_going_backwards(
        tmp_path, monkeypatch, metadata_before_loss):
    """Non-display packets must never leave stale seek results after sequential fallback."""
    path = index_coded_clip(tmp_path / 'phantom-tail.mp4', 390, width=16, height=16, options={'g': '48'})
    original_open = video_io._open_av
    with original_open(path) as container:
        pts = [frame.pts for frame in container.decode(video=0)]
    reader = VideoReader(path, backend='pyav')
    if metadata_before_loss:
        # Simulate decode loss after indexing: a missed seek must discard all
        # partial results before retrying in sequential display order.
        reader.metadata()
    hidden = set(range(45, 160))
    hidden_pts = {pts[index] for index in hidden}

    class NonDisplayContainer:
        def __init__(self, container):
            self.container = container
            self.streams = container.streams

        def demux(self, *args, **kwargs):
            return self.container.demux(*args, **kwargs)

        def decode(self, *args, **kwargs):
            return (frame for frame in self.container.decode(*args, **kwargs) if frame.pts not in hidden_pts)

        def seek(self, *args, **kwargs):
            return self.container.seek(*args, **kwargs)

        def close(self):
            return self.container.close()

    monkeypatch.setattr(video_io, '_open_av', lambda source: NonDisplayContainer(original_open(source)))
    shown = [index for index in range(390) if index not in hidden]
    wanted = [0, 100, 254, 277, 300, 323, 347, 389, 390]
    actual = [decode_frame_index(frame) for frame in reader.get_frames(wanted, clamp_to_end=True)]
    assert actual == [shown[min(index, len(shown) - 1)] for index in wanted]
    assert actual == sorted(actual)
    with pytest.raises(IndexError, match='out of range'):
        reader.get_frames(wanted)


@pytest.mark.parametrize('wanted', [[0, 320, 450], [390], [450, 500], [320, 389, 450], [390, 0, 390]])
def test_sparse_past_end_requests_repeat_the_true_last_displayed_frame(tmp_path, wanted):
    path = index_coded_clip(tmp_path / 'tail.mp4', 390, width=16, height=16, options={'g': '48'})
    reader = VideoReader(path, backend='pyav')
    frames = reader.get_frames(wanted, clamp_to_end=True)
    assert [decode_frame_index(frame) for frame in frames] == [min(index, 389) for index in wanted]
    with pytest.raises(IndexError, match='out of range'):
        reader.get_frames(wanted)
