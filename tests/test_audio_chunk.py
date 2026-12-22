"""Tests for audio_chunk.py: silencedetect parsing, boundary snapping and
proportional text distribution. No ffmpeg or audio file is needed."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from prose_decorate.audio_chunk import (
    AudioWindow,
    align_text_to_audio_chunks,
    audio_size_bytes,
    parse_silencedetect_output,
    partition_audio_at_silences,
    snap_to_nearest_silence_midpoint,
)


# Sample `ffmpeg -af silencedetect` stderr: start and end come on separate lines.
_SAMPLE_SILENCEDETECT = """\
ffmpeg version 6.0 ...
[silencedetect @ 0x55] silence_start: 12.3
[silencedetect @ 0x55] silence_end: 13.1 | silence_duration: 0.8
[silencedetect @ 0x55] silence_start: 45.6
[silencedetect @ 0x55] silence_end: 46.4 | silence_duration: 0.8
[silencedetect @ 0x55] silence_start: 90.0
[silencedetect @ 0x55] silence_end: 91.2 | silence_duration: 1.2
size=  ... time=00:01:30.00 ...
"""


def test_parse_silencedetect_extracts_pairs():
    pairs = parse_silencedetect_output(_SAMPLE_SILENCEDETECT)
    assert pairs == [(12.3, 13.1), (45.6, 46.4), (90.0, 91.2)]


def test_parse_silencedetect_handles_trailing_unclosed_start():
    out = (
        "[silencedetect @ 0x55] silence_start: 1.0\n"
        "[silencedetect @ 0x55] silence_end: 2.0 | silence_duration: 1.0\n"
        "[silencedetect @ 0x55] silence_start: 100.0\n"
    )
    pairs = parse_silencedetect_output(out)
    assert pairs == [(1.0, 2.0)]


def test_parse_silencedetect_empty_returns_empty():
    assert parse_silencedetect_output("") == []
    assert parse_silencedetect_output("no silences found here") == []


def test_snap_picks_closest_silence_midpoint():
    silences = [(10.0, 11.0), (50.0, 51.0), (100.0, 101.0)]
    # Target 49s -> closest midpoint is 50.5
    assert snap_to_nearest_silence_midpoint(49.0, silences) == pytest.approx(50.5)


def test_snap_falls_back_to_target_when_no_silences():
    assert snap_to_nearest_silence_midpoint(30.0, []) == 30.0


def test_snap_picks_first_when_target_before_all():
    silences = [(50.0, 51.0), (100.0, 101.0)]
    # Target 5s -> first silence midpoint 50.5
    assert snap_to_nearest_silence_midpoint(5.0, silences) == pytest.approx(50.5)


def test_partition_produces_windows_summing_to_duration():
    silences = [(50.0, 51.0), (100.0, 101.0), (150.0, 151.0)]
    windows = partition_audio_at_silences(
        silences, total_duration=200.0, target_chunk_seconds=60.0,
    )
    assert windows[0].start == 0.0
    assert windows[-1].end == pytest.approx(200.0)
    for a, b in zip(windows, windows[1:], strict=False):
        assert a.end == b.start
    for w in windows[:-1]:
        # Within 1.5x target: snapping can stretch a window.
        assert (w.end - w.start) <= 1.5 * 60.0


def test_partition_returns_single_window_for_short_audio():
    windows = partition_audio_at_silences(
        [], total_duration=30.0, target_chunk_seconds=300.0,
    )
    assert len(windows) == 1
    assert windows[0] == AudioWindow(start=0.0, end=30.0)


def test_partition_no_silences_falls_back_to_uniform():
    """A uniform split beats one over-budget window."""
    windows = partition_audio_at_silences(
        [], total_duration=300.0, target_chunk_seconds=100.0,
    )
    assert len(windows) == 3
    assert windows[0].start == 0.0
    assert windows[-1].end == 300.0


def test_align_text_distributes_proportionally_by_word_count():
    windows = [AudioWindow(0.0, 60.0), AudioWindow(60.0, 120.0)]
    text = "a b c d e f g h"
    aligned = align_text_to_audio_chunks(text, windows)
    assert len(aligned) == 2
    assert len(aligned[0].split()) == 4
    assert len(aligned[1].split()) == 4
    assert " ".join(aligned).split() == text.split()


def test_align_text_proportional_to_window_durations():
    windows = [AudioWindow(0.0, 100.0), AudioWindow(100.0, 150.0)]
    text = " ".join([f"w{i}" for i in range(30)])  # 30 words
    aligned = align_text_to_audio_chunks(text, windows)
    assert len(aligned) == 2
    # 100/150 = 2/3 of text in first window -> ~20 words, ~10 in second.
    assert 18 <= len(aligned[0].split()) <= 22
    assert 8 <= len(aligned[1].split()) <= 12


def test_align_text_single_window_returns_full_text():
    windows = [AudioWindow(0.0, 60.0)]
    text = "Hello world. This is a test."
    aligned = align_text_to_audio_chunks(text, windows)
    assert aligned == [text]


def test_align_text_empty_text_produces_empty_chunks():
    windows = [AudioWindow(0.0, 60.0), AudioWindow(60.0, 120.0)]
    aligned = align_text_to_audio_chunks("", windows)
    assert aligned == ["", ""]


def test_audio_size_bytes_reads_file_size(tmp_path: Path):
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"\xff\xfb" + b"X" * 1024)
    assert audio_size_bytes(audio) == 1026
