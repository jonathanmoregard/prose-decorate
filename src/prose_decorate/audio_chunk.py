"""Audio-aligned chunking for audio too large for one inline Gemini request.

ffmpeg silencedetect finds natural boundaries and the transcript is split in
proportion to window durations, so each text chunk travels with the audio that
narrates it. Pure functions: running ffmpeg is the caller's job.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioWindow:
    """A `[start, end)` time window in seconds within an audio file."""
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


# Lines like `[silencedetect @ 0x55] silence_start: 12.3`
_SILENCE_START_RE = re.compile(
    r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)"
)
# `[silencedetect @ 0x55] silence_end: 13.1 | silence_duration: 0.8`
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)"
)


def parse_silencedetect_output(stderr_text: str) -> list[tuple[float, float]]:
    """Parse ffmpeg silencedetect stderr into `(start, end)` pairs.

    Start and end come on separate lines. A trailing unpaired `silence_start`
    (audio ending in silence) is dropped.
    """
    starts: list[float] = []
    ends: list[float] = []
    for line in stderr_text.splitlines():
        m = _SILENCE_START_RE.search(line)
        if m:
            starts.append(float(m.group(1)))
            continue
        m = _SILENCE_END_RE.search(line)
        if m:
            ends.append(float(m.group(1)))
    n = min(len(starts), len(ends))
    return [(starts[i], ends[i]) for i in range(n)]


def snap_to_nearest_silence_midpoint(
    target_seconds: float,
    silences: list[tuple[float, float]],
) -> float:
    """Pick the silence whose midpoint is closest to `target_seconds`
    and return that midpoint. Falls back to `target_seconds` when
    `silences` is empty (caller must handle the uniform-split path)."""
    if not silences:
        return target_seconds
    best_mid = None
    best_dist = float("inf")
    for s, e in silences:
        mid = (s + e) / 2.0
        d = abs(mid - target_seconds)
        if d < best_dist:
            best_dist = d
            best_mid = mid
    assert best_mid is not None  # silences non-empty
    return best_mid


def partition_audio_at_silences(
    silences: list[tuple[float, float]],
    *,
    total_duration: float,
    target_chunk_seconds: float,
) -> list[AudioWindow]:
    """Split [0, total_duration) into contiguous windows of about
    `target_chunk_seconds`, each split snapped to the nearest silence midpoint.

    Without silences the split is uniform, since every window must still fit
    the inline cap. Each silence is used at most once, so two boundaries cannot
    snap to the same one and leave a zero-length window.
    """
    if total_duration <= target_chunk_seconds:
        return [AudioWindow(start=0.0, end=total_duration)]

    # Boundaries we'd ideally cut at: target, 2*target, ...
    raw_boundaries = []
    t = target_chunk_seconds
    while t < total_duration:
        raw_boundaries.append(t)
        t += target_chunk_seconds

    if not silences:
        boundaries = raw_boundaries
    else:
        candidates = list(silences)
        boundaries = []
        for rb in raw_boundaries:
            if not candidates:
                boundaries.append(rb)
                continue
            best_idx = min(
                range(len(candidates)),
                key=lambda i: abs(((candidates[i][0] + candidates[i][1]) / 2.0) - rb),
            )
            s, e = candidates.pop(best_idx)
            boundaries.append((s + e) / 2.0)

    # Defensive: drop non-increasing boundaries and any outside (0, duration).
    cleaned: list[float] = []
    for b in boundaries:
        if 0 < b < total_duration and (not cleaned or b > cleaned[-1]):
            cleaned.append(b)

    windows: list[AudioWindow] = []
    prev = 0.0
    for b in cleaned:
        windows.append(AudioWindow(start=prev, end=b))
        prev = b
    windows.append(AudioWindow(start=prev, end=total_duration))
    return windows


def align_text_to_audio_chunks(
    text: str,
    windows: list[AudioWindow],
) -> list[str]:
    """Distribute `text`'s words across `windows` in proportion to duration.

    Each boundary is the rounded cumulative proportional word index; the last
    window takes the remainder, so the words concatenate back to the input
    exactly (the word-drift validator requires it). Empty text gives empty
    strings; one window gives the text unchanged.
    """
    if not windows:
        return []
    if len(windows) == 1:
        return [text]
    words = text.split()
    if not words:
        return ["" for _ in windows]

    total_duration = sum(w.duration for w in windows)
    if total_duration <= 0:
        # All windows zero-length: spread uniformly.
        return _uniform_word_split(words, len(windows))

    boundaries: list[int] = [0]
    cum = 0.0
    for w in windows[:-1]:
        cum += w.duration
        idx = int(round((cum / total_duration) * len(words)))
        # Monotone non-decreasing, never exceed total
        idx = max(boundaries[-1], min(idx, len(words)))
        boundaries.append(idx)
    boundaries.append(len(words))

    return [
        " ".join(words[boundaries[i]:boundaries[i + 1]])
        for i in range(len(windows))
    ]


def _uniform_word_split(words: list[str], n: int) -> list[str]:
    if n <= 0:
        return []
    base = len(words) // n
    extra = len(words) % n
    out: list[str] = []
    i = 0
    for k in range(n):
        sz = base + (1 if k < extra else 0)
        out.append(" ".join(words[i:i + sz]))
        i += sz
    return out


def audio_size_bytes(path: Path | str | os.PathLike[str]) -> int:
    """For choosing between one inline request and silence-aligned chunks."""
    return os.path.getsize(path)
