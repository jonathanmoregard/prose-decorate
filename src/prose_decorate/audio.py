"""Gemini audio-grounded decoration.

Same DecorateResult, retry, passthrough and _validate guards (without the tag
budget) as decorate.decorate_chunk, but calls google-genai (GEMINI_API_KEY) with
the audio bytes inlined next to the transcript chunk, so prosody follows what
the model hears rather than the prose.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Any, Callable

from .decorate import (
    DecorateResult,
    DecorateStatus,
    FISH_API_REFERENCE,
    _REGISTER_PREAMBLE,
    _validate,
)


# Pro over Flash: audio understanding matters more than latency for offline
# per-chunk calls. Override with PROSE_DECORATE_AUDIO_MODEL.
AUDIO_DEFAULT_MODEL = "gemini-2.5-pro"
# Audio-grounded output is dense (a `[short pause]` per audible beat), and 8192
# truncates long chunks. Gemini 2.5 Pro's documented max is 32k.
DEFAULT_MAX_OUTPUT_TOKENS = 16384

# Inline data goes in the request body, with no File API upload. Gemini caps an
# inline request at 20 MB; the margin leaves room for prompt, text and response.
# Larger audio should be split with prose_decorate.audio_chunk first.
INLINE_AUDIO_SOFT_CAP_BYTES = 18 * 1024 * 1024

# Input audio is usually MP3; callers can override per chunk.
DEFAULT_AUDIO_MIME = "audio/mp3"


# Gemini rejects a `.opus` payload sent as audio/mp3. Unknown suffixes fall back
# to DEFAULT_AUDIO_MIME, which fails visibly on the Gemini side.
AUDIO_MIME_BY_EXT: dict[str, str] = {
    ".mp3": "audio/mp3",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".flac": "audio/flac",
}


_AUDIO_GROUNDING_ADDENDUM = """\

## Audio-grounded section (IMPORTANT — applies to THIS request only)

You have been given a recording of the narrator delivering the prose
chunk below. Base EVERY prosody tag decision on what you HEAR in that
audio — the actual pauses, breath, tone shifts, and emphasis the
narrator produced — NOT on inferences from the prose alone.

Specifically:
- A pause goes where the narrator audibly paused, sized to the
  pause's real duration (`[short pause]` for ~250ms, `[long pause]`
  for ~800ms, `[N second pause]` for measured durations beyond that).
- A `[emphasis]` goes where the narrator audibly stressed a word —
  louder, higher pitch, longer vowel — NOT where the prose merely
  "looks like" it would be emphasized.
- A tonal voice opener (`[softly]`, `[firmly]`, etc. from the closed
  set) goes where the narrator's voice audibly shifted register.
  Close it with `[back to narration]` when the register returns.
- A non-verbal cue (`[inhale]`, `[chuckle]`, etc.) goes only when the
  narrator audibly produced one.

If the narrator's delivery is flat / unmarked through a span, output
that span with NO tags. Empty tags are worse than no tags. The model
that consumes your output (Fish s2-pro) will fall back to its
default cadence and produce listenable audio either way.

The text chunk below is what the narrator says (verbatim — preserve
every word). Output the same words, with bracket tags inserted at
the audible-prosody-event positions.

CRITICAL — DO NOT ADD WORDS THE NARRATOR SAYS THAT AREN'T IN THE
INPUT TEXT. Specifically:
- Filler words you can hear in the audio ("uh", "um", "I mean",
  "you know", "like", "well", repeated words) but that the
  transcript editor removed → KEEP THEM REMOVED. Do not insert
  them. Mark the audible filler with `[short pause]` or
  `[long pause]` if there's a real beat there, otherwise insert
  no tag at all.
- Restart fragments / false starts the narrator made but that
  the transcript condenses → leave them condensed.

The input transcript IS the source of truth for which words go
in the output. The audio is the source of truth for prosody
ONLY. If the two diverge on word content, the transcript wins.
"""


class MissingGeminiAPIKey(RuntimeError):
    pass


class MissingGoogleGenAI(RuntimeError):
    pass


def read_gemini_api_key() -> str:
    """Prefer GEMINI_API_KEY_FILE (path to the key, set by the Nix wrapper)
    over GEMINI_API_KEY. Raises MissingGeminiAPIKey when neither is set."""
    file_var = os.environ.get("GEMINI_API_KEY_FILE", "").strip()
    if file_var:
        return Path(file_var).read_text(encoding="utf-8").strip()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise MissingGeminiAPIKey(
            "set GEMINI_API_KEY or GEMINI_API_KEY_FILE "
            "(on dellan, agenix secret gemini-api-key)"
        )
    return key


def audio_hash_for(audio_bytes: bytes) -> str:
    """sha256 hex, the `audio_hash` partition key for `cache.key_for`."""
    return hashlib.sha256(audio_bytes).hexdigest()


def make_client(api_key: str) -> Any:
    """Imported lazily so the text-only path does not need google-genai."""
    try:
        from google import genai  # type: ignore[import-not-found]
    except ImportError as exc:
        raise MissingGoogleGenAI(
            "google-genai is required for --audio; install via "
            "`pip install google-genai` or add it to your flake's "
            "Python dep set"
        ) from exc
    return genai.Client(api_key=api_key)


def _build_audio_system_prompt(register: str = "") -> str:
    """Fish API reference plus the audio-grounding addendum.

    Leaves out the text path's prose-inference guidance: pauses and emphasis
    follow what the narrator audibly did, not commas or rhetorical pivots.
    """
    parts: list[str] = []
    if register.strip():
        parts.append(_REGISTER_PREAMBLE.format(register=register.strip()))
    parts.append(FISH_API_REFERENCE)
    parts.append(_AUDIO_GROUNDING_ADDENDUM)
    return "".join(parts)


def _build_contents(chunk_text: str, audio_bytes: bytes, audio_mime: str) -> list[Any]:
    """Contents for generate_content: the audio first (Gemini prefers media
    before text for grounded tasks), then the chunk text. Without google-genai,
    which happens only in unit tests, returns plain dicts of the same shape.
    """
    try:
        from google.genai import types  # type: ignore[import-not-found]
        audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime)
        text_part = types.Part.from_text(text=f"CHUNK TO DECORATE:\n{chunk_text}")
        return [audio_part, text_part]
    except ImportError:
        return [
            {"inline_data": {"mime_type": audio_mime, "data": audio_bytes}},
            {"text": f"CHUNK TO DECORATE:\n{chunk_text}"},
        ]


def _build_config(register: str, max_output_tokens: int) -> Any:
    """GenerateContentConfig with the system prompt and temperature 0; a
    SimpleNamespace without google-genai (unit tests)."""
    sysi = _build_audio_system_prompt(register)
    try:
        from google.genai import types  # type: ignore[import-not-found]
        return types.GenerateContentConfig(
            system_instruction=sysi,
            temperature=0,
            max_output_tokens=max_output_tokens,
        )
    except ImportError:
        from types import SimpleNamespace
        return SimpleNamespace(
            system_instruction=sysi,
            temperature=0,
            max_output_tokens=max_output_tokens,
        )


def _retriable_audio(exc: BaseException) -> bool:
    """Any httpx.HTTPError or stdlib timeout/connection error, and google-genai
    APIErrors with code 429, 5xx or no numeric code; everything else is terminal."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    try:
        import httpx  # type: ignore[import-not-found]
        if isinstance(exc, httpx.HTTPError):
            return True
    except ImportError:
        pass

    try:
        from google.genai import errors as genai_errors  # type: ignore[import-not-found]
    except ImportError:
        return False
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code is None:
            return True  # unknown error code -> assume transient
        try:
            code_int = int(code)
        except (TypeError, ValueError):
            return True
        return code_int == 429 or 500 <= code_int < 600
    return False


def decorate_chunk_with_audio(
    client: Any,
    chunk_text: str,
    *,
    audio_bytes: bytes,
    audio_mime: str = DEFAULT_AUDIO_MIME,
    model: str = AUDIO_DEFAULT_MODEL,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    max_retries: int = 3,
    strict_tones: bool = False,
    register: str = "",
    sleep: Callable[[float], None] = time.sleep,
) -> DecorateResult:
    """Decorate one chunk against its audio segment.

    Every failure (transport, validation, empty response) returns the chunk
    unchanged as a passthrough, so the pipeline keeps producing audio.
    """
    contents = _build_contents(chunk_text, audio_bytes, audio_mime)
    config = _build_config(register, max_output_tokens)

    backoffs = [2.0, 4.0, 8.0][:max_retries]
    last_err: Exception | None = None

    for delay in [0.0, *backoffs]:
        if delay > 0:
            sleep(delay)
        try:
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if _retriable_audio(exc):
                continue
            return DecorateResult(
                text=chunk_text,
                status=DecorateStatus.PASSTHROUGH,
                reason=f"non-retriable: {exc}",
            )

        # None when every candidate was blocked; empty counts as retriable.
        output = getattr(resp, "text", None)
        if not output or not output.strip():
            last_err = RuntimeError("empty response")
            continue

        # No tag budget: the text path's 50%-of-input cap would reject audio
        # output, which legitimately has a `[short pause]` at every audible beat.
        ok, reason = _validate(
            chunk_text, output,
            strict_tones=strict_tones,
            enforce_tag_budget=False,
        )
        if ok:
            return DecorateResult(text=output, status=DecorateStatus.DECORATED)
        last_err = RuntimeError(reason)
        # At temperature 0 a validation failure repeats, so do not retry.
        break

    return DecorateResult(
        text=chunk_text,
        status=DecorateStatus.PASSTHROUGH,
        reason=str(last_err) if last_err else "unknown",
    )
