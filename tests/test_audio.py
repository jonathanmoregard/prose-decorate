"""Tests for the Gemini audio path, with a mocked google-genai client. Shared
stages (_validate, cache, paragraph pauses) are covered by test_decorate.py."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from prose_decorate.audio import (
    AUDIO_DEFAULT_MODEL,
    MissingGeminiAPIKey,
    MissingGoogleGenAI,
    audio_hash_for,
    decorate_chunk_with_audio,
    read_gemini_api_key,
)
from prose_decorate.decorate import DecorateStatus


def test_read_gemini_api_key_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    monkeypatch.delenv("GEMINI_API_KEY_FILE", raising=False)
    assert read_gemini_api_key() == "g-test"


def test_read_gemini_api_key_file_overrides_env(monkeypatch, tmp_path: Path):
    p = tmp_path / "gkey"
    p.write_text("g-from-file\n")
    monkeypatch.setenv("GEMINI_API_KEY", "g-from-env")
    monkeypatch.setenv("GEMINI_API_KEY_FILE", str(p))
    assert read_gemini_api_key() == "g-from-file"


def test_read_gemini_api_key_missing_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_FILE", raising=False)
    with pytest.raises(MissingGeminiAPIKey):
        read_gemini_api_key()


def test_audio_hash_for_is_sha256_hex():
    h = audio_hash_for(b"abc")
    assert len(h) == 64
    # sha256("abc")
    assert h == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_audio_hash_for_differs_for_different_bytes():
    assert audio_hash_for(b"abc") != audio_hash_for(b"xyz")


def test_audio_hash_for_empty_bytes():
    # sha256("") is a well-known constant.
    h = audio_hash_for(b"")
    assert h == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )


def _fake_gemini_response(text: str):
    """Match google-genai response shape: `response.text` is a str."""
    return SimpleNamespace(text=text)


def test_decorate_with_audio_success_returns_decorated():
    client = MagicMock()
    client.models.generate_content.return_value = _fake_gemini_response(
        "Hello [long pause] world."
    )
    out = decorate_chunk_with_audio(
        client, "Hello world.", audio_bytes=b"FAKE_MP3",
        sleep=lambda _: None,
    )
    assert out.status == DecorateStatus.DECORATED
    assert out.text == "Hello [long pause] world."


def test_decorate_with_audio_passes_audio_bytes_to_client():
    """If the audio bytes were dropped, this would silently be text-only
    inference."""
    client = MagicMock()
    client.models.generate_content.return_value = _fake_gemini_response(
        "Hello [long pause] world."
    )
    audio = b"\xff\xfb\x90\x00FAKE_MP3_FRAME_DATA"
    decorate_chunk_with_audio(
        client, "Hello world.", audio_bytes=audio, sleep=lambda _: None,
    )

    call = client.models.generate_content.call_args
    contents = call.kwargs["contents"]
    # Without google-genai the contents are dicts, so search the structure for
    # the bytes rather than for an SDK Part.
    found = _contains_bytes(contents, audio)
    assert found, f"audio bytes not found in contents={contents!r}"


def test_decorate_with_audio_includes_chunk_text_in_contents():
    client = MagicMock()
    client.models.generate_content.return_value = _fake_gemini_response(
        "The chunk text. [long pause] Continues."
    )
    chunk = "The chunk text. Continues."
    decorate_chunk_with_audio(
        client, chunk, audio_bytes=b"AUDIO", sleep=lambda _: None,
    )
    call = client.models.generate_content.call_args
    contents = call.kwargs["contents"]
    assert _contains_substring(contents, chunk), (
        f"chunk text not found in contents={contents!r}"
    )


def test_decorate_with_audio_uses_default_model():
    client = MagicMock()
    client.models.generate_content.return_value = _fake_gemini_response("Hi.")
    decorate_chunk_with_audio(
        client, "Hi.", audio_bytes=b"A", sleep=lambda _: None,
    )
    call = client.models.generate_content.call_args
    assert call.kwargs["model"] == AUDIO_DEFAULT_MODEL
    assert "gemini" in AUDIO_DEFAULT_MODEL.lower()


def test_decorate_with_audio_passes_temperature_zero():
    client = MagicMock()
    client.models.generate_content.return_value = _fake_gemini_response("Hi.")
    decorate_chunk_with_audio(
        client, "Hi.", audio_bytes=b"A", sleep=lambda _: None,
    )
    call = client.models.generate_content.call_args
    config = call.kwargs["config"]
    assert _get_attr_or_key(config, "temperature") == 0
    sysi = _get_attr_or_key(config, "system_instruction")
    assert sysi
    assert "Audio" in sysi or "audio" in sysi


def test_decorate_with_audio_system_prompt_mentions_audio_grounding():
    """Without the audio-grounding clause the path degenerates into a pricier
    text-only run."""
    client = MagicMock()
    client.models.generate_content.return_value = _fake_gemini_response("Hi.")
    decorate_chunk_with_audio(
        client, "Hi.", audio_bytes=b"A", sleep=lambda _: None,
    )
    sysi = _get_attr_or_key(
        client.models.generate_content.call_args.kwargs["config"],
        "system_instruction",
    )
    assert "audio" in sysi.lower()
    assert "heard" in sysi.lower() or "hear" in sysi.lower()


def test_decorate_with_audio_register_injects_preamble():
    client = MagicMock()
    client.models.generate_content.return_value = _fake_gemini_response("Hi.")
    decorate_chunk_with_audio(
        client, "Hi.", audio_bytes=b"A",
        register="calm sleepy bedtime", sleep=lambda _: None,
    )
    sysi = _get_attr_or_key(
        client.models.generate_content.call_args.kwargs["config"],
        "system_instruction",
    )
    assert "Register constraint" in sysi
    assert "calm sleepy bedtime" in sysi


def test_decorate_with_audio_passthrough_on_validation_fail():
    client = MagicMock()
    client.models.generate_content.return_value = _fake_gemini_response(
        "Greetings, earthlings."  # rewrite
    )
    out = decorate_chunk_with_audio(
        client, "Hello world.", audio_bytes=b"A", sleep=lambda _: None,
    )
    assert out.status == DecorateStatus.PASSTHROUGH
    assert out.text == "Hello world."
    assert "drift" in out.reason


def test_decorate_with_audio_passthrough_on_persistent_error():
    client = MagicMock()
    client.models.generate_content.side_effect = RuntimeError("boom")
    out = decorate_chunk_with_audio(
        client, "Hello world.", audio_bytes=b"A",
        sleep=lambda _: None, max_retries=2,
    )
    assert out.status == DecorateStatus.PASSTHROUGH
    assert out.text == "Hello world."


def test_decorate_with_audio_passthrough_on_empty_response():
    client = MagicMock()
    client.models.generate_content.return_value = _fake_gemini_response("")
    out = decorate_chunk_with_audio(
        client, "Hello.", audio_bytes=b"A",
        sleep=lambda _: None, max_retries=2,
    )
    assert out.status == DecorateStatus.PASSTHROUGH


def test_decorate_with_audio_passthrough_on_none_text():
    client = MagicMock()
    client.models.generate_content.return_value = _fake_gemini_response(None)
    out = decorate_chunk_with_audio(
        client, "Hello.", audio_bytes=b"A",
        sleep=lambda _: None, max_retries=2,
    )
    assert out.status == DecorateStatus.PASSTHROUGH


def test_build_contents_uses_real_sdk_types_when_available():
    """With google-genai importable, _build_contents must build real
    `types.Part` objects: a broken import would send the test-only dict
    shape, which Gemini rejects."""
    pytest.importorskip("google.genai")
    from google.genai import types  # type: ignore[import-not-found]

    from prose_decorate.audio import _build_contents

    contents = _build_contents("Hello.", b"AUDIO", "audio/mp3")
    assert all(isinstance(p, types.Part) for p in contents), (
        f"expected Part instances, got {[type(p).__name__ for p in contents]}"
    )


def test_build_config_uses_real_sdk_types_when_available():
    pytest.importorskip("google.genai")
    from google.genai import types  # type: ignore[import-not-found]

    from prose_decorate.audio import _build_config

    config = _build_config(register="", max_output_tokens=8192)
    assert isinstance(config, types.GenerateContentConfig)


def test_make_client_returns_genai_client_when_available(monkeypatch):
    pytest.importorskip("google.genai")
    from google import genai  # type: ignore[import-not-found]

    from prose_decorate.audio import make_client

    client = make_client("g-fake-key-for-construction-test")
    assert isinstance(client, genai.Client)


def _get_attr_or_key(obj, name):
    """`name` as attribute or dict key: the SDK builds config objects, while
    MagicMock-based tests may pass dicts."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _contains_bytes(structure, needle: bytes) -> bool:
    if isinstance(structure, (bytes, bytearray)):
        return bytes(structure) == needle
    if isinstance(structure, dict):
        return any(_contains_bytes(v, needle) for v in structure.values())
    if isinstance(structure, (list, tuple)):
        return any(_contains_bytes(v, needle) for v in structure)
    # SDK objects: check the attributes that can hold the bytes.
    for attr in ("data", "inline_data", "bytes_value"):
        if hasattr(structure, attr):
            if _contains_bytes(getattr(structure, attr), needle):
                return True
    return False


def _contains_substring(structure, needle: str) -> bool:
    if isinstance(structure, str):
        return needle in structure
    if isinstance(structure, dict):
        return any(_contains_substring(v, needle) for v in structure.values())
    if isinstance(structure, (list, tuple)):
        return any(_contains_substring(v, needle) for v in structure)
    for attr in ("text",):
        if hasattr(structure, attr):
            if _contains_substring(getattr(structure, attr), needle):
                return True
    return False
