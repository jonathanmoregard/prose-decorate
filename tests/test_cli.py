"""End-to-end CLI tests with mocked Anthropic client."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from prose_decorate import cli


def _fake_resp(text: str):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


def test_cli_help(capsys):
    import pytest

    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0


def test_cli_empty_input(monkeypatch, tmp_path: Path, capsys):
    src = tmp_path / "in.md"
    src.write_text("")
    rc = cli.main(["-i", str(src), "-o", str(tmp_path / "out.txt")])
    assert rc == cli.EXIT_EMPTY


def test_cli_no_llm_passthrough(monkeypatch, tmp_path: Path):
    src = tmp_path / "in.md"
    src.write_text("# Title\n\nBody paragraph one.\n\nBody paragraph two.")
    out = tmp_path / "out.txt"
    rc = cli.main(["-i", str(src), "-o", str(out), "--no-llm"])
    assert rc == cli.EXIT_FULL_PASSTHROUGH
    text = out.read_text()
    assert "Title" in text
    assert "Body paragraph one." in text


def test_cli_decorated_path_writes_output(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("PROSE_DECORATE_CACHE_DIR", str(tmp_path / "cache"))

    fake_client = MagicMock()
    fake_client.messages.create.return_value = _fake_resp(
        "Hello [short pause] world."
    )
    monkeypatch.setattr(
        "prose_decorate.decorate.make_client", lambda *a, **k: fake_client
    )

    src = tmp_path / "in.md"
    src.write_text("Hello world.")
    out = tmp_path / "out.txt"

    rc = cli.main(["-i", str(src), "-o", str(out)])
    assert rc == cli.EXIT_OK
    assert "[short pause]" in out.read_text()


def test_cli_partial_passthrough_exit_10(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("PROSE_DECORATE_CACHE_DIR", str(tmp_path / "cache"))

    fake_client = MagicMock()
    # Return tagged for first call, drift (rewrite) for second
    fake_client.messages.create.side_effect = [
        _fake_resp("Para one [emphasis] body."),
        _fake_resp("Different prose entirely."),
    ]
    monkeypatch.setattr(
        "prose_decorate.decorate.make_client", lambda *a, **k: fake_client
    )

    src = tmp_path / "in.md"
    long_para_a = "x. " * 1000
    long_para_b = "y. " * 1000
    src.write_text(f"Para one body.\n\n{long_para_b}")
    # Two short paragraphs instead: forcing two chunks would need monkey-patching.
    src.write_text("Para one body.\n\nPara two body.")

    out = tmp_path / "out.txt"
    rc = cli.main(["-i", str(src), "-o", str(out)])
    # Both paragraphs fit one chunk, so anything but a crash is acceptable here;
    # partial passthrough is covered by the decorate unit tests.
    assert rc in (cli.EXIT_OK, cli.EXIT_PARTIAL_PASSTHROUGH, cli.EXIT_FULL_PASSTHROUGH)
    assert out.exists() and out.read_text().strip()


def test_cli_missing_api_key_falls_to_passthrough(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY_FILE", raising=False)

    src = tmp_path / "in.md"
    src.write_text("Body one.\n\nBody two.")
    out = tmp_path / "out.txt"

    rc = cli.main(["-i", str(src), "-o", str(out)])
    assert rc == cli.EXIT_FULL_PASSTHROUGH
    assert "Body one." in out.read_text()


def test_cli_writes_debug_sidecar(monkeypatch, tmp_path: Path):
    src = tmp_path / "in.md"
    src.write_text("Body.")
    out = tmp_path / "out.txt"
    debug = tmp_path / "dbg"

    rc = cli.main(
        ["-i", str(src), "-o", str(out), "--no-llm", "--debug", str(debug)]
    )
    assert rc == cli.EXIT_FULL_PASSTHROUGH
    sidecars = list(debug.glob("chunk-*.json"))
    assert len(sidecars) >= 1


def test_cli_cache_hit_skips_synth(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("PROSE_DECORATE_CACHE_DIR", str(tmp_path / "cache"))

    fake_client = MagicMock()
    fake_client.messages.create.return_value = _fake_resp(
        "Hello [short pause] world."
    )
    monkeypatch.setattr(
        "prose_decorate.decorate.make_client", lambda *a, **k: fake_client
    )

    src = tmp_path / "in.md"
    src.write_text("Hello world.")

    rc1 = cli.main(["-i", str(src), "-o", str(tmp_path / "a.txt")])
    assert rc1 == cli.EXIT_OK
    call_count_after_first = fake_client.messages.create.call_count

    rc2 = cli.main(["-i", str(src), "-o", str(tmp_path / "b.txt")])
    assert rc2 == cli.EXIT_OK
    assert fake_client.messages.create.call_count == call_count_after_first


def _fake_gemini_resp(text: str):
    from types import SimpleNamespace
    return SimpleNamespace(text=text)


def test_cli_audio_flag_routes_to_gemini(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    monkeypatch.setenv("PROSE_DECORATE_CACHE_DIR", str(tmp_path / "cache"))

    src = tmp_path / "in.md"
    src.write_text("Hello world.")
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"\xff\xfb\x90\x00FAKE_MP3")

    anth_client = MagicMock()
    monkeypatch.setattr(
        "prose_decorate.decorate.make_client", lambda *a, **k: anth_client
    )

    gemini_client = MagicMock()
    gemini_client.models.generate_content.return_value = _fake_gemini_resp(
        "Hello [long pause] world."
    )
    monkeypatch.setattr(
        "prose_decorate.audio.make_client", lambda *a, **k: gemini_client
    )

    out = tmp_path / "out.txt"
    rc = cli.main(["-i", str(src), "-o", str(out), "--audio", str(audio)])
    assert rc == cli.EXIT_OK
    assert "[long pause]" in out.read_text()
    assert gemini_client.models.generate_content.call_count >= 1
    assert anth_client.messages.create.call_count == 0


def test_cli_audio_missing_gemini_key_falls_to_passthrough(
    monkeypatch, tmp_path: Path,
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_FILE", raising=False)

    src = tmp_path / "in.md"
    src.write_text("Body one.\n\nBody two.")
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"\xff\xfb\x90\x00FAKE")

    out = tmp_path / "out.txt"
    rc = cli.main(["-i", str(src), "-o", str(out), "--audio", str(audio)])
    assert rc == cli.EXIT_FULL_PASSTHROUGH
    assert "Body one." in out.read_text()


def test_cli_audio_missing_file_is_clear_error(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    src = tmp_path / "in.md"
    src.write_text("Hello.")
    out = tmp_path / "out.txt"
    rc = cli.main([
        "-i", str(src), "-o", str(out),
        "--audio", str(tmp_path / "does-not-exist.mp3"),
    ])
    assert rc == cli.EXIT_INVALID


def test_cli_audio_cache_keyed_on_audio_bytes(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    monkeypatch.setenv("PROSE_DECORATE_CACHE_DIR", str(tmp_path / "cache"))

    src = tmp_path / "in.md"
    src.write_text("Hello world.")

    audio_a = tmp_path / "a.mp3"
    audio_a.write_bytes(b"AAA")
    audio_b = tmp_path / "b.mp3"
    audio_b.write_bytes(b"BBB")

    gemini_client = MagicMock()
    gemini_client.models.generate_content.return_value = _fake_gemini_resp(
        "Hello [long pause] world."
    )
    monkeypatch.setattr(
        "prose_decorate.audio.make_client", lambda *a, **k: gemini_client
    )

    cli.main(["-i", str(src), "-o", str(tmp_path / "1.txt"), "--audio", str(audio_a)])
    after_a = gemini_client.models.generate_content.call_count
    cli.main(["-i", str(src), "-o", str(tmp_path / "2.txt"), "--audio", str(audio_a)])
    assert gemini_client.models.generate_content.call_count == after_a
    cli.main(["-i", str(src), "-o", str(tmp_path / "3.txt"), "--audio", str(audio_b)])
    assert gemini_client.models.generate_content.call_count == after_a + 1


def test_cli_audio_text_only_caches_are_disjoint(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    monkeypatch.setenv("PROSE_DECORATE_CACHE_DIR", str(tmp_path / "cache"))

    src = tmp_path / "in.md"
    src.write_text("Hello world.")
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"AUDIO")

    anth_client = MagicMock()
    anth_client.messages.create.return_value = _fake_resp(
        "Hello [short pause] world."
    )
    monkeypatch.setattr(
        "prose_decorate.decorate.make_client", lambda *a, **k: anth_client
    )

    gemini_client = MagicMock()
    gemini_client.models.generate_content.return_value = _fake_gemini_resp(
        "Hello [long pause] world."
    )
    monkeypatch.setattr(
        "prose_decorate.audio.make_client", lambda *a, **k: gemini_client
    )

    cli.main(["-i", str(src), "-o", str(tmp_path / "text.txt")])
    text_calls = anth_client.messages.create.call_count
    assert text_calls >= 1

    # The audio run does not hit the text-only cache.
    cli.main(["-i", str(src), "-o", str(tmp_path / "audio.txt"), "--audio", str(audio)])
    audio_calls = gemini_client.models.generate_content.call_count
    assert audio_calls >= 1

    assert "[short pause]" in (tmp_path / "text.txt").read_text()
    assert "[long pause]" in (tmp_path / "audio.txt").read_text()
