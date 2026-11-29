"""Unit tests for scp_anons.xtts_engine."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import pytest

import scp_anons.xtts_engine as xtts_module
from scp_anons.xtts_engine import (
    XttsError,
    XttsSynthesizer,
    is_xtts_available,
    list_xtts_speakers,
    resolve_xtts_speaker,
    save_xtts_speaker,
)


def _make_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * 2205)
    return buf.getvalue()


def test_save_list_and_resolve_xtts_speakers(tmp_path: Path) -> None:
    """Reference WAV speakers should be saved, listed, and resolved cleanly."""
    assert list_xtts_speakers(tmp_path / "missing") == []
    wav = _make_wav()

    speaker = save_xtts_speaker(tmp_path, "commander.wav", wav, max_bytes=100000)
    assert speaker.id == "commander"
    assert "wav_path" not in speaker.to_public_dict()

    (tmp_path / "corrupt.wav").write_bytes(b"bad")
    assert [s.id for s in list_xtts_speakers(tmp_path)] == ["commander"]
    assert resolve_xtts_speaker(tmp_path, "commander").id == "commander"

    with pytest.raises(FileNotFoundError):
        resolve_xtts_speaker(tmp_path, "missing")
    with pytest.raises(ValueError, match="size limit"):
        save_xtts_speaker(tmp_path, "big.wav", wav, max_bytes=10)


def test_xtts_synthesizer_with_mocked_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """XttsSynthesizer should verify availability, cache model, and synthesize."""
    wav = _make_wav()
    speaker = save_xtts_speaker(tmp_path, "ref.wav", wav, max_bytes=100000)
    synth = XttsSynthesizer()

    with pytest.raises(ValueError, match="empty"):
        synth.synthesize_wav(speaker, "   ")

    monkeypatch.setattr(xtts_module.importlib.util, "find_spec", lambda _n: None)
    assert is_xtts_available() is False
    with pytest.raises(XttsError, match="uv sync"):
        synth.synthesize_wav(speaker, "Dikkat.")

    monkeypatch.setattr(xtts_module.importlib.util, "find_spec", lambda _n: object())
    assert is_xtts_available() is True

    loads = 0

    class _FakeTts:
        def __init__(self, model_name: str) -> None:
            nonlocal loads
            loads += 1
            assert "xtts_v2" in model_name

        def tts_to_file(
            self,
            text: str,
            speaker_wav: str,
            language: str,
            file_path: str,
        ) -> None:
            assert language == "tr"
            Path(file_path).write_bytes(wav)

    monkeypatch.setattr(xtts_module, "_import_xtts_cls", lambda: _FakeTts)

    out1 = synth.synthesize_wav(speaker, "Test bir.", language="tr")
    out2 = synth.synthesize_wav(speaker, "Test iki.", language="tr")
    assert out1.startswith(b"RIFF")
    assert out2.startswith(b"RIFF")
    assert loads == 1
