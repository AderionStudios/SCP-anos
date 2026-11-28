"""Unit tests for scp_anons.tts."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import pytest

import scp_anons.tts as tts_module
from scp_anons.models import VoiceModel
from scp_anons.tts import PiperSynthesizer


def _write_dummy_pcm(wav_file: wave.Wave_write) -> None:
    """Write minimal valid 16-bit PCM frames to a Wave_write handle."""
    wav_file.setnchannels(1)
    wav_file.setsampwidth(2)
    wav_file.setframerate(22050)
    wav_file.writeframes(b"\x00\x00" * 100)


class _ModernFakeVoice:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize_wav(self, text: str, wav_file: wave.Wave_write) -> None:
        self.calls.append(text)
        _write_dummy_pcm(wav_file)


class _LegacyFakeVoice:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize(self, text: str, wav_file: wave.Wave_write) -> None:
        self.calls.append(text)
        _write_dummy_pcm(wav_file)


def _dummy_model(tmp_path: Path) -> VoiceModel:
    return VoiceModel(
        id="fake_voice",
        name="fake voice",
        onnx_path=tmp_path / "fake_voice.onnx",
        config_path=tmp_path / "fake_voice.onnx.json",
        size_bytes=123,
        language="tr_TR",
        sample_rate=22050,
    )


def test_synthesizer_caches_loaded_voice_and_synthesizes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PiperSynthesizer should cache loaded models and output valid WAV bytes."""
    load_count = 0
    fake_voice = _ModernFakeVoice()

    class _FakePiperCls:
        @staticmethod
        def load(_onnx: str, config_path: str) -> Any:
            nonlocal load_count
            load_count += 1
            assert config_path.endswith(".onnx.json")
            return fake_voice

    monkeypatch.setattr(tts_module, "_import_piper_voice", lambda: _FakePiperCls)

    synth = PiperSynthesizer()
    model = _dummy_model(tmp_path)
    wav_one = synth.synthesize_wav(model, "Dikkat.")
    wav_two = synth.synthesize_wav(model, "Karantina.")

    assert load_count == 1
    assert wav_one.startswith(b"RIFF")
    assert wav_two.startswith(b"RIFF")
    assert fake_voice.calls == ["Dikkat.", "Karantina."]


def test_synthesizer_supports_legacy_api_and_rejects_empty_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy PiperVoice.synthesize must work and empty text must fail."""
    legacy_voice = _LegacyFakeVoice()

    class _LegacyPiperCls:
        @staticmethod
        def load(_onnx: str, config_path: str) -> Any:
            return legacy_voice

    monkeypatch.setattr(tts_module, "_import_piper_voice", lambda: _LegacyPiperCls)

    synth = PiperSynthesizer()
    model = _dummy_model(tmp_path)
    wav_bytes = synth.synthesize_wav(model, "Test")
    assert wav_bytes.startswith(b"RIFF")

    with pytest.raises(ValueError, match="empty"):
        synth.synthesize_wav(model, "   ")
