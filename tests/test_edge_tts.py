"""Unit tests for scp_anons.edge_tts_engine."""

from __future__ import annotations

import subprocess
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import scp_anons.edge_tts_engine as edge_module
from scp_anons.edge_tts_engine import (
    EdgeTTSError,
    EdgeTTSSynthesizer,
    _encode_pcm_wav,
    decode_mp3_to_wav,
    is_edge_tts_available,
    list_edge_voices,
    resolve_edge_voice,
)


def test_list_and_resolve_edge_voices() -> None:
    """Curated Turkish and English Edge-TTS voices should be discoverable."""
    voices = list_edge_voices()
    assert len(voices) >= 2
    ahmet = resolve_edge_voice("tr-TR-AhmetNeural")
    assert ahmet.language == "tr-TR"
    assert ahmet.to_public_dict()["id"] == "tr-TR-AhmetNeural"

    with pytest.raises(FileNotFoundError):
        resolve_edge_voice("nonexistent-voice")


def test_encode_pcm_wav_handles_mono_and_stereo() -> None:
    """_encode_pcm_wav should accept both 1D mono and 2D stereo float arrays."""
    mono_wav = _encode_pcm_wav(np.zeros(240, dtype=np.float32), 24000)
    stereo_wav = _encode_pcm_wav(np.zeros((240, 2), dtype=np.float32), 24000)
    assert mono_wav.startswith(b"RIFF")
    assert stereo_wav.startswith(b"RIFF")


def test_decode_mp3_to_wav_fallback_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """decode_mp3_to_wav should reject empty input and fall back to ffmpeg."""
    with pytest.raises(EdgeTTSError, match="boş"):
        decode_mp3_to_wav(b"")

    sample_wav = _encode_pcm_wav(np.zeros(240, dtype=np.float32), 24000)

    def _fake_ffmpeg_ok(
        _cmd: list[str],
        input: bytes,
        capture_output: bool,
        check: bool,
    ) -> SimpleNamespace:
        assert input == b"FAKE_MP3"
        return SimpleNamespace(returncode=0, stdout=sample_wav, stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_ffmpeg_ok)
    assert decode_mp3_to_wav(b"FAKE_MP3") == sample_wav

    def _fake_ffmpeg_fail(
        _cmd: list[str],
        input: bytes,
        capture_output: bool,
        check: bool,
    ) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"bad mp3")

    monkeypatch.setattr(subprocess, "run", _fake_ffmpeg_fail)
    with pytest.raises(EdgeTTSError, match="bad mp3"):
        decode_mp3_to_wav(b"FAKE_MP3")


def test_edge_synthesizer_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    """EdgeTTSSynthesizer should validate inputs, stream MP3, and decode WAV."""
    synth = EdgeTTSSynthesizer()
    voice = resolve_edge_voice("tr-TR-AhmetNeural")

    with pytest.raises(ValueError, match="empty"):
        synth.synthesize_wav(voice, "   ")

    monkeypatch.setattr(edge_module.importlib.util, "find_spec", lambda _n: None)
    assert is_edge_tts_available() is False
    with pytest.raises(EdgeTTSError, match="uv sync"):
        synth.synthesize_wav(voice, "Dikkat.")

    monkeypatch.setattr(edge_module.importlib.util, "find_spec", lambda _n: object())
    assert is_edge_tts_available() is True

    class _FakeCommunicate:
        def __init__(
            self,
            text: str,
            voice: str,
            rate: str = "+0%",
            pitch: str = "+0Hz",
        ) -> None:
            self.text = text
            self.voice = voice
            self.rate = rate
            self.pitch = pitch

        async def stream(self) -> AsyncIterator[dict[str, Any]]:
            yield {"type": "WordBoundary", "data": b""}
            yield {"type": "audio", "data": b"CHUNK1"}
            yield {"type": "audio", "data": b"CHUNK2"}

    fake_mod = SimpleNamespace(Communicate=_FakeCommunicate)
    monkeypatch.setattr(edge_module, "_import_edge_tts", lambda: fake_mod)
    sample_wav = _encode_pcm_wav(np.zeros(240, dtype=np.float32), 24000)
    monkeypatch.setattr(
        edge_module,
        "decode_mp3_to_wav",
        lambda raw: sample_wav if raw == b"CHUNK1CHUNK2" else b"",
    )

    out = synth.synthesize_wav(voice, "Dikkat, test.", rate="-10%", pitch="-6Hz")
    assert out == sample_wav

    with pytest.raises(ValueError, match="rate"):
        synth.synthesize_wav(voice, "Test", rate="fast")
    with pytest.raises(ValueError, match="pitch"):
        synth.synthesize_wav(voice, "Test", pitch="deep")
