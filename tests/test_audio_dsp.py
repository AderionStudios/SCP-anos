"""Unit and integration tests for scp_anons.audio_dsp."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pytest

from scp_anons.audio_dsp import (
    TARGET_SAMPLE_RATE,
    VALID_PROFILES,
    apply_bandpass,
    apply_pa_profile,
    apply_pitch_and_speed,
    apply_room_echo,
    apply_soft_clip,
    decode_wav_bytes,
    encode_wav_bytes,
    ensure_stereo,
    mix_with_chime,
    normalize_peak,
    process_announcement,
    resample_audio,
)


def _make_sine_wav(
    sample_rate: int = 22050,
    duration_s: float = 0.25,
    channels: int = 1,
    freq_hz: float = 440.0,
) -> bytes:
    """Generate a deterministic 16-bit PCM sine wave WAV in memory."""
    t = np.linspace(0.0, duration_s, int(sample_rate * duration_s), endpoint=False)
    mono = (0.5 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    pcm = (mono * 32767.0).astype("<i2")
    if channels == 2:
        pcm = np.column_stack((pcm, pcm)).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_decode_and_encode_wav_roundtrip() -> None:
    """Decoding and re-encoding should preserve stereo 16-bit WAV properties."""
    wav_bytes = _make_sine_wav(sample_rate=22050, channels=1)
    samples, rate = decode_wav_bytes(wav_bytes)
    assert rate == 22050
    assert samples.shape[1] == 1

    encoded = encode_wav_bytes(samples, rate)
    decoded_stereo, out_rate = decode_wav_bytes(encoded)
    assert out_rate == 22050
    assert decoded_stereo.shape[1] == 2


def test_decode_rejects_non_16bit_wav() -> None:
    """8-bit WAV input must raise a ValueError."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(1)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x80" * 100)
    with pytest.raises(ValueError, match="16-bit"):
        decode_wav_bytes(buf.getvalue())


def test_ensure_stereo_handles_1d_mono_and_stereo() -> None:
    """ensure_stereo should normalize 1D, mono 2D, and stereo 2D inputs."""
    arr_1d = np.zeros(10, dtype=np.float32)
    arr_mono = np.zeros((10, 1), dtype=np.float32)
    arr_stereo = np.zeros((10, 2), dtype=np.float32)
    assert ensure_stereo(arr_1d).shape == (10, 2)
    assert ensure_stereo(arr_mono).shape == (10, 2)
    assert ensure_stereo(arr_stereo).shape == (10, 2)


def test_resample_audio_changes_length() -> None:
    """Resampling from 16 kHz to 22.05 kHz should scale frame count."""
    samples = np.zeros((1600, 2), dtype=np.float32)
    same = resample_audio(samples, 22050, 22050)
    assert same.shape == samples.shape
    up = resample_audio(samples, 16000, 22050)
    assert abs(up.shape[0] - 2205) <= 2


def test_dsp_building_blocks() -> None:
    """Bandpass, soft clip, room echo, and peak normalization must run cleanly."""
    t = np.linspace(0.0, 0.2, 4410, endpoint=False)
    stereo = ensure_stereo(np.sin(2.0 * np.pi * 800.0 * t).astype(np.float32))

    filtered = apply_bandpass(stereo, 22050, 300.0, 3000.0)
    assert filtered.shape == stereo.shape

    unchanged = apply_soft_clip(filtered, 1.0)
    assert np.allclose(unchanged, filtered)
    saturated = apply_soft_clip(filtered, 2.0)
    assert float(np.max(np.abs(saturated))) <= 1.05

    no_echo = apply_room_echo(saturated, 22050, (), ())
    assert no_echo.shape == saturated.shape
    echoed = apply_room_echo(saturated, 22050, (25.0, 60.0), (0.3, 0.15))
    assert echoed.shape[0] > saturated.shape[0]

    normed = normalize_peak(echoed, 0.9)
    assert abs(float(np.max(np.abs(normed))) - 0.9) < 1e-4

    silent = np.zeros((100, 2), dtype=np.float32)
    assert np.all(normalize_peak(silent, 0.9) == 0.0)


@pytest.mark.parametrize("profile", VALID_PROFILES)
def test_apply_pa_profile_all_presets(profile: str) -> None:
    """Every documented PA profile should produce valid stereo audio."""
    samples = ensure_stereo(np.full(2205, 0.2, dtype=np.float32))
    out = apply_pa_profile(samples, TARGET_SAMPLE_RATE, profile)
    assert out.shape[1] == 2
    assert out.shape[0] >= samples.shape[0]


def test_apply_pa_profile_rejects_unknown_name() -> None:
    """Unknown profile name must raise ValueError."""
    samples = ensure_stereo(np.zeros(100, dtype=np.float32))
    with pytest.raises(ValueError, match="Unknown audio profile"):
        apply_pa_profile(samples, TARGET_SAMPLE_RATE, "invalid")


def test_mix_with_chime_and_process_announcement(tmp_path: Path) -> None:
    """End-to-end processing with and without intro chime should produce valid WAV."""
    speech_wav = _make_sine_wav(sample_rate=16000, duration_s=0.3, freq_hz=500.0)
    chime_wav = _make_sine_wav(sample_rate=22050, duration_s=0.4, freq_hz=880.0)
    chime_path = tmp_path / "intro_chime.wav"
    chime_path.write_bytes(chime_wav)

    no_chime_out = process_announcement(speech_wav, "pa", chime_path=None)
    with_chime_out = process_announcement(speech_wav, "pa", chime_path=chime_path)

    s_no, rate_no = decode_wav_bytes(no_chime_out)
    s_yes, rate_yes = decode_wav_bytes(with_chime_out)
    assert rate_no == TARGET_SAMPLE_RATE
    assert rate_yes == TARGET_SAMPLE_RATE
    assert s_yes.shape[0] > s_no.shape[0]

    mixed = mix_with_chime(s_no[:2000], s_no[:2000], TARGET_SAMPLE_RATE, overlap_ms=50)
    assert mixed.shape[1] == 2


def test_apply_pitch_and_speed_universal_dsp() -> None:
    """Universal tempo and pitch shifting should work cleanly and validate bounds."""
    t = np.linspace(0.0, 0.3, 6615, endpoint=False)
    stereo = ensure_stereo((0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32))

    noop = apply_pitch_and_speed(stereo, TARGET_SAMPLE_RATE, 1.0, 0.0)
    assert np.allclose(noop, stereo)

    shifted = apply_pitch_and_speed(stereo, TARGET_SAMPLE_RATE, 1.25, -4.0)
    assert shifted.shape[1] == 2
    assert shifted.shape[0] < stereo.shape[0]

    with pytest.raises(ValueError, match="Speed"):
        apply_pitch_and_speed(stereo, TARGET_SAMPLE_RATE, 3.0, 0.0)
    with pytest.raises(ValueError, match="Pitch"):
        apply_pitch_and_speed(stereo, TARGET_SAMPLE_RATE, 1.0, 15.0)
