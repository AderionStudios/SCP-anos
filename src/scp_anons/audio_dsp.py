"""Audio DSP effects for Foundation PA speaker profiles and chime mixing."""

from __future__ import annotations

import io
import logging
import wave
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, resample_poly, sosfilt

LOGGER = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 22050
OVERLAP_MS = 205
VALID_PROFILES = ("dry", "pa", "cassie", "emergency")


@dataclass(frozen=True)
class ProfileParams:
    """Acoustic filter and saturation settings for a PA effect profile."""

    low_hz: float
    high_hz: float
    drive: float
    delays_ms: tuple[float, ...]
    decays: tuple[float, ...]
    target_peak: float


PROFILE_PRESETS: dict[str, ProfileParams] = {
    "dry": ProfileParams(
        low_hz=110.0,
        high_hz=8000.0,
        drive=1.05,
        delays_ms=(),
        decays=(),
        target_peak=0.90,
    ),
    "pa": ProfileParams(
        low_hz=220.0,
        high_hz=4800.0,
        drive=1.35,
        delays_ms=(32.0, 71.0, 128.0),
        decays=(0.24, 0.14, 0.08),
        target_peak=0.92,
    ),
    "cassie": ProfileParams(
        low_hz=260.0,
        high_hz=3400.0,
        drive=1.75,
        delays_ms=(18.0, 47.0, 95.0, 165.0),
        decays=(0.30, 0.22, 0.14, 0.09),
        target_peak=0.92,
    ),
    "emergency": ProfileParams(
        low_hz=420.0,
        high_hz=2400.0,
        drive=2.40,
        delays_ms=(28.0, 64.0),
        decays=(0.20, 0.11),
        target_peak=0.94,
    ),
}


def decode_wav_bytes(wav_bytes: bytes) -> tuple[NDArray[np.float32], int]:
    """Decode 16-bit PCM WAV bytes into a float32 array in [-1.0, 1.0]."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        raw_frames = wav_file.readframes(wav_file.getnframes())

    if sample_width != 2:
        raise ValueError(
            f"Only 16-bit PCM WAV is supported, got {sample_width * 8}-bit"
        )

    pcm = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels == 1:
        return pcm.reshape(-1, 1), sample_rate
    return pcm.reshape(-1, channels), sample_rate


def encode_wav_bytes(samples: NDArray[np.float32], sample_rate: int) -> bytes:
    """Encode a float32 stereo/mono array into 16-bit PCM WAV bytes."""
    stereo = ensure_stereo(samples)
    clipped = np.clip(stereo, -1.0, 1.0)
    pcm_int16 = (clipped * 32767.0).astype("<i2")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_int16.tobytes())
    return buffer.getvalue()


def ensure_stereo(samples: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert mono or multi-channel audio array to 2-channel stereo."""
    if samples.ndim == 1:
        return np.column_stack((samples, samples)).astype(np.float32)
    if samples.shape[1] == 1:
        return np.repeat(samples, 2, axis=1).astype(np.float32)
    return samples[:, :2].astype(np.float32)


def resample_audio(
    samples: NDArray[np.float32],
    src_rate: int,
    dst_rate: int,
) -> NDArray[np.float32]:
    """Resample audio frames cleanly using polyphase filtering."""
    if src_rate == dst_rate:
        return samples.astype(np.float32)
    divisor = gcd(src_rate, dst_rate)
    up = dst_rate // divisor
    down = src_rate // divisor
    resampled = resample_poly(samples, up, down, axis=0)
    return np.asarray(resampled, dtype=np.float32)


def apply_bandpass(
    samples: NDArray[np.float32],
    sample_rate: int,
    low_hz: float,
    high_hz: float,
) -> NDArray[np.float32]:
    """Apply a 4th-order Butterworth bandpass filter."""
    nyquist = sample_rate * 0.5
    low_norm = max(0.001, min(low_hz / nyquist, 0.95))
    high_norm = max(low_norm + 0.01, min(high_hz / nyquist, 0.99))
    sos = butter(4, [low_norm, high_norm], btype="bandpass", output="sos")
    filtered = sosfilt(sos, samples, axis=0)
    return np.asarray(filtered, dtype=np.float32)


def apply_soft_clip(samples: NDArray[np.float32], drive: float) -> NDArray[np.float32]:
    """Apply gentle tanh loudspeaker saturation."""
    if drive <= 1.0:
        return samples
    driven = np.tanh(samples * drive) / np.tanh(drive)
    return np.asarray(driven, dtype=np.float32)


def apply_room_echo(
    samples: NDArray[np.float32],
    sample_rate: int,
    delays_ms: tuple[float, ...],
    decays: tuple[float, ...],
) -> NDArray[np.float32]:
    """Add multi-tap stereo hallway reflections with slight L/R offset."""
    if not delays_ms:
        return samples

    max_delay = int(max(delays_ms) * sample_rate / 1000.0) + 64
    output = np.zeros(
        (samples.shape[0] + max_delay, samples.shape[1]), dtype=np.float32
    )
    output[: samples.shape[0]] += samples

    for tap_idx, (delay_ms, decay) in enumerate(zip(delays_ms, decays, strict=True)):
        base_offset = int(delay_ms * sample_rate / 1000.0)
        lr_spread = (tap_idx + 1) * 7
        left_start = base_offset
        right_start = base_offset + lr_spread
        end_left = left_start + samples.shape[0]
        end_right = right_start + samples.shape[0]

        output[left_start:end_left, 0] += samples[:, 0] * decay
        output[right_start:end_right, 1] += samples[:, 1] * decay

    return output


def normalize_peak(
    samples: NDArray[np.float32],
    target_peak: float = 0.92,
) -> NDArray[np.float32]:
    """Scale audio so its maximum amplitude matches target_peak."""
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= 1e-6:
        return samples
    return np.asarray(samples * (target_peak / peak), dtype=np.float32)


def apply_pa_profile(
    samples: NDArray[np.float32],
    sample_rate: int,
    profile: str,
) -> NDArray[np.float32]:
    """Apply the selected PA acoustic profile (dry, pa, cassie, emergency)."""
    if profile not in PROFILE_PRESETS:
        raise ValueError(f"Unknown audio profile: {profile}")

    params = PROFILE_PRESETS[profile]
    stereo = ensure_stereo(samples)
    filtered = apply_bandpass(stereo, sample_rate, params.low_hz, params.high_hz)
    saturated = apply_soft_clip(filtered, params.drive)
    reverbed = apply_room_echo(
        saturated,
        sample_rate,
        params.delays_ms,
        params.decays,
    )
    return normalize_peak(reverbed, params.target_peak)


def mix_with_chime(
    chime: NDArray[np.float32],
    speech: NDArray[np.float32],
    sample_rate: int,
    overlap_ms: int = OVERLAP_MS,
) -> NDArray[np.float32]:
    """Overlay speech onto the end of the intro chime with overlap_ms overlap."""
    chime_stereo = ensure_stereo(chime)
    speech_stereo = ensure_stereo(speech)
    overlap_frames = min(
        int(overlap_ms * sample_rate / 1000.0),
        chime_stereo.shape[0],
    )
    speech_start = max(0, chime_stereo.shape[0] - overlap_frames)
    total_frames = max(chime_stereo.shape[0], speech_start + speech_stereo.shape[0])

    mixed = np.zeros((total_frames, 2), dtype=np.float32)
    mixed[: chime_stereo.shape[0]] += chime_stereo
    mixed[speech_start : speech_start + speech_stereo.shape[0]] += speech_stereo
    return normalize_peak(mixed, 0.94)


def process_announcement(
    speech_wav: bytes,
    profile: str,
    chime_path: Path | None = None,
) -> bytes:
    """Process raw Piper speech WAV into a stereo PA announcement WAV."""
    speech_samples, src_rate = decode_wav_bytes(speech_wav)
    speech_resampled = resample_audio(speech_samples, src_rate, TARGET_SAMPLE_RATE)
    processed_speech = apply_pa_profile(speech_resampled, TARGET_SAMPLE_RATE, profile)

    final_audio = processed_speech
    if chime_path is not None and chime_path.is_file():
        chime_samples, chime_rate = decode_wav_bytes(chime_path.read_bytes())
        chime_resampled = resample_audio(chime_samples, chime_rate, TARGET_SAMPLE_RATE)
        final_audio = mix_with_chime(
            chime_resampled, processed_speech, TARGET_SAMPLE_RATE
        )
        LOGGER.debug("Mixed announcement with intro chime: %s", chime_path.name)

    return encode_wav_bytes(final_audio, TARGET_SAMPLE_RATE)
