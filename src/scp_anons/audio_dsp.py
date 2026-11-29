"""Audio DSP effects for Foundation PA speaker profiles and chime mixing."""

from __future__ import annotations

import io
import logging
import subprocess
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
MIN_SPEED = 0.50
MAX_SPEED = 2.00
MIN_PITCH_SEMITONES = -12.0
MAX_PITCH_SEMITONES = 12.0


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


def _build_atempo_chain(tempo: float) -> str:
    """Build chained ffmpeg atempo filters supporting any tempo in [0.25, 4.0]."""
    factors: list[float] = []
    remaining = tempo
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    factors.append(remaining)
    return ",".join(f"atempo={factor:.6f}" for factor in factors)


def _run_ffmpeg_filter(
    wav_bytes: bytes,
    sample_rate: int,
    filter_graph: str,
) -> bytes | None:
    """Apply an ffmpeg audio filter graph to WAV bytes; return None on failure."""
    try:
        completed = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "wav",
                "-i",
                "pipe:0",
                "-af",
                filter_graph,
                "-f",
                "wav",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sample_rate),
                "-ac",
                "2",
                "pipe:1",
            ],
            input=wav_bytes,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if completed.returncode == 0 and completed.stdout.startswith(b"RIFF"):
        return completed.stdout
    return None


def apply_pitch_and_speed(
    samples: NDArray[np.float32],
    sample_rate: int,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
) -> NDArray[np.float32]:
    """Apply EasyEffects-style independent tempo (speed) and pitch shift."""
    if not MIN_SPEED <= speed <= MAX_SPEED:
        raise ValueError(f"Speed must be between {MIN_SPEED} and {MAX_SPEED}")
    if not MIN_PITCH_SEMITONES <= pitch_semitones <= MAX_PITCH_SEMITONES:
        raise ValueError(
            f"Pitch must be between {MIN_PITCH_SEMITONES} and {MAX_PITCH_SEMITONES}"
        )

    if abs(speed - 1.0) < 1e-4 and abs(pitch_semitones) < 1e-4:
        return samples

    pitch_ratio = 2.0 ** (pitch_semitones / 12.0)
    raw_wav = encode_wav_bytes(samples, sample_rate)

    # 1. Prefer ffmpeg RubberBand (same high-quality engine used by Linux EasyEffects).
    rubberband_graph = f"rubberband=pitch={pitch_ratio:.6f}:tempo={speed:.6f}"
    out_wav = _run_ffmpeg_filter(raw_wav, sample_rate, rubberband_graph)

    # 2. Fallback to ffmpeg asetrate + aresample + atempo (works on any ffmpeg build).
    if out_wav is None:
        shifted_rate = max(4000, int(round(sample_rate * pitch_ratio)))
        tempo_compensation = speed / pitch_ratio
        atempo_chain = _build_atempo_chain(tempo_compensation)
        fallback_graph = (
            f"asetrate={shifted_rate},aresample={sample_rate},{atempo_chain}"
        )
        out_wav = _run_ffmpeg_filter(raw_wav, sample_rate, fallback_graph)

    if out_wav is not None:
        decoded, _rate = decode_wav_bytes(out_wav)
        return ensure_stereo(decoded)

    # 3. Last-resort pure Python fallback if ffmpeg binary is unavailable.
    import librosa

    stereo = ensure_stereo(samples)
    channels: list[NDArray[np.float32]] = []
    for ch_idx in range(2):
        channel = np.ascontiguousarray(stereo[:, ch_idx], dtype=np.float32)
        if abs(speed - 1.0) >= 1e-4:
            channel = np.asarray(
                librosa.effects.time_stretch(channel, rate=speed),
                dtype=np.float32,
            )
        if abs(pitch_semitones) >= 1e-4:
            channel = np.asarray(
                librosa.effects.pitch_shift(
                    channel,
                    sr=sample_rate,
                    n_steps=pitch_semitones,
                ),
                dtype=np.float32,
            )
        channels.append(channel)

    min_len = min(ch.shape[0] for ch in channels)
    return np.column_stack((channels[0][:min_len], channels[1][:min_len])).astype(
        np.float32
    )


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
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
) -> bytes:
    """Process raw TTS speech WAV with pitch/speed, PA profile, and optional alarm."""
    speech_samples, src_rate = decode_wav_bytes(speech_wav)
    speech_resampled = resample_audio(speech_samples, src_rate, TARGET_SAMPLE_RATE)
    speech_shaped = apply_pitch_and_speed(
        speech_resampled,
        TARGET_SAMPLE_RATE,
        speed=speed,
        pitch_semitones=pitch_semitones,
    )
    processed_speech = apply_pa_profile(speech_shaped, TARGET_SAMPLE_RATE, profile)

    final_audio = processed_speech
    if chime_path is not None and chime_path.is_file():
        chime_samples, chime_rate = decode_wav_bytes(chime_path.read_bytes())
        chime_resampled = resample_audio(chime_samples, chime_rate, TARGET_SAMPLE_RATE)
        final_audio = mix_with_chime(
            chime_resampled, processed_speech, TARGET_SAMPLE_RATE
        )
        LOGGER.debug("Mixed announcement with intro chime: %s", chime_path.name)

    return encode_wav_bytes(final_audio, TARGET_SAMPLE_RATE)
