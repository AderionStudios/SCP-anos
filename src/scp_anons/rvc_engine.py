"""Built-in pure-PyTorch RVC (STS) voice conversion engine."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F  # noqa: N812

from scp_anons.audio_dsp import (
    decode_wav_bytes,
    encode_wav_bytes,
    resample_audio,
)
from scp_anons.rvc_arch import RvcSynthesizer
from scp_anons.rvc_client import MAX_RVC_PITCH, MIN_RVC_PITCH, RvcError

LOGGER = logging.getLogger(__name__)

CONTENTVEC_MODEL_ID = "lengyue233/content-vec-best"
HUBERT_SAMPLE_RATE = 16000
HOP_LENGTH = 160


def extract_f0_yin(
    audio_16k: np.ndarray,
    pitch_shift: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract coarse (1..255) and continuous F0 contours via librosa.yin."""
    import librosa

    f0 = librosa.yin(
        audio_16k.astype(np.float32),
        fmin=50.0,
        fmax=1100.0,
        sr=HUBERT_SAMPLE_RATE,
        frame_length=1024,
        hop_length=HOP_LENGTH,
    )
    f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)
    f0[f0 < 55.0] = 0.0
    if pitch_shift != 0:
        f0 = f0 * (2.0 ** (pitch_shift / 12.0))

    f0_min = 50.0
    f0_max = 1100.0
    f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)

    f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
    nonzero = f0_mel > 0
    f0_mel[nonzero] = (f0_mel[nonzero] - f0_mel_min) * 254.0 / (
        f0_mel_max - f0_mel_min
    ) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    f0_coarse = np.rint(f0_mel).astype(np.int64)
    return f0_coarse, f0.astype(np.float32)


def _load_rvc_checkpoint(
    pth_path: Path,
) -> tuple[RvcSynthesizer, str, bool, int]:
    """Load an RVC .pth checkpoint into RvcSynthesizer."""
    cpt: dict[str, Any] = torch.load(
        str(pth_path),
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(cpt, dict) or "weight" not in cpt or "config" not in cpt:
        raise RvcError(f"Geçersiz RVC .pth dosyası: {pth_path.name}")

    config = list(cpt["config"])
    emb_phone_w = cpt["weight"].get("enc_p.emb_phone.weight")
    if emb_phone_w is not None and hasattr(emb_phone_w, "shape"):
        version = "v2" if int(emb_phone_w.shape[1]) == 768 else "v1"
    else:
        version = str(cpt.get("version", "v1"))
    f0 = bool(cpt.get("f0", 1))
    sr = int(config[-1])

    model = RvcSynthesizer(config=config, version=version, f0=f0)
    model.load_state_dict(cpt["weight"], strict=False)
    model.strip_weight_norm()
    model.eval()
    return model, version, f0, sr


class BuiltinRvcEngine:
    """In-process RVC voice converter running directly inside scp-anons."""

    def __init__(self) -> None:
        self._hubert: Any = None
        self._models: dict[Path, tuple[RvcSynthesizer, str, bool, int]] = {}

    def _get_hubert(self) -> Any:
        """Lazy-load and cache the HuggingFace ContentVec/HuBERT encoder."""
        if self._hubert is not None:
            return self._hubert

        from torch import nn
        from transformers import HubertConfig, HubertModel

        class _HubertModelWithFinalProj(HubertModel):
            """ContentVec HuBERT model exposing the 768->256 RVC v1 projection."""

            def __init__(self, config: HubertConfig) -> None:
                super().__init__(config)
                self.final_proj = nn.Linear(
                    config.hidden_size, config.classifier_proj_size
                )

        LOGGER.info("Loading ContentVec/HuBERT encoder (%s)...", CONTENTVEC_MODEL_ID)
        model = _HubertModelWithFinalProj.from_pretrained(  # nosec B615
            CONTENTVEC_MODEL_ID,
            revision="main",
        )
        model.eval()
        self._hubert = model
        return model

    def _get_rvc_model(self, pth_path: Path) -> tuple[RvcSynthesizer, str, bool, int]:
        """Load and cache an RVC .pth generator model."""
        cached = self._models.get(pth_path)
        if cached is not None:
            return cached
        loaded = _load_rvc_checkpoint(pth_path)
        self._models[pth_path] = loaded
        return loaded

    def convert_wav(
        self,
        wav_bytes: bytes,
        pth_path: Path,
        pitch_shift: int = 0,
    ) -> bytes:
        """Convert TTS WAV bytes into the target RVC speaker's voice."""
        if not wav_bytes:
            raise ValueError("Input WAV bytes for RVC must not be empty")
        if not MIN_RVC_PITCH <= pitch_shift <= MAX_RVC_PITCH:
            raise ValueError(
                f"RVC pitch must be between {MIN_RVC_PITCH} and {MAX_RVC_PITCH}"
            )
        if not pth_path.is_file():
            raise FileNotFoundError(f"RVC model not found: {pth_path}")

        samples, src_rate = decode_wav_bytes(wav_bytes)
        mono = samples.mean(axis=1, keepdims=True)
        audio_16k = resample_audio(mono, src_rate, HUBERT_SAMPLE_RATE).reshape(-1)
        if audio_16k.size < 320:
            return wav_bytes

        model, version, use_f0, target_sr = self._get_rvc_model(pth_path)
        hubert = self._get_hubert()

        with torch.no_grad():
            feats_in = torch.from_numpy(audio_16k).float().unsqueeze(0)
            out_dict = hubert(feats_in, output_hidden_states=True)
            if version == "v1" and hasattr(out_dict, "hidden_states"):
                feats = out_dict.hidden_states[9]
                if hasattr(hubert, "final_proj"):
                    feats = hubert.final_proj(feats)
            else:
                feats = out_dict.last_hidden_state

            # Upsample 50 Hz HuBERT features 2x -> 100 Hz to match 160-hop F0.
            feats = F.interpolate(
                feats.permute(0, 2, 1),
                scale_factor=2.0,
                mode="nearest",
            ).permute(0, 2, 1)

            n_frames = feats.shape[1]
            pitch_t: torch.Tensor | None = None
            pitchf_t: torch.Tensor | None = None
            if use_f0:
                f0_coarse, f0_val = extract_f0_yin(audio_16k, pitch_shift=pitch_shift)
                min_len = min(n_frames, f0_coarse.shape[0])
                feats = feats[:, :min_len, :]
                n_frames = min_len
                pitch_t = torch.from_numpy(f0_coarse[:n_frames]).long().unsqueeze(0)
                pitchf_t = torch.from_numpy(f0_val[:n_frames]).float().unsqueeze(0)

            lengths = torch.LongTensor([n_frames])
            sid = torch.LongTensor([0])
            converted = model.infer(feats, lengths, pitch_t, pitchf_t, sid)
            audio_out = converted[0, 0].cpu().numpy().astype(np.float32)

        return encode_wav_bytes(audio_out, target_sr)
