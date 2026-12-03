"""HTTP client for an optional external RVC (STS) voice conversion sidecar."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import httpx

LOGGER = logging.getLogger(__name__)

RVC_TIMEOUT_SECONDS = 90.0
MIN_RVC_PITCH = -12
MAX_RVC_PITCH = 12
SAFE_RVC_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


class RvcError(RuntimeError):
    """Raised when RVC sidecar conversion fails or is misconfigured."""


def get_rvc_api_url(override_url: str | None = None) -> str:
    """Resolve and validate the RVC sidecar base URL."""
    raw = (override_url or os.environ.get("RVC_API_URL") or "").strip().rstrip("/")
    if not raw:
        return ""
    if not raw.startswith(("http://", "https://")):
        raise ValueError("RVC_API_URL must start with http:// or https://")
    return raw


def is_rvc_configured(override_url: str | None = None) -> bool:
    """Return True when a valid RVC_API_URL is configured."""
    try:
        return bool(get_rvc_api_url(override_url))
    except ValueError:
        return False


def sanitize_rvc_stem(filename: str) -> str:
    """Validate and return a safe RVC model stem from a .pth or .index filename."""
    base = Path(filename).name
    if base != filename:
        raise ValueError("Filename must not contain directory separators")
    lowered = base.lower()
    if lowered.endswith(".pth"):
        stem = base[:-4]
    elif lowered.endswith(".index"):
        stem = base[:-6]
    else:
        raise ValueError("Expected a .pth or .index filename")
    if not stem or stem in {".", ".."} or not SAFE_RVC_NAME.match(stem):
        raise ValueError(f"Invalid RVC filename: {filename}")
    return stem


def list_local_rvc_models(rvc_dir: Path) -> list[str]:
    """List uploaded RVC .pth model names stored in rvc_dir."""
    if not rvc_dir.is_dir():
        return []
    found: set[str] = set()
    for pth_file in sorted(rvc_dir.rglob("*.pth")):
        found.add(pth_file.stem)
    return sorted(found)


def resolve_local_rvc_model(rvc_dir: Path, model_name: str) -> Path:
    """Resolve an uploaded RVC .pth file path by model name."""
    cleaned = model_name.strip()
    if not cleaned:
        raise ValueError("RVC model name must not be empty")
    for pth_file in sorted(rvc_dir.rglob("*.pth")):
        if pth_file.stem == cleaned:
            return pth_file
    raise FileNotFoundError(f"RVC model not found: {model_name}")


def save_rvc_model(
    rvc_dir: Path,
    pth_name: str,
    pth_bytes: bytes,
    max_bytes: int,
    index_name: str | None = None,
    index_bytes: bytes | None = None,
) -> dict[str, object]:
    """Validate and save an uploaded RVC .pth (and optional .index) model."""
    if not pth_name.lower().endswith(".pth"):
        raise ValueError("RVC model file must end with .pth")
    stem = sanitize_rvc_stem(pth_name)
    if not pth_bytes:
        raise ValueError("RVC .pth file is empty")
    if len(pth_bytes) > max_bytes:
        raise ValueError(f"RVC .pth file exceeds size limit ({max_bytes} bytes)")

    model_dir = rvc_dir / stem
    model_dir.mkdir(parents=True, exist_ok=True)
    pth_dest = model_dir / f"{stem}.pth"
    pth_dest.write_bytes(pth_bytes)

    has_index = False
    if index_name and index_bytes:
        if not index_name.lower().endswith(".index"):
            raise ValueError("Optional RVC index file must end with .index")
        sanitize_rvc_stem(index_name)
        (model_dir / f"{stem}.index").write_bytes(index_bytes)
        has_index = True

    LOGGER.info(
        "Saved RVC model '%s' (%d bytes, index=%s)", stem, len(pth_bytes), has_index
    )
    return {"id": stem, "size_bytes": len(pth_bytes), "has_index": has_index}


def list_rvc_models(api_url: str | None = None) -> list[str]:
    """Fetch available RVC model names from the sidecar, returning [] if offline."""
    resolved_url = get_rvc_api_url(api_url)
    if not resolved_url:
        return []
    try:
        response = httpx.get(f"{resolved_url}/models", timeout=5.0)
        if response.status_code != 200:
            return []
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return []

    raw_models = payload.get("models", []) if isinstance(payload, dict) else []
    return [str(item) for item in raw_models if str(item).strip()]


class RvcClient:
    """Client that pipes synthesized TTS WAV audio through an RVC sidecar."""

    def convert_wav(
        self,
        wav_bytes: bytes,
        model_name: str,
        pitch_shift: int = 0,
        api_url: str | None = None,
    ) -> bytes:
        """Send WAV bytes to the RVC sidecar and return converted WAV bytes."""
        if not wav_bytes:
            raise ValueError("Input WAV bytes for RVC must not be empty")
        cleaned_model = model_name.strip()
        if not cleaned_model:
            raise ValueError("RVC model name must not be empty")
        if not MIN_RVC_PITCH <= pitch_shift <= MAX_RVC_PITCH:
            raise ValueError(
                f"RVC pitch must be between {MIN_RVC_PITCH} and {MAX_RVC_PITCH}"
            )

        resolved_url = get_rvc_api_url(api_url)
        if not resolved_url:
            raise RvcError(
                "RVC sidecar adresi tanımlı değil (arayüzden RVC URL girin veya "
                "RVC_API_URL ortam değişkenini ayarlayın)."
            )

        endpoint = f"{resolved_url}/convert"
        LOGGER.info(
            "Converting TTS audio via RVC sidecar '%s' (model=%s, pitch=%d)",
            endpoint,
            cleaned_model,
            pitch_shift,
        )
        try:
            response = httpx.post(
                endpoint,
                files={"audio": ("speech.wav", wav_bytes, "audio/wav")},
                data={
                    "model_name": cleaned_model,
                    "pitch_shift": str(pitch_shift),
                },
                timeout=RVC_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as exc:
            raise RvcError(f"RVC sidecar bağlantı hatası: {exc}") from exc

        if response.status_code >= 400:
            raise RvcError(
                f"RVC sidecar hatası (HTTP {response.status_code}): "
                f"{response.text[:240]}"
            )
        if not response.content.startswith(b"RIFF"):
            raise RvcError("RVC sidecar geçerli bir WAV çıktısı döndürmedi.")
        return response.content
