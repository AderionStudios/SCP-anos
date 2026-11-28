"""Discovery, validation, and safe upload management for Piper ONNX models."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

SAFE_STEM_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class VoiceModel:
    """Metadata describing an installed Piper ONNX voice model."""

    id: str
    name: str
    onnx_path: Path
    config_path: Path
    size_bytes: int
    language: str
    sample_rate: int

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize public fields safe to return over HTTP."""
        data = asdict(self)
        data.pop("onnx_path")
        data.pop("config_path")
        return data


def sanitize_model_stem(filename: str) -> str:
    """Extract and validate a safe model stem without path traversal."""
    base_name = Path(filename).name
    if base_name != filename:
        raise ValueError("Filename must not contain directory separators")

    if base_name.endswith(".onnx.json"):
        stem = base_name[: -len(".onnx.json")]
    elif base_name.endswith(".onnx"):
        stem = base_name[: -len(".onnx")]
    else:
        raise ValueError("Expected a .onnx or .onnx.json filename")

    if not stem or stem in {".", ".."} or not SAFE_STEM_PATTERN.match(stem):
        raise ValueError(f"Invalid model filename: {filename}")
    return stem


def read_model_metadata(config_path: Path) -> tuple[str, int]:
    """Read language code and sample rate from a Piper .onnx.json file."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Piper model config JSON must be an object")

    language_info = raw.get("language", {})
    language = "unknown"
    if isinstance(language_info, dict):
        language = str(
            language_info.get("code") or language_info.get("name_english") or "unknown"
        )
    elif isinstance(language_info, str):
        language = language_info

    audio_info = raw.get("audio", {})
    sample_rate = 22050
    if isinstance(audio_info, dict) and isinstance(audio_info.get("sample_rate"), int):
        sample_rate = int(audio_info["sample_rate"])

    return language, sample_rate


def build_display_name(stem: str) -> str:
    """Convert a model stem into a readable display label."""
    return stem.replace("_", " ").replace("-", " ")


def list_voice_models(models_dir: Path) -> list[VoiceModel]:
    """List all valid Piper .onnx + .onnx.json model pairs in models_dir."""
    if not models_dir.is_dir():
        return []

    models: list[VoiceModel] = []
    for onnx_path in sorted(models_dir.glob("*.onnx")):
        config_path = Path(f"{onnx_path}.json")
        if not config_path.is_file():
            LOGGER.warning("Skipping %s: missing matching .onnx.json", onnx_path.name)
            continue
        try:
            language, sample_rate = read_model_metadata(config_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            LOGGER.warning("Skipping %s: invalid config (%s)", onnx_path.name, exc)
            continue

        stem = onnx_path.stem
        models.append(
            VoiceModel(
                id=stem,
                name=build_display_name(stem),
                onnx_path=onnx_path,
                config_path=config_path,
                size_bytes=onnx_path.stat().st_size,
                language=language,
                sample_rate=sample_rate,
            )
        )
    return models


def resolve_voice_model(models_dir: Path, model_id: str) -> VoiceModel:
    """Find a single installed voice model by its ID."""
    for model in list_voice_models(models_dir):
        if model.id == model_id:
            return model
    raise FileNotFoundError(f"Voice model not found: {model_id}")


def save_uploaded_model(
    models_dir: Path,
    onnx_name: str,
    onnx_bytes: bytes,
    config_name: str,
    config_bytes: bytes,
    max_bytes: int,
) -> VoiceModel:
    """Validate and save an uploaded Piper .onnx + .onnx.json model pair."""
    if not onnx_name.endswith(".onnx"):
        raise ValueError("Model file must end with .onnx")
    if not config_name.endswith(".onnx.json"):
        raise ValueError("Config file must end with .onnx.json")

    onnx_stem = sanitize_model_stem(onnx_name)
    config_stem = sanitize_model_stem(config_name)
    if onnx_stem != config_stem:
        raise ValueError(
            "Model .onnx and .onnx.json filenames must share the same stem"
        )

    if not onnx_bytes:
        raise ValueError("Model .onnx file is empty")
    if len(onnx_bytes) > max_bytes:
        raise ValueError(f"Model file exceeds size limit ({max_bytes} bytes)")

    try:
        parsed_config = json.loads(config_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid .onnx.json file: {exc}") from exc
    if not isinstance(parsed_config, dict):
        raise ValueError("Config JSON root must be an object")

    models_dir.mkdir(parents=True, exist_ok=True)
    onnx_dest = models_dir / f"{onnx_stem}.onnx"
    config_dest = models_dir / f"{onnx_stem}.onnx.json"

    onnx_dest.write_bytes(onnx_bytes)
    config_dest.write_bytes(config_bytes)
    LOGGER.info("Saved Piper model '%s' (%d bytes)", onnx_stem, len(onnx_bytes))
    return resolve_voice_model(models_dir, onnx_stem)
