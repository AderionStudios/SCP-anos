"""Automatic Piper/VITS .pt and .ckpt checkpoint conversion to ONNX."""

from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys
from pathlib import Path

LOGGER = logging.getLogger(__name__)

CONVERTIBLE_EXTENSIONS = (".pt", ".ckpt")


class ConversionError(RuntimeError):
    """Raised when a PyTorch/Lightning checkpoint cannot be converted to ONNX."""


def is_convertible_extension(filename: str) -> bool:
    """Return True if filename has a supported checkpoint extension (.pt/.ckpt)."""
    lowered = filename.lower()
    return any(lowered.endswith(ext) for ext in CONVERTIBLE_EXTENSIONS)


def is_conversion_available() -> bool:
    """Return True when optional torch and lightning packages are installed."""
    has_torch = importlib.util.find_spec("torch") is not None
    has_lightning = importlib.util.find_spec("lightning") is not None
    return has_torch and has_lightning


def convert_checkpoint_to_onnx(
    checkpoint_path: Path,
    output_onnx_path: Path,
) -> Path:
    """Convert a Piper/VITS .pt or .ckpt checkpoint into an .onnx model file."""
    if not is_conversion_available():
        raise ConversionError(
            "Otomatik .pt/.ckpt dönüştürme için isteğe bağlı PyTorch bağımlılıkları "
            "kurulu değil. Kurmak için: uv sync --extra convert"
        )

    command = [
        sys.executable,
        "-m",
        "piper.train.export_onnx",
        "--checkpoint",
        str(checkpoint_path),
        "--output-file",
        str(output_onnx_path),
    ]
    LOGGER.info(
        "Converting checkpoint %s -> %s", checkpoint_path.name, output_onnx_path
    )
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "Unknown error").strip()
        tail = detail.splitlines()[-1] if detail else "Unknown error"
        raise ConversionError(
            f"Checkpoint .onnx formatına dönüştürülemedi (yalnızca Piper/VITS "
            f".pt/.ckpt modelleri desteklenir): {tail}"
        )

    if not output_onnx_path.is_file() or output_onnx_path.stat().st_size == 0:
        raise ConversionError(
            "Dönüştürme tamamlandı ancak geçerli .onnx dosyası oluşmadı."
        )

    LOGGER.info("Converted checkpoint to %s", output_onnx_path.name)
    return output_onnx_path
