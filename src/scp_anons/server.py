"""FastAPI web server for SCP Anons PA System V6 and Piper ONNX Studio."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from scp_anons import __version__
from scp_anons.audio_dsp import VALID_PROFILES, process_announcement
from scp_anons.config import DEFAULT_MAX_UPLOAD_BYTES, AppPaths, get_default_paths
from scp_anons.converter import ConversionError, is_conversion_available
from scp_anons.models import (
    list_voice_models,
    resolve_voice_model,
    save_or_convert_uploaded_model,
)
from scp_anons.tts import PiperSynthesizer

LOGGER = logging.getLogger(__name__)


class SynthesizeRequest(BaseModel):
    """Request payload for live Piper TTS synthesis."""

    model_id: str = Field(..., min_length=1, max_length=128)
    text: str = Field(..., min_length=1, max_length=2000)
    profile: str = Field(default="pa")
    include_chime: bool = Field(default=True)


def _mount_static_assets(app: FastAPI, project_root: Path) -> None:
    """Mount frontend static folders when present on disk."""
    src_dir = project_root / "src"
    assets_dir = project_root / "assets"
    if src_dir.is_dir():
        app.mount("/src", StaticFiles(directory=str(src_dir)), name="src")
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")


def create_app(
    paths: AppPaths | None = None,
    synthesizer: PiperSynthesizer | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create and configure the SCP Anons FastAPI application."""
    resolved_paths = paths or get_default_paths()
    tts_engine = synthesizer or PiperSynthesizer()

    app = FastAPI(title="SCP Anons PA System V6", version=__version__)

    @app.get("/api/health")
    def health_check() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "checkpoint_conversion": is_conversion_available(),
        }

    @app.get("/api/models")
    def get_models() -> dict[str, list[dict[str, Any]]]:
        models = list_voice_models(resolved_paths.models_dir)
        return {"models": [model.to_public_dict() for model in models]}

    @app.post("/api/models/upload", status_code=201)
    async def upload_model(
        onnx_file: Annotated[UploadFile, File(...)],
        config_file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        model_bytes = await onnx_file.read()
        config_bytes = await config_file.read()
        try:
            saved, converted = save_or_convert_uploaded_model(
                models_dir=resolved_paths.models_dir,
                model_name=onnx_file.filename or "",
                model_bytes=model_bytes,
                config_name=config_file.filename or "",
                config_bytes=config_bytes,
                max_bytes=max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ConversionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"model": saved.to_public_dict(), "converted": converted}

    @app.post("/api/synthesize")
    def synthesize_announcement(request: SynthesizeRequest) -> Response:
        if request.profile not in VALID_PROFILES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid profile '{request.profile}'.",
            )
        try:
            model = resolve_voice_model(resolved_paths.models_dir, request.model_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        try:
            raw_wav = tts_engine.synthesize_wav(model, request.text)
            chime_path = resolved_paths.chime_path if request.include_chime else None
            processed_wav = process_announcement(
                speech_wav=raw_wav,
                profile=request.profile,
                chime_path=chime_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            LOGGER.exception("TTS synthesis failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        filename = f"V6_custom_{model.id}_{request.profile}.wav"
        return Response(
            content=processed_wav,
            media_type="audio/wav",
            headers={"Content-Disposition": f'inline; filename="{filename}"'},
        )

    @app.get("/")
    def serve_index() -> FileResponse:
        index_path = resolved_paths.project_root / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="index.html not found")
        return FileResponse(index_path)

    _mount_static_assets(app, resolved_paths.project_root)
    return app
