"""FastAPI web server for SCP Anons PA System V6 (Modular Templates & TTS Studio)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from scp_anons import __version__
from scp_anons.audio_dsp import VALID_PROFILES, process_announcement
from scp_anons.config import DEFAULT_MAX_UPLOAD_BYTES, AppPaths, get_default_paths
from scp_anons.converter import ConversionError, is_conversion_available
from scp_anons.edge_tts_engine import (
    EdgeTTSError,
    EdgeTTSSynthesizer,
    is_edge_tts_available,
    list_edge_voices,
    resolve_edge_voice,
)
from scp_anons.kokoro_tts import (
    KokoroError,
    KokoroSynthesizer,
    is_kokoro_available,
    list_kokoro_voices,
    resolve_kokoro_voice,
    save_kokoro_voice,
)
from scp_anons.library import (
    delete_saved_wav,
    list_saved_wavs,
    resolve_saved_wav,
    save_wav_to_library,
)
from scp_anons.models import (
    list_voice_models,
    resolve_voice_model,
    save_or_convert_uploaded_model,
)
from scp_anons.templates import delete_template, load_templates, save_template
from scp_anons.tts import PiperSynthesizer

LOGGER = logging.getLogger(__name__)


class SynthesizeRequest(BaseModel):
    """Request payload for live Piper, Kokoro, or Edge-TTS synthesis."""

    engine: Literal["piper", "kokoro", "edge"] = Field(default="piper")
    model_id: str = Field(..., min_length=1, max_length=128)
    text: str = Field(..., min_length=1, max_length=2000)
    profile: str = Field(default="pa")
    include_chime: bool = Field(default=True)
    alarm_type: Literal["none", "chime", "us_eas", "emergency"] | None = Field(
        default=None
    )
    save_name: str | None = Field(default=None, max_length=96)


class TemplateRequest(BaseModel):
    """Request payload to create or update an announcement pattern template."""

    id: str | None = Field(default=None, max_length=64)
    name: str = Field(..., min_length=1, max_length=120)
    language: str = Field(default="tr", max_length=16)
    pattern: str = Field(..., min_length=1, max_length=2000)
    defaults: dict[str, str] = Field(default_factory=dict)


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
    kokoro_synthesizer: KokoroSynthesizer | None = None,
    edge_synthesizer: EdgeTTSSynthesizer | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create and configure the SCP Anons FastAPI application."""
    resolved_paths = paths or get_default_paths()
    piper_engine = synthesizer or PiperSynthesizer()
    kokoro_engine = kokoro_synthesizer or KokoroSynthesizer()
    edge_engine = edge_synthesizer or EdgeTTSSynthesizer()

    app = FastAPI(title="SCP Anons PA System V6", version=__version__)

    @app.get("/api/health")
    def health_check() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "checkpoint_conversion": is_conversion_available(),
            "kokoro_available": is_kokoro_available(),
            "edge_tts_available": is_edge_tts_available(),
        }

    @app.get("/api/models")
    def get_models() -> dict[str, list[dict[str, Any]]]:
        piper_models = list_voice_models(resolved_paths.models_dir)
        kokoro_voices = list_kokoro_voices(resolved_paths.resolved_kokoro_dir())
        edge_voices = list_edge_voices()
        return {
            "models": [model.to_public_dict() for model in piper_models],
            "kokoro_voices": [voice.to_public_dict() for voice in kokoro_voices],
            "edge_voices": [voice.to_public_dict() for voice in edge_voices],
        }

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

    @app.post("/api/kokoro/upload", status_code=201)
    async def upload_kokoro_voice(
        pt_file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        data = await pt_file.read()
        try:
            saved = save_kokoro_voice(
                kokoro_dir=resolved_paths.resolved_kokoro_dir(),
                filename=pt_file.filename or "",
                data=data,
                max_bytes=max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"voice": saved.to_public_dict()}

    @app.get("/api/templates")
    def get_templates() -> dict[str, list[dict[str, Any]]]:
        items = load_templates(resolved_paths.resolved_templates_path())
        return {"templates": [item.to_public_dict() for item in items]}

    @app.post("/api/templates", status_code=201)
    def upsert_template(request: TemplateRequest) -> dict[str, Any]:
        try:
            saved = save_template(
                templates_path=resolved_paths.resolved_templates_path(),
                template_id=request.id,
                name=request.name,
                language=request.language,
                pattern=request.pattern,
                defaults=request.defaults,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"template": saved.to_public_dict()}

    @app.delete("/api/templates/{template_id}", status_code=204)
    def remove_template(template_id: str) -> Response:
        try:
            delete_template(resolved_paths.resolved_templates_path(), template_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(status_code=204)

    @app.get("/api/library")
    def get_library() -> dict[str, list[dict[str, Any]]]:
        items = list_saved_wavs(resolved_paths.resolved_saved_dir())
        return {"items": [item.to_public_dict() for item in items]}

    @app.post("/api/library/upload", status_code=201)
    async def upload_library_wav(
        wav_file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        wav_bytes = await wav_file.read()
        try:
            saved = save_wav_to_library(
                saved_dir=resolved_paths.resolved_saved_dir(),
                name=wav_file.filename or "",
                wav_bytes=wav_bytes,
                max_bytes=max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"item": saved.to_public_dict()}

    @app.get("/api/library/{wav_id}")
    def download_library_wav(wav_id: str) -> FileResponse:
        try:
            wav_path = resolve_saved_wav(resolved_paths.resolved_saved_dir(), wav_id)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(wav_path, media_type="audio/wav", filename=wav_path.name)

    @app.delete("/api/library/{wav_id}", status_code=204)
    def remove_library_wav(wav_id: str) -> Response:
        try:
            delete_saved_wav(resolved_paths.resolved_saved_dir(), wav_id)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(status_code=204)

    @app.post("/api/synthesize")
    def synthesize_announcement(request: SynthesizeRequest) -> Response:
        if request.profile not in VALID_PROFILES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid profile '{request.profile}'.",
            )

        try:
            if request.engine == "kokoro":
                voice = resolve_kokoro_voice(
                    resolved_paths.resolved_kokoro_dir(),
                    request.model_id,
                )
                raw_wav = kokoro_engine.synthesize_wav(voice, request.text)
                model_label = voice.id
            elif request.engine == "edge":
                edge_voice = resolve_edge_voice(request.model_id)
                raw_wav = edge_engine.synthesize_wav(edge_voice, request.text)
                model_label = edge_voice.id
            else:
                model = resolve_voice_model(
                    resolved_paths.models_dir,
                    request.model_id,
                )
                raw_wav = piper_engine.synthesize_wav(model, request.text)
                model_label = model.id

            resolved_alarm = (
                request.alarm_type
                if request.alarm_type is not None
                else ("chime" if request.include_chime else "none")
            )
            chime_path = resolved_paths.resolved_alarm_path(resolved_alarm)

            processed_wav = process_announcement(
                speech_wav=raw_wav,
                profile=request.profile,
                chime_path=chime_path,
            )

            if request.save_name and request.save_name.strip():
                save_wav_to_library(
                    saved_dir=resolved_paths.resolved_saved_dir(),
                    name=request.save_name.strip(),
                    wav_bytes=processed_wav,
                    max_bytes=max_upload_bytes,
                )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (KokoroError, EdgeTTSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            LOGGER.exception("TTS synthesis failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        filename = f"V6_{request.engine}_{model_label}_{request.profile}.wav"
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
