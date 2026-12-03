# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.5.0] - 2026-12-03

### Added
- **Yerleşik Pure-PyTorch RVC (STS) Motoru (`src/scp_anons/rvc_arch.py`, `src/scp_anons/rvc_engine.py`):** Harici sidecar konteyner olmadan doğrudan `uv run scp-anons` içinde çalışan RVC v1 (ContentVec `final_proj` 256-dim) ve v2 (768-dim) ses dönüştürme (`TTS → RVC → PA Efektleri`).
- Web arayüzünden doğrudan `.pth` (+ isteğe bağlı `.index`) RVC modeli yükleme (`POST /api/rvc/upload`, `GET /api/rvc/models`) ve açılır listeden seçme.
- **MTF Görev & Durum Anonsu şablonları (`mtf_briefing_tr`, `mtf_briefing_en`):** `{mtf_numarasi}`, `{kod_adi}`, `{gorev_alani}`, `{durum}` alanlarıyla dinamik TR/EN şablonlar.
- Frontend HTML/JS/CSS önbellek tutarsızlığını önleyen `Cache-Control: no-cache, must-revalidate` middleware'i.

## [2.4.0] - 2026-11-29

### Added
- **Türkçe Fonetik Telaffuz Sözlüğü (`src/scp_anons/pronunciation.py`):** `SCP → Es Si Pi`, `MTF → Em Ti Ef`, `Euclid → Yüklid`, `Alpha → Alfa`, `O5 → O Beş` vb. kurallarla tüm motorlarda doğru telaffuz + arayüzden kelime ekleme/silme (`GET/POST/DELETE /api/lexicon`).
- **Evrensel EasyEffects Hız (Tempo) ve Kalınlık (Pitch) DSP (`audio_dsp.py`):** Tüm 6 TTS motoru (XTTS-v2, Edge-TTS, Gemini, ElevenLabs, Piper, Kokoro) için bağımsız `speed` (`0.70x–1.35x`) ve `pitch_semitones` (`-6..+6` yarım ton) kontrolü.

## [2.3.0] - 2026-11-29

### Added
- **Gemini TTS (`gemini-2.5-flash-preview-tts`)** ve **ElevenLabs (`eleven_multilingual_v2`)** bulut motorları (`src/scp_anons/cloud_tts.py`) — stil/ton talimatı ve `.env` veya arayüzden API anahtarı desteği.
- **Edge-TTS hız (`rate`) ve ses kalınlığı (`pitch`) kontrolleri** (`-8%` / `-6Hz` varsayılan ciddi tesis anonsu ayarı).
- **Offline Coqui XTTS-v2 ses klonlama motoru (`src/scp_anons/xtts_engine.py`)** ve 6–10 saniyelik referans `.wav` yükleyici (`POST /api/xtts/upload`, `coqui-tts` + CPU `torchaudio` doğrudan `uv sync` ile kurulur).

## [2.2.0] - 2026-11-29

### Added
- **Microsoft Edge-TTS motoru (`src/scp_anons/edge_tts_engine.py`):** Ek model indirmeden yüksek kaliteli Türkçe (`tr-TR-AhmetNeural`, `tr-TR-EmelNeural`) ve İngilizce (US/UK) nöral sesler, mevcut A/B/C/D PA efektleri ve Dın-Dın / US EAS alarmlarıyla tam uyumlu.
- `Dockerfile` içine MP3→WAV yedek çözücüsü olarak `ffmpeg` eklendi.

## [2.1.0] - 2026-11-28

### Added
- **Giriş Sinyali / Alarm Seçici (`alarm_type`):** Mevcut normal tesis giriş sinyali (`intro_chime.wav` — dın-dın) yanına acil durumlar için Amerikan EAS çift tonlu alarmı (`assets/audio/alarm_us_eas.wav`, 853 + 960 Hz) ve sinyalsiz (`none`) seçeneği eklendi.

## [2.0.0] - 2026-11-28

### Removed
- **BREAKING:** Sabit 24 adet önceden kaydedilmiş anons WAV dosyası (`assets/audio/tr_*.wav`, `assets/audio/en_*.wav`) ve statik "Hazır Anons Bankası" kaldırıldı; yalnızca otantik tesis giriş sinyali (`intro_chime.wav`) korundu.

### Added
- **Dinamik Şablonlu Anons Oluşturucu (`src/scp_anons/templates.py`):** `{birim}`, `{bolge}`, `{scp}`, `{sektor}` gibi değişken alanlarla tek tıkla anons üretme, yeni şablon kaydetme ve silme (kopyala-yapıştır gerekmez).
- **Kayıtlı WAV Kütüphanesi (`src/scp_anons/library.py`):** Üretilen anonsları doğrudan kütüphaneye kaydetme, dışarıdan normal `.wav` yükleme, oynatma, indirme ve silme.

## [1.3.0] - 2026-11-28

### Added
- **Kokoro-82M** `.pt` ses vektörü (ör. `am_santa.pt`, `am_adam.pt`) desteği (`src/scp_anons/kokoro_tts.py`), `POST /api/kokoro/upload` ve `engine: "kokoro"` ile mevcut A/B/C/D PA efektleri + 205 ms giriş sinyali uyumluluğu.
- Web arayüzüne **Ses Motoru** seçici (`Piper TTS` / `Kokoro-82M`) ve JSON gerektirmeyen Kokoro `.pt` yükleme formu.
- `pyproject.toml` içine isteğe bağlı `kokoro` ekstra grubu (`uv sync --extra kokoro`).

### Fixed
- Piper `.onnx.json` yüklemelerinde `num_symbols` anahtarı doğrulanarak geçersiz yapılandırmalarda `500` yerine açıklayıcı `400` hatası dönmesi sağlandı.

## [1.2.0] - 2026-11-28

### Added
- Piper/VITS `.pt` ve `.ckpt` checkpoint dosyaları yüklendiğinde `piper.train.export_onnx` üzerinden otomatik `.onnx` dönüştürme (`src/scp_anons/converter.py`).
- `pyproject.toml` içine isteğe bağlı `convert` ekstra bağımlılık grubu (`uv sync --extra convert`).
- Web arayüzü model yükleyiciye `.pt` ve `.ckpt` desteği ve dönüştürme durum bildirimi.

## [1.1.0] - 2026-11-28

### Added
- Yerel Piper `.onnx` canlı anons stüdyosu (`src/scp_anons/`): FastAPI sunucusu, `.onnx` + `.onnx.json` model yükleme ve canlı ses sentezi.
- A/B/C/D tesis hoparlörü PA efekt motoru (`audio_dsp.py`) ve `assets/audio/intro_chime.wav` ile 205 ms örtüşmeli giriş sinyali miksajı.
- Tarayıcı arayüzünde **Piper ONNX Canlı Anons Stüdyosu** paneli (model yükleme, özel metin girişi, PA profili seçimi, canlı dinleme ve WAV indirme).
- `pyproject.toml`, `uv.lock` (Python `>=3.11`), `%90+` kapsamlı `pytest` test paketi ve `ruff`/`flake8`/`bandit`/`mypy` QA boru hattı.

## [1.0.0] - 2026-11-28

### Changed
- Monolitik `SCP_Anons_V6.html` (28 MB) modüler web projesi yapısına ayrıldı (`index.html`, `src/css/styles.css`, `src/js/data.js`, `src/js/app.js`).
- Gömülü 24 adet Base64 WAV kaydı `assets/audio/` altına gerçek `.wav` dosyaları olarak ayıklandı.

### Added
- `*.wav` dosyaları için Git LFS yapılandırması (`.gitattributes`).
- Hata yönetimi ve `?debug=true` hata ayıklama (debug) günlüğü desteği.
- Otomatik doğrulama testleri (`tests/test_project.py`) ve QA betiği (`scripts/run_qa.py`).
- GitLab CI (`.gitlab-ci.yml`) ve GitHub Actions (`.github/workflows/ci.yml`) iş akışları.
