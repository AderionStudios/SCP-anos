# SCP Anons — PA System V6 (Dinamik Şablonlu Anons Stüdyosu)

Foundation / PA Lab V6: Gerçek tesis anons sistemleri gibi **dinamik şablonlu (pattern)** anons üretimi, **Piper ONNX** & **Kokoro-82M** canlı ses sentezi, A/B/C/D hoparlör DSP efektleri ve yerel **WAV kütüphanesi** içeren uygulama.

## Özellikler

- **Dinamik Şablonlu Anons Oluşturucu:**
  - `Dikkat, dikkat. {birim} personeli {bolge} bölgesine giriş sağlamıştır.` gibi şablonlarda yalnızca `{birim}` (`Alpha-1` → `Omega-1`) veya `{bolge}` (`Sektör 3` → `Sektör 4`) alanlarını değiştirip kopyala-yapıştır yapmadan yeni anons üretin.
  - Kendi özel `{degisken}` şablonlarınızı oluşturun, kaydedin ve yönetin (`data/templates.json`).
- **Çift TTS Motoru:**
  - **Piper TTS (`.onnx` / `.pt` / `.ckpt`):** Türkçe (`tr_TR-fahrettin-medium`) ve İngilizce için yüksek hızlı çevrimdışı sentez.
  - **Kokoro-82M (`.pt`):** `am_santa.pt`, `am_adam.pt` gibi ses vektörleriyle doğal İngilizce / çoklu dil sentezi (JSON gerekmez).
- **PA Ses Profilleri & Giriş Sinyali:**
  - `A` (`dry`), `B` (`pa`, önerilen), `C` (`cassie`), `D` (`emergency`) tesis hoparlörü DSP efektleri ve `assets/audio/intro_chime.wav` ile 205 ms örtüşmeli otantik giriş sinyali.
- **Kayıtlı WAV Kütüphanesi (`assets/saved/`):**
  - Üretilen anonsları tek tıkla kütüphaneye kaydedin, dışarıdan normal `.wav` yükleyin, dinleyin, indirin veya silin.

## Kurulum ve Çalıştırma (Python 3.11+)

```bash
uv sync
uv run scp-anons
```

Ardından tarayıcıda **http://127.0.0.1:8000** adresini açın.

- Debug günlükleri için: `uv run scp-anons --debug`
- Farklı port için: `uv run scp-anons --port 8080`

## Docker / Podman & Cloudflare Tunnel (`cloud_public`) ile Çalıştırma

Bu `docker-compose.yml`, mevcut `cf-tunnel` konteynerinizin bulunduğu harici **`cloud_public`** ağına doğrudan bağlanacak şekilde ayarlanmıştır (`pal-clouddyy-stack` ile uyumlu).

```bash
# Eğer cloud_public ağı henüz yoksa bir kez oluşturun:
podman network create cloud_public

# Başlatın (Podman veya Docker):
podman compose up -d --build
# veya: docker compose up -d --build
```

- Yerel erişim: `http://127.0.0.1:8000`
- **Cloudflare Zero Trust (`flaouve.dev`):** Public Hostname servis hedefini **`http://scp-anons:8000`** yapmanız yeterlidir.

## Test ve QA

```bash
uv run pytest --cov=src/scp_anons --cov-report=term-missing --cov-fail-under=90
uv run python scripts/run_qa.py
```

## Lisans

Bu proje [Apache License 2.0](LICENSE) ile lisanslanmıştır.
