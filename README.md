# SCP Anons — PA System V6

Foundation / PA Lab V6: Çevrimdışı 24 WAV anons bankası ve yerel **Piper `.onnx` Canlı Anons Stüdyosu** içeren modüler web & Python uygulaması.

## Özellikler

- **Hazır Anons Bankası:** Türkçe (Fahrettin) / English (Ryan) — 24 çevrimdışı WAV kaydı.
- **Piper ONNX Canlı Stüdyosu:**
  - Tarayıcıdan yeni `.onnx` + `.onnx.json` Piper ses modelleri yükleme (veya doğrudan `models/` klasörüne kopyalama).
  - İstediğiniz özel anons metnini canlı sentezleyip WAV olarak dinleme ve indirme.
- **PA Ses Profilleri (Hazır + Canlı DSP):**
  - `A` (`dry`) — Hafif eşleştirme
  - `B` (`pa`, önerilen) — Sinyalle uyumlu tesis hoparlörü
  - `C` (`cassie`) — Koyu metalik tesis hoparlörü
  - `D` (`emergency`) — Dar bant acil durum
- **Giriş Sinyali:** `assets/audio/intro_chime.wav` ile 205 ms örtüşmeli otantik tesis anons sinyali.

## Kurulum ve Çalıştırma (Python 3.11+)

```bash
uv sync --python 3.11
uv run scp-anons
```

Ardından tarayıcıda **http://127.0.0.1:8000** adresini açın.

- Debug günlükleri için: `uv run scp-anons --debug`
- Farklı port için: `uv run scp-anons --port 8080`

## Yeni `.onnx` Ses Modeli Ekleme

Piper TTS ses modellerini [rhasspy/piper-voices (Hugging Face)](https://huggingface.co/rhasspy/piper-voices) üzerinden indirebilirsiniz (ör. `tr_TR-fahrettin-medium.onnx` + `tr_TR-fahrettin-medium.onnx.json` veya `tr_TR-dfki-medium`).

İki yöntemden birini kullanabilirsiniz:
1. **Web Arayüzünden:** `PIPER ONNX CANLI ANONS STÜDYOSU` bölümündeki **Model Yükle / Dönüştür** formundan `.onnx` (veya Piper/VITS `.pt` / `.ckpt`) ile eşleşen `.onnx.json` / `.json` dosyasını seçip yükleyin.
2. **Klasöre Kopyalayarak:** `.onnx` ve `.onnx.json` dosyalarını aynı adla `models/` klasörüne koyup sayfayı yenileyin.

> **`.pt` / `.ckpt` Otomatik Dönüştürme:** Yüklediğiniz dosya `.pt` veya `.ckpt` (Piper/VITS checkpoint) ise sunucu otomatik olarak `.onnx` formatına çevirir. Bu özelliği etkinleştirmek için isteğe bağlı PyTorch bağımlılıklarını bir kez kurun:
> ```bash
> uv sync --extra convert
> ```

## Test ve QA

```bash
uv run pytest --cov=src/scp_anons --cov-report=term-missing --cov-fail-under=90
uv run python scripts/run_qa.py
```

## Git LFS Notu

`*.wav` ve `*.onnx` dosyaları `.gitattributes` ile Git LFS tarafından takip edilir. İlk kullanım öncesi yerel repoda `git lfs install` çalıştırın.

## Lisans

Bu proje [Apache License 2.0](LICENSE) ile lisanslanmıştır.
