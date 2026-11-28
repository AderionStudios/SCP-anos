# SCP Anons — PA System V6

Foundation / PA Lab V6: Çevrimdışı WAV ses bankası içeren modüler, web tabanlı anons sistemi.

## Özellikler

- **Diller:** Türkçe (Fahrettin) / English (Ryan)
- **Olaylar:** Muhafaza ihlali, Vardiya anonsu, Elektrik kesintisi
- **Ses Profilleri:**
  - `A` — Hafif eşleştirme (`dry`)
  - `B` — Sinyalle uyumlu tesis hoparlörü (`pa`, önerilen)
  - `C` — Koyu metalik tesis hoparlörü (`cassie`)
  - `D` — Dar bant acil durum (`emergency`)
- **Kayıt:** `assets/audio/` altında 24 adet çevrimdışı WAV kaydı ve WAV indirme desteği

## Proje Yapısı

```text
SCP-Anons/
├── index.html              # Ana arayüz
├── src/
│   ├── css/
│   │   └── styles.css      # Arayüz stilleri
│   └── js/
│       ├── data.js         # Yapılandırma ve anons metinleri
│       └── app.js          # Arayüz ve ses oynatma mantığı
├── assets/
│   └── audio/              # 24 adet WAV ses dosyası (Git LFS)
├── scripts/
│   └── run_qa.py           # QA ve test çalıştırıcı
├── tests/
│   └── test_project.py     # Yapı ve WAV bütünlük testleri
├── .gitattributes          # *.wav için Git LFS kuralı
├── .gitlab-ci.yml          # GitLab CI yapılandırması
└── .github/workflows/      # GitHub Actions yapılandırması
```

## Kullanım

1. `index.html` dosyasını doğrudan modern bir tarayıcıda açabilir veya yerel bir sunucu ile servis edebilirsiniz:
   ```bash
   python3 -m http.server 8000
   ```
2. Ayrıntılı hata ayıklama günlükleri (debug) için tarayıcı adresine `?debug=true` ekleyin veya konsoldan `localStorage.setItem("scp_anons_debug", "true")` çalıştırın.

## Test ve QA

Tüm kod hijyeni ve WAV bütünlük testlerini çalıştırmak için:

```bash
python3 scripts/run_qa.py
```

## Git LFS Notu

`assets/audio/*.wav` dosyaları `.gitattributes` üzerinden Git LFS ile takip edilir. Depoyu klonladıktan veya ilk commit öncesinde yerel makinede bir kez `git lfs install` komutunun çalıştırılmış olması gerekir.
