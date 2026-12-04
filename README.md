# Basketbol Şut Biyomekaniği ve Hareket Kimliklendirme

Türksat dijital yayın ve görüntü işleme akademi vizyonu çerçevesinde, hocanın sözlü yönlendirmeleri ([transcript-14654-full.txt](transcript-14654-full.txt), [transcript-14655-full.txt](transcript-14655-full.txt)) ve [Basketbol_Sut_Kimliklendirme_Proje_Rehberi.md](Basketbol_Sut_Kimliklendirme_Proje_Rehberi.md) rehberi üzerine kurulmuş **çok-ajanlı (multi-agent)** ve **öz-eleştirel** iskelet projesi.

## Proje Mimarisi

```text
Video -> MediaPipe 2D/3D Pose (.npz)
      -> NaN Doldurma + Savitzky-Golay + Zaman Normalizasyonu
      ├── DTW Baseline (Dirsek / Omuz / Diz Açıları)
      └── ST-GCN SkeletonEncoder + Batch-Hard Triplet Loss (+ Sentetik Y-Döndürme)
             -> Oturum-Bazlı Sızıntısız Cross-View Retrieval (Rank-1, mAP, Şans Seviyesi)
             -> Benzer Oyuncu Keşfi & Percentile Skor Kalibrasyonu
             -> Otomatik Öz-Eleştiri Denetçisi (Self-Critique Auditor)
```

## Klasör Yapısı

- `src/shot_id/pose/`: MediaPipe Pose ile `.npz` keypoint çıkarma ve sol/sağ el yatay ayna hizalaması
- `src/shot_id/features/`: Eklem açıları, NaN interpolasyonu, Savitzky-Golay filtresi, kemik uzunluğu normalizasyonu
- `src/shot_id/data/`: `metadata.csv` doğrulama, **oturum bazlı sızıntısız bölme**, sentetik Y-ekseni döndürme, PyTorch Dataset
- `src/shot_id/models/`: 13-eklemli `SkeletonEncoder` (ST-GCN benzeri) ve `batch_hard_triplet`
- `src/shot_id/eval/`: Çok kanallı DTW baseline, Rank-1/mAP/şans seviyesi, percentile kalibrasyon, benzer oyuncu arama
- `src/shot_id/pipelines/`: Eğitim ve DTW vs ST-GCN kıyaslama boru hatları
- `src/shot_id/agents/`: Programatik bilimsel öz-eleştiri denetçisi (`self_critique.py`)
- `.agents/skills/` & `AGENTS.md`: Çok-ajanlı çalışma kuralları ve zorunlu güncelleme öz-eleştirisi
- `docs/`: Hoca vizyonu hizalaması, Aşama 2 gait yol haritası, doğrulama listesi ve öz-eleştiri günlüğü
- `tests/`: Birim testleri (`pytest`)

## Hızlı Başlangıç

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

### Örnek Kullanım

1. **Tek videodan pose çıkarma:**
```bash
python -m shot_id.pose.extract ham_videolar/P01_S1_01.mp4 data/keypoints/P01_S1_01.npz
```

2. **Sentetik demo verisi ile DTW vs ST-GCN + Öz-Eleştiri testi:**
```bash
python -m shot_id.pipelines.benchmark --demo --epochs 20
```

3. **Gerçek veriyle kıyaslama:**
```bash
python -m shot_id.pipelines.benchmark --config configs/default.yaml --keypoints-dir data/keypoints --metadata data/metadata.csv
```

4. **Pose çıkarma:** Legacy Solutions API kurulumunda model varlığı gerekmez. Tasks-only kurulumunda (ör. önceki doğrulama kaydındaki MediaPipe 1.3.0 ortamı) uyumlu `.task` model dosyasını açıkça verin:
```bash
# Tasks API
python -m shot_id.pose.extract ham_videolar/P01_S1_01.mp4 data/keypoints/P01_S1_01.npz --model-asset /path/to/pose_landmarker.task
```

Model varlığı depoda tutulmaz. Gerçek çıkarım öncesi kurulu MediaPipe API'sini ve model varlığını çalışma ortamında doğrulayın.

## Etik ve KVKK Notu

- Ham videolar `.gitignore` ile engellenmiştir; depoya **asla** yüklenmez.
- Tüm oyuncular `P01`, `P02` gibi anonim kimlikler ve rıza kodu ile tutulur.
- Kalibrasyon yüzdeliği yetenek ölçüsü değil, **kinematik imza benzerliği kalibrasyon skorudur**.
