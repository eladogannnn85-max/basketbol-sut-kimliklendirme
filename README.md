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

## Şut İnceleyici için yerel aktarım

İzinli bir serbest atış klibini ve yerel PoseLandmarker `.task` dosyasını kullan. Sol atış için `--shooting-hand L` ver. Üretilen JSON'u ve kaynak videoyu Shotlab'daki **Yerel video ve pose dosyası aç** alanında birlikte seç. Tarayıcı video özetini, görüntü boyutunu ve kare zamanını doğrular.

```bash
python -m shot_id.pose.review ham_videolar/P01_S1_01.mp4 outputs/P01_S1_01-review.json --clip-id P01_S1_01 --shooting-hand R --model-asset pose_landmarker_full.task --pose-npz outputs/P01_S1_01.npz
```

JSON görüntü koordinatlarını piksel cinsinden, eksik noktaları `null` olarak taşır. `t_ms` zamanları sıfırdan başlar. Video okuyucu kaynak zamanı veremediğinde tahmin edilen kareler `fallback_frames` içinde belirtilir. Açıların kaynağı MediaPipe world koordinatlarıdır. İşlenmiş iskelet, sol el için kanonik aynalama ve yapılandırmaya göre sabit uzunlukta yeniden örnekleme kullanır. Uzun pose boşluğunda ham kareler incelenebilir ve 13 eklem görünümünde kalite hatası gösterilir. Video ve JSON yerel kalır.

YOLO-Pose'u eklemek için `pip install -e ".[pose-yolo]"` çalıştır ve yukarıdaki komuta elindeki COCO-17 pose ağırlığıyla `--yolo-model /yerel/yol/model-pose.pt` ekle. Birden fazla kişi varsa JSON'daki `seen_track_ids` listesini incele ve `--track-id N` ile yeniden üret. Seçili takip kaybolduğunda kare eksik olarak işaretlenir. İki panel aynı decode edilen kareyi ve eşleşen 13 noktayı kullanır. Sporcu eşlemesi ortak noktaların konumuna dayanır ve belirsiz kareleri işaretler.

[Shotlab](https://basketbol-sut-deneyleri.frizzycoast17.chatgpt.site) · [MediaPipe PoseLandmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) · [Ultralytics Pose](https://docs.ultralytics.com/tasks/pose/)

## Deney kaydını dışa aktar

Gerçek koşu için `--keypoints-dir` ve `--metadata` birlikte gerekir. Sentetik koşuyu `--demo` ile seç. `--report-json` ile oluşan koşu dosyasını **Deneyler** sekmesinde aç. `--source-ref` değerine kendi koşu günlüğünün bağlantısını ver. `--demo-review` sentetik örneklerin ve ST-GCN embedding sıralamasının gösterim dosyasını üretir.

```bash
python -m shot_id.pipelines.benchmark --demo --epochs 5 --run-ablation --code-ref "$(git rev-parse HEAD)" --source-ref "KOŞU_KAYDI_URL" --report-json outputs/deney.json --demo-review outputs/demo.json
```

## Antrenör uyumu pilotu

Başka sporcuların şutlarını antrenör puanlarıyla karşılaştırmak için [pilot veri düzeni ve komutlarına](data/human_alignment/README.md) bak. Modül tüm-klip DTW skorları üretebilir ve sabit aday havuzunda yöntemleri nDCG@5, Spearman ve antrenörler arası Kendall τ-b ile raporlar.

## SPL gerçek 3B serbest atış aktarımı

SPL serbest atış JSON'larını yerel `.npz` dosyalarına dönüştürüp 13 eklemli iskeleti, üç açı kanalını ve iki anatomik tarafın DTW mesafesini incele. Komutlar, eklem eşlemesi ve gerçek kayıt doğrulaması [SPL aktarım belgesinde](docs/SPL_FREE_THROW.md) yer alır.
