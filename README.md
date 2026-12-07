# ShotLab

[![Python CI](https://github.com/eladogannnn85-max/basketbol-sut-kimliklendirme/actions/workflows/python-ci.yml/badge.svg?branch=main)](https://github.com/eladogannnn85-max/basketbol-sut-kimliklendirme/actions/workflows/python-ci.yml)

Basketbol serbest atışlarını 3B iskelet ve eklem açıları üzerinden inceleyen bir araştırma projesi. ShotLab yerel videodan poz çıkarır, şutları kinematik benzerliğe göre karşılaştırır ve sonuçları tarayıcıda gösterir.

**Araştırma sorusu** — Bir referans sporcunun serbest atış imzası, diğer sporcuların şutlarını bağımsız antrenörlerin benzerlik sırasına ne kadar yakın sıralayabilir?

[Barındırılan arayüz](https://basketbol-sut-deneyleri.frizzycoast17.chatgpt.site/) · [Demo videosu](#demo) · [Kare zamanı deneyi](#kare-zamanı-deneyi) · [Hızlı başlangıç](#hızlı-başlangıç) · [Yol haritası](docs/ROADMAP.md)

## Demo

[![ShotLab Şut İnceleyici ekranında referans ve aday şutları yan yana, eklem açıları ve zaman çizelgesiyle gösteriliyor.](docs/media/shotlab-arayuz.webp)](docs/media/shotlab-demo.mp4?raw=true)

[Demo videosunu aç (MP4 · 16 saniye)](docs/media/shotlab-demo.mp4?raw=true)

Kayıt, sentetik şutlarla Şut İnceleyici, Benzer Şutlar ve Deneyler ekranlarını gösterir. Güncel **64 örnekli zaman karşılaştırmasını** yerel arayüzde açmak için aşağıdaki kısa yolu kullan.

```bash
python -m http.server 8000 --bind localhost --directory web
```

[localhost:8000/#inceleyici](http://localhost:8000/#inceleyici) adresindeki zaman karşılaştırması, depoda bulunan kontrollü sentetik örneği açar. Bu ekran için Python paketlerini kurmak veya modeli eğitmek gerekmez. Benzer Şutlar ve Deneyler ekranlarının tam sentetik verisini [yerel arayüz adımlarıyla](#yerel-arayüz) üret.

## Proje durumu

| Akış | Mevcut durum |
|---|---|
| **Şut İnceleyici** | Video ile pose verisini zaman, görüntü boyutu ve dosya özeti üzerinden eşler. MediaPipe ve isteğe bağlı YOLO-Pose katmanlarını yerelde gösterir. |
| **Kare zamanı karşılaştırması** | Şut İnceleyici aynı dirsek açısını kare indeksi ve kare zamanı üzerinden 64 adımda karşılaştırır. Yerel dosyada tahmini zamanlar ve doldurulan açı kareleri işaretlenir. |
| **SPL 3B aktarımı** | 30 ve 60 FPS oturumlarından dört gerçek kayıt 13 eklemli iskelet ve açı DTW hattında işlendi. Dönüşüm, kaynak özeti ve sonuçlar [SPL deney kaydında](docs/SPL_FREE_THROW.md). |
| **Aynı sporcuyu geri bulma** | Oturum ve kamera ayrımlı DTW/ST-GCN protokolü, Rank-1, mAP ve uygun galeriye bağlı şans düzeyiyle çalışıyor. Uçtan uca ölçüm sentetik demo verisiyle doğrulandı. |
| **Antrenör sırasıyla uyum** | CSV şablonları ve nDCG@5, Spearman ρ, Kendall τ-b hesapları hazır. İlk gerçek pilot için izinli klipler ve bağımsız antrenör puanları bekleniyor. |

## Kare zamanı deneyi

İki yöntem aynı açı serisini ve doğrusal interpolasyonu kullanır. Değişen tek girdi, örneklerin kare indeksine veya kare zamanına göre yerleştirilmesidir. Düşük hata, bu kontrollü deneyde referans dirsek açısı eğrisine daha yakın bir sonuç anlamına gelir.

| Dirsek açısı deneyi | Kare indeksi MAE | Kare zamanı MAE |
|---|---:|---:|
| Bilinen sentetik eğri | 17,415° | 0,000° |
| Düzensiz biçimde seyreltilen altı SPL 3B kaydı | 19,084–28,266° | 0,243–1,020° |

SPL satırı, klip başına hata aralığını gösterir. Telefon videosundaki pose doğruluğu ve sporcu kimliklendirme üzerindeki etki için saha ölçümü gerekir. [Deney protokolü ve yeniden üretme adımları](docs/research/temporal-resampling.md)

## Mimari

```mermaid
flowchart TD
    V["İzinli yerel video"] --> P["MediaPipe Pose"]
    S["SPL 3B serbest atış JSON"] --> C["SPL dönüştürücü"]
    P --> Q["Eklem eşleme ve kalite kontrolü"]
    C --> Q
    Q --> A["Dirsek, omuz ve diz açıları"]
    Q --> G["13 eklemli iskelet"]
    A --> D["DTW mesafesi"]
    G -->|Doğrulanmış metadata| N["ST-GCN gömümü"]
    D --> E["Deney ve sıralama"]
    N --> E
    E -->|Benchmark koşu kaydı| W["Şut İnceleyici ve Deneyler"]
    P -->|Video ile eşleşen pose JSON| W
```

SPL ile doğrulanan akış 3B iskelet hazırlama ve açı DTW karşılaştırmasıdır. Model eğitimi ve oturumlar arası geri bulma, doğrulanmış oturum, görüş ve atış eli bilgisi olan veri gerektirir. Teknik benzerlik skorları hareket biçimini ifade eder.

## Hızlı başlangıç

Python 3.10 veya üzeri ve Git gerekir. Komutları deponun kök dizininde çalıştır. Sentetik demo CPU üzerinde çalışır ve video girdisi gerektirmez.

```bash
git clone https://github.com/eladogannnn85-max/basketbol-sut-kimliklendirme.git
cd basketbol-sut-kimliklendirme
python -m venv .venv
```

| Ortam | Sanal ortamı etkinleştirme |
|---|---|
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| macOS / Linux | `source .venv/bin/activate` |

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m shot_id.pipelines.benchmark --demo --epochs 5 --run-ablation
```

Benchmark, DTW ve ST-GCN sonuçlarını aynı değerlendirme koşullarında raporlar. `--run-ablation` kemik uzunluğu normalizasyonu açık ve kapalı koşulları karşılaştırır. Varsayılan ayarlar [configs/default.yaml](configs/default.yaml) dosyasındadır.

## Yerel arayüz

`web/` klasöründe Şut İnceleyici, Benzer Şutlar ve Deneyler'in HTML, CSS ve JavaScript kaynakları bulunur. Aşağıdaki komutlar sentetik gösterim verisini üretir ve arayüzü sunar.

```bash
python -m shot_id.pipelines.benchmark --demo --epochs 5 --run-ablation --report-json web/review-runs.json --demo-review web/review-demo.json --code-ref "$(git rev-parse HEAD)" --source-ref "http://localhost:8000/review-runs.json"
python -m http.server 8000 --bind localhost --directory web
```

Tarayıcıda [localhost:8000](http://localhost:8000) adresini aç. **Şut İnceleyici** sekmesinde kareleri ve açıları incele, **Benzer Şutlar** sekmesinde referans–aday seç, **Deneyler** sekmesinde yöntem ve koşu bilgilerini karşılaştır. Üretilen iki demo JSON'u yerel çıktıdır. [Barındırılan ShotLab](https://basketbol-sut-deneyleri.frizzycoast17.chatgpt.site/) bağlantısı mevcut site erişim kurallarına tabidir.

## Gerçek veriyle çalışma

### Yerel video

Aşağıdaki örnekte izinli bir klip, bilinen atış eli ve yerel PoseLandmarker modeli kullanılır. Atış eli solsa `--shooting-hand L` ver. Kurulu MediaPipe paketi Legacy Solutions yolunu sunuyorsa ayrı model dosyası gerekmeyebilir.

```bash
python -m shot_id.pose.review ham_videolar/P01_S1_01.mp4 outputs/P01_S1_01-review.json --clip-id P01_S1_01 --shooting-hand R --model-asset pose_landmarker_full.task --pose-npz outputs/P01_S1_01.npz
```

Arayüzde **Yerel video ve pose dosyası aç** alanına aynı video ve üretilen JSON'u seç. Karşılaştırma alanı için eski pose JSON dosyalarını bu komutla yeniden dışa aktar. İkinci poz katmanı için `python -m pip install -e ".[pose-yolo]"` çalıştır ve komuta `--yolo-model yol/model-pose.pt` ekle. Birden fazla iz varsa kayıttaki `seen_track_ids` listesinden doğruladığın sporcuyu `--track-id N` ile seç.

### SPL serbest atış verisi

`python -m shot_id.data.spl convert` kaynak JSON'u yerel NPZ biçimine aktarır. `python -m shot_id.data.spl compare` aynı FPS'teki iki kaydı mevcut açı DTW yöntemiyle karşılaştırır. İsteğe bağlı grafik Matplotlib gerektirir. [Kaynak dosyalar, eklem eşlemesi ve çalıştırma komutları](docs/SPL_FREE_THROW.md)

### Değerlendirme protokolleri

| Araştırma hedefi | Veri ve ölçüm |
|---|---|
| **Aynı sporcunun şutlarını geri bulmak** | [Metadata](data/README.md) ile oturum ve kamera ayrımı kurulur. Rank-1, mAP, şans düzeyi ve geçerli sorgu sayısı birlikte raporlanır. |
| **Başka sporcuları referansa göre sıralamak** | [Antrenör pilotu](data/human_alignment/README.md) beş referans ve referans başına sekiz aday kullanır. Bağımsız puanlara göre nDCG@5, Spearman ρ ve antrenörler arası Kendall τ-b hesaplanır. |

```bash
python -m shot_id.pipelines.benchmark --config configs/default.yaml --keypoints-dir data/keypoints --metadata data/metadata.csv
```

Ölçülmüş zamanla kıyaslamak için aynı komutu `--time-axis timestamp` ekleyerek ikinci kez çalıştır. Aynı veri, yapılandırma ve seed'i kullan. Zaman kaynağı eksik veya FPS tahmini içeren klipler ikinci koşuda hata olarak raporlanır.

Yeni sporculara genelleme deneyi, eğitim ve ayardan sporcu düzeyinde ayrılan bir test kümesi gerektirir. Şut isabeti ve antrenör uyumu ancak ilgili saha verisiyle ölçülebilir.

## Depo düzeni

| Konum | Sorumluluk |
|---|---|
| [src/shot_id/pose](src/shot_id/pose) | Video, model ve tarayıcıya pose aktarımı |
| [src/shot_id/data](src/shot_id/data) · [features](src/shot_id/features) | Metadata, SPL girişi, oturum ayrımı, normalizasyon ve açı serileri |
| [src/shot_id/eval](src/shot_id/eval) · [pipelines](src/shot_id/pipelines) | DTW, benzerlik araması, benchmark ve antrenör değerlendirmesi |
| [web](web) | Derleme adımı gerektirmeyen yerel inceleme arayüzü |
| [tests](tests) · [docs](docs) | Regresyon testleri, deney sözleşmeleri, araştırma ve öz-eleştiri kayıtları |

## Geliştirme ve veri kullanımı

Değişiklikleri bir dalda uygula. PR'da amaç, güncellenen giriş noktası, çalıştırılan testler ve varsa deneyde kullanılan veri, ayarlar ve commit yer alsın. Kod veya deney değişikliği sonrası [öz-eleştiri günlüğünü](docs/critiques/SELF_CRITIQUE_LOG.md) güncelle. [Depo kuralları](AGENTS.md) · [Doğrulama kontrol listesi](docs/VERIFICATION_CHECKLIST.md)

Ham videolar, kişi kimlikleri, izin belgeleri ve yerel keypoint çıktıları çalışma ortamında kalır. Anonim kodlar ve [veri şeması](data/README.md) kullanılır. Harici veri setleri kendi kullanım koşullarına tabidir. [Proje kapsamı](docs/PROJECT_SCOPE.md) · [SPL koşulları](docs/SPL_FREE_THROW.md)

**Araştırma belgeleri** — [Danışman hedefleri](docs/INSTRUCTOR_ALIGNMENT.md) · [Kaynaklar ve NotebookLM promptları](docs/RESEARCH_GUIDE.md) · [Geliştirme sırası ve teslim promptları](docs/ROADMAP.md)
