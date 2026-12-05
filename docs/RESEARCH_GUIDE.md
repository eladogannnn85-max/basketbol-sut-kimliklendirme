# Shotlab için NotebookLM literatür taraması ve proje mimarisi

## Araştırma sorusu

**Bir referans sporcunun serbest atışlarından çıkarılan hareket imzası, başka sporcuların şutlarını insan değerlendiricilerin benzerlik yargısıyla ne kadar uyumlu sıralayabilir?**

Danışman görüşmesi araştırma hedefini tanımlar. Shotlab'de poz çıkarma, açı DTW, 13 eklemli ST-GCN ve oturum ayrımlı benchmark uygulandı. Gerçek SPL kayıtları 3B aktarım ve aynı FPS içindeki çift karşılaştırması için doğrulandı. Antrenör uyumu akışı ve aday veri şablonları hazır. Gerçek pilot için bağımsız puanlar bekleniyor. [Danışman hedefleri](INSTRUCTOR_ALIGNMENT.md) · [SPL teknik doğrulaması](SPL_FREE_THROW.md) · [Antrenör pilotu](../data/human_alignment/README.md)

## NotebookLM’e eklenecek kaynaklar

Masaüstünde **Kaynak ekle** üzerinden GitHub’daki ilgili dosyaları, makaleleri ve YouTube bağlantılarını ayrı kaynak olarak ekle. Kendi kodunda kullandığın commit’i kaynak başlığında yaz. GitHub sayfasından alınan içerik eksik görünürse ilgili dosyayı `.md` veya `.txt` olarak ekle. Açık ve altyazılı YouTube videolarında kaynak metni altyazı dökümüdür. İskelet, grafik ve şut fazı gibi görsel ayrıntılar için `video URL | 00:00 | gözlem | Shotlab karşılığı` biçiminde kendi notunu ekle. Her sorguda ilgili kaynakları seç. Promptun sonunda kullanılan kanıtı, varsayımları ve açık kalan doğrulamaları kıdemli yazılımcı öz-eleştirisi olarak kaydet. [Kaynak ekleme](https://support.google.com/gemininotebook/answer/16215270?co=GENIE.Platform%3DDesktop&hl=en) · [Kaynak seçimi ve atıflar](https://support.google.com/gemininotebook/answer/16179559?hl=en-SG)

| Kaynak adı | NotebookLM’deki görevi | Eklenecek bağlantılar |
|---|---|---|
| **Hoca 01–02** | Araştırma amacı ile sonraki yürüyüş aşamasının sınırını belirler. | [Kayıt 1 dökümü](https://github.com/eladogannnn85-max/basketbol-sut-kimliklendirme/blob/main/transcript-14654-full.txt) · [Kayıt 2 dökümü](https://github.com/eladogannnn85-max/basketbol-sut-kimliklendirme/blob/main/transcript-14655-full.txt) |
| **Shotlab kodu** | Güncel giriş, arama ve değerlendirme sözleşmeleri. | [README](../README.md) · [Veri şeması](../data/README.md) · [Benchmark](../src/shot_id/pipelines/benchmark.py) · [Denetim günlüğü](critiques/SELF_CRITIQUE_LOG.md) |
| **Şut karşılaştırması** | Faz tanımı, referans gösterimi ve eklem farklarının açıklanması. | [OneMotion](https://github.com/rangerbottle/OneMotion) · [OneMotion hizalama kodu](https://github.com/rangerbottle/OneMotion/blob/main/backend/app/analysis/compare.py) · [JNKS kodu](https://github.com/nathsmith-cs/JNKS) · [JNKS YouTube demosu](https://www.youtube.com/watch?v=sJguYSnTAmg) |
| **Referans bankası ve hizalama** | Çoklu örnek, kalite eşikleri, senkronizasyon ve DTW uç durumları. | [Pose Reference Toolkit](https://github.com/ntthienphuc/pose-reference-toolkit) · [MotionCoach](https://github.com/BMProjects/MotionCoach) · [Sport Performance Analyzer v2](https://github.com/YousefHlaly/sport-performance-analyzer-v2) · [Muse FollowThrough](https://github.com/samc24/Muse/tree/main/FollowThrough) |
| **Gerçek veri ve çekim** | 3B serbest atış verisinin şeması, örnekleme hızı, oturum kapsamı ve çok açılı çekim tasarımı. | [SPL serbest atış veri belgesi](https://github.com/Sport-Performance-Lab/SPL-Open-Data/blob/main/basketball/freethrow/README.md) · [SPL ana sayfa ve lisans](https://github.com/Sport-Performance-Lab/SPL-Open-Data) · [Purdue araştırma özeti](https://engineering.purdue.edu/ME/News/2024/basketball-biomechanics-chase-martin-researches-the-science-of-free-throws) · [Purdue videosu](https://www.youtube.com/watch?v=cm7ueDzBOrw) |
| **Modeller ve ölçüm** | ST-GCN mimarisi, faz hizalama ve insan etiketli benzerlik değerlendirmesi. | [ST-GCN makalesi](https://aaai.org/papers/12328-spatial-temporal-graph-convolutional-networks-for-skeleton-based-action-recognition/) · [ST-GCN kodu](https://github.com/yysijie/st-gcn) · [TCC makalesi](https://research.google/pubs/temporal-cycle-consistency-learning/) · [TCC videosu](https://www.youtube.com/watch?v=iWjjeMQmt8E) · [NTU hareket benzerliği etiketleri](https://github.com/SukhyunCho/NTU_motion_sim_annotations) |
| **Uygulama videoları** | Poz ve açı hesabı, hareket hizalama ve arayüz gösterimi. | [MediaPipe açı hesabı, 32:47](https://www.youtube.com/watch?v=06TE_U21FK4&t=1967s) · [Ultralytics YOLO-Pose](https://www.youtube.com/watch?v=4VTuqfrOIws) · [DTW anlatımı](https://www.youtube.com/watch?v=C5joZ6Bwvmk) · [YOLO şut analizi demosu](https://www.youtube.com/watch?v=C3sgt_ECYLs) · [Curry antrenmanı, 01:43](https://www.youtube.com/watch?v=6mnujT_fzlY&t=103s) |
| **Yürüyüş, sonraki aşama** | Yürüyüş örüntüsü ve farklı kamera görünümleriyle ilgili okuma. | [OpenGait](https://github.com/ShiqiYu/OpenGait) · [IEEE yürüyüş konuşması](https://www.youtube.com/watch?v=fYNmqNwDtTo) |

İlk oturum için hoca dökümleri, Shotlab veri şeması ve deney kaydı, JNKS/OneMotion, SPL ve NTU yeterli. Yöntem ayrıntısı gerektiğinde ilgili makaleyi, kod dosyasını veya videoyu seçili kaynaklara ekle.

## Prompt 1 — Literatürden kanıt matrisi çıkar

```text
Shotlab'in teknik literatürünü seçili kaynaklara dayanarak incele. Araştırma
sorum şu: Bir referans sporcunun serbest atışlarından çıkarılan hareket imzası,
başka sporcuların şutlarını insan değerlendirmeleriyle ne kadar tutarlı sıralar?

5–8 somut bulgu çıkar. Her satırda şu alanları ver:
Kaynak ve atıf | kaynak türü | doğrulanabilen bulgu | veri ve koşul |
Shotlab'deki olası değişiklik | değişikliği sınayacak deney | sınır.

Kaynak türünü danışman hedefi, araştırma makalesi, veri belgesi, uygulanmış
kod, demo anlatımı veya kendi izleme notum olarak belirt. GitHub'da erişilen
dosyayı ve lisansı, videoda kaynak dökümünde veya izleme notumda geçen bölümü
göster. Görsel yorum için izleme notumdaki zaman damgasını kullan.
Doğrudan dayanak yoksa “kaynakta doğrulanamadı” yaz. Araştırma bulguları
ile Shotlab için önerdiğin hipotezleri ayrı alanlarda belirt.
```

## Prompt 2 — Bulguyu geliştirilebilir bir işe dönüştür

```text
Kanıt matrisini Shotlab'in seçili commit'indeki README, veri şeması ve ilgili
kodla eşleştir. Her fikri mevcut, doğrulama eksiği, yeni geliştirme veya
veri bekliyor olarak işaretle. En fazla üç geliştirme işi çıkar.

Her iş için şu teslim biçimini kullan:
- Başlık ve dayanak kaynak atfı
- Beklenen davranış
- İlgili mevcut modül veya dosya
- Gerekli veri ve bağımlılıklar
- Doğrulama testi ve kabul ölçütü
- Hâlâ doğrulanması gereken varsayım

Mevcut SPL 3B dönüştürücüyü, kaynak şemasını ve gerçek kayıtlarla yapılan
validasyonu doğrula. Kaynak eklem adları, eksen yönü, birim, örnekleme hızı, eksik eklem,
atış eli ve oturum bilgisi için eşleme tablosu ver. Kayıt dışı alanı “bilinmiyor”
olarak bırak ve benchmarka katılım koşulunu belirt. Sentetik koşu kayıtlarını
yazılım doğrulaması olarak kullan. Gerçek saha metriği gerektiğinde hangi
veri ve çıktıların toplanacağını tanımla.
```

## Prompt 3 — Sonucu sınayacak deney tasarla

```text
İki araştırma sorusunu ve ölçümlerini yaz:
1. Aynı oyuncunun farklı oturum ve kamera açılarındaki şutları geri bulunuyor mu?
2. Referansa teknik olarak benzeyen başka oyuncular, insanların verdiği
   benzerlik puanlarına uygun sırada geliyor mu?

İlk soruda mevcut Rank-1, mAP, şans düzeyi ve geçerli sorgu sayısını kullan.
İkinci soruda bağımsız insan değerlendirmelerine göre dereceli nDCG@5 öner.
Kısmi ya da eksik etiketleri, puan eşitliklerini ve değerlendiriciler arasındaki
uyumu nasıl ele alacağını yaz. Aday aramasında referans oyuncuyu hariç tut.
Daha önce görülmemiş sporculara genelleme iddiası varsa model eğitimi ve
eşik ayarından oyuncu düzeyinde ayrılmış değerlendirme tasarla.

Mevcut tüm-klip açı DTW'sini başlangıç yöntemi olarak al. İlk eşleştirilmiş
deneyde, adaylar, referans klipleri, eklemler, ön işleme ve mesafe hesabı
sabitken yalnızca faza göre hizalama tercihini değiştir. Bırakış anının
etiket kaynağını ve başarısız eşleşmelerin nasıl sayılacağını yaz.
Çoklu referans ve ST-GCN kıyasını sonraki deneyler olarak tasarla.
Aynı fiziksel şutun çoklu kamera kopyalarını split içinde birlikte tut.
SPL ile yapılabilecek pilotu ve izinli yeni veri gerektiren doğrulamayı
oturum ve kamera metaverisine göre tanımla. Örnek sonuç uydurma.
```

## Prompt 4 — Tez ve danışman sunumu için mimariyi çiz

```text
Shotlab için bir Mermaid flowchart TD diyagramı çiz. Düğümleri kısa tut.
Girdiler izinli yerel video ve SPL 3B eklem verisi olsun. Video MediaPipe
poz çıkarma yoluna, SPL ise mevcut 3B dönüştürücüye girsin. İki yol,
eklem eşleme ve kalite kontrolünde birleşsin. Kalitesi doğrulanmış
örnekleri referans bankası ve aday galerisine al. İki paralel puanlama
dalı kullan: açı serisi ile DTW ve 13 eklem dizisi ile ST-GCN.
İki dalı en benzer K aday çıktısına bağla.
Değerlendirme koluna aynı oyuncu geri bulma ve insan etiketli teknik
benzerlik ölçümlerini ekle.

Diyagramın altına her düğüm için girdi, çıktı, mevcut kaynak dosya ve
“uygulanmış / öneri / veri bekliyor” durumunu bir tabloda yaz. NotebookLM’i
literatür, hipotez ve deney tasarımı akışında konumlandır. Ölçüm ve
sıralamanın Shotlab’in Python hattında üretildiğini belirt.
```

## Mimari taslağı

```mermaid
flowchart TD
  V["İzinli yerel video"] --> P["MediaPipe poz çıkarma"]
  S["SPL 3B eklem verisi"] --> I["SPL dönüştürücü"]
  P --> Q["Eklem eşleme ve kalite"]
  I --> Q
  Q --> R["Referans bankası ve aday galerisi"]
  R --> D["Açı serileri ve DTW"]
  R --> G["13 eklem ve ST-GCN"]
  D --> K["En benzer K şut"]
  G --> K
  K --> E["İnsan puanlarıyla değerlendirme"]
```

| Deney | Karşılaştırma | Karar ölçütü |
|---|---|---|
| **Gerçek veri pilotu** | SPL JSON → ortak 13 eklem → açı grafiği → DTW sırası | Ölçek, zaman, eklem eşleme ve eksik nokta kontrolleri geçer. İncelenen ve dışlanan kayıt sayıları raporlanır. |
| **Faz hizalama** | Tüm-klip DTW ↔ aynı kliplerde bırakışa göre hizalanan DTW | Aynı adaylar ve sabit parametrelerle insan puanlarına karşı nDCG@5 ve geçerli sorgu oranı karşılaştırılır. |
| **Referans bankası** | Tek referans ↔ birkaç izinli referans şut | Sabit skor yöntemiyle sıralama kararlılığı ve insan puanlarıyla uyum ölçülür. |
| **Model karşılaştırması** | DTW ↔ ST-GCN, ayrıca ST-GCN kemik normalizasyonu açık/kapalı | Aynı split, aynı referans ve aday kümeleri ve ablation için eşlenmiş başlangıç koşulları kullanılır. |

SPL belgesinde beş sporcu ve 583 serbest atış iki oturuma yayılıyor. Yalnızca **P0001** iki oturumda da yer alıyor. Bu veri ilk 3B pilotu ve tek oturum içindeki form karşılaştırmasını destekler. Çok oyunculu oturumlar arası veya video kamera açıları arası doğrulama için o koşulları sağlayan veri gerekir. [SPL serbest atış oturum ve veri şeması](https://github.com/Sport-Performance-Lab/SPL-Open-Data/blob/main/basketball/freethrow/README.md)
