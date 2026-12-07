# Sistem Öz-Eleştiri Günlüğü (Self-Critique Log)

Bu dosya, sistem üzerinde yapılan her güncellemeden sonra `self-critique-reviewer` ajanı tarafından güncellenir.

---

## Kayıt #1 — İlk İskelet Kurulumu Üzerine Bağımsız Öz-Eleştiri ve İyileştirme
- **Tarih:** 2026-12-02
- **Denetçi:** `self-critique-reviewer` (statik kod & bilimsel protokol denetimi; ortamda Python/pytest kurulu olmadığı için çalışma zamanı testleri henüz yerel çalıştırılmadı)
- **Tespit Edilen Kritik Bulgular (`CRITICAL`) ve Uygulanan Düzeltmeler:**
  1. **2-Oturumlu Veri Setinde Çöken Değerlendirme (`num_queries=0`, `rank1=nan`):** `benchmark.py` yalnızca `test_idx` içinde aynı oturum dışı eşleşme aradığı için oyuncu başına 2 oturum (`S1`, `S2`) olduğunda galeri boş kalıyordu. **Düzeltme:** `evaluate_probe_gallery` eklendi ve `benchmark.py` içinde DTW ile ST-GCN ortak `probe=test_idx` / `gallery=train_idx` matrisiyle sızıntısız değerlendirilecek şekilde güncellendi.
  2. **Oyuncular Arası `session_id` Çakışması:** `P01` ve `P02` aynı `"S1"` etiketini kullandığında `make_session_splits` sahte `DataLeakageError` fırlatabiliyordu. **Düzeltme:** `effective_session_keys` (`player_id::session_id`) ile oturum bölmesi oyuncu bazında ayrıştırıldı.
  3. **Eşit Uzunluklu Kliplerde `dtype=object` Hatası:** `np.array(worlds_list, dtype=object)` eşit kare uzunluklu gerçek `.npz` dosyalarında 4D object array üretiyordu. **Düzeltme:** `worlds` düz Python `list[np.ndarray]` olarak korundu.
  4. **`prepare_clip` İçinde `visibility` Filtresi Eksikliği:** Rehber Bölüm 7'ye rağmen `prepare_clip` `world[:, :, 3]` güven skorunu yok sayıyordu. **Düzeltme:** `min_vis` maskelemesi ve isteğe bağlı Savitzky-Golay yumuşatma eklendi.
  5. **`shot_id` Sızıntı Kontrolü Eksikliği:** Aynı şutun farklı açılarının eğitim/test arasında bölünmesini engelleyen `shot_id` denetimi yoktu. **Düzeltme:** `splits.py` ve `evaluate_probe_gallery` içine `shot_id` doğrulaması ve maskelemesi eklendi.
  6. **Öz-Eleştiri Denetçisinin `NaN` / Boş Sorguyu Kaçırması:** `run_self_critique`, `num_queries == 0` veya `rank1=nan` durumunu kritik olarak işaretlemiyordu. **Düzeltme:** `_check_report_validity` ile `empty_or_nan_evaluation` `CRITICAL` kuralı eklendi.
- **Uyarı (`WARNING`) Düzeltmeleri:**
  - `normalize_bone_lengths` kalça, omuz, gövde ve baş-boyun kemiklerini de içerecek ve `resample_time` sonrasında çalışacak şekilde genişletildi.
  - `canonical_align_y` (`src/shot_id/data/augment.py`) eklendi ve `train.py` / `benchmark.py` ile bağlandı.
  - `batch_hard_triplet` sıfır mesafe gradyan kararsızlığına karşı güvenli `torch.where` ve `clamp_min(1e-12)` ile güncellendi; `SkeletonEncoder.forward` `B >= 2` ve şekil kontrolü eklendi.
  - `config.py` bilinmeyen YAML anahtarlarını reddedecek ve tüm alt parametreleri doğrulayacak şekilde güçlendirildi.
  - `benchmark.py` içine `--run-ablation` karşılaştırmalı kemik-uzunluğu ablation bayrağı eklendi.
- **Açık Kalan Durum (Dürüst Raporlama):**
  - Bu ortamda `python`, `pytest`, `git` ve `gh` kurulu olmadığı için birim testleri ve `--demo` koşusu henüz **çalıştırılmamıştır**; ilk kurulumda `pytest` ve `python -m shot_id.pipelines.benchmark --demo --epochs 5` çalıştırılarak doğrulanmalıdır.

---

## Kayıt #2 — Python 3.11 Kurulumu, Çalışma Zamanı Doğrulaması ve MediaPipe Tasks API Uyumluluğu
- **Tarih:** 2026-12-04
- **Denetim / Doğrulama Kapsamı:** Python 3.11.9 `.venv` ortamında `pytest`, `benchmark --demo --epochs 5 --run-ablation` ve `ruff` çalıştırıldı.
- **Çalışma Zamanında Yakalanan ve Düzeltilen Hatalar:**
  1. `src/shot_id/features/angles.py` (`prepare_clip`): `np.interp(t, t[valid], xyz[valid, c])` satırındaki eklem indeksi eksikliği (`xyz[valid, j, c]`) düzeltildi.
  2. `src/shot_id/pipelines/benchmark.py` (`_synthetic_demo_dataset`): `kp[:, 25, :3]` ve `kp[:, 26, :3]` dizilerine 1B `phase` dizisi atamasındaki şekil uyuşmazlığı düzeltildi.
  3. **MediaPipe 1.3.0 Uyumluluğu:** Kurulu `mediapipe==1.3.0` sürümünde `mp.solutions.pose` bulunmadığı, yalnızca Tasks API (`PoseLandmarker`) bulunduğu doğrulandı; `src/shot_id/pose/extract.py` her iki API'yi destekleyecek şekilde güncellendi.
- **Doğrulanan Demo Benchmark Çıktısı (Sentetik 6 Oyuncu, 36 Cross-View Sorgu, Şans Seviyesi = 0.167):**
  - DTW Baseline: `Rank-1 = 1.000`, `mAP = 1.000`
  - ST-GCN (5 epoch): `Rank-1 = 0.667`, `mAP = 0.770`
  - Bone-Length Ablation (`normalize_bones=True`, 5 epoch): `Rank-1 = 0.639`, `mAP = 0.764`
  - *Öz-Eleştiri Notu:* Sentetik demo üzerinde 5 epoch eğitimde derin model DTW baseline'ı geçmemiştir; bu sonuç dürüstçe kayıt altına alınmıştır ve gerçek video verisiyle (`pose_landmarker_*.task` modeliyle) yeniden ölçülmelidir.

---

## Kayıt #3 — Hoca Yönlendirmesinin Ölçülebilir Aşama 1 Kapsamına Çevrilmesi
- **Tarih:** 2026-12-04
- **Denetçi:** Self-critique reviewer (transkript, kapsam ve dokümantasyon incelemesi)
- **Değişiklik kapsamı:** docs/PROJECT_SCOPE.md eklendi; docs/INSTRUCTOR_ALIGNMENT.md güncellendi.
- **Bulgular:**
  1. **[WARNING] Spor alanı kayıttan farklı:** Hoca kayıtlarında futbolcu örneği geçerken depo basketbol serbest atışı kullanıyor. Bu uyarlama hoca kararı gibi görünebilirdi. **Düzeltme:** Metinlerde basketbol/serbest atış tercihi açıkça repo tasarımı olarak işaretlendi ve danışmana teyit sorusu eklendi.
  2. **[WARNING] Benzerlik, yetenek iddiasına kayabilir:** Kayıttaki “aynı teknik yeti” ifadesi ölçülmüş yetenek metriği tanımlamıyor; kimlik retrieval'ı da tek başına beceri eşitliğini kanıtlamaz. **Düzeltme:** Görev kinematik imza benzerliğinin retrieval proxy'si olarak tanımlandı; yetenek, kalite ve potansiyel iddiaları kapsam dışı bırakıldı.
  3. **[WARNING] Gait/CCTV fikri erken aşamaya karışabilir:** İkinci kayıt bu fikri sonraki aşama olarak ayırıyor ve hassas kimliklendirme kullanımına değiniyor. **Düzeltme:** Aşama 2 mevcut özellik veya kanıt gibi sunulmadı; ayrı veri, protokol, etik/hukuki inceleme ve danışman kararı gerektirdiği yazıldı.
- **Dürüst raporlama:** Bu değişiklikler yalnızca dokümantasyondur. Bu commit kapsamında kod, veri, model ya da deney metrikleri değiştirilmedi; çalışma zamanı testi veya benchmark çalıştırılmadı.
- **Kalan karar:** Danışman basketbol serbest atışı uyarlamasını ve oyuncu kimliği retrieval'ının kabul edilebilir proxy görev oluşunu teyit etmelidir.

---

## Kayıt #4 — Maskeleme Sonrası Sorgu-Bazlı Şans Seviyesi
- **Tarih:** 2026-12-04
- **Denetçi:** Self-critique reviewer (retrieval metrikleri ve protokol tutarlılığı incelemesi)
- **Değişiklik kapsamı:** src/shot_id/eval/metrics.py ve docs/PROJECT_SCOPE.md güncellendi.
- **Bulgu:** **[WARNING]** Cross-view/oturum/şut filtrelerinden sonra bazı oyuncular belirli bir sorgunun galerisinde hiç kalmayabilir. Şans seviyesini maske öncesi galeri kimliklerinin tamamından hesaplamak, gerçek aday kimlik sayısını fazla sayıp rastgele sınıf tahmin olasılığını düşük gösterebilir.
- **Düzeltme:** Geçerli her sorgu için maskeleme sonrası erişilebilir farklı galeri oyuncuları sayılıyor; chance level bu sorgu için 1 / aday oyuncu sayısı, rapor değeri ise değerlendirilen sorgular üzerindeki ortalama olarak tanımlandı. Proje kapsam dokümanı da aynı tanımı kullanıyor.
- **Sızıntı ve ablation kontrolü:** Train/test ayırma, shot_id maskelemesi, model ve normalize_bones ayarları değiştirilmedi. Bu metrik düzeltmesi yeni bir deney sonucu değildir.
- **Doğrulama:** Kod ve doküman statik olarak incelendi. Bu commit kapsamında pytest veya benchmark çalıştırılmadı; çalışma zamanı doğrulaması yapılmış gibi raporlanmamalıdır.

---

## Kayıt #5 — Aşama 1 Veri Sözleşmesi ve Değerlendirme Protokolü
- **Tarih:** 2026-12-04
- **Denetçi:** Evaluation & Leakage Auditor ve Self-Critique Reviewer (metadata, split, retrieval ve raporlama incelemesi)
- **Değişiklik kapsamı:** metadata doğrulaması, oyuncu-kapsamlı shot anahtarları, probe-gallery maskesi, geçersiz sorgu raporlaması, ilgili testler ve veri/proje dokümantasyonu.
- **Bulgular ve düzeltmeler:**
  1. **[WARNING] Zorunlu protokol alanları eksik/geçersiz kalabiliyordu:** shooting_hand, shot_id ve consent_code sütunları yokken varsayılan/boş değerlerle devam edilebiliyor; boş kamera görünümü ve kaynak da kabul ediliyordu. **Düzeltme:** Tüm veri sözleşmesi alanları zorunlu hale getirildi; P-kodlu anonim oyuncu kimliği, atış eli, sonlu pozitif FPS, boş olmayan oturum/görünüm/şut/kaynak/izin referansı denetleniyor. Aynı oyuncu/shot_id'nin birden fazla oturuma atanması reddediliyor.
  2. **[WARNING] Yerel shot numarası oyuncular arasında çakışabiliyordu:** split denetimi ve evaluator shot_id'yi küresel kimlik sayıyordu; örneğin her oyuncuda shot_01 kullanımı yanlış sızıntı alarmına veya başka oyuncunun galeri örneğinin elenmesine neden olabilirdi. **Düzeltme:** bölmede shot ID oyuncu kimliğiyle kapsamlandırıldı; probe-gallery maskesi yalnızca aynı oyuncunun aynı shot_id kliplerini eliyor.
  3. **[CRITICAL] Geçerli sorgusu olmayan oyuncuların kapsam dışı kalması sessiz olabiliyordu:** evaluator geçerli pozitif galeri eşleşmesi olmayan sorguları atlıyor, fakat atlananları veya hiç geçerli sorgusu olmayan oyuncuları raporlamıyordu. **Düzeltme:** RetrievalReport atlanan sorgu sayısını ve geçerli sorgusu olmayan oyuncuları taşıyor; self-critique bu oyuncu kapsamı eksikliğini CRITICAL, kısmi sorgu atlamasını WARNING olarak bildiriyor. Boş değerlendirme NaN/0 sorgu olarak kalıyor ve kritik denetimden geçemiyor.
  4. **[INFO] Ham video koruması:** .gitignore ham video uzantılarını ve .npz keypoint dosyalarını zaten dışlıyor; koruma doğrulandı. README, izin referansının kimlik eşlemesini veya izin belgesini Git'e koymaması gerektiğini açıklıyor.
- **Sızıntı/ablation kontrolü:** Oturum bazlı ayırma korunuyor. normalize_bones, model, eğitim veya deney metrikleri değiştirilmedi; bu düzeltme yeni bir deney sonucu üretmiyor.
- **Doğrulama:** `python -m pytest -q` sonucu: **26 passed**. `python -m compileall -q src tests` ve `git diff --check` başarılı. Pytest eklentisinden bir deprecation uyarısı görüldü. Demo testi sentetik veri kontrolüdür; bu güncellemeden gerçek veri performans metriği çıkarılmadı.

## Kayıt #6 — Pose Çıkarma ve Klip Özellik Hattı
- **Tarih:** 2026-12-04
- **Denetçi:** Self-critique reviewer (MediaPipe API seçimi, koordinat dönüşümü, geçersiz kare yönetimi ve klip normalizasyonu incelemesi)
- **Değişiklik kapsamı:** `pose/extract.py`, `features/angles.py`, config, benchmark veri hazırlığı, README, doğrulama kontrol listesi ve pose/feature regresyon testleri.
- **Bulgular ve düzeltmeler:**
  1. **[WARNING] MediaPipe Tasks yolu yalnızca modül varlığına göre seçilebilirdi:** eksik Tasks sembolleri daha sonra çalışma sırasında belirsiz import hatası üretebilirdi. **Düzeltme:** Legacy Solutions öncelikli; yoksa Tasks `BaseOptions`, `PoseLandmarker`, seçenekler ve çalışma modu sembolleri import edilebilir olmalı. Bu seçim testlerde taklit modüllerle denetleniyor.
  2. **[WARNING] NaN visibility geçerli kabul edilebiliyordu; Inf koordinat açı hesabında uyarı üretiyor ve NaN dışındaki bozuk değerler interpolasyon maskesine girmiyordu.** **Düzeltme:** Sonlu olmayan güven/koordinat örnekleri maskeleniyor; açılar yalnızca geçerli karelerde hesaplanıyor.
  3. **[WARNING] Zaman serisi temizliği tüm boşlukları sınırsız dolduruyor, çok kısa klipte yumuşatma sessizce atlanıyor ve geçersiz gövde ölçeği aşırı büyütülmüş koordinat üretebiliyordu.** **Düzeltme:** Minimum geçerli kare ve varsayılan en çok 5 ardışık eksik kare sınırı eklendi (`null` sınırsız boşluk doldurmayı açıkça seçer); kısa yumuşatma klibi ve sıfır/geçersiz gövde ölçeği artık açık hata verir. Eşik bir proje varsayılanıdır, biyomekanik olarak doğrulanmış sabit değildir.
  4. **[INFO] Koordinat ve dönüşüm kontrolleri:** Görüntü koordinatları `x*genişlik`, `y*yükseklik`, `z*genişlik` ölçeklemesini koruyor; world landmark'lar ölçeklenmiyor. Yatay aynalama ve sağ/sol landmark takası mevcut uygulamayla aynı kaldı. `normalize_bones` bağımsız bayrak olarak kalıyor ve resampling'den sonra uygulanıyor.
- **İlk öz-eleştiri ve iyileştirme:** İlk test çalışmasında Inf açı girdisi NumPy runtime uyarısı üretti; açı yalnızca geçerli karelerde hesaplanacak şekilde değiştirildi. Son incelemede Tasks seçim denetimi modül importundan gerekli API sembollerinin doğrulanmasına genişletildi.
- **Veri ve sonuç sınırı:** Ham video, gerçek oyuncu verisi veya kimlik bilgisi eklenmedi. Örnek/test koordinatları yalnızca sentetik regresyon girdisidir; biyomekanik ölçüm veya performans sonucu değildir. Mevcut çalışma ortamında MediaPipe kurulu olmadığından gerçek video/MediaPipe çıkarımı çalıştırılmadı; API uyumluluğu dispatch testleriyle sınırlı doğrulandı.
- **Doğrulama:** Son `python -m pytest -q`: **36 passed** (pytest eklentisinden bir dış `CallSpec2` deprecation uyarısı). `python -m compileall -q src tests` ve `git diff --check` başarılı. Benchmark/demo performans sonucu üretilmedi.

## Şut İnceleyici, pose aktarımı ve koşu kaydı

- **Tarih:** 2026-12-04
- **[CRITICAL] Görsel eşleme:** Video ve pose dosyası farklı kaynaklardan gelebilir. JSON'a video SHA-256 özeti, çözülmüş video boyutu ve kare zamanları eklendi. Tarayıcı video özeti ve boyut uyuşmazlığını reddeder. Çözücünün zaman veremediği kareler raporlanır. MediaPipe ve isteğe bağlı YOLO-Pose aynı yerel decode döngüsünden beslenir.
- **[CRITICAL] Veri türü:** Eksik gerçek veri argümanları sentetik koşuyu başlatabiliyordu. Sentetik mod açıkça seçilir. Eksik gerçek girdiler ve iki modun karışımı reddedilir. Tamamlanmış JSON, kritik denetim bulgusu veya sonlu olmayan metrik içeremez.
- **[WARNING] Tekrarlanabilirlik:** Eğitimde NumPy seed'i vardı ve PyTorch başlangıç ağırlıkları açıkça eşlenmiyordu. CPU model başlangıcı mevcut eğitim seed'ine bağlandı. Normalizasyon çifti aynı oturum bölmesini, seed'i, başlangıç ağırlıklarını ve ayarları kullanır. Donanımlar arasında sayısal eşitlik ölçülmedi.
- **[WARNING] Çift pose:** Ortak COCO/MediaPipe noktaları görüntü koordinatlarında karşılaştırılır. YOLO 2B noktaları ST-GCN world girdisine verilmez. Çok kişili karelerde takip kimliği seçilebilir. Ortak eklem konumu uyuşmazsa veya yetersizse uyarı gösterilir. Gerçek model ağırlıklarıyla izleme ve klip veri seti bu ortamda doğrulanmadı.
- **[INFO] Sentetik koşu:** Seed 0, 5 epoch, 36 geçerli sorgu, 0 atlanan sorgu, 6 oyuncu ve Rank-1 şans seviyesi 0.1667. DTW Rank-1/mAP 1.0000/1.0000, ST-GCN normalizasyon kapalı 0.4167/0.5564, açık 0.7222/0.7962. Bu koşuda DTW önde. Benzer Şutlar görünümü, ayrık test oturumundan bir referansı eğitim galerisindeki farklı açı ve farklı oyuncu kliplerine karşı sıralar. Rank-1/mAP araştırma ölçümünde aynı oyuncu, ilgili şut ve açı kurallarıyla değerlendirilir.
- **[INFO] Doğrulama:** `pytest -q` ile 40 test geçti. Tarayıcıda sentetik oynatma, sarma, kare adımlama, 13 eklem görünümü, aday/referans, üç deney kaydı ve ablation filtresi doğrulandı. Dikey test videosu ve sentetik landmark fikstürüyle çift katman, uzun boşluk ve yanlış video özeti denetlendi. Git ve yayın varlıklarında ham video, kişi kimliği ve model ağırlığı bulunmaz.

## Antrenör sıralamasıyla teknik benzerlik pilotu

- **Tarih:** 2026-12-05
- **[CRITICAL] Deney birimi:** Bütün şut çiftlerini tek sıra kabul etmek, referansa göre aday sıralaması deneyini değiştirir. Her referans için aday havuzu ve rapor ayrı. Metadata, aynı oyuncunun aday olmasını ve bir fiziksel aday şutun farklı açılardan tekrar sayılmasını engeller. Önerilen 15 kliplik düzende 5 sorgu, 40 aday karşılaştırması ve iki antrenörle 80 puan satırı bulunur. Kendall τ-b, antrenör çifti başına ortak aday listesinde hesaplanır ve en fazla 5 sorgu hesabı üretilir.
- **[CRITICAL] Karşılaştırılabilir kapsam:** Her yöntem için aynı referanslar ve adaylar kullanılır. Eksik puan, eksik skor ve ayırt edilemeyen dereceler kapsam durumlarıyla raporlanır. Skor yönü doğrulanır ve nDCG eşitlikleri aday sırasına bağlı kalmadan hesaplanır.
- **[WARNING] Model ve veri ayrımı:** Önceden görülmemiş sporculara genelleme için eğitim ve eşik ayarından ayrı sporcu kümesi gerekir. Modül mevcut yöntemlerin skorlarını karşılaştırır. Kalça merkezleme ve gövde ölçekleme `features/angles.py` içindeki mevcut işlem olarak kullanılır. Başarı eşikleri gerçek pilottan sonra gerekçelendirilmeli.
- **[INFO] Kod ve doğrulama:** DTW açı hazırlama kodu mevcut oyuncu retrieval ve antrenör pilotu arasında paylaşıldı. 45 test geçti. Komut satırı, 15 sentetik klipten 40 DTW skoru üretip 80 sentetik puanı 5 ayrı sorguda değerlendirdi. Gerçek sporcu ve antrenör verisi bekleniyor. Depoya yalnızca boş şablonlar ve doğrulama kodu eklendi.
- **[INFO] Sentetik regresyon koşusu:** `benchmark --demo --epochs 5 --run-ablation` CPU ortamında 36 geçerli ve 0 atlanan sorguyla tamamlandı. Altı oyunculu koşuda Rank-1 şans seviyesi 0.1667. DTW Rank-1/mAP 1.0000/1.0000, ST-GCN kemik normalizasyonu kapalı 0.3889/0.5672 ve açık 0.7222/0.7870. Öz-eleştiri denetimi iki INFO bulgusu verdi. Bu koşu oyuncu retrieval denetimidir ve antrenör uyumu için gerçek ölçüm bekleniyor.
- **[INFO] Geriye dönük kontrol:** Önceki commit ve bu değişiklik, aynı CPU ortamında aynı sentetik benchmark komutuyla birebir aynı çıktı verdi.

## Kıdemli teslim incelemesi akışı

- **Tarih:** 2026-12-05
- **[INFO] Kapsam:** Teslim öncesi ayrı inceleme geçişi ve GitHub sonucunu doğrulama adımı `AGENTS.md` içinde tanımlandı. Kontrol derinliği değişiklik etkisine bağlandı. Teslim kararı mevcut kabul ölçütlerine ve doğrulanabilir bulgulara dayanır.
- **[INFO] Doğrulama:** Başlangıç sürümü `9c58521` ile diff incelendi. Günlük bağlantısı ve proje denetimlerinin yerleşimi kontrol edildi. `git diff --check` temiz. CPU ortamında 45 test geçti. Test ortamının AnyIO eklentisi bir pytest deprecation uyarısı verdi.

## SPL serbest atış 3B veri aktarımı

- **Tarih** 2026-12-05
- **Kapsam** İki belgelenmiş SPL oturumundan 13 eklemin doğrulanması, yerel NPZ aktarımı, iskelet hazırlama, iki taraflı DTW mesafesi ve 3B iskelet ile açı grafiği.
- **[WARNING]** Kaynakta atış eli ve tek kamera görüşü doğrulanamıyor. Bu alanlar `unknown` olarak korunuyor, sol ve sağ açılar ayrı hesaplanıyor. Video üstü bindirme ve retrieval metadata'sı üretilmiyor.
- **[WARNING]** Sabit kare penceresi 30 ve 60 FPS için farklı süreleri kapsıyor. Aktarım her iki oturumu kabul ediyor, karşılaştırma eş FPS gerektiriyor. Boşluk eşiği mevcut Shotlab varsayılanı olarak kalıyor.
- **[WARNING]** Bir SPL işaretleyicisinin sayısal varlığı, MediaPipe güven puanı gibi yorumlanabilirdi. Kaynak geçerlilik maskesi boole olarak ayrı saklanıyor. Mevcut `world` okuyucusu aynı maskenin `0/1` aktarımını tüketiyor. NPZ okunurken iki temsil ve zamanlar karşılaştırılıyor.
- **[INFO]** İlk grafikte 3B eksen etiketleri alt panellere taşıyordu. Çakışan etiketler kaldırıldı ve grafik tekrar üretildi. Kaynak ve lisans atfı kaydedildi.
- **[INFO]** 30 ve 60 FPS'te iki gerçek deneme çifti işlendi. Sonuçlar DTW mesafesi olarak işaretlendi. Eğitim, kamera açısı karşılaştırması ve antrenör değerlendirmesi çalışma kapsamı dışında. Programatik denetimde kritik bulgu çıkmadı. Retrieval, veri azlığı ve kemik uzunluğu ablation uyarıları bu teknik koşu için raporlandı.
- **Doğrulama** `python -m pytest -q` ile **51 test geçti**. `python -m compileall -q src tests`, kaynak SHA-256, PNG, karışık FPS reddi ve var olan bir NPZ'nin korunması doğrulandı. Ham veri ve grafik Git'e alınmadı.

## Ana dal, README ve yerel arayüz teslimi

- **Tarih** 2026-12-05
- **[WARNING] Birleştirme çakışması** Ana dal ile SPL dalı günlüğe paralel ekleme yapmıştı. Her iki kayıt da korunarak PR #2 birleştirildi. Şut İnceleyici ve antrenör pilotu commit'lerinin ana dalın geçmişinde olduğu doğrulandı.
- **[WARNING] Yerel deney kanıtı** Benzer Şutlar, HTTPS dışındaki kaynak bağlantılarını göstermiyordu. `web/review.js` Deneyler ekranıyla eşleşen HTTP/HTTPS kuralını kullanıyor. Yerel benchmark JSON bağlantısı Chromium'da görüldü.
- **[INFO] Tekrar üretim** Arayüz kaynakları `web/` içinde. Demo JSON'ları README komutuyla üretiliyor ve Git dışında kalıyor. Araştırma rehberi ve geliştirme sırası, SPL aktarımının tamamlandığını ve gerçek antrenör puanlarının beklendiğini yansıtıyor.
- **Doğrulama** 51 Python testi, JavaScript sözdizimi, 40 yerel doküman bağlantısı ve gerçek SPL çiftinde beklenen mesafe geçti. Sentetik benchmark üç koşu ve 36 geçerli sorgu üretti. Chromium'da kare adımı, oynatma, dört adayın listelenmesi, yan yana karşılaştırma, yerel kaynak bağlantısı, üç deney satırı ve eksik demo bildirimi doğrulandı.

## README ekran görüntüsü ve demo videosu

- **Tarih** 2026-12-05
- **Kapsam** Sentetik arayüzden referans–aday ekran görüntüsü ve 16 saniyelik H.264 demo kaydı. README, görsele açıklayıcı alternatif metin ve videoya iki erişim yolu ekler.
- **[WARNING] Çekim sırası** Deney tablosu zaten DOM içinde olduğundan ilk çekim görünüm değişmeden kaydırmayı denedi. Kayıt artık Deneyler görünümünün ve son tablo satırının ekranda olmasını bekliyor.
- **[INFO] Depo kapsamı** Yalnızca belgelenmiş sentetik demo MP4 dosyası için Git istisnası açıldı. Yerel ve ham video örneklerinin göz ardı edildiği doğrulandı.
- **Doğrulama** WebP ve MP4 dosyaları doğrulandı. Video FFmpeg ile baştan sona çözüldü. İlk karşılaştırma ve son deney karesi görsel olarak kontrol edildi.

## Dependabot ve Python CI kurulumu

- **Tarih** 2026-12-07
- **Kapsam** Haftalık pip ve aylık GitHub Actions sürüm kontrolü, Python 3.11 üzerinde kurulum ve pytest iş akışı.
- **[WARNING] Deney tekrarlanabilirliği** Sürüm alt sınırları çözümlenen bağımlılıkları sabitlemez. CI kurulum uyumluluğunu ve mevcut testleri denetler. Referans video, GPU/Colab ve deney metrikleri için ayrı doğrulama gerekir.
- **[INFO] Yetkiler** İş akışı yalnızca içerik okuma izni alır, checkout kimlik bilgisini saklamaz ve pull_request olayını kullanır.
- **Doğrulama** Her iki YAML dosyası ayrıştırıldı. Güncelleme türleri, zaman dilimi, iş akışı tetikleyicileri, izin ve pytest komutu kontrol edildi. Yerel ortamda pytest ve PyTorch bulunmadığı için test paketi çalıştırılmadı. GitHub koşusu PR üzerinde doğrulanacak.

## Kare zamanı ve kare indeksi karşılaştırması

- **Tarih** 2026-12-07
- **Kapsam** Aynı klip için 64 örnekli doğrusal A/B yeniden örnekleme, Şut İnceleyici grafiği ve ölçülmüş zamanla benchmark seçeneği.
- **[WARNING] Zaman kaynağı** FPS ile doldurulan zamanlar yerel grafikte işaretlenir. Ölçülmüş zaman benchmark'ı zaman kaynağı eksik veya tahmini kareli NPZ dosyasını kimliğiyle reddeder. Mevcut indeks koşusu eski dosyaları kabul eder.
- **[WARNING] Ölçüm sınırı** Altı SPL dizisi aynı doğrusal yöntemle 240 kareden düzensiz olarak seçilmiş 85 kareyle karşılaştırıldı. Bu koşu telefon videosu veya görüntüler arası sporcu tanıma başarısı ölçmez. Oturum ve kamera ayrımı ile mevcut kemik uzunluğu ablation yolu korunur.
- **Doğrulama** Beş hedefli Python testi, Python derleme kontrolü, JavaScript sözdizimi ve Canvas API çizim denetimi geçti. Gerçek tarayıcı yürütülebilir dosyası yerelde bulunmadı. Tam test paketi ve referans telefon videosu yerelde doğrulanmadı.

## README ve proje inceleme rehberi

- **Tarih** 2026-12-07
- **Kapsam** Canlı arayüz ve demo bağlantıları, yerel zaman grafiğine kısa erişim, zaman deneyi sonuçları ve gerçek veri benchmark talimatı.
- **[WARNING] Kanıt sınırı** Sentetik eğri ve yapay olarak seyreltilen SPL ölçümleri, gerçek video ve sporcu kimliklendirme performansından ayrı açıklandı. Barındırılan sitenin GitHub dalıyla aynı sürümde olduğu varsayılmadı.
- **Doğrulama** Deney sayıları, zaman grafiği verisi ve Python CI yapılandırması GitHub'daki a1eda52 sürümü üzerinden karşılaştırıldı. Aynı sürümün Python CI koşusu başarılıydı.
