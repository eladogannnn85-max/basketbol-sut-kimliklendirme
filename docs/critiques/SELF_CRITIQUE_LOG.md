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
