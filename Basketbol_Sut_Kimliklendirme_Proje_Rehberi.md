# Basketbol Şut Biyomekaniği ve Hareket Kimliklendirme: Proje Rehberi

Derin öğrenme tabanlı, çok kamera açılı, %100 ücretsiz araçlarla yürütülen proje için fizibilite, veri, mimari, plan ve kod.

> **Durum notu:** Bu dosyadaki kodlar çalıştırılıp test edilmedi. İlk denemede küçük uyarlamalar gerekebilir. "(doğrula)" etiketli bilgiler (lisans, erişim şartı, kota, sürüm) ilgili resmî sayfadan kontrol edilmelidir. Benzer önceki taslaklarda görülen uydurma sürüm numaraları, link ve hedef yüzdeleri bilerek bu dosyaya alınmadı.

---

## 1. Proje özeti

**Amaç (Aşama 1):** Basketbol şutunu (öncelikle serbest atış) videodan iskelet verisine çevirmek, bu veriden hareketin sayısal imzasını çıkarmak ve iki şutun benzerliğini ölçmek.

**Hocanın yönü:** En baştan derin öğrenme ve farklı kamera açılarıyla ilerlemek.

**Önerilen yorum:** Ham videodan uçtan uca model değil, **iskelet tabanlı** derin öğrenme:

```
Video → 2D/3D pose (hazır model) → temizleme ve normalizasyon
      → iskelet ağı (ST-GCN benzeri) → embedding → benzerlik / arama
      (paralelde) DTW baseline
```

Bu yorumu hocana **onaylat**: "uçtan uca video modeli" kastedildiyse veri ihtiyacı çok artar.

**Aşama 2 (gait recognition):** Bu rehberin kapsamı dışında. Yalnızca veri seti başvurusu erken yapılır, uygulama MVP sağlam olunca yapılır.

## 2. Fizibilite

| Soru | Cevap |
|---|---|
| Aşama 1 ücretsiz yapılabilir mi? | Evet. İskelet çıkarma bir kez yapılır, sonrası küçük sayısal veridir. |
| Derin model DTW'yi geçer mi? | **Bilinmiyor.** Küçük veride geçmeyebilir. Karşılaştırmayı dürüstçe raporlamak esastır. |
| Aşama 2 gerçek CCTV'de çalışır mı? | Güvenilir şekilde hayır. Açık araştırma problemi. Hazır benchmark üzerinde akademik deney olarak mümkün. |
| En büyük risk | "Benzerlik"in ölçülebilir tanımı ve çok açılı veri kıtlığı. |

**Benzerliği ölçülebilir yapmanın yolu:** Proxy görev olarak **oyuncu kimliği retrieval'ı** (aynı oyuncunun farklı oturum ve açılardaki şutları birbirine yakın olmalı). Skor, bu embedding mesafesinden türetilir. Bu, "yetenek benzerliği" değil "şut mekaniği imzası benzerliği" ölçer ve raporda böyle adlandırılmalıdır.

### Neden basketbol (serbest atış)?

| Kriter | Futbol | Basketbol (serbest atış) |
|---|---|---|
| Oyuncu boyutu | Küçük | Yakın plan, büyük |
| Hareket | Düzensiz | Kalıplaşmış, tekrarlı |
| Başlangıç/bitiş | Belirsiz | Net |
| Ortam | Dış mekân | Kapalı salon, sabit ışık |
| Eklem görünürlüğü | Uzun forma | Atlet ve şort |

Maç içi şutta savunmacı, kamera hareketi ve occlusion sorunu artar. MVP'de serbest atış kullan.

## 3. Yazılım yığını ve lisanslar

| Amaç | Araç | Lisans (doğrula) | Not |
|---|---|---|---|
| 2D/3D pose (MVP) | **MediaPipe Pose** | Apache 2.0 | CPU'da çalışır, 33 nokta, 2D + yaklaşık 3D (`world_landmarks`) |
| Çok kişili pose | YOLO-Pose (Ultralytics) | **AGPL-3.0** | Akademik kullanımda sorunsuz, ürüne dönüşürse lisans sorunu |
| Akademik doğruluk | RTMPose (MMPose), ViTPose | Apache 2.0 (doğrula) | Kurulum daha zor |
| 2D→3D yükseltme | MotionBERT, VideoPose3D | MotionBERT Apache 2.0 (doğrula); VideoPose3D ticari olmayan (doğrula) | VideoPose3D **17 noktalı** (Human3.6M) formatı bekler, MediaPipe 33 nokta verir: dönüştürme gerekir |
| Derin öğrenme | **PyTorch** | BSD | |
| İskelet GCN referans kodu | PYSKL, MMAction2 | Doğrula | `torch-geometric-temporal` içindeki ST-GCN **trafik tahmini** içindir, iskelet aksiyon tanıma için değildir |
| Benzerlik arama | FAISS | MIT | Binlerce klip için |
| Filtre, DTW yardımcıları | SciPy, NumPy | BSD | |
| Arayüz (isteğe bağlı) | Streamlit / Gradio | Apache 2.0 | |
| OpenPose | | Ticari olmayan akademik | Yalnızca literatür kıyası için |

**Gait için not:** GaitSet/GaitGL **silüet tabanlıdır**, iskelet dizisi almaz. Skeleton-based gait için OpenGait ve ilgili iskelet tabanlı çalışmaları incele (doğrula).

## 4. Veri stratejisi

### 4.1 Kendi çekimin (ana veri, önerilen)

Çok açılı, temiz, hukuki sorunsuz tek ücretsiz kaynak budur.

| Parametre | Öneri |
|---|---|
| Kamera sayısı | 2–3 telefon, tripod |
| Açılar | Yan profil (~90°), çapraz (~45°), önden/arkadan (~0°) |
| FPS | Mümkünse 60 fps |
| Mesafe/yükseklik | Üç telefonda aynı yükseklik, tüm vücut kadrajda |
| Senkron | Çekim başında el çırpma veya flaş |
| Kişi | En az 5–8 kişi |
| Oturum | Her kişi **en az 2 ayrı oturum** (farklı gün) |
| Şut sayısı | Oturum başına 10–15 serbest atış |
| Rıza | Yazılı rıza formu, veriyi anonim kodla etiketle (P01, P02...) |

**Hesap:** 6 kişi × 2 oturum × 10 şut × 3 açı = 360 klip. Küçük ama doğru kurgulanırsa değerlendirme için yeterli.

### 4.2 Dış kaynaklar (hepsi doğrulanmalı)

| Kaynak | Ne işe yarar | Uyarı |
|---|---|---|
| SpaceJam | Basketbol aksiyon klipleri, iskelet verisi içeriyor olabilir | İçerik ve lisansı repo/makaleden doğrula |
| Basketball-51 | Basketbol video veri seti | İçerik ve lisansı kaynağından doğrula |
| NTU RGB+D | Çok açılı genel iskelet verisi, ön eğitim için | Kayıt/talep gerekir. **25 eklemli Kinect iskeleti** kullanır, topoloji eşlemesi gerekir |
| Human3.6M, MPI-INF-3DHP | 3D yükseltme modellerinin eğitim verisi | Genelde sadece hazır modeli kullanırsın |
| CASIA-B, OU-ISIR, GREW, Gait3D | Aşama 2 (gait) | Hepsi başvuru ister, **erken başvur** |
| Creative Commons YouTube | Ek klipler | Aramaya "cc" yazmak lisans filtrelemez, YouTube'un lisans filtresini kullan. CC etiketli bazı videolar izinsiz yüklenmiş olabilir |
| NBA/FIBA resmî klipleri | | Ticari telif, açık veri seti yok |

**Telif ve etik:** "Fair use" ABD kavramıdır, Türkiye'de aynı şekilde işlemez. Videoları paylaşma, yalnızca keypoint'leri sakla ve kaynak URL'lerini kaydet. Kesin görüş için üniversitenin ilgili birimine danış. Gerçek kişilerin verisi için bölüm 11'e bak.

### 4.3 Saklama kararı

Her videoyu bir kez iskelete çevirip `.npz` olarak sakla. Sonraki tüm işlemler küçük sayısal veri üzerinde olur.

```
Basketbol_AI_Projesi/
├── ham_videolar/        # videolar, depoya yükleme
├── keypoints/           # .npz çıktıları
├── metadata.csv         # clip_id, kisi, oturum, aci, fps, kaynak
├── kodlar/
└── sonuclar/
```

## 5. Kamera açısı stratejisi

| Yöntem | Mantık | Artı | Eksi |
|---|---|---|---|
| **3D `world_landmarks` açıları** | 2D piksel açısı yerine 3D açı kullan | Basit, açıya daha az duyarlı | Tek kameradan z tahmini yaklaşıktır, tamamen açıdan bağımsız değildir |
| **Sentetik döndürme (augmentation)** | 3D iskeleti dikey eksende rastgele döndürerek eğit | Ek veri gerekmez | Gerçek kamera bozulmalarını yakalamaz |
| **Cross-view contrastive** | Aynı şutun farklı görünümlerini embedding'de yaklaştır | Hedefe doğrudan uygun | Gerçek çok açılı veri ister |
| **Kanonik hizalama** | İskeleti sabit bir yöne döndür | Teorik olarak sade | Yan çekimde iki kalça üst üste biner, yön belirsizliği oluşur, **kararsız**. Yalnızca ablation olarak dene |

**Çelişki uyarısı:** Kanonik hizalama ile rastgele döndürmeyi aynı hatta birlikte kullanma. Biri yönü sabitler, diğeri bozar. Hangisini seçtiğini açıkça yaz, diğerini ablation yap.

**Önerilen tarif:** 3D koordinatlar + sentetik döndürme ile eğit, **gerçek çok açılı kendi çekimini yalnızca test için ayır**.

## 6. Değerlendirme protokolü

| Metrik | Tanım |
|---|---|
| **Rank-1** | Sorgunun en yakın sonucunun aynı oyuncu olma oranı |
| **mAP** | Tüm sorgular için ortalama kesinlik |
| **Şans seviyesi** | 1 / oyuncu sayısı. Her sonucu bununla birlikte raporla |
| **Cross-view başarı** | Sorgu ve galeri **farklı açıda** olduğunda Rank-1 |
| **Ablation** | Bone-length normalizasyonu açık/kapalı, augmentation açık/kapalı, DTW vs derin model |

**Bölme kuralları (sızıntıyı önlemek için):**
1. Eğitim ve test **oturum bazında** ayrılır, klip bazında değil.
2. Cross-view testte galeri, sorgudan hem **farklı oturum** hem **farklı açı** olmalı (aynı şutun başka açıdan çekimi testte çok kolay eşleşir ve sonucu şişirir).
3. Aynı kişi hem eğitim hem testte yer alabilir (kimlik retrieval), ama aynı oturum yer almaz.

**Hedef sayıları:** Baseline sonucunu ölçmeden "%70 olmalı" gibi hedef koyma. Önce DTW baseline'ını ölç, sonra gerçekçi hedef belirle.

**Skor kalibrasyonu ("%87 benziyor" gerçekten ne demek):**
1. Referans oyuncunun kendi klipleri arası mesafeleri hesapla (iç değişkenlik).
2. Diğer oyuncuların referansa mesafelerini hesapla (dış değişkenlik).
3. Adayın mesafesini bu dağılıma göre **percentile** olarak ifade et.
4. Raporda: "Bu bir kalibrasyon skorudur, yetenek ölçüsü değildir."

## 7. Riskler

| Risk | Etki | Önlem |
|---|---|---|
| Veri azlığı | Aşırı öğrenme | Küçük model, güçlü augmentation, erken durdurma, önceden eğitilmiş temsil |
| **Shortcut learning** | Model hareketi değil **uzuv uzunluğu oranlarını** öğrenir | Bone-length normalizasyonu ve ablation |
| Veri sızıntısı | Şişmiş sonuç | Oturum bazlı bölme |
| Tek kameradan 3D belirsizliği | Embedding bozulur | Düşük `visibility` kareleri at, kısa boşlukları interpolasyonla doldur, filtrele |
| Occlusion, düşük FPS | Eksik/bulanık eklem | 60 fps, bilek yerine dirsek/diz/omuz ağırlığı |
| Sol/sağ elli oyuncular | Ayna hareket | Atış kolunu etiketle, gerekirse görüntüyü yatay çevir |
| Hesaplama kotası | Eğitim kesilir | Her epoch checkpoint, çıktıları Drive'a kaydet |
| Hukuk/etik | Proje durabilir | Bölüm 11 |

## 8. Ortam

| Platform | Not |
|---|---|
| Kendi bilgisayarın (CPU) | MediaPipe ve DTW için yeterli |
| Google Colab (ücretsiz) | Genelde T4, **süre garantisi yok** (doğrula). Çıktıları düzenli Drive'a kaydet |
| Kaggle Notebooks | Haftalık GPU kotası var, yaklaşık 30 saat olarak biliniyor (doğrula) |

## 9. 12 haftalık plan

Python ve PyTorch'a aşinaysan 1–3. haftalar hızlı geçer. Bilgisayarlı görüye ve PyTorch'a yabancıysan 12 hafta **çok sıkıdır**, hocayla 14–16 hafta ya da daraltılmış kapsam konuş.

| Hafta | Odak | Bitti sayılma kriteri |
|---|---|---|
| 1 | Colab, Drive, GitHub, ortam | Çalışan notebook, repo |
| 2 | MediaPipe ile pose çıkarma, `.npz` kaydı | Videonun üstünde iskelet, kayıtlı keypoint dosyası |
| 3 | Eklem açıları, NaN doldurma, filtreleme | Dirsek/omuz/diz açı-zaman grafiği |
| 4 | Çok kameralı çekim planı ve ilk çekimler | Aynı şutun 2–3 açılı kayıtları, `metadata.csv` |
| 5 | Veri toplamayı tamamla, şutu fazlara ayır | 300+ klip, faz etiketleri |
| 6 | **DTW baseline** + değerlendirme protokolü | Rank-1/mAP baseline tablosu, şans seviyesi |
| 7 | Sentetik döndürme, PyTorch Dataset | Eğitime hazır veri hattı |
| 8 | İlk iskelet ağı eğitimi (triplet loss) | Eğitim eğrisi, ilk embedding |
| 9 | Embedding analizi, t-SNE, FAISS ile arama | Embedding grafiği, arama demosu |
| 10 | **Cross-view test** (eğitimde görülmeyen açı) | Açı bazlı başarı tablosu |
| 11 | Ablation: bone-length, augmentation, DTW vs derin model | Ablation tablosu |
| 12 | Percentile skor kalibrasyonu, rapor, demo, yan yana senkron video | Rapor, çalışan demo |

Her hafta sonunda GitHub'a commit at. Gait başvurularını (CASIA-B vb.) 1–4. haftada yap, uygulamayı sonraya bırak.

## 10. Kod

Kütüphaneler:

```
pip install mediapipe opencv-python numpy scipy torch
```

### 10.1 `extract_pose.py`: videodan iskelet çıkar ve kaydet

```python
import sys
import cv2
import numpy as np
import mediapipe as mp


def extract(video_path, out_path, complexity=1):
    """Videodan her karenin 33 eklem noktasını çıkarıp .npz olarak kaydeder.

    img  : (T, 33, 4) -> x_piksel, y_piksel, z, visibility  (2D, piksel cinsinden)
    world: (T, 33, 4) -> x, y, z (metre, kalça merkezli), visibility (yaklaşık 3D)
    Kişi bulunamayan karelerde değerler NaN olur.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video açılamadı: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    img_all, world_all = [], []
    nan_frame = np.full((33, 4), np.nan, dtype=np.float32)

    with mp.solutions.pose.Pose(
        model_complexity=complexity,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # OpenCV BGR okur, MediaPipe RGB ister
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if res.pose_landmarks is None or res.pose_world_landmarks is None:
                img_all.append(nan_frame)
                world_all.append(nan_frame)
                continue

            # Normalize (0-1) koordinatı piksele çevir: en-boy oranı bozulmasın,
            # aksi halde açılar yanlış hesaplanır.
            img_all.append(np.array(
                [[l.x * w, l.y * h, l.z * w, l.visibility]
                 for l in res.pose_landmarks.landmark], dtype=np.float32))
            world_all.append(np.array(
                [[l.x, l.y, l.z, l.visibility]
                 for l in res.pose_world_landmarks.landmark], dtype=np.float32))

    cap.release()
    np.savez_compressed(out_path,
                        img=np.stack(img_all), world=np.stack(world_all),
                        fps=fps, size=np.array([w, h]))
    print(f"Kaydedildi: {out_path} | kare: {len(img_all)} | fps: {fps:.1f}")


if __name__ == "__main__":
    extract(sys.argv[1], sys.argv[2])
```

Kullanım: `python extract_pose.py klip.mp4 keypoints/klip.npz`

### 10.2 `features.py`: açılar, temizleme, zaman normalizasyonu

```python
import numpy as np
from scipy.signal import savgol_filter

# MediaPipe indeksleri
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28


def joint_angle(a, b, c):
    """b noktasındaki açı (derece). a, b, c: (..., D) dizileri, D = 2 veya 3."""
    ba, bc = a - b, c - b
    denom = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    denom = np.where(denom < 1e-8, np.nan, denom)  # sıfıra bölmeyi önle
    cos = np.clip(np.sum(ba * bc, axis=-1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def angle_features(kp, side="R", min_vis=0.5, dims=3):
    """kp: (T, 33, 4) dizisi (img veya world). Atış tarafı için 3 açı döndürür:
    dirsek (omuz-dirsek-bilek), omuz (kalça-omuz-dirsek), diz (kalça-diz-ayak bileği).
    Güven düşükse açı NaN olur. Dönen şekil: (T, 3)
    """
    idx = {"R": (R_SH, R_EL, R_WR, R_HIP, R_KN, R_AN),
           "L": (L_SH, L_EL, L_WR, L_HIP, L_KN, L_AN)}[side]
    sh, el, wr, hip, kn, an = idx
    xyz, vis = kp[..., :dims], kp[..., 3]

    def ang(a, b, c):
        out = joint_angle(xyz[:, a], xyz[:, b], xyz[:, c])
        bad = np.any(np.stack([vis[:, a], vis[:, b], vis[:, c]]) < min_vis, axis=0)
        out[bad] = np.nan
        return out

    return np.stack([ang(sh, el, wr), ang(hip, sh, el), ang(hip, kn, an)], axis=1)


def clean(x, window=9, poly=2):
    """(T, C) dizisinde NaN'ları doğrusal doldurur, Savitzky-Golay ile yumuşatır."""
    x = x.copy()
    for c in range(x.shape[1]):
        v = ~np.isnan(x[:, c])
        if v.sum() < window:
            raise ValueError("Yetersiz geçerli kare, klibi atla.")
        t = np.arange(len(x))
        x[:, c] = np.interp(t, t[v], x[v, c])
        x[:, c] = savgol_filter(x[:, c], window, poly)
    return x


def resample_time(x, length=64):
    """Zamanı 0-1 aralığına normalize edip sabit uzunluğa getirir. x: (T, ...)"""
    T = len(x)
    flat = x.reshape(T, -1)
    src, dst = np.linspace(0, 1, T), np.linspace(0, 1, length)
    out = np.stack([np.interp(dst, src, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape((length,) + x.shape[1:])
```

### 10.3 `baseline.py`: DTW ve değerlendirme

```python
import numpy as np


def dtw_distance(a, b):
    """Çok kanallı DTW. a: (n, C), b: (m, C). Uzunluğa normalize edilmiş mesafe döndürür.
    Kısa klipler için yeterli (O(n*m) bellek ve süre)."""
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)  # (n, m)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m] / (n + m)


def distance_matrix(series_list):
    """Tüm klip çiftleri için DTW mesafe matrisi."""
    N = len(series_list)
    M = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            M[i, j] = M[j, i] = dtw_distance(series_list[i], series_list[j])
    return M


def rank1(dist, labels, groups, views=None):
    """Rank-1 retrieval doğruluğu.

    dist  : (N, N) mesafe matrisi
    labels: oyuncu kimliği
    groups: oturum kimliği (aynı oturumdaki klipler galeriden dışlanır -> sızıntı önlenir)
    views : (opsiyonel) kamera açısı etiketi; verilirse yalnızca FARKLI açılar galeride kalır
    Döner: (doğruluk, değerlendirilen sorgu sayısı)
    """
    labels, groups = np.asarray(labels), np.asarray(groups)
    hits = []
    for q in range(len(labels)):
        valid = groups != groups[q]
        if views is not None:
            valid &= np.asarray(views) != views[q]
        if not np.any(valid & (labels == labels[q])):
            continue  # galeride bu oyuncudan hiç örnek yok, sorguyu atla
        d = np.where(valid, dist[q], np.inf)
        hits.append(labels[np.argmin(d)] == labels[q])
    return (float(np.mean(hits)) if hits else float("nan")), len(hits)
```

### 10.4 `augment.py`: sentetik kamera açısı

```python
import numpy as np


def rotate_y(points, deg):
    """points: (..., 3) koordinatları DÜŞEY (y) eksen etrafında deg derece döndürür.
    MediaPipe world koordinatlarında y düşey eksendir (yönü fark etmez, eksen aynıdır).
    Bir klibin tüm karelerine AYNI açı uygulanmalıdır."""
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=points.dtype)
    return points @ R.T


def random_view(points, max_deg=60, rng=None):
    """Klibin (T, J, 3) iskeletini rastgele bir açıyla döndürür."""
    rng = rng or np.random.default_rng()
    return rotate_y(points, rng.uniform(-max_deg, max_deg))
```

### 10.5 `model.py`: sadeleştirilmiş ST-GCN benzeri encoder ve triplet loss

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# MediaPipe'ın 33 noktasından 13 eklem seç (burun, omuz, dirsek, bilek, kalça, diz, ayak bileği)
JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
# Seçilen listedeki yerel indekslere göre kemik bağlantıları
EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (1, 7), (2, 8), (7, 8),
         (7, 9), (9, 11), (8, 10), (10, 12), (0, 1), (0, 2)]
V = len(JOINTS)


def build_adj():
    """Kendi kendine bağlantılı, simetrik normalize komşuluk matrisi."""
    A = np.eye(V)
    for i, j in EDGES:
        A[i, j] = A[j, i] = 1.0
    deg = A.sum(1)
    return torch.tensor(A / np.sqrt(deg[:, None] * deg[None, :]), dtype=torch.float32)


class STBlock(nn.Module):
    """Uzamsal (eklemler arası) + zamansal (kareler arası) evrişim bloğu."""

    def __init__(self, cin, cout, A, stride=1):
        super().__init__()
        self.register_buffer("A", A)
        self.spatial = nn.Conv2d(cin, cout, 1)          # kanal karıştırma
        self.temporal = nn.Sequential(
            nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),  # zaman ekseninde 9'luk pencere
            nn.BatchNorm2d(cout))
        self.res = (nn.Identity() if cin == cout and stride == 1
                    else nn.Conv2d(cin, cout, 1, (stride, 1)))

    def forward(self, x):                                # x: (B, C, T, V)
        y = torch.einsum("bctv,vw->bctw", x, self.A)     # komşu eklemlerden bilgi topla
        y = self.temporal(self.spatial(y))
        return F.relu(y + self.res(x))


class SkeletonEncoder(nn.Module):
    """(B, 3, T, V) iskelet dizisini L2-normalize embedding'e çevirir."""

    def __init__(self, in_ch=3, emb=64):
        super().__init__()
        A = build_adj()
        self.bn = nn.BatchNorm1d(in_ch * V)
        self.blocks = nn.Sequential(
            STBlock(in_ch, 32, A), STBlock(32, 64, A, stride=2), STBlock(64, 64, A, stride=2))
        self.fc = nn.Linear(64, emb)

    def forward(self, x):
        B, C, T, Vn = x.shape
        x = self.bn(x.permute(0, 1, 3, 2).reshape(B, C * Vn, T))
        x = x.reshape(B, C, Vn, T).permute(0, 1, 3, 2)
        x = self.blocks(x).mean(dim=(2, 3))              # zaman ve eklem üzerinden ortalama
        return F.normalize(self.fc(x), dim=1)


def batch_hard_triplet(emb, labels, margin=0.3):
    """Her örnek için en uzak pozitif ve en yakın negatifi kullanan triplet loss."""
    d = torch.cdist(emb, emb)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    has_pos = (same & ~eye).any(1)
    if has_pos.sum() == 0:
        return emb.sum() * 0.0                           # pozitif çift yok, gradyan sıfır
    pos = (d * (same & ~eye)).max(1).values
    neg = (d + 1e6 * same).min(1).values                 # aynı oyuncuları (kendisi dahil) maskele
    return F.relu(pos - neg + margin)[has_pos].mean()
```

### 10.6 `train.py`: hazırlık ve eğitim döngüsü

```python
import numpy as np
import torch
from model import SkeletonEncoder, batch_hard_triplet, JOINTS
from augment import random_view
from features import resample_time


def prepare_clip(world, length=64):
    """world: (T, 33, 4) -> (length, 13, 3) normalize edilmiş iskelet dizisi.
    1) NaN'ları zamanda doldur  2) kalça merkezine taşı  3) gövde uzunluğuna böl
    4) sabit uzunluğa getir"""
    xyz = world[:, :, :3].copy()
    for j in range(33):
        for c in range(3):
            v = ~np.isnan(xyz[:, j, c])
            if v.sum() < 5:
                raise ValueError("Yetersiz geçerli kare")
            t = np.arange(len(xyz))
            xyz[:, j, c] = np.interp(t, t[v], xyz[v, c])

    hip = (xyz[:, 23] + xyz[:, 24]) / 2
    sh = (xyz[:, 11] + xyz[:, 12]) / 2
    torso = np.median(np.linalg.norm(sh - hip, axis=1))      # ölçek: gövde uzunluğu
    xyz = (xyz - hip[:, None, :]) / max(torso, 1e-6)
    return resample_time(xyz[:, JOINTS, :], length).astype(np.float32)


def sample_batch(X, y, P=8, K=4, rng=None, max_deg=60):
    """P oyuncu x K klip seçer, her klibe rastgele kamera açısı uygular."""
    rng = rng or np.random.default_rng()
    labels = rng.choice(np.unique(y), size=min(P, len(np.unique(y))), replace=False)
    xs, ys = [], []
    for lab in labels:
        idx = rng.choice(np.where(y == lab)[0], size=K, replace=True)
        for i in idx:
            xs.append(random_view(X[i], max_deg, rng))
            ys.append(lab)
    x = torch.tensor(np.stack(xs)).permute(0, 3, 1, 2)       # (B, T, V, 3) -> (B, 3, T, V)
    return x.float(), torch.tensor(ys)


def train(X, y, epochs=200, steps=20, lr=1e-3, device="cpu"):
    """X: (N, 64, 13, 3), y: (N,) oyuncu kimliği (tamsayı). Yalnızca EĞİTİM oturumlarını ver."""
    model = SkeletonEncoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        model.train()
        total = 0.0
        for _ in range(steps):
            xb, yb = sample_batch(X, y, rng=rng)
            loss = batch_hard_triplet(model(xb.to(device)), yb.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        if ep % 10 == 0:
            print(f"epoch {ep:3d} | loss {total / steps:.4f}")
    return model


@torch.no_grad()
def embed(model, X, device="cpu"):
    """Test klipleri için embedding (augmentation yok). Döner: (N, 64)"""
    model.eval()
    x = torch.tensor(X).permute(0, 3, 1, 2).float().to(device)
    return model(x).cpu().numpy()
```

Değerlendirme için: `embed` çıktılarından `dist = np.linalg.norm(E[:, None] - E[None], axis=-1)` hesapla, `baseline.rank1(dist, labels, groups, views)` ile DTW'yle **aynı protokolde** karşılaştır.

**Kod notları:**
- Model, 3D koordinatlar üzerinde sentetik döndürmeyle eğitilir. Gerçek test klipleri MediaPipe'ın tahmini 3D'sini kullandığı için açı bozulması test sırasında ortaya çıkar. Cross-view testin amacı tam olarak budur.
- `batch_hard_triplet` küçük veride kararsız olabilir. Kayıp düşmüyorsa margin'i azalt, batch'i büyüt, öğrenme oranını düşür.
- Bone-length ablation için: `prepare_clip` sonrasında her kemiği sabit uzunluğa ölçekleyen ek bir adım ekleyip sonucu karşılaştır.

## 11. Hukuk ve etik

| Konu | Not |
|---|---|
| Biyometrik veri | KVKK'da özel nitelikli kişisel veri kapsamındadır (madde 6). Gerçek kişilerle çalışmadan önce hocanın ve gerekiyorsa etik kurulun onayını al |
| Rıza | Çekilen herkesten yazılı, kapsamı belli rıza. Anonim kodla etiketle |
| Gait ve kimlik | Hatalı eşleşme masum birinin şüpheli gösterilmesi demektir. Sunumda "tek başına delil değil" çerçevesini kullan |
| Veri paylaşımı | Ham video yerine anonim keypoint paylaş |
| Daha savunulabilir uygulamalar | İzinli kimlik doğrulama, yaşlı düşme riski, şut formu koçluğu |

## 12. Hocaya sorulacak sorular

1. "En baştan derin öğrenme" **uçtan uca video modeli** mi, **iskelet tabanlı model** mi?
2. Cross-view değerlendirmede eğitimde **görülmeyen açı** mı test edilecek?
3. Kendi çektiğim çok kameralı veri kabul edilir mi, etik kurul gerekir mi?
4. Başarı ölçütü olarak **oyuncu kimliği retrieval'ı** (Rank-1, mAP) kabul edilir mi?
5. Derin modelin DTW'yi geçmesi şart mı, yoksa dürüst karşılaştırma yeterli mi?
6. Aşama 2 hazır benchmark üzerinde mi (open-set mi closed-set mi), gerçek CCTV'de mi?

### Terimler

| Terim | Anlamı |
|---|---|
| Pose estimation / keypoints | Görüntüden eklem noktalarını bulma |
| Kinematic chain, joint angle trajectories | Eklemlerin bağlı hareketi ve açı-zaman eğrileri |
| Sagittal plane | Vücudu sol-sağ ikiye bölen düzlem (yan çekim) |
| Viewpoint invariance, cross-view | Kamera açısından bağımsız tanıma / farklı açıda eşleştirme |
| Temporal alignment / DTW | Zamansal hizalama |
| Intra- / inter-subject variability | Kişi içi / kişiler arası değişkenlik |
| Metric learning, triplet loss | Benzerliği öğrenen eğitim |
| Gallery / probe | Kayıtlı veri tabanı / aranan örnek |
| Rank-1, mAP, CMC | Retrieval metrikleri |
| Open-set vs closed-set | Tanımadığına "bilinmiyor" diyebilme |
| Covariates | Kıyafet, yük, hız gibi karıştırıcılar |
| Silhouette-based vs skeleton-based gait | Silüet / iskelet tabanlı yürüyüş tanıma |
| Shortcut learning | Modelin asıl hedef yerine kolay ipucunu (ör. uzuv uzunluğu) öğrenmesi |
| MPJPE / PCK / OKS | Pose doğruluk metrikleri |

### Sunum cümlesi

> "Hocam, kontrollü bir ortamda ölçülebilir bir kinematik imza problemini basketbol serbest atışında çözüyorum: pose estimation → normalizasyon → iskelet tabanlı metric learning, DTW baseline ile karşılaştırmalı. Kamera açısı etkisini sentetik görüş artırma ve gerçek çok kameralı test setiyle ölçüyorum. Aşama 2'de iskelet çıkarma hattını gait recognition için benchmark veri setlerinde, cross-view ve covariate etkileriyle değerlendireceğim."

## 13. Başlamadan önce doğrulama listesi

- [ ] MediaPipe güncel API'si (`mp.solutions.pose` eski sürümlerde var, yeni sürümlerde Tasks API'ye geçiş olabilir)
- [ ] SpaceJam ve Basketball-51: içerik ve lisans
- [ ] NTU RGB+D, CASIA-B, GREW, Gait3D: güncel erişim şartları ve başvuru süreci
- [ ] VideoPose3D ve MotionBERT lisansları ve resmî depo linkleri
- [ ] Colab ve Kaggle güncel GPU kotaları
- [ ] Üniversite etik kurulu / KVKK gereklilikleri
- [ ] Hocanın "derin öğrenme" beklentisi (uçtan uca mı, iskelet tabanlı mı)

## 14. İlk gün

1. Google Drive'da `Basketbol_AI_Projesi` klasörünü aç.
2. Colab'de yeni not defteri aç, `!pip install mediapipe opencv-python`.
3. Tek kısa, yan profilden serbest atış klibiyle `extract_pose.py` mantığını çalıştır.
4. Ekranda iskelet görünüyorsa 1. adım bitti. Sonra açı hesaplama ve grafik.
5. Hafta sonu telefonlarla çok açılı çekimlere başla.
