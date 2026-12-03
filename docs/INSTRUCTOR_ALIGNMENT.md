# Hoca Yönlendirmesi ve Mimari Hizalama

Bu doküman, hocanın sözlü yönlendirmeleri ([transcript-14654-full.txt](../transcript-14654-full.txt), [transcript-14655-full.txt](../transcript-14655-full.txt)) ile teknik proje rehberinin ([Basketbol_Sut_Kimliklendirme_Proje_Rehberi.md](../Basketbol_Sut_Kimliklendirme_Proje_Rehberi.md)) bu depodaki mimariye nasıl dönüştürüldüğünü özetler.

## 1. Hocanın Temel Vizyonu

1. **Aşama 1 — Postür Takibi, Hareket Kimliklendirme ve Benzer Oyuncu Keşfi (`transcript-14654-full.txt`):**
   - Belirli bir referans oyuncunun (hocanın verdiği örnek: Cristiano Ronaldo) postürünü ve hareket örüntülerini kimliklendirmek.
   - Başka videolarda bu referans imzaya benzer mekanik/postür taşıyan **yeni/genç oyuncuları** tespit etmek.
   - **Projede Uygulama Karşılığı:** Kontrollü ortam avantajı nedeniyle MVP alanı olarak **basketbol serbest atış** seçilmiştir. `src/shot_id/models/stgcn.py` her şutu 64 boyutlu L2-normalize kinematik imzaya çevirir; `src/shot_id/eval/search.py` (`find_similar_shots`, `find_similar_players`) referans oyuncuya en yakın mekaniğe sahip yeni oyuncuları sıralar.

2. **Aşama 2 — Yüz Kapalıyken Yürüyüş/Hareket (Gait) ile Kimliklendirme (`transcript-14655-full.txt`):**
   - Her bireyin yürüyüş ve postür imzası parmak izi gibi ayırt edicidir.
   - Yüzün kapalı olduğu senaryolarda dahi yürüyüş/hareket üzerinden önceki kimlikle eşleştirme yapmak.
   - **Projede Uygulama Karşılığı:** Rehber Bölüm 2 ve 11 uyarınca gerçek CCTV üzerinde güvenilir genelleme hâlâ açık araştırma problemidir ve hatalı eşleşme riski yüksektir. Bu nedenle Aşama 2 ayrı bir yol haritası olarak [STAGE2_GAIT_ROADMAP.md](STAGE2_GAIT_ROADMAP.md) içinde planlanır; Aşama 1 MVP sağlamlaşmadan üretime alınmaz.

## 2. Veri ve Kamera Açısı Stratejisi

- Ham video uçtan uca modeli yerine **iskelet tabanlı derin öğrenme** (MediaPipe 3D `world_landmarks` → temizleme/normalizasyon → ST-GCN + triplet loss) ve paralel **DTW baseline** kullanılır.
- Eğitim yalnızca eğitim oturumları üzerinde **sentetik Y-ekseni döndürme** (`src/shot_id/data/augment.py`) ile yapılır; gerçek çok açılı kayıtlar yalnızca sızıntısız **cross-view test** (`src/shot_id/data/splits.py`, `src/shot_id/eval/metrics.py`) için ayrılır.
